use std::{
    collections::{BTreeMap, VecDeque},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use futures_util::StreamExt;
use serde_json::Value;
use thiserror::Error;
use tokio::sync::mpsc::{Receiver, Sender};
use tokio::time::{sleep_until, Instant};

use crate::approver;
use crate::context_pruner::{ContextPruner, DEFAULT_MIN_OUTPUT_CHARS, DEFAULT_RETAIN_TURNS};
use crate::subagent;
use crate::event::{AgentEvent, CostUpdate, UserCommand};
use crate::llm::{
    ChatMessage, ChatRequest, LlmError, LlmEvent, LlmProvider, Role, ToolCall, Usage,
};
use crate::permissions::{decide, Decision, PermissionMode};
use crate::prompt::{system_message_with_repo_map, SYSTEM_PROMPT};
use crate::repo_map::{RepoMap, DEFAULT_TOKEN_BUDGET};
use crate::session::{Session, COMPACTED_SUMMARY_PREFIX};
use crate::skills::SkillRegistry;
use crate::tools::{ToolOutcome, ToolRegistry};

const COMPACTION_PROMPT: &str = "Summarize the conversation so far for a coding agent. \
Preserve the user's goals, decisions, files and paths touched, commands run and their \
outcomes, open TODOs, and constraints. Be concise but technical. Reply with only the summary.";

/// Default model/tool iterations per user turn. Coding work often needs many
/// read/patch/exec cycles, so the cap is deliberately generous; a runaway
/// loop is still bounded and `GONKA_MAX_STEPS` can tighten it.
pub const DEFAULT_MAX_STEPS: usize = 100;
/// Default number of retries for transient provider failures. Provider
/// blips are the single largest cause of lost turns, so the budget is
/// deliberately generous; backoff (400 ms → 4 s) bounds the wait.
pub const DEFAULT_LLM_RETRIES: usize = 10;
const RETRY_BASE_DELAY_MS: u64 = 400;
const RETRY_MAX_DELAY_MS: u64 = 4_000;
/// Quiet wait before each LLM-error retry; retries reconnect silently
/// without surfacing anything to the UI.
pub const DEFAULT_RETRY_DELAY_MS: u64 = 15_000;
/// Default context window in tokens. Automatic compaction triggers once the
/// last request's prompt tokens cross 85% of it; `GONKA_CONTEXT_WINDOW`
/// overrides it and zero disables the trigger.
pub const DEFAULT_CONTEXT_WINDOW: usize = 200_000;
/// Sent to the model when a stream dies after partial output so the turn
/// continues instead of ending at a provider glitch. The partial reply,
/// including any reasoning, is preserved in the transcript above this
/// message; the wording anchors the model to the next unfinished step so it
/// neither restarts its plan nor repeats finished work.
const CONTINUE_AFTER_ERROR: &str = "Your previous reply was cut off by a transient \
provider error; the partial reply above (including your earlier thinking) is preserved. \
Continue from the exact next unfinished action. Do not rebuild or restate your plan, do not \
repeat tool calls that already have results, and do not start over.";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pricing {
    pub input_per_million: f64,
    pub output_per_million: f64,
    /// Cached input read price. Anthropic typically bills this at 0.1x input.
    pub cache_read_per_million: f64,
    /// Cache write price. Anthropic typically bills this at 1.25x input.
    pub cache_write_per_million: f64,
}

impl Default for Pricing {
    fn default() -> Self {
        Self {
            input_per_million: 0.0,
            output_per_million: 0.0,
            cache_read_per_million: 0.0,
            cache_write_per_million: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub workspace: PathBuf,
    /// How much the agent may do before it has to ask. The destructive
    /// filter applies in every mode.
    pub mode: PermissionMode,
    pub max_steps: usize,
    /// How many times a transient provider failure is retried per step.
    pub llm_retries: usize,
    /// Quiet wait before each LLM-error retry; zero falls back to backoff.
    pub retry_delay_ms: u64,
    pub pricing: Pricing,
    /// Raw tool output is kept for this many completed turns before aging out.
    pub prune_after_turns: usize,
    /// Outputs at or below this size are never pruned just for being old.
    pub prune_min_chars: usize,
    /// Approximate repo-map token budget; zero disables the map.
    pub repo_map_tokens: usize,
    /// Context window in tokens; automatic compaction triggers when the last
    /// request's prompt tokens cross 85% of it. Zero disables the trigger.
    pub context_window: usize,
}

impl AgentConfig {
    pub fn new(workspace: impl Into<PathBuf>) -> Self {
        Self {
            workspace: workspace.into(),
            mode: PermissionMode::default(),
            max_steps: DEFAULT_MAX_STEPS,
            llm_retries: DEFAULT_LLM_RETRIES,
            retry_delay_ms: DEFAULT_RETRY_DELAY_MS,
            pricing: Pricing::default(),
            prune_after_turns: DEFAULT_RETAIN_TURNS,
            prune_min_chars: DEFAULT_MIN_OUTPUT_CHARS,
            repo_map_tokens: DEFAULT_TOKEN_BUDGET,
            context_window: DEFAULT_CONTEXT_WINDOW,
        }
    }
}

#[derive(Debug, Error)]
pub enum AgentError {
    #[error("configuration: {0}")]
    Config(String),
    #[error("client event channel closed")]
    EventClosed,
    #[error("client command channel closed")]
    CommandClosed,
}

/// UI-independent agent loop. It owns the provider and tool runtime and
/// communicates with clients through the two MPSC channels passed to `run`.
/// Optional append-only persistence is injected via `run_with_session`.
pub struct Agent {
    provider: Arc<dyn LlmProvider>,
    tools: ToolRegistry,
    skills: SkillRegistry,
    config: AgentConfig,
    /// Runtime permission mode; `SetPermissionMode` (e.g. /plan, Shift+Tab)
    /// swaps it without restarting the session. Encoded as the
    /// `PermissionMode` variant index in claim order of `ALL`.
    mode: std::sync::Arc<std::sync::atomic::AtomicU8>,
}

impl Agent {
    pub fn new(
        provider: Arc<dyn LlmProvider>,
        config: AgentConfig,
    ) -> Result<Self, AgentError> {
        let skills = SkillRegistry::discover(&config.workspace);
        let tools = ToolRegistry::new(&config.workspace)
            .map_err(AgentError::Config)?
            .with_skill_summary(skills.summary());
        let mode = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(config.mode.code()));
        Ok(Self {
            provider,
            tools,
            skills,
            config,
            mode,
        })
    }

    fn current_mode(&self) -> PermissionMode {
        PermissionMode::from_code(self.mode.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Applies mode/todo commands immediately while a turn is in flight.
    /// Queueing them until the outer loop returns would leave the client and
    /// the agent on different modes for the rest of the turn (or drop the
    /// command entirely while an approval/question is pending).
    async fn apply_inline_command(
        &self,
        command: UserCommand,
        events: &Sender<AgentEvent>,
    ) -> Result<Option<UserCommand>, AgentError> {
        match command {
            UserCommand::SetPermissionMode(mode) => {
                self.mode
                    .store(mode.code(), std::sync::atomic::Ordering::Relaxed);
                emit(events, AgentEvent::PermissionModeChanged { mode }).await?;
                Ok(None)
            }
            UserCommand::ShowTodos => {
                let lines = self.tools.todo_lines();
                let text = if lines.is_empty() {
                    "todo list is empty".to_string()
                } else {
                    lines.join("\n")
                };
                emit(events, AgentEvent::Notice(text)).await?;
                Ok(None)
            }
            other => Ok(Some(other)),
        }
    }

    pub async fn run(
        self,
        commands: Receiver<UserCommand>,
        events: Sender<AgentEvent>,
    ) -> Result<(), AgentError> {
        self.run_with_session(commands, events, None, Vec::new())
            .await
    }

    /// Runs the agent with an optional append-only session transcript.
    ///
    /// `history` is already-persisted conversation state loaded by
    /// [`Session::messages`]. It is seeded into the context but not appended
    /// again, so `--resume` does not duplicate the transcript.
    pub async fn run_with_session(
        self,
        mut commands: Receiver<UserCommand>,
        events: Sender<AgentEvent>,
        session: Option<Session>,
        history: Vec<ChatMessage>,
    ) -> Result<(), AgentError> {
        let repo_map = RepoMap::build(&self.config.workspace, self.config.repo_map_tokens);
        let instructions = self.skills.injected_text().await;
        let system = ChatMessage::system(system_message_with_repo_map(
            &self.config.workspace,
            repo_map.text(),
            &instructions,
        ));
        let mut messages = vec![system.clone()];
        let mut session = session;
        if history.is_empty() {
            record_message(&mut session, &system);
        } else {
            for message in history {
                if message.role != Role::System {
                    messages.push(message);
                }
            }
        }

        let mut pruner = ContextPruner::new(
            self.config.prune_after_turns,
            self.config.prune_min_chars,
        );
        let mut session_usd = 0.0;
        let mut queued = VecDeque::new();
        let mut titled = false;
        let mut auto = AutoCompact::new();

        while let Some(command) = match queued.pop_front() {
            Some(command) => Some(command),
            None => commands.recv().await,
        } {
            match command {
                UserCommand::Prompt(text) => {
                    let text = text.trim();
                    if text.is_empty() {
                        continue;
                    }
                    pruner.begin_turn();
                    push_message(&mut messages, &mut session, ChatMessage::user(text));
                    let outcome = self
                        .run_turn(
                            &mut messages,
                            &mut commands,
                            &events,
                            &mut session_usd,
                            &mut pruner,
                            &mut auto,
                            &mut session,
                            &mut queued,
                            &instructions,
                        )
                        .await?;
                    if outcome == TurnOutcome::Quit {
                        break;
                    }
                    if !titled {
                        titled = true;
                        self.generate_title(&messages, &events, &session).await?;
                    }
                }
                UserCommand::Compact => {
                    self.compact(
                        &mut messages,
                        &events,
                        &mut session_usd,
                        &mut pruner,
                        &mut session,
                        &mut commands,
                        &mut queued,
                    )
                    .await?;
                    auto.compacted();
                }
                UserCommand::Undo => {
                    match self.tools.undo_last() {
                        Ok(paths) => {
                            emit(&events, AgentEvent::Undone { paths }).await?;
                        }
                        Err(error) => {
                            emit(&events, AgentEvent::Error(error)).await?;
                        }
                    }
                }
                UserCommand::SetPermissionMode(mode) => {
                    self.mode.store(mode.code(), std::sync::atomic::Ordering::Relaxed);
                    push_message(&mut messages, &mut session, ChatMessage::user(format!(
                        "[permission mode set to {}]", mode.label()
                    )));
                    emit(&events, AgentEvent::PermissionModeChanged { mode }).await?;
                }
                UserCommand::ShowTodos => {
                    let lines = self.tools.todo_lines();
                    let text = if lines.is_empty() {
                        "todo list is empty".to_string()
                    } else {
                        lines.join("\n")
                    };
                    emit(&events, AgentEvent::Notice(text)).await?;
                }
                UserCommand::Approve { .. } => {
                    emit(&events, AgentEvent::Error("no approval pending".into())).await?;
                }
                UserCommand::Answer { .. } => {
                    emit(&events, AgentEvent::Error("no question pending".into())).await?;
                }
                UserCommand::Cancel => {}
                UserCommand::Quit => break,
            }
        }
        Ok(())
    }

    /// Asks the model for a short session title once, after the first turn.
    /// Title generation is best-effort: any failure is ignored.
    async fn generate_title(
        &self,
        messages: &[ChatMessage],
        events: &Sender<AgentEvent>,
        session: &Option<Session>,
    ) -> Result<(), AgentError> {
        let Some(session) = session else {
            return Ok(());
        };
        if session.title().ok().flatten().is_some() {
            return Ok(());
        }
        let Some(first) = messages
            .iter()
            .find(|message| message.role == Role::User)
            .and_then(|message| message.content.as_deref())
        else {
            return Ok(());
        };
        let excerpt: String = first.chars().take(1_200).collect();
        let request = ChatRequest {
            messages: vec![
                ChatMessage::system(
                    "Write a short title (3-6 words) for this coding session. \
                     Reply with the title only: no quotes and no trailing punctuation.",
                ),
                ChatMessage::user(format!("First request:\n{excerpt}")),
            ],
            tools: Vec::new(),
        };
        let Ok(Ok(mut stream)) = tokio::time::timeout(
            Duration::from_secs(20),
            self.provider.stream_chat(request),
        )
        .await
        else {
            return Ok(());
        };

        let mut title = String::new();
        let collect = async {
            while let Some(item) = stream.next().await {
                match item {
                    Ok(LlmEvent::Delta(delta)) => title.push_str(&delta),
                    Ok(LlmEvent::Done) => break,
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
        };
        let _ = tokio::time::timeout(Duration::from_secs(20), collect).await;

        let title = clean_title(&title);
        if title.is_empty() {
            return Ok(());
        }
        let _ = session.append_title(&title);
        emit(events, AgentEvent::SessionTitled { title }).await?;
        Ok(())
    }

    /// Runs one model request and consumes its stream, honoring cancel/quit
    /// while it is in flight. The outcome is returned rather than acted on so
    /// the caller can retry transient provider failures.
    async fn stream_step(
        &self,
        request: ChatRequest,
        commands: &mut Receiver<UserCommand>,
        events: &Sender<AgentEvent>,
        queued: &mut VecDeque<UserCommand>,
    ) -> Result<StepResult, AgentError> {
        let mut stream = loop {
            tokio::select! {
                biased;
                result = self.provider.stream_chat(request.clone()) => {
                    match result {
                        Ok(stream) => break stream,
                        Err(error) => {
                            return Ok(StepResult::Failed {
                                error,
                                text: String::new(),
                                thinking: String::new(),
                            });
                        }
                    }
                }
                command = commands.recv() => {
                    match command {
                        Some(UserCommand::Cancel) => {
                            return Ok(StepResult::Cancelled {
                                text: String::new(),
                                thinking: String::new(),
                            });
                        }
                        Some(UserCommand::Quit) => return Ok(StepResult::Quit),
                        Some(other) => {
                            if let Some(other) =
                                self.apply_inline_command(other, events).await?
                            {
                                queued.push_back(other);
                            }
                        }
                        None => return Err(AgentError::CommandClosed),
                    }
                }
            }
        };

        let mut text = String::new();
        let mut thinking = String::new();
        let mut thinking_signature = String::new();
        let mut partial_calls: BTreeMap<usize, PartialCall> = BTreeMap::new();
        let mut usage: Option<Usage> = None;

        loop {
            tokio::select! {
                biased;
                command = commands.recv() => {
                    match command {
                        Some(UserCommand::Cancel) => {
                            return Ok(StepResult::Cancelled { text, thinking });
                        }
                        Some(UserCommand::Quit) => return Ok(StepResult::Quit),
                        Some(other) => {
                            if let Some(other) =
                                self.apply_inline_command(other, events).await?
                            {
                                queued.push_back(other);
                            }
                        }
                        None => return Err(AgentError::CommandClosed),
                    }
                }
                item = stream.next() => {
                    let Some(item) = item else {
                        break;
                    };
                    match item {
                        Ok(LlmEvent::Delta(delta)) => {
                            if !delta.is_empty() {
                                text.push_str(&delta);
                                emit(events, AgentEvent::TokenStream(delta)).await?;
                            }
                        }
                        Ok(LlmEvent::Thinking(delta)) => {
                            if !delta.is_empty() {
                                thinking.push_str(&delta);
                                emit(events, AgentEvent::Thinking(delta)).await?;
                            }
                        }
                        Ok(LlmEvent::ThinkingSignature(signature)) => {
                            thinking_signature.push_str(&signature);
                        }
                        Ok(LlmEvent::ToolCallDelta {
                            index,
                            id,
                            name,
                            arguments,
                        }) => {
                            let call = partial_calls.entry(index).or_default();
                            if let Some(id) = id {
                                call.id.push_str(&id);
                            }
                            if let Some(name) = name {
                                call.name.push_str(&name);
                            }
                            if let Some(arguments) = arguments {
                                call.arguments.push_str(&arguments);
                            }
                        }
                        Ok(LlmEvent::Usage(value)) => {
                            usage = Some(match usage {
                                Some(existing) => existing.merge(value),
                                None => value,
                            });
                        }
                        Ok(LlmEvent::Done) => break,
                        Err(error) => {
                            return Ok(StepResult::Failed {
                                error,
                                text,
                                thinking,
                            });
                        }
                    }
                }
            }
        }

        Ok(StepResult::Complete {
            text,
            thinking,
            thinking_signature,
            partial_calls,
            usage,
        })
    }

    async fn run_turn(
        &self,
        messages: &mut Vec<ChatMessage>,
        commands: &mut Receiver<UserCommand>,
        events: &Sender<AgentEvent>,
        session_usd: &mut f64,
        pruner: &mut ContextPruner,
        auto: &mut AutoCompact,
        session: &mut Option<Session>,
        queued: &mut VecDeque<UserCommand>,
        instructions: &str,
    ) -> Result<TurnOutcome, AgentError> {
        let mut recoveries = 0usize;
        // Set after a successful file edit; the repo map is rebuilt once before
        // the next request instead of on every tool call, so the system prefix
        // stays cacheable between edits and the walk stays off the async thread.
        let mut repo_map_dirty = false;
        'steps: for _ in 0..self.config.max_steps {
            if auto.due(self.config.context_window) {
                emit(
                    events,
                    AgentEvent::AutoCompacting {
                        percent: auto.percent(self.config.context_window),
                    },
                )
                .await?;
                match self
                    .compact_messages(
                        messages,
                        events,
                        session_usd,
                        pruner,
                        session,
                        commands,
                        queued,
                    )
                    .await?
                {
                    CompactOutcome::Done { removed, .. } => {
                        auto.compacted();
                        emit(events, AgentEvent::AutoCompacted { removed }).await?;
                    }
                    CompactOutcome::Empty => auto.compacted(),
                    CompactOutcome::Cancelled => {
                        emit(events, AgentEvent::TurnDone).await?;
                        return Ok(TurnOutcome::Continue);
                    }
                    CompactOutcome::Quit => return Ok(TurnOutcome::Quit),
                    CompactOutcome::Failed => auto.retry(),
                }
            }
            if repo_map_dirty {
                refresh_system_repo_map(
                    messages,
                    &self.config.workspace,
                    self.config.repo_map_tokens,
                    instructions,
                )
                .await;
                repo_map_dirty = false;
            }
            pruner.prune(messages);
            let mode = self.current_mode();
            let mut tools = self.tools.specs();
            let mut request_messages = messages.clone();
            if mode.is_plan() {
                tools.retain(|spec| !matches!(spec.name.as_str(), "patch_file" | "create_file" | "exec" | "spawn_agent" | "spawn_agents"));
                request_messages.push(ChatMessage::user(
                    "[plan mode is active: read-only. Investigate with read, record the plan with the todo tool, present it, and wait for the user to switch out of plan mode.]"
                ));
            }
            let request = ChatRequest {
                messages: request_messages,
                tools,
            };
            let mut attempts = 0usize;

            let (text, thinking, thinking_signature, partial_calls, usage) = loop {
                match self
                    .stream_step(request.clone(), commands, events, queued)
                    .await?
                {
                    StepResult::Complete {
                        text,
                        thinking,
                        thinking_signature,
                        partial_calls,
                        usage,
                    } => {
                        if text.is_empty() && partial_calls.is_empty() {
                            // A stream that finished with only reasoning
                            // still leaves usable context: keep it and ask
                            // the model to continue instead of making it
                            // think from scratch again.
                            if !thinking.is_empty()
                                && recoveries < self.config.llm_retries
                            {
                                recoveries += 1;
                                push_message(
                                    messages,
                                    session,
                                    assistant_with_thinking(text, &thinking, "", Vec::new()),
                                );
                                push_message(
                                    messages,
                                    session,
                                    ChatMessage::user(CONTINUE_AFTER_ERROR),
                                );
                                continue 'steps;
                            }
                            if attempts < self.config.llm_retries {
                                attempts += 1;
                                emit(
                                    events,
                                    AgentEvent::Notice(format!(
                                        "empty model response; retrying ({}/{})",
                                        attempts, self.config.llm_retries
                                    )),
                                )
                                .await?;
                                match retry_backoff(attempts - 1, commands, queued).await? {
                                    RetryWait::Elapsed => continue,
                                    RetryWait::Cancel => {
                                        emit(events, AgentEvent::TurnDone).await?;
                                        return Ok(TurnOutcome::Continue);
                                    }
                                    RetryWait::Quit => return Ok(TurnOutcome::Quit),
                                }
                            }
                        }
                        break (text, thinking, thinking_signature, partial_calls, usage);
                    }
                    StepResult::Cancelled { text, thinking } => {
                        if !text.is_empty() {
                            push_message(
                                messages,
                                session,
                                assistant_with_thinking(text, &thinking, "", Vec::new()),
                            );
                        }
                        emit(events, AgentEvent::TurnDone).await?;
                        return Ok(TurnOutcome::Continue);
                    }
                    StepResult::Quit => return Ok(TurnOutcome::Quit),
                    StepResult::Failed {
                        error,
                        text,
                        thinking,
                    } => {
                        if error.is_retryable() && attempts < self.config.llm_retries {
                            attempts += 1;
                            // All LLM errors wait out a fixed quiet window and
                            // reconnect silently: no notice, no spinner noise —
                            // the retry just happens in the background.
                            match retry_delay(Duration::from_millis(self.config.retry_delay_ms), commands, queued).await? {
                                RetryWait::Elapsed => {}
                                RetryWait::Cancel => {
                                    emit(events, AgentEvent::TurnDone).await?;
                                    return Ok(TurnOutcome::Continue);
                                }
                                RetryWait::Quit => return Ok(TurnOutcome::Quit),
                            }
                            if text.is_empty() && thinking.is_empty() {
                                // Nothing reached the client, so replaying
                                // the same request is safe.
                                continue;
                            }
                            // Part of the reply was already produced. Keep
                            // it (reasoning included, so a plan formed
                            // before the drop survives) and ask the model
                            // to continue rather than replaying tokens,
                            // re-thinking from scratch, or dropping the
                            // turn.
                            if recoveries < self.config.llm_retries {
                                recoveries += 1;
                                push_message(
                                    messages,
                                    session,
                                    assistant_with_thinking(text, &thinking, "", Vec::new()),
                                );
                                push_message(
                                    messages,
                                    session,
                                    ChatMessage::user(CONTINUE_AFTER_ERROR),
                                );
                                continue 'steps;
                            }
                        }
                        if !text.is_empty() {
                            push_message(
                                messages,
                                session,
                                assistant_with_thinking(text, &thinking, "", Vec::new()),
                            );
                        }
                        emit(events, AgentEvent::Error(format!("LLM: {error}"))).await?;
                        emit(events, AgentEvent::TurnDone).await?;
                        return Ok(TurnOutcome::Continue);
                    }
                }
            };

            if let Some(usage) = usage {
                auto.record(&usage);
                let update = cost_update(usage, self.config.pricing, session_usd);
                emit(events, AgentEvent::CostUpdate(update)).await?;
            }

            let calls = match assemble_calls(partial_calls) {
                Ok(calls) => calls,
                Err(error) => {
                    emit(events, AgentEvent::Error(error)).await?;
                    emit(events, AgentEvent::TurnDone).await?;
                    return Ok(TurnOutcome::Continue);
                }
            };

            if calls.is_empty() {
                if text.is_empty() {
                    emit(events, AgentEvent::Error("empty model response".into())).await?;
                } else {
                    push_message(
                        messages,
                        session,
                        assistant_with_thinking(text, &thinking, &thinking_signature, Vec::new()),
                    );
                }
                emit(events, AgentEvent::TurnDone).await?;
                return Ok(TurnOutcome::Continue);
            }

            push_message(
                messages,
                session,
                assistant_with_thinking(text, &thinking, &thinking_signature, calls.clone()),
            );
            for (index, call) in calls.iter().enumerate() {
                let arguments = match serde_json::from_str::<Value>(&call.arguments) {
                    Ok(arguments) => arguments,
                    Err(error) => {
                        emit(
                            events,
                            AgentEvent::ToolCall {
                                id: call.id.clone(),
                                name: call.name.clone(),
                                arguments: Value::Null,
                            },
                        )
                        .await?;
                        let output = format!("invalid JSON arguments: {error}");
                        emit(
                            events,
                            AgentEvent::ToolResult {
                                id: call.id.clone(),
                                name: call.name.clone(),
                                output: output.clone(),
                                is_error: true,
                            },
                        )
                        .await?;
                        pruner.record(call, &Value::Null, &output, true);
                        push_message(
                            messages,
                            session,
                            ChatMessage::tool(call.id.clone(), output),
                        );
                        continue;
                    }
                };

                emit(
                    events,
                    AgentEvent::ToolCall {
                        id: call.id.clone(),
                        name: call.name.clone(),
                        arguments: arguments.clone(),
                    },
                )
                .await?;

                let execution = if self.current_mode().is_plan()
                    && matches!(call.name.as_str(), "spawn_agent" | "spawn_agents")
                {
                    ToolExecution::Done(ToolOutcome {
                        output: format!(
                            "refused: plan mode is read-only, so `{}` cannot run; present the plan with the todo tool and ask the user to switch out of plan mode",
                            call.name
                        ),
                        is_error: true,
                    })
                } else if call.name == "ask_user" {
                    match self
                        .request_answer(call, &arguments, commands, events)
                        .await?
                    {
                        Answer::Received(text) => ToolExecution::Done(ToolOutcome {
                            output: text,
                            is_error: false,
                        }),
                        Answer::Cancel => ToolExecution::Cancelled,
                        Answer::Quit => {
                            record_interrupted_call(
                                messages,
                                session,
                                pruner,
                                events,
                                call,
                                &arguments,
                            )
                            .await?;
                            interrupt_remaining(
                                messages,
                                session,
                                pruner,
                                events,
                                &calls[index + 1..],
                            )
                            .await?;
                            return Ok(TurnOutcome::Quit);
                        }
                    }
                } else if call.name == "use_skill" {
                    let name = arguments
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .trim();
                    let outcome = if name.is_empty() {
                        ToolOutcome {
                            output: "error: use_skill needs a `name`".into(),
                            is_error: true,
                        }
                    } else {
                        match self.skills.load(name).await {
                            Ok(content) => ToolOutcome {
                                output: content,
                                is_error: false,
                            },
                            Err(error) => ToolOutcome {
                                output: error,
                                is_error: true,
                            },
                        }
                    };
                    ToolExecution::Done(outcome)
                } else if call.name == "spawn_agent" {
                    match self
                        .run_spawn_agent(&arguments, commands, events, queued)
                        .await?
                    {
                        subagent::SubagentResult::Report { outcome, usage } => {
                            if !usage.is_zero() {
                                let update = cost_update(usage, self.config.pricing, session_usd);
                                emit(events, AgentEvent::CostUpdate(update)).await?;
                            }
                            ToolExecution::Done(outcome)
                        }
                        subagent::SubagentResult::Cancelled => ToolExecution::Cancelled,
                        subagent::SubagentResult::Quit => {
                            record_interrupted_call(
                                messages,
                                session,
                                pruner,
                                events,
                                call,
                                &arguments,
                            )
                            .await?;
                            interrupt_remaining(
                                messages,
                                session,
                                pruner,
                                events,
                                &calls[index + 1..],
                            )
                            .await?;
                            return Ok(TurnOutcome::Quit);
                        }
                    }
                } else if call.name == "spawn_agents" {
                    match self
                        .run_spawn_agents_parallel(&arguments, commands, events, queued)
                        .await?
                    {
                        ParallelOutcome::Reports { text, usage } => {
                            if !usage.is_zero() {
                                let update = cost_update(usage, self.config.pricing, session_usd);
                                emit(events, AgentEvent::CostUpdate(update)).await?;
                            }
                            ToolExecution::Done(ToolOutcome {
                                output: text,
                                is_error: false,
                            })
                        }
                        ParallelOutcome::Rejected(reason) => ToolExecution::Done(ToolOutcome {
                            output: reason,
                            is_error: true,
                        }),
                        ParallelOutcome::Cancelled => ToolExecution::Cancelled,
                        ParallelOutcome::Quit => {
                            record_interrupted_call(
                                messages,
                                session,
                                pruner,
                                events,
                                call,
                                &arguments,
                            )
                            .await?;
                            interrupt_remaining(
                                messages,
                                session,
                                pruner,
                                events,
                                &calls[index + 1..],
                            )
                            .await?;
                            return Ok(TurnOutcome::Quit);
                        }
                    }
                } else {
                    match decide(self.current_mode(), &call.name, &arguments).await {
                        Decision::Allow => {
                            execute_with_cancel(&self.tools, call, commands, queued, events).await?
                        }
                        Decision::Reject(reason) => ToolExecution::Done(ToolOutcome {
                            output: reason,
                            is_error: true,
                        }),
                        Decision::AskUser => {
                            match self
                                .request_approval(call, &arguments, commands, events)
                                .await?
                            {
                                Approval::Allow => {
                                    execute_with_cancel(&self.tools, call, commands, queued, events)
                                        .await?
                                }
                                Approval::Deny(reason) => ToolExecution::Done(ToolOutcome {
                                    output: denied_by_user(reason),
                                    is_error: true,
                                }),
                                Approval::Cancel => ToolExecution::Cancelled,
                                Approval::Quit => {
                                    record_interrupted_call(
                                        messages,
                                        session,
                                        pruner,
                                        events,
                                        call,
                                        &arguments,
                                    )
                                    .await?;
                                    interrupt_remaining(
                                        messages,
                                        session,
                                        pruner,
                                        events,
                                        &calls[index + 1..],
                                    )
                                    .await?;
                                    return Ok(TurnOutcome::Quit);
                                }
                            }
                        }
                        Decision::AskApprover => {
                            match self
                                .request_approver(
                                    messages,
                                    call,
                                    &arguments,
                                    commands,
                                    events,
                                    session_usd,
                                )
                                .await?
                            {
                                Approval::Allow => {
                                    execute_with_cancel(&self.tools, call, commands, queued, events)
                                        .await?
                                }
                                Approval::Deny(_) => ToolExecution::Done(ToolOutcome {
                                    output: "denied by the approver; ask the user or propose a \
                                             smaller change"
                                        .into(),
                                    is_error: true,
                                }),
                                Approval::Cancel => ToolExecution::Cancelled,
                                Approval::Quit => {
                                    record_interrupted_call(
                                        messages,
                                        session,
                                        pruner,
                                        events,
                                        call,
                                        &arguments,
                                    )
                                    .await?;
                                    interrupt_remaining(
                                        messages,
                                        session,
                                        pruner,
                                        events,
                                        &calls[index + 1..],
                                    )
                                    .await?;
                                    return Ok(TurnOutcome::Quit);
                                }
                            }
                        }
                    }
                };
                let cancelled = matches!(execution, ToolExecution::Cancelled);
                let outcome = match execution {
                    ToolExecution::Done(outcome) => outcome,
                    ToolExecution::Cancelled => ToolOutcome {
                        output: "cancelled by user".into(),
                        is_error: true,
                    },
                    ToolExecution::Quit => {
                        record_interrupted_call(
                            messages,
                            session,
                            pruner,
                            events,
                            call,
                            &arguments,
                        )
                        .await?;
                        interrupt_remaining(
                            messages,
                            session,
                            pruner,
                            events,
                            &calls[index + 1..],
                        )
                        .await?;
                        return Ok(TurnOutcome::Quit);
                    }
                };

                emit(
                    events,
                    AgentEvent::ToolResult {
                        id: call.id.clone(),
                        name: call.name.clone(),
                        output: outcome.output.clone(),
                        is_error: outcome.is_error,
                    },
                )
                .await?;
                if call.name == "todo" && !outcome.is_error {
                    emit(events, AgentEvent::TodosUpdated { lines: self.tools.todo_lines() }).await?;
                }
                pruner.record(call, &arguments, &outcome.output, outcome.is_error);
                push_message(
                    messages,
                    session,
                    ChatMessage::tool(call.id.clone(), outcome.output),
                );
                if !outcome.is_error
                    && matches!(call.name.as_str(), "patch_file" | "create_file")
                {
                    // A file that was just created or edited must be visible in
                    // the map the model reads on the next request; defer the
                    // rebuild so it runs once per step, not once per tool call.
                    repo_map_dirty = true;
                }
                if cancelled {
                    interrupt_remaining(
                        messages,
                        session,
                        pruner,
                        events,
                        &calls[index + 1..],
                    )
                    .await?;
                    emit(events, AgentEvent::TurnDone).await?;
                    return Ok(TurnOutcome::Continue);
                }
            }
        }

        emit(
            events,
            AgentEvent::Error(format!(
                "tool step limit reached ({})",
                self.config.max_steps
            )),
        )
        .await?;
        emit(events, AgentEvent::TurnDone).await?;
        Ok(TurnOutcome::Continue)
    }

    /// Replaces the conversation with a model-written technical summary while
    /// preserving the system message (and therefore the repo map). Emits no
    /// completion event: callers decide what the client sees.
    async fn compact_messages(
        &self,
        messages: &mut Vec<ChatMessage>,
        events: &Sender<AgentEvent>,
        session_usd: &mut f64,
        pruner: &mut ContextPruner,
        session: &mut Option<Session>,
        commands: &mut Receiver<UserCommand>,
        queued: &mut VecDeque<UserCommand>,
    ) -> Result<CompactOutcome, AgentError> {
        let removed = messages
            .iter()
            .filter(|message| message.role != Role::System)
            .count();
        if removed == 0 {
            return Ok(CompactOutcome::Empty);
        }

        let system = messages
            .iter()
            .find(|message| message.role == Role::System)
            .cloned()
            .unwrap_or_else(|| ChatMessage::system(SYSTEM_PROMPT));
        // Flatten the transcript instead of replaying tool-call protocol
        // messages: providers validate tool history differently, and a plain
        // summary request must work even when the tool list is empty.
        let transcript = compaction_transcript(messages);
        let request_messages = vec![
            system.clone(),
            ChatMessage::user(format!(
                "Conversation transcript:\n{transcript}\n\n{COMPACTION_PROMPT}"
            )),
        ];
        let request = ChatRequest {
            messages: request_messages,
            tools: Vec::new(),
        };
        let mut stream = loop {
            tokio::select! {
                biased;
                result = self.provider.stream_chat(request.clone()) => {
                    break match result {
                        Ok(stream) => stream,
                        Err(error) => {
                            emit(events, AgentEvent::Error(format!("compact: {error}"))).await?;
                            return Ok(CompactOutcome::Failed);
                        }
                    };
                }
                command = commands.recv() => {
                    match command {
                        Some(UserCommand::Cancel) => return Ok(CompactOutcome::Cancelled),
                        Some(UserCommand::Quit) => {
                            queued.push_back(UserCommand::Quit);
                            return Ok(CompactOutcome::Quit);
                        }
                        Some(other) => queued.push_back(other),
                        None => return Err(AgentError::CommandClosed),
                    }
                }
            }
        };

        let mut summary = String::new();
        let mut usage = Usage::default();
        let mut stream_error = None;
        let mut cancelled = false;
        loop {
            tokio::select! {
                biased;
                command = commands.recv() => {
                    match command {
                        Some(UserCommand::Cancel) => {
                            cancelled = true;
                            break;
                        }
                        Some(UserCommand::Quit) => {
                            queued.push_back(UserCommand::Quit);
                            return Ok(CompactOutcome::Quit);
                        }
                        Some(other) => queued.push_back(other),
                        None => return Err(AgentError::CommandClosed),
                    }
                }
                item = stream.next() => {
                    let Some(item) = item else {
                        break;
                    };
                    match item {
                        Ok(LlmEvent::Delta(delta)) => summary.push_str(&delta),
                        Ok(LlmEvent::Thinking(_)) => {}
                        Ok(LlmEvent::ThinkingSignature(_)) => {}
                        Ok(LlmEvent::Usage(value)) => usage = usage.merge(value),
                        Ok(LlmEvent::Done) => break,
                        Ok(LlmEvent::ToolCallDelta { .. }) => {}
                        Err(error) => {
                            stream_error = Some(error);
                            break;
                        }
                    }
                }
            }
        }
        if cancelled {
            if !usage.is_zero() {
                let update = cost_update(usage, self.config.pricing, session_usd);
                emit(events, AgentEvent::CostUpdate(update)).await?;
            }
            return Ok(CompactOutcome::Cancelled);
        }
        if let Some(error) = stream_error {
            emit(events, AgentEvent::Error(format!("compact stream: {error}"))).await?;
            return Ok(CompactOutcome::Failed);
        }
        if !usage.is_zero() {
            let update = cost_update(usage, self.config.pricing, session_usd);
            emit(events, AgentEvent::CostUpdate(update)).await?;
        }

        let summary = summary.trim();
        if summary.is_empty() {
            emit(
                events,
                AgentEvent::Error("compact produced no summary".into()),
            )
            .await?;
            return Ok(CompactOutcome::Failed);
        }

        messages.clear();
        messages.push(system);
        messages.push(ChatMessage::user(format!(
            "{COMPACTED_SUMMARY_PREFIX}{summary}"
        )));
        if let Some(session) = session.as_ref() {
            let _ = session.append_compaction(summary, removed);
        }
        pruner.reset();
        Ok(CompactOutcome::Done {
            summary: summary.to_string(),
            removed,
        })
    }

    /// Manual `/compact`: replaces the conversation with a model-written
    /// summary and reports the result to the client.
    async fn compact(
        &self,
        messages: &mut Vec<ChatMessage>,
        events: &Sender<AgentEvent>,
        session_usd: &mut f64,
        pruner: &mut ContextPruner,
        session: &mut Option<Session>,
        commands: &mut Receiver<UserCommand>,
        queued: &mut VecDeque<UserCommand>,
    ) -> Result<(), AgentError> {
        let outcome = self
            .compact_messages(
                messages,
                events,
                session_usd,
                pruner,
                session,
                commands,
                queued,
            )
            .await?;
        let compacted = match outcome {
            CompactOutcome::Empty => AgentEvent::Compacted {
                summary: String::new(),
                removed: 0,
            },
            CompactOutcome::Done { summary, removed } => {
                AgentEvent::Compacted { summary, removed }
            }
            CompactOutcome::Quit => return Ok(()),
            CompactOutcome::Cancelled | CompactOutcome::Failed => {
                emit(events, AgentEvent::TurnDone).await?;
                return Ok(());
            }
        };
        emit(events, compacted).await?;
        emit(events, AgentEvent::TurnDone).await?;
        Ok(())
    }

    async fn request_approval(
        &self,
        call: &ToolCall,
        arguments: &Value,
        commands: &mut Receiver<UserCommand>,
        events: &Sender<AgentEvent>,
    ) -> Result<Approval, AgentError> {
        let diff = self.tools.preview_diff(&call.name, arguments).await;
        emit(
            events,
            AgentEvent::ApprovalRequired {
                id: call.id.clone(),
                tool: call.name.clone(),
                arguments: arguments.clone(),
                diff,
            },
        )
        .await?;

        loop {
            match commands.recv().await {
                Some(UserCommand::Approve {
                    id,
                    allowed,
                    reason,
                }) if id == call.id => {
                    return Ok(if allowed {
                        Approval::Allow
                    } else {
                        Approval::Deny(reason)
                    });
                }
                Some(UserCommand::Approve { .. }) => {
                    emit(events, AgentEvent::Error("approval id mismatch".into())).await?;
                }
                Some(UserCommand::SetPermissionMode(mode)) => {
                    self.mode
                        .store(mode.code(), std::sync::atomic::Ordering::Relaxed);
                    emit(events, AgentEvent::PermissionModeChanged { mode }).await?;
                    // The pending call may no longer be allowed under the
                    // new mode (for example switching to Plan).
                    match decide(mode, &call.name, arguments).await {
                        Decision::Allow => return Ok(Approval::Allow),
                        Decision::Reject(reason) => {
                            return Ok(Approval::Deny(Some(reason)));
                        }
                        Decision::AskUser | Decision::AskApprover => {}
                    }
                }
                Some(UserCommand::ShowTodos) => {
                    let lines = self.tools.todo_lines();
                    let text = if lines.is_empty() {
                        "todo list is empty".to_string()
                    } else {
                        lines.join("\n")
                    };
                    emit(events, AgentEvent::Notice(text)).await?;
                }
                Some(UserCommand::Prompt(_))
                | Some(UserCommand::Compact)
                | Some(UserCommand::Undo)
                | Some(UserCommand::Answer { .. }) => {
                    emit(
                        events,
                        AgentEvent::Error("approval pending; answer y/n".into()),
                    )
                    .await?;
                }
                Some(UserCommand::Quit) => return Ok(Approval::Quit),
                Some(UserCommand::Cancel) => return Ok(Approval::Cancel),
                None => return Err(AgentError::CommandClosed),
            }
        }
    }

    /// Asks the user one question through the client and returns their answer
    /// as the tool output. Mirrors `request_approval` but the reply is free
    /// text (or a picked option).
    async fn request_answer(
        &self,
        call: &ToolCall,
        arguments: &Value,
        commands: &mut Receiver<UserCommand>,
        events: &Sender<AgentEvent>,
    ) -> Result<Answer, AgentError> {
        let question = match arguments.get("question").and_then(Value::as_str) {
            Some(question) if !question.trim().is_empty() => question.trim().to_string(),
            _ => {
                return Ok(Answer::Received(
                    "error: ask_user needs a non-empty `question`".into(),
                ))
            }
        };
        let options = arguments
            .get("options")
            .and_then(Value::as_array)
            .map(|options| {
                options
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();

        emit(
            events,
            AgentEvent::QuestionRequired {
                id: call.id.clone(),
                question,
                options,
            },
        )
        .await?;

        loop {
            match commands.recv().await {
                Some(UserCommand::Answer { id, text }) if id == call.id => {
                    let text = text.trim();
                    return Ok(Answer::Received(if text.is_empty() {
                        "the user did not answer".into()
                    } else {
                        text.to_string()
                    }));
                }
                Some(UserCommand::Answer { .. }) => {
                    emit(events, AgentEvent::Error("question id mismatch".into())).await?;
                }
                Some(UserCommand::SetPermissionMode(mode)) => {
                    self.mode
                        .store(mode.code(), std::sync::atomic::Ordering::Relaxed);
                    emit(events, AgentEvent::PermissionModeChanged { mode }).await?;
                }
                Some(UserCommand::ShowTodos) => {
                    let lines = self.tools.todo_lines();
                    let text = if lines.is_empty() {
                        "todo list is empty".to_string()
                    } else {
                        lines.join("\n")
                    };
                    emit(events, AgentEvent::Notice(text)).await?;
                }
                Some(UserCommand::Prompt(_))
                | Some(UserCommand::Compact)
                | Some(UserCommand::Undo)
                | Some(UserCommand::Approve { .. }) => {
                    emit(
                        events,
                        AgentEvent::Error("question pending; answer first".into()),
                    )
                    .await?;
                }
                Some(UserCommand::Quit) => return Ok(Answer::Quit),
                Some(UserCommand::Cancel) => return Ok(Answer::Cancel),
                None => return Err(AgentError::CommandClosed),
            }
        }
    }

    /// Spawns a one-shot sub-agent for a `spawn_agent` tool call.
    async fn run_spawn_agent(
        &self,
        arguments: &Value,
        commands: &mut Receiver<UserCommand>,
        events: &Sender<AgentEvent>,
        queued: &mut VecDeque<UserCommand>,
    ) -> Result<subagent::SubagentResult, AgentError> {
        let Some(task) = arguments
            .get("task")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|task| !task.is_empty())
        else {
            return Ok(subagent::SubagentResult::Report {
                outcome: ToolOutcome {
                    output: "error: spawn_agent needs a non-empty `task`".into(),
                    is_error: true,
                },
                usage: Usage::default(),
            });
        };
        let readonly = arguments
            .get("readonly")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let name = arguments
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("sub-agent")
            .trim()
            .to_string();
        subagent::run(
            self.provider.clone(),
            &self.tools,
            self.current_mode(),
            &name,
            task,
            readonly,
            Some(commands),
            events,
            queued,
        )
        .await
    }

    /// Runs several sub-agents concurrently for a `spawn_agents` tool call.
    /// Cancellation aborts the whole batch; reports are merged in task order.
    async fn run_spawn_agents_parallel(
        &self,
        arguments: &Value,
        commands: &mut Receiver<UserCommand>,
        events: &Sender<AgentEvent>,
        queued: &mut VecDeque<UserCommand>,
    ) -> Result<ParallelOutcome, AgentError> {
        const MAX_PARALLEL: usize = 4;

        let Some(tasks) = arguments.get("tasks").and_then(Value::as_array) else {
            return Ok(ParallelOutcome::Rejected(
                "error: spawn_agents needs a `tasks` array".into(),
            ));
        };
        let mut specs = Vec::new();
        for value in tasks {
            let Some(task) = value
                .get("task")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|task| !task.is_empty())
            else {
                return Ok(ParallelOutcome::Rejected(
                    "error: every entry in `tasks` needs a non-empty `task`".into(),
                ));
            };
            specs.push((
                value
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("sub-agent")
                    .trim()
                    .to_string(),
                task.to_string(),
                value
                    .get("readonly")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
            ));
        }
        if specs.is_empty() {
            return Ok(ParallelOutcome::Rejected(
                "error: `tasks` is empty".into(),
            ));
        }
        if specs.len() > MAX_PARALLEL {
            return Ok(ParallelOutcome::Rejected(format!(
                "error: at most {MAX_PARALLEL} sub-agents may run in parallel"
            )));
        }

        let mut batch = tokio::task::JoinSet::new();
        for (index, (name, task, readonly)) in specs.iter().enumerate() {
            let provider = self.provider.clone();
            let tools = self.tools.clone();
            let mode = self.current_mode();
            let events = events.clone();
            let name = format!("{name}-{index}");
            let task = task.clone();
            let readonly = *readonly;
            batch.spawn(async move {
                let result =
                    subagent::run_detached(provider, tools, mode, name.clone(), task, readonly, events)
                        .await;
                (index, name, result)
            });
        }

        // Slot reports by their task index so merged output follows the
        // requested task order, not the order in which tasks happen to finish.
        let mut reports: std::collections::BTreeMap<usize, String> =
            std::collections::BTreeMap::new();
        let mut usage = Usage::default();
        let mut abandoned = 0usize;
        let outcome = loop {
            tokio::select! {
                biased;
                command = commands.recv() => {
                    match command {
                        Some(UserCommand::Cancel) => {
                            batch.shutdown().await;
                            break ParallelOutcome::Cancelled;
                        }
                        Some(UserCommand::Quit) => {
                            batch.shutdown().await;
                            break ParallelOutcome::Quit;
                        }
                        Some(other) => {
                            if let Some(other) =
                                self.apply_inline_command(other, events).await?
                            {
                                queued.push_back(other);
                            }
                        }
                        None => return Err(AgentError::CommandClosed),
                    }
                }
                finished_task = batch.join_next() => {
                    match finished_task {
                        Some(Ok((index, name, Ok(subagent::SubagentResult::Report { outcome, usage: part })))) => {
                            usage = usage.merge(part);
                            reports.insert(index, format!("== {name} ==\n{}", outcome.output));
                        }
                        // Aborted or errored tasks simply do not report.
                        Some(_) => abandoned += 1,
                        None => {}
                    }
                    if batch.is_empty() {
                        if reports.is_empty() {
                            break if abandoned > 0 {
                                ParallelOutcome::Cancelled
                            } else {
                                ParallelOutcome::Rejected(
                                    "error: all sub-agents failed to produce a report".into(),
                                )
                            };
                        }
                        break ParallelOutcome::Reports {
                            text: reports.into_values().collect::<Vec<_>>().join("\n\n"),
                            usage,
                        };
                    }
                }
            }
        };
        Ok(outcome)
    }

    /// Auto mode: a cheap model call reviews the pending action against the
    /// recent conversation. Escalates to the user when unsure or on error.
    async fn request_approver(
        &self,
        messages: &[ChatMessage],
        call: &ToolCall,
        arguments: &Value,
        commands: &mut Receiver<UserCommand>,
        events: &Sender<AgentEvent>,
        session_usd: &mut f64,
    ) -> Result<Approval, AgentError> {
        match approver::review(self.provider.as_ref(), messages, call, arguments).await {
            Ok((verdict, usage)) => {
                if !usage.is_zero() {
                    let update = cost_update(usage, self.config.pricing, session_usd);
                    emit(events, AgentEvent::CostUpdate(update)).await?;
                }
                Ok(match verdict {
                    approver::Verdict::Allow => Approval::Allow,
                    approver::Verdict::Deny => Approval::Deny(None),
                    approver::Verdict::Escalate => {
                        self.request_approval(call, arguments, commands, events)
                            .await?
                    }
                })
            }
            Err(error) => {
                emit(events, AgentEvent::Error(format!("approver: {error}"))).await?;
                self.request_approval(call, arguments, commands, events)
                    .await
            }
        }
    }
}

#[derive(Debug, Default)]
struct PartialCall {
    id: String,
    name: String,
    arguments: String,
}

/// Fallback ids for providers that omit tool-call ids. The per-stream delta
/// index restarts at zero each step, so it cannot be used directly without
/// colliding with earlier calls in the persisted history.
static NEXT_FALLBACK_CALL_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

fn assemble_calls(partials: BTreeMap<usize, PartialCall>) -> Result<Vec<ToolCall>, String> {
    partials
        .into_iter()
        .map(|(index, partial)| {
            if partial.name.is_empty() {
                return Err(format!("tool call {index} has no name"));
            }
            Ok(ToolCall {
                id: if partial.id.is_empty() {
                    format!(
                        "call_{}",
                        NEXT_FALLBACK_CALL_ID
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    )
                } else {
                    partial.id
                },
                name: partial.name,
                arguments: if partial.arguments.is_empty() {
                    "{}".into()
                } else {
                    partial.arguments
                },
            })
        })
        .collect()
}

fn compaction_transcript(messages: &[ChatMessage]) -> String {
    let mut transcript = String::new();
    for message in messages {
        match message.role {
            Role::System => {}
            Role::User => {
                transcript.push_str("User:\n");
                transcript.push_str(message.content.as_deref().unwrap_or_default());
                transcript.push_str("\n\n");
            }
            Role::Assistant => {
                if let Some(text) = &message.content {
                    if !text.is_empty() {
                        transcript.push_str("Assistant:\n");
                        transcript.push_str(text);
                        transcript.push_str("\n\n");
                    }
                }
                for call in &message.tool_calls {
                    transcript.push_str(&format!(
                        "Assistant tool call {} {}({})\n",
                        call.id, call.name, call.arguments
                    ));
                }
                if !message.tool_calls.is_empty() {
                    transcript.push('\n');
                }
            }
            Role::Tool => {
                transcript.push_str(&format!(
                    "Tool result {}:\n{}\n\n",
                    message.tool_call_id.as_deref().unwrap_or("?"),
                    message.content.as_deref().unwrap_or_default()
                ));
            }
        }
    }
    transcript
}

fn record_message(session: &mut Option<Session>, message: &ChatMessage) {
    if let Some(session) = session.as_ref() {
        // Session persistence is best-effort: a read-only workspace must not
        // stop the agent loop.
        let _ = session.append_message(message);
    }
}

fn push_message(
    messages: &mut Vec<ChatMessage>,
    session: &mut Option<Session>,
    message: ChatMessage,
) {
    record_message(session, &message);
    messages.push(message);
}

/// Rebuilds the repo map and rewrites the system message in place, so files
/// created or edited during the session show up in the map the model reads.
/// The walk runs on a blocking thread; on a join failure the existing system
/// message is left untouched rather than dropping the map.
async fn refresh_system_repo_map(
    messages: &mut [ChatMessage],
    workspace: &std::path::Path,
    repo_map_tokens: usize,
    instructions: &str,
) {
    let workspace_owned = workspace.to_path_buf();
    let Ok(repo_map_text) = tokio::task::spawn_blocking(move || {
        RepoMap::build(&workspace_owned, repo_map_tokens)
            .text()
            .to_owned()
    })
    .await
    else {
        return;
    };
    let Some(system) = messages
        .iter_mut()
        .find(|message| message.role == Role::System)
    else {
        return;
    };
    system.content = Some(system_message_with_repo_map(
        workspace,
        &repo_map_text,
        instructions,
    ));
}

/// Best-effort context window (in tokens) for a model name. Families are
/// matched on the last path segment, so vendor-prefixed ids
/// (`deepseek-ai/deepseek-v4-flash`, `models/gemini-2.5-flash`) and dated
/// snapshots resolve like their base model. Unknown models fall back to
/// [`DEFAULT_CONTEXT_WINDOW`]; `GONKA_CONTEXT_WINDOW` overrides the result.
pub fn context_window_for_model(model: &str) -> usize {
    let name = model.trim().to_ascii_lowercase();
    let name = name.rsplit('/').next().unwrap_or(&name);
    if name.starts_with("gpt-4.1") {
        return 1_047_576;
    }
    if name.starts_with("gpt-5") {
        return 400_000;
    }
    if name.starts_with("o1") || name.starts_with("o3") || name.starts_with("o4") {
        return 200_000;
    }
    if name.starts_with("gpt-3.5") {
        return 16_385;
    }
    if name.starts_with("gpt-4") {
        return 128_000;
    }
    if name.starts_with("claude") {
        return 200_000;
    }
    if name.starts_with("gemini-1.5-pro") {
        return 2_097_152;
    }
    if name.starts_with("gemini") {
        return 1_048_576;
    }
    if name.starts_with("deepseek")
        || name.starts_with("qwen")
        || name.starts_with("llama")
        || name.starts_with("kimi")
        || name.starts_with("moonshot")
        || name.starts_with("glm")
        || name.starts_with("grok")
    {
        return 128_000;
    }
    if name.starts_with("mistral") || name.starts_with("mixtral") {
        return 32_768;
    }
    DEFAULT_CONTEXT_WINDOW
}

fn cost_update(usage: Usage, pricing: Pricing, session_usd: &mut f64) -> CostUpdate {
    let request_usd = (usage.input_tokens as f64 * pricing.input_per_million
        + usage.cache_read_input_tokens as f64 * pricing.cache_read_per_million
        + usage.cache_creation_input_tokens as f64 * pricing.cache_write_per_million
        + usage.output_tokens as f64 * pricing.output_per_million)
        / 1_000_000.0;
    *session_usd += request_usd;
    CostUpdate {
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        cache_read_input_tokens: usage.cache_read_input_tokens,
        cache_creation_input_tokens: usage.cache_creation_input_tokens,
        request_usd,
        session_usd: *session_usd,
    }
}

async fn emit(events: &Sender<AgentEvent>, event: AgentEvent) -> Result<(), AgentError> {
    events.send(event).await.map_err(|_| AgentError::EventClosed)
}

/// Outcome of one model request, before the agent decides whether to retry.
enum StepResult {
    Complete {
        text: String,
        thinking: String,
        thinking_signature: String,
        partial_calls: BTreeMap<usize, PartialCall>,
        usage: Option<Usage>,
    },
    Cancelled {
        text: String,
        thinking: String,
    },
    Failed {
        error: LlmError,
        text: String,
        thinking: String,
    },
    Quit,
}

enum RetryWait {
    Elapsed,
    Cancel,
    Quit,
}

/// Sleeps before a retry while still honoring cancel/quit commands.
async fn retry_backoff(
    attempt: usize,
    commands: &mut Receiver<UserCommand>,
    queued: &mut VecDeque<UserCommand>,
) -> Result<RetryWait, AgentError> {
    let delay = Duration::from_millis(
        RETRY_BASE_DELAY_MS
            .saturating_mul(1u64 << attempt.min(4))
            .min(RETRY_MAX_DELAY_MS),
    );
    retry_delay(delay, commands, queued).await
}

/// Waits `delay` before a retry while still honoring cancel/quit commands.
async fn retry_delay(
    delay: Duration,
    commands: &mut Receiver<UserCommand>,
    queued: &mut VecDeque<UserCommand>,
) -> Result<RetryWait, AgentError> {
    let deadline = Instant::now() + delay;
    loop {
        tokio::select! {
            biased;
            _ = sleep_until(deadline) => return Ok(RetryWait::Elapsed),
            command = commands.recv() => {
                match command {
                    Some(UserCommand::Cancel) => return Ok(RetryWait::Cancel),
                    Some(UserCommand::Quit) => return Ok(RetryWait::Quit),
                    Some(other) => queued.push_back(other),
                    None => return Err(AgentError::CommandClosed),
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnOutcome {
    Continue,
    Quit,
}

/// Automatic compaction state for one session: the prompt tokens of the last
/// request and the percent threshold that triggers the next attempt. A
/// successful compaction resets the ladder; a failed one climbs it so a
/// context that stays full does not retry on every step.
#[derive(Debug, Clone, Copy)]
struct AutoCompact {
    prompt_tokens: u64,
    threshold: u8,
}

impl AutoCompact {
    const LADDER: [u8; 3] = [85, 90, 95];

    fn new() -> Self {
        Self {
            prompt_tokens: 0,
            threshold: Self::LADDER[0],
        }
    }

    fn record(&mut self, usage: &Usage) {
        self.prompt_tokens = u64::from(usage.input_tokens)
            + u64::from(usage.cache_read_input_tokens)
            + u64::from(usage.cache_creation_input_tokens);
    }

    fn percent(&self, context_window: usize) -> u8 {
        if context_window == 0 || self.prompt_tokens == 0 {
            return 0;
        }
        let percent = self.prompt_tokens as f64 / context_window as f64 * 100.0;
        percent.round().clamp(0.0, 100.0) as u8
    }

    fn due(&self, context_window: usize) -> bool {
        self.prompt_tokens > 0 && self.percent(context_window) >= self.threshold
    }

    fn compacted(&mut self) {
        self.prompt_tokens = 0;
        self.threshold = Self::LADDER[0];
    }

    fn retry(&mut self) {
        self.threshold = match Self::LADDER.iter().position(|rung| *rung > self.threshold) {
            Some(index) => Self::LADDER[index],
            None => u8::MAX,
        };
    }
}

/// How `Agent::compact_messages` ended.
enum CompactOutcome {
    /// Nothing to compact: the conversation holds no non-system messages.
    Empty,
    Cancelled,
    /// The user quit; `Quit` is queued for the outer loop.
    Quit,
    /// The summary request failed; an `AgentEvent::Error` was already emitted.
    Failed,
    Done { summary: String, removed: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Approval {
    Allow,
    Deny(Option<String>),
    Cancel,
    Quit,
}

enum Answer {
    Received(String),
    Cancel,
    Quit,
}

#[derive(Debug)]
enum ToolExecution {
    Done(ToolOutcome),
    Cancelled,
    Quit,
}

/// How a parallel sub-agent batch ended.
enum ParallelOutcome {
    Reports { text: String, usage: Usage },
    Rejected(String),
    Cancelled,
    Quit,
}

/// Records a synthetic tool result when the user quits while a call is
/// pending. Without it the persisted transcript ends in a dangling
/// `tool_use`, which providers reject on the next resume.
async fn record_interrupted_call(
    messages: &mut Vec<ChatMessage>,
    session: &mut Option<Session>,
    pruner: &mut ContextPruner,
    events: &Sender<AgentEvent>,
    call: &ToolCall,
    arguments: &Value,
) -> Result<(), AgentError> {
    let output = "interrupted by user".to_string();
    emit(
        events,
        AgentEvent::ToolResult {
            id: call.id.clone(),
            name: call.name.clone(),
            output: output.clone(),
            is_error: true,
        },
    )
    .await?;
    pruner.record(call, arguments, &output, true);
    push_message(messages, session, ChatMessage::tool(call.id.clone(), output));
    Ok(())
}

/// Records interrupted results for every remaining call in a batch. Without
/// this the assistant message keeps tool calls that never get a result, and
/// the next provider request rejects the transcript.
async fn interrupt_remaining(
    messages: &mut Vec<ChatMessage>,
    session: &mut Option<Session>,
    pruner: &mut ContextPruner,
    events: &Sender<AgentEvent>,
    calls: &[ToolCall],
) -> Result<(), AgentError> {
    for call in calls {
        record_interrupted_call(messages, session, pruner, events, call, &Value::Null).await?;
    }
    Ok(())
}

/// Normalizes a model-written session title: one line, no wrapping quotes or
/// trailing punctuation, collapsed whitespace and a hard length cap.
fn clean_title(raw: &str) -> String {
    let first = raw.lines().next().unwrap_or_default().trim();
    let unquoted = first.trim_matches(|character| {
        matches!(character, '"' | '\'' | '`' | '“' | '”' | '‘' | '’')
    });
    let trimmed = unquoted
        .trim_end_matches(|character: char| matches!(character, '.' | '!' | ':' | ';' | ','))
        .trim();
    let collapsed = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed.chars().take(60).collect()
}

/// Tool output for a user denial, preserving an optional reason so the model
/// can adjust its plan instead of retrying the same call.
fn denied_by_user(reason: Option<String>) -> String {
    match reason
        .map(|reason| reason.trim().to_string())
        .filter(|reason| !reason.is_empty())
    {
        Some(reason) => format!("denied by user: {reason}"),
        None => "denied by user".into(),
    }
}

/// Builds the assistant message, preserving reasoning text and its signature
/// so Anthropic extended thinking can be replayed on the next request.
fn assistant_with_thinking(
    text: String,
    thinking: &str,
    thinking_signature: &str,
    tool_calls: Vec<ToolCall>,
) -> ChatMessage {
    let mut message = ChatMessage::assistant(text, tool_calls);
    if !thinking.is_empty() {
        message.thinking = Some(thinking.to_string());
        message.thinking_signature = (!thinking_signature.is_empty()).then_some(thinking_signature.to_string());
    }
    message
}

async fn execute_with_cancel(
    tools: &ToolRegistry,
    call: &ToolCall,
    commands: &mut Receiver<UserCommand>,
    queued: &mut VecDeque<UserCommand>,
    events: &Sender<AgentEvent>,
) -> Result<ToolExecution, AgentError> {
    if call.name != "exec" {
        return Ok(ToolExecution::Done(tools.execute(call).await));
    }
    // Forward incremental exec output to the client while the command runs;
    // the sender drops when the execution future finishes, ending the task.
    let (progress_tx, mut progress_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let forwarder = tokio::spawn({
        let id = call.id.clone();
        let events = events.clone();
        async move {
            while let Some(chunk) = progress_rx.recv().await {
                if events
                    .send(AgentEvent::ToolOutput { id: id.clone(), chunk })
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }
    });
    // Pin the execution future across loop iterations: re-creating it inside
    // `select!` would abort and restart the running command on each new
    // command, duplicating side effects.
    let mut execution = Box::pin(tools.execute_with_progress(call, progress_tx));
    let outcome = loop {
        tokio::select! {
            biased;
            outcome = &mut execution => break outcome,
            command = commands.recv() => {
                match command {
                    Some(UserCommand::Cancel) => return Ok(ToolExecution::Cancelled),
                    Some(UserCommand::Quit) => return Ok(ToolExecution::Quit),
                    Some(other) => queued.push_back(other),
                    None => return Err(AgentError::CommandClosed),
                }
            }
        }
    };
    let _ = forwarder.await;
    Ok(ToolExecution::Done(outcome))
}
#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::{Path, PathBuf},
        sync::{
            atomic::{AtomicU64, Ordering},
            Arc, Mutex,
        },
        time::{SystemTime, UNIX_EPOCH},
    };

    use futures_util::stream;
    use tokio::{
        sync::mpsc,
        time::{sleep, timeout, Duration},
    };

    use super::*;
    use crate::llm::{LlmError, LlmFuture, LlmStream, Role};
    use crate::session::SessionManager;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "gonka-code-agent-test-{}-{stamp}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct TestProvider {
        tool: &'static str,
        arguments: &'static str,
    }

    /// Plays back scripted response sets, one per `stream_chat` call. Used
    /// for flows that touch more than one model request (sub-agents, the
    /// auto-mode approver).
    struct ScriptedProvider {
        responses: Mutex<Vec<Vec<LlmEvent>>>,
    }

    impl ScriptedProvider {
        fn new(responses: Vec<Vec<LlmEvent>>) -> Self {
            Self {
                responses: Mutex::new(responses),
            }
        }
    }

    impl LlmProvider for ScriptedProvider {
        fn name(&self) -> &str {
            "scripted"
        }

        fn model(&self) -> &str {
            "scripted"
        }

        fn stream_chat<'a>(&'a self, _request: ChatRequest) -> LlmFuture<'a> {
            let mut responses = self.responses.lock().unwrap();
            let events = if responses.is_empty() {
                vec![LlmEvent::Delta("done".into()), LlmEvent::Done]
            } else {
                responses.remove(0)
            };
            Box::pin(async move {
                let output: LlmStream =
                    Box::pin(stream::iter(events.into_iter().map(Ok::<_, LlmError>)));
                Ok(output)
            })
        }
    }

    impl LlmProvider for TestProvider {
        fn name(&self) -> &str {
            "test"
        }

        fn model(&self) -> &str {
            "test"
        }

        fn stream_chat<'a>(&'a self, request: ChatRequest) -> LlmFuture<'a> {
            let finished = request
                .messages
                .last()
                .map(|message| message.role == Role::Tool)
                .unwrap_or(false);
            let events = if finished {
                vec![
                    LlmEvent::Delta("done".into()),
                    LlmEvent::Usage(Usage {
                        input_tokens: 12,
                        output_tokens: 2,
                        ..Usage::default()
                    }),
                    LlmEvent::Done,
                ]
            } else {
                vec![
                    LlmEvent::ToolCallDelta {
                        index: 0,
                        id: Some("call_1".into()),
                        name: Some(self.tool.into()),
                        arguments: Some(self.arguments.into()),
                    },
                    LlmEvent::Usage(Usage {
                        input_tokens: 10,
                        output_tokens: 1,
                        ..Usage::default()
                    }),
                    LlmEvent::Done,
                ]
            };

            Box::pin(async move {
                let output: LlmStream =
                    Box::pin(stream::iter(events.into_iter().map(Ok::<_, LlmError>)));
                Ok(output)
            })
        }
    }

    fn spawn_agent(
        provider: TestProvider,
        dir: &TestDir,
        yolo: bool,
    ) -> (
        mpsc::Sender<UserCommand>,
        mpsc::Receiver<AgentEvent>,
        tokio::task::JoinHandle<Result<(), AgentError>>,
    ) {
        let mut config = AgentConfig::new(dir.path());
        config.mode = if yolo {
            PermissionMode::Yolo
        } else {
            PermissionMode::Ask
        };
        let agent = Agent::new(Arc::new(provider), config).unwrap();
        let (commands, command_rx) = mpsc::channel(8);
        let (event_tx, events) = mpsc::channel(32);
        let task = tokio::spawn(agent.run(command_rx, event_tx));
        (commands, events, task)
    }

    async fn next_event(events: &mut mpsc::Receiver<AgentEvent>) -> AgentEvent {
        timeout(Duration::from_secs(5), events.recv())
            .await
            .expect("agent timed out")
            .expect("agent event channel closed")
    }

    async fn until_done(events: &mut mpsc::Receiver<AgentEvent>) -> Vec<AgentEvent> {
        let mut seen = Vec::new();
        loop {
            let event = next_event(events).await;
            let done = matches!(&event, AgentEvent::TurnDone);
            seen.push(event);
            if done {
                break;
            }
        }
        seen
    }

    fn has_tool_result(events: &[AgentEvent], expected: &str, is_error: bool) -> bool {
        events.iter().any(|event| {
            matches!(
                event,
                AgentEvent::ToolResult {
                    output,
                    is_error: actual,
                    ..
                } if output == expected && *actual == is_error
            )
        })
    }

    #[tokio::test]
    async fn read_tool_runs_without_approval() {
        let dir = TestDir::new();
        fs::write(dir.path().join("a.txt"), "one\ntwo\n").unwrap();
        let (commands, mut events, task) = spawn_agent(
            TestProvider {
                tool: "read_lines",
                arguments: r#"{"path":"a.txt","start":2,"end":2}"#,
            },
            &dir,
            false,
        );

        commands
            .send(UserCommand::Prompt("read the second line".into()))
            .await
            .unwrap();
        let seen = until_done(&mut events).await;

        assert!(has_tool_result(&seen, "a.txt · lines 2-2 of 2\n2 | two", false));
        assert!(seen
            .iter()
            .any(|event| matches!(event, AgentEvent::TokenStream(text) if text == "done")));
        assert!(!seen
            .iter()
            .any(|event| matches!(event, AgentEvent::ApprovalRequired { .. })));

        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn patch_waits_for_approval_and_applies() {
        let dir = TestDir::new();
        fs::write(dir.path().join("a.txt"), "x").unwrap();
        let (commands, mut events, task) = spawn_agent(
            TestProvider {
                tool: "patch_file",
                arguments: r#"{"path":"a.txt","search":"x","replace":"y"}"#,
            },
            &dir,
            false,
        );

        commands
            .send(UserCommand::Prompt("patch it".into()))
            .await
            .unwrap();

        let mut seen = Vec::new();
        let approval_id = loop {
            let event = next_event(&mut events).await;
            match &event {
                AgentEvent::ApprovalRequired { id, tool, .. } => {
                    assert_eq!(tool, "patch_file");
                    let id = id.clone();
                    seen.push(event);
                    break id;
                }
                AgentEvent::TurnDone => panic!("turn ended before approval"),
                _ => seen.push(event),
            }
        };
        assert_eq!(fs::read_to_string(dir.path().join("a.txt")).unwrap(), "x");

        commands
            .send(UserCommand::Approve {
                id: approval_id,
                allowed: true,
                reason: None,
            })
            .await
            .unwrap();
        seen.extend(until_done(&mut events).await);

        assert!(has_tool_result(&seen, "ok (1 patch applied to a.txt)", false));
        assert_eq!(fs::read_to_string(dir.path().join("a.txt")).unwrap(), "y");

        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn denied_patch_is_not_applied() {
        let dir = TestDir::new();
        fs::write(dir.path().join("a.txt"), "x").unwrap();
        let (commands, mut events, task) = spawn_agent(
            TestProvider {
                tool: "patch_file",
                arguments: r#"{"path":"a.txt","search":"x","replace":"y"}"#,
            },
            &dir,
            false,
        );

        commands
            .send(UserCommand::Prompt("patch it".into()))
            .await
            .unwrap();

        let mut seen = Vec::new();
        loop {
            let event = next_event(&mut events).await;
            match &event {
                AgentEvent::ApprovalRequired { id, .. } => {
                    let id = id.clone();
                    seen.push(event);
                    commands
                        .send(UserCommand::Approve {
                            id,
                            allowed: false,
                            reason: Some("keep the public API stable".into()),
                        })
                        .await
                        .unwrap();
                    break;
                }
                AgentEvent::TurnDone => panic!("turn ended before approval"),
                _ => seen.push(event),
            }
        }
        seen.extend(until_done(&mut events).await);

        assert!(has_tool_result(
            &seen,
            "denied by user: keep the public API stable",
            true
        ));
        assert_eq!(fs::read_to_string(dir.path().join("a.txt")).unwrap(), "x");

        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn auto_approve_skips_prompt() {
        let dir = TestDir::new();
        fs::write(dir.path().join("a.txt"), "x").unwrap();
        let (commands, mut events, task) = spawn_agent(
            TestProvider {
                tool: "patch_file",
                arguments: r#"{"path":"a.txt","search":"x","replace":"y"}"#,
            },
            &dir,
            true,
        );

        commands
            .send(UserCommand::Prompt("patch it".into()))
            .await
            .unwrap();
        let seen = until_done(&mut events).await;

        assert!(has_tool_result(&seen, "ok (1 patch applied to a.txt)", false));
        assert!(!seen
            .iter()
            .any(|event| matches!(event, AgentEvent::ApprovalRequired { .. })));
        assert_eq!(fs::read_to_string(dir.path().join("a.txt")).unwrap(), "y");

        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn yolo_rejects_destructive_commands_without_approval() {
        let dir = TestDir::new();
        let (commands, mut events, task) = spawn_agent(
            TestProvider {
                tool: "exec",
                arguments: r#"{"cmd":"rm -rf /"}"#,
            },
            &dir,
            true,
        );

        commands
            .send(UserCommand::Prompt("clean up".into()))
            .await
            .unwrap();
        let seen = until_done(&mut events).await;

        assert!(seen.iter().any(|event| matches!(
            event,
            AgentEvent::ToolResult { output, is_error: true, .. }
                if output.contains("refused")
        )));
        assert!(!seen
            .iter()
            .any(|event| matches!(event, AgentEvent::ApprovalRequired { .. })));

        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn accept_edits_applies_patches_but_still_asks_for_commands() {
        let dir = TestDir::new();
        fs::write(dir.path().join("a.txt"), "x").unwrap();
        let mut config = AgentConfig::new(dir.path());
        config.mode = PermissionMode::AcceptEdits;
        let provider = TestProvider {
            tool: "patch_file",
            arguments: r#"{"path":"a.txt","search":"x","replace":"y"}"#,
        };
        let agent = Agent::new(Arc::new(provider), config).unwrap();
        let (commands, command_rx) = mpsc::channel(8);
        let (event_tx, mut events) = mpsc::channel(32);
        let task = tokio::spawn(agent.run(command_rx, event_tx));

        commands
            .send(UserCommand::Prompt("patch it".into()))
            .await
            .unwrap();
        let seen = until_done(&mut events).await;

        assert!(has_tool_result(&seen, "ok (1 patch applied to a.txt)", false));
        assert!(!seen
            .iter()
            .any(|event| matches!(event, AgentEvent::ApprovalRequired { .. })));
        assert_eq!(fs::read_to_string(dir.path().join("a.txt")).unwrap(), "y");

        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();
    }

    struct PendingProvider;

    impl LlmProvider for PendingProvider {
        fn name(&self) -> &str {
            "pending"
        }

        fn model(&self) -> &str {
            "pending"
        }

        fn stream_chat<'a>(&'a self, _request: ChatRequest) -> LlmFuture<'a> {
            Box::pin(async {
                let output: LlmStream = Box::pin(stream::pending::<Result<LlmEvent, LlmError>>());
                Ok(output)
            })
        }
    }

    #[tokio::test]
    async fn cancel_stops_a_pending_model_stream() {
        let dir = TestDir::new();
        let agent = Agent::new(Arc::new(PendingProvider), AgentConfig::new(dir.path())).unwrap();
        let (commands, command_rx) = mpsc::channel(8);
        let (event_tx, mut events) = mpsc::channel(32);
        let task = tokio::spawn(agent.run(command_rx, event_tx));

        commands
            .send(UserCommand::Prompt("hello".into()))
            .await
            .unwrap();
        sleep(Duration::from_millis(20)).await;
        commands.send(UserCommand::Cancel).await.unwrap();

        assert!(matches!(next_event(&mut events).await, AgentEvent::TurnDone));
        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();
    }

    /// A long-running command so a quit can race the execution.
    fn long_exec_arguments() -> &'static str {
        if cfg!(windows) {
            r#"{"cmd":"ping -n 8 127.0.0.1 > NUL"}"#
        } else {
            r#"{"cmd":"sleep 8"}"#
        }
    }

    #[tokio::test]
    async fn quit_during_exec_records_a_tool_result() {
        let dir = TestDir::new();
        let (commands, mut events, task) = spawn_agent(
            TestProvider {
                tool: "exec",
                arguments: long_exec_arguments(),
            },
            &dir,
            true,
        );

        commands
            .send(UserCommand::Prompt("run it".into()))
            .await
            .unwrap();
        loop {
            let event = next_event(&mut events).await;
            if matches!(event, AgentEvent::ToolCall { .. }) {
                break;
            }
        }
        // Give the command time to actually start.
        sleep(Duration::from_millis(300)).await;
        commands.send(UserCommand::Quit).await.unwrap();

        task.await.unwrap().unwrap();
        let mut seen = Vec::new();
        while let Ok(event) = events.try_recv() {
            seen.push(event);
        }
        assert!(has_tool_result(&seen, "interrupted by user", true));
    }

    #[tokio::test]
    async fn quit_during_approval_records_a_tool_result() {
        let dir = TestDir::new();
        fs::write(dir.path().join("a.txt"), "x").unwrap();
        let (commands, mut events, task) = spawn_agent(
            TestProvider {
                tool: "patch_file",
                arguments: r#"{"path":"a.txt","search":"x","replace":"y"}"#,
            },
            &dir,
            false,
        );

        commands
            .send(UserCommand::Prompt("patch it".into()))
            .await
            .unwrap();
        loop {
            let event = next_event(&mut events).await;
            if matches!(event, AgentEvent::ApprovalRequired { .. }) {
                break;
            }
        }
        commands.send(UserCommand::Quit).await.unwrap();

        task.await.unwrap().unwrap();
        let mut seen = Vec::new();
        while let Ok(event) = events.try_recv() {
            seen.push(event);
        }
        assert!(has_tool_result(&seen, "interrupted by user", true));
    }

    #[tokio::test]
    async fn quitting_a_tool_batch_records_every_call() {
        let dir = TestDir::new();
        fs::write(dir.path().join("a.txt"), "x").unwrap();
        let provider = ScriptedProvider::new(vec![vec![
            LlmEvent::ToolCallDelta {
                index: 0,
                id: Some("c1".into()),
                name: Some("patch_file".into()),
                arguments: Some(r#"{"path":"a.txt","search":"x","replace":"y"}"#.into()),
            },
            LlmEvent::ToolCallDelta {
                index: 1,
                id: Some("c2".into()),
                name: Some("patch_file".into()),
                arguments: Some(r#"{"path":"a.txt","search":"y","replace":"z"}"#.into()),
            },
            LlmEvent::Done,
        ]]);
        let agent = Agent::new(Arc::new(provider), AgentConfig::new(dir.path())).unwrap();
        let (commands, command_rx) = mpsc::channel(8);
        let (event_tx, mut events) = mpsc::channel(32);
        let task = tokio::spawn(agent.run(command_rx, event_tx));

        commands
            .send(UserCommand::Prompt("patch it twice".into()))
            .await
            .unwrap();
        loop {
            let event = next_event(&mut events).await;
            if matches!(event, AgentEvent::ApprovalRequired { .. }) {
                break;
            }
        }
        commands.send(UserCommand::Quit).await.unwrap();

        task.await.unwrap().unwrap();
        let mut seen = Vec::new();
        while let Ok(event) = events.try_recv() {
            seen.push(event);
        }
        let interrupted = seen
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    AgentEvent::ToolResult {
                        output,
                        is_error: true,
                        ..
                    } if output == "interrupted by user"
                )
            })
            .count();
        // Both calls in the batch must get a result, otherwise the next
        // provider request rejects the transcript.
        assert_eq!(interrupted, 2);
    }

    #[tokio::test]
    async fn queued_prompt_does_not_restart_a_running_exec() {
        let dir = TestDir::new();
        let marker = dir.path().join("marker.txt");
        // Appends the marker, then keeps running so the queued prompt below
        // arrives while the exec is still in flight. Forward slashes keep
        // the path valid inside the JSON arguments.
        let marker = marker.to_string_lossy().replace('\\', "/");
        let tail = if cfg!(windows) {
            "ping -n 2 127.0.0.1 > NUL"
        } else {
            "sleep 2"
        };
        let arguments = format!(r#"{{"cmd":"echo ran>> {marker} && {tail}"}}"#);
        let arguments: &'static str = Box::leak(arguments.into_boxed_str());
        let (commands, mut events, task) = spawn_agent(
            TestProvider { tool: "exec", arguments },
            &dir,
            true,
        );

        commands
            .send(UserCommand::Prompt("run it".into()))
            .await
            .unwrap();
        loop {
            let event = next_event(&mut events).await;
            if matches!(event, AgentEvent::ToolCall { .. }) {
                break;
            }
        }
        // Arrives while the exec is still running; with a re-created future
        // the command would be dropped and run twice.
        commands
            .send(UserCommand::Prompt("queued".into()))
            .await
            .unwrap();
        let _ = until_done(&mut events).await;
        let _ = until_done(&mut events).await;
        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();

        let contents = fs::read_to_string(&marker).unwrap();
        assert_eq!(contents.lines().count(), 2, "each exec must run exactly once");
    }

    struct SummaryProvider {
        requests: Arc<Mutex<Vec<ChatRequest>>>,
    }

    impl LlmProvider for SummaryProvider {
        fn name(&self) -> &str {
            "summary-test"
        }

        fn model(&self) -> &str {
            "summary-test"
        }

        fn stream_chat<'a>(&'a self, request: ChatRequest) -> LlmFuture<'a> {
            self.requests.lock().unwrap().push(request.clone());
            let last = request
                .messages
                .last()
                .and_then(|message| message.content.clone())
                .unwrap_or_default();
            let text = if last.contains("Summarize the conversation") {
                "summary: did work".to_string()
            } else {
                format!("reply: {last}")
            };
            Box::pin(async move {
                let events = vec![
                    LlmEvent::Delta(text),
                    LlmEvent::Usage(Usage {
                        input_tokens: 5,
                        output_tokens: 3,
                        ..Usage::default()
                    }),
                    LlmEvent::Done,
                ];
                let output: LlmStream =
                    Box::pin(stream::iter(events.into_iter().map(Ok::<_, LlmError>)));
                Ok(output)
            })
        }
    }

    #[tokio::test]
    async fn compact_resets_context_but_keeps_system_and_session_replay() {
        let dir = TestDir::new();
        let manager = SessionManager::new(dir.path());
        let session = manager.create();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let provider = SummaryProvider {
            requests: requests.clone(),
        };

        let config = AgentConfig::new(dir.path());
        let agent = Agent::new(Arc::new(provider), config).unwrap();
        let (commands, command_rx) = mpsc::channel(8);
        let (event_tx, mut events) = mpsc::channel(32);
        let task = tokio::spawn(agent.run_with_session(
            command_rx,
            event_tx,
            Some(session),
            Vec::new(),
        ));

        commands
            .send(UserCommand::Prompt("hello".into()))
            .await
            .unwrap();
        let seen = until_done(&mut events).await;
        assert!(seen
            .iter()
            .any(|event| matches!(event, AgentEvent::TokenStream(text) if text == "reply: hello")));

        commands.send(UserCommand::Compact).await.unwrap();
        let (summary, removed) = loop {
            match next_event(&mut events).await {
                AgentEvent::Compacted { summary, removed } => break (summary, removed),
                AgentEvent::TurnDone => panic!("compact ended before Compacted"),
                _ => {}
            }
        };
        assert_eq!(summary, "summary: did work");
        assert_eq!(removed, 2);
        assert!(matches!(next_event(&mut events).await, AgentEvent::TurnDone));

        commands
            .send(UserCommand::Prompt("again".into()))
            .await
            .unwrap();
        let seen = until_done(&mut events).await;
        assert!(seen
            .iter()
            .any(|event| matches!(event, AgentEvent::TokenStream(text) if text == "reply: again")));

        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();

        let requests = requests.lock().unwrap();
        let last = requests.last().unwrap();
        assert_eq!(last.messages.len(), 3);
        assert_eq!(last.messages[0].role, Role::System);
        assert!(last.messages[1]
            .content
            .as_deref()
            .unwrap()
            .contains("summary: did work"));
        assert_eq!(last.messages[2].content.as_deref(), Some("again"));
        assert!(!last
            .messages
            .iter()
            .any(|message| message.content.as_deref() == Some("hello")));
        drop(requests);

        let reloaded = manager.latest().unwrap().unwrap();
        let messages = reloaded.messages().unwrap();
        assert_eq!(messages.len(), 3);
        assert!(messages[0]
            .content
            .as_deref()
            .unwrap()
            .contains("summary: did work"));
        assert_eq!(messages[1].content.as_deref(), Some("again"));
    }

    fn spawn_with_provider(
        provider: Arc<dyn LlmProvider>,
        dir: &TestDir,
        mode: PermissionMode,
    ) -> (
        mpsc::Sender<UserCommand>,
        mpsc::Receiver<AgentEvent>,
        tokio::task::JoinHandle<Result<(), AgentError>>,
    ) {
        let mut config = AgentConfig::new(dir.path());
        config.mode = mode;
        // Keep the silent retry window short so tests do not wait it out.
        config.retry_delay_ms = 50;
        let agent = Agent::new(provider, config).unwrap();
        let (commands, command_rx) = mpsc::channel(8);
        let (event_tx, events) = mpsc::channel(32);
        let task = tokio::spawn(agent.run(command_rx, event_tx));
        (commands, events, task)
    }

    /// Emits a thinking delta, then dies with a transport error. Once the
    /// conversation contains the recovery prompt it completes normally, so a
    /// turn can only finish without an error if the partial reply was kept
    /// and continued rather than replayed from scratch.
    struct DropAfterThinking;

    impl LlmProvider for DropAfterThinking {
        fn name(&self) -> &str {
            "flaky"
        }

        fn model(&self) -> &str {
            "flaky"
        }

        fn stream_chat<'a>(&'a self, request: ChatRequest) -> LlmFuture<'a> {
            let resumed = request.messages.iter().any(|message| {
                message.role == Role::User
                    && message
                        .content
                        .as_deref()
                        .unwrap_or("")
                        .contains("cut off by a transient provider error")
            });
            let events: Vec<Result<LlmEvent, LlmError>> = if resumed {
                vec![Ok(LlmEvent::Delta("done".into())), Ok(LlmEvent::Done)]
            } else {
                vec![
                    Ok(LlmEvent::Thinking("plan: step 1 reads a.rs".into())),
                    Err(LlmError::Transport("connection reset".into())),
                ]
            };
            Box::pin(async move {
                let output: LlmStream = Box::pin(stream::iter(events));
                Ok(output)
            })
        }
    }

    #[tokio::test]
    async fn interrupted_stream_with_thinking_continues_instead_of_replanning() {
        let dir = TestDir::new();
        let (commands, mut events, task) = spawn_with_provider(
            Arc::new(DropAfterThinking),
            &dir,
            PermissionMode::Ask,
        );

        commands
            .send(UserCommand::Prompt("do the work".into()))
            .await
            .unwrap();
        let seen = until_done(&mut events).await;

        assert!(seen
            .iter()
            .any(|event| matches!(event, AgentEvent::TokenStream(text) if text == "done")));
        assert!(seen
            .iter()
            .any(|event| matches!(event, AgentEvent::Thinking(text) if text.contains("plan: step 1"))));
        assert!(!seen
            .iter()
            .any(|event| matches!(event, AgentEvent::Error(_))));

        commands.send(UserCommand::Quit).await.unwrap();
        let _ = task.await;
    }

    #[tokio::test]
    async fn ask_user_returns_the_users_answer() {
        let dir = TestDir::new();
        let (commands, mut events, task) = spawn_with_provider(
            Arc::new(ScriptedProvider::new(vec![
                vec![
                    LlmEvent::ToolCallDelta {
                        index: 0,
                        id: Some("q1".into()),
                        name: Some("ask_user".into()),
                        arguments: Some(
                            r#"{"question":"Which file?","options":["a.rs","b.rs"]}"#.into(),
                        ),
                    },
                    LlmEvent::Done,
                ],
                vec![LlmEvent::Delta("ok".into()), LlmEvent::Done],
            ])),
            &dir,
            PermissionMode::Ask,
        );

        commands
            .send(UserCommand::Prompt("which one".into()))
            .await
            .unwrap();
        let question_id = loop {
            match next_event(&mut events).await {
                AgentEvent::QuestionRequired {
                    id,
                    question,
                    options,
                } => {
                    assert_eq!(question, "Which file?");
                    assert_eq!(options, vec!["a.rs".to_string(), "b.rs".to_string()]);
                    break id;
                }
                AgentEvent::ToolCall { .. } => {}
                other => panic!("unexpected event: {other:?}"),
            }
        };

        commands
            .send(UserCommand::Answer {
                id: question_id,
                text: "b.rs".into(),
            })
            .await
            .unwrap();
        let seen = until_done(&mut events).await;

        assert!(has_tool_result(&seen, "b.rs", false));
        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn auto_mode_lets_the_approver_allow_a_command() {
        let dir = TestDir::new();
        let (commands, mut events, task) = spawn_with_provider(
            Arc::new(ScriptedProvider::new(vec![
                vec![
                    LlmEvent::ToolCallDelta {
                        index: 0,
                        id: Some("c1".into()),
                        name: Some("exec".into()),
                        arguments: Some(r#"{"cmd":"echo hi"}"#.into()),
                    },
                    LlmEvent::Done,
                ],
                vec![LlmEvent::Delta("ALLOW".into()), LlmEvent::Done],
                vec![LlmEvent::Delta("done".into()), LlmEvent::Done],
            ])),
            &dir,
            PermissionMode::Auto,
        );

        commands
            .send(UserCommand::Prompt("run it".into()))
            .await
            .unwrap();
        let seen = until_done(&mut events).await;

        assert!(seen.iter().any(|event| matches!(
            event,
            AgentEvent::ToolResult { output, is_error: false, .. } if output.contains("hi")
        )));
        assert!(!seen
            .iter()
            .any(|event| matches!(event, AgentEvent::ApprovalRequired { .. })));
        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn auto_mode_approver_deny_blocks_the_call() {
        let dir = TestDir::new();
        let (commands, mut events, task) = spawn_with_provider(
            Arc::new(ScriptedProvider::new(vec![
                vec![
                    LlmEvent::ToolCallDelta {
                        index: 0,
                        id: Some("c1".into()),
                        name: Some("exec".into()),
                        arguments: Some(r#"{"cmd":"echo hi"}"#.into()),
                    },
                    LlmEvent::Done,
                ],
                vec![LlmEvent::Delta("DENY".into()), LlmEvent::Done],
                vec![LlmEvent::Delta("done".into()), LlmEvent::Done],
            ])),
            &dir,
            PermissionMode::Auto,
        );

        commands
            .send(UserCommand::Prompt("run it".into()))
            .await
            .unwrap();
        let seen = until_done(&mut events).await;

        assert!(seen.iter().any(|event| matches!(
            event,
            AgentEvent::ToolResult { output, is_error: true, .. }
                if output.contains("denied by the approver")
        )));
        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn readonly_subagent_reports_back_without_editing() {
        let dir = TestDir::new();
        fs::write(dir.path().join("a.txt"), "x").unwrap();
        let (commands, mut events, task) = spawn_with_provider(
            Arc::new(ScriptedProvider::new(vec![
                // Parent: spawn the read-only scout.
                vec![
                    LlmEvent::ToolCallDelta {
                        index: 0,
                        id: Some("s0".into()),
                        name: Some("spawn_agent".into()),
                        arguments: Some(
                            r#"{"task":"scout the workspace","name":"scout","readonly":true}"#
                                .into(),
                        ),
                    },
                    LlmEvent::Done,
                ],
                // Sub-agent, first request: tries an edit.
                vec![
                    LlmEvent::ToolCallDelta {
                        index: 0,
                        id: Some("s1".into()),
                        name: Some("patch_file".into()),
                        arguments: Some(
                            r#"{"path":"a.txt","search":"x","replace":"y"}"#.into(),
                        ),
                    },
                    LlmEvent::Done,
                ],
                // Sub-agent, second request: final report.
                vec![
                    LlmEvent::Delta("report: nothing to change".into()),
                    LlmEvent::Done,
                ],
                // Parent continues with the report in hand.
                vec![LlmEvent::Delta("done".into()), LlmEvent::Done],
            ])),
            &dir,
            PermissionMode::Ask,
        );

        commands
            .send(UserCommand::Prompt("scout".into()))
            .await
            .unwrap();
        let seen = until_done(&mut events).await;

        assert!(has_tool_result(&seen, "report: nothing to change", false));
        assert!(seen
            .iter()
            .any(|event| matches!(event, AgentEvent::SubagentStarted { name } if name == "scout")));
        assert!(seen.iter().any(
            |event| matches!(event, AgentEvent::SubagentFinished { name, .. } if name == "scout")
        ));
        // The read-only sub-agent's edit attempt must not have been applied.
        assert_eq!(fs::read_to_string(dir.path().join("a.txt")).unwrap(), "x");
        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn spawn_agents_runs_tasks_in_parallel_and_merges_reports() {
        let dir = TestDir::new();
        let subagent_report = || {
            vec![LlmEvent::Delta("scouted: 3 files".into()), LlmEvent::Done]
        };
        let (commands, mut events, task) = spawn_with_provider(
            Arc::new(ScriptedProvider::new(vec![
                // Parent: request a parallel batch.
                vec![
                    LlmEvent::ToolCallDelta {
                        index: 0,
                        id: Some("p1".into()),
                        name: Some("spawn_agents".into()),
                        arguments: Some(
                            r#"{"tasks":[
                                {"task":"list root files","name":"alpha"},
                                {"task":"read the readme","name":"beta"}
                            ]}"#
                            .into(),
                        ),
                    },
                    LlmEvent::Done,
                ],
                // Both sub-agents reply with their report immediately.
                subagent_report(),
                subagent_report(),
                // Parent continues with the merged reports.
                vec![LlmEvent::Delta("done".into()), LlmEvent::Done],
            ])),
            &dir,
            PermissionMode::Ask,
        );

        commands
            .send(UserCommand::Prompt("scout in parallel".into()))
            .await
            .unwrap();
        let seen = until_done(&mut events).await;

        assert!(seen.iter().any(|event| matches!(
            event,
            AgentEvent::ToolResult { output, is_error: false, .. }
                if output.contains("== alpha-0 ==") && output.contains("== beta-1 ==")
                    && output.contains("scouted: 3 files")
        )));
        commands.send(UserCommand::Quit).await.unwrap();
        task.await.unwrap().unwrap();
    }
}
