//! One-shot sub-agents. A `spawn_agent` tool call runs an isolated agent
//! loop for a self-contained task and returns its final report as the tool
//! output; `spawn_agents` runs several concurrently. Sub-agents cannot
//! spawn further agents, never persist a session and cannot wait for
//! approvals; their usage is merged into the parent's session totals.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};

use futures_util::StreamExt;
use serde_json::Value;
use tokio::sync::mpsc::{Receiver, Sender};

use crate::agent::AgentError;
use crate::event::{AgentEvent, SubagentStatus, UserCommand};
use crate::llm::{ChatMessage, ChatRequest, LlmEvent, LlmProvider, ToolCall, ToolSpec, Usage};
use crate::permissions::{decide, Decision, PermissionMode, PLAN_SWITCH_BLOCKED_NOTICE};
use crate::tools::{ToolOutcome, ToolRegistry};

/// Sub-agents work in bounded bursts; a report is due well before this.
/// The budget is generous enough for multi-file investigation.
const MAX_STEPS: usize = 32;
const SUBAGENT_PROMPT: &str = "You are an isolated sub-agent. Complete the task you were \
given and reply with a concise technical report: what you found or changed, with file paths \
and evidence. You cannot ask the user questions; state assumptions in the report instead.";

/// Identity and metadata for one sub-agent run. `id` is unique per spawned
/// agent (also used to group bridged tool calls in the UI and to wait for
/// background agents); `background` marks detached runs.
#[derive(Debug, Clone)]
pub struct SubagentInfo {
    pub id: String,
    pub name: String,
    pub model: String,
    pub task: String,
    pub readonly: bool,
    pub background: bool,
}

impl SubagentInfo {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        model: impl Into<String>,
        task: impl Into<String>,
        readonly: bool,
        background: bool,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            model: model.into(),
            task: task.into(),
            readonly,
            background,
        }
    }
}

static NEXT_SUBAGENT_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

/// Returns a fresh sub-agent id such as `agent-1`.
pub fn next_id() -> String {
    format!(
        "agent-{}",
        NEXT_SUBAGENT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    )
}

/// How a sub-agent run ended.
#[derive(Debug)]
pub enum SubagentResult {
    Report { outcome: ToolOutcome, usage: Usage },
    Cancelled,
    Quit,
}

/// What surfaced from the parent command channel while waiting.
enum Signal {
    Cancel,
    Quit,
    Other(UserCommand),
    Closed,
}

/// Reads the parent agent's live permission mode from the shared atomic.
/// Single sub-agents update it as `SetPermissionMode` commands arrive;
/// detached parallel sub-agents simply observe the parent's updates.
fn live_mode(mode: &Arc<AtomicU8>) -> PermissionMode {
    PermissionMode::from_code(mode.load(Ordering::Relaxed))
}

/// Applies one non-terminal parent command: permission-mode changes take
/// effect (and are broadcast) immediately, everything else is queued for
/// the parent loop exactly as before. A sub-agent run is always part of a
/// task, so switching into Plan is declined here as well: the task keeps
/// running under the current mode instead of turning read-only mid-way.
async fn handle_other(
    other: UserCommand,
    mode: &Arc<AtomicU8>,
    events: &Sender<AgentEvent>,
    queued: &mut VecDeque<UserCommand>,
) -> Result<(), AgentError> {
    match other {
        UserCommand::SetPermissionMode(new_mode) => {
            let current = live_mode(mode);
            if new_mode.is_plan() && !current.is_plan() {
                emit(
                    events,
                    AgentEvent::PermissionModeChanged { mode: current },
                )
                .await?;
                emit(events, AgentEvent::Notice(PLAN_SWITCH_BLOCKED_NOTICE.into())).await?;
                return Ok(());
            }
            mode.store(new_mode.code(), Ordering::Relaxed);
            emit(
                events,
                AgentEvent::PermissionModeChanged { mode: new_mode },
            )
            .await
        }
        other => {
            queued.push_back(other);
            Ok(())
        }
    }
}

/// Outcome of draining already-pending parent commands before a tool run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrainOutcome {
    Proceed,
    Cancelled,
    Quit,
}

/// Drains every command already pending in the optional parent channel
/// without blocking: mode changes apply (and broadcast) immediately via
/// [`handle_other`], other commands are preserved in `queued` in arrival
/// order, and a pending Cancel/Quit stops the run before the next tool
/// starts. Without a channel (detached) this is a no-op — those runs
/// observe the shared mode atomic instead.
async fn drain_pending(
    commands: &mut Option<&mut Receiver<UserCommand>>,
    mode: &Arc<AtomicU8>,
    events: &Sender<AgentEvent>,
    queued: &mut VecDeque<UserCommand>,
) -> Result<DrainOutcome, AgentError> {
    let Some(receiver) = commands.as_deref_mut() else {
        return Ok(DrainOutcome::Proceed);
    };
    loop {
        match receiver.try_recv() {
            Ok(UserCommand::Cancel) => return Ok(DrainOutcome::Cancelled),
            Ok(UserCommand::Quit) => return Ok(DrainOutcome::Quit),
            Ok(other) => handle_other(other, mode, events, queued).await?,
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                return Ok(DrainOutcome::Proceed)
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                return Err(AgentError::CommandClosed)
            }
        }
    }
}

/// Whether a read-only sub-agent must refuse a tool outright. `exec` is
/// mutable shell access, so it is blocked alongside file edits regardless
/// of the parent mode (even YOLO) or of whether the tool was advertised.
fn readonly_blocks(readonly: bool, tool: &str) -> bool {
    readonly && matches!(tool, "patch_file" | "create_file" | "exec")
}

/// Waits for the next parent command. Without a channel (detached parallel
/// sub-agents) this never resolves; cancellation is handled by the parent
/// aborting the task.
async fn next_signal(commands: &mut Option<&mut Receiver<UserCommand>>) -> Signal {
    let Some(receiver) = commands.as_deref_mut() else {
        std::future::pending::<()>().await;
        unreachable!()
    };
    match receiver.recv().await {
        Some(UserCommand::Cancel) => Signal::Cancel,
        Some(UserCommand::Quit) => Signal::Quit,
        Some(other) => Signal::Other(other),
        None => Signal::Closed,
    }
}

/// Outcome of a poll-aware tool execution.
enum ExecOutcome {
    Done(ToolOutcome),
    Cancelled,
    Quit,
}

/// Runs a tool, polling the parent channel while a long `exec` is in
/// flight. The execution future is pinned and polled across signal
/// iterations (never recreated, so the command cannot restart), and
/// dropping it on Cancel/Quit is safe: tool execution discards the shell
/// session / process group when its future is dropped. Non-`exec` tools,
/// and runs without a channel, execute directly.
async fn execute_polling(
    tools: &ToolRegistry,
    call: &ToolCall,
    commands: &mut Option<&mut Receiver<UserCommand>>,
    mode: &Arc<AtomicU8>,
    events: &Sender<AgentEvent>,
    queued: &mut VecDeque<UserCommand>,
) -> Result<ExecOutcome, AgentError> {
    if call.name != "exec" || commands.is_none() {
        return Ok(ExecOutcome::Done(tools.execute(call).await));
    }
    let mut execution = Box::pin(tools.execute(call));
    loop {
        tokio::select! {
            biased;
            signal = next_signal(commands) => {
                match signal {
                    Signal::Cancel => return Ok(ExecOutcome::Cancelled),
                    Signal::Quit => return Ok(ExecOutcome::Quit),
                    Signal::Other(other) => {
                        handle_other(other, mode, events, queued).await?
                    }
                    Signal::Closed => return Err(AgentError::CommandClosed),
                }
            }
            outcome = &mut execution => return Ok(ExecOutcome::Done(outcome)),
        }
    }
}

/// Runs one sub-agent to completion. When `commands` is present the parent's
/// Cancel/Quit keep working while it runs; otherwise the run is only
/// stoppable from outside (task abort). Tool activity is bridged to
/// `events` under the sub-agent's name.
/// Compatibility wrapper with the original snapshot-mode signature;
/// prefer [`run_live`] so parent permission-mode changes apply mid-run.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    provider: Arc<dyn LlmProvider>,
    tools: &ToolRegistry,
    mode: PermissionMode,
    name: &str,
    task: &str,
    readonly: bool,
    commands: Option<&mut Receiver<UserCommand>>,
    events: &Sender<AgentEvent>,
    queued: &mut VecDeque<UserCommand>,
) -> Result<SubagentResult, AgentError> {
    run_live(
        provider,
        tools,
        Arc::new(AtomicU8::new(mode.code())),
        name,
        task,
        readonly,
        commands,
        events,
        queued,
    )
    .await
}

/// Live-mode variant of [`run`]: `mode` is the parent agent's shared
/// permission-mode atomic, so decisions always use the current mode and
/// `SetPermissionMode` commands arriving here update it in place.
pub async fn run_live(
    provider: Arc<dyn LlmProvider>,
    tools: &ToolRegistry,
    mode: Arc<AtomicU8>,
    name: &str,
    task: &str,
    readonly: bool,
    commands: Option<&mut Receiver<UserCommand>>,
    events: &Sender<AgentEvent>,
    queued: &mut VecDeque<UserCommand>,
) -> Result<SubagentResult, AgentError> {
    let model = provider.model().to_string();
    let info = SubagentInfo::new(next_id(), name, model, task, readonly, false);
    run_live_with(
        provider,
        tools,
        mode,
        info,
        commands,
        events,
        queued,
    )
    .await
}

/// Live-mode variant carrying full [`SubagentInfo`] (id, model, task and
/// foreground/background flag) for rich UI events and unique bridge ids.
pub async fn run_live_with(
    provider: Arc<dyn LlmProvider>,
    tools: &ToolRegistry,
    mode: Arc<AtomicU8>,
    info: SubagentInfo,
    mut commands: Option<&mut Receiver<UserCommand>>,
    events: &Sender<AgentEvent>,
    queued: &mut VecDeque<UserCommand>,
) -> Result<SubagentResult, AgentError> {
    let SubagentInfo {
        id,
        name,
        model,
        task,
        readonly,
        background,
    } = info;
    let name = name.as_str();
    let task = task.as_str();
    emit(
        events,
        AgentEvent::SubagentStarted {
            name: name.to_string(),
        },
    )
    .await?;
    emit(
        events,
        AgentEvent::SubagentUpdate {
            id: id.clone(),
            name: name.to_string(),
            model: model.clone(),
            task: task.to_string(),
            readonly,
            background,
            status: SubagentStatus::Running,
            summary: None,
        },
    )
    .await?;

    let system = ChatMessage::system(format!(
        "{SUBAGENT_PROMPT}\nWorkspace: {} (relative tool paths resolve there).",
        tools.root().display()
    ));
    let mut messages = vec![system, ChatMessage::user(task)];
    let mut usage = Usage::default();
    let mut ended: Option<SubagentResult> = None;
    let mut report = ToolOutcome {
        output: format!(
            "sub-agent '{name}' reached its step limit ({MAX_STEPS}) without a report"
        ),
        is_error: true,
    };

    'outer: for _ in 0..MAX_STEPS {
        let request = ChatRequest {
            messages: messages.clone(),
            tools: specs(readonly, live_mode(&mode).is_plan()),
        };
        let mut stream = loop {
            tokio::select! {
                biased;
                result = provider.stream_chat(request.clone()) => {
                    match result {
                        Ok(stream) => break stream,
                        Err(error) => {
                            report = ToolOutcome {
                                output: format!("sub-agent LLM error: {error}"),
                                is_error: true,
                            };
                            ended = Some(SubagentResult::Report {
                                outcome: report.clone(),
                                usage,
                            });
                            break 'outer;
                        }
                    }
                }
                signal = next_signal(&mut commands) => {
                    match signal {
                        Signal::Cancel => {
                            ended = Some(SubagentResult::Cancelled);
                            break 'outer;
                        }
                        Signal::Quit => {
                            ended = Some(SubagentResult::Quit);
                            break 'outer;
                        }
                        Signal::Other(other) => {
                            handle_other(other, &mode, events, queued).await?
                        }
                        Signal::Closed => return Err(AgentError::CommandClosed),
                    }
                }
            }
        };

        let mut text = String::new();
        let mut thinking = String::new();
        let mut thinking_signature = String::new();
        let mut partial_calls: BTreeMap<usize, PartialCall> = BTreeMap::new();
        let mut completed = true;
        loop {
            tokio::select! {
                biased;
                signal = next_signal(&mut commands) => {
                    match signal {
                        Signal::Cancel => {
                            ended = Some(SubagentResult::Cancelled);
                            completed = false;
                            break;
                        }
                        Signal::Quit => {
                            ended = Some(SubagentResult::Quit);
                            completed = false;
                            break;
                        }
                        Signal::Other(other) => {
                            handle_other(other, &mode, events, queued).await?
                        }
                        Signal::Closed => return Err(AgentError::CommandClosed),
                    }
                }
                item = stream.next() => {
                    let Some(item) = item else { break; };
                    match item {
                        Ok(LlmEvent::Delta(delta)) => text.push_str(&delta),
                        Ok(LlmEvent::Thinking(delta)) => thinking.push_str(&delta),
                        Ok(LlmEvent::ThinkingSignature(signature)) => {
                            thinking_signature.push_str(&signature)
                        }
                        Ok(LlmEvent::Usage(value)) => usage = usage.merge(value),
                        Ok(LlmEvent::ToolCallDelta { index, id, name, arguments }) => {
                            let call = partial_calls.entry(index).or_default();
                            if let Some(id) = id { call.id.push_str(&id); }
                            if let Some(name) = name { call.name.push_str(&name); }
                            if let Some(arguments) = arguments {
                                call.arguments.push_str(&arguments);
                            }
                        }
                        Ok(LlmEvent::Done) => break,
                        Err(error) => {
                            report = ToolOutcome {
                                output: format!("sub-agent LLM stream error: {error}"),
                                is_error: true,
                            };
                            completed = false;
                            break;
                        }
                    }
                }
            }
        }
        if !completed {
            break 'outer;
        }

        let calls: Vec<ToolCall> = partial_calls
            .into_iter()
            .map(|(_index, partial)| ToolCall {
                id: if partial.id.is_empty() {
                    format!(
                        "sub_{}",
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
            .collect();

        if calls.is_empty() {
            // No tool calls: this reply is the final report.
            let summary = text.trim().to_string();
            report = ToolOutcome {
                output: if summary.is_empty() {
                    "sub-agent returned an empty report".into()
                } else {
                    summary
                },
                is_error: text.trim().is_empty(),
            };
            break 'outer;
        }

        messages.push(assistant_turn(text, thinking, thinking_signature, calls.clone()));
        for call in calls {
            // Between tools of the same batch no networking is in flight,
            // so poll here: a mode switch or Cancel/Quit that arrived
            // during the previous tool must settle before this one starts.
            // Stopping here means no ToolCall was emitted for this call,
            // keeping the event stream free of dangling blocks.
            match drain_pending(&mut commands, &mode, events, queued).await? {
                DrainOutcome::Proceed => {}
                DrainOutcome::Cancelled => {
                    ended = Some(SubagentResult::Cancelled);
                    break 'outer;
                }
                DrainOutcome::Quit => {
                    ended = Some(SubagentResult::Quit);
                    break 'outer;
                }
            }
            let arguments: Value = serde_json::from_str(&call.arguments).unwrap_or(Value::Null);
            // Bridge the call to the UI under the sub-agent's name; the
            // agent id prefix keeps block keys unique per sub-agent and lets
            // the UI associate the tool with its sub-agent block.
            let bridge_id = format!("{id}:{}", call.id);
            let bridge_name = format!("[{name}] {}", call.name);
            emit(
                events,
                AgentEvent::ToolCall {
                    id: bridge_id.clone(),
                    name: bridge_name.clone(),
                    arguments: arguments.clone(),
                },
            )
            .await?;
            let tool_outcome = if readonly_blocks(readonly, &call.name) {
                ToolOutcome {
                    output: "sub-agent is read-only".into(),
                    is_error: true,
                }
            } else {
                match decide(live_mode(&mode), &call.name, &arguments).await {
                    Decision::Allow => {
                        match execute_polling(tools, &call, &mut commands, &mode, events, queued)
                            .await?
                        {
                            ExecOutcome::Done(outcome) => outcome,
                            ExecOutcome::Cancelled => {
                                ended = Some(SubagentResult::Cancelled);
                                emit(
                                    events,
                                    AgentEvent::ToolResult {
                                        id: bridge_id.clone(),
                                        name: bridge_name.clone(),
                                        output: "cancelled by user".into(),
                                        is_error: true,
                                    },
                                )
                                .await?;
                                break 'outer;
                            }
                            ExecOutcome::Quit => {
                                ended = Some(SubagentResult::Quit);
                                emit(
                                    events,
                                    AgentEvent::ToolResult {
                                        id: bridge_id.clone(),
                                        name: bridge_name.clone(),
                                        output: "interrupted by user".into(),
                                        is_error: true,
                                    },
                                )
                                .await?;
                                break 'outer;
                            }
                        }
                    }
                    Decision::Reject(reason) => ToolOutcome {
                        output: reason,
                        is_error: true,
                    },
                    // A sub-agent cannot wait for approvals; it reports the
                    // refusal so the parent model can re-plan.
                    Decision::AskUser | Decision::AskApprover => ToolOutcome {
                        output: format!(
                            "sub-agent may not run {} unattended; handle it in the main agent",
                            call.name
                        ),
                        is_error: true,
                    },
                }
            };
            emit(
                events,
                AgentEvent::ToolResult {
                    id: bridge_id,
                    name: bridge_name,
                    output: tool_outcome.output.clone(),
                    is_error: tool_outcome.is_error,
                },
            )
            .await?;
            if call.name == "todo" && !tool_outcome.is_error {
                emit(
                    events,
                    AgentEvent::TodosUpdated {
                        lines: tools.todo_lines(),
                    },
                )
                .await?;
            }
            messages.push(ChatMessage::tool(&call.id, tool_outcome.output));
        }
    }

    let result = match ended {
        Some(SubagentResult::Cancelled) => SubagentResult::Cancelled,
        Some(SubagentResult::Quit) => SubagentResult::Quit,
        _ => SubagentResult::Report {
            outcome: report,
            usage,
        },
    };
    let summary = match &result {
        SubagentResult::Report { outcome, .. } => outcome.output.clone(),
        SubagentResult::Cancelled => "cancelled by user".to_string(),
        SubagentResult::Quit => "interrupted by user".to_string(),
    };
    let status = match &result {
        SubagentResult::Report { outcome, .. } if outcome.is_error => SubagentStatus::Failed,
        SubagentResult::Report { .. } => SubagentStatus::Completed,
        SubagentResult::Cancelled | SubagentResult::Quit => SubagentStatus::Cancelled,
    };
    emit(
        events,
        AgentEvent::SubagentFinished {
            name: name.to_string(),
            summary: summary.clone(),
        },
    )
    .await?;
    emit(
        events,
        AgentEvent::SubagentUpdate {
            id,
            name: name.to_string(),
            model,
            task: task.to_string(),
            readonly,
            background,
            status,
            summary: Some(summary),
        },
    )
    .await?;
    Ok(result)
}

/// Compatibility wrapper with the original snapshot-mode signature;
/// prefer [`run_detached_live`].
pub async fn run_detached(
    provider: Arc<dyn LlmProvider>,
    tools: ToolRegistry,
    mode: PermissionMode,
    name: String,
    task: String,
    readonly: bool,
    events: Sender<AgentEvent>,
) -> Result<SubagentResult, AgentError> {
    run_detached_live(
        provider,
        tools,
        Arc::new(AtomicU8::new(mode.code())),
        name,
        task,
        readonly,
        events,
    )
    .await
}

/// Parallel-batch entry point observing the parent's live permission mode
/// through the shared atomic: no command channel, no queue.
pub async fn run_detached_live(
    provider: Arc<dyn LlmProvider>,
    tools: ToolRegistry,
    mode: Arc<AtomicU8>,
    name: String,
    task: String,
    readonly: bool,
    events: Sender<AgentEvent>,
) -> Result<SubagentResult, AgentError> {
    let model = provider.model().to_string();
    let info = SubagentInfo::new(next_id(), name, model, task, readonly, false);
    run_detached_with(provider, tools, mode, info, events).await
}

/// Detached entry point carrying full [`SubagentInfo`] (background runs and
/// parallel batches with a selected model).
pub async fn run_detached_with(
    provider: Arc<dyn LlmProvider>,
    tools: ToolRegistry,
    mode: Arc<AtomicU8>,
    info: SubagentInfo,
    events: Sender<AgentEvent>,
) -> Result<SubagentResult, AgentError> {
    run_live_with(
        provider,
        &tools,
        mode,
        info,
        None,
        &events,
        &mut VecDeque::new(),
    )
    .await
}

fn specs(readonly: bool, plan: bool) -> Vec<ToolSpec> {
    // Read-only (and plan-mode) sub-agents are not even offered mutable
    // tools: no file edits and no shell. `readonly_blocks` still enforces
    // the same rule if a model emits such a call anyway.
    if readonly || plan {
        ToolRegistry::specs_for(&[
            "read", "grep", "glob", "git_status", "git_diff", "git_log", "todo",
        ])
    } else {
        ToolRegistry::specs_for(&[
            "read", "grep", "glob", "git_status", "git_diff", "git_log", "exec", "patch_file",
            "create_file", "todo",
        ])
    }
}

/// Builds the assistant turn replayed to the provider on the next step,
/// preserving signed thinking exactly like the main agent loop so
/// Anthropic extended-thinking turns stay valid.
fn assistant_turn(
    text: String,
    thinking: String,
    thinking_signature: String,
    calls: Vec<ToolCall>,
) -> ChatMessage {
    let mut message = ChatMessage::assistant(text, calls);
    if !thinking.is_empty() {
        message.thinking = Some(thinking);
        message.thinking_signature =
            (!thinking_signature.is_empty()).then_some(thinking_signature);
    }
    message
}

#[derive(Debug, Default)]
struct PartialCall {
    id: String,
    name: String,
    arguments: String,
}

/// Run-unique fallback ids for providers that omit tool-call ids (the delta
/// index restarts at zero on every step).
static NEXT_FALLBACK_CALL_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

async fn emit(events: &Sender<AgentEvent>, event: AgentEvent) -> Result<(), AgentError> {
    events.send(event).await.map_err(|_| AgentError::EventClosed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readonly_and_plan_specs_offer_no_mutable_tools() {
        for plan in [false, true] {
            let names: Vec<String> = specs(true, plan).into_iter().map(|spec| spec.name).collect();
            assert!(!names.iter().any(|name| name == "exec"), "{names:?}");
            assert!(!names.iter().any(|name| name == "patch_file"), "{names:?}");
            assert!(!names.iter().any(|name| name == "create_file"), "{names:?}");
        }
        let names: Vec<String> = specs(false, true).into_iter().map(|spec| spec.name).collect();
        assert!(!names.iter().any(|name| name == "exec"), "{names:?}");
        let names: Vec<String> = specs(false, false).into_iter().map(|spec| spec.name).collect();
        assert!(names.iter().any(|name| name == "exec"), "{names:?}");
    }

    #[test]
    fn readonly_blocks_mutable_shell_and_edits() {
        assert!(readonly_blocks(true, "exec"));
        assert!(readonly_blocks(true, "patch_file"));
        assert!(readonly_blocks(true, "create_file"));
        assert!(!readonly_blocks(true, "read"));
        assert!(!readonly_blocks(false, "exec"));
    }

    #[test]
    fn live_mode_reads_the_shared_atomic() {
        let mode = Arc::new(AtomicU8::new(PermissionMode::Yolo.code()));
        assert_eq!(live_mode(&mode), PermissionMode::Yolo);
        mode.store(PermissionMode::Plan.code(), Ordering::Relaxed);
        assert_eq!(live_mode(&mode), PermissionMode::Plan);
    }

    #[tokio::test]
    async fn drain_applies_mode_preserves_queue_and_stops_on_cancel() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<UserCommand>(16);
        let (events_tx, mut events_rx) = tokio::sync::mpsc::channel::<AgentEvent>(16);
        let mode = Arc::new(AtomicU8::new(PermissionMode::Yolo.code()));
        let mut queued: VecDeque<UserCommand> = VecDeque::new();
        tx.send(UserCommand::Prompt("first".into())).await.unwrap();
        tx.send(UserCommand::SetPermissionMode(PermissionMode::Plan))
            .await
            .unwrap();
        tx.send(UserCommand::Prompt("second".into())).await.unwrap();
        tx.send(UserCommand::Cancel).await.unwrap();
        tx.send(UserCommand::Prompt("later".into())).await.unwrap();

        let mut commands = Some(&mut rx);
        let outcome = drain_pending(&mut commands, &mode, &events_tx, &mut queued)
            .await
            .unwrap();

        assert_eq!(outcome, DrainOutcome::Cancelled);
        // Switching into Plan mid-task is declined; the mode stays YOLO.
        assert_eq!(live_mode(&mode), PermissionMode::Yolo);
        assert_eq!(
            queued.into_iter().collect::<Vec<_>>(),
            vec![
                UserCommand::Prompt("first".into()),
                UserCommand::Prompt("second".into()),
            ]
        );
        // Everything after the Cancel stays in the channel for the parent.
        assert_eq!(
            commands.unwrap().recv().await,
            Some(UserCommand::Prompt("later".into()))
        );
        assert!(matches!(
            events_rx.recv().await,
            Some(AgentEvent::PermissionModeChanged {
                mode: PermissionMode::Yolo
            })
        ));
        assert!(matches!(
            events_rx.recv().await,
            Some(AgentEvent::Notice(message)) if message == PLAN_SWITCH_BLOCKED_NOTICE
        ));
    }

    #[tokio::test]
    async fn drain_without_cancel_proceeds_and_none_is_noop() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<UserCommand>(16);
        let (events_tx, _events_rx) = tokio::sync::mpsc::channel::<AgentEvent>(16);
        let mode = Arc::new(AtomicU8::new(PermissionMode::Ask.code()));
        let mut queued = VecDeque::new();
        tx.send(UserCommand::Prompt("keep me".into())).await.unwrap();

        let mut commands = Some(&mut rx);
        assert_eq!(
            drain_pending(&mut commands, &mode, &events_tx, &mut queued)
                .await
                .unwrap(),
            DrainOutcome::Proceed
        );
        assert_eq!(
            queued.into_iter().collect::<Vec<_>>(),
            vec![UserCommand::Prompt("keep me".into())]
        );

        let mut detached: Option<&mut Receiver<UserCommand>> = None;
        let mut queued = VecDeque::new();
        assert_eq!(
            drain_pending(&mut detached, &mode, &events_tx, &mut queued)
                .await
                .unwrap(),
            DrainOutcome::Proceed
        );
        assert!(queued.is_empty());
    }

    #[tokio::test]
    async fn polling_exec_honors_a_pending_cancel_without_running() {
        let dir = std::env::temp_dir().join(format!(
            "gonka-subagent-drain-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("marker.txt");
        let tools = ToolRegistry::new(&dir).unwrap();
        let call = ToolCall {
            id: "t1".into(),
            name: "exec".into(),
            arguments: format!(
                r#"{{"cmd":"echo ran>> {}"}}"#,
                marker.to_string_lossy().replace('\\', "/")
            ),
        };
        let (tx, mut rx) = tokio::sync::mpsc::channel::<UserCommand>(16);
        tx.send(UserCommand::Cancel).await.unwrap();
        let (events_tx, _events_rx) = tokio::sync::mpsc::channel::<AgentEvent>(16);
        let mode = Arc::new(AtomicU8::new(PermissionMode::Yolo.code()));
        let mut queued = VecDeque::new();
        let mut commands = Some(&mut rx);

        let outcome = execute_polling(&tools, &call, &mut commands, &mode, &events_tx, &mut queued)
            .await
            .unwrap();

        assert!(matches!(outcome, ExecOutcome::Cancelled));
        assert!(!marker.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn assistant_turn_preserves_signed_thinking() {
        let message = assistant_turn(
            "working".into(),
            "plan".into(),
            "sig".into(),
            vec![ToolCall {
                id: "t1".into(),
                name: "exec".into(),
                arguments: "{}".into(),
            }],
        );
        assert_eq!(message.thinking.as_deref(), Some("plan"));
        assert_eq!(message.thinking_signature.as_deref(), Some("sig"));
        let bare = assistant_turn("done".into(), String::new(), "sig".into(), Vec::new());
        assert_eq!(bare.thinking, None);
        assert_eq!(bare.thinking_signature, None);
    }
}
