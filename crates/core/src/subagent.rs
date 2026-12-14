//! One-shot sub-agents. A `spawn_agent` tool call runs an isolated agent
//! loop for a self-contained task and returns its final report as the tool
//! output; `spawn_agents` runs several concurrently. Sub-agents cannot
//! spawn further agents, never persist a session and cannot wait for
//! approvals; their usage is merged into the parent's session totals.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use futures_util::StreamExt;
use serde_json::Value;
use tokio::sync::mpsc::{Receiver, Sender};

use crate::agent::AgentError;
use crate::event::{AgentEvent, UserCommand};
use crate::llm::{ChatMessage, ChatRequest, LlmEvent, LlmProvider, ToolCall, ToolSpec, Usage};
use crate::permissions::{decide, Decision, PermissionMode};
use crate::tools::{ToolOutcome, ToolRegistry};

/// Sub-agents work in bounded bursts; a report is due well before this.
/// The budget is generous enough for multi-file investigation.
const MAX_STEPS: usize = 32;
const SUBAGENT_PROMPT: &str = "You are an isolated sub-agent. Complete the task you were \
given and reply with a concise technical report: what you found or changed, with file paths \
and evidence. You cannot ask the user questions; state assumptions in the report instead.";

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

/// Runs one sub-agent to completion. When `commands` is present the parent's
/// Cancel/Quit keep working while it runs; otherwise the run is only
/// stoppable from outside (task abort). Tool activity is bridged to
/// `events` under the sub-agent's name.
pub async fn run(
    provider: Arc<dyn LlmProvider>,
    tools: &ToolRegistry,
    mode: PermissionMode,
    name: &str,
    task: &str,
    readonly: bool,
    mut commands: Option<&mut Receiver<UserCommand>>,
    events: &Sender<AgentEvent>,
    queued: &mut VecDeque<UserCommand>,
) -> Result<SubagentResult, AgentError> {
    emit(
        events,
        AgentEvent::SubagentStarted {
            name: name.to_string(),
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
            tools: specs(readonly),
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
                        Signal::Other(other) => queued.push_back(other),
                        Signal::Closed => return Err(AgentError::CommandClosed),
                    }
                }
            }
        };

        let mut text = String::new();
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
                        Signal::Other(other) => queued.push_back(other),
                        Signal::Closed => return Err(AgentError::CommandClosed),
                    }
                }
                item = stream.next() => {
                    let Some(item) = item else { break; };
                    match item {
                        Ok(LlmEvent::Delta(delta)) => text.push_str(&delta),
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
                        Ok(_) => {}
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

        messages.push(ChatMessage::assistant(text, calls.clone()));
        for call in calls {
            let arguments: Value = serde_json::from_str(&call.arguments).unwrap_or(Value::Null);
            // Bridge the call to the UI under the sub-agent's name; the
            // prefixed id keeps the block keys unique per sub-agent.
            let bridge_id = format!("{name}:{}", call.id);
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
            let tool_outcome = if readonly && (call.name == "patch_file" || call.name == "create_file") {
                ToolOutcome {
                    output: "sub-agent is read-only".into(),
                    is_error: true,
                }
            } else {
                match decide(mode, &call.name, &arguments).await {
                    Decision::Allow => tools.execute(&call).await,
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
    emit(
        events,
        AgentEvent::SubagentFinished {
            name: name.to_string(),
            summary,
        },
    )
    .await?;
    Ok(result)
}

/// Convenience wrapper for parallel batches: no command channel, no queue.
pub async fn run_detached(
    provider: Arc<dyn LlmProvider>,
    tools: ToolRegistry,
    mode: PermissionMode,
    name: String,
    task: String,
    readonly: bool,
    events: Sender<AgentEvent>,
) -> Result<SubagentResult, AgentError> {
    run(
        provider,
        &tools,
        mode,
        &name,
        &task,
        readonly,
        None,
        &events,
        &mut VecDeque::new(),
    )
    .await
}

fn specs(readonly: bool) -> Vec<ToolSpec> {
    if readonly {
        ToolRegistry::specs_for(&[
            "read", "grep", "glob", "git_status", "git_diff", "git_log", "exec", "todo",
        ])
    } else {
        ToolRegistry::specs_for(&[
            "read", "grep", "glob", "git_status", "git_diff", "git_log", "exec", "patch_file",
            "create_file", "todo",
        ])
    }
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
