use serde_json::Value;

/// Lifecycle state of a sub-agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubagentStatus {
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl SubagentStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn is_finished(self) -> bool {
        !matches!(self, Self::Running)
    }
}

/// Events emitted by the agent core. A UI renders these and never
/// reaches into the agent's internals.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentEvent {
    /// Assistant text delta. Append immediately.
    TokenStream(String),
    /// Provider reasoning/thinking delta. Append to the thinking block.
    Thinking(String),
    /// A fully assembled tool call, emitted before approval/execution.
    ToolCall {
        id: String,
        name: String,
        arguments: Value,
    },
    /// Tool output. `is_error` means the tool rejected or failed.
    ToolResult {
        id: String,
        name: String,
        output: String,
        is_error: bool,
    },
    /// Incremental output from a still-running `exec` tool call, so the UI
    /// can show progress before the final `ToolResult` arrives.
    ToolOutput { id: String, chunk: String },
    /// Token usage and cost for the latest model request and session.
    CostUpdate(CostUpdate),
    /// The agent paused and needs `UserCommand::Approve` with this id.
    ApprovalRequired {
        id: String,
        tool: String,
        arguments: Value,
        /// Unified diff of the change a `patch_file`/`create_file` call would
        /// make, so clients can show the real edit instead of raw arguments.
        diff: Option<String>,
    },
    /// The agent asked the user a question and needs `UserCommand::Answer`
    /// with this id. `options` may be empty for a free-text answer.
    QuestionRequired {
        id: String,
        question: String,
        options: Vec<String>,
    },
    /// A spawned sub-agent started working on its task.
    SubagentStarted { name: String },
    /// A spawned sub-agent finished; `summary` is its final report.
    SubagentFinished { name: String, summary: String },
    /// Detailed sub-agent lifecycle update, carrying identity, model, task,
    /// foreground/background mode and status so clients can render a
    /// dedicated, understandable sub-agent block.
    SubagentUpdate {
        id: String,
        name: String,
        model: String,
        task: String,
        readonly: bool,
        background: bool,
        status: SubagentStatus,
        summary: Option<String>,
    },
    /// A manual `/compact` finished. `removed` is the number of non-system
    /// messages that were replaced by the summary.
    Compacted {
        summary: String,
        removed: usize,
    },
    /// Automatic context compaction started because the context window filled
    /// up to `percent`. Status-only: clients should not write it to the
    /// transcript.
    AutoCompacting { percent: u8 },
    /// Automatic context compaction replaced `removed` messages. Status-only:
    /// clients should not write it to the transcript.
    AutoCompacted { removed: usize },
    /// A model-written short title for the current session.
    SessionTitled { title: String },
    /// A new session was created lazily when the first prompt arrived.
    SessionStarted { id: String },
    /// A `/undo` restored the newest checkpoint. `paths` are the
    /// workspace-relative files that were restored or removed.
    Undone { paths: Vec<String> },
    /// Permission mode changed (e.g. via /plan or Shift+Tab). The UI should
    /// mirror it so its own cycling stays in sync with the agent.
    PermissionModeChanged { mode: crate::permissions::PermissionMode },
    /// The todo list changed. `lines` is the rendered list (may be empty).
    TodosUpdated { lines: Vec<String> },
    /// A non-fatal status message (for example a retry notice).
    Notice(String),
    /// A non-fatal agent/provider error.
    Error(String),
    /// The current user turn is complete; more commands may follow.
    TurnDone,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CostUpdate {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub cache_read_input_tokens: u32,
    pub cache_creation_input_tokens: u32,
    pub request_usd: f64,
    pub session_usd: f64,
}

/// Commands accepted by the agent core from any client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UserCommand {
    Prompt(String),
    /// Replace the conversation with a model-generated technical summary.
    Compact,
    /// Restore the newest on-disk checkpoint of the last file edit.
    Undo,
    /// Switch the permission mode for the rest of the session.
    SetPermissionMode(crate::permissions::PermissionMode),
    /// Show the current todo list back to the client as a notice payload.
    ShowTodos,
    /// Wait for background sub-agents (started with `background: true`) and
    /// emit their reports as notices. An empty `ids` list waits for every
    /// background sub-agent started in this session.
    WaitSubagents {
        ids: Vec<String>,
        timeout_secs: Option<u64>,
    },
    Approve {
        id: String,
        allowed: bool,
        /// Optional explanation sent back to the model when denying.
        reason: Option<String>,
    },
    /// Reply to a pending `AgentEvent::QuestionRequired`.
    Answer { id: String, text: String },
    /// Stop the active model/tool turn without exiting the session.
    Cancel,
    Quit,
}
