//! UI-independent Gonka Code agent core.
//!
//! The core talks to clients only through `AgentEvent` / `UserCommand`
//! values over Tokio MPSC channels.

pub mod agent;
pub mod approver;
pub mod checkpoint;
pub mod context_pruner;
pub mod diff;
pub mod event;
pub mod llm;
pub mod mcp;
pub mod permissions;
pub mod paths;
pub mod prompt;
pub mod providers;
pub mod repo_map;
pub mod session;
pub mod skills;
pub mod subagent;
pub mod tools;

pub use agent::{
    context_window_for_model, Agent, AgentConfig, AgentError, Pricing, DEFAULT_CONTEXT_WINDOW,
    DEFAULT_LLM_RETRIES, DEFAULT_MAX_STEPS, DEFAULT_RETRY_DELAY_MS,
};
pub use checkpoint::{CheckpointInfo, CheckpointStore};
pub use context_pruner::ContextPruner;
pub use event::{AgentEvent, CostUpdate, SubagentStatus, UserCommand};
pub use permissions::{Decision, PermissionMode};
pub use llm::{
    ChatMessage, ChatRequest, LlmError, LlmEvent, LlmProvider, LlmStream, ModelCatalog,
    ModelListFuture, Role, SingleModelCatalog, ToolCall, ToolSpec, ThinkingEffort, Usage,
};
pub use llm::unconfigured::UnconfiguredProvider;
pub use prompt::{model_guidance, system_message_for_model, SYSTEM_PROMPT};
pub use providers::{
    AnthropicConfig, AnthropicProvider, EnvModelCatalog, GeminiConfig, GeminiProvider,
    OpenAiConfig, OpenAiProvider, ProviderKind,
};
pub use repo_map::RepoMap;
pub use session::{Session, SessionManager, SessionRecord, SessionSummary, COMPACTED_SUMMARY_PREFIX};
pub use skills::{Skill, SkillRegistry};
pub use tools::{ToolOutcome, ToolRegistry};
