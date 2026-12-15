use std::{future::Future, pin::Pin};

use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub mod openai;
pub mod unconfigured;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingEffort {
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl ThinkingEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    pub fn from_config(value: &str) -> Result<Option<Self>, LlmError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "default" => Ok(None),
            other => Self::parse(other)
                .map(Some)
                .ok_or_else(|| LlmError::Config(format!("unsupported thinking effort: {other}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: Option<String>,
    #[serde(default)]
    /// Reasoning text (Anthropic extended thinking), kept so signed thinking
    /// blocks can be replayed on the next request.
    pub thinking: Option<String>,
    #[serde(default)]
    pub thinking_signature: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self::text(Role::System, content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::text(Role::User, content)
    }

    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: Some(content.into()),
            thinking: None,
            thinking_signature: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
        }
    }

    pub fn assistant(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        let content = content.into();
        Self {
            role: Role::Assistant,
            content: (!content.is_empty()).then_some(content),
            thinking: None,
            thinking_signature: None,
            tool_calls,
            tool_call_id: None,
        }
    }

    fn text(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: Some(content.into()),
            thinking: None,
            thinking_signature: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Raw JSON string accumulated from the provider stream.
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<ToolSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Usage {
    /// Uncached input tokens billed at the normal input rate.
    pub input_tokens: u32,
    pub output_tokens: u32,
    /// Input tokens served from a provider prompt cache (Anthropic/Gemini).
    pub cache_read_input_tokens: u32,
    /// Input tokens written to a provider prompt cache (Anthropic).
    pub cache_creation_input_tokens: u32,
}

impl Usage {
    /// Merges cumulative or partial usage reports from a streaming provider.
    /// Providers either report one final snapshot or split input/output across
    /// events, so taking the maximum of each counter is safe in both cases.
    pub fn merge(self, other: Usage) -> Usage {
        Usage {
            input_tokens: self.input_tokens.max(other.input_tokens),
            output_tokens: self.output_tokens.max(other.output_tokens),
            cache_read_input_tokens: self
                .cache_read_input_tokens
                .max(other.cache_read_input_tokens),
            cache_creation_input_tokens: self
                .cache_creation_input_tokens
                .max(other.cache_creation_input_tokens),
        }
    }

    pub fn is_zero(&self) -> bool {
        self.input_tokens == 0
            && self.output_tokens == 0
            && self.cache_read_input_tokens == 0
            && self.cache_creation_input_tokens == 0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum LlmEvent {
    Delta(String),
    /// Provider reasoning/thinking text delta.
    Thinking(String),
    /// Signature for a thinking block (Anthropic), required to replay it.
    ThinkingSignature(String),
    ToolCallDelta {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments: Option<String>,
    },
    Usage(Usage),
    Done,
}

pub type LlmStream = Pin<Box<dyn Stream<Item = Result<LlmEvent, LlmError>> + Send>>;
pub type LlmFuture<'a> =
    Pin<Box<dyn Future<Output = Result<LlmStream, LlmError>> + Send + 'a>>;

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("transport: {0}")]
    Transport(String),
    #[error("provider: {0}")]
    Api(String),
    /// A non-success HTTP response with its status and any server-supplied
    /// `Retry-After` wait kept typed, instead of forcing callers to scrape
    /// digits back out of a formatted message.
    #[error("provider: HTTP {status}: {message}")]
    Http {
        status: u16,
        message: String,
        retry_after: Option<std::time::Duration>,
    },
    #[error("protocol: {0}")]
    Protocol(String),
    #[error("configuration: {0}")]
    Config(String),
}

impl LlmError {
    /// Builds a typed HTTP-status failure.
    pub fn http(
        status: u16,
        retry_after: Option<std::time::Duration>,
        message: impl Into<String>,
    ) -> Self {
        Self::Http {
            status,
            message: message.into(),
            retry_after,
        }
    }

    /// HTTP status for [`LlmError::Http`] failures; `None` for every other
    /// variant (including legacy stringly-typed [`LlmError::Api`]).
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::Http { status, .. } => Some(*status),
            _ => None,
        }
    }

    /// Whether retrying the same request can plausibly succeed.
    ///
    /// Connection drops, malformed/truncated streams and temporary provider
    /// errors (rate limits, 5xx, "invalid response" style gateway failures)
    /// are worth another attempt. Authentication, permission and
    /// configuration problems are not: they need the user to fix something.
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Transport(_) | Self::Protocol(_) => true,
            Self::Config(_) => false,
            Self::Http { status, .. } => matches!(status, 408 | 409 | 425 | 429) || (500..=599).contains(status),
            Self::Api(message) => {
                let message = message.to_ascii_lowercase();
                const PERMANENT: [&str; 9] = [
                    "401",
                    "403",
                    "unauthorized",
                    "forbidden",
                    "invalid api key",
                    "incorrect api key",
                    "authentication",
                    "permission",
                    "not found",
                ];
                !PERMANENT.iter().any(|needle| message.contains(needle))
            }
        }
    }

    /// Server-suggested wait before retrying, parsed from a 429 response.
    ///
    /// Providers return `Retry-After` (seconds) or embed a wait in the body;
    /// honoring it avoids hammering the API and losing more turns.
    pub fn retry_after(&self) -> Option<std::time::Duration> {
        // Typed header value wins; cap it so a hostile/buggy server cannot
        // park the agent for hours.
        if let Self::Http {
            retry_after: Some(wait),
            ..
        } = self
        {
            return Some((*wait).min(std::time::Duration::from_secs(120)));
        }
        let message = match self {
            Self::Api(message) => message,
            Self::Http { message, .. } => message,
            _ => return None,
        };
        let lower = message.to_ascii_lowercase();
        let rate_limited_hint = matches!(self.status(), Some(429 | 503))
            || lower.contains("429")
            || lower.contains("too many requests")
            || lower.contains("rate limit")
            || lower.contains("retry-after");
        if !rate_limited_hint {
            return None;
        }
        // Prefer an explicit `retry-after: N` mention in the error text.
        if let Some(rest) = lower.split_once("retry-after").map(|(_, rest)| rest) {
            let seconds: String = rest
                .chars()
                .skip_while(|character| !character.is_ascii_digit())
                .take_while(|character| character.is_ascii_digit())
                .collect();
            if let Ok(seconds) = seconds.parse::<u64>() {
                return Some(std::time::Duration::from_secs(seconds.min(120)));
            }
        }
        None
    }
}

/// Object-safe provider boundary. Add Anthropic, Gemini or Ollama by
/// implementing this trait; the agent loop stays unchanged.
pub trait LlmProvider: Send + Sync {
    fn name(&self) -> &str;
    fn model(&self) -> &str;
    fn stream_chat<'a>(&'a self, request: ChatRequest) -> LlmFuture<'a>;
}

#[cfg(test)]
mod tests {
    use super::LlmError;

    #[test]
    fn transient_failures_are_retryable() {
        assert!(LlmError::Transport("connection reset".into()).is_retryable());
        assert!(LlmError::Protocol("invalid SSE JSON".into()).is_retryable());
        assert!(LlmError::Api("HTTP 429: rate limited".into()).is_retryable());
        assert!(LlmError::Api("invalid.response".into()).is_retryable());
    }

    #[test]
    fn typed_http_status_drives_retryability() {
        assert!(LlmError::http(429, None, "slow down").is_retryable());
        assert!(LlmError::http(503, None, "unavailable").is_retryable());
        assert!(LlmError::http(500, None, "boom").is_retryable());
        assert!(!LlmError::http(400, None, "bad request").is_retryable());
        assert!(!LlmError::http(401, None, "no key").is_retryable());
        assert!(!LlmError::http(404, None, "missing").is_retryable());
        assert_eq!(LlmError::http(429, None, "slow down").status(), Some(429));
    }

    #[test]
    fn typed_retry_after_wins_and_is_capped() {
        let error = LlmError::http(
            429,
            Some(std::time::Duration::from_secs(7)),
            "slow down",
        );
        assert_eq!(error.retry_after(), Some(std::time::Duration::from_secs(7)));
        let error = LlmError::http(
            429,
            Some(std::time::Duration::from_secs(10_000)),
            "slow down",
        );
        assert_eq!(
            error.retry_after(),
            Some(std::time::Duration::from_secs(120))
        );
    }

    #[test]
    fn configuration_and_auth_failures_are_not_retryable() {
        assert!(!LlmError::Config("missing key".into()).is_retryable());
        assert!(!LlmError::Api("HTTP 401: unauthorized".into()).is_retryable());
        assert!(!LlmError::Api("403 forbidden".into()).is_retryable());
    }
}
