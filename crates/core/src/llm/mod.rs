use std::{future::Future, pin::Pin, sync::Arc};

use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub mod openai;
pub mod unconfigured;

/// A reasoning/thinking effort level.
///
/// The built-in levels cover the values most providers share, but the type is
/// deliberately open-ended: a model or broker may advertise effort names that
/// are not built in here (for example `ultra` or `none`), and those are kept
/// verbatim as [`ThinkingEffort::Custom`] so they can be listed in the picker
/// and sent back to the provider unchanged. Serializes as the plain wire
/// string (`"high"`, `"ultra"`, ...) for backward compatibility with saved
/// provider files.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ThinkingEffort {
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
    /// A model/provider-advertised effort with no built-in equivalent. The
    /// string is the exact token the provider advertised (trimmed).
    Custom(String),
}

impl ThinkingEffort {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
            Self::Custom(name) => name.as_str(),
        }
    }

    /// Lower-cased wire name, for case-insensitive comparisons and dedup
    /// (a fetched `"HIGH"` and the built-in `High` are the same effort).
    pub fn canonical(&self) -> String {
        self.as_str().trim().to_ascii_lowercase()
    }

    /// Whether this effort is one of the built-in levels (as opposed to a
    /// model-specific [`ThinkingEffort::Custom`] value).
    pub fn is_builtin(&self) -> bool {
        !matches!(self, Self::Custom(_))
    }

    /// Display name for pickers: the familiar title for built-ins, and the
    /// provider-advertised token verbatim for custom efforts.
    pub fn display_name(&self) -> String {
        match self {
            Self::Minimal => "Minimal".to_string(),
            Self::Low => "Low".to_string(),
            Self::Medium => "Medium".to_string(),
            Self::High => "High".to_string(),
            Self::XHigh => "XHigh".to_string(),
            Self::Max => "Max".to_string(),
            Self::Custom(name) => name.clone(),
        }
    }

    /// Parses a single effort token. Known names (and common synonyms) map to
    /// the built-in levels; any other single token (letters, digits, `-`,
    /// `_`, `.`) is preserved as [`ThinkingEffort::Custom`]. Returns `None`
    /// for empty/`auto`/`default` input and for anything that is not a single
    /// token.
    pub fn parse(value: &str) -> Option<Self> {
        let value = value.trim();
        if value.is_empty()
            || value.len() > 64
            || !value
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        {
            return None;
        }
        match value.to_ascii_lowercase().as_str() {
            "auto" | "default" => None,
            "minimal" | "min" | "minimum" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "x-high" | "x_high" | "extrahigh" | "extra-high" | "extra_high" => {
                Some(Self::XHigh)
            }
            "max" | "maximum" => Some(Self::Max),
            _ => Some(Self::Custom(value.to_string())),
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

    /// Maps an effort onto a provider token budget scale (Anthropic
    /// `budget_tokens`, Gemini `thinkingBudget`). Custom efforts are mapped
    /// by name: minimal/none-like values get the smallest budget, anything
    /// mentioning extra-high/xhigh gets the xhigh budget, ultra/maximum the
    /// largest, and unknown names fall back to the high budget so a
    /// model-specific effort always enables meaningful thinking.
    pub fn budget_tokens(
        &self,
        minimal: u32,
        low: u32,
        medium: u32,
        high: u32,
        xhigh: u32,
        max: u32,
    ) -> u32 {
        match self {
            Self::Minimal => minimal,
            Self::Low => low,
            Self::Medium => medium,
            Self::High => high,
            Self::XHigh => xhigh,
            Self::Max => max,
            Self::Custom(_) => {
                let name = self.canonical();
                if matches!(
                    name.as_str(),
                    "minimal" | "min" | "minimum" | "none" | "off" | "disabled" | "no"
                ) {
                    minimal
                } else if name.contains("ultra")
                    || name.contains("maximum")
                    || name == "supreme"
                {
                    max
                } else if name.contains("xhigh")
                    || name.contains("x-high")
                    || name.contains("extra")
                {
                    xhigh
                } else if name.contains("high") {
                    high
                } else if name.contains("medium") || name.contains("med") {
                    medium
                } else if name.contains("low") {
                    low
                } else {
                    high
                }
            }
        }
    }
}

impl Serialize for ThinkingEffort {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ThinkingEffort {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct EffortVisitor;

        impl serde::de::Visitor<'_> for EffortVisitor {
            type Value = ThinkingEffort;

            fn expecting(
                &self,
                formatter: &mut std::fmt::Formatter<'_>,
            ) -> std::fmt::Result {
                formatter.write_str("a thinking effort string")
            }

            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
                // `parse` rejects auto/default (the picker-only pseudo
                // level); a serialized effort is always a real level, so
                // keep even those tokens verbatim instead of failing the
                // whole saved-connection load.
                Ok(ThinkingEffort::parse(value)
                    .unwrap_or_else(|| ThinkingEffort::Custom(value.trim().to_string())))
            }

            fn visit_string<E: serde::de::Error>(self, value: String) -> Result<Self::Value, E> {
                self.visit_str(&value)
            }
        }

        deserializer.deserialize_str(EffortVisitor)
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

pub type ModelListFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Vec<String>, String>> + Send + 'a>>;

/// Resolves model names for sub-agents and lists the models available from
/// the connected provider. Clients with a single fixed provider can keep the
/// default [`SingleModelCatalog`]; clients that support several models (the
/// TUI's saved broker connection, for example) implement this trait.
pub trait ModelCatalog: Send + Sync {
    /// Builds a provider for `model`. `None` (or an empty name) returns the
    /// parent's active model. Unknown models may return a user-facing error.
    fn provider_for(&self, model: Option<&str>) -> Result<Arc<dyn LlmProvider>, String>;

    /// Cached/known model ids. Empty means "not known yet; fetch live".
    fn known_models(&self) -> Vec<String> {
        Vec::new()
    }

    /// Fetches the live model list from the connected provider.
    fn fetch_models<'a>(&'a self) -> ModelListFuture<'a> {
        Box::pin(async move {
            let models = self.known_models();
            if models.is_empty() {
                Err("model listing is not supported by this client".into())
            } else {
                Ok(models)
            }
        })
    }

    /// Human-readable provider label for tool output.
    fn provider_label(&self) -> String {
        String::new()
    }
}

/// Default catalog for a single connected provider: only its active model can
/// be used by sub-agents.
pub struct SingleModelCatalog {
    provider: Arc<dyn LlmProvider>,
}

impl SingleModelCatalog {
    pub fn new(provider: Arc<dyn LlmProvider>) -> Self {
        Self { provider }
    }
}

impl ModelCatalog for SingleModelCatalog {
    fn provider_for(&self, model: Option<&str>) -> Result<Arc<dyn LlmProvider>, String> {
        match model.map(str::trim).filter(|model| !model.is_empty()) {
            None => Ok(self.provider.clone()),
            Some(model) if model == self.provider.model() => Ok(self.provider.clone()),
            Some(model) => Err(format!(
                "model '{model}' is not available from this client; \
                 omit the model to use '{}'",
                self.provider.model()
            )),
        }
    }

    fn known_models(&self) -> Vec<String> {
        let model = self.provider.model().trim();
        if model.is_empty() || model == "-" {
            Vec::new()
        } else {
            vec![model.to_string()]
        }
    }

    fn provider_label(&self) -> String {
        self.provider.name().to_string()
    }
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
    fn parses_builtin_synonyms_and_model_specific_efforts() {
        use super::ThinkingEffort;

        assert_eq!(ThinkingEffort::parse("minimal"), Some(ThinkingEffort::Minimal));
        assert_eq!(ThinkingEffort::parse("minimum"), Some(ThinkingEffort::Minimal));
        assert_eq!(ThinkingEffort::parse("med"), Some(ThinkingEffort::Medium));
        assert_eq!(ThinkingEffort::parse("x-high"), Some(ThinkingEffort::XHigh));
        assert_eq!(ThinkingEffort::parse("maximum"), Some(ThinkingEffort::Max));
        // Names outside the built-in list are preserved verbatim instead of
        // being rejected, so a model advertising them stays selectable.
        assert_eq!(
            ThinkingEffort::parse("ultra"),
            Some(ThinkingEffort::Custom("ultra".into()))
        );
        assert_eq!(
            ThinkingEffort::parse("none"),
            Some(ThinkingEffort::Custom("none".into()))
        );
        assert_eq!(
            ThinkingEffort::from_config("ultra").unwrap(),
            Some(ThinkingEffort::Custom("ultra".into()))
        );
        assert_eq!(ThinkingEffort::from_config("auto").unwrap(), None);
        assert_eq!(ThinkingEffort::parse("auto"), None);
        assert_eq!(ThinkingEffort::parse(""), None);
        assert_eq!(ThinkingEffort::parse("deep think"), None);
        assert_eq!(ThinkingEffort::parse("high!"), None);
    }

    #[test]
    fn effort_serializes_as_wire_string_and_round_trips() {
        use super::ThinkingEffort;

        assert_eq!(
            serde_json::to_string(&ThinkingEffort::High).unwrap(),
            "\"high\""
        );
        assert_eq!(
            serde_json::to_string(&ThinkingEffort::Custom("ultra".into())).unwrap(),
            "\"ultra\""
        );
        assert_eq!(
            serde_json::from_str::<ThinkingEffort>("\"high\"").unwrap(),
            ThinkingEffort::High
        );
        assert_eq!(
            serde_json::from_str::<ThinkingEffort>("\"ultra\"").unwrap(),
            ThinkingEffort::Custom("ultra".into())
        );
    }

    #[test]
    fn custom_effort_budgets_follow_the_advertised_name() {
        use super::ThinkingEffort;

        let budget = |effort: &ThinkingEffort| effort.budget_tokens(512, 1_024, 4_096, 8_192, 12_288, 16_384);
        assert_eq!(budget(&ThinkingEffort::Minimal), 512);
        assert_eq!(budget(&ThinkingEffort::Custom("none".into())), 512);
        assert_eq!(budget(&ThinkingEffort::Custom("ultra".into())), 16_384);
        assert_eq!(budget(&ThinkingEffort::Custom("extra-deep".into())), 12_288);
        // Unknown names still enable thinking at the high budget.
        assert_eq!(budget(&ThinkingEffort::Custom("turbo".into())), 8_192);
    }

    #[test]
    fn configuration_and_auth_failures_are_not_retryable() {
        assert!(!LlmError::Config("missing key".into()).is_retryable());
        assert!(!LlmError::Api("HTTP 401: unauthorized".into()).is_retryable());
        assert!(!LlmError::Api("403 forbidden".into()).is_retryable());
    }
}
