//! Native provider adapters.
//!
//! Every adapter implements the same object-safe [`LlmProvider`] trait, so the
//! agent loop never needs to know which wire protocol is in use.

use std::{env, sync::Arc};

use crate::llm::{LlmError, LlmProvider, ThinkingEffort};

pub mod anthropic;
mod catalog;
pub mod common;
pub mod gemini;
pub mod openai;

pub use anthropic::{AnthropicConfig, AnthropicProvider};
pub use catalog::EnvModelCatalog;
pub use gemini::{GeminiConfig, GeminiProvider};
pub use openai::{OpenAiConfig, OpenAiProvider, GONKA_CODE_BASE_URL, GONKA_CODE_MODELS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderKind {
    GonkaCode,
    OpenAi,
    Anthropic,
    Gemini,
}

impl ProviderKind {
    pub fn parse(value: &str) -> Result<Self, LlmError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "gonka-code" => Ok(Self::GonkaCode),
            "" | "openai" | "openai-compatible" => Ok(Self::OpenAi),
            "anthropic" | "claude" => Ok(Self::Anthropic),
            "gemini" | "google" => Ok(Self::Gemini),
            other => Err(LlmError::Config(format!(
                "unsupported GONKA_PROVIDER={other}; expected gonka-code, openai, anthropic or gemini"
            ))),
        }
    }
}

/// Selects a provider from `GONKA_PROVIDER` (case-insensitive):
/// `openai` (default), `gonka-code`, `anthropic` or `gemini`.
pub fn from_env() -> Result<Arc<dyn LlmProvider>, LlmError> {
    from_env_with_model(None)
}

/// Like [`from_env`], but optionally overrides the model chosen by the
/// provider's environment variable (used by `--model`).
pub fn from_env_with_model(model: Option<&str>) -> Result<Arc<dyn LlmProvider>, LlmError> {
    let requested = env::var("GONKA_PROVIDER").unwrap_or_else(|_| "openai".into());
    let model = model.map(str::trim).filter(|value| !value.is_empty());
    match ProviderKind::parse(&requested)? {
        ProviderKind::GonkaCode => {
            let configured_model = env::var("GONKA_MODEL").unwrap_or_default();
            let model = model.unwrap_or(configured_model.trim());
            let model = if model.is_empty() { GONKA_CODE_MODELS[0] } else { model };
            let effort = match env::var("GONKA_THINKING_EFFORT") {
                Ok(value) => ThinkingEffort::from_config(&value)?,
                Err(_) => None,
            };
            Ok(Arc::new(OpenAiProvider::gonka_code(model, effort)?))
        }
        ProviderKind::OpenAi => {
            let mut config = OpenAiConfig::from_env()?;
            if let Some(model) = model {
                config.model = model.to_string();
            }
            Ok(Arc::new(OpenAiProvider::new(config)?))
        }
        ProviderKind::Anthropic => {
            let mut config = AnthropicConfig::from_env()?;
            if let Some(model) = model {
                config.model = model.to_string();
            }
            Ok(Arc::new(AnthropicProvider::new(config)?))
        }
        ProviderKind::Gemini => {
            let mut config = GeminiConfig::from_env()?;
            if let Some(model) = model {
                config.model = model.to_string();
            }
            Ok(Arc::new(GeminiProvider::new(config)?))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_provider_aliases_case_insensitively() {
        assert_eq!(ProviderKind::parse("OpenAI").unwrap(), ProviderKind::OpenAi);
        assert_eq!(
            ProviderKind::parse("openai-compatible").unwrap(),
            ProviderKind::OpenAi
        );
        assert_eq!(
            ProviderKind::parse("Claude").unwrap(),
            ProviderKind::Anthropic
        );
        assert_eq!(ProviderKind::parse("google").unwrap(), ProviderKind::Gemini);
        assert_eq!(ProviderKind::parse("").unwrap(), ProviderKind::OpenAi);
    }

    #[test]
    fn unknown_provider_is_a_config_error() {
        let error = ProviderKind::parse("nope").unwrap_err();
        assert!(matches!(error, LlmError::Config(message) if message.contains("nope")));
    }
}
