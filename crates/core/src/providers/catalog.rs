//! Environment-configured model catalog for the line-oriented CLI. The TUI
//! uses its saved connection catalog instead; this keeps `list_models` and
//! `model` selection working in `gonka-cli` from the same env variables.

use std::{env, sync::Arc};

use serde_json::Value;

use crate::llm::{LlmProvider, ModelCatalog, ModelListFuture};

use super::common::http_client;
use super::{from_env_with_model, ProviderKind, GONKA_CODE_MODELS};

#[derive(Debug, Clone, Default)]
pub struct EnvModelCatalog;

impl ModelCatalog for EnvModelCatalog {
    fn provider_for(&self, model: Option<&str>) -> Result<Arc<dyn LlmProvider>, String> {
        from_env_with_model(model).map_err(|error| error.to_string())
    }

    fn fetch_models<'a>(&'a self) -> ModelListFuture<'a> {
        Box::pin(async move { fetch_env_models().await })
    }

    fn known_models(&self) -> Vec<String> {
        let requested = env::var("GONKA_PROVIDER").unwrap_or_default();
        if matches!(ProviderKind::parse(&requested), Ok(ProviderKind::GonkaCode)) {
            return GONKA_CODE_MODELS.iter().map(|model| model.to_string()).collect();
        }
        Vec::new()
    }

    fn provider_label(&self) -> String {
        match from_env_with_model(None) {
            Ok(provider) => format!("{} (environment)", provider.name()),
            Err(_) => "environment provider".into(),
        }
    }
}

async fn fetch_env_models() -> Result<Vec<String>, String> {
    let requested = env::var("GONKA_PROVIDER").unwrap_or_else(|_| "openai".into());
    let kind = ProviderKind::parse(&requested).map_err(|error| error.to_string())?;
    let url;
    let mut bearer = None;
    let mut api_key_header = None;
    let mut gemini_key = None;
    let mut anthropic_version = None;
    match kind {
        ProviderKind::GonkaCode => return Ok(GONKA_CODE_MODELS.iter().map(|model| model.to_string()).collect()),
        ProviderKind::OpenAi => {
            let config = super::OpenAiConfig::from_env().map_err(|error| error.to_string())?;
            let mut base = config.base_url.trim().trim_end_matches('/').to_string();
            if let Some(stripped) = base.strip_suffix("/chat/completions") {
                base = stripped.to_string();
            } else if let Some(stripped) = base.strip_suffix("/models") {
                base = stripped.to_string();
            }
            let root = reqwest::Url::parse(&base)
                .ok()
                .map(|url| url.path().trim_end_matches('/').to_string())
                .unwrap_or_default();
            if root.is_empty() {
                base.push_str("/v1");
            }
            url = format!("{base}/models");
            bearer = config.api_key;
        }
        ProviderKind::Anthropic => {
            let config = super::AnthropicConfig::from_env().map_err(|error| error.to_string())?;
            let base = config.base_url.trim().trim_end_matches('/');
            url = if base.ends_with("/v1") {
                format!("{base}/models")
            } else {
                format!("{base}/v1/models")
            };
            anthropic_version = Some(config.anthropic_version);
            api_key_header = config.api_key;
        }
        ProviderKind::Gemini => {
            let config = super::GeminiConfig::from_env().map_err(|error| error.to_string())?;
            let base = config.base_url.trim().trim_end_matches('/');
            url = if base.ends_with("/v1beta") {
                format!("{base}/models")
            } else {
                format!("{base}/v1beta/models")
            };
            gemini_key = config.api_key;
        }
    }
    let mut request = http_client().map_err(|error| error.to_string())?
        .get(&url)
        .header(reqwest::header::ACCEPT, "application/json");
    if let Some(version) = &anthropic_version {
        request = request.header("anthropic-version", version);
    }
    if let Some(key) = &bearer {
        request = request.bearer_auth(key.trim());
    }
    if let Some(key) = &api_key_header {
        request = request.header("x-api-key", key.trim());
    }
    if let Some(key) = &gemini_key {
        request = request.header("x-goog-api-key", key.trim());
    }
    let response = request
        .send()
        .await
        .map_err(|error| error.to_string())?;
    let status = response.status();
    if !status.is_success() {
        let detail = response.text().await.unwrap_or_default();
        let detail: String = detail.chars().take(800).collect();
        return Err(format!("HTTP {status}: {detail}"));
    }
    let value: Value = response
        .json()
        .await
        .map_err(|error| error.to_string())?;
    let mut models = parse_models(kind, &value);
    models.sort();
    models.dedup();
    if models.is_empty() {
        return Err("provider returned no models".into());
    }
    Ok(models)
}

fn parse_models(kind: ProviderKind, value: &Value) -> Vec<String> {
    match kind {
        ProviderKind::GonkaCode => unreachable!("built-in models are not fetched"),
        ProviderKind::Gemini => value
            .get("models")
            .and_then(Value::as_array)
            .map(|models| {
                models
                    .iter()
                    .filter(|model| {
                        model
                            .get("supportedGenerationMethods")
                            .and_then(Value::as_array)
                            .is_some_and(|methods| {
                                methods
                                    .iter()
                                    .filter_map(Value::as_str)
                                    .any(|method| method == "generateContent")
                            })
                    })
                    .filter_map(|model| model.get("name").and_then(Value::as_str))
                    .map(|name| name.strip_prefix("models/").unwrap_or(name).to_string())
                    .collect()
            })
            .unwrap_or_default(),
        ProviderKind::OpenAi => value
            .get("data")
            .and_then(Value::as_array)
            .map(|models| {
                models
                    .iter()
                    .filter_map(|model| model.get("id").and_then(Value::as_str))
                    .map(str::to_string)
                    .collect()
            })
            .or_else(|| {
                value.get("models").and_then(Value::as_array).map(|models| {
                    models
                        .iter()
                        .filter_map(|model| {
                            model
                                .get("name")
                                .or_else(|| model.get("model"))
                                .and_then(Value::as_str)
                        })
                        .map(str::to_string)
                        .collect()
                })
            })
            .unwrap_or_default(),
        ProviderKind::Anthropic => value
            .get("data")
            .and_then(Value::as_array)
            .map(|models| {
                models
                    .iter()
                    .filter_map(|model| model.get("id").and_then(Value::as_str))
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default(),
    }
}
