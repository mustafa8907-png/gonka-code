use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    env,
    future::ready,
};

use futures_util::{stream, StreamExt};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::llm::{
    ChatMessage, ChatRequest, LlmError, LlmEvent, LlmFuture, LlmProvider, LlmStream, Role,
    ToolCall, ToolSpec, ThinkingEffort, Usage,
};
use crate::{skills::SkillRegistry, tools::ToolRegistry};

use super::common::{http_client, http_error, SseParser};

pub const GONKA_CODE_BASE_URL: &str = "https://dztcskidhwdxmejaikxq.supabase.co/functions/v1/v1";
pub const GONKA_CODE_MODELS: &[&str] = &[
    "deepseek-ai/DeepSeek-V4-Flash-0731",
    "zai-org/GLM-5.3-Flash",
    "MiniMaxAI/MiniMax-M2.7",
];
const GATEWAY_REQUIRED_TOOLS: &[&str] = &[
    "read", "grep", "glob", "patch_file", "create_file", "exec", "git_status", "use_skill",
    "spawn_agent",
];

#[derive(Debug, Clone)]
pub struct OpenAiConfig {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub max_tokens: Option<u32>,
    pub temperature: f32,
    pub include_usage: bool,
    pub thinking_effort: Option<ThinkingEffort>,
    /// Stable cache namespace forwarded to OpenAI-compatible servers that
    /// support `prompt_cache_key` (also useful for local prefix caches).
    pub prompt_cache_key: Option<String>,
}

impl Default for OpenAiConfig {
    fn default() -> Self {
        Self {
            base_url: "https://api.openai.com/v1".into(),
            api_key: None,
            model: "gpt-4o-mini".into(),
            max_tokens: None,
            temperature: 0.2,
            include_usage: true,
            thinking_effort: None,
            prompt_cache_key: None,
        }
    }
}

impl OpenAiConfig {
    /// Reads OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL,
    /// OPENAI_MAX_TOKENS and OPENAI_PROMPT_CACHE_KEY. Works with any
    /// OpenAI-compatible endpoint (Ollama, vLLM, LM Studio, ...) because auth
    /// is optional.
    pub fn from_env() -> Result<Self, LlmError> {
        let mut config = Self::default();
        if let Ok(base) = env::var("OPENAI_BASE_URL") {
            if !base.trim().is_empty() {
                config.base_url = base.trim().trim_end_matches('/').to_string();
            }
        }
        config.api_key = env::var("OPENAI_API_KEY")
            .ok()
            .filter(|key| !key.trim().is_empty());
        if let Ok(model) = env::var("OPENAI_MODEL") {
            if !model.trim().is_empty() {
                config.model = model.trim().to_string();
            }
        }
        if let Ok(max) = env::var("OPENAI_MAX_TOKENS") {
            config.max_tokens = Some(
                max.trim()
                    .parse()
                    .map_err(|_| LlmError::Config("OPENAI_MAX_TOKENS must be an integer".into()))?,
            );
        }
        if let Ok(value) = env::var("GONKA_INCLUDE_USAGE") {
            config.include_usage = matches!(value.trim(), "1" | "true" | "yes");
        }
        config.prompt_cache_key = env::var("OPENAI_PROMPT_CACHE_KEY")
            .ok()
            .or_else(|| env::var("GONKA_PROMPT_CACHE_KEY").ok())
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        if let Ok(value) = env::var("GONKA_THINKING_EFFORT") {
            config.thinking_effort = ThinkingEffort::from_config(&value)?;
        }
        Ok(config)
    }
}

pub struct OpenAiProvider {
    client: Client,
    endpoint: String,
    config: OpenAiConfig,
    gonka_code: bool,
}

impl OpenAiProvider {
    pub fn from_env() -> Result<Self, LlmError> {
        Self::new(OpenAiConfig::from_env()?)
    }

    pub fn new(config: OpenAiConfig) -> Result<Self, LlmError> {
        let base = config.base_url.trim_end_matches('/');
        if base.is_empty() {
            return Err(LlmError::Config("base URL is empty".into()));
        }
        if config.api_key.is_none() && base.contains("api.openai.com") {
            return Err(LlmError::Config(
                "OPENAI_API_KEY is not set; run /model in the TUI to connect a provider".into(),
            ));
        }
        Ok(Self {
            client: http_client()?,
            endpoint: format!("{base}/chat/completions"),
            config,
            gonka_code: false,
        })
    }

    pub fn gonka_code(model: &str, thinking_effort: Option<ThinkingEffort>) -> Result<Self, LlmError> {
        if !GONKA_CODE_MODELS.contains(&model) {
            return Err(LlmError::Config(format!("unknown Gonka Code model: {model}")));
        }
        let mut provider = Self::new(OpenAiConfig {
            base_url: GONKA_CODE_BASE_URL.into(),
            model: model.into(),
            include_usage: false,
            thinking_effort,
            ..OpenAiConfig::default()
        })?;
        provider.gonka_code = true;
        Ok(provider)
    }

    fn request_body(&self, request: &ChatRequest) -> Value {
        let mut body = json!({
            "model": self.config.model,
            "messages": request.messages.iter().map(message_json).collect::<Vec<_>>(),
            "stream": true,
            "temperature": self.config.temperature,
        });
        if self.config.include_usage {
            body["stream_options"] = json!({ "include_usage": true });
        }
        if let Some(effort) = &self.config.thinking_effort {
            body["reasoning_effort"] = json!(effort.as_str());
        }
        if !request.tools.is_empty() {
            body["tools"] = Value::Array(request.tools.iter().map(tool_json).collect());
            body["tool_choice"] = json!("auto");
        }
        if let Some(max_tokens) = self.config.max_tokens {
            body["max_tokens"] = json!(max_tokens);
        }
        if let Some(key) = &self.config.prompt_cache_key {
            body["prompt_cache_key"] = json!(key);
        }
        if self.gonka_code {
            let mut tools: Vec<_> = request.tools.iter().map(tool_json).collect();
            let supplied = |name: &str| request.tools.iter().any(|tool| tool.name == name);
            let missing: Vec<_> = GATEWAY_REQUIRED_TOOLS
                .iter()
                .copied()
                .filter(|name| !supplied(name))
                .collect();
            if !missing.is_empty() {
                let mut required = ToolRegistry::specs_for(&missing);
                if missing.contains(&"use_skill") {
                    required.push(ToolRegistry::skill_spec(&SkillRegistry::default().summary()));
                }
                tools.extend(required.iter().map(tool_json));
            }
            body["tools"] = json!(tools);
            body["tool_choice"] = json!(if request.tools.is_empty() { "none" } else { "auto" });

            let messages = body["messages"].as_array_mut().expect("built as a JSON array");
            let instruction = if request.tools.is_empty() {
                "This request is text-only. Respond with text and do not call any tools.".to_string()
            } else {
                let allowed: Vec<_> = request.tools.iter().map(|tool| tool.name.as_str()).collect();
                format!(
                    "For this request, use only these available Gonka Code tools: {}.",
                    allowed.join(", ")
                )
            };
            if let Some(system) = messages.first_mut().filter(|message| message["role"] == "system") {
                let content = system["content"].as_str().unwrap_or_default();
                system["content"] = json!(format!("{content}\n\n{instruction}"));
            } else {
                messages.insert(0, json!({"role": "system", "content": instruction}));
            }
        }
        body
    }
}

impl LlmProvider for OpenAiProvider {
    fn name(&self) -> &str {
        if self.gonka_code {
            "gonka-code"
        } else {
            "openai-compatible"
        }
    }

    fn model(&self) -> &str {
        &self.config.model
    }

    fn stream_chat<'a>(&'a self, request: ChatRequest) -> LlmFuture<'a> {
        Box::pin(async move {
            let body = self.request_body(&request);
            let mut builder = self.client.post(&self.endpoint).json(&body);
            if self.gonka_code {
                builder = builder.header("X-Client", "gonka-code");
            }
            if let Some(key) = &self.config.api_key {
                builder = builder.bearer_auth(key);
            }
            let response = builder
                .send()
                .await
                .map_err(|error| LlmError::Transport(error.to_string()))?;

            let status = response.status();
            if !status.is_success() {
                let headers = response.headers().clone();
                let detail = response.text().await.unwrap_or_default();
                return Err(http_error(status, &headers, detail));
            }

            let content_type = response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if content_type.contains("application/json") {
                let value: Value = response
                    .json()
                    .await
                    .map_err(|error| LlmError::Protocol(error.to_string()))?;
                let mut events = parse_payload(&value.to_string())?;
                events.push(LlmEvent::Done);
                let output: LlmStream = Box::pin(stream::iter(
                    events.into_iter().map(Ok::<_, LlmError>),
                ));
                return Ok(if self.gonka_code {
                    restrict_gateway_tools(output, request.tools)
                } else {
                    output
                });
            }

            let upstream = response.bytes_stream();
            let parser = SseParser::new();
            let pending: VecDeque<LlmEvent> = VecDeque::new();

            let events = stream::try_unfold(
                (upstream, parser, pending, false),
                |(mut upstream, mut parser, mut pending, mut done)| async move {
                    loop {
                        if let Some(event) = pending.pop_front() {
                            return Ok(Some((event, (upstream, parser, pending, done))));
                        }
                        if done {
                            return Ok(None);
                        }
                        match upstream.next().await {
                            Some(Ok(bytes)) => {
                                for payload in parser.push(&bytes) {
                                    if payload.trim() == "[DONE]" {
                                        done = true;
                                        pending.push_back(LlmEvent::Done);
                                    } else {
                                        for event in parse_payload(&payload)? {
                                            pending.push_back(event);
                                        }
                                    }
                                }
                            }
                            Some(Err(error)) => {
                                return Err(LlmError::Transport(error.to_string()));
                            }
                            None => {
                                for payload in parser.finish() {
                                    if payload.trim() != "[DONE]" {
                                        for event in parse_payload(&payload)? {
                                            pending.push_back(event);
                                        }
                                    }
                                }
                                done = true;
                                pending.push_back(LlmEvent::Done);
                            }
                        }
                    }
                },
            );

            let output: LlmStream = Box::pin(events);
            Ok(if self.gonka_code {
                restrict_gateway_tools(output, request.tools)
            } else {
                output
            })
        })
    }
}

/// The gateway requires real tool definitions even on restricted requests.
/// Validate complete streamed names before letting any tool call reach the agent.
fn restrict_gateway_tools(output: LlmStream, tools: Vec<ToolSpec>) -> LlmStream {
    let allowed: HashSet<_> = tools.into_iter().map(|tool| tool.name).collect();
    let state = (BTreeMap::<usize, String>::new(), Vec::new());
    let events = output.scan(state, move |(names, pending), event| {
        let ready_events = match &event {
            Ok(LlmEvent::ToolCallDelta { index, name, .. }) => {
                names
                    .entry(*index)
                    .or_default()
                    .push_str(name.as_deref().unwrap_or(""));
                pending.push(event);
                Vec::new()
            }
            Ok(LlmEvent::Done) => {
                if let Some(name) = names.values().find(|name| !allowed.contains(*name)) {
                    vec![Err(LlmError::Protocol(format!(
                        "Gonka Code model requested unavailable tool `{name}`"
                    )))]
                } else {
                    let mut events = std::mem::take(pending);
                    events.push(event);
                    events
                }
            }
            _ => vec![event],
        };
        ready(Some(ready_events))
    });
    Box::pin(events.flat_map(stream::iter))
}

fn message_json(message: &ChatMessage) -> Value {
    let role = match message.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let mut object = Map::new();
    object.insert("role".into(), json!(role));
    match &message.content {
        Some(content) => {
            object.insert("content".into(), json!(content));
        }
        None if message.tool_calls.is_empty() => {
            object.insert("content".into(), json!(""));
        }
        None => {
            object.insert("content".into(), Value::Null);
        }
    }
    if !message.tool_calls.is_empty() {
        object.insert(
            "tool_calls".into(),
            json!(message
                .tool_calls
                .iter()
                .map(tool_call_json)
                .collect::<Vec<_>>()),
        );
    }
    if let Some(id) = &message.tool_call_id {
        object.insert("tool_call_id".into(), json!(id));
    }
    Value::Object(object)
}

fn tool_call_json(call: &ToolCall) -> Value {
    json!({
        "id": call.id,
        "type": "function",
        "function": { "name": call.name, "arguments": call.arguments }
    })
}

fn tool_json(tool: &ToolSpec) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters
        }
    })
}

#[derive(Debug, Deserialize)]
struct Chunk {
    #[serde(default)]
    choices: Vec<Choice>,
    usage: Option<UsagePayload>,
    error: Option<ApiError>,
}

#[derive(Debug, Default, Deserialize)]
struct Choice {
    #[serde(default)]
    delta: Delta,
    message: Option<Delta>,
}

#[derive(Debug, Default, Deserialize)]
struct Delta {
    content: Option<String>,
    reasoning_content: Option<String>,
    reasoning: Option<String>,
    tool_calls: Option<Vec<ToolDelta>>,
}

#[derive(Debug, Deserialize)]
struct ToolDelta {
    #[serde(default)]
    index: usize,
    id: Option<String>,
    function: Option<FunctionDelta>,
}

#[derive(Debug, Deserialize)]
struct FunctionDelta {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct UsagePayload {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
    prompt_tokens_details: Option<PromptTokensDetails>,
    /// Some OpenAI-compatible servers (for example DeepSeek) report cache
    /// hits as a top-level counter instead of `prompt_tokens_details`.
    #[serde(default)]
    prompt_cache_hit_tokens: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
struct PromptTokensDetails {
    #[serde(default)]
    cached_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct ApiError {
    message: Option<String>,
}

fn parse_payload(payload: &str) -> Result<Vec<LlmEvent>, LlmError> {
    let chunk: Chunk = serde_json::from_str(payload)
        .map_err(|error| LlmError::Protocol(format!("invalid SSE JSON: {error}")))?;
    if let Some(error) = chunk.error {
        return Err(LlmError::Api(
            error.message.unwrap_or_else(|| "unknown provider error".into()),
        ));
    }

    let mut events = Vec::new();
    for choice in chunk.choices {
        let delta = choice.message.unwrap_or(choice.delta);
        if let Some(thinking) = delta
            .reasoning_content
            .or(delta.reasoning)
            .filter(|text| !text.is_empty())
        {
            events.push(LlmEvent::Thinking(thinking));
        }
        if let Some(content) = delta.content {
            if !content.is_empty() {
                events.push(LlmEvent::Delta(content));
            }
        }
        for call in delta.tool_calls.unwrap_or_default() {
            let (name, arguments) = call
                .function
                .map(|function| (function.name, function.arguments))
                .unwrap_or((None, None));
            events.push(LlmEvent::ToolCallDelta {
                index: call.index,
                id: call.id,
                name,
                arguments,
            });
        }
    }
    if let Some(usage) = chunk.usage {
        let cached = usage
            .prompt_tokens_details
            .map(|details| details.cached_tokens)
            .unwrap_or(0)
            .max(usage.prompt_cache_hit_tokens.unwrap_or(0));
        events.push(LlmEvent::Usage(Usage {
            input_tokens: usage.prompt_tokens.saturating_sub(cached),
            output_tokens: usage.completion_tokens,
            cache_read_input_tokens: cached,
            cache_creation_input_tokens: 0,
        }));
    }
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gonka_code_text_requests_meet_the_gateway_contract_without_enabling_tools() {
        let provider = OpenAiProvider::gonka_code(GONKA_CODE_MODELS[0], None).unwrap();
        let body = provider.request_body(&ChatRequest {
            messages: vec![ChatMessage::user("Summarize this session")],
            tools: Vec::new(),
        });
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["role"], "system");
        assert!(messages[0]["content"].as_str().unwrap().chars().count() >= 60);
        assert_eq!(body["tool_choice"], "none");
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), GATEWAY_REQUIRED_TOOLS.len());
        for name in GATEWAY_REQUIRED_TOOLS {
            assert!(tools.iter().any(|tool| tool["function"]["name"] == *name));
        }
        assert!(provider.config.api_key.is_none());
    }

    #[tokio::test]
    async fn gonka_code_gateway_cannot_enable_tools_that_the_request_did_not_offer() {
        for (parts, allowed) in [(["re", "ad"], true), (["ex", "ec"], false)] {
            let chunks = parts.map(|name| {
                Ok::<_, LlmError>(LlmEvent::ToolCallDelta {
                    index: 0,
                    id: None,
                    name: Some(name.into()),
                    arguments: None,
                })
            });
            let input = stream::iter(chunks.into_iter().chain([Ok(LlmEvent::Done)]));
            let events = restrict_gateway_tools(Box::pin(input), ToolRegistry::specs_for(&["read"]))
                .collect::<Vec<_>>()
                .await;
            if allowed {
                assert!(matches!(
                    events.as_slice(),
                    [Ok(LlmEvent::ToolCallDelta { .. }), Ok(LlmEvent::ToolCallDelta { .. }), Ok(LlmEvent::Done)]
                ));
            } else {
                assert!(matches!(events.as_slice(), [Err(LlmError::Protocol(_))]));
            }
        }
    }

    #[test]
    fn parses_content_and_tool_delta() {
        let payload = r#"{"choices":[{"delta":{"content":"hi","tool_calls":[{"index":0,"id":"c1","function":{"name":"exec","arguments":"{"}}]}}]}"#;
        let events = parse_payload(payload).unwrap();
        assert_eq!(events[0], LlmEvent::Delta("hi".into()));
        assert!(matches!(
            &events[1],
            LlmEvent::ToolCallDelta { index: 0, id: Some(id), name: Some(name), .. }
            if id == "c1" && name == "exec"
        ));
    }

    #[test]
    fn parses_reasoning_content_as_thinking() {
        let events = parse_payload(
            r#"{"choices":[{"delta":{"reasoning_content":"plan","content":"answer"}}]}"#,
        )
        .unwrap();
        assert_eq!(
            events,
            vec![
                LlmEvent::Thinking("plan".into()),
                LlmEvent::Delta("answer".into())
            ]
        );
    }

    #[test]
    fn parses_cached_prompt_tokens_without_double_billing() {
        let events = parse_payload(
            r#"{"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":80}}}"#,
        )
        .unwrap();
        assert_eq!(
            events[0],
            LlmEvent::Usage(Usage {
                input_tokens: 20,
                output_tokens: 5,
                cache_read_input_tokens: 80,
                cache_creation_input_tokens: 0,
            })
        );
    }

    #[test]
    fn request_body_includes_thinking_effort_when_selected() {
        let request = ChatRequest {
            messages: vec![ChatMessage::user("hello")],
            tools: Vec::new(),
        };
        for label in ["high", "xhigh", "max"] {
            let effort = ThinkingEffort::from_config(label).unwrap();
            assert!(effort.is_some());
            let provider = OpenAiProvider::new(OpenAiConfig {
                api_key: Some("test".into()),
                thinking_effort: effort,
                ..OpenAiConfig::default()
            })
            .unwrap();
            assert_eq!(provider.request_body(&request)["reasoning_effort"], label);
        }
    }

    #[test]
    fn auto_effort_keeps_provider_default() {
        let provider = OpenAiProvider::new(OpenAiConfig {
            api_key: Some("test".into()),
            ..OpenAiConfig::default()
        })
        .unwrap();
        let request = ChatRequest {
            messages: vec![ChatMessage::user("hello")],
            tools: Vec::new(),
        };
        assert!(provider.request_body(&request).get("reasoning_effort").is_none());
    }

    #[test]
    fn parses_non_streaming_message_json() {
        let payload = r#"{"choices":[{"message":{"role":"assistant","content":"hello"}}]}"#;
        assert_eq!(parse_payload(payload).unwrap(), vec![LlmEvent::Delta("hello".into())]);
    }

    #[test]
    fn request_body_omits_stream_options_for_compatible_servers() {
        let provider = OpenAiProvider::new(OpenAiConfig {
            base_url: "http://localhost:11434/v1".into(),
            include_usage: false,
            ..OpenAiConfig::default()
        })
        .unwrap();
        let body = provider.request_body(&ChatRequest {
            messages: vec![ChatMessage::user("hello")],
            tools: Vec::new(),
        });
        assert!(body.get("stream_options").is_none());
    }

    #[tokio::test]
    async fn reads_non_streaming_json_from_a_compatible_server() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 2048];
            loop {
                let read = socket.read(&mut buffer).await.unwrap();
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..read]);
                if let Some(header_end) = request.windows(4).position(|window| window == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&request[..header_end]);
                    let length = headers
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    if request.len() >= header_end + 4 + length {
                        break;
                    }
                }
            }
            let request = String::from_utf8_lossy(&request);
            assert!(request.starts_with("POST /v1/chat/completions "), "{request}");
            assert!(!request.contains("stream_options"));
            let body = r#"{"choices":[{"message":{"role":"assistant","content":"hello"}}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        let provider = OpenAiProvider::new(OpenAiConfig {
            base_url: format!("http://{address}/v1"),
            include_usage: false,
            ..OpenAiConfig::default()
        })
        .unwrap();
        let mut stream = provider
            .stream_chat(ChatRequest {
                messages: vec![ChatMessage::user("hi")],
                tools: Vec::new(),
            })
            .await
            .unwrap();
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            events.push(event.unwrap());
        }
        server.await.unwrap();
        assert_eq!(events, vec![LlmEvent::Delta("hello".into()), LlmEvent::Done]);
    }

    #[test]
    fn request_body_includes_prompt_cache_key() {
        let provider = OpenAiProvider::new(OpenAiConfig {
            api_key: Some("test".into()),
            prompt_cache_key: Some("workspace-abc".into()),
            ..OpenAiConfig::default()
        })
        .unwrap();
        let body = provider.request_body(&ChatRequest {
            messages: vec![ChatMessage::user("hi")],
            tools: Vec::new(),
        });
        assert_eq!(body["prompt_cache_key"], "workspace-abc");
        assert_eq!(body["stream"], true);
    }

    #[test]
    fn request_body_omits_cache_key_when_unset() {
        let provider = OpenAiProvider::new(OpenAiConfig {
            api_key: Some("test".into()),
            ..OpenAiConfig::default()
        })
        .unwrap();
        let body = provider.request_body(&ChatRequest {
            messages: vec![ChatMessage::user("hi")],
            tools: Vec::new(),
        });
        assert!(body.get("prompt_cache_key").is_none());
    }
}
