use std::{
    collections::{HashMap, VecDeque},
    env,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use futures_util::{stream, StreamExt};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::llm::{
    ChatMessage, ChatRequest, LlmError, LlmEvent, LlmFuture, LlmProvider, LlmStream, Role,
    ToolSpec, ThinkingEffort, Usage,
};

use super::common::{http_client, http_error, SseParser};

/// Gemini does not provide tool-call ids. A process-wide counter keeps ids
/// unique across every request, so historical function responses still map to
/// the right function name.
static TOOL_CALL_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct GeminiConfig {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub max_tokens: Option<u32>,
    pub thinking_effort: Option<ThinkingEffort>,
    pub temperature: f32,
}

impl Default for GeminiConfig {
    fn default() -> Self {
        Self {
            base_url: "https://generativelanguage.googleapis.com".into(),
            api_key: None,
            model: "gemini-2.5-flash".into(),
            max_tokens: None,
            thinking_effort: None,
            temperature: 0.2,
        }
    }
}

impl GeminiConfig {
    /// Reads GEMINI_BASE_URL, GEMINI_API_KEY (or GOOGLE_API_KEY),
    /// GEMINI_MODEL, GEMINI_MAX_TOKENS and GEMINI_TEMPERATURE.
    pub fn from_env() -> Result<Self, LlmError> {
        let mut config = Self::default();
        if let Ok(base) = env::var("GEMINI_BASE_URL") {
            if !base.trim().is_empty() {
                config.base_url = base.trim().trim_end_matches('/').to_string();
            }
        }
        config.api_key = env::var("GEMINI_API_KEY")
            .ok()
            .or_else(|| env::var("GOOGLE_API_KEY").ok())
            .map(|key| key.trim().to_string())
            .filter(|key| !key.is_empty());
        if let Ok(model) = env::var("GEMINI_MODEL") {
            if !model.trim().is_empty() {
                config.model = model.trim().to_string();
            }
        }
        if let Ok(max) = env::var("GEMINI_MAX_TOKENS") {
            config.max_tokens = Some(
                max.trim()
                    .parse()
                    .map_err(|_| LlmError::Config("GEMINI_MAX_TOKENS must be an integer".into()))?,
            );
        }
        if let Ok(temperature) = env::var("GEMINI_TEMPERATURE") {
            config.temperature = temperature
                .trim()
                .parse()
                .map_err(|_| LlmError::Config("GEMINI_TEMPERATURE must be a number".into()))?;
        }
        if let Ok(value) = env::var("GONKA_THINKING_EFFORT") {
            config.thinking_effort = ThinkingEffort::from_config(&value)?;
        }
        Ok(config)
    }
}

pub struct GeminiProvider {
    client: Client,
    endpoint: String,
    config: GeminiConfig,
}

impl GeminiProvider {
    pub fn from_env() -> Result<Self, LlmError> {
        Self::new(GeminiConfig::from_env()?)
    }

    pub fn new(config: GeminiConfig) -> Result<Self, LlmError> {
        let base = config.base_url.trim_end_matches('/');
        if base.is_empty() {
            return Err(LlmError::Config("base URL is empty".into()));
        }
        if config.api_key.is_none() && base.contains("googleapis.com") {
            return Err(LlmError::Config(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set; run /model in the TUI to connect a provider"
                    .into(),
            ));
        }
        let endpoint = if base.ends_with("/v1beta") {
            format!(
                "{base}/models/{}:streamGenerateContent?alt=sse",
                config.model
            )
        } else {
            format!(
                "{base}/v1beta/models/{}:streamGenerateContent?alt=sse",
                config.model
            )
        };
        Ok(Self {
            client: http_client()?,
            endpoint,
            config,
        })
    }

    fn request_body(&self, request: &ChatRequest) -> Value {
        let (system, contents) = convert_messages(&request.messages);
        let mut generation = json!({ "temperature": self.config.temperature });
        if let Some(effort) = self.config.thinking_effort {
            let budget = match effort {
                ThinkingEffort::Low => 512,
                ThinkingEffort::Medium => 2_048,
                ThinkingEffort::High => 8_192,
                ThinkingEffort::XHigh => 12_288,
                ThinkingEffort::Max => 24_576,
            };
            generation["thinkingConfig"] = json!({ "thinkingBudget": budget });
        }
        if let Some(max_tokens) = self.config.max_tokens {
            generation["maxOutputTokens"] = json!(max_tokens);
        }
        let mut body = json!({
            "contents": contents,
            "generationConfig": generation,
        });
        if let Some(system) = system {
            body["systemInstruction"] = json!({ "parts": [{ "text": system }] });
        }
        if !request.tools.is_empty() {
            let declarations: Vec<Value> = request.tools.iter().map(tool_json).collect();
            body["tools"] = json!([{ "functionDeclarations": declarations }]);
        }
        body
    }
}

impl LlmProvider for GeminiProvider {
    fn name(&self) -> &str {
        "gemini"
    }

    fn model(&self) -> &str {
        &self.config.model
    }

    fn stream_chat<'a>(&'a self, request: ChatRequest) -> LlmFuture<'a> {
        Box::pin(async move {
            let body = self.request_body(&request);
            let mut builder = self
                .client
                .post(&self.endpoint)
                .header("accept", "text/event-stream")
                .json(&body);
            if let Some(key) = &self.config.api_key {
                builder = builder.header("x-goog-api-key", key);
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

            let upstream = response.bytes_stream();
            let parser = SseParser::new();
            let pending: VecDeque<LlmEvent> = VecDeque::new();
            let state = StreamState::default();

            let events = stream::try_unfold(
                (upstream, parser, pending, state, false, None),
                |(mut upstream, mut parser, mut pending, mut state, mut done, mut pending_error)| async move {
                    loop {
                        if let Some(event) = pending.pop_front() {
                            return Ok(Some((
                                event,
                                (upstream, parser, pending, state, done, pending_error),
                            )));
                        }
                        if let Some(error) = pending_error.take() {
                            return Err(error);
                        }
                        if done {
                            return Ok(None);
                        }
                        match upstream.next().await {
                            Some(Ok(bytes)) => {
                                for payload in parser.push(&bytes) {
                                    if payload.trim() == "[DONE]" {
                                        done = true;
                                        if !state.done {
                                            state.done = true;
                                            if !state.usage.is_zero() {
                                                pending.push_back(LlmEvent::Usage(state.usage));
                                            }
                                        }
                                        pending.push_back(LlmEvent::Done);
                                    } else {
                                        for event in parse_chunk(&payload, &mut state)? {
                                            if matches!(event, LlmEvent::Done) {
                                                done = true;
                                            }
                                            pending.push_back(event);
                                        }
                                    }
                                }
                            }
                            Some(Err(error)) => {
                                return Err(LlmError::Transport(error.to_string()));
                            }
                            None => {
                                // EOF is only a normal end when a credible
                                // terminator arrived: a candidate
                                // `finishReason` (handled in `parse_chunk`,
                                // which queues usage + `Done`) or a complete
                                // `[DONE]` sentinel. The final unterminated
                                // SSE payload may still carry that
                                // terminator; anything else is truncated and
                                // surfaces as a retryable error after queued
                                // events drain, never as a synthetic `Done`.
                                let unfinished = parser.has_unfinished_input();
                                for payload in parser.finish() {
                                    if payload.trim() == "[DONE]" {
                                        if !state.done {
                                            state.done = true;
                                            if !state.usage.is_zero() {
                                                pending.push_back(LlmEvent::Usage(state.usage));
                                            }
                                            pending.push_back(LlmEvent::Done);
                                        }
                                    } else {
                                        for event in parse_chunk(&payload, &mut state)? {
                                            pending.push_back(event);
                                        }
                                    }
                                }
                                if !state.done {
                                    pending_error = Some(LlmError::Protocol(
                                        if unfinished && parser.has_unfinished_input() {
                                            "Gemini stream ended with an incomplete SSE event before finishReason"
                                        } else {
                                            "Gemini stream ended before finishReason"
                                        }
                                        .into(),
                                    ));
                                }
                                done = true;
                            }
                        }
                    }
                },
            );

            let output: LlmStream = Box::pin(events);
            Ok(output)
        })
    }
}

fn convert_messages(messages: &[ChatMessage]) -> (Option<String>, Vec<Value>) {
    let system = messages
        .iter()
        .filter(|message| message.role == Role::System)
        .filter_map(|message| message.content.as_deref())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    let system = (!system.is_empty()).then_some(system);

    let mut contents: Vec<Value> = Vec::new();
    let mut tool_names: HashMap<String, String> = HashMap::new();
    for message in messages {
        match message.role {
            Role::System => {}
            Role::User => {
                let text = message.content.clone().unwrap_or_default();
                push_parts(&mut contents, "user", vec![json!({ "text": text })]);
            }
            Role::Assistant => {
                let mut parts = Vec::new();
                if let Some(text) = &message.content {
                    if !text.is_empty() {
                        parts.push(json!({ "text": text }));
                    }
                }
                for call in &message.tool_calls {
                    tool_names.insert(call.id.clone(), call.name.clone());
                    let args = serde_json::from_str::<Value>(&call.arguments)
                        .unwrap_or_else(|_| json!({}));
                    let args = if args.is_object() {
                        args
                    } else {
                        json!({ "value": args })
                    };
                    parts.push(json!({
                        "functionCall": { "name": call.name, "args": args }
                    }));
                }
                if !parts.is_empty() {
                    push_parts(&mut contents, "model", parts);
                }
            }
            Role::Tool => {
                let name = message
                    .tool_call_id
                    .as_ref()
                    .and_then(|id| tool_names.get(id))
                    .cloned()
                    .unwrap_or_else(|| "tool".to_string());
                let response = json!({
                    "result": message.content.clone().unwrap_or_default()
                });
                push_parts(
                    &mut contents,
                    "user",
                    vec![json!({
                        "functionResponse": { "name": name, "response": response }
                    })],
                );
            }
        }
    }
    (system, contents)
}

fn push_parts(contents: &mut Vec<Value>, role: &str, parts: Vec<Value>) {
    if let Some(last) = contents.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some(role) {
            if let Some(existing) = last.get_mut("parts").and_then(Value::as_array_mut) {
                existing.extend(parts);
                return;
            }
        }
    }
    contents.push(json!({ "role": role, "parts": parts }));
}

fn tool_json(tool: &ToolSpec) -> Value {
    json!({
        "name": tool.name,
        "description": tool.description,
        "parameters": sanitize_schema(tool.parameters.clone()),
    })
}

/// Gemini's OpenAPI subset rejects a few JSON-Schema keywords. The tool
/// schemas only need `type`, `properties`, `required`, `items` and `enum`, so
/// strip `additionalProperties` recursively instead of maintaining a second
/// schema dialect.
fn sanitize_schema(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut output = serde_json::Map::new();
            for (key, value) in map {
                if key == "additionalProperties" {
                    continue;
                }
                if key == "type" {
                    if let Some(type_name) = value.as_str() {
                        output.insert(key, json!(gemini_type(type_name)));
                        continue;
                    }
                }
                output.insert(key, sanitize_schema(value));
            }
            Value::Object(output)
        }
        Value::Array(values) => Value::Array(values.into_iter().map(sanitize_schema).collect()),
        other => other,
    }
}

/// Gemini's REST schema enum uses upper-case type names.
fn gemini_type(value: &str) -> String {
    match value.to_ascii_lowercase().as_str() {
        "object" => "OBJECT",
        "string" => "STRING",
        "integer" => "INTEGER",
        "number" => "NUMBER",
        "boolean" => "BOOLEAN",
        "array" => "ARRAY",
        _ => return value.to_string(),
    }
    .to_string()
}

#[derive(Debug, Default)]
struct StreamState {
    usage: Usage,
    tool_index: usize,
    done: bool,
}

#[derive(Debug, Deserialize)]
struct Chunk {
    #[serde(default)]
    candidates: Vec<Candidate>,
    #[serde(rename = "usageMetadata")]
    usage_metadata: Option<UsageMetadata>,
    error: Option<ApiError>,
}

#[derive(Debug, Deserialize)]
struct Candidate {
    content: Option<Content>,
    #[serde(rename = "finishReason")]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Content {
    #[serde(default)]
    parts: Vec<Part>,
}

#[derive(Debug, Deserialize)]
struct Part {
    text: Option<String>,
    #[serde(rename = "functionCall")]
    function_call: Option<FunctionCall>,
    thought: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct FunctionCall {
    name: Option<String>,
    args: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
struct UsageMetadata {
    #[serde(rename = "promptTokenCount", default)]
    prompt_token_count: u32,
    #[serde(rename = "candidatesTokenCount", default)]
    candidates_token_count: u32,
    #[serde(rename = "cachedContentTokenCount", default)]
    cached_content_token_count: u32,
}

impl UsageMetadata {
    fn into_usage(self) -> Usage {
        let cached = self.cached_content_token_count;
        Usage {
            input_tokens: self.prompt_token_count.saturating_sub(cached),
            output_tokens: self.candidates_token_count,
            cache_read_input_tokens: cached,
            cache_creation_input_tokens: 0,
        }
    }
}

#[derive(Debug, Deserialize)]
struct ApiError {
    message: Option<String>,
}

fn next_tool_call_id() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0);
    let counter = TOOL_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("call_{millis}_{counter}")
}

fn parse_chunk(payload: &str, state: &mut StreamState) -> Result<Vec<LlmEvent>, LlmError> {
    let chunk: Chunk = serde_json::from_str(payload)
        .map_err(|error| LlmError::Protocol(format!("invalid Gemini SSE JSON: {error}")))?;
    if let Some(error) = chunk.error {
        return Err(LlmError::Api(
            error
                .message
                .unwrap_or_else(|| "unknown Gemini error".into()),
        ));
    }

    let mut events = Vec::new();
    let mut finished = false;
    for candidate in chunk.candidates {
        if let Some(reason) = &candidate.finish_reason {
            if !reason.trim().is_empty() {
                finished = true;
            }
        }
        let Some(content) = candidate.content else {
            continue;
        };
        for part in content.parts {
            if let Some(text) = part.text {
                if !text.is_empty() {
                    if part.thought == Some(true) {
                        events.push(LlmEvent::Thinking(text));
                    } else {
                        events.push(LlmEvent::Delta(text));
                    }
                }
            }
            if let Some(call) = part.function_call {
                let index = state.tool_index;
                state.tool_index = state.tool_index.saturating_add(1);
                let arguments = match call.args {
                    Some(Value::Object(map)) => Value::Object(map).to_string(),
                    Some(other) => json!({ "value": other }).to_string(),
                    None => "{}".to_string(),
                };
                events.push(LlmEvent::ToolCallDelta {
                    index,
                    id: Some(next_tool_call_id()),
                    name: call.name,
                    arguments: Some(arguments),
                });
            }
        }
    }
    if let Some(usage) = chunk.usage_metadata {
        state.usage = state.usage.merge(usage.into_usage());
    }
    // A `finishReason` chunk is Gemini's credible terminator. Merge its
    // `usageMetadata` first (above) so the terminal usage snapshot is not
    // lost, then queue usage + `Done` exactly once.
    if finished && !state.done {
        state.done = true;
        if !state.usage.is_zero() {
            events.push(LlmEvent::Usage(state.usage));
        }
        events.push(LlmEvent::Done);
    }
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provider() -> GeminiProvider {
        GeminiProvider::new(GeminiConfig {
            api_key: Some("test".into()),
            ..GeminiConfig::default()
        })
        .unwrap()
    }

    #[test]
    fn request_body_sets_supported_thinking_budget() {
        let provider = GeminiProvider::new(GeminiConfig {
            api_key: Some("test".into()),
            thinking_effort: Some(ThinkingEffort::Low),
            ..GeminiConfig::default()
        })
        .unwrap();
        let request = ChatRequest {
            messages: vec![ChatMessage::user("hello")],
            tools: Vec::new(),
        };
        let body = provider.request_body(&request);
        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["thinkingBudget"],
            512
        );
    }

    #[test]
    fn request_body_uses_system_instruction_and_sanitized_tools() {
        let request = ChatRequest {
            messages: vec![
                ChatMessage::system("stable prefix"),
                ChatMessage::user("hello"),
            ],
            tools: vec![ToolSpec {
                name: "exec".into(),
                description: "run".into(),
                parameters: json!({
                    "type": "object",
                    "properties": { "cmd": { "type": "string" } },
                    "required": ["cmd"],
                    "additionalProperties": false
                }),
            }],
        };
        let body = provider().request_body(&request);
        assert!(body["generationConfig"].get("thinkingConfig").is_none());
        assert_eq!(
            body["systemInstruction"]["parts"][0]["text"],
            json!("stable prefix")
        );
        assert_eq!(body["contents"][0]["role"], json!("user"));
        assert_eq!(
            body["tools"][0]["functionDeclarations"][0]["name"],
            json!("exec")
        );
        assert_eq!(
            body["tools"][0]["functionDeclarations"][0]["parameters"]["type"],
            json!("OBJECT")
        );
        assert_eq!(
            body["tools"][0]["functionDeclarations"][0]["parameters"]["properties"]["cmd"]["type"],
            json!("STRING")
        );
        assert!(body["tools"][0]["functionDeclarations"][0]["parameters"]
            .get("additionalProperties")
            .is_none());
    }

    #[test]
    fn converts_function_call_and_response() {
        let request = ChatRequest {
            messages: vec![
                ChatMessage::user("read it"),
                ChatMessage::assistant(
                    "",
                    vec![crate::llm::ToolCall {
                        id: "call_1".into(),
                        name: "read_lines".into(),
                        arguments: r#"{"path":"a.rs"}"#.into(),
                    }],
                ),
                ChatMessage::tool("call_1", "line"),
            ],
            tools: Vec::new(),
        };
        let body = provider().request_body(&request);
        assert_eq!(body["contents"][1]["role"], json!("model"));
        assert_eq!(
            body["contents"][1]["parts"][0]["functionCall"]["name"],
            json!("read_lines")
        );
        assert_eq!(body["contents"][2]["role"], json!("user"));
        assert_eq!(
            body["contents"][2]["parts"][0]["functionResponse"]["name"],
            json!("read_lines")
        );
        assert_eq!(
            body["contents"][2]["parts"][0]["functionResponse"]["response"]["result"],
            json!("line")
        );
    }

    #[test]
    fn parses_text_function_call_and_cached_usage() {
        let mut state = StreamState::default();
        let text = parse_chunk(
            r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]}}]}"#,
            &mut state,
        )
        .unwrap();
        assert_eq!(text, vec![LlmEvent::Delta("hi".into())]);

        let call = parse_chunk(
            r#"{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"exec","args":{"cmd":"ls"}}}]}}]}"#,
            &mut state,
        )
        .unwrap();
        assert!(matches!(
            &call[0],
            LlmEvent::ToolCallDelta { index: 0, id: Some(id), name: Some(name), arguments: Some(arguments) }
            if id.starts_with("call_") && name == "exec" && arguments == "{\"cmd\":\"ls\"}"
        ));

        parse_chunk(
            r#"{"candidates":[{"content":{"role":"model","parts":[]}}],"usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":7,"cachedContentTokenCount":80}}"#,
            &mut state,
        )
        .unwrap();
        assert_eq!(
            state.usage,
            Usage {
                input_tokens: 20,
                output_tokens: 7,
                cache_read_input_tokens: 80,
                cache_creation_input_tokens: 0,
            }
        );
    }

    #[test]
    fn finish_reason_emits_usage_then_done() {
        let mut state = StreamState::default();
        let events = parse_chunk(
            r#"{"candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2}}"#,
            &mut state,
        )
        .unwrap();
        assert_eq!(
            events,
            vec![
                LlmEvent::Delta("hi".into()),
                LlmEvent::Usage(Usage {
                    input_tokens: 10,
                    output_tokens: 2,
                    ..Usage::default()
                }),
                LlmEvent::Done,
            ]
        );
        assert!(state.done);
    }

    async fn serve_sse_once(body: String) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 2048];
            loop {
                let read = socket.read(&mut buffer).await.unwrap();
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..read]);
                if let Some(header_end) = request.windows(4).position(|w| w == b"\r\n\r\n") {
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
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        format!("http://{address}")
    }

    async fn collect_stream(body: String) -> Vec<Result<LlmEvent, LlmError>> {
        let base_url = serve_sse_once(body).await;
        let provider = GeminiProvider::new(GeminiConfig {
            base_url,
            api_key: Some("test".into()),
            ..GeminiConfig::default()
        })
        .unwrap();
        let mut stream = provider
            .stream_chat(ChatRequest {
                messages: vec![ChatMessage::user("hi")],
                tools: Vec::new(),
            })
            .await
            .unwrap();
        let mut results = Vec::new();
        while let Some(item) = stream.next().await {
            results.push(item);
        }
        results
    }

    #[tokio::test]
    async fn stream_without_finish_reason_is_a_retryable_error_not_done() {
        let body =
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}]}}]}\n\n".to_string();
        let results = collect_stream(body).await;
        assert!(matches!(
            results.first(),
            Some(Ok(LlmEvent::Delta(text))) if text == "hi"
        ));
        match results.last() {
            Some(Err(error)) => {
                assert!(error.is_retryable(), "{error}");
                assert!(error.to_string().contains("finishReason"), "{error}");
            }
            other => panic!("expected retryable error, got {other:?}"),
        }
        assert!(!results
            .iter()
            .any(|item| matches!(item, Ok(LlmEvent::Done))));
    }

    #[tokio::test]
    async fn stream_with_finish_reason_ends_with_usage_and_done() {
        let body = concat!(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":2}}\n\n",
        )
        .to_string();
        let results = collect_stream(body).await;
        let events: Vec<LlmEvent> = results.into_iter().map(|item| item.unwrap()).collect();
        assert_eq!(
            events,
            vec![
                LlmEvent::Delta("hi".into()),
                LlmEvent::Usage(Usage {
                    input_tokens: 10,
                    output_tokens: 2,
                    ..Usage::default()
                }),
                LlmEvent::Done,
            ]
        );
    }

    #[test]
    fn emits_thought_parts_separately() {
        let mut state = StreamState::default();
        let events = parse_chunk(
            r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"secret","thought":true},{"text":"answer"}]}}]}"#,
            &mut state,
        )
        .unwrap();
        assert_eq!(
            events,
            vec![
                LlmEvent::Thinking("secret".into()),
                LlmEvent::Delta("answer".into())
            ]
        );
    }
}
