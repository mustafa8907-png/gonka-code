use std::{collections::VecDeque, env};

use futures_util::{stream, StreamExt};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::llm::{
    ChatMessage, ChatRequest, LlmError, LlmEvent, LlmFuture, LlmProvider, LlmStream, Role,
    ToolSpec, ThinkingEffort, Usage,
};

use super::common::{http_client, http_error, SseParser};

#[derive(Debug, Clone)]
pub struct AnthropicConfig {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub thinking_effort: Option<ThinkingEffort>,
    pub anthropic_version: String,
}

impl Default for AnthropicConfig {
    fn default() -> Self {
        Self {
            base_url: "https://api.anthropic.com".into(),
            api_key: None,
            model: "claude-sonnet-4-20250514".into(),
            max_tokens: 4_096,
            temperature: 0.2,
            thinking_effort: None,
            anthropic_version: "2023-06-01".into(),
        }
    }
}

impl AnthropicConfig {
    /// Reads ANTHROPIC_BASE_URL, ANTHROPIC_API_KEY, ANTHROPIC_MODEL,
    /// ANTHROPIC_MAX_TOKENS, ANTHROPIC_TEMPERATURE and ANTHROPIC_VERSION.
    pub fn from_env() -> Result<Self, LlmError> {
        let mut config = Self::default();
        if let Ok(base) = env::var("ANTHROPIC_BASE_URL") {
            if !base.trim().is_empty() {
                config.base_url = base.trim().trim_end_matches('/').to_string();
            }
        }
        config.api_key = env::var("ANTHROPIC_API_KEY")
            .ok()
            .filter(|key| !key.trim().is_empty());
        if let Ok(model) = env::var("ANTHROPIC_MODEL") {
            if !model.trim().is_empty() {
                config.model = model.trim().to_string();
            }
        }
        if let Ok(max) = env::var("ANTHROPIC_MAX_TOKENS") {
            config.max_tokens = max
                .trim()
                .parse()
                .map_err(|_| LlmError::Config("ANTHROPIC_MAX_TOKENS must be an integer".into()))?;
        }
        if let Ok(temperature) = env::var("ANTHROPIC_TEMPERATURE") {
            config.temperature = temperature
                .trim()
                .parse()
                .map_err(|_| LlmError::Config("ANTHROPIC_TEMPERATURE must be a number".into()))?;
        }
        if let Ok(version) = env::var("ANTHROPIC_VERSION") {
            if !version.trim().is_empty() {
                config.anthropic_version = version.trim().to_string();
            }
        }
        if let Ok(value) = env::var("GONKA_THINKING_EFFORT") {
            config.thinking_effort = ThinkingEffort::from_config(&value)?;
        }
        Ok(config)
    }
}

pub struct AnthropicProvider {
    client: Client,
    endpoint: String,
    config: AnthropicConfig,
}

impl AnthropicProvider {
    pub fn from_env() -> Result<Self, LlmError> {
        Self::new(AnthropicConfig::from_env()?)
    }

    pub fn new(config: AnthropicConfig) -> Result<Self, LlmError> {
        let base = config.base_url.trim_end_matches('/');
        if base.is_empty() {
            return Err(LlmError::Config("base URL is empty".into()));
        }
        if config.api_key.is_none() && base.contains("api.anthropic.com") {
            return Err(LlmError::Config(
                "ANTHROPIC_API_KEY is not set; run /model in the TUI to connect a provider".into(),
            ));
        }
        let endpoint = if base.ends_with("/v1") {
            format!("{base}/messages")
        } else {
            format!("{base}/v1/messages")
        };
        Ok(Self {
            client: http_client()?,
            endpoint,
            config,
        })
    }

    fn request_body(&self, request: &ChatRequest) -> Value {
        let mut body = json!({
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "stream": true,
            "messages": convert_messages(&request.messages, self.config.thinking_effort.is_some()),
        });
        if let Some(effort) = self.config.thinking_effort {
            let budget = match effort {
                ThinkingEffort::Low => 1_024,
                ThinkingEffort::Medium => 4_096,
                ThinkingEffort::High => 8_192,
                ThinkingEffort::XHigh => 12_288,
                ThinkingEffort::Max => 16_384,
            };
            body["max_tokens"] = json!(self.config.max_tokens.max(budget + 1_024));
            body["temperature"] = json!(1.0);
            body["thinking"] = json!({ "type": "enabled", "budget_tokens": budget });
        }
        if let Some(system) = system_blocks(&request.messages) {
            body["system"] = system;
        }
        if !request.tools.is_empty() {
            let mut tools: Vec<Value> = request
                .tools
                .iter()
                .map(|tool| tool_json(tool, false))
                .collect();
            // Anthropic caches everything up to the last cache_control
            // breakpoint, so the final tool definition is the best anchor.
            if let Some(last) = tools.last_mut() {
                last["cache_control"] = json!({ "type": "ephemeral" });
            }
            body["tools"] = Value::Array(tools);
        }
        body
    }
}

impl LlmProvider for AnthropicProvider {
    fn name(&self) -> &str {
        "anthropic"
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
                .header("anthropic-version", &self.config.anthropic_version)
                .header("accept", "text/event-stream")
                .json(&body);
            if let Some(key) = &self.config.api_key {
                builder = builder.header("x-api-key", key);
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
                                        for event in parse_event(&payload, &mut state)? {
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
                                // terminator (`message_stop`, or a complete
                                // `[DONE]` sentinel) was actually seen. The
                                // final unterminated SSE payload may still
                                // carry that terminator; anything else is a
                                // truncated stream and must surface as a
                                // retryable error after queued events drain,
                                // never as a synthetic `Done`.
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
                                        for event in parse_event(&payload, &mut state)? {
                                            pending.push_back(event);
                                        }
                                    }
                                }
                                if !state.done {
                                    pending_error = Some(LlmError::Protocol(
                                        if unfinished && parser.has_unfinished_input() {
                                            "Anthropic stream ended with an incomplete SSE event before message_stop"
                                        } else {
                                            "Anthropic stream ended before message_stop"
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

fn system_blocks(messages: &[ChatMessage]) -> Option<Value> {
    let text = messages
        .iter()
        .filter(|message| message.role == Role::System)
        .filter_map(|message| message.content.as_deref())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    if text.is_empty() {
        return None;
    }
    Some(json!([{
        "type": "text",
        "text": text,
        "cache_control": { "type": "ephemeral" }
    }]))
}

fn tool_json(tool: &ToolSpec, cache: bool) -> Value {
    let mut value = json!({
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.parameters,
    });
    if cache {
        value["cache_control"] = json!({ "type": "ephemeral" });
    }
    value
}

fn convert_messages(messages: &[ChatMessage], thinking_enabled: bool) -> Vec<Value> {
    let mut output: Vec<Value> = Vec::new();
    for message in messages {
        match message.role {
            Role::System => {}
            Role::User => {
                let text = message.content.clone().unwrap_or_default();
                push_blocks(
                    &mut output,
                    "user",
                    vec![json!({ "type": "text", "text": text })],
                );
            }
            Role::Assistant => {
                let mut blocks = Vec::new();
                // With extended thinking enabled the API requires signed
                // thinking blocks at the start of replayed assistant turns.
                if thinking_enabled {
                    if let (Some(thinking), Some(signature)) =
                        (&message.thinking, &message.thinking_signature)
                    {
                        if !thinking.is_empty() && !signature.is_empty() {
                            blocks.push(json!({
                                "type": "thinking",
                                "thinking": thinking,
                                "signature": signature,
                            }));
                        }
                    }
                }
                if let Some(text) = &message.content {
                    if !text.is_empty() {
                        blocks.push(json!({ "type": "text", "text": text }));
                    }
                }
                for call in &message.tool_calls {
                    let input = serde_json::from_str::<Value>(&call.arguments)
                        .unwrap_or_else(|_| json!({}));
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": input,
                    }));
                }
                if !blocks.is_empty() {
                    push_blocks(&mut output, "assistant", blocks);
                }
            }
            Role::Tool => {
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id.clone().unwrap_or_default(),
                    "content": message.content.clone().unwrap_or_default(),
                });
                // Tool results must live in a user message. Merge into the
                // previous user turn when possible so roles keep alternating.
                if let Some(last) = output.last_mut() {
                    if last.get("role").and_then(Value::as_str) == Some("user") {
                        let tool_result_only = is_tool_result_only(last);
                        if let Some(content) = last.get_mut("content").and_then(Value::as_array_mut)
                        {
                            if tool_result_only {
                                content.push(block);
                            } else {
                                content.insert(0, block);
                            }
                            continue;
                        }
                    }
                }
                output.push(json!({ "role": "user", "content": [block] }));
            }
        }
    }
    output
}

fn push_blocks(output: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    if let Some(last) = output.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some(role) {
            if let Some(content) = last.get_mut("content").and_then(Value::as_array_mut) {
                content.extend(blocks);
                return;
            }
        }
    }
    output.push(json!({ "role": role, "content": blocks }));
}

fn is_tool_result_only(message: &Value) -> bool {
    message
        .get("content")
        .and_then(Value::as_array)
        .map(|blocks| {
            !blocks.is_empty()
                && blocks
                    .iter()
                    .all(|block| block.get("type").and_then(Value::as_str) == Some("tool_result"))
        })
        .unwrap_or(false)
}

#[derive(Debug, Default)]
struct StreamState {
    usage: Usage,
    done: bool,
}

#[derive(Debug, Deserialize)]
struct StreamEvent {
    #[serde(rename = "type")]
    kind: String,
    message: Option<MessageStart>,
    index: Option<usize>,
    content_block: Option<ContentBlock>,
    delta: Option<Delta>,
    usage: Option<UsagePayload>,
    error: Option<ApiError>,
}

#[derive(Debug, Deserialize)]
struct MessageStart {
    usage: Option<UsagePayload>,
}

#[derive(Debug, Deserialize)]
struct ContentBlock {
    #[serde(rename = "type")]
    kind: String,
    id: Option<String>,
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Delta {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
    thinking: Option<String>,
    signature: Option<String>,
    partial_json: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct UsagePayload {
    #[serde(default)]
    input_tokens: u32,
    #[serde(default)]
    output_tokens: u32,
    #[serde(default)]
    cache_creation_input_tokens: u32,
    #[serde(default)]
    cache_read_input_tokens: u32,
}

impl UsagePayload {
    fn into_usage(self) -> Usage {
        Usage {
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            cache_read_input_tokens: self.cache_read_input_tokens,
            cache_creation_input_tokens: self.cache_creation_input_tokens,
        }
    }
}

#[derive(Debug, Deserialize)]
struct ApiError {
    message: Option<String>,
}

fn parse_event(payload: &str, state: &mut StreamState) -> Result<Vec<LlmEvent>, LlmError> {
    let event: StreamEvent = serde_json::from_str(payload)
        .map_err(|error| LlmError::Protocol(format!("invalid Anthropic SSE JSON: {error}")))?;
    let mut events = Vec::new();
    match event.kind.as_str() {
        "message_start" => {
            if let Some(usage) = event.message.and_then(|message| message.usage) {
                state.usage = usage.into_usage();
            }
        }
        "content_block_start" => {
            if let Some(block) = event.content_block {
                if block.kind == "tool_use" {
                    events.push(LlmEvent::ToolCallDelta {
                        index: event.index.unwrap_or(0),
                        id: block.id,
                        name: block.name,
                        // Arguments arrive as input_json_delta fragments.
                        arguments: None,
                    });
                }
            }
        }
        "content_block_delta" => {
            if let Some(delta) = event.delta {
                match delta.kind.as_str() {
                    "text_delta" => {
                        if let Some(text) = delta.text {
                            if !text.is_empty() {
                                events.push(LlmEvent::Delta(text));
                            }
                        }
                    }
                    "thinking_delta" => {
                        if let Some(thinking) = delta.thinking {
                            if !thinking.is_empty() {
                                events.push(LlmEvent::Thinking(thinking));
                            }
                        }
                    }
                    "signature_delta" => {
                        if let Some(signature) = delta.signature {
                            if !signature.is_empty() {
                                events.push(LlmEvent::ThinkingSignature(signature));
                            }
                        }
                    }
                    "input_json_delta" => {
                        if let Some(partial) = delta.partial_json {
                            events.push(LlmEvent::ToolCallDelta {
                                index: event.index.unwrap_or(0),
                                id: None,
                                name: None,
                                arguments: Some(partial),
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        "message_delta" => {
            if let Some(usage) = event.usage {
                state.usage = state.usage.merge(usage.into_usage());
            }
        }
        "message_stop" => {
            state.done = true;
            if !state.usage.is_zero() {
                events.push(LlmEvent::Usage(state.usage));
            }
            events.push(LlmEvent::Done);
        }
        "error" => {
            return Err(LlmError::Api(
                event
                    .error
                    .and_then(|error| error.message)
                    .unwrap_or_else(|| "unknown Anthropic error".into()),
            ));
        }
        _ => {}
    }
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provider() -> AnthropicProvider {
        AnthropicProvider::new(AnthropicConfig {
            api_key: Some("test".into()),
            ..AnthropicConfig::default()
        })
        .unwrap()
    }

    fn thinking_provider() -> AnthropicProvider {
        AnthropicProvider::new(AnthropicConfig {
            api_key: Some("test".into()),
            thinking_effort: Some(ThinkingEffort::Medium),
            ..AnthropicConfig::default()
        })
        .unwrap()
    }

    #[test]
    fn system_and_last_tool_get_ephemeral_cache_control() {
        let request = ChatRequest {
            messages: vec![
                ChatMessage::system("stable prefix"),
                ChatMessage::user("hello"),
            ],
            tools: vec![
                ToolSpec {
                    name: "read_lines".into(),
                    description: "read".into(),
                    parameters: json!({"type": "object"}),
                },
                ToolSpec {
                    name: "exec".into(),
                    description: "run".into(),
                    parameters: json!({"type": "object"}),
                },
            ],
        };
        let body = provider().request_body(&request);
        assert!(body.get("thinking").is_none());
        assert_eq!(
            body["system"][0]["cache_control"]["type"],
            json!("ephemeral")
        );
        assert_eq!(body["system"][0]["text"], json!("stable prefix"));
        assert!(body["tools"][0].get("cache_control").is_none());
        assert_eq!(
            body["tools"][1]["cache_control"]["type"],
            json!("ephemeral")
        );
    }

    #[test]
    fn request_body_enables_thinking_with_effort_budget() {
        let provider = AnthropicProvider::new(AnthropicConfig {
            api_key: Some("test".into()),
            thinking_effort: Some(ThinkingEffort::Medium),
            ..AnthropicConfig::default()
        })
        .unwrap();
        let request = ChatRequest {
            messages: vec![ChatMessage::user("hello")],
            tools: Vec::new(),
        };
        let body = provider.request_body(&request);
        assert_eq!(body["thinking"]["type"], "enabled");
        assert_eq!(body["thinking"]["budget_tokens"], 4_096);
        assert!(body["max_tokens"].as_u64().unwrap() > 4_096);
    }

    #[test]
    fn converts_tool_use_and_tool_result_blocks() {
        let request = ChatRequest {
            messages: vec![
                ChatMessage::system("sys"),
                ChatMessage::user("read it"),
                ChatMessage::assistant(
                    "",
                    vec![crate::llm::ToolCall {
                        id: "toolu_1".into(),
                        name: "read_lines".into(),
                        arguments: r#"{"path":"a.rs","start":1,"end":2}"#.into(),
                    }],
                ),
                ChatMessage::tool("toolu_1", "line"),
            ],
            tools: Vec::new(),
        };
        let body = provider().request_body(&request);
        assert_eq!(body["messages"][1]["role"], json!("assistant"));
        assert_eq!(body["messages"][1]["content"][0]["type"], json!("tool_use"));
        assert_eq!(
            body["messages"][1]["content"][0]["input"]["path"],
            json!("a.rs")
        );
        assert_eq!(body["messages"][2]["role"], json!("user"));
        assert_eq!(
            body["messages"][2]["content"][0]["type"],
            json!("tool_result")
        );
        assert_eq!(
            body["messages"][2]["content"][0]["tool_use_id"],
            json!("toolu_1")
        );
    }

    #[test]
    fn parses_thinking_delta() {
        let mut state = StreamState::default();
        let events = parse_event(
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan"}}"#,
            &mut state,
        )
        .unwrap();
        assert_eq!(events, vec![LlmEvent::Thinking("plan".into())]);
    }

    #[test]
    fn parses_signature_delta() {
        let mut state = StreamState::default();
        let events = parse_event(
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}}"#,
            &mut state,
        )
        .unwrap();
        assert_eq!(events, vec![LlmEvent::ThinkingSignature("sig".into())]);
    }

    #[test]
    fn thinking_blocks_are_replayed_when_thinking_is_enabled() {
        let mut message = ChatMessage::assistant("answer", Vec::new());
        message.thinking = Some("reasoning".into());
        message.thinking_signature = Some("sig".into());
        let request = ChatRequest {
            messages: vec![ChatMessage::user("hello"), message],
            tools: Vec::new(),
        };
        let body = thinking_provider().request_body(&request);
        let content = &body["messages"][1]["content"];
        assert_eq!(content[0]["type"], json!("thinking"));
        assert_eq!(content[0]["thinking"], json!("reasoning"));
        assert_eq!(content[0]["signature"], json!("sig"));
        assert_eq!(content[1]["type"], json!("text"));

        // Without thinking enabled the blocks must be omitted.
        let body = provider().request_body(&request);
        let content = &body["messages"][1]["content"];
        assert_eq!(content[0]["type"], json!("text"));
    }

    #[test]
    fn parses_text_tool_and_cached_usage_events() {
        let mut state = StreamState::default();
        let start = parse_event(
            r#"{"type":"message_start","message":{"usage":{"input_tokens":10,"cache_read_input_tokens":90,"cache_creation_input_tokens":5,"output_tokens":1}}}"#,
            &mut state,
        )
        .unwrap();
        assert!(start.is_empty());

        let text = parse_event(
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#,
            &mut state,
        )
        .unwrap();
        assert_eq!(text, vec![LlmEvent::Delta("hi".into())]);

        let tool_start = parse_event(
            r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"exec"}}"#,
            &mut state,
        )
        .unwrap();
        assert!(matches!(
            &tool_start[0],
            LlmEvent::ToolCallDelta { index: 1, id: Some(id), name: Some(name), arguments: None }
            if id == "toolu_1" && name == "exec"
        ));

        let tool_delta = parse_event(
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"cmd\":"}}"#,
            &mut state,
        )
        .unwrap();
        assert!(matches!(
            &tool_delta[0],
            LlmEvent::ToolCallDelta { index: 1, arguments: Some(arguments), .. }
            if arguments == "{\"cmd\":"
        ));

        parse_event(
            r#"{"type":"message_delta","usage":{"output_tokens":7}}"#,
            &mut state,
        )
        .unwrap();
        let stop = parse_event(r#"{"type":"message_stop"}"#, &mut state).unwrap();
        assert_eq!(
            stop[0],
            LlmEvent::Usage(Usage {
                input_tokens: 10,
                output_tokens: 7,
                cache_read_input_tokens: 90,
                cache_creation_input_tokens: 5,
            })
        );
        assert_eq!(stop[1], LlmEvent::Done);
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
        let provider = AnthropicProvider::new(AnthropicConfig {
            base_url,
            api_key: Some("test".into()),
            ..AnthropicConfig::default()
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
    async fn stream_without_message_stop_is_a_retryable_error_not_done() {
        let body = concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3,\"output_tokens\":0}}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
        )
        .to_string();
        let results = collect_stream(body).await;
        assert!(matches!(
            results.first(),
            Some(Ok(LlmEvent::Delta(text))) if text == "hi"
        ));
        match results.last() {
            Some(Err(error)) => {
                assert!(error.is_retryable(), "{error}");
                assert!(error.to_string().contains("message_stop"), "{error}");
            }
            other => panic!("expected retryable error, got {other:?}"),
        }
        assert!(!results
            .iter()
            .any(|item| matches!(item, Ok(LlmEvent::Done))));
    }

    #[tokio::test]
    async fn stream_with_message_stop_ends_with_usage_and_done() {
        let body = concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3,\"output_tokens\":0}}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
            "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":2}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        )
        .to_string();
        let results = collect_stream(body).await;
        let events: Vec<LlmEvent> = results.into_iter().map(|item| item.unwrap()).collect();
        assert_eq!(
            events,
            vec![
                LlmEvent::Delta("hi".into()),
                LlmEvent::Usage(Usage {
                    input_tokens: 3,
                    output_tokens: 2,
                    ..Usage::default()
                }),
                LlmEvent::Done,
            ]
        );
    }

    #[test]
    fn provider_error_is_reported() {
        let mut state = StreamState::default();
        let error = parse_event(
            r#"{"type":"error","error":{"type":"overloaded_error","message":"busy"}}"#,
            &mut state,
        )
        .unwrap_err();
        assert!(matches!(error, LlmError::Api(message) if message == "busy"));
    }
}
