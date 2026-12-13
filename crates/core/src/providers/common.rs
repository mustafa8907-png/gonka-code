use std::time::Duration;

use reqwest::Client;

use crate::llm::LlmError;

/// Shared HTTP client policy for every provider: one connection pool, a
/// bounded connect timeout and no implicit retries (the agent loop owns retry
/// policy so token/cost accounting stays deterministic).
pub(crate) fn http_client() -> Result<Client, LlmError> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .user_agent("gonka-code/0.1")
        .build()
        .map_err(|error| LlmError::Transport(error.to_string()))
}

pub(crate) fn truncate(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push_str("...");
    out
}

/// Incremental Server-Sent Events parser shared by OpenAI, Anthropic and
/// Gemini. It handles arbitrary network chunk boundaries, CRLF, comments,
/// multi-line `data:` fields and UTF-8 split only at line level.
#[derive(Debug, Default)]
pub(crate) struct SseParser {
    buffer: Vec<u8>,
    data: String,
}

impl SseParser {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        self.buffer.extend_from_slice(bytes);
        let mut events = Vec::new();
        loop {
            let Some(position) = self.buffer.iter().position(|byte| *byte == b'\n') else {
                break;
            };
            let mut line: Vec<u8> = self.buffer.drain(..=position).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let line = String::from_utf8_lossy(&line);
            if line.is_empty() {
                if !self.data.is_empty() {
                    events.push(std::mem::take(&mut self.data));
                }
            } else if let Some(value) = line.strip_prefix("data:") {
                if !self.data.is_empty() {
                    self.data.push('\n');
                }
                self.data.push_str(value.strip_prefix(' ').unwrap_or(value));
            }
        }
        events
    }

    pub(crate) fn finish(&mut self) -> Vec<String> {
        if self.data.is_empty() {
            Vec::new()
        } else {
            vec![std::mem::take(&mut self.data)]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_handles_split_chunks_and_crlf() {
        let mut parser = SseParser::new();
        assert!(parser.push(b"data: {\"choices\":").is_empty());
        assert!(parser.push(b"[]}\r\n\r").is_empty());
        let events = parser.push(b"\n");
        assert_eq!(events, vec![r#"{"choices":[]}"#.to_string()]);
    }

    #[test]
    fn sse_joins_multiline_data_and_ignores_event_names() {
        let mut parser = SseParser::new();
        let events = parser.push(b"event: content_block_delta\ndata: {\"a\":\ndata: 1}\n\n");
        assert_eq!(events, vec!["{\"a\":\n1}".to_string()]);
    }
}
