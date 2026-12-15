use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::{header::HeaderMap, Client};

use crate::llm::LlmError;

/// Shared HTTP client policy for every provider: one connection pool, a
/// bounded connect timeout and no implicit retries (the agent loop owns retry
/// policy so token/cost accounting stays deterministic).
pub(crate) fn http_client() -> Result<Client, LlmError> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    Client::builder()
        .connect_timeout(Duration::from_secs(10))
        // Bound a stalled body read: no bytes for this long means the peer
        // is stuck, not thinking (token streams deliver far more often).
        // Providers with stricter budgets (the auto approver) layer their
        // own shorter per-chunk timeout on top.
        .read_timeout(Duration::from_secs(120))
        .user_agent("gonka-code/0.1")
        .build()
        .map_err(|error| LlmError::Transport(error.to_string()))
}

/// Builds the typed error for a non-success HTTP response, keeping the
/// status code and any `Retry-After` header (delta-seconds or HTTP-date)
/// structured for the retry policy.
pub(crate) fn http_error(
    status: reqwest::StatusCode,
    headers: &HeaderMap,
    detail: String,
) -> LlmError {
    LlmError::http(
        status.as_u16(),
        parse_retry_after(headers),
        truncate(&detail, 1_000),
    )
}

pub(crate) fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    let value = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?;
    parse_retry_after_value(value, SystemTime::now())
}

fn parse_retry_after_value(value: &str, now: SystemTime) -> Option<Duration> {
    let value = value.trim();
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(Duration::from_secs(seconds));
    }
    let target = parse_http_date_epoch(value)?;
    let now_epoch = now.duration_since(UNIX_EPOCH).ok()?.as_secs();
    let target = u64::try_from(target).ok()?;
    target.checked_sub(now_epoch).map(Duration::from_secs)
}

/// Parses an IMF-fixdate (`Wed, 21 Oct 2015 07:28:00 GMT`) to epoch seconds.
/// Only the form providers actually send is supported; anything else is
/// treated as "no header" rather than guessed at.
fn parse_http_date_epoch(value: &str) -> Option<i64> {
    let rest = value.split_once(", ").map(|(_, rest)| rest).unwrap_or(value);
    let mut parts = rest.split_whitespace();
    let day: i64 = parts.next()?.parse().ok()?;
    let month_name = parts.next()?;
    let month: i64 = match month_name {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let year: i64 = parts.next()?.parse().ok()?;
    let time = parts.next()?;
    let mut clock = time.split(':');
    let hour: i64 = clock.next()?.parse().ok()?;
    let minute: i64 = clock.next()?.parse().ok()?;
    let second: i64 = clock.next()?.parse().ok()?;
    if !(1..=31).contains(&day) || !(0..24).contains(&hour) || !(0..60).contains(&minute) {
        return None;
    }
    // Days-from-civil (Howard Hinnant's algorithm).
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second)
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

    /// Whether bytes were received that do not yet form a complete SSE
    /// event: a partial line in `buffer`, or a `data:` block awaiting its
    /// blank-line terminator. At upstream EOF this distinguishes a clean
    /// end-of-stream from a truncated final event.
    pub(crate) fn has_unfinished_input(&self) -> bool {
        !self.buffer.is_empty() || !self.data.is_empty()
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
    fn retry_after_parses_seconds_and_http_date() {
        let now = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        assert_eq!(
            parse_retry_after_value("42", now),
            Some(Duration::from_secs(42))
        );
        // 2023-11-14T22:13:20Z is epoch 1_700_000_000.
        assert_eq!(
            parse_retry_after_value("Tue, 14 Nov 2023 22:14:20 GMT", now),
            Some(Duration::from_secs(60))
        );
        assert_eq!(parse_retry_after_value("soon", now), None);
        assert_eq!(
            parse_retry_after_value("Tue, 14 Nov 2023 22:13:19 GMT", now),
            None
        );
    }

    #[test]
    fn sse_tracks_unfinished_input() {
        let mut parser = SseParser::new();
        assert!(!parser.has_unfinished_input());
        assert!(parser.push(b"data: {\"a\":1}\n").is_empty());
        assert!(parser.has_unfinished_input());
        assert_eq!(parser.push(b"\n"), vec!["{\"a\":1}".to_string()]);
        assert!(!parser.has_unfinished_input());
        assert!(parser.push(b"data: {\"b\":").is_empty());
        assert!(parser.has_unfinished_input());
    }

    #[test]
    fn sse_joins_multiline_data_and_ignores_event_names() {
        let mut parser = SseParser::new();
        let events = parser.push(b"event: content_block_delta\ndata: {\"a\":\ndata: 1}\n\n");
        assert_eq!(events, vec!["{\"a\":\n1}".to_string()]);
    }
}
