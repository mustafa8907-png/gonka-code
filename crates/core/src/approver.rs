//! Auto-mode approver: a cheap model call that reviews a pending tool call
//! against the recent conversation and allows, denies or escalates it.

use std::time::Duration;

use serde_json::{json, Value};

use crate::llm::{ChatMessage, ChatRequest, LlmError, LlmEvent, LlmProvider, Role, ToolCall, Usage};
use futures_util::StreamExt;

const APPROVER_PROMPT: &str = "You are the permission approver for a coding agent working in \
the user's repository. Decide whether the pending tool call is a reasonable next step given the \
conversation. Routine reads, builds, tests and small edits related to the user's request are \
reasonable. Actions unrelated to the request, mass deletions, secrets exposure or scope creep \
are not. Reply with exactly one word: ALLOW, DENY or ESCALATE. Use ESCALATE whenever unsure.";

/// How many trailing transcript messages the approver sees.
const TAIL_MESSAGES: usize = 10;

/// Maximum serialized argument characters shown to the approver. Longer
/// arguments are truncated for the prompt, and a truncated review may never
/// auto-allow (see [`review_inner`]).
const ARGUMENTS_PROMPT_LIMIT: usize = 800;

/// Bound on every individual wait for the reviewer: establishing the
/// stream and each subsequent chunk. A stalled provider read therefore
/// escalates to the user instead of parking the turn indefinitely. The
/// agent layer additionally races this future against user Cancel/Quit.
const REVIEW_TIMEOUT: Duration = Duration::from_secs(20);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Allow,
    Deny,
    Escalate,
}

/// Reviews one pending tool call. Returns the verdict and the review call's
/// usage. Transport/protocol failures surface as `Err`; an unreadable reply
/// degrades to [`Verdict::Escalate`].
pub async fn review(
    provider: &dyn LlmProvider,
    messages: &[ChatMessage],
    call: &ToolCall,
    arguments: &Value,
) -> Result<(Verdict, Usage), LlmError> {
    review_inner(provider, messages, call, arguments, REVIEW_TIMEOUT).await
}

async fn review_inner(
    provider: &dyn LlmProvider,
    messages: &[ChatMessage],
    call: &ToolCall,
    arguments: &Value,
    timeout: Duration,
) -> Result<(Verdict, Usage), LlmError> {
    let tail = transcript_tail(messages);
    let (compact_arguments, arguments_truncated) = compact(arguments);
    let request = ChatRequest {
        messages: vec![
            ChatMessage::system(APPROVER_PROMPT),
            ChatMessage::user(format!(
                "Recent conversation:\n{tail}\nPending tool call: {}({})\n\
                 Reply with exactly one word: ALLOW, DENY or ESCALATE.",
                call.name, compact_arguments
            )),
        ],
        tools: Vec::new(),
    };

    let mut stream = match tokio::time::timeout(timeout, provider.stream_chat(request)).await {
        Ok(result) => result?,
        Err(_) => {
            return Err(LlmError::Transport(format!(
                "approver timed out after {}s waiting for a response",
                timeout.as_secs()
            )))
        }
    };
    let mut reply = String::new();
    let mut usage = Usage::default();
    let mut completed = false;
    loop {
        let item = match tokio::time::timeout(timeout, stream.next()).await {
            Ok(Some(item)) => item,
            Ok(None) => break,
            Err(_) => {
                return Err(LlmError::Transport(format!(
                    "approver timed out after {}s waiting for a stream chunk",
                    timeout.as_secs()
                )))
            }
        };
        match item {
            Ok(LlmEvent::Delta(delta)) => reply.push_str(&delta),
            Ok(LlmEvent::Usage(value)) => usage = usage.merge(value),
            Ok(LlmEvent::Done) => {
                completed = true;
                break;
            }
            Ok(_) => {}
            Err(error) => return Err(error),
        }
    }
    if !completed {
        // A stream that simply ends is truncated, not a verdict: never
        // turn whatever partial reply arrived into an auto-allow.
        return Err(LlmError::Protocol(
            "approver stream ended before Done".into(),
        ));
    }
    let verdict = parse(&reply);
    let verdict = if arguments_truncated && verdict == Verdict::Allow {
        // The reviewer only saw a prefix of the real arguments; the hidden
        // tail could be anything. Defer to the user with the full call.
        Verdict::Escalate
    } else {
        verdict
    };
    Ok((verdict, usage))
}

fn parse(reply: &str) -> Verdict {
    let reply = reply.trim().to_ascii_lowercase();
    if reply.starts_with("allow") || reply.starts_with("\"allow\"") {
        Verdict::Allow
    } else if reply.starts_with("deny") || reply.starts_with("\"deny\"") {
        Verdict::Deny
    } else {
        // Unparsable or escalative replies defer to the user.
        Verdict::Escalate
    }
}

/// Flattens the trailing messages into a compact review transcript. Tool
/// outputs are truncated: the approver only needs gist, not payloads.
fn transcript_tail(messages: &[ChatMessage]) -> String {
    let recent: Vec<&ChatMessage> = messages
        .iter()
        .filter(|message| message.role != Role::System)
        .rev()
        .take(TAIL_MESSAGES)
        .collect();
    let mut lines = Vec::new();
    for message in recent.into_iter().rev() {
        match message.role {
            Role::System => {}
            Role::User => lines.push(format!("user: {}", text_of(message))),
            Role::Assistant => {
                let text = text_of(message);
                if !text.is_empty() {
                    lines.push(format!("assistant: {text}"));
                }
                for call in &message.tool_calls {
                    lines.push(format!("assistant requested {}({})", call.name, &call.arguments));
                }
            }
            Role::Tool => {
                let content = text_of(message);
                let short: String = content.chars().take(300).collect();
                lines.push(format!("tool result: {short}"));
            }
        }
    }
    lines.join("\n")
}

fn text_of(message: &ChatMessage) -> String {
    message
        .content
        .as_deref()
        .unwrap_or_default()
        .chars()
        .take(600)
        .collect()
}

fn compact(arguments: &Value) -> (String, bool) {
    let compacted = json!(arguments).to_string();
    let truncated = compacted.chars().count() > ARGUMENTS_PROMPT_LIMIT;
    (
        compacted.chars().take(ARGUMENTS_PROMPT_LIMIT).collect(),
        truncated,
    )
}

#[cfg(test)]
mod tests {
    use futures_util::stream;

    use super::*;
    use crate::llm::{LlmFuture, LlmStream};

    struct StubProvider(Vec<LlmEvent>);

    impl LlmProvider for StubProvider {
        fn name(&self) -> &str {
            "stub"
        }

        fn model(&self) -> &str {
            "stub"
        }

        fn stream_chat<'a>(&'a self, _request: ChatRequest) -> LlmFuture<'a> {
            let events = self.0.clone();
            Box::pin(async move {
                let output: LlmStream =
                    Box::pin(stream::iter(events.into_iter().map(Ok::<_, LlmError>)));
                Ok(output)
            })
        }
    }

    struct PendingProvider;

    impl LlmProvider for PendingProvider {
        fn name(&self) -> &str {
            "pending"
        }

        fn model(&self) -> &str {
            "pending"
        }

        fn stream_chat<'a>(&'a self, _request: ChatRequest) -> LlmFuture<'a> {
            Box::pin(async {
                let output: LlmStream =
                    Box::pin(stream::pending::<Result<LlmEvent, LlmError>>());
                Ok(output)
            })
        }
    }

    fn call() -> ToolCall {
        ToolCall {
            id: "c1".into(),
            name: "exec".into(),
            arguments: "{}".into(),
        }
    }

    #[test]
    fn parses_verdicts_from_replies() {
        assert_eq!(parse("ALLOW"), Verdict::Allow);
        assert_eq!(parse(" allow "), Verdict::Allow);
        assert_eq!(parse("DENY"), Verdict::Deny);
        assert_eq!(parse("ESCALATE"), Verdict::Escalate);
        assert_eq!(parse("I think this is fine"), Verdict::Escalate);
        assert_eq!(parse(""), Verdict::Escalate);
    }

    #[tokio::test]
    async fn truncated_arguments_never_auto_allow() {
        let provider = StubProvider(vec![LlmEvent::Delta("ALLOW".into()), LlmEvent::Done]);
        let arguments = json!({ "cmd": "echo ".to_string() + &"x".repeat(900) });
        let (verdict, _) = review_inner(
            &provider,
            &[ChatMessage::user("run it")],
            &call(),
            &arguments,
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        assert_eq!(verdict, Verdict::Escalate);
    }

    #[tokio::test]
    async fn stream_ending_without_done_is_an_error_not_allow() {
        let provider = StubProvider(vec![LlmEvent::Delta("ALLOW".into())]);
        let error = review_inner(
            &provider,
            &[ChatMessage::user("run it")],
            &call(),
            &json!({"cmd": "echo hi"}),
            Duration::from_secs(5),
        )
        .await
        .unwrap_err();
        assert!(error.is_retryable(), "{error}");
    }

    #[tokio::test]
    async fn stalled_stream_is_bounded_by_timeout() {
        let error = review_inner(
            &PendingProvider,
            &[ChatMessage::user("run it")],
            &call(),
            &json!({"cmd": "echo hi"}),
            Duration::from_millis(50),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("timed out"), "{error}");
    }

    #[test]
    fn tail_keeps_recent_context_and_skips_system() {
        let messages = vec![
            ChatMessage::system("system prompt"),
            ChatMessage::user("fix the failing test"),
            ChatMessage::assistant("", vec![ToolCall {
                id: "t1".into(),
                name: "read_lines".into(),
                arguments: "{\"path\":\"a.rs\"}".into(),
            }]),
            ChatMessage::tool("t1", "line 1\nline 2"),
        ];
        let tail = transcript_tail(&messages);
        assert!(tail.contains("fix the failing test"));
        assert!(tail.contains("requested read_lines"));
        assert!(!tail.contains("system prompt"));
    }
}
