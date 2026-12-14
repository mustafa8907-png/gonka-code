//! Auto-mode approver: a cheap model call that reviews a pending tool call
//! against the recent conversation and allows, denies or escalates it.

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
    let tail = transcript_tail(messages);
    let request = ChatRequest {
        messages: vec![
            ChatMessage::system(APPROVER_PROMPT),
            ChatMessage::user(format!(
                "Recent conversation:\n{tail}\nPending tool call: {}({})\n\
                 Reply with exactly one word: ALLOW, DENY or ESCALATE.",
                call.name,
                compact(arguments)
            )),
        ],
        tools: Vec::new(),
    };

    let mut stream = provider.stream_chat(request).await?;
    let mut reply = String::new();
    let mut usage = Usage::default();
    while let Some(item) = stream.next().await {
        match item {
            Ok(LlmEvent::Delta(delta)) => reply.push_str(&delta),
            Ok(LlmEvent::Usage(value)) => usage = usage.merge(value),
            Ok(LlmEvent::Done) => break,
            Ok(_) => {}
            Err(error) => return Err(error),
        }
    }
    Ok((parse(&reply), usage))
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

fn compact(arguments: &Value) -> String {
    let compacted = json!(arguments).to_string();
    compacted.chars().take(800).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_verdicts_from_replies() {
        assert_eq!(parse("ALLOW"), Verdict::Allow);
        assert_eq!(parse(" allow "), Verdict::Allow);
        assert_eq!(parse("DENY"), Verdict::Deny);
        assert_eq!(parse("ESCALATE"), Verdict::Escalate);
        assert_eq!(parse("I think this is fine"), Verdict::Escalate);
        assert_eq!(parse(""), Verdict::Escalate);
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
