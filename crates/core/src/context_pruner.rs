use std::collections::HashMap;

use serde_json::Value;

use crate::llm::{ChatMessage, Role, ToolCall};

pub const DEFAULT_RETAIN_TURNS: usize = 6;
pub const DEFAULT_MIN_OUTPUT_CHARS: usize = 1_024;

/// Replaces stale or duplicate tool output with a one-line breadcrumb.
///
/// Messages are never deleted: the system prompt and the first user message
/// stay byte-for-byte unchanged, which keeps prompt-cache prefixes stable.
/// Tool-call/result pairing also remains valid because the tool_call_id is
/// kept and only the content is shortened.
#[derive(Debug, Clone)]
pub struct ContextPruner {
    retain_turns: usize,
    min_output_chars: usize,
    turn: usize,
    sequence: u64,
    traces: Vec<ToolTrace>,
    pruned_count: usize,
}

#[derive(Debug, Clone)]
struct ToolTrace {
    id: String,
    name: String,
    arguments: Value,
    turn: usize,
    sequence: u64,
    output_chars: usize,
    is_error: bool,
    pruned: bool,
    dedupe_key: Option<String>,
}

impl ContextPruner {
    pub fn new(retain_turns: usize, min_output_chars: usize) -> Self {
        Self {
            // A value of zero would prune the result before the model ever
            // saw it. Keep at least the current turn raw.
            retain_turns: retain_turns.max(1),
            min_output_chars,
            turn: 0,
            sequence: 0,
            traces: Vec::new(),
            pruned_count: 0,
        }
    }

    /// Starts a new user/model turn. Tool-loop iterations inside one turn do
    /// not advance this counter.
    pub fn begin_turn(&mut self) {
        self.turn = self.turn.saturating_add(1);
    }

    pub fn turn(&self) -> usize {
        self.turn
    }

    pub fn pruned_count(&self) -> usize {
        self.pruned_count
    }

    /// Drops all turn/trace state after a manual `/compact` resets the
    /// conversation. The next request starts from a clean context.
    pub fn reset(&mut self) {
        self.turn = 0;
        self.sequence = 0;
        self.traces.clear();
        self.pruned_count = 0;
    }

    /// Records a tool result before it is appended to the conversation.
    pub fn record(
        &mut self,
        call: &ToolCall,
        arguments: &Value,
        output: &str,
        is_error: bool,
    ) {
        self.sequence = self.sequence.saturating_add(1);
        self.traces.push(ToolTrace {
            id: call.id.clone(),
            name: call.name.clone(),
            arguments: arguments.clone(),
            turn: self.turn,
            sequence: self.sequence,
            output_chars: output.chars().count(),
            is_error,
            pruned: false,
            dedupe_key: dedupe_key(&call.name, arguments),
        });
    }

    /// Rewrites eligible tool messages in place. Returns how many messages
    /// were compacted on this call.
    pub fn prune(&mut self, messages: &mut [ChatMessage]) -> usize {
        if self.traces.is_empty() {
            return 0;
        }

        let mut latest: HashMap<String, u64> = HashMap::new();
        for trace in &self.traces {
            if let Some(key) = &trace.dedupe_key {
                latest.insert(key.clone(), trace.sequence);
            }
        }

        let mut pruned_now = 0;
        for trace in &mut self.traces {
            if trace.pruned {
                continue;
            }
            let old = self.turn.saturating_sub(trace.turn) >= self.retain_turns;
            let newer_duplicate = trace
                .dedupe_key
                .as_ref()
                .and_then(|key| latest.get(key))
                .is_some_and(|sequence| *sequence > trace.sequence);
            if !old && !newer_duplicate {
                continue;
            }

            let summary = trace.summary();
            let shorter = summary.chars().count() < trace.output_chars;
            let large_enough = trace.output_chars > self.min_output_chars;
            if !shorter || (!newer_duplicate && !large_enough) {
                continue;
            }

            let Some(message) = messages.iter_mut().find(|message| {
                message.role == Role::Tool
                    && message.tool_call_id.as_deref() == Some(trace.id.as_str())
            }) else {
                continue;
            };

            let already_pruned = message
                .content
                .as_deref()
                .is_some_and(|content| content.starts_with("[Pruned:"));
            if !already_pruned {
                message.content = Some(summary);
                pruned_now += 1;
            }
            trace.pruned = true;
        }

        self.pruned_count = self.pruned_count.saturating_add(pruned_now);
        pruned_now
    }
}

impl Default for ContextPruner {
    fn default() -> Self {
        Self::new(DEFAULT_RETAIN_TURNS, DEFAULT_MIN_OUTPUT_CHARS)
    }
}

impl ToolTrace {
    fn summary(&self) -> String {
        match self.name.as_str() {
            "read" | "read_lines" => {
                let path = string_argument(&self.arguments, "path")
                    .map(|value| compact(value, 80))
                    .unwrap_or_else(|| "?".to_string());
                let start = integer_argument(&self.arguments, "start")
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "?".to_string());
                let end = integer_argument(&self.arguments, "end")
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "?".to_string());
                format!("[Pruned: {} {path}:{start}-{end}]", self.name)
            }
            "patch_file" | "create_file" => {
                let path = string_argument(&self.arguments, "path")
                    .map(|value| compact(value, 80))
                    .unwrap_or_else(|| "?".to_string());
                format!("[Pruned: {} {path}]", self.name)
            }
            "todo" => {
                let action = string_argument(&self.arguments, "action")
                    .map(|value| compact(value, 20))
                    .unwrap_or_else(|| "?".to_string());
                format!("[Pruned: todo {action} ({}c)]", self.output_chars)
            }
            "exec" => {
                let command = string_argument(&self.arguments, "cmd")
                    .map(|value| compact(value, 48))
                    .unwrap_or_else(|| "?".to_string());
                let error = if self.is_error { " error" } else { "" };
                format!(
                    "[Pruned: exec {command} ({}c{error})]",
                    self.output_chars
                )
            }
            _ => format!("[Pruned: {} ({}c)]", self.name, self.output_chars),
        }
    }
}

fn dedupe_key(name: &str, arguments: &Value) -> Option<String> {
    match name {
        // Include the requested range (and comment filtering) so reading a
        // different part of the same file is not treated as a duplicate and
        // pruned away.
        "read" | "read_lines" => string_argument(arguments, "path").map(|path| {
            let start = integer_argument(arguments, "start").unwrap_or(0);
            let end = integer_argument(arguments, "end").unwrap_or(0);
            let comments = arguments
                .get("include_comment")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            format!(
                "read:{}:{start}-{end}:{comments}",
                path.replace('\\', "/")
            )
        }),
        "exec" => string_argument(arguments, "cmd").map(|command| format!("exec:{command}")),
        _ => None,
    }
}

fn string_argument<'a>(arguments: &'a Value, key: &str) -> Option<&'a str> {
    arguments.get(key).and_then(Value::as_str)
}

fn integer_argument(arguments: &Value, key: &str) -> Option<u64> {
    arguments.get(key).and_then(Value::as_u64)
}

fn compact(value: &str, max_chars: usize) -> String {
    let single_line = value.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.chars().count() <= max_chars {
        return single_line;
    }
    let mut truncated: String = single_line
        .chars()
        .take(max_chars.saturating_sub(3))
        .collect();
    truncated.push_str("...");
    truncated
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn call(id: &str, name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments: arguments.to_string(),
        }
    }

    fn conversation(tool_id: &str, output: &str) -> Vec<ChatMessage> {
        vec![
            ChatMessage::system("system bytes stay fixed"),
            ChatMessage::user("first user message stays fixed"),
            ChatMessage::assistant("", vec![call(tool_id, "read_lines", json!({}))]),
            ChatMessage::tool(tool_id, output),
        ]
    }

    #[test]
    fn prunes_old_large_read_to_one_line() {
        let mut pruner = ContextPruner::new(2, 100);
        pruner.begin_turn();
        let tool_call = call(
            "call-1",
            "read_lines",
            json!({"path": "src/main.rs", "start": 1, "end": 300}),
        );
        pruner.record(
            &tool_call,
            &json!({"path": "src/main.rs", "start": 1, "end": 300}),
            &"line\n".repeat(100),
            false,
        );
        let mut messages = conversation("call-1", &"line\n".repeat(100));

        pruner.begin_turn();
        pruner.begin_turn();
        assert_eq!(pruner.prune(&mut messages), 1);

        assert_eq!(
            messages[0].content.as_deref(),
            Some("system bytes stay fixed")
        );
        assert_eq!(
            messages[1].content.as_deref(),
            Some("first user message stays fixed")
        );
        assert_eq!(
            messages[3].content.as_deref(),
            Some("[Pruned: read_lines src/main.rs:1-300]")
        );
        assert_eq!(messages[3].tool_call_id.as_deref(), Some("call-1"));
        assert_eq!(pruner.pruned_count(), 1);
    }

    #[test]
    fn keeps_current_turn_output_raw() {
        let mut pruner = ContextPruner::new(2, 10);
        pruner.begin_turn();
        let tool_call = call(
            "call-1",
            "read_lines",
            json!({"path": "src/lib.rs", "start": 1, "end": 50}),
        );
        pruner.record(
            &tool_call,
            &json!({"path": "src/lib.rs", "start": 1, "end": 50}),
            &"x".repeat(500),
            false,
        );
        let mut messages = conversation("call-1", &"x".repeat(500));

        assert_eq!(pruner.prune(&mut messages), 0);
        assert_eq!(messages[3].content.as_deref(), Some("x".repeat(500).as_str()));
    }

    #[test]
    fn prunes_older_duplicate_read_even_in_same_turn() {
        let mut pruner = ContextPruner::new(2, 100);
        pruner.begin_turn();
        let first = call(
            "call-1",
            "read_lines",
            json!({"path": "src/lib.rs", "start": 1, "end": 80}),
        );
        let second = call(
            "call-2",
            "read_lines",
            json!({"path": "src/lib.rs", "start": 1, "end": 80}),
        );
        let arguments = json!({"path": "src/lib.rs", "start": 1, "end": 80});
        pruner.record(&first, &arguments, &"a".repeat(300), false);
        pruner.record(&second, &arguments, &"b".repeat(300), false);

        let mut messages = conversation("call-1", &"a".repeat(300));
        messages.push(ChatMessage::assistant("", vec![second]));
        messages.push(ChatMessage::tool("call-2", &"b".repeat(300)));

        assert_eq!(pruner.prune(&mut messages), 1);
        assert_eq!(
            messages[3].content.as_deref(),
            Some("[Pruned: read_lines src/lib.rs:1-80]")
        );
        assert_eq!(messages[5].content.as_deref(), Some("b".repeat(300).as_str()));
    }

    #[test]
    fn leaves_small_old_outputs_alone() {
        let mut pruner = ContextPruner::new(2, 100);
        pruner.begin_turn();
        let tool_call = call("call-1", "exec", json!({"cmd": "true"}));
        pruner.record(&tool_call, &json!({"cmd": "true"}), "ok", false);
        let mut messages = conversation("call-1", "ok");

        pruner.begin_turn();
        pruner.begin_turn();
        assert_eq!(pruner.prune(&mut messages), 0);
        assert_eq!(messages[3].content.as_deref(), Some("ok"));
    }

    #[test]
    fn summarizes_old_exec_with_error_flag() {
        let mut pruner = ContextPruner::new(1, 20);
        pruner.begin_turn();
        let tool_call = call("call-1", "exec", json!({"cmd": "cargo test"}));
        pruner.record(
            &tool_call,
            &json!({"cmd": "cargo test"}),
            &"failure\n".repeat(100),
            true,
        );
        let mut messages = conversation("call-1", &"failure\n".repeat(100));

        pruner.begin_turn();
        assert_eq!(pruner.prune(&mut messages), 1);
        let summary = messages[3].content.as_deref().unwrap();
        assert!(summary.starts_with("[Pruned: exec cargo test ("));
        assert!(summary.ends_with(" error)]"));
    }
}
