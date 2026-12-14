use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

use serde_json::{json, Value};
use tokio::{
    fs,
    io::{AsyncRead, AsyncReadExt},
    process::{Child, Command},
    time::timeout,
};

use crate::checkpoint::CheckpointStore;
use crate::llm::{ToolCall, ToolSpec};

const MAX_READ_LINES: usize = 400;
const DEFAULT_READ_WINDOW: usize = 200;
/// Line-numbered read output is capped here (below the generic 8 000-char
/// tool cap) so the header can still name the next range to request.
const READ_OUTPUT_CHAR_BUDGET: usize = 6_000;
/// End marker printed by the persistent shell after each command; the rest
/// of the line is the command's exit code.
const SHELL_SENTINEL: &str = "__GONKA_DONE_";
const MAX_OUTPUT_CHARS: usize = 8_000;
/// Hard cap on the raw bytes kept from a command's stdout/stderr. The pipe is
/// still drained to EOF (so the child never blocks), but a runaway producer
/// must not grow the agent's memory without bound before the 8 000-char result
/// truncation runs.
const MAX_CAPTURE_BYTES: usize = 64 * 1024;
const EXEC_TIMEOUT: Duration = Duration::from_secs(30);

/// Wraps a spawned child so that dropping it or hitting the timeout kills the
/// whole process tree, not just the shell. On Unix the group kill covers the
/// tree; on Windows `taskkill /T` is the portable equivalent.
struct ManagedChild {
    inner: Child,
    tree_killed: bool,
}

impl ManagedChild {
    fn new(inner: Child) -> Self {
        Self {
            inner,
            tree_killed: false,
        }
    }

    fn kill_tree(&mut self) {
        if self.tree_killed {
            return;
        }
        self.tree_killed = true;
        #[cfg(windows)]
        if let Some(pid) = self.inner.id() {
            let _ = std::process::Command::new("taskkill")
                .args(["/T", "/F", "/PID", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        #[cfg(not(windows))]
        let _ = self.inner.start_kill();
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        self.kill_tree();
    }
}

/// Reads a pipe to the end, appending to `buffer` and forwarding every chunk
/// to `progress` while it runs (live output for the UI).
async fn drain_pipe(
    pipe: Option<impl AsyncRead + Unpin>,
    progress: Option<&tokio::sync::mpsc::UnboundedSender<String>>,
) -> Vec<u8> {
    let mut buffer = Vec::new();
    let Some(mut pipe) = pipe else {
        return buffer;
    };
    let mut chunk = [0u8; 4096];
    loop {
        match pipe.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if buffer.len() < MAX_CAPTURE_BYTES {
                    let room = MAX_CAPTURE_BYTES - buffer.len();
                    buffer.extend_from_slice(&chunk[..n.min(room)]);
                }
                if let Some(sender) = progress {
                    if buffer.len() <= MAX_OUTPUT_CHARS {
                        let text = String::from_utf8_lossy(&chunk[..n]).to_string();
                        let _ = sender.send(text);
                    }
                }
            }
        }
    }
    buffer
}

/// A long-lived shell behind `exec` calls with `persistent: true`. Dropping
/// it kills the whole process tree.
struct ShellSession {
    /// Kept only for its Drop: it kills the shell process tree.
    #[allow(dead_code)]
    child: ManagedChild,
    stdin: tokio::process::ChildStdin,
    stdout: tokio::io::BufReader<tokio::process::ChildStdout>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolOutcome {
    pub output: String,
    pub is_error: bool,
}

/// One item in the model's working list, shown to the user by the clients.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TodoEntry {
    pub text: String,
    pub status: String,
}

impl TodoEntry {
    /// One display line, e.g. `[x] build it` or `[ ] write tests`.
    pub fn line(&self) -> String {
        let mark = match self.status.as_str() {
            "done" => "x",
            "in_progress" => "~",
            _ => " ",
        };
        format!("[{mark}] {}", self.text)
    }
}

// Not Clone/Debug: the registry owns the persistent shell session.
pub struct ToolRegistry {
    root: PathBuf,
    max_output_chars: usize,
    exec_timeout: Duration,
    /// When skills were discovered, their summary powers the `use_skill` spec.
    skills_summary: Option<String>,
    /// Long-lived shell for `exec` calls with `persistent: true`; its working
    /// directory and exported variables survive between calls. Shared by
    /// clones (sub-agents) so their persistent commands stay serialized.
    shell: std::sync::Arc<tokio::sync::Mutex<Option<ShellSession>>>,
    /// On-disk undo backups taken before every successful edit.
    checkpoints: CheckpointStore,
    /// Shared todo list for the `todo` tool; clones share the same list.
    todos: std::sync::Arc<std::sync::Mutex<Vec<TodoEntry>>>,
}

impl Clone for ToolRegistry {
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
            max_output_chars: self.max_output_chars,
            exec_timeout: self.exec_timeout,
            skills_summary: self.skills_summary.clone(),
            shell: std::sync::Arc::clone(&self.shell),
            checkpoints: self.checkpoints.clone(),
            todos: std::sync::Arc::clone(&self.todos),
        }
    }
}

impl ToolRegistry {
    pub fn new(root: impl AsRef<Path>) -> Result<Self, String> {
        let root = std::fs::canonicalize(root.as_ref())
            .map_err(|error| format!("workspace {}: {error}", root.as_ref().display()))?;
        if !root.is_dir() {
            return Err(format!("workspace is not a directory: {}", root.display()));
        }
        // Build the checkpoint store before `root` is moved into the struct
        // below, otherwise the later `&root` would borrow a moved value.
        let checkpoints = CheckpointStore::for_workspace(&root);
        Ok(Self {
            root,
            max_output_chars: MAX_OUTPUT_CHARS,
            exec_timeout: EXEC_TIMEOUT,
            skills_summary: None,
            shell: std::sync::Arc::new(tokio::sync::Mutex::new(None)),
            checkpoints,
            todos: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
        })
    }

    /// Attaches the discovered skill summary so `specs()` exposes the
    /// `use_skill` contract.
    pub fn with_skill_summary(mut self, summary: impl Into<String>) -> Self {
        let summary = summary.into();
        self.skills_summary = (!summary.is_empty()).then_some(summary);
        self
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Handles a `/undo` command: restores the newest checkpoint and
    /// returns the workspace-relative paths it touched.
    pub fn undo_last(&self) -> Result<Vec<String>, String> {
        self.checkpoints.undo_last()
    }

    /// Whether an undo snapshot is waiting.
    pub fn has_checkpoint(&self) -> bool {
        self.checkpoints.has_checkpoint()
    }

    /// Snapshot of the todo list for the client (/todos, plan display).
    pub fn todo_items(&self) -> Vec<TodoEntry> {
        self.todos.lock().map(|list| list.clone()).unwrap_or_default()
    }

    /// Rendered todo lines, e.g. for AgentEvent::TodosUpdated.
    pub fn todo_lines(&self) -> Vec<String> {
        self.todo_items().iter().map(TodoEntry::line).collect()
    }

    /// Compact schemas: every extra description costs tokens on every model
    /// request, so contracts live in the one-line docs. Includes the
    /// `use_skill` contract when a skill summary was attached.
    pub fn specs(&self) -> Vec<ToolSpec> {
        let mut specs = Self::all_specs();
        if let Some(summary) = &self.skills_summary {
            specs.push(ToolSpec {
                name: "use_skill".into(),
                description: format!(
                    "Load a workspace skill's full instructions. Available: {summary}"
                ),
                parameters: json!({
                    "type": "object",
                    "properties": { "name": { "type": "string" } },
                    "required": ["name"],
                    "additionalProperties": false
                }),
            });
        }
        specs
    }

    /// Tool contracts restricted to the given names, for sub-agents and
    /// other restricted loops. Unknown names are skipped.
    pub fn specs_for(allowed: &[&str]) -> Vec<ToolSpec> {
        Self::all_specs()
            .into_iter()
            .filter(|spec| allowed.contains(&spec.name.as_str()))
            .collect()
    }

    fn all_specs() -> Vec<ToolSpec> {
        vec![
            ToolSpec {
                name: "read".into(),
                description: "Read part of a text file by 1-based line range; every output \
line is prefixed 'NNN | ' with its true file line number and the first line is a header \
'path · lines A-B of T'. Args: path; start (default 1); end (inclusive, default start+199); \
include_comment (default false — comment lines are hidden to save tokens). \
Max 400 lines per call; truncated output names the next range."
                    .into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start": { "type": "integer" },
                        "end": { "type": "integer" },
                        "include_comment": { "type": "boolean" }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "grep".into(),
                description: "Search file contents for a literal substring (not a regex) and return matching lines as 'path:line: text'. Args: pattern; path (file or directory, default workspace root); include (file-name glob such as '*.rs'). Read-only, so it runs without approval."
                    .into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string" },
                        "path": { "type": "string" },
                        "include": { "type": "string" }
                    },
                    "required": ["pattern"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "glob".into(),
                description: "List workspace files whose relative path matches a glob; '*' and '?' stay inside one path segment, '**' spans segments. Args: pattern (e.g. 'src/**/*.rs'); path (directory, default workspace root). Read-only, so it runs without approval."
                    .into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string" },
                        "path": { "type": "string" }
                    },
                    "required": ["pattern"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "git_status".into(),
                description: "Show the working tree status: current branch plus staged, unstaged and untracked changes. No args. Read-only, so it runs without approval."
                    .into(),
                parameters: json!({
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "git_diff".into(),
                description: "Show the unified diff of pending changes. Args: path (file or directory, default whole repo); staged (default false — true shows the index against HEAD). Read-only, so it runs without approval."
                    .into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "staged": { "type": "boolean" }
                    },
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "git_log".into(),
                description: "Show recent commits as '<hash> <date> <author> <subject>'. Args: limit (1-50, default 10); path (only commits touching it). Read-only, so it runs without approval."
                    .into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "limit": { "type": "integer" },
                        "path": { "type": "string" }
                    },
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "patch_file".into(),
                description: "Replace one or more unique exact substrings in an existing file. \
Args: path; patches (array of {search, replace} — each search must match exactly once in the \
original content; all patches are validated before any write, so a failure leaves the file \
unchanged); or a single {search, replace} pair. patch_file cannot create files — use create_file.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "patches": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "search": { "type": "string" },
                                    "replace": { "type": "string" }
                                },
                                "required": ["search", "replace"],
                                "additionalProperties": false
                            }
                        },
                        "search": { "type": "string" },
                        "replace": { "type": "string" }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "create_file".into(),
                description: "Create a NEW file with the given content. Fails if the file \
already exists — use patch_file to edit an existing file. Missing parent directories are \
created. Args: path; content (may be empty).".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" }
                    },
                    "required": ["path", "content"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "exec".into(),
                description: "Run a shell command in the workspace; output is capped. Args: \
cmd; timeout (seconds, 1-120, default 30); persistent (default false — run in a long-lived \
shell whose working directory and exported variables survive between calls)."
                    .into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "cmd": { "type": "string" },
                        "timeout": { "type": "integer" },
                        "persistent": { "type": "boolean" }
                    },
                    "required": ["cmd"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "todo".into(),
                description: "Manage the working list shown to the user. action=set (items: [{text, status: pending|in_progress|done}]) replaces the whole list; action=list prints it; action=update (index 1-based, status and/or text) edits one item; action=clear empties it. Use it for multi-step work and, in plan mode, to present the plan.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["set", "list", "update", "clear"] },
                        "items": { "type": "array", "items": { "type": "object", "properties": { "text": { "type": "string" }, "status": { "type": "string", "enum": ["pending", "in_progress", "done"] } }, "required": ["text"], "additionalProperties": false } },
                        "index": { "type": "integer" },
                        "text": { "type": "string" },
                        "status": { "type": "string", "enum": ["pending", "in_progress", "done"] }
                    },
                    "required": ["action"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "ask_user".into(),
                description: "Ask the user one question and wait; they may pick an \
option (1, 2, ...) or type free text."
                    .into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "question": { "type": "string" },
                        "options": {
                            "type": "array",
                            "items": { "type": "string" }
                        }
                    },
                    "required": ["question"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "spawn_agent".into(),
                description: "Run an isolated sub-agent on one self-contained task; it \
cannot ask questions and its final report is returned here."
                    .into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "task": { "type": "string" },
                        "name": { "type": "string" },
                        "readonly": { "type": "boolean" }
                    },
                    "required": ["task"],
                    "additionalProperties": false
                }),
            },
            ToolSpec {
                name: "spawn_agents".into(),
                description: "Run 2-4 isolated sub-agents in parallel on independent tasks; \
their labeled reports are returned together."
                    .into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "tasks": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "task": { "type": "string" },
                                    "name": { "type": "string" },
                                    "readonly": { "type": "boolean" }
                                },
                                "required": ["task"],
                                "additionalProperties": false
                            }
                        }
                    },
                    "required": ["tasks"],
                    "additionalProperties": false
                }),
            },
        ]
    }

    pub async fn execute(&self, call: &ToolCall) -> ToolOutcome {
        self.dispatch(call, None).await
    }

    /// Like `execute`, but streams incremental `exec` output chunks through
    /// `progress` while the command runs (used by the agent loop to feed the
    /// UI live). Other tools ignore the channel.
    pub async fn execute_with_progress(
        &self,
        call: &ToolCall,
        progress: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> ToolOutcome {
        self.dispatch(call, Some(&progress)).await
    }

    async fn dispatch(
        &self,
        call: &ToolCall,
        progress: Option<&tokio::sync::mpsc::UnboundedSender<String>>,
    ) -> ToolOutcome {
        let arguments: Value = match serde_json::from_str(&call.arguments) {
            Ok(value) => value,
            Err(error) => {
                return ToolOutcome {
                    output: format!("invalid arguments: {error}"),
                    is_error: true,
                };
            }
        };

        let result = match call.name.as_str() {
            // `read_lines` is kept as an alias so resumed sessions replaying
            // older transcripts still execute those calls.
            "read" | "read_lines" => self.read(&arguments).await,
            "grep" => self.grep(&arguments).await,
            "glob" => self.glob(&arguments).await,
            "git_status" => self.git_status().await,
            "git_diff" => self.git_diff(&arguments).await,
            "git_log" => self.git_log(&arguments).await,
            "patch_file" => self.patch_file(&arguments).await,
            "create_file" => self.create_file(&arguments).await,
            "exec" => self.exec(&arguments, progress).await,
            "todo" => self.todo(&arguments),
            // Routed by the agent loop to the client; reaching this means the
            // routing was skipped.
            "ask_user" => Err("ask_user is answered by the client, not executed".into()),
            "use_skill" => Err("use_skill is resolved by the agent loop".into()),
            other => Err(format!("unknown tool: {other}")),
        };

        match result {
            Ok(output) => ToolOutcome {
                output: truncate_chars(output, self.max_output_chars),
                is_error: false,
            },
            Err(error) => ToolOutcome {
                output: truncate_chars(error, self.max_output_chars),
                is_error: true,
            },
        }
    }

    async fn read(&self, arguments: &Value) -> Result<String, String> {
        let raw_path = required_str(arguments, "path")?;
        let start = arguments
            .get("start")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(1);
        let mut end = arguments
            .get("end")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or_else(|| start.saturating_add(DEFAULT_READ_WINDOW - 1));
        if start == 0 || end < start {
            return Err("start must be >= 1 and end >= start".into());
        }

        let path = self.resolve(raw_path).await?;
        let content = fs::read_to_string(&path)
            .await
            .map_err(|error| format!("{raw_path}: {error}"))?;
        let lines: Vec<&str> = content.lines().collect();
        let total = lines.len();
        if start > total {
            return Err(format!(
                "start line {start} is beyond EOF ({raw_path} has {total} lines)"
            ));
        }

        // Comment lines are hidden by default: docs and licenses dominate
        // many ranges while rarely changing what the model needs to know.
        let include_comment = arguments
            .get("include_comment")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let syntax = comment_syntax(raw_path);
        let mut filtered = 0usize;

        let mut truncated = false;
        if end > total {
            end = total;
        }
        if end - start + 1 > MAX_READ_LINES {
            end = start + MAX_READ_LINES - 1;
            truncated = true;
        }

        let width = end.to_string().len();
        let mut rows: Vec<String> = Vec::new();
        let mut emitted = 0usize;
        if include_comment {
            for (offset, line) in lines[start - 1..end].iter().enumerate() {
                let row = format!("{:>width$} | {line}", start + offset, width = width);
                if body_chars(&rows) + row.len() > READ_OUTPUT_CHAR_BUDGET && !rows.is_empty() {
                    truncated = true;
                    break;
                }
                rows.push(row);
                emitted += 1;
            }
        } else {
            // Block-comment state must be tracked from the file start so a
            // range that opens inside a comment is filtered correctly.
            let mut in_block = false;
            for line in &lines[..start - 1] {
                advance_block_state(line, syntax, &mut in_block);
            }
            for (offset, line) in lines[start - 1..end].iter().enumerate() {
                if is_comment_line(line, syntax, &mut in_block) {
                    filtered += 1;
                    continue;
                }
                let row = format!("{:>width$} | {line}", start + offset, width = width);
                if body_chars(&rows) + row.len() > READ_OUTPUT_CHAR_BUDGET && !rows.is_empty() {
                    truncated = true;
                    break;
                }
                rows.push(row);
                emitted += 1;
            }
        }
        let end = if emitted > 0 {
            start + emitted - 1
        } else {
            end
        };

        let mut output = format!("{raw_path} · lines {start}-{end} of {total}");
        if filtered > 0 {
            output.push_str(&format!(
                " ({filtered} comment lines hidden; include_comment: true to show)"
            ));
        }
        if truncated {
            output.push_str(&format!(
                "\n(truncated; next: read {raw_path} start {})",
                start + emitted
            ));
        } else if emitted == 0 && filtered > 0 {
            // A range made entirely of comment lines would otherwise look like
            // an empty file, and the model would re-request the same range.
            output.push_str(
                "\n(all lines in this range are comments; include_comment: true shows them)",
            );
            if end < total {
                output.push_str(&format!("\n(next: read {raw_path} start {})", end + 1));
            }
        }
        if !rows.is_empty() {
            output.push('\n');
            output.push_str(&rows.join("\n"));
        }
        Ok(output)
    }

    /// Root for a search: the `path` argument resolved inside the workspace,
    /// or the workspace itself.
    async fn search_root(&self, arguments: &Value) -> Result<PathBuf, String> {
        match arguments.get("path").and_then(Value::as_str) {
            Some(raw) => self.resolve(raw).await,
            None => Ok(self.root.clone()),
        }
    }

    async fn grep(&self, arguments: &Value) -> Result<String, String> {
        let pattern = required_str(arguments, "pattern")?.to_string();
        let root = self.search_root(arguments).await?;
        let include = arguments
            .get("include")
            .and_then(Value::as_str)
            .map(str::to_string);
        let pattern_for_task = pattern.clone();
        // Walking and reading files is blocking IO; keep it off the async
        // runtime so a large tree cannot stall the TUI.
        let output = tokio::task::spawn_blocking(move || {
            grep_blocking(&root, &pattern_for_task, include.as_deref())
        })
        .await
        .map_err(|error| format!("grep task failed: {error}"))??;
        if output.is_empty() {
            return Ok(format!("no matches for `{pattern}`"));
        }
        Ok(output)
    }

    async fn glob(&self, arguments: &Value) -> Result<String, String> {
        let pattern = required_str(arguments, "pattern")?.to_string();
        let root = self.search_root(arguments).await?;
        let pattern_for_task = pattern.clone();
        let output = tokio::task::spawn_blocking(move || {
            glob_blocking(&root, &pattern_for_task)
        })
        .await
        .map_err(|error| format!("glob task failed: {error}"))??;
        if output.is_empty() {
            return Ok(format!("no files match `{pattern}`"));
        }
        Ok(output)
    }

    async fn patch_file(&self, arguments: &Value) -> Result<String, String> {
        let raw_path = required_str(arguments, "path")?;
        let patches = patch_list(arguments)?;

        let path = self.resolve(raw_path).await?;
        let content = fs::read_to_string(&path)
            .await
            .map_err(|error| format!("{raw_path}: {error}"))?;
        let updated = apply_patches(&content, &patches, raw_path)?;
        let warning = self.checkpoint(&[path.clone()]);
        fs::write(&path, updated)
            .await
            .map_err(|error| format!("{raw_path}: {error}"))?;
        let mut message = format!(
            "ok ({n} patch{n_plural} applied to {raw_path})",
            n = patches.len(),
            n_plural = if patches.len() == 1 { "" } else { "es" }
        );
        if let Some(warning) = warning {
            message.push_str(&format!(
                "\nwarning: {warning}; this edit cannot be undone"
            ));
        }
        Ok(message)
    }

    async fn create_file(&self, arguments: &Value) -> Result<String, String> {
        let raw_path = required_str(arguments, "path")?;
        let content = required_str(arguments, "content")?;
        let path = self.resolve_for_create(raw_path).await?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .await
                .map_err(|error| format!("{raw_path}: {error}"))?;
        }
        let warning = self.checkpoint(&[path.clone()]);
        fs::write(&path, content)
            .await
            .map_err(|error| format!("{raw_path}: {error}"))?;
        let mut message = format!("created {raw_path}");
        if let Some(warning) = warning {
            message.push_str(&format!(
                "\nwarning: {warning}; this file cannot be removed by undo"
            ));
        }
        Ok(message)
    }

    /// Unified diff of what a `patch_file`/`create_file` call would change,
    /// computed before anything is written. `None` when the call is not a file
    /// edit or cannot be previewed (an invalid patch, an existing create_file
    /// target, ...), so clients can fall back to showing the raw arguments.
    pub async fn preview_diff(&self, name: &str, arguments: &Value) -> Option<String> {
        match name {
            "patch_file" => {
                let raw_path = required_str(arguments, "path").ok()?;
                let patches = patch_list(arguments).ok()?;
                let path = self.resolve(raw_path).await.ok()?;
                let content = fs::read_to_string(&path).await.ok()?;
                let updated = apply_patches(&content, &patches, raw_path).ok()?;
                Some(crate::diff::unified(raw_path, &content, &updated))
            }
            "create_file" => {
                let raw_path = required_str(arguments, "path").ok()?;
                let content = required_str(arguments, "content").ok()?;
                self.resolve_for_create(raw_path).await.ok()?;
                if content.is_empty() {
                    return Some(format!("--- /dev/null\n+++ b/{raw_path}\n(new empty file)"));
                }
                Some(crate::diff::unified(raw_path, "", content))
            }
            _ => None,
        }
    }

    /// Runs a read-only `git` command in the workspace. Arguments are passed as
    /// argv and never through a shell, so nothing the model supplies can be
    /// interpreted as a command.
    async fn git(&self, args: &[&str]) -> Result<String, String> {
        let output = Command::new("git")
            .args(args)
            .current_dir(&self.root)
            .stdin(Stdio::null())
            .output()
            .await
            .map_err(|error| format!("git: {error}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("git {}: {}", args.join(" "), stderr.trim()));
        }
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }

    async fn git_status(&self) -> Result<String, String> {
        let output = self.git(&["status", "--short", "--branch"]).await?;
        Ok(if output.trim().is_empty() {
            "clean working tree".into()
        } else {
            output
        })
    }

    async fn git_diff(&self, arguments: &Value) -> Result<String, String> {
        let staged = arguments
            .get("staged")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let path = arguments.get("path").and_then(Value::as_str);
        // `--no-ext-diff` / `--no-textconv` keep an unapproved `git diff` from
        // running external diff drivers or textconv filters named in git config.
        let mut args = vec!["diff", "--no-color", "--no-ext-diff", "--no-textconv"];
        if staged {
            args.push("--staged");
        }
        if let Some(path) = path {
            args.push("--");
            args.push(path);
        }
        let output = self.git(&args).await?;
        Ok(if output.trim().is_empty() {
            "no changes".into()
        } else {
            output
        })
    }

    async fn git_log(&self, arguments: &Value) -> Result<String, String> {
        let limit = arguments
            .get("limit")
            .and_then(Value::as_u64)
            .unwrap_or(10)
            .clamp(1, 50)
            .to_string();
        let path = arguments.get("path").and_then(Value::as_str);
        let mut args = vec![
            "log",
            "--no-color",
            "--date=short",
            "--pretty=format:%h %ad %an %s",
            "-n",
            limit.as_str(),
        ];
        if let Some(path) = path {
            args.push("--");
            args.push(path);
        }
        let output = self.git(&args).await?;
        Ok(if output.trim().is_empty() {
            "no commits".into()
        } else {
            output
        })
    }

    fn todo(&self, arguments: &Value) -> Result<String, String> {
        let action = required_str(arguments, "action")?;
        let mut list = self.todos.lock().map_err(|_| "todo list is locked".to_string())?;
        match action {
            "set" => {
                let items = arguments.get("items").and_then(Value::as_array).ok_or_else(|| "set needs an `items` array".to_string())?;
                let mut next = Vec::new();
                for item in items {
                    let text = item.get("text").and_then(Value::as_str).unwrap_or("").trim().to_string();
                    if text.is_empty() { return Err("todo item text must not be empty".into()); }
                    let status = item.get("status").and_then(Value::as_str).unwrap_or("pending");
                    if !matches!(status, "pending" | "in_progress" | "done") { return Err(format!("invalid todo status: {status}")); }
                    next.push(TodoEntry { text, status: status.to_string() });
                }
                *list = next;
                Ok(render_todos(&list))
            }
            "list" => Ok(render_todos(&list)),
            "update" => {
                let index = arguments.get("index").and_then(Value::as_u64).ok_or_else(|| "update needs a 1-based `index`".to_string())?;
                let idx = usize::try_from(index).ok().filter(|i| *i >= 1).ok_or_else(|| "index must be >= 1".to_string())? - 1;
                let item = list.get_mut(idx).ok_or_else(|| format!("todo index {} is out of range", idx + 1))?;
                if let Some(status) = arguments.get("status").and_then(Value::as_str) {
                    if !matches!(status, "pending" | "in_progress" | "done") { return Err(format!("invalid todo status: {status}")); }
                    item.status = status.to_string();
                }
                if let Some(text) = arguments.get("text").and_then(Value::as_str) {
                    let text = text.trim();
                    if text.is_empty() { return Err("todo item text must not be empty".into()); }
                    item.text = text.to_string();
                }
                Ok(render_todos(&list))
            }
            "clear" => { list.clear(); Ok("todo list cleared".to_string()) }
            other => Err(format!("unknown todo action: {other} (expected set, list, update or clear)")),
        }
    }

    /// Best-effort undo snapshot: backups live outside the workspace, so a
    /// failure here must never block the edit itself. The returned warning is
    /// surfaced in the tool result; otherwise the model (and the user) would
    /// believe an undo point exists when it does not.
    fn checkpoint(&self, paths: &[PathBuf]) -> Option<String> {
        self.checkpoints
            .snapshot_files(paths)
            .err()
            .map(|error| format!("undo snapshot failed: {error}"))
    }

    /// Resolves a to-be-created path. Relative paths are rooted at the
    /// workspace; absolute paths and paths outside it are allowed because the
    /// model may need to create test fixtures or temporary files elsewhere.
    async fn resolve_for_create(&self, raw: &str) -> Result<PathBuf, String> {
        let candidate = Path::new(raw);
        let candidate = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            self.root.join(candidate)
        };
        if candidate.exists() {
            return Err(format!("file already exists: {raw} (use patch_file to edit it)"));
        }
        Ok(candidate)
    }

    /// Per-call timeout: `timeout` argument (seconds) clamped to 1-120,
    /// falling back to the registry default.
    fn exec_duration(&self, arguments: &Value) -> Result<Duration, String> {
        match arguments.get("timeout").and_then(Value::as_u64) {
            Some(seconds) => {
                if !(1..=120).contains(&seconds) {
                    return Err("timeout must be between 1 and 120 seconds".into());
                }
                Ok(Duration::from_secs(seconds))
            }
            None => Ok(self.exec_timeout),
        }
    }

    async fn exec(
        &self,
        arguments: &Value,
        progress: Option<&tokio::sync::mpsc::UnboundedSender<String>>,
    ) -> Result<String, String> {
        let cmd = required_str(arguments, "cmd")?;
        if cmd.trim().is_empty() {
            return Err("cmd must not be empty".into());
        }
        let duration = self.exec_duration(arguments)?;

        #[cfg(unix)]
        if arguments.get("persistent").and_then(Value::as_bool).unwrap_or(false) {
            return self.exec_persistent(cmd, duration, progress).await;
        }

        #[cfg(windows)]
        let mut command = {
            let mut command = Command::new("cmd");
            command.arg("/C").arg(cmd);
            command
        };
        #[cfg(not(windows))]
        let mut command = {
            let mut command = Command::new("sh");
            command.arg("-c").arg(cmd);
            command
        };

        #[cfg(unix)]
        command.process_group(0);
        command
            .current_dir(&self.root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let child = command
            .spawn()
            .map_err(|error| format!("spawn failed: {error}"))?;
        let mut child = ManagedChild::new(child);
        #[cfg(unix)]
        let child_pid = child.inner.id();

        let stdout = child.inner.stdout.take();
        let stderr = child.inner.stderr.take();
        let wait = async {
            let (stdout, stderr, status) = tokio::join!(
                drain_pipe(stdout, progress),
                drain_pipe(stderr, progress),
                child.inner.wait()
            );
            (stdout, stderr, status)
        };

        let output = match timeout(duration, wait).await {
            Ok(output) => output,
            Err(_) => {
                #[cfg(unix)]
                if let Some(pid) = child_pid {
                    let _ = Command::new("kill")
                        .arg("-KILL")
                        .arg(format!("-{pid}"))
                        .status()
                        .await;
                }
                child.kill_tree();
                return Err(format!(
                    "exec timed out after {}s",
                    duration.as_secs()
                ));
            }
        };
        let (stdout, stderr, status) = output;
        let status = status.map_err(|error| format!("exec failed: {error}"))?;
        let stdout = String::from_utf8_lossy(&stdout);
        let stderr = String::from_utf8_lossy(&stderr);
        let captured_was_capped =
            stdout.len() >= MAX_CAPTURE_BYTES || stderr.len() >= MAX_CAPTURE_BYTES;
        let mut text = String::new();
        if !stdout.is_empty() {
            text.push_str(&stdout);
        }
        if !stderr.is_empty() {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&stderr);
        }
        if captured_was_capped {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str("[output truncated]");
        }
        if status.success() {
            if text.is_empty() {
                Ok("ok".into())
            } else {
                Ok(text)
            }
        } else {
            Err(format!(
                "exit {}\n{text}",
                status.code().unwrap_or(-1)
            ))
        }
    }

    /// Runs `cmd` in the persistent shell session, spawning the session on
    /// first use. The working directory and exported variables persist; the
    /// session is discarded (and killed) on timeout, exit or error so the
    /// next call starts clean.
    #[cfg(unix)]
    async fn exec_persistent(
        &self,
        cmd: &str,
        duration: Duration,
        progress: Option<&tokio::sync::mpsc::UnboundedSender<String>>,
    ) -> Result<String, String> {
        use tokio::io::AsyncWriteExt;

        let mut guard = self.shell.lock().await;
        if guard.is_none() {
            *guard = Some(self.spawn_shell().await?);
        }
        let session = guard.as_mut().expect("shell session was just spawned");
        let write_result = session
            .stdin
            .write_all(format!("{cmd}\necho {SHELL_SENTINEL}$?\n").as_bytes())
            .await;
        if write_result.is_err() {
            *guard = None;
            return Err("persistent shell is not accepting commands".into());
        }
        if let Err(error) = session.stdin.flush().await {
            *guard = None;
            return Err(format!("persistent shell flush failed: {error}"));
        }

        let deadline = tokio::time::Instant::now() + duration;
        let mut output = String::new();
        let mut forwarded = 0usize;
        let mut output_truncated = false;
        loop {
            tokio::select! {
                biased;
                _ = tokio::time::sleep_until(deadline) => {
                    *guard = None; // kills the shell on drop
                    return Err(format!(
                        "exec timed out after {}s",
                        duration.as_secs()
                    ));
                }
                line = async {
                    let mut buffer = String::new();
                    match tokio::io::AsyncBufReadExt::read_line(
                        &mut session.stdout,
                        &mut buffer,
                    )
                    .await
                    {
                        Ok(0) => Ok(None),
                        Ok(_) => Ok(Some(buffer)),
                        Err(error) => Err(error),
                    }
                } => {
                    match line {
                        Ok(Some(line)) => {
                            let line = line.trim_end_matches('\n').to_string();
                            if let Some(code) = line.strip_prefix(SHELL_SENTINEL) {
                                let code: i64 = match code.trim().parse() {
                                    Ok(code) => code,
                                    Err(_) => {
                                        // The protocol is desynchronized; the
                                        // next call would read this sentinel as
                                        // stale output and return the wrong
                                        // exit code, so discard the shell.
                                        *guard = None;
                                        return Err(
                                            "persistent shell lost its exit code".into()
                                        );
                                    }
                                };
                                if output_truncated {
                                    output.push_str("\n[output truncated]");
                                }
                                return if code == 0 {
                                    if output.is_empty() {
                                        Ok("ok".into())
                                    } else {
                                        Ok(output)
                                    }
                                } else {
                                    Err(format!("exit {code}\n{output}"))
                                };
                            }
                            if output.len() < MAX_CAPTURE_BYTES {
                                output.push_str(&line);
                                output.push('\n');
                            } else {
                                output_truncated = true;
                            }
                            if let Some(sender) = progress {
                                if forwarded < MAX_OUTPUT_CHARS {
                                    forwarded += line.len();
                                    let _ = sender.send(line + "\n");
                                }
                            }
                        }
                        Ok(None) => {
                            *guard = None;
                            return Err("persistent shell exited unexpectedly".into());
                        }
                        Err(error) => {
                            *guard = None;
                            return Err(format!("persistent shell: {error}"));
                        }
                    }
                }
            }
        }
    }

    /// Spawns the long-lived shell with stderr merged into stdout, so
    /// nothing blocks on an unread stderr pipe between calls.
    #[cfg(unix)]
    async fn spawn_shell(&self) -> Result<ShellSession, String> {
        use tokio::io::AsyncWriteExt;

        let mut command = Command::new("sh");
        #[cfg(unix)]
        command.process_group(0);
        command
            .current_dir(&self.root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command
            .spawn()
            .map_err(|error| format!("spawn failed: {error}"))?;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "shell has no stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "shell has no stdout".to_string())?;
        stdin
            .write_all(b"exec 2>&1\n")
            .await
            .map_err(|error| format!("shell setup failed: {error}"))?;
        stdin
            .flush()
            .await
            .map_err(|error| format!("shell setup failed: {error}"))?;
        Ok(ShellSession {
            child: ManagedChild::new(child),
            stdin,
            stdout: tokio::io::BufReader::new(stdout),
        })
    }

    /// Resolves a path the model named. Paths outside the workspace are
    /// deliberately allowed (agent tooling often needs fixtures, configs or a
    /// sibling checkout); approvals still gate writes (`patch_file`,
    /// `create_file`) and `exec`, while read-only tools stay unapproved.
    /// Keep this intent explicit so the missing containment check is not
    /// "fixed" back in by accident.
    async fn resolve(&self, raw: &str) -> Result<PathBuf, String> {
        let candidate = Path::new(raw);
        let candidate = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            self.root.join(candidate)
        };
        fs::canonicalize(&candidate)
            .await
            .map_err(|error| format!("{raw}: {error}"))
    }
}

/// Blocking half of `grep`: walking and reading files runs on a blocking
/// thread so the async runtime (and the TUI) stays responsive.
fn grep_blocking(root: &Path, pattern: &str, include: Option<&str>) -> Result<String, String> {
    let mut files = Vec::new();
    if root.is_file() {
        files.push(root.to_path_buf());
    } else {
        collect_files(root, &mut files);
    }
    let mut output = String::new();
    for file in files {
        if let Some(include) = include {
            let name = file
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or_default();
            if !segment_match(include, name) {
                continue;
            }
        }
        let Ok(content) = std::fs::read_to_string(&file) else {
            continue;
        };
        for (index, line) in content.lines().enumerate() {
            if line.contains(pattern) {
                output.push_str(&format!(
                    "{}:{}: {}\n",
                    relative_to(root, &file),
                    index + 1,
                    line.trim()
                ));
            }
        }
    }
    Ok(output)
}

/// Blocking half of `glob`, for the same reason as [`grep_blocking`].
fn glob_blocking(root: &Path, pattern: &str) -> Result<String, String> {
    let mut files = Vec::new();
    if root.is_file() {
        files.push(root.to_path_buf());
    } else {
        collect_files(root, &mut files);
    }
    let mut matched: Vec<String> = files
        .iter()
        .map(|file| relative_to(root, file))
        .filter(|relative| glob_match(pattern, relative))
        .collect();
    matched.sort();
    Ok(matched.join("\n"))
}

/// Workspace-relative path with `/` separators, as shown to the model.
/// Falls back to the file name when `path` is the search root itself.
fn relative_to(root: &Path, path: &Path) -> String {
    let relative = path.strip_prefix(root).unwrap_or(path);
    let relative = if relative.as_os_str().is_empty() {
        path.file_name().map(Path::new).unwrap_or(path)
    } else {
        relative
    };
    relative.to_string_lossy().replace('\\', "/")
}

/// Files under `dir` in deterministic order, skipping hidden and build
/// directories the same way the repo map does.
fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = read_dir.filter_map(Result::ok).collect();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let name = entry.file_name().to_string_lossy().to_string();
        if file_type.is_dir() {
            if !crate::repo_map::skip_dir(&name) {
                collect_files(&entry.path(), out);
            }
        } else if file_type.is_file() {
            out.push(entry.path());
        }
    }
}

/// Glob over a `/`-separated path: `**` spans segments, `*` and `?` do not.
fn glob_match(pattern: &str, text: &str) -> bool {
    let pattern: Vec<&str> = pattern.split('/').collect();
    let text: Vec<&str> = text.split('/').collect();
    segments_match(&pattern, &text)
}

fn segments_match(pattern: &[&str], text: &[&str]) -> bool {
    match pattern.split_first() {
        None => text.is_empty(),
        Some((&"**", rest)) => (0..=text.len()).any(|skip| segments_match(rest, &text[skip..])),
        Some((segment, rest)) => match text.split_first() {
            Some((first, tail)) => segment_match(segment, first) && segments_match(rest, tail),
            None => false,
        },
    }
}

/// Wildcard match inside one segment: `*` any run, `?` exactly one char.
fn segment_match(pattern: &str, text: &str) -> bool {
    let pattern: Vec<char> = pattern.chars().collect();
    let text: Vec<char> = text.chars().collect();
    let (mut pattern_index, mut text_index) = (0, 0);
    let mut star = usize::MAX;
    let mut resume = 0;
    while text_index < text.len() {
        if pattern_index < pattern.len()
            && (pattern[pattern_index] == '?' || pattern[pattern_index] == text[text_index])
        {
            pattern_index += 1;
            text_index += 1;
        } else if pattern_index < pattern.len() && pattern[pattern_index] == '*' {
            star = pattern_index;
            resume = text_index;
            pattern_index += 1;
        } else if star != usize::MAX {
            pattern_index = star + 1;
            resume += 1;
            text_index = resume;
        } else {
            return false;
        }
    }
    pattern[pattern_index..]
        .iter()
        .all(|character| *character == '*')
}

fn required_str<'a>(arguments: &'a Value, key: &str) -> Result<&'a str, String> {
    arguments
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string argument: {key}"))
}

fn render_todos(list: &[TodoEntry]) -> String {
    if list.is_empty() {
        return "todo list is empty".to_string();
    }
    list.iter()
        .enumerate()
        .map(|(i, item)| format!("{}. {}", i + 1, item.line()))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Normalizes patch input: either the legacy single `{search, replace}` pair
/// or the multi-patch form `patches: [{search, replace}, ...]`.
fn patch_list(arguments: &Value) -> Result<Vec<(String, String)>, String> {
    if let Some(patches) = arguments.get("patches") {
        let list = patches
            .as_array()
            .ok_or_else(|| "patches must be an array".to_string())?;
        if list.is_empty() {
            return Err("patches must not be empty".into());
        }
        list.iter()
            .enumerate()
            .map(|(index, patch)| {
                let search = patch
                    .get("search")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("patch {}: missing string argument: search", index + 1))?;
                if search.is_empty() {
                    return Err(format!("patch {}: search must not be empty", index + 1));
                }
                let replace = patch
                    .get("replace")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("patch {}: missing string argument: replace", index + 1))?;
                Ok((search.to_string(), replace.to_string()))
            })
            .collect()
    } else {
        let search = required_str(arguments, "search")?;
        let replace = required_str(arguments, "replace")?;
        if search.is_empty() {
            return Err("search must not be empty".into());
        }
        Ok(vec![(search.to_string(), replace.to_string())])
    }
}

/// Applies every patch to the original content and returns the updated text.
/// All patches are validated before anything is produced, so a failure leaves
/// the file untouched.
fn apply_patches(
    content: &str,
    patches: &[(String, String)],
    raw_path: &str,
) -> Result<String, String> {
    // Resolve every patch to a span in the *original* content, then apply
    // the replacements from the end. Applying them sequentially with
    // `replacen` would let an earlier replacement feed a later search and
    // silently edit the wrong occurrence (e.g. a→b then b→c on "a b").
    let mut spans: Vec<(usize, usize, &str)> = Vec::new();
    for (index, (search, replace)) in patches.iter().enumerate() {
        let matches = content.matches(search).count();
        match matches {
            0 => return Err(format!("patch {}: search not found in {raw_path}", index + 1)),
            1 => {}
            count => return Err(format!("patch {}: search is not unique ({count} matches in {raw_path})", index + 1)),
        }
        let Some(start) = content.find(search) else {
            return Err(format!("patch {}: search not found in {raw_path}", index + 1));
        };
        spans.push((start, start + search.len(), replace.as_str()));
    }
    spans.sort_by_key(|(start, _, _)| *start);
    for pair in spans.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(format!(
                "patches overlap in {raw_path} at byte {}; merge them into one patch",
                pair[1].0
            ));
        }
    }
    let mut updated = content.to_string();
    for (start, end, replace) in spans.into_iter().rev() {
        updated.replace_range(start..end, replace);
    }
    Ok(updated)
}

/// Approximate size of the joined read output rows, in bytes.
fn body_chars(rows: &[String]) -> usize {
    rows.iter().map(|row| row.len() + 1).sum()
}

/// Comment syntax for a file, chosen by extension. Unknown extensions fall
/// back to `//` lines and `/* */` blocks only, so `#`-prefixed lines that
/// are not comments (Rust attributes, C preprocessor, Markdown headings,
/// CSS ids) are never dropped by mistake.
fn comment_syntax(path: &str) -> (&'static [&'static str], Option<(&'static str, &'static str)>) {
    let extension = Path::new(path)
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match extension.as_str() {
        "py" | "rb" | "sh" | "bash" | "zsh" | "toml" | "yaml" | "yml" | "ini" | "conf" | "r"
        | "pl" => (&["#"], None),
        "rs" | "c" | "h" | "cpp" | "hpp" | "cc" | "hh" | "js" | "jsx" | "ts" | "tsx" | "go"
        | "java" | "kt" | "kts" | "swift" | "scala" | "dart" | "php" | "css" | "scss" | "less"
        | "jsonc" => (&["//"], Some(("/*", "*/"))),
        "sql" | "lua" | "hs" | "elm" => (&["--"], None),
        "html" | "htm" | "xml" | "vue" | "svelte" | "md" | "markdown" => {
            (&[], Some(("<!--", "-->")))
        }
        _ => (&["//"], Some(("/*", "*/"))),
    }
}

/// Whether one line is a comment, updating the block-comment state in place.
fn is_comment_line(
    line: &str,
    syntax: (&[&str], Option<(&str, &str)>),
    in_block: &mut bool,
) -> bool {
    let trimmed = line.trim_start();
    if *in_block {
        if let Some((_, close)) = syntax.1 {
            if trimmed.contains(close) {
                *in_block = false;
            }
        }
        return true;
    }
    if let Some((open, close)) = syntax.1 {
        if trimmed.starts_with(open) {
            if !trimmed.ends_with(close) {
                *in_block = true;
            }
            return true;
        }
    }
    syntax.0.iter().any(|prefix| trimmed.starts_with(prefix))
}

/// Block-state update for lines scanned before the requested range.
fn advance_block_state(
    line: &str,
    syntax: (&[&str], Option<(&str, &str)>),
    in_block: &mut bool,
) {
    let trimmed = line.trim_start();
    if *in_block {
        if let Some((_, close)) = syntax.1 {
            if trimmed.contains(close) {
                *in_block = false;
            }
        }
    } else if let Some((open, close)) = syntax.1 {
        if trimmed.starts_with(open) && !trimmed.ends_with(close) {
            *in_block = true;
        }
    }
}

fn truncate_chars(mut text: String, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text;
    }
    let cut = text
        .char_indices()
        .nth(max_chars)
        .map(|(index, _)| index)
        .unwrap_or(text.len());
    text.truncate(cut);
    text.push_str("\n[truncated]");
    text
}

#[cfg(test)]
mod tests {
    use std::{
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::*;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "gonka-code-test-{}-{stamp}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn call(name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            id: "test".into(),
            name: name.into(),
            arguments: arguments.to_string(),
        }
    }

    #[tokio::test]
    async fn reads_inclusive_range_with_true_line_numbers() {
        let dir = TestDir::new();
        std::fs::write(dir.path().join("a.txt"), "one\ntwo\nthree\n").unwrap();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let outcome = tools
            .execute(&call(
                "read",
                json!({ "path": "a.txt", "start": 2, "end": 3 }),
            ))
            .await;
        assert!(!outcome.is_error);
        assert_eq!(
            outcome.output,
            "a.txt · lines 2-3 of 3\n2 | two\n3 | three"
        );
    }

    #[tokio::test]
    async fn read_defaults_to_a_window_from_start() {
        let dir = TestDir::new();
        let content: String = (1..=500).map(|line| format!("{line}\n")).collect();
        std::fs::write(dir.path().join("a.txt"), content).unwrap();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let outcome = tools
            .execute(&call("read", json!({ "path": "a.txt", "start": 398 })))
            .await;
        assert!(!outcome.is_error);
        let lines: Vec<&str> = outcome.output.lines().collect();
        assert_eq!(lines[0], "a.txt · lines 398-500 of 500");
        assert_eq!(lines[1], "398 | 398");
        assert_eq!(lines[2], "399 | 399");
        assert_eq!(*lines.last().unwrap(), "500 | 500");
    }

    #[tokio::test]
    async fn read_beyond_eof_is_a_clear_error() {
        let dir = TestDir::new();
        std::fs::write(dir.path().join("a.txt"), "one\n").unwrap();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let outcome = tools
            .execute(&call(
                "read",
                json!({ "path": "a.txt", "start": 995, "end": 1010 }),
            ))
            .await;
        assert!(outcome.is_error);
        assert!(outcome.output.contains("beyond EOF"));
    }

    #[tokio::test]
    async fn read_lines_alias_still_works() {
        let dir = TestDir::new();
        std::fs::write(dir.path().join("a.txt"), "one\ntwo\n").unwrap();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let outcome = tools
            .execute(&call(
                "read_lines",
                json!({ "path": "a.txt", "start": 1, "end": 2 }),
            ))
            .await;
        assert!(!outcome.is_error);
        assert!(outcome.output.contains("1 | one"));
    }

    #[tokio::test]
    async fn read_hides_comments_by_default_and_includes_on_demand() {
        let dir = TestDir::new();
        std::fs::write(
            dir.path().join("a.py"),
            "# license header\nimport os\n# setup flag\nx = 1\n",
        )
        .unwrap();
        let tools = ToolRegistry::new(dir.path()).unwrap();

        let outcome = tools
            .execute(&call("read", json!({ "path": "a.py" })))
            .await;
        assert!(!outcome.is_error);
        let text = &outcome.output;
        assert!(!text.contains("license header"));
        assert!(!text.contains("setup flag"));
        assert!(text.contains("import os"));
        assert!(text.contains("x = 1"));
        assert!(text.contains("comment lines hidden"));

        let outcome = tools
            .execute(&call(
                "read",
                json!({ "path": "a.py", "include_comment": true }),
            ))
            .await;
        assert!(outcome.output.contains("license header"));
        assert!(outcome.output.contains("setup flag"));
    }

    #[tokio::test]
    async fn read_keeps_attribute_and_preprocessor_lines() {
        let dir = TestDir::new();
        std::fs::write(
            dir.path().join("lib.rs"),
            "#[derive(Clone)]\npub struct S;\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("main.c"),
            "#include <stdio.h>\nint main(void) { return 0; }\n",
        )
        .unwrap();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let outcome = tools
            .execute(&call("read", json!({ "path": "lib.rs" })))
            .await;
        assert!(outcome.output.contains("#[derive(Clone)]"));
        let outcome = tools
            .execute(&call("read", json!({ "path": "main.c" })))
            .await;
        assert!(outcome.output.contains("#include <stdio.h>"));
    }

    #[tokio::test]
    async fn read_filters_block_comments_across_ranges() {
        let dir = TestDir::new();
        std::fs::write(
            dir.path().join("a.go"),
            "/* start\nstill comment\nend */\npackage main\n",
        )
        .unwrap();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let outcome = tools
            .execute(&call(
                "read",
                json!({ "path": "a.go", "start": 2, "end": 4 }),
            ))
            .await;
        assert!(!outcome.is_error);
        let text = &outcome.output;
        assert!(!text.contains("still comment"));
        assert!(text.contains("package main"));
    }

    #[tokio::test]
    async fn exec_timeout_argument_is_honored() {
        let dir = TestDir::new();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let started = std::time::Instant::now();
        // A command that blocks on both platforms so the 1s budget fires.
        let slow = if cfg!(windows) {
            "ping -n 30 127.0.0.1 >NUL"
        } else {
            "sleep 30"
        };
        let outcome = tools
            .execute(&call("exec", json!({ "cmd": slow, "timeout": 1 })))
            .await;
        assert!(outcome.is_error);
        assert!(outcome.output.contains("timed out after 1s"));
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
    }

    #[tokio::test]
    async fn exec_timeout_rejects_out_of_range() {
        let dir = TestDir::new();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let outcome = tools
            .execute(&call("exec", json!({ "cmd": "echo hi", "timeout": 500 })))
            .await;
        assert!(outcome.is_error);
        assert!(outcome.output.contains("between 1 and 120"));
    }

    // The persistent shell is a POSIX feature; Windows always runs one-shot.
    #[cfg(unix)]
    #[tokio::test]
    async fn exec_persistent_keeps_state_between_calls() {
        let dir = TestDir::new();
        std::fs::create_dir_all(dir.path().join("sub")).unwrap();
        let tools = ToolRegistry::new(dir.path()).unwrap();

        let outcome = tools
            .execute(&call(
                "exec",
                json!({ "cmd": "cd sub && export MARKER=gonka-code", "persistent": true }),
            ))
            .await;
        assert!(!outcome.is_error, "{}", outcome.output);

        let outcome = tools
            .execute(&call("exec", json!({ "cmd": "pwd; echo $MARKER", "persistent": true })))
            .await;
        assert!(!outcome.is_error, "{}", outcome.output);
        assert!(outcome.output.contains("/sub"));
        assert!(outcome.output.contains("gonka-code"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn exec_persistent_captures_exit_code_and_stderr() {
        let dir = TestDir::new();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        // The subshell keeps the persistent shell alive after a failing
        // command, exactly like a real failing build step would.
        let outcome = tools
            .execute(&call(
                "exec",
                json!({ "cmd": "( echo boom >&2; exit 3 )", "persistent": true }),
            ))
            .await;
        assert!(outcome.is_error);
        assert!(outcome.output.contains("exit 3"), "{}", outcome.output);
        assert!(outcome.output.contains("boom"));
        // The session survives a failed command and still works afterwards.
        let outcome = tools
            .execute(&call("exec", json!({ "cmd": "echo alive", "persistent": true })))
            .await;
        assert!(!outcome.is_error, "{}", outcome.output);
    }

    #[tokio::test]
    async fn exec_streams_output_chunks() {
        let dir = TestDir::new();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let outcome = tools
            .execute_with_progress(
                &call("exec", json!({ "cmd": "echo streamed" })),
                tx,
            )
            .await;
        assert!(!outcome.is_error);
        let mut chunks = Vec::new();
        while let Ok(chunk) = rx.try_recv() {
            chunks.push(chunk);
        }
        assert!(chunks
            .iter()
            .any(|chunk| chunk.contains("streamed")));
    }

    #[tokio::test]
    async fn patch_requires_unique_match() {
        let dir = TestDir::new();
        std::fs::write(dir.path().join("a.txt"), "x x").unwrap();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let outcome = tools
            .execute(&call(
                "patch_file",
                json!({ "path": "a.txt", "search": "x", "replace": "y" }),
            ))
            .await;
        assert!(outcome.is_error);
        assert!(outcome.output.contains("not unique"));
    }

    #[tokio::test]
    async fn patch_replaces_once() {
        let dir = TestDir::new();
        std::fs::write(dir.path().join("a.txt"), "let x = 1;").unwrap();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let outcome = tools
            .execute(&call(
                "patch_file",
                json!({ "path": "a.txt", "search": "1", "replace": "2" }),
            ))
            .await;
        assert!(!outcome.is_error);
        assert_eq!(std::fs::read_to_string(dir.path().join("a.txt")).unwrap(), "let x = 2;");
    }

    #[tokio::test]
    async fn todo_set_update_and_clear() {
        let dir = TestDir::new();
        let tools_a = ToolRegistry::new(dir.path()).unwrap();
        let tools_b = tools_a.clone();
        let outcome = tools_a
            .execute(&call(
                "todo",
                json!({ "action": "set", "items": [{"text": "build it"}, {"text": "write tests", "status": "in_progress"}] }),
            ))
            .await;
        assert!(!outcome.is_error);
        assert_eq!(tools_b.todo_lines(), vec!["[ ] build it", "[~] write tests"]);
        let outcome = tools_a
            .execute(&call("todo", json!({ "action": "update", "index": 1, "status": "done" })))
            .await;
        assert!(!outcome.is_error);
        assert_eq!(tools_b.todo_lines()[0], "[x] build it");
        let outcome = tools_a.execute(&call("todo", json!({ "action": "clear" }))).await;
        assert!(!outcome.is_error);
        assert!(tools_b.todo_lines().is_empty());
    }

    #[tokio::test]
    async fn exec_captures_output() {
        let dir = TestDir::new();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let outcome = tools
            .execute(&call("exec", json!({ "cmd": "echo gonka-code" })))
            .await;
        assert!(!outcome.is_error);
        assert!(outcome.output.contains("gonka-code"));
    }

    #[tokio::test]
    async fn exec_nonzero_is_error() {
        let dir = TestDir::new();
        let tools = ToolRegistry::new(dir.path()).unwrap();
        let outcome = tools
            .execute(&call("exec", json!({ "cmd": "exit 3" })))
            .await;
        assert!(outcome.is_error);
        assert!(outcome.output.contains("exit 3"));
    }
}
