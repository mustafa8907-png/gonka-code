//! Permission modes and the always-on destructive-action filter.
//!
//! Every tool call is evaluated by [`decide`] in two stages: first the
//! destructive filter, which runs in every mode and cannot be approved away,
//! then the mode's own policy.

use serde_json::Value;
use tokio::fs;

/// How much the agent may do before it has to ask.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PermissionMode {
    /// Every `patch_file`, `create_file` and `exec` call needs an approval.
    #[default]
    Ask,
    /// Read-only: `patch_file`, `create_file` and `exec` are refused; the
    /// model plans with read/todo tools and reports back to the user.
    Plan,
    /// File edits run unasked; commands still need an approval.
    AcceptEdits,
    /// A connected approver agent decides from the conversation history.
    /// Until that agent exists this behaves like [`PermissionMode::Ask`].
    Auto,
    /// Everything runs unasked, except what the destructive filter rejects.
    Yolo,
}

impl PermissionMode {
    pub const ALL: [Self; 5] = [
        Self::Ask,
        Self::Plan,
        Self::AcceptEdits,
        Self::Auto,
        Self::Yolo,
    ];

    /// Stable numeric code for shared runtime state (Agent's AtomicU8).
    pub fn code(self) -> u8 {
        match self {
            Self::Ask => 0,
            Self::Plan => 1,
            Self::AcceptEdits => 2,
            Self::Auto => 3,
            Self::Yolo => 4,
        }
    }

    /// Inverse of [`Self::code`]; unknown codes fall back to Ask.
    pub fn from_code(code: u8) -> Self {
        Self::ALL.get(usize::from(code)).copied().unwrap_or(Self::Ask)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Ask => "Ask",
            Self::Plan => "Plan",
            Self::AcceptEdits => "Accept Edits",
            Self::Auto => "Auto",
            Self::Yolo => "YOLO",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Ask => Self::Plan,
            Self::Plan => Self::AcceptEdits,
            Self::AcceptEdits => Self::Auto,
            Self::Auto => Self::Yolo,
            Self::Yolo => Self::Ask,
        }
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim().to_ascii_lowercase().as_str() {
            "ask" | "default" | "always-ask" => Ok(Self::Ask),
            "plan" | "plan-mode" => Ok(Self::Plan),
            "accept-edits" | "acceptedits" => Ok(Self::AcceptEdits),
            "auto" => Ok(Self::Auto),
            "yolo" => Ok(Self::Yolo),
            other => Err(format!(
                "unknown mode: {other} (expected ask, plan, accept-edits, auto or yolo)"
            )),
        }
    }

    /// Whether a tool call may be answered without the user, ignoring the
    /// destructive filter (which [`decide`] applies on top of this).
    pub fn allows(self, tool: &str) -> bool {
        match self {
            Self::Yolo => tool == "patch_file" || tool == "create_file" || tool == "exec",
            Self::AcceptEdits => tool == "patch_file" || tool == "create_file",
            Self::Ask | Self::Auto | Self::Plan => false,
        }
    }

    /// Whether this mode is the read-only planning mode.
    pub fn is_plan(self) -> bool {
        self == Self::Plan
    }
}

/// Notice emitted when a client asks for Plan mode while a task is running.
pub const PLAN_SWITCH_BLOCKED_NOTICE: &str =
    "plan mode cannot be enabled while a task is running; finish or stop the task first";

/// What may happen to a tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// Run without asking.
    Allow,
    /// Request user approval.
    AskUser,
    /// Auto mode: let the approver agent decide; it may escalate to the user.
    AskApprover,
    /// Refuse; the reason is returned to the model as a tool error and no
    /// approval flow can override it.
    Reject(String),
}

/// Evaluates a tool call: destructive filter first, then the mode policy.
/// `read_lines` (and any future read-only tool) is always allowed.
pub async fn decide(mode: PermissionMode, tool: &str, arguments: &Value) -> Decision {
    if tool == "mcp_login" || tool.starts_with("mcp__") {
        return if mode.is_plan() {
            Decision::Reject("MCP calls are unavailable in read-only plan mode".into())
        } else if tool == "mcp_login" || mode == PermissionMode::Yolo {
            Decision::Allow
        } else {
            Decision::AskUser
        };
    }
    if tool != "patch_file" && tool != "create_file" && tool != "exec" {
        return Decision::Allow;
    }
    if mode.is_plan() {
        return Decision::Reject(format!(
            "refused: plan mode is read-only, so `{tool}` cannot run; present the plan with the todo tool and ask the user to switch out of plan mode"
        ));
    }
    if let Some(reason) = destructive_filter(tool, arguments) {
        return Decision::Reject(reason);
    }
    if tool == "patch_file" {
        if let Some(reason) = wipe_check(arguments).await {
            return Decision::Reject(reason);
        }
    }
    if mode.allows(tool) {
        Decision::Allow
    } else if mode == PermissionMode::Auto {
        Decision::AskApprover
    } else {
        Decision::AskUser
    }
}

/// Pattern-based veto over `exec` commands and whole-file `patch_file` wipes.
/// Wildcard heuristics, deliberately biased: when in doubt, reject.
fn destructive_filter(tool: &str, arguments: &Value) -> Option<String> {
    match tool {
        "exec" => {
            let cmd = arguments.get("cmd")?.as_str()?;
            destructive_exec(cmd)
        }
        // patch_file wipe detection lives in `wipe_check`, which needs the
        // file size; empty replacements alone are a legitimate small deletion.
        _ => None,
    }
}

/// Rejects a `patch_file` whose search spans almost the entire file with an
/// empty replacement: that is a whole-file delete through the edit tool.
async fn wipe_check(arguments: &Value) -> Option<String> {
    let path = arguments.get("path")?.as_str()?;
    // Collect every (search, replace) pair the call carries: the new
    // `patches` array, or the legacy single search/replace fields.
    let mut pairs: Vec<(&str, &str)> = Vec::new();
    if let Some(patches) = arguments.get("patches").and_then(Value::as_array) {
        for patch in patches {
            if let (Some(search), Some(replace)) = (
                patch.get("search").and_then(Value::as_str),
                patch.get("replace").and_then(Value::as_str),
            ) {
                pairs.push((search, replace));
            }
        }
    } else if let (Some(search), Some(replace)) = (
        arguments.get("search").and_then(Value::as_str),
        arguments.get("replace").and_then(Value::as_str),
    ) {
        pairs.push((search, replace));
    }
    if pairs.is_empty() {
        return None;
    }
    let content = match fs::read_to_string(path).await {
        Ok(content) => content,
        Err(_) => return None, // the tool itself reports the read failure
    };
    let total = content.trim().len();
    // Net deletion summing to nearly the whole file is a wipe split across
    // patches; the single-patch case is the special case of 1. Count every
    // patch's net removal (`search` minus a non-whitespace replacement), not
    // just empty replacements: replacing nearly the whole file with "x" is
    // the same wipe as replacing it with "", and must not slip past the veto
    // merely because the replacement is non-empty. A replacement carrying
    // substantial new content offsets the deletion, so a genuine rewrite
    // whose result keeps most of the file's bulk is still allowed.
    let removed = pairs
        .iter()
        .map(|(search, replace)| {
            let replacement_len = if replace.trim().is_empty() {
                0
            } else {
                replace.len()
            };
            search.len().saturating_sub(replacement_len)
        })
        .sum::<usize>();
    if total > 0 && (removed as f64) >= total as f64 * 0.9 {
        return Some(format!(
            "refused: patch would delete nearly all of {path} ({total} chars); \
             rewrite the file with targeted patches instead"
        ));
    }
    None
}

fn destructive_exec(cmd: &str) -> Option<String> {
    // Lowercased, whitespace-collapsed so pattern checks survive quoting
    // variations and mixed case.
    let cmd = normalize(cmd);
    let tokens: Vec<&str> = cmd.split(' ').filter(|t| !t.is_empty()).collect();

    // Formatting or wiping block devices / drives.
    for marker in ["mkfs", "diskpart", "wipefs", "fdisk", "sfdisk", "parted"] {
        if tokens.iter().any(|token| token.contains(marker)) {
            return Some(format!("refused: `{marker}` destroys disks or partitions"));
        }
    }
    for letter in b'a'..=b'z' {
        if cmd.contains(&format!("format {}:", letter as char)) {
            return Some(format!("refused: `format {}:` destroys a drive", letter as char));
        }
    }
    if tokens.iter().any(|t| *t == "dd") && (cmd.contains(" of=/dev/") || cmd.contains("of=\\\\.\\")) {
        return Some("refused: `dd` to a device destroys its contents".into());
    }

    // Recursive delete of roots: filesystem root, home, current/parent
    // directory (the workspace), or globbing everything.
    if recursive_delete(&tokens) {
        return Some("refused: recursive delete of a root or the whole workspace".into());
    }
    if find_delete(&tokens) {
        return Some("refused: `find` deleting a root or the whole workspace".into());
    }
    // Windows drive-wide deletes: `del /s /q c:\`, `rd /s /q d:\`.
    if recursive_windows_delete(&tokens) {
        return Some("refused: recursive delete of a whole drive".into());
    }

    // Force-rewriting history or the working tree.
    if tokens.iter().any(|t| *t == "git") && tokens.contains(&"push")
        && (cmd.contains("--force") || cmd.contains("--force-with-lease") || tokens.contains(&"-f"))
    {
        return Some("refused: `git push --force` rewrites shared history".into());
    }
    if tokens.iter().any(|t| *t == "git") && cmd.contains("reset") && cmd.contains("--hard") {
        return Some("refused: `git reset --hard` discards uncommitted work".into());
    }

    None
}

/// True when an `rm`/`rmdir`-style recursive delete targets `/`, `~`, `.`,
/// `..`, `*`, `$HOME` or their globs. Quotes are stripped first so shell
/// quoting (`rm -rf '/'`, `bash -c 'rm -rf /'`) cannot hide the target, and
/// combined short flags such as `-rfv` still count as recursive.
fn recursive_delete(tokens: &[&str]) -> bool {
    let is_delete = tokens
        .iter()
        .any(|token| matches!(strip_quotes(token), "rm" | "rmdir"));
    if !is_delete {
        return false;
    }
    let is_recursive = tokens.iter().any(|token| {
        let token = strip_quotes(token);
        token == "--recursive"
            || (token.starts_with('-')
                && !token.starts_with("--")
                && token[1..].chars().any(|flag| flag == 'r' || flag == 'R'))
    });
    if !is_recursive {
        return false;
    }
    tokens.iter().any(|token| is_root_target(token))
}

/// `find <root> -delete` (or `find <root> -exec rm ...`) is another way to
/// wipe a workspace, so the same root-target veto applies.
fn find_delete(tokens: &[&str]) -> bool {
    let has_find = tokens
        .iter()
        .any(|token| strip_quotes(token) == "find");
    let has_action = tokens.iter().any(|token| {
        matches!(
            strip_quotes(token),
            "-delete" | "-exec" | "-execdir" | "-ok" | "-okdir"
        )
    });
    has_find && has_action && tokens.iter().any(|token| is_root_target(token))
}

fn strip_quotes(token: &str) -> &str {
    token.trim_matches(|character| character == '\'' || character == '"')
}

fn is_root_target(token: &str) -> bool {
    matches!(
        strip_quotes(token),
        "/" | "~"
            | "~/"
            | "."
            | ".."
            | "../.."
            | "./"
            | "../"
            | "*"
            | "/*"
            | "./*"
            | "../*"
            | "~/*"
            | "$HOME"
            | "${HOME}"
            | "$HOME/*"
            | "${HOME}/*"
    )
}

/// True when a Windows `del`/`rd`/`rmdir` with `/s` targets a drive root
/// such as `c:\` or `c:/`.
fn recursive_windows_delete(tokens: &[&str]) -> bool {
    let has_scope = tokens.iter().any(|t| {
        matches!(*t, "del" | "rd" | "rmdir" | "erase")
    }) && tokens.iter().any(|t| matches!(*t, "/s" | "/s/q" | "/q/s"));
    if !has_scope {
        return false;
    }
    tokens.iter().any(|token| {
        let bytes = token.as_bytes();
        bytes.len() >= 2
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && (bytes.len() == 2 || bytes[2] == b'\\' || bytes[2] == b'/')
    })
}

fn normalize(cmd: &str) -> String {
    cmd.to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn exec(cmd: &str) -> Value {
        json!({ "cmd": cmd })
    }

    #[tokio::test]
    async fn read_only_tools_are_always_allowed() {
        for mode in PermissionMode::ALL {
            assert_eq!(
                decide(mode, "read_lines", &json!({ "path": "a", "start": 1, "end": 2 })).await,
                Decision::Allow
            );
        }
    }

    #[tokio::test]
    async fn ask_mode_questions_everything() {
        assert_eq!(
            decide(PermissionMode::Ask, "patch_file", &json!({"replace":"y"})).await,
            Decision::AskUser
        );
        assert_eq!(
            decide(PermissionMode::Ask, "exec", &exec("echo hi")).await,
            Decision::AskUser
        );
    }

    #[tokio::test]
    async fn accept_edits_auto_allows_edits_but_not_commands() {
        assert_eq!(
            decide(
                PermissionMode::AcceptEdits,
                "patch_file",
                &json!({"replace":"y"})
            )
            .await,
            Decision::Allow
        );
        assert_eq!(
            decide(PermissionMode::AcceptEdits, "exec", &exec("echo hi")).await,
            Decision::AskUser
        );
    }

    #[tokio::test]
    async fn yolo_allows_plain_commands() {
        assert_eq!(
            decide(PermissionMode::Yolo, "exec", &exec("cargo test")).await,
            Decision::Allow
        );
        assert_eq!(
            decide(
                PermissionMode::Yolo,
                "patch_file",
                &json!({"path":"a.rs","search":"1","replace":"2"})
            )
            .await,
            Decision::Allow
        );
    }

    #[tokio::test]
    async fn yolo_still_rejects_destructive_commands() {
        let cases = [
            "rm -rf /",
            "rm -fr /",
            "rm -rf ~",
            "rm -rf .",
            "rm -rf ..",
            "rm -rf *",
            "sudo rm -rf /",
            "del /s /q c:\\",
            "rd /s /q d:/",
            "format c:",
            "mkfs.ext4 /dev/sda1",
            "dd if=/dev/zero of=/dev/sda",
            "git push --force origin main",
            "git push -f",
            "git reset --hard HEAD~1",
        ];
        for cmd in cases {
            assert!(
                matches!(
                    decide(PermissionMode::Yolo, "exec", &exec(cmd)).await,
                    Decision::Reject(_)
                ),
                "expected rejection: {cmd}"
            );
        }
    }

    #[tokio::test]
    async fn destructive_filter_runs_in_ask_mode_too() {
        assert!(matches!(
            decide(PermissionMode::Ask, "exec", &exec("rm -rf /")).await,
            Decision::Reject(_)
        ));
    }

    #[tokio::test]
    async fn scoped_deletes_are_not_rejected() {
        // Workspace-scoped or specific-path deletes go through the normal
        // approval flow instead of the veto.
        assert_eq!(
            decide(PermissionMode::Yolo, "exec", &exec("rm -rf build")).await,
            Decision::Allow
        );
        assert_eq!(
            decide(PermissionMode::Yolo, "exec", &exec("rm -rf /tmp/gonka-code-scratch")).await,
            Decision::Allow
        );
        assert_eq!(
            decide(PermissionMode::Ask, "exec", &exec("del /q a.txt")).await,
            Decision::AskUser
        );
    }

    #[tokio::test]
    async fn whole_file_wipe_is_rejected() {
        let dir = std::env::temp_dir().join("gonka-code-perms-test");
        fs::create_dir_all(&dir).await.unwrap();
        let body = "x\n".repeat(300);
        fs::write(dir.join("big.txt"), &body).await.unwrap();

        // A search covering nearly the whole file with an empty replacement.
        let arguments = json!({
            "path": dir.join("big.txt"),
            "search": body.trim_end(),
            "replace": ""
        });
        assert!(matches!(
            decide(PermissionMode::Yolo, "patch_file", &arguments).await,
            Decision::Reject(_)
        ));

        // A normal small edit passes.
        let small = json!({"path": dir.join("big.txt"), "search": "x", "replace": "y"});
        assert_eq!(
            decide(PermissionMode::Yolo, "patch_file", &small).await,
            Decision::Allow
        );

        // A tiny non-empty replacement does not smuggle a whole-file wipe
        // past the veto: the *net* deletion is still nearly everything.
        let tiny_replacement = json!({
            "path": dir.join("big.txt"),
            "search": body.trim_end(),
            "replace": "x"
        });
        assert!(matches!(
            decide(PermissionMode::Yolo, "patch_file", &tiny_replacement).await,
            Decision::Reject(_)
        ));
        let split_tiny = json!({
            "path": dir.join("big.txt"),
            "patches": [
                { "search": "x\n".repeat(150), "replace": "x" },
                { "search": "x\n".repeat(149) + "x", "replace": "" }
            ]
        });
        assert!(matches!(
            decide(PermissionMode::Yolo, "patch_file", &split_tiny).await,
            Decision::Reject(_)
        ));

        // Replacing the whole file with substantial new content keeps the
        // file's bulk, so it is a rewrite rather than a wipe and passes.
        let rewrite = json!({
            "path": dir.join("big.txt"),
            "search": body.trim_end(),
            "replace": "y\n".repeat(290)
        });
        assert_eq!(
            decide(PermissionMode::Yolo, "patch_file", &rewrite).await,
            Decision::Allow
        );
        fs::remove_dir_all(&dir).await.unwrap();
    }

    #[tokio::test]
    async fn plan_mode_rejects_writes_but_allows_reads() {
        for tool in ["patch_file", "create_file", "exec"] {
            assert!(matches!(
                decide(PermissionMode::Plan, tool, &json!({})).await,
                Decision::Reject(_)
            ));
        }
        assert_eq!(
            decide(PermissionMode::Plan, "read", &json!({})).await,
            Decision::Allow
        );
        assert_eq!(
            decide(PermissionMode::Plan, "todo", &json!({})).await,
            Decision::Allow
        );
    }

    #[tokio::test]
    async fn mode_parsing_round_trips() {
        assert_eq!(PermissionMode::parse("yolo").unwrap(), PermissionMode::Yolo);
        assert_eq!(
            PermissionMode::parse("accept-edits").unwrap(),
            PermissionMode::AcceptEdits
        );
        assert_eq!(PermissionMode::parse("ask").unwrap(), PermissionMode::Ask);
        assert_eq!(PermissionMode::parse("plan").unwrap(), PermissionMode::Plan);
        assert_eq!(PermissionMode::parse("auto").unwrap(), PermissionMode::Auto);
        assert!(PermissionMode::parse("bogus").is_err());
    }

    #[test]
    fn cycling_covers_all_modes() {
        let mut mode = PermissionMode::Ask;
        for _ in 0..PermissionMode::ALL.len() {
            mode = mode.next();
        }
        assert_eq!(mode, PermissionMode::Ask);
    }
}
