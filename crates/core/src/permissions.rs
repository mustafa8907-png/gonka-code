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
    /// File edits run unasked; commands still need an approval.
    AcceptEdits,
    /// A connected approver agent decides from the conversation history.
    /// Until that agent exists this behaves like [`PermissionMode::Ask`].
    Auto,
    /// Everything runs unasked, except what the destructive filter rejects.
    Yolo,
}

impl PermissionMode {
    pub const ALL: [Self; 4] = [
        Self::Ask,
        Self::AcceptEdits,
        Self::Auto,
        Self::Yolo,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Ask => "Ask",
            Self::AcceptEdits => "Accept Edits",
            Self::Auto => "Auto",
            Self::Yolo => "YOLO",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Ask => Self::AcceptEdits,
            Self::AcceptEdits => Self::Auto,
            Self::Auto => Self::Yolo,
            Self::Yolo => Self::Ask,
        }
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim().to_ascii_lowercase().as_str() {
            "ask" | "default" | "always-ask" => Ok(Self::Ask),
            "accept-edits" | "acceptedits" => Ok(Self::AcceptEdits),
            "auto" => Ok(Self::Auto),
            "yolo" => Ok(Self::Yolo),
            other => Err(format!(
                "unknown mode: {other} (expected ask, accept-edits, auto or yolo)"
            )),
        }
    }

    /// Whether a tool call may be answered without the user, ignoring the
    /// destructive filter (which [`decide`] applies on top of this).
    pub fn allows(self, tool: &str) -> bool {
        match self {
            Self::Yolo => tool == "patch_file" || tool == "create_file" || tool == "exec",
            Self::AcceptEdits => tool == "patch_file" || tool == "create_file",
            Self::Ask | Self::Auto => false,
        }
    }
}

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
    if tool != "patch_file" && tool != "create_file" && tool != "exec" {
        return Decision::Allow;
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
    if pairs.is_empty() || pairs.iter().any(|(_, replace)| !replace.trim().is_empty()) {
        return None;
    }
    let content = match fs::read_to_string(path).await {
        Ok(content) => content,
        Err(_) => return None, // the tool itself reports the read failure
    };
    let total = content.trim().len();
    // All-empty replacements summing to nearly the whole file is a wipe
    // split across patches; the single-patch case is the special case of 1.
    let removed = pairs.iter().map(|(search, _)| search.len()).sum::<usize>();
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
/// `..`, `*` or `~/*`-style roots.
fn recursive_delete(tokens: &[&str]) -> bool {
    let is_recursive = tokens.iter().any(|token| {
        matches!(*token, "-rf" | "-fr" | "-r" | "--recursive")
    }) && tokens.iter().any(|t| *t == "rm" || *t == "rmdir");
    if !is_recursive {
        return false;
    }
    tokens.iter().any(|token| {
        matches!(
            *token,
            "/" | "~" | "." | ".." | "*" | "/*" | "~/*" | "./" | "../" | "../.."
        ) || (token.starts_with("~/") && token.ends_with("/*"))
    })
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
        fs::remove_dir_all(&dir).await.unwrap();
    }

    #[tokio::test]
    async fn mode_parsing_round_trips() {
        assert_eq!(PermissionMode::parse("yolo").unwrap(), PermissionMode::Yolo);
        assert_eq!(
            PermissionMode::parse("accept-edits").unwrap(),
            PermissionMode::AcceptEdits
        );
        assert_eq!(PermissionMode::parse("ask").unwrap(), PermissionMode::Ask);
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
