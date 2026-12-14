//! Universal per-user data locations.
//!
//! Everything persistent lives in one global tree instead of a per-workspace
//! `.gonka-code/` directory: `$GONKA_HOME` wins, then `$XDG_DATA_HOME/gonka-code`,
//! then `~/.local/share/gonka-code`. Sessions are grouped per workspace by a
//! stable hash of the canonical workspace path, and `provider.json` (model
//! settings) is shared across workspaces.

use std::{
    path::{Path, PathBuf},
};

/// Root of the global data tree (`provider.json`, `sessions/…`).
pub fn data_dir() -> PathBuf {
    if let Ok(home) = std::env::var("GONKA_HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("gonka-code");
        }
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".local/share/gonka-code")
}

/// FNV-1a: tiny, stable across releases, no dependencies.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Stable short directory name for a workspace inside `sessions/`.
pub fn workspace_hash(workspace: &Path) -> String {
    let canonical = workspace.canonicalize().unwrap_or_else(|_| workspace.to_path_buf());
    format!("{:016x}", fnv1a(canonical.to_string_lossy().as_bytes()))
}

/// `<data>/sessions/<workspace-hash>` — where this workspace's sessions live now.
pub fn workspace_sessions_dir(workspace: &Path) -> PathBuf {
    data_dir().join("sessions").join(workspace_hash(workspace))
}

/// `<data>/checkpoints/<workspace-hash>` — undo snapshots for this workspace.
pub fn workspace_checkpoints_dir(workspace: &Path) -> PathBuf {
    data_dir().join("checkpoints").join(workspace_hash(workspace))
}

/// Legacy per-workspace session directory, still readable for old sessions.
pub fn legacy_sessions_dir(workspace: &Path) -> PathBuf {
    workspace.join(".gonka-code").join("sessions")
}

/// Global `provider.json` path (model/provider settings).
pub fn provider_path() -> PathBuf {
    data_dir().join("provider.json")
}

/// Legacy per-workspace `provider.json` path, used for one-time migration.
pub fn legacy_provider_path(workspace: &Path) -> PathBuf {
    workspace.join(".gonka-code").join("provider.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_hash_is_stable_and_path_scoped() {
        let base = std::env::temp_dir();
        let first = workspace_hash(&base);
        assert_eq!(first, workspace_hash(&base));
        assert_eq!(first.len(), 16);
        assert_ne!(first, workspace_hash(&base.join("sub")));
    }

    #[test]
    fn gonka_code_home_overrides_everything() {
        // SAFETY: tests run single-threaded per process variable; restore after.
        let previous = std::env::var("GONKA_HOME").ok();
        std::env::set_var("GONKA_HOME", "/tmp/gonka-code-home-test");
        assert_eq!(data_dir(), PathBuf::from("/tmp/gonka-code-home-test"));
        match previous {
            Some(value) => std::env::set_var("GONKA_HOME", value),
            None => std::env::remove_var("GONKA_HOME"),
        }
    }
}
