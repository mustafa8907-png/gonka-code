//! Universal per-user data locations.
//!
//! Everything persistent lives in one global tree instead of a per-workspace
//! `.gonka-code/` directory: `$GONKA_HOME` wins, then `$XDG_DATA_HOME/gonka-code`,
//! then `~/.local/share/gonka-code`. Sessions are grouped per workspace by a
//! stable hash of the canonical workspace path, and `provider.json` (model
//! settings) is shared across workspaces.

use std::{
    fs::File,
    io,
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
    // Hash the raw OS bytes on Unix: `to_string_lossy` would collapse
    // distinct non-UTF-8 paths (every invalid sequence becomes U+FFFD) into
    // one directory, merging two workspaces' sessions/checkpoints. For
    // ordinary UTF-8 paths the OS bytes are exactly the lossy string's
    // bytes, so existing (legacy standard) directories keep their names.
    #[cfg(unix)]
    let bytes = {
        use std::os::unix::ffi::OsStrExt;
        canonical.as_os_str().as_bytes().to_vec()
    };
    #[cfg(not(unix))]
    let bytes = canonical.to_string_lossy().as_bytes().to_vec();
    format!("{:016x}", fnv1a(&bytes))
}

#[cfg(unix)]
extern "C" {
    fn flock(fd: std::os::raw::c_int, operation: std::os::raw::c_int) -> std::os::raw::c_int;
}

#[cfg(unix)]
const LOCK_EX: std::os::raw::c_int = 2;
#[cfg(unix)]
const LOCK_UN: std::os::raw::c_int = 8;

#[cfg(windows)]
#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    event: *mut std::ffi::c_void,
}

#[cfg(windows)]
extern "system" {
    fn LockFileEx(
        handle: *mut std::ffi::c_void,
        flags: u32,
        reserved: u32,
        lock_low: u32,
        lock_high: u32,
        overlapped: *mut Overlapped,
    ) -> i32;
    fn UnlockFileEx(
        handle: *mut std::ffi::c_void,
        reserved: u32,
        lock_low: u32,
        lock_high: u32,
        overlapped: *mut Overlapped,
    ) -> i32;
    fn GetLastError() -> u32;
}

#[cfg(windows)]
const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;

/// Advisory exclusive lock on an already-open file (Unix `flock`, Windows
/// `LockFileEx` on a token byte, the usual whole-file flock emulation).
///
/// Used to serialize session appends and checkpoint snapshot/undo across
/// processes, where the in-process mutexes cannot help. The lock is released
/// when the file is closed (including on process crash), so a dead holder
/// never leaves a stale lock behind. It is real locking on both supported
/// platforms (Unix and Windows), not a silent no-op; only an exotic
/// platform with neither would fall back to the in-process lock alone.
pub(crate) fn lock_file_exclusive(file: &File) -> io::Result<()> {
    lock_file(file, true).map(|_| ())
}

/// Tries to acquire an exclusive lock without waiting. Keep the file open
/// for the whole operation, and leave its directory entry in place so every
/// process locks the same file. The lock is released when the file closes.
pub fn try_lock_file_exclusive(file: &File) -> io::Result<bool> {
    lock_file(file, false)
}

fn lock_file(file: &File, blocking: bool) -> io::Result<bool> {
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        const LOCK_NB: std::os::raw::c_int = 4;
        let flags = if blocking { LOCK_EX } else { LOCK_EX | LOCK_NB };
        if unsafe { flock(file.as_raw_fd(), flags) } != 0 {
            let error = io::Error::last_os_error();
            if !blocking && error.kind() == io::ErrorKind::WouldBlock {
                return Ok(false);
            }
            return Err(error);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x0000_0001;
        const ERROR_LOCK_VIOLATION: u32 = 33;
        let flags = if blocking {
            LOCKFILE_EXCLUSIVE_LOCK
        } else {
            LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY
        };
        let mut overlapped = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            event: std::ptr::null_mut(),
        };
        let locked = unsafe {
            LockFileEx(
                file.as_raw_handle() as *mut std::ffi::c_void,
                flags,
                0,
                // One token byte at offset 0 is the whole-file lock in
                // Windows flock emulations; any cooperating opener
                // conflicts on it regardless of file size or EOF.
                1,
                0,
                &mut overlapped,
            )
        };
        if locked == 0 {
            let code = unsafe { GetLastError() };
            if !blocking && code == ERROR_LOCK_VIOLATION {
                return Ok(false);
            }
            return Err(io::Error::from_raw_os_error(code as i32));
        }
    }
    #[cfg(not(any(unix, windows)))]
    let _ = (file, blocking);
    Ok(true)
}

/// Releases a lock taken by [`lock_file_exclusive`] (closing the file would
/// release it too; this just makes the critical section explicit).
pub(crate) fn unlock_file(file: &File) {
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let _ = unsafe { flock(file.as_raw_fd(), LOCK_UN) };
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        let mut overlapped = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            event: std::ptr::null_mut(),
        };
        let _ = unsafe {
            UnlockFileEx(
                file.as_raw_handle() as *mut std::ffi::c_void,
                0,
                1,
                0,
                &mut overlapped,
            )
        };
    }
    #[cfg(not(any(unix, windows)))]
    let _ = file;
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

    #[cfg(unix)]
    #[test]
    fn workspace_hash_distinguishes_non_utf8_paths() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let first = PathBuf::from(OsString::from_vec(vec![b'/', 0xff, b'a']));
        let second = PathBuf::from(OsString::from_vec(vec![b'/', 0xfe, b'a']));
        // Both lossy-convert to "/�a"; the hashes must still differ.
        assert_eq!(first.to_string_lossy(), second.to_string_lossy());
        assert_ne!(workspace_hash(&first), workspace_hash(&second));
        assert_eq!(workspace_hash(&first), workspace_hash(&first));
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
