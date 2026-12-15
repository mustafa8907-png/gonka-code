use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::Duration,
};

use reqwest::Client;
use semver::Version;
use serde::Deserialize;

const PACKAGE: &str = "@gonkacode/gonka-code";
const NPM_LATEST_API: &str = "https://registry.npmjs.org/@gonkacode/gonka-code/latest";
const BINARIES: [&str; 4] = ["gonka", "gonkacode", "gonkac", "gonka-cli"];

#[derive(Debug, Clone)]
pub struct UpdateInfo {
    pub current: Version,
    pub latest: Version,
}

impl UpdateInfo {
    pub fn available(&self) -> bool {
        self.latest > self.current
    }
}

#[derive(Debug, Deserialize)]
struct NpmLatestResponse {
    version: String,
}

fn http_client(timeout: Duration) -> Result<Client, String> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    Client::builder()
        .timeout(timeout)
        .user_agent(format!("{PACKAGE}/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|error| error.to_string())
}

pub async fn check() -> Result<UpdateInfo, String> {
    let current = Version::parse(env!("CARGO_PKG_VERSION")).map_err(|error| error.to_string())?;
    let client = http_client(Duration::from_secs(12))?;
    let response = client
        .get(NPM_LATEST_API)
        .send()
        .await
        .map_err(|error| format!("update check failed: {error}"))?
        .error_for_status()
        .map_err(|error| format!("update check failed: {error}"))?;
    let body: NpmLatestResponse = response.json().await.map_err(|error| error.to_string())?;
    let latest = Version::parse(&body.version).map_err(|error| error.to_string())?;
    Ok(UpdateInfo { current, latest })
}

/// The npm platform package that ships binaries for one `(os, arch)` pair,
/// matching the optional dependencies of the `@gonkacode/gonka-code` package.
fn platform_package_for(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("linux", "x86_64") => Some("gonka-code-linux-x64-gnu"),
        ("windows", "x86_64") => Some("gonka-code-win32-x64-msvc"),
        ("macos", "aarch64") => Some("gonka-code-darwin-arm64"),
        _ => None,
    }
}

fn platform_package() -> Result<&'static str, String> {
    platform_package_for(env::consts::OS, env::consts::ARCH).ok_or_else(|| {
        format!(
            "unsupported platform {}-{}: no npm package for this target \
             (supported: linux-x64, windows-x64, macos-arm64)",
            env::consts::OS,
            env::consts::ARCH
        )
    })
}

fn tarball_url(platform_pkg: &str, version: &Version) -> String {
    format!("https://registry.npmjs.org/@gonkacode/{platform_pkg}/-/{platform_pkg}-{version}.tgz")
}

/// Downloads the platform package tarball for `latest` from the npm registry,
/// extracts it, and stages its binaries under `<root>/bin` so [`apply`] can
/// swap them into place once this process exits. Returns the staging root.
pub async fn install(latest: &Version) -> Result<PathBuf, String> {
    let platform_pkg = platform_package()?;
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let root = env::temp_dir().join(format!("gonka-code-update-{}-{unique}", std::process::id()));
    fs::create_dir_all(&root).map_err(|error| error.to_string())?;

    let fail = |root: &Path, message: String| -> String {
        let _ = fs::remove_dir_all(root);
        message
    };

    let client = http_client(Duration::from_secs(120)).map_err(|error| fail(&root, error))?;
    let url = tarball_url(platform_pkg, latest);
    let response = client
        .get(&url)
        .send()
        .await
        .map_err(|error| fail(&root, format!("update download failed: {error}")))?;
    let bytes = response
        .error_for_status()
        .map_err(|error| fail(&root, format!("update download failed: {error}")))?
        .bytes()
        .await
        .map_err(|error| fail(&root, format!("update download failed: {error}")))?;
    let archive = root.join("package.tgz");
    fs::write(&archive, &bytes).map_err(|error| fail(&root, error.to_string()))?;

    let archive_arg = archive.to_string_lossy().into_owned();
    let root_arg = root.to_string_lossy().into_owned();
    let output = tokio::process::Command::new("tar")
        .args(["-xzf", archive_arg.as_str(), "-C", root_arg.as_str()])
        .stdin(Stdio::null())
        .output()
        .await
        .map_err(|error| fail(&root, format!("could not extract update package: {error}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim().lines().last().unwrap_or("unknown tar error");
        return Err(fail(&root, format!("update install failed: {detail}")));
    }

    let source_bin = root.join("package").join("bin");
    let bin_dir = root.join("bin");
    fs::create_dir_all(&bin_dir).map_err(|error| fail(&root, error.to_string()))?;
    for name in BINARIES {
        let source = source_bin.join(executable(name));
        if !source.is_file() {
            return Err(fail(
                &root,
                format!("npm package {platform_pkg} does not contain {}", executable(name)),
            ));
        }
        let destination = bin_dir.join(executable(name));
        fs::copy(&source, &destination).map_err(|error| fail(&root, error.to_string()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&destination, fs::Permissions::from_mode(0o755))
                .map_err(|error| fail(&root, error.to_string()))?;
        }
    }
    Ok(root)
}

pub fn schedule_apply(root: &Path) -> Result<(), String> {
    let current = env::current_exe().map_err(|error| error.to_string())?;
    let pid = std::process::id();
    let executable = env::current_exe().map_err(|error| error.to_string())?;
    let mut command = Command::new(executable);
    command
        .arg("--apply-update")
        .arg(root)
        .arg(pid.to_string())
        .arg(&current)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0000_0008 | 0x0000_0200);
    }
    command.spawn().map_err(|error| error.to_string())?;
    Ok(())
}

pub fn maybe_apply_from_args() -> bool {
    let args: Vec<_> = env::args_os().collect();
    if args.len() != 5 || args[1] != "--apply-update" {
        sweep_stale_backups();
        return false;
    }
    let root = PathBuf::from(&args[2]);
    let Some(pid) = args[3].to_str().and_then(|value| value.parse::<u32>().ok()) else {
        return true;
    };
    let current = PathBuf::from(&args[4]);
    if let Err(error) = apply(&root, pid, &current) {
        eprintln!("gonka-code update could not be applied: {error}");
        std::process::exit(1);
    }
    true
}

fn apply(root: &Path, pid: u32, current: &Path) -> Result<(), String> {
    wait_for_exit(pid)?;
    let directory = current
        .parent()
        .ok_or_else(|| "cannot locate the installed binary directory".to_string())?;
    let replacements: Vec<(PathBuf, PathBuf)> = ["gonka", "gonkacode", "gonkac", "gonka-cli"]
        .into_iter()
        .filter_map(|name| {
            let source = root.join("bin").join(executable(name));
            source
                .is_file()
                .then(|| (source, directory.join(executable(name))))
        })
        .collect();
    if replacements.is_empty() {
        return Err("update package contains no binaries to install".to_string());
    }
    // Serialize concurrent updaters: interleaved swaps/rollbacks from two
    // helpers could otherwise leave a mix of versions behind.
    let _lock = lock_update(directory)?;
    apply_replacements(&replacements, &transaction_id())?;
    // The replacements are committed at this point, so a failure to clean
    // up the staging root must not be reported as an update failure.
    let _ = fs::remove_dir_all(root);
    Ok(())
}

/// Prevents simultaneous updates. The OS releases the lock on process exit.
fn lock_update(directory: &Path) -> Result<fs::File, String> {
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join(".gonka-code-update.lock"))
        .map_err(|error| format!("could not open update lock in {}: {error}", directory.display()))?;
    let deadline = std::time::Instant::now() + Duration::from_secs(120);
    loop {
        let locked = gonka_core::paths::try_lock_file_exclusive(&file)
            .map_err(|error| format!("could not lock update in {}: {error}", directory.display()))?;
        if locked {
            return Ok(file);
        }
        if std::time::Instant::now() >= deadline {
            return Err("another gonka-code update is already in progress".to_string());
        }
        thread::sleep(Duration::from_millis(250));
    }
}

/// Unique suffix for one update transaction's backups (pid + clock), so a
/// backup left by an earlier crashed update is never overwritten or deleted
/// before the new transaction has safely completed.
fn transaction_id() -> String {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!("{}-{unique}", std::process::id())
}

/// Transaction-unique staging path: an active or crashed transaction's
/// staged file is never shared with (or deleted by) another transaction.
fn staged_path(target: &Path, transaction: &str) -> Result<PathBuf, String> {
    let name = target
        .file_name()
        .ok_or_else(|| "cannot locate the installed binary".to_string())?
        .to_string_lossy()
        .into_owned();
    Ok(target.with_file_name(format!("{name}.gonka-code-new-{transaction}")))
}

fn backup_path(target: &Path, transaction: &str) -> Result<PathBuf, String> {
    let name = target
        .file_name()
        .ok_or_else(|| "cannot locate the installed binary".to_string())?
        .to_string_lossy()
        .into_owned();
    Ok(target.with_file_name(format!("{name}.gonka-code-old-{transaction}")))
}

/// Transactionally installs every `(source, target)` pair, or none of them.
///
/// This helper process runs from one of the targets itself, and both Unix
/// ("text file busy") and Windows ("access denied") refuse to open a running
/// executable for writing, so a direct `fs::copy` onto the live binary always
/// fails. Instead every source is first staged next to its target; only then
/// is each target renamed to a transaction-unique `.gonka-code-old-*` backup
/// (pre-existing backups are preserved, never removed or overwritten) and the
/// staged file renamed into place — renames stay legal while the old image is
/// still loaded.
///
/// Backups are kept until *all* aliases are installed. If any step fails —
/// including a late alias after earlier ones already swapped — every target
/// swapped so far is rolled back from its backup (newly created aliases are
/// removed), the failed target is restored from its own backup when it had
/// already been moved aside, and staged leftovers are cleaned up. The caller
/// therefore never observes a missing executable or a mix of old and new
/// versions when rollback is possible.
fn apply_replacements(replacements: &[(PathBuf, PathBuf)], transaction: &str) -> Result<(), String> {
    // Phase 1: stage every new binary beside its target. Nothing installed
    // has been touched yet, so a failure here leaves the old version intact.
    let mut staged: Vec<PathBuf> = Vec::with_capacity(replacements.len());
    for (source, target) in replacements {
        let stage = staged_path(target, transaction)?;
        let _ = fs::remove_file(&stage);
        match fs::copy(source, &stage) {
            Ok(_) => staged.push(stage),
            Err(error) => {
                let _ = fs::remove_file(&stage);
                for path in &staged {
                    let _ = fs::remove_file(path);
                }
                return Err(format!(
                    "could not stage update {}: {error}",
                    source.display()
                ));
            }
        }
    }

    // Phase 2: swap each alias, preserving its backup for rollback.
    struct Swapped {
        target: PathBuf,
        backup: Option<PathBuf>,
    }
    let mut swapped: Vec<Swapped> = Vec::with_capacity(replacements.len());
    for (index, (_, target)) in replacements.iter().enumerate() {
        let backup = backup_path(target, transaction)?;
        let had_target = fs::symlink_metadata(target).is_ok();
        let step = (|| -> Result<(), String> {
            if had_target {
                fs::rename(target, &backup)
                    .map_err(|error| format!("could not back up {}: {error}", target.display()))?;
            }
            fs::rename(&staged[index], target).map_err(|error| {
                format!("could not install {}: {error}", target.display())
            })?;
            Ok(())
        })();
        if let Err(error) = step {
            // Restore the failed target itself if it was already moved aside
            // but its replacement never landed (no missing executable).
            if backup.exists() && fs::symlink_metadata(target).is_err() {
                if fs::rename(&backup, target).is_ok() {
                    let _ = fs::remove_file(&backup);
                }
            }
            // Roll every previously swapped alias back to its backup, in
            // reverse order, so no mixed versions survive the failure.
            for done in swapped.iter().rev() {
                match &done.backup {
                    Some(backup) => {
                        let _ = fs::remove_file(&done.target);
                        if fs::rename(backup, &done.target).is_err() {
                            // Fall back to a copy so the old binary is back
                            // in place even if the rename was refused.
                            if fs::copy(backup, &done.target).is_ok() {
                                let _ = fs::remove_file(backup);
                            }
                        }
                    }
                    None => {
                        let _ = fs::remove_file(&done.target);
                    }
                }
            }
            for path in &staged {
                let _ = fs::remove_file(path);
            }
            return Err(error);
        }
        swapped.push(Swapped {
            target: target.clone(),
            backup: had_target.then_some(backup),
        });
    }

    // Every alias installed: the backups are no longer needed and are
    // removed best-effort. The backup of the binary this helper runs from
    // cannot be removed on Windows until the helper exits; that one file is
    // retained beside the binary as a recovery backup (transaction backups
    // are deliberately not swept — see `sweep_stale_backups`).
    for done in &swapped {
        if let Some(backup) = &done.backup {
            let _ = fs::remove_file(backup);
        }
    }
    Ok(())
}

/// Installs `source` over `target` as a single-file transaction (see
/// [`apply_replacements`]): a pre-existing `.gonka-code-old` backup beside
/// the target is preserved, and on failure the old binary is restored.
/// Test-only: production updates go through `apply`/`apply_replacements`.
#[cfg(test)]
fn replace_binary(source: &Path, target: &Path) -> Result<(), String> {
    apply_replacements(
        &[(source.to_path_buf(), target.to_path_buf())],
        &transaction_id(),
    )
}

fn wait_for_exit(pid: u32) -> Result<(), String> {
    // Bounded wait: a recycled PID would otherwise keep the detached helper
    // alive forever, and the swap is rename-based so an early start is safe.
    let deadline = std::time::Instant::now() + Duration::from_secs(120);
    loop {
        if !process_alive(pid) || std::time::Instant::now() >= deadline {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(250));
    }
}

fn process_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        Command::new("kill")
            .arg("-0")
            .arg(pid.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }
    #[cfg(windows)]
    {
        let output = Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .output();
        output
            .ok()
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .map(|text| {
                text.lines()
                    .any(|line| line.split_whitespace().nth(1) == Some(pid.to_string().as_str()))
            })
            .unwrap_or(false)
    }
}

fn executable(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

/// Removes only the exact legacy backups (`<alias>.gonka-code-old`) of this
/// app's own aliases, and only when the sibling target file exists — a
/// present target proves that swap committed and the backup is leftover
/// cleanup (e.g. the running helper's copy on Windows). When the target is
/// absent the backup may be the only surviving recovery copy, so it is kept.
///
/// Transaction backups (`<alias>.gonka-code-old-<pid>-<clock>`) and staging
/// files (`<alias>.gonka-code-new-<pid>-<clock>`) are deliberately never
/// swept here: they may belong to an in-flight or crashed update whose
/// rollback they enable, and a name-pattern sweep could also delete
/// unrelated files. Retained transaction backups are bounded to at most one
/// per alias per interrupted update (plus the running helper's own backup
/// on Windows, which cannot be deleted until that process exits).
fn sweep_stale_backups() {
    let Ok(current) = env::current_exe() else {
        return;
    };
    let Some(directory) = current.parent() else {
        return;
    };
    for name in ["gonka", "gonkacode", "gonkac"] {
        let target = directory.join(executable(name));
        if target.is_file() {
            let backup = directory.join(format!("{}.gonka-code-old", executable(name)));
            let _ = fs::remove_file(backup);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn platform_packages_match_supported_targets() {
        assert_eq!(
            platform_package_for("linux", "x86_64"),
            Some("gonka-code-linux-x64-gnu")
        );
        assert_eq!(
            platform_package_for("windows", "x86_64"),
            Some("gonka-code-win32-x64-msvc")
        );
        assert_eq!(
            platform_package_for("macos", "aarch64"),
            Some("gonka-code-darwin-arm64")
        );
        assert_eq!(platform_package_for("linux", "aarch64"), None);
        assert_eq!(platform_package_for("freebsd", "x86_64"), None);
    }

    #[test]
    fn tarball_url_uses_registry_layout() {
        assert_eq!(
            tarball_url("gonka-code-win32-x64-msvc", &Version::new(0, 2, 4)),
            "https://registry.npmjs.org/@gonkacode/gonka-code-win32-x64-msvc/-/gonka-code-win32-x64-msvc-0.2.4.tgz"
        );
    }

    #[test]
    fn newer_release_is_available() {
        let info = UpdateInfo {
            current: Version::new(0, 1, 0),
            latest: Version::new(0, 2, 0),
        };
        assert!(info.available());
    }

    #[test]
    fn current_release_is_not_available_as_an_update() {
        let info = UpdateInfo {
            current: Version::new(0, 1, 0),
            latest: Version::new(0, 1, 0),
        };
        assert!(!info.available());
    }

    #[test]
    fn replaces_a_binary_and_leaves_no_staging_files() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = env::temp_dir().join(format!(
            "gonka-code-replace-test-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&directory).unwrap();
        let target = directory.join(executable("gonka-code"));
        let source = directory.join("new.bin");
        fs::write(&target, b"old binary").unwrap();
        fs::write(&source, b"new binary").unwrap();

        replace_binary(&source, &target).unwrap();

        assert_eq!(fs::read(&target).unwrap(), b"new binary");
        let leftovers: Vec<_> = fs::read_dir(&directory)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".gonka-code-new") || name.ends_with(".gonka-code-old"))
            .collect();
        assert!(leftovers.is_empty(), "staging files left behind: {leftovers:?}");
        // A second replacement in place (the backup already gone) still works.
        fs::write(&source, b"newer binary").unwrap();
        replace_binary(&source, &target).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"newer binary");
        fs::remove_dir_all(&directory).unwrap();
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = env::temp_dir().join(format!(
            "gonka-code-{tag}-test-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&directory).unwrap();
        directory
    }

    #[test]
    fn multi_alias_update_installs_every_alias() {
        let directory = scratch_dir("multi");
        let replacements: Vec<(PathBuf, PathBuf)> = ["gonka", "gonkacode", "gonkac"]
            .iter()
            .map(|name| {
                let source = directory.join(format!("new-{name}"));
                let target = directory.join(executable(name));
                fs::write(&source, b"new").unwrap();
                fs::write(&target, b"old").unwrap();
                (source, target)
            })
            .collect();
        apply_replacements(&replacements, "tx-multi").unwrap();
        for (_, target) in &replacements {
            assert_eq!(fs::read(target).unwrap(), b"new");
        }
        let leftovers: Vec<_> = fs::read_dir(&directory)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".gonka-code-"))
            .collect();
        assert!(leftovers.is_empty(), "staging left behind: {leftovers:?}");
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn intermediate_failure_rolls_back_every_alias() {
        let directory = scratch_dir("rollback");
        let mut replacements = Vec::new();
        for name in ["gonka", "gonkacode"] {
            let source = directory.join(format!("new-{name}"));
            let target = directory.join(executable(name));
            fs::write(&source, b"new").unwrap();
            fs::write(&target, b"old").unwrap();
            replacements.push((source, target));
        }
        // Force the second alias's backup rename to fail: its transaction
        // backup path already exists as a non-empty directory.
        let blocked_backup = backup_path(&replacements[1].1, "tx-rollback").unwrap();
        fs::create_dir_all(&blocked_backup).unwrap();
        fs::write(blocked_backup.join("keep"), b"keep").unwrap();

        assert!(apply_replacements(&replacements, "tx-rollback").is_err());

        // The first alias was already swapped when the second failed, so it
        // must be back on the old binary — never a mixed-version install,
        // and neither target may be missing.
        for (_, target) in &replacements {
            assert!(target.is_file(), "target missing after rollback: {target:?}");
            assert_eq!(fs::read(target).unwrap(), b"old");
        }
        // The pre-existing backup directory is preserved, not deleted.
        assert_eq!(fs::read(blocked_backup.join("keep")).unwrap(), b"keep");
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn replacement_preserves_a_preexisting_backup() {
        let directory = scratch_dir("preserve");
        let target = directory.join(executable("gonka"));
        let source = directory.join("new.bin");
        fs::write(&target, b"old binary").unwrap();
        fs::write(&source, b"new binary").unwrap();
        let preexisting = directory.join(format!("{}.gonka-code-old", executable("gonka")));
        fs::write(&preexisting, b"previous backup").unwrap();

        replace_binary(&source, &target).unwrap();

        assert_eq!(fs::read(&target).unwrap(), b"new binary");
        assert_eq!(fs::read(&preexisting).unwrap(), b"previous backup");
        fs::remove_dir_all(&directory).unwrap();
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn update_lock_excludes_another_handle_and_releases_on_drop() {
        let directory = scratch_dir("lock");
        let lock_path = directory.join(".gonka-code-update.lock");
        let lock = lock_update(&directory).unwrap();
        let other = fs::OpenOptions::new().read(true).write(true).open(&lock_path).unwrap();
        assert!(!gonka_core::paths::try_lock_file_exclusive(&other).unwrap());
        drop(lock);
        assert!(gonka_core::paths::try_lock_file_exclusive(&other).unwrap());
        drop(other);
        assert!(lock_path.is_file());
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn missing_stage_source_leaves_every_target_untouched() {
        let directory = scratch_dir("stage");
        let target = directory.join(executable("gonka"));
        fs::write(&target, b"old binary").unwrap();
        let missing = directory.join("does-not-exist.bin");

        assert!(replace_binary(&missing, &target).is_err());
        assert_eq!(fs::read(&target).unwrap(), b"old binary");
        fs::remove_dir_all(&directory).unwrap();
    }
}
