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

const PACKAGE: &str = "gonka-code";
const CRATES_API: &str = "https://crates.io/api/v1/crates/gonka-code";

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
struct CrateResponse {
    #[serde(rename = "crate")]
    info: CrateInfo,
}

#[derive(Debug, Deserialize)]
struct CrateInfo {
    max_stable_version: Option<String>,
    newest_version: Option<String>,
}

pub async fn check() -> Result<UpdateInfo, String> {
    let current = Version::parse(env!("CARGO_PKG_VERSION")).map_err(|error| error.to_string())?;
    let _ = rustls::crypto::ring::default_provider().install_default();
    let client = Client::builder()
        .timeout(Duration::from_secs(12))
        .user_agent(format!("{PACKAGE}/{current}"))
        .build()
        .map_err(|error| error.to_string())?;
    let response = client
        .get(CRATES_API)
        .send()
        .await
        .map_err(|error| format!("update check failed: {error}"))?
        .error_for_status()
        .map_err(|error| format!("update check failed: {error}"))?;
    let body: CrateResponse = response.json().await.map_err(|error| error.to_string())?;
    let latest = body
        .info
        .max_stable_version
        .or(body.info.newest_version)
        .ok_or_else(|| "crates.io returned no release version".to_string())?;
    let latest = Version::parse(&latest).map_err(|error| error.to_string())?;
    Ok(UpdateInfo { current, latest })
}

pub async fn install(latest: &Version) -> Result<PathBuf, String> {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let root = env::temp_dir().join(format!("gonka-code-update-{}-{unique}", std::process::id()));
    fs::create_dir_all(&root).map_err(|error| error.to_string())?;
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let output = tokio::process::Command::new(cargo)
        .args([
            "install",
            PACKAGE,
            "--version",
            latest.to_string().as_str(),
            "--locked",
            "--force",
            "--root",
            root.to_string_lossy().as_ref(),
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .map_err(|error| format!("cargo install failed: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr
            .trim()
            .lines()
            .last()
            .unwrap_or("unknown cargo error");
        let _ = fs::remove_dir_all(&root);
        return Err(format!("update install failed: {detail}"));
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
    for name in ["gonka", "gonkacode", "gonkac"] {
        let source = root.join("bin").join(executable(name));
        if !source.is_file() {
            continue;
        }
        let target = directory.join(executable(name));
        replace_binary(&source, &target)?;
    }
    fs::remove_dir_all(root).map_err(|error| error.to_string())?;
    Ok(())
}

/// Installs `source` over `target`. This helper process runs from `target`
/// itself, and both Unix ("text file busy") and Windows ("access denied")
/// refuse to open a running executable for writing, so a direct `fs::copy`
/// onto the live binary always fails. Stage the new file next to the target,
/// move the running one to a `.gonka-code-old` backup, then rename the staged
/// file into place; renames stay legal while the old image is still loaded.
fn replace_binary(source: &Path, target: &Path) -> Result<(), String> {
    let name = target
        .file_name()
        .ok_or_else(|| "cannot locate the installed binary".to_string())?
        .to_string_lossy()
        .into_owned();
    let staged = target.with_file_name(format!("{name}.gonka-code-new"));
    let backup = target.with_file_name(format!("{name}.gonka-code-old"));
    let _ = fs::remove_file(&staged);
    let _ = fs::remove_file(&backup);
    fs::copy(source, &staged).map_err(|error| error.to_string())?;
    if target.exists() {
        fs::rename(target, &backup).map_err(|error| error.to_string())?;
    }
    fs::rename(&staged, target).map_err(|error| error.to_string())?;
    // The backup of the binary this helper runs from cannot be removed on
    // Windows until the helper exits; the next start sweeps leftovers away.
    let _ = fs::remove_file(&backup);
    Ok(())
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

/// Removes `*.gonka-code-old` backups left beside this executable by a previous
/// update. The backup of the binary that performed the swap cannot be deleted
/// while that helper still runs, so the first later start cleans it up.
fn sweep_stale_backups() {
    let Ok(current) = env::current_exe() else {
        return;
    };
    let Some(name) = current.file_name() else {
        return;
    };
    let backup = current.with_file_name(format!("{}.gonka-code-old", name.to_string_lossy()));
    let _ = fs::remove_file(backup);
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
