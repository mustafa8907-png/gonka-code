//! On-disk undo checkpoints for file edits.
//!
//! Before any `patch_file` / `create_file` write succeeds, the current
//! contents of the touched files are copied into the global data directory
//! (`<data>/checkpoints/<workspace-hash>/<seq>/`, alongside the sessions).
//! [`CheckpointStore::undo_last`] restores the newest snapshot: files that
//! existed are rewritten with their backed-up bytes and files that a
//! `create_file` just made are deleted. Snapshots are consumed by undo, so
//! repeated `/undo` calls walk backwards through earlier edits.

use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

use serde_json::{json, Value};

use crate::paths;

/// Serializes snapshot/undo work. Parallel sub-agents share one checkpoint
/// store, and `next_sequence()` is a read-then-write; without this lock two
/// snapshots can pick the same sequence directory and clobber each other.
static SNAPSHOT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Newest snapshots kept per workspace. Every edit copies whole files, so
/// without a cap the data directory grows forever; 50 undo steps is deeper
/// than anyone walks back in practice.
const MAX_SNAPSHOTS: usize = 50;

/// One snapshot on disk: a manifest (`manifest.json`) plus one backup file
/// per path that existed when the snapshot was taken.
#[derive(Debug, Clone)]
pub struct CheckpointInfo {
    pub sequence: u64,
    /// Workspace-relative labels from the manifest, in snapshot order.
    pub files: Vec<String>,
    /// Snapshot directory modification time as epoch milliseconds (0 when
    /// unavailable), used only for display ages in pickers.
    pub modified_millis: u64,
}

#[derive(Debug, Clone)]
pub struct CheckpointStore {
    workspace: PathBuf,
    dir: PathBuf,
}

impl CheckpointStore {
    pub fn for_workspace(workspace: &Path) -> Self {
        Self {
            workspace: workspace.to_path_buf(),
            dir: paths::workspace_checkpoints_dir(workspace),
        }
    }

    /// Directory holding every snapshot for this workspace.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Snapshots `paths` (deduplicated) into the next sequence directory.
    /// Paths that do not exist yet are recorded as absent, so undoing a
    /// `create_file` deletes the file again.
    pub fn snapshot_files(&self, paths: &[PathBuf]) -> Result<PathBuf, String> {
        let _guard = SNAPSHOT_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut seen: HashSet<PathBuf> = HashSet::new();
        let mut entries: Vec<Value> = Vec::new();
        for path in paths {
            if !seen.insert(path.clone()) {
                continue;
            }
            let relative = self
                .relative_label(path)
                .ok_or_else(|| format!("path outside workspace: {}", path.display()))?;
            let backup_name = entries.len().to_string();
            entries.push(json!({
                "path": relative,
                "existed": path.exists(),
                "backup": backup_name,
            }));
        }
        if entries.is_empty() {
            return Err("no files to checkpoint".into());
        }

        let seq = self.next_sequence()?;
        let snapshot = self.dir.join(format!("{seq:06}"));
        let backups = snapshot.join("files");
        fs::create_dir_all(&backups)
            .map_err(|error| format!("checkpoint {}: {error}", snapshot.display()))?;
        for entry in &entries {
            if entry["existed"].as_bool() == Some(true) {
                let source = self.workspace.join(entry["path"].as_str().unwrap_or_default());
                let target = backups.join(entry["backup"].as_str().unwrap_or_default());
                let bytes = fs::read(&source)
                    .map_err(|error| format!("checkpoint {}: {error}", source.display()))?;
                fs::write(&target, bytes)
                    .map_err(|error| format!("checkpoint {}: {error}", target.display()))?;
            }
        }
        let manifest = json!({ "sequence": seq, "files": entries });
        fs::write(
            snapshot.join("manifest.json"),
            serde_json::to_string_pretty(&manifest).map_err(|error| error.to_string())?,
        )
        .map_err(|error| format!("checkpoint manifest: {error}"))?;
        // Best effort: a cleanup failure must not fail the edit that just
        // succeeded, and the next snapshot retries it.
        self.prune_snapshots(MAX_SNAPSHOTS);
        Ok(snapshot)
    }

    /// Keeps only the newest `keep` snapshots, deleting older sequence
    /// directories. Called with [`MAX_SNAPSHOTS`] after each successful
    /// snapshot; tests call it with a smaller bound.
    fn prune_snapshots(&self, keep: usize) {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return;
        };
        let mut sequences: Vec<(u64, PathBuf)> = entries
            .flatten()
            .filter_map(|entry| {
                let sequence = entry.file_name().to_str()?.parse::<u64>().ok()?;
                Some((sequence, entry.path()))
            })
            .collect();
        sequences.sort_by_key(|(sequence, _)| *sequence);
        let remove = sequences.len().saturating_sub(keep);
        for (_, path) in sequences.into_iter().take(remove) {
            let _ = fs::remove_dir_all(path);
        }
    }

    /// Whether any snapshot is waiting to be undone.
    pub fn has_checkpoint(&self) -> bool {
        self.latest_snapshot().is_ok()
    }

    /// Lists snapshots newest first for pickers. A snapshot whose manifest
    /// cannot be read still appears, with an empty file list.
    pub fn list_snapshots(&self) -> Vec<CheckpointInfo> {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut infos: Vec<CheckpointInfo> = entries
            .flatten()
            .filter_map(|entry| {
                let sequence = entry.file_name().to_str()?.parse::<u64>().ok()?;
                let snapshot = entry.path();
                if !snapshot.join("manifest.json").is_file() {
                    return None;
                }
                let files = fs::read_to_string(snapshot.join("manifest.json"))
                    .ok()
                    .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                    .and_then(|manifest| manifest["files"].as_array().cloned())
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(|item| item["path"].as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let modified_millis = entry
                    .metadata()
                    .ok()
                    .and_then(|metadata| metadata.modified().ok())
                    .and_then(|modified| modified.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0, |duration| duration.as_millis() as u64);
                Some(CheckpointInfo { sequence, files, modified_millis })
            })
            .collect();
        infos.sort_by_key(|info| std::cmp::Reverse(info.sequence));
        infos
    }

    /// Rewinds to one snapshot: restores it, removes it, and drops every
    /// newer snapshot so the stack stays chronological (/undo afterwards
    /// walks to snapshots older than the rewind point).
    pub fn restore_sequence(&self, sequence: u64) -> Result<Vec<String>, String> {
        let _guard = SNAPSHOT_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let snapshot = self.dir.join(format!("{sequence:06}"));
        if !snapshot.join("manifest.json").is_file() {
            return Err(format!("checkpoint #{sequence:06} not found"));
        }
        let restored = self.restore_snapshot(&snapshot)?;
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let is_newer = entry
                    .file_name()
                    .to_str()
                    .and_then(|text| text.parse::<u64>().ok())
                    .is_some_and(|other| other > sequence);
                if is_newer {
                    let _ = fs::remove_dir_all(entry.path());
                }
            }
        }
        Ok(restored)
    }

    /// Restores the newest snapshot and removes it. Returns the paths that
    /// were restored or deleted, relative to the workspace when possible.
    pub fn undo_last(&self) -> Result<Vec<String>, String> {
        let _guard = SNAPSHOT_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let snapshot = self.latest_snapshot()?;
        self.restore_snapshot(&snapshot)
    }

    /// Restores one snapshot directory and removes it. Caller holds the
    /// snapshot lock.
    fn restore_snapshot(&self, snapshot: &Path) -> Result<Vec<String>, String> {
        let manifest: Value = serde_json::from_str(
            &fs::read_to_string(snapshot.join("manifest.json"))
                .map_err(|error| format!("checkpoint manifest: {error}"))?,
        )
        .map_err(|error| format!("checkpoint manifest: {error}"))?;
        let entries = manifest["files"]
            .as_array()
            .ok_or_else(|| "checkpoint manifest has no file list".to_string())?;

        let mut restored: Vec<String> = Vec::new();
        for entry in entries {
            let relative = entry["path"]
                .as_str()
                .ok_or_else(|| "checkpoint entry without a path".to_string())?;
            let target = self.workspace.join(relative);
            self.ensure_inside_workspace(&target)?;
            if entry["existed"].as_bool() == Some(true) {
                let backup = snapshot
                    .join("files")
                    .join(entry["backup"].as_str().unwrap_or_default());
                let bytes = fs::read(&backup)
                    .map_err(|error| format!("checkpoint backup {}: {error}", backup.display()))?;
                if let Some(parent) = target.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|error| format!("restore {}: {error}", target.display()))?;
                }
                fs::write(&target, bytes)
                    .map_err(|error| format!("restore {}: {error}", target.display()))?;
            } else if target.exists() {
                fs::remove_file(&target)
                    .map_err(|error| format!("restore {}: {error}", target.display()))?;
            }
            restored.push(relative.to_string());
        }
        let _ = fs::remove_dir_all(&snapshot);
        Ok(restored)
    }

    fn latest_snapshot(&self) -> Result<PathBuf, String> {
        let entries = fs::read_dir(&self.dir)
            .map_err(|error| format!("checkpoints {}: {error}", self.dir.display()))?;
        let mut latest: Option<(u64, PathBuf)> = None;
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(seq) = name.to_str().and_then(|text| text.parse::<u64>().ok()) else {
                continue;
            };
            if entry.path().join("manifest.json").is_file()
                && latest.as_ref().is_none_or(|(best, _)| seq > *best)
            {
                latest = Some((seq, entry.path()));
            }
        }
        latest
            .map(|(_, path)| path)
            .ok_or_else(|| "nothing to undo: no checkpoint saved yet".to_string())
    }

    fn next_sequence(&self) -> Result<u64, String> {
        match fs::read_dir(&self.dir) {
            Ok(entries) => Ok(entries
                .flatten()
                .filter_map(|entry| {
                    entry
                        .file_name()
                        .to_str()
                        .and_then(|text| text.parse::<u64>().ok())
                })
                .max()
                .map_or(0, |max| max + 1)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(0),
            Err(error) => Err(format!("checkpoints {}: {error}", self.dir.display())),
        }
    }

    /// Workspace-relative label stored in the manifest.
    fn relative_label(&self, path: &Path) -> Option<String> {
        // `path` is normally already canonical (it came from
        // `ToolRegistry::resolve`); the workspace may not be, so canonicalize
        // it when it exists and fall back to the raw path otherwise.
        let root = self
            .workspace
            .canonicalize()
            .unwrap_or_else(|_| self.workspace.clone());
        let absolute = if let Ok(canonical) = path.canonicalize() {
            canonical
        } else {
            path.to_path_buf()
        };
        // A not-yet-existing path (e.g. create_file) cannot be canonicalized,
        // so it stays in raw form while `root` is canonical. On Windows
        // canonicalize yields a verbatim `\\?\` path that the raw path never
        // matches, so fall back to the raw workspace prefix as well.
        absolute
            .strip_prefix(&root)
            .or_else(|_| absolute.strip_prefix(&self.workspace))
            .ok()
            .map(|relative| relative.to_string_lossy().replace('\\', "/"))
            .filter(|relative| !relative.is_empty())
    }

    fn ensure_inside_workspace(&self, target: &Path) -> Result<(), String> {
        let root = self
            .workspace
            .canonicalize()
            .unwrap_or_else(|_| self.workspace.clone());
        let mut probe = target.to_path_buf();
        while !probe.exists() {
            if !probe.pop() {
                break;
            }
        }
        let canonical = probe
            .canonicalize()
            .unwrap_or_else(|_| probe.clone());
        if canonical.starts_with(&root) {
            Ok(())
        } else {
            Err(format!(
                "checkpoint path outside workspace: {}",
                target.display()
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_workspace() -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "gonka-checkpoint-test-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn undo_restores_edited_file_and_removes_created_file() {
        // Keep snapshots inside the temp workspace tree via GONKA_HOME would
        // race other tests; instead point the store at a temp dir by hand.
        let workspace = test_workspace();
        let store = CheckpointStore {
            workspace: workspace.clone(),
            dir: workspace.join(".checkpoints"),
        };
        let edited = workspace.join("a.txt");
        let created = workspace.join("nested/new.txt");
        fs::write(&edited, "before").unwrap();

        store.snapshot_files(&[edited.clone(), created.clone()]).unwrap();
        fs::write(&edited, "after").unwrap();
        fs::create_dir_all(created.parent().unwrap()).unwrap();
        fs::write(&created, "brand new").unwrap();

        let restored = store.undo_last().unwrap();
        assert_eq!(restored, vec!["a.txt".to_string(), "nested/new.txt".to_string()]);
        assert_eq!(fs::read_to_string(&edited).unwrap(), "before");
        assert!(!created.exists());
        // The snapshot was consumed: a second undo has nothing left.
        assert!(store.undo_last().is_err());
        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn list_and_rewind_to_a_specific_snapshot() {
        let workspace = test_workspace();
        let store = CheckpointStore {
            workspace: workspace.clone(),
            dir: workspace.join(".checkpoints"),
        };
        let file = workspace.join("a.txt");
        fs::write(&file, "v1").unwrap();
        store.snapshot_files(std::slice::from_ref(&file)).unwrap();
        fs::write(&file, "v2").unwrap();
        store.snapshot_files(std::slice::from_ref(&file)).unwrap();
        fs::write(&file, "v3").unwrap();
        store.snapshot_files(std::slice::from_ref(&file)).unwrap();

        let infos = store.list_snapshots();
        assert_eq!(infos.len(), 3);
        // Newest first, with the manifest's file labels.
        assert_eq!(infos[0].sequence, 2);
        assert_eq!(infos[0].files, vec!["a.txt".to_string()]);
        assert_eq!(infos[2].sequence, 0);

        // Rewinding to the oldest point drops it and every newer snapshot.
        let restored = store.restore_sequence(0).unwrap();
        assert_eq!(restored, vec!["a.txt".to_string()]);
        assert_eq!(fs::read_to_string(&file).unwrap(), "v1");
        assert!(store.list_snapshots().is_empty());
        assert!(store.restore_sequence(0).is_err());
        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn pruning_keeps_only_the_newest_snapshots() {
        let workspace = test_workspace();
        let store = CheckpointStore {
            workspace: workspace.clone(),
            dir: workspace.join(".checkpoints"),
        };
        let file = workspace.join("a.txt");
        fs::write(&file, "v1").unwrap();
        for _ in 0..4 {
            store.snapshot_files(std::slice::from_ref(&file)).unwrap();
        }
        let count = || {
            fs::read_dir(store.dir())
                .unwrap()
                .flatten()
                .filter(|entry| entry.path().is_dir())
                .count()
        };
        assert_eq!(count(), 4);
        store.prune_snapshots(2);
        assert_eq!(count(), 2);
        // The two newest survive, so undo still walks back in order.
        fs::write(&file, "v2").unwrap();
        store.undo_last().unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "v1");
        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn snapshots_stack_in_sequence() {
        let workspace = test_workspace();
        let store = CheckpointStore {
            workspace: workspace.clone(),
            dir: workspace.join(".checkpoints"),
        };
        let file = workspace.join("a.txt");
        fs::write(&file, "v1").unwrap();
        store.snapshot_files(std::slice::from_ref(&file)).unwrap();
        fs::write(&file, "v2").unwrap();
        store.snapshot_files(std::slice::from_ref(&file)).unwrap();
        fs::write(&file, "v3").unwrap();

        store.undo_last().unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "v2");
        store.undo_last().unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "v1");
        let _ = fs::remove_dir_all(&workspace);
    }
}
