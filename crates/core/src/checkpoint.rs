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
    path::{Component, Path, PathBuf},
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

/// Cross-process counterpart to [`SNAPSHOT_LOCK`]: an advisory lock on
/// `<checkpoints>/.lock` (Unix `flock` / Windows `LockFileEx`, see
/// [`crate::paths::lock_file_exclusive`]) held for a whole snapshot or
/// rewind, so another gonka-code process cannot snapshot while a rewind is
/// halfway through applying manifests (or vice versa). Released on file
/// close, including process crash — never stale.
struct CrossProcessLock {
    file: fs::File,
}

impl CrossProcessLock {
    fn acquire(dir: &Path) -> Result<Self, String> {
        fs::create_dir_all(dir)
            .map_err(|error| format!("checkpoints {}: {error}", dir.display()))?;
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(dir.join(".lock"))
            .map_err(|error| format!("checkpoint lock {}: {error}", dir.display()))?;
        paths::lock_file_exclusive(&file)
            .map_err(|error| format!("checkpoint lock {}: {error}", dir.display()))?;
        Ok(Self { file })
    }
}

impl Drop for CrossProcessLock {
    fn drop(&mut self) {
        paths::unlock_file(&self.file);
    }
}

/// One file's pending backup, captured (and path-validated) before a
/// snapshot sequence directory is allocated, so a validation/read failure
/// leaves no partial snapshot behind.
struct PendingEntry {
    label: String,
    contents: Option<Vec<u8>>,
}

/// A snapshot fully read and validated before any file is mutated during a
/// restore: manifest parsed, every backup read into memory, every target
/// checked to resolve inside the workspace.
struct PreparedSnapshot {
    path: PathBuf,
    entries: Vec<PreparedEntry>,
}

struct PreparedEntry {
    relative: String,
    contents: Option<Vec<u8>>,
}

/// Resolves `path` to the physical location the filesystem would use:
/// canonicalize the nearest existing ancestor (following symlinks), then
/// apply the remaining components — `..` pops the *canonical* prefix, which
/// is how the kernel resolves it, unlike a lexical normalization of the raw
/// path. Returns `None` when the nearest existing ancestor cannot be
/// canonicalized (e.g. it is a dangling symlink), in which case no safe
/// mapping exists and callers must refuse rather than guess.
fn resolved_absolute_path(path: &Path) -> Option<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    for ancestor in absolute.ancestors() {
        // `symlink_metadata` (not `exists`) so a dangling symlink counts as
        // an existing component and is refused below instead of being
        // silently skipped in favour of a lexically-inside ancestor.
        if fs::symlink_metadata(ancestor).is_err() {
            continue;
        }
        let mut resolved = ancestor.canonicalize().ok()?;
        let remainder = absolute.strip_prefix(ancestor).ok()?;
        for component in remainder.components() {
            match component {
                Component::Normal(part) => resolved.push(part),
                Component::CurDir => {}
                Component::ParentDir => {
                    resolved.pop();
                }
                Component::RootDir | Component::Prefix(_) => return None,
            }
        }
        return Some(resolved);
    }
    None
}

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
        let _cross_process = CrossProcessLock::acquire(&self.dir)?;

        // Validate and read everything before allocating a sequence
        // directory: a path that cannot be mapped safely inside the
        // workspace (symlinked ancestor escaping it, `..` after a symlink,
        // non-UTF-8 name, ...) or that cannot be read fails here, with no
        // snapshot created — so it can never become the newest undo point
        // and poison every later undo.
        let mut seen_paths: HashSet<PathBuf> = HashSet::new();
        let mut seen_labels: HashSet<String> = HashSet::new();
        let mut pending: Vec<PendingEntry> = Vec::new();
        for path in paths {
            if !seen_paths.insert(path.clone()) {
                continue;
            }
            let relative = self
                .relative_label(path)
                .ok_or_else(|| format!("path outside workspace: {}", path.display()))?;
            if !seen_labels.insert(relative.clone()) {
                continue;
            }
            let contents = match fs::read(path) {
                Ok(bytes) => Some(bytes),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                Err(error) => {
                    return Err(format!("checkpoint {}: {error}", path.display()));
                }
            };
            pending.push(PendingEntry {
                label: relative,
                contents,
            });
        }
        if pending.is_empty() {
            return Err("no files to checkpoint".into());
        }

        // Exclusively allocate the sequence directory (`create_dir` is
        // atomic): even without the cross-process lock, two processes can
        // never be handed the same snapshot directory.
        let (seq, snapshot) = self.allocate_snapshot_dir()?;
        if let Err(error) = self.write_snapshot(&snapshot, seq, &pending) {
            // Never published (no manifest): remove the husk so it cannot
            // be mistaken for, or collide with, a later snapshot.
            let _ = fs::remove_dir_all(&snapshot);
            return Err(error);
        }
        // Best effort: a cleanup failure must not fail the edit that just
        // succeeded, and the next snapshot retries it.
        self.prune_snapshots(MAX_SNAPSHOTS);
        Ok(snapshot)
    }

    /// Claims the next sequence directory with an atomic `create_dir`,
    /// skipping any directory a racing process already claimed.
    fn allocate_snapshot_dir(&self) -> Result<(u64, PathBuf), String> {
        fs::create_dir_all(&self.dir)
            .map_err(|error| format!("checkpoints {}: {error}", self.dir.display()))?;
        let mut seq = self.next_sequence()?;
        loop {
            let snapshot = self.dir.join(format!("{seq:06}"));
            match fs::create_dir(&snapshot) {
                Ok(()) => return Ok((seq, snapshot)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    seq += 1;
                }
                Err(error) => {
                    return Err(format!(
                        "checkpoint {}: {error}",
                        snapshot.display()
                    ));
                }
            }
        }
    }

    /// Writes backups, then publishes `manifest.json` by renaming a fully
    /// written temporary manifest over it. Until the rename, the snapshot
    /// is invisible (listing/undo require `manifest.json` to exist), so no
    /// reader can observe a half-written snapshot.
    fn write_snapshot(
        &self,
        snapshot: &Path,
        seq: u64,
        pending: &[PendingEntry],
    ) -> Result<(), String> {
        let backups = snapshot.join("files");
        fs::create_dir_all(&backups)
            .map_err(|error| format!("checkpoint {}: {error}", snapshot.display()))?;
        let mut entries: Vec<Value> = Vec::with_capacity(pending.len());
        for (index, entry) in pending.iter().enumerate() {
            if let Some(bytes) = &entry.contents {
                let target = backups.join(index.to_string());
                fs::write(&target, bytes)
                    .map_err(|error| format!("checkpoint {}: {error}", target.display()))?;
            }
            entries.push(json!({
                "path": entry.label,
                "existed": entry.contents.is_some(),
                "backup": index.to_string(),
            }));
        }
        let manifest = json!({ "sequence": seq, "files": entries });
        let text = serde_json::to_string_pretty(&manifest).map_err(|error| error.to_string())?;
        let temporary = snapshot.join(format!("manifest.json.tmp-{}", std::process::id()));
        fs::write(&temporary, text)
            .map_err(|error| format!("checkpoint manifest: {error}"))?;
        fs::rename(&temporary, snapshot.join("manifest.json"))
            .map_err(|error| format!("checkpoint manifest: {error}"))?;
        Ok(())
    }

    /// Removes a snapshot previously returned by [`Self::snapshot_files`],
    /// for callers that abort an edit after snapshotting but before writing
    /// anything (e.g. an exclusive create that lost a race). Without this,
    /// the snapshot would sit at the top of the undo stack describing an
    /// edit that never happened. Best-effort and confined to this store's
    /// own numeric sequence directories.
    pub fn discard_snapshot(&self, snapshot: &Path) {
        let Some(name) = snapshot.file_name().and_then(|name| name.to_str()) else {
            return;
        };
        if name.parse::<u64>().is_err() || snapshot.parent() != Some(self.dir.as_path()) {
            return;
        }
        let _guard = SNAPSHOT_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Ok(_cross_process) = CrossProcessLock::acquire(&self.dir) else {
            return;
        };
        let _ = fs::remove_dir_all(snapshot);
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
                let path = entry.path();
                // Only published snapshots count (and are pruned): an
                // allocated-but-unpublished directory may belong to a
                // racing process still writing its backups.
                if !path.join("manifest.json").is_file() {
                    return None;
                }
                Some((sequence, path))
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

    /// Rewinds to one snapshot: applies the selected snapshot *and every
    /// newer one*, newest first, so files changed only by later edits are
    /// also recovered, then consumes all of them (/undo afterwards walks to
    /// snapshots older than the rewind point).
    ///
    /// Every manifest is read and validated (backups read, targets checked
    /// inside the workspace) before any file is touched, so a corrupt or
    /// escaping snapshot fails the rewind with the workspace unchanged and
    /// all snapshots intact. During application a snapshot directory is
    /// removed only after its entries were fully applied; if applying one
    /// fails midway, that snapshot and all older ones remain for a retry
    /// (re-applying entries is idempotent), while newer ones already
    /// applied stay applied and consumed.
    pub fn restore_sequence(&self, sequence: u64) -> Result<Vec<String>, String> {
        let _guard = SNAPSHOT_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _cross_process = CrossProcessLock::acquire(&self.dir)?;

        let mut targets: Vec<(u64, PathBuf)> = Vec::new();
        let entries = fs::read_dir(&self.dir)
            .map_err(|error| format!("checkpoints {}: {error}", self.dir.display()))?;
        for entry in entries.flatten() {
            let Some(other) = entry
                .file_name()
                .to_str()
                .and_then(|text| text.parse::<u64>().ok())
            else {
                continue;
            };
            if other >= sequence && entry.path().join("manifest.json").is_file() {
                targets.push((other, entry.path()));
            }
        }
        // Newest first: applying an older manifest last leaves each file at
        // its state as of the selected snapshot.
        targets.sort_by_key(|(other, _)| std::cmp::Reverse(*other));
        if !targets.iter().any(|(other, _)| *other == sequence) {
            return Err(format!("checkpoint #{sequence:06} not found"));
        }

        // Prepare everything before mutating anything.
        let mut prepared: Vec<PreparedSnapshot> = Vec::with_capacity(targets.len());
        for (_, snapshot) in &targets {
            prepared.push(self.prepare_snapshot(snapshot)?);
        }

        let mut restored: Vec<String> = Vec::new();
        for snapshot in prepared {
            let labels = self.apply_snapshot(&snapshot)?;
            // Consume only after this snapshot is fully applied; on error
            // above, this snapshot and older ones stay for a retry.
            let _ = fs::remove_dir_all(&snapshot.path);
            for label in labels {
                if !restored.contains(&label) {
                    restored.push(label);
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
        let _cross_process = CrossProcessLock::acquire(&self.dir)?;
        let snapshot = self.latest_snapshot()?;
        self.restore_snapshot(&snapshot)
    }

    /// Restores one snapshot directory and removes it. Caller holds the
    /// snapshot locks. The snapshot is removed only after a fully
    /// successful apply, so a failed undo can be retried.
    fn restore_snapshot(&self, snapshot: &Path) -> Result<Vec<String>, String> {
        let prepared = self.prepare_snapshot(snapshot)?;
        let restored = self.apply_snapshot(&prepared)?;
        let _ = fs::remove_dir_all(snapshot);
        Ok(restored)
    }

    /// Reads and validates one snapshot without mutating anything: parses
    /// the manifest, checks every target resolves inside the workspace,
    /// requires every backup name to be a single plain file name inside
    /// the snapshot's `files/` directory, and reads all backup bytes.
    fn prepare_snapshot(&self, snapshot: &Path) -> Result<PreparedSnapshot, String> {
        let manifest: Value = serde_json::from_str(
            &fs::read_to_string(snapshot.join("manifest.json"))
                .map_err(|error| format!("checkpoint manifest: {error}"))?,
        )
        .map_err(|error| format!("checkpoint manifest: {error}"))?;
        let entries = manifest["files"]
            .as_array()
            .ok_or_else(|| "checkpoint manifest has no file list".to_string())?;

        let mut prepared: Vec<PreparedEntry> = Vec::with_capacity(entries.len());
        for entry in entries {
            let relative = entry["path"]
                .as_str()
                .ok_or_else(|| "checkpoint entry without a path".to_string())?;
            let target = self.workspace.join(relative);
            self.ensure_inside_workspace(&target)?;
            let contents = if entry["existed"].as_bool() == Some(true) {
                let backup_name = entry["backup"].as_str().unwrap_or_default();
                let mut components = Path::new(backup_name).components();
                let plain_name = matches!(components.next(), Some(Component::Normal(_)))
                    && components.next().is_none();
                if !plain_name {
                    return Err(format!(
                        "checkpoint backup name escapes snapshot: {backup_name}"
                    ));
                }
                let backup = snapshot.join("files").join(backup_name);
                Some(
                    fs::read(&backup).map_err(|error| {
                        format!("checkpoint backup {}: {error}", backup.display())
                    })?,
                )
            } else {
                None
            };
            prepared.push(PreparedEntry {
                relative: relative.to_string(),
                contents,
            });
        }
        Ok(PreparedSnapshot {
            path: snapshot.to_path_buf(),
            entries: prepared,
        })
    }

    /// Applies a prepared snapshot's entries in manifest order. A failure
    /// part-way leaves earlier entries applied; the caller keeps the
    /// snapshot directory in that case, and re-applying is idempotent.
    fn apply_snapshot(&self, snapshot: &PreparedSnapshot) -> Result<Vec<String>, String> {
        let mut restored: Vec<String> = Vec::new();
        for entry in &snapshot.entries {
            let target = self.workspace.join(&entry.relative);
            self.ensure_inside_workspace(&target)?;
            if let Some(bytes) = &entry.contents {
                if let Some(parent) = target.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|error| format!("restore {}: {error}", target.display()))?;
                }
                // Re-check after creating parents: a parent created through
                // a racing symlink must not redirect the write outside.
                self.ensure_inside_workspace(&target)?;
                fs::write(&target, bytes)
                    .map_err(|error| format!("restore {}: {error}", target.display()))?;
            } else if fs::symlink_metadata(&target).is_ok() {
                fs::remove_file(&target)
                    .map_err(|error| format!("restore {}: {error}", target.display()))?;
            }
            if !restored.contains(&entry.relative) {
                restored.push(entry.relative.clone());
            }
        }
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

    /// Workspace-relative label stored in the manifest, derived from the
    /// physically resolved path ([`resolved_absolute_path`]): symlinks in
    /// existing ancestors are followed and `..` pops the canonical prefix,
    /// so a not-yet-existing file under a symlinked ancestor — or behind a
    /// `..` — is mapped to where it will actually be created, and rejected
    /// outright when that is outside the workspace. A raw-prefix fallback
    /// must not be used here: it would happily label
    /// `workspace/link-to-elsewhere/new.txt` as inside the workspace and
    /// poison the newest undo. Non-UTF-8 components are likewise rejected
    /// rather than lossy-mapped (which would collide distinct files).
    fn relative_label(&self, path: &Path) -> Option<String> {
        let root = resolved_absolute_path(&self.workspace)
            .unwrap_or_else(|| self.workspace.clone());
        let resolved = resolved_absolute_path(path)?;
        let relative = resolved.strip_prefix(&root).ok()?;
        let mut label = String::new();
        for component in relative.components() {
            let Component::Normal(part) = component else {
                return None;
            };
            let part = part.to_str()?;
            if !label.is_empty() {
                label.push('/');
            }
            label.push_str(part);
        }
        if label.is_empty() {
            None
        } else {
            Some(label)
        }
    }

    fn ensure_inside_workspace(&self, target: &Path) -> Result<(), String> {
        let root = resolved_absolute_path(&self.workspace)
            .unwrap_or_else(|| self.workspace.clone());
        let resolved = resolved_absolute_path(target).ok_or_else(|| {
            format!(
                "checkpoint path outside workspace: {}",
                target.display()
            )
        })?;
        if resolved.starts_with(&root) {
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

    #[test]
    fn rewind_applies_newer_manifests_for_later_only_files() {
        let workspace = test_workspace();
        let store = CheckpointStore {
            workspace: workspace.clone(),
            dir: workspace.join(".checkpoints"),
        };
        let a = workspace.join("a.txt");
        let b = workspace.join("b.txt");
        fs::write(&a, "a1").unwrap();
        fs::write(&b, "b1").unwrap();
        // seq0 covers a only; b is changed later and covered only by seq1.
        store.snapshot_files(std::slice::from_ref(&a)).unwrap();
        fs::write(&a, "a2").unwrap();
        store.snapshot_files(std::slice::from_ref(&b)).unwrap();
        fs::write(&b, "b2").unwrap();
        store.snapshot_files(std::slice::from_ref(&a)).unwrap();
        fs::write(&a, "a3").unwrap();

        // Rewinding to seq0 must also revert b (via seq1), not just a.
        let restored = store.restore_sequence(0).unwrap();
        assert_eq!(restored, vec!["a.txt".to_string(), "b.txt".to_string()]);
        assert_eq!(fs::read_to_string(&a).unwrap(), "a1");
        assert_eq!(fs::read_to_string(&b).unwrap(), "b1");
        assert!(store.list_snapshots().is_empty());
        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn failed_rewind_preserves_workspace_and_snapshots() {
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

        // Corrupt the newest snapshot's backup: preparation must fail
        // before anything is mutated or consumed.
        let backup = store.dir().join("000001").join("files").join("0");
        let saved = fs::read(&backup).unwrap();
        fs::remove_file(&backup).unwrap();
        assert!(store.restore_sequence(0).is_err());
        assert_eq!(fs::read_to_string(&file).unwrap(), "v3");
        assert_eq!(store.list_snapshots().len(), 2);

        // Undo ability is preserved: restoring the backup lets a retry win.
        fs::write(&backup, saved).unwrap();
        store.restore_sequence(0).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "v1");
        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn unpublished_snapshot_directory_is_invisible_and_not_reused() {
        let workspace = test_workspace();
        let store = CheckpointStore {
            workspace: workspace.clone(),
            dir: workspace.join(".checkpoints"),
        };
        // Simulate a racing process that claimed (but has not published)
        // sequence 7: invisible to listing/undo, and never handed out again.
        fs::create_dir_all(store.dir().join("000007")).unwrap();
        assert!(store.list_snapshots().is_empty());
        assert!(!store.has_checkpoint());

        let file = workspace.join("a.txt");
        fs::write(&file, "v1").unwrap();
        let snapshot = store.snapshot_files(std::slice::from_ref(&file)).unwrap();
        assert_eq!(snapshot.file_name().unwrap(), "000008");
        let infos = store.list_snapshots();
        assert_eq!(infos.len(), 1);
        assert_eq!(infos[0].sequence, 8);
        let _ = fs::remove_dir_all(&workspace);
    }

    #[cfg(unix)]
    #[test]
    fn mismapped_new_path_cannot_poison_newest_undo() {
        let workspace = test_workspace();
        let store = CheckpointStore {
            workspace: workspace.clone(),
            dir: workspace.join(".checkpoints"),
        };
        // A symlink inside the workspace pointing at its parent (outside):
        // a lexically-inside label for `link/new.txt` would resolve outside
        // the workspace when restored, so snapshotting it must be refused
        // outright, creating no snapshot at all.
        let link = workspace.join("link");
        std::os::unix::fs::symlink(workspace.parent().unwrap(), &link).unwrap();
        assert!(store
            .snapshot_files(std::slice::from_ref(&link.join("new.txt")))
            .is_err());
        // `link/../evil.txt` resolves physically through the symlink, then
        // pops the *target* directory — also outside, also refused.
        assert!(store
            .snapshot_files(std::slice::from_ref(&link.join("../evil.txt")))
            .is_err());
        assert!(store.list_snapshots().is_empty());
        assert!(!store.has_checkpoint());
        let _ = fs::remove_dir_all(&workspace);
    }
}
