use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use crate::llm::{ChatMessage, Role};

pub const COMPACTED_SUMMARY_PREFIX: &str = "Conversation summary (compacted):\n";

static SESSION_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Serializes appends within this process. The "terminate a torn trailing
/// line, then write" sequence in [`Session::append`] is check-then-write:
/// without a lock (plus the cross-process file lock taken there) two
/// concurrent appends can interleave and corrupt each other's lines.
static SESSION_APPEND_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// One append-only line in a session transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionRecord {
    Message { message: ChatMessage },
    /// A model-written short title for the session.
    Title { title: String },
    /// A manual `/compact` boundary. Loading a session applies the summary and
    /// discards every message recorded before it.
    Compact {
        summary: String,
        #[serde(default)]
        removed: usize,
    },
}

/// A single `.gonka-code/sessions/<id>.jsonl` transcript.
#[derive(Debug, Clone)]
pub struct Session {
    id: String,
    path: PathBuf,
}

impl Session {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn append(&self, record: &SessionRecord) -> io::Result<()> {
        let mut line = serde_json::to_string(record)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        line.push('\n');
        let _guard = SESSION_APPEND_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Created lazily here, not by `create()`: a session only materialises
        // once something is actually recorded in it.
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .read(true)
            .open(&self.path)?;
        // Cross-process appends (two gonka-code processes on one transcript)
        // take an advisory lock before the check-then-write below, so lines
        // from concurrent writers cannot interleave. The lock lives on a
        // sibling `<transcript>.lock` file, not the transcript itself:
        // closing it at scope end releases the lock (flock/LockFileEx are
        // handle-bound), and locking a sibling means Windows byte-range
        // locking can never deny a concurrent reader of the transcript --
        // mandatory byte locks on the transcript's own bytes would.
        let mut lock_path = self.path.clone().into_os_string();
        lock_path.push(".lock");
        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(lock_path)?;
        crate::paths::lock_file_exclusive(&lock_file)?;
        // A crash mid-write can leave one partial trailing line. Terminate it
        // before appending, otherwise the next record is concatenated onto
        // the fragment and both lines are lost when the transcript is read.
        if file.metadata()?.len() > 0 {
            file.seek(SeekFrom::End(-1))?;
            let mut last = [0u8; 1];
            file.read_exact(&mut last)?;
            if last[0] != b'\n' {
                file.write_all(b"\n")?;
            }
        }
        file.write_all(line.as_bytes())?;
        file.flush()?;
        Ok(())
    }

    pub fn append_message(&self, message: &ChatMessage) -> io::Result<()> {
        self.append(&SessionRecord::Message {
            message: message.clone(),
        })
    }

    pub fn append_compaction(&self, summary: impl Into<String>, removed: usize) -> io::Result<()> {
        self.append(&SessionRecord::Compact {
            summary: summary.into(),
            removed,
        })
    }

    pub fn append_title(&self, title: impl Into<String>) -> io::Result<()> {
        self.append(&SessionRecord::Title {
            title: title.into(),
        })
    }

    /// The newest title recorded for this session, if any.
    pub fn title(&self) -> io::Result<Option<String>> {
        let mut title = None;
        for record in self.records()? {
            if let SessionRecord::Title { title: value } = record {
                title = Some(value);
            }
        }
        Ok(title)
    }

    pub fn records(&self) -> io::Result<Vec<SessionRecord>> {
        let file = File::open(&self.path)?;
        let mut reader = BufReader::new(file);
        let mut records = Vec::new();
        // Read raw byte lines, not `BufRead::lines`: a crash mid-write can
        // tear a multi-byte UTF-8 character, and `lines()` would surface
        // that as an `InvalidData` error for the whole session. Only the
        // torn/malformed record itself is skipped; genuine I/O errors
        // (permission denied, reading a directory, ...) still propagate.
        let mut raw_line: Vec<u8> = Vec::new();
        loop {
            raw_line.clear();
            match reader.read_until(b'\n', &mut raw_line) {
                Ok(0) => break,
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
            while matches!(raw_line.last(), Some(b'\n' | b'\r')) {
                raw_line.pop();
            }
            if raw_line.iter().all(|byte| byte.is_ascii_whitespace()) {
                continue;
            }
            let Ok(line) = std::str::from_utf8(&raw_line) else {
                continue;
            };
            if let Ok(record) = serde_json::from_str::<SessionRecord>(line) {
                records.push(record);
            }
        }
        Ok(records)
    }

    /// Replays the transcript. Compaction records clear the accumulated
    /// history and replace it with a single summary message, matching the
    /// agent's post-compaction context.
    pub fn messages(&self) -> io::Result<Vec<ChatMessage>> {
        let mut messages = Vec::new();
        for record in self.records()? {
            match record {
                SessionRecord::Message { message } => messages.push(message),
                SessionRecord::Title { .. } => {}
                SessionRecord::Compact { summary, .. } => {
                    messages.clear();
                    messages.push(ChatMessage::user(format!(
                        "{COMPACTED_SUMMARY_PREFIX}{summary}"
                    )));
                }
            }
        }
        Ok(repair_tool_history(messages))
    }
}

/// Rebuilds a valid tool-call/tool-result pairing after loading a transcript.
///
/// A crash can persist an assistant message with `tool_calls` but no matching
/// tool results. Strict providers reject such history on the next request, so
/// synthesize an "interrupted" result for every missing id and drop orphan
/// results that no assistant message requested.
fn repair_tool_history(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
    let mut repaired: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    let mut expected: Vec<String> = Vec::new();

    fn flush_missing(repaired: &mut Vec<ChatMessage>, expected: &mut Vec<String>) {
        for id in expected.drain(..) {
            repaired.push(ChatMessage::tool(
                id,
                "interrupted: the session was closed before this tool returned a result",
            ));
        }
    }

    for message in messages {
        match message.role {
            Role::Tool => {
                let Some(id) = message.tool_call_id.clone() else {
                    continue;
                };
                if let Some(index) = expected.iter().position(|expected| expected == &id) {
                    expected.remove(index);
                    repaired.push(message);
                }
                // Orphan results are dropped: no assistant message requested
                // them, and replaying them makes providers reject the turn.
            }
            Role::Assistant => {
                flush_missing(&mut repaired, &mut expected);
                expected = message
                    .tool_calls
                    .iter()
                    .map(|call| call.id.clone())
                    .collect();
                repaired.push(message);
            }
            _ => {
                flush_missing(&mut repaired, &mut expected);
                repaired.push(message);
            }
        }
    }
    flush_missing(&mut repaired, &mut expected);
    repaired
}

/// A lightweight session row for pickers: stable id, the model-written title
/// when one has been generated, and the number of recorded messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSummary {
    pub id: String,
    pub title: Option<String>,
    pub messages: usize,
}

/// Owns the session directory and session naming.
#[derive(Debug, Clone)]
pub struct SessionManager {
    dir: PathBuf,
    /// Old per-workspace directory merged into listings so sessions recorded
    /// before the move to the global data tree stay resumable.
    legacy_dir: Option<PathBuf>,
}

impl SessionManager {
    /// Uses `<workspace>/.gonka-code/sessions` (legacy layout, also used by tests).
    pub fn new(workspace: impl AsRef<Path>) -> Self {
        Self::from_dir(workspace.as_ref().join(".gonka-code").join("sessions"))
    }

    /// Uses the universal data tree: `<data>/sessions/<workspace-hash>` with the
    /// legacy `<workspace>/.gonka-code/sessions` merged into listings.
    pub fn for_workspace(workspace: impl AsRef<Path>) -> Self {
        let workspace = workspace.as_ref();
        Self {
            dir: crate::paths::workspace_sessions_dir(workspace),
            legacy_dir: Some(crate::paths::legacy_sessions_dir(workspace)),
        }
    }

    pub fn from_dir(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            legacy_dir: None,
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Names a new session without touching the filesystem. The transcript
    /// file is only created by the first `append`, so `/new` does not leave
    /// empty session files behind when nothing is ever asked.
    pub fn create(&self) -> Session {
        let id = next_session_id();
        let path = self.dir.join(format!("{id}.jsonl"));
        Session { id, path }
    }

    pub fn latest(&self) -> io::Result<Option<Session>> {
        Ok(self.list()?.pop())
    }

    pub fn list(&self) -> io::Result<Vec<Session>> {
        let mut sessions = Self::list_dir(&self.dir)?;
        if let Some(legacy) = &self.legacy_dir {
            let mut seen: Vec<String> = sessions.iter().map(|s| s.id.clone()).collect();
            for session in Self::list_dir(legacy)? {
                if !seen.contains(&session.id) {
                    seen.push(session.id.clone());
                    sessions.push(session);
                }
            }
            sessions.sort_by_key(|session| session.id.clone());
        }
        Ok(sessions)
    }

    fn list_dir(dir: &Path) -> io::Result<Vec<Session>> {
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let mut paths: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.extension()
                    .and_then(|extension| extension.to_str())
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("jsonl"))
            })
            .collect();
        paths.sort();
        // Sessions this code writes always have UTF-8 ids. A non-UTF-8 stem
        // would lossy-collapse to the empty id and collide with other such
        // files (rename/delete by id could then hit the wrong transcript),
        // so skip those files instead of inventing an id for them.
        Ok(paths
            .into_iter()
            .filter_map(|path| {
                let id = path.file_stem()?.to_str()?;
                if id.is_empty() {
                    return None;
                }
                Some(Session {
                    id: id.to_string(),
                    path,
                })
            })
            .collect())
    }

    /// Loads the newest session and its replayable history in one step.
    pub fn latest_with_messages(&self) -> io::Result<Option<(Session, Vec<ChatMessage>)>> {
        let Some(session) = self.latest()? else {
            return Ok(None);
        };
        let messages = session.messages()?;
        Ok(Some((session, messages)))
    }

    /// Lists sessions with their model-written titles for a picker, newest last.
    pub fn summaries(&self) -> io::Result<Vec<SessionSummary>> {
        Ok(self
            .list()?
            .into_iter()
            .map(|session| SessionSummary {
                title: session.title().ok().flatten(),
                messages: session
                    .records()
                    .map(|records| {
                        records
                            .iter()
                            .filter(|record| matches!(record, SessionRecord::Message { .. }))
                            .count()
                    })
                    .unwrap_or(0),
                id: session.id,
            })
            .collect())
    }

    /// Renames a session by appending a new title record; the newest title
    /// wins, so renaming never rewrites the transcript.
    pub fn rename(&self, id: &str, title: &str) -> io::Result<()> {
        let title = title.trim();
        if title.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "session title must not be empty"));
        }
        let session = self
            .list()?
            .into_iter()
            .find(|session| session.id == id)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("session not found: {id}")))?;
        session.append_title(title.to_string())
    }

    /// Deletes one session transcript, current or legacy directory alike.
    pub fn delete(&self, id: &str) -> io::Result<()> {
        let session = self
            .list()?
            .into_iter()
            .find(|session| session.id == id)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("session not found: {id}")))?;
        fs::remove_file(&session.path)
    }
}

fn next_session_id() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0);
    let counter = SESSION_COUNTER.fetch_add(1, Ordering::Relaxed);
    // Fixed-width fields keep lexicographic filename order chronological.
    format!(
        "{millis:013}-{:06}-{counter:06}",
        std::process::id() % 1_000_000
    )
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::llm::{Role, ToolCall};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "gonka-code-session-test-{}-{stamp}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn appends_and_replays_messages() {
        let dir = TestDir::new();
        let manager = SessionManager::new(&dir.0);
        let session = manager.create();
        let user = ChatMessage::user("hello");
        let assistant = ChatMessage::assistant(
            "reading",
            vec![ToolCall {
                id: "call_1".into(),
                name: "read_lines".into(),
                arguments: r#"{"path":"a.rs","start":1,"end":2}"#.into(),
            }],
        );
        let tool = ChatMessage::tool("call_1", "line");
        session.append_message(&user).unwrap();
        session.append_message(&assistant).unwrap();
        session.append_message(&tool).unwrap();

        let messages = session.messages().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, Role::User);
        assert_eq!(messages[1].tool_calls[0].name, "read_lines");
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("call_1"));
        assert!(session.path().ends_with(format!("{}.jsonl", session.id())));
    }

    #[test]
    fn compaction_resets_replayed_context() {
        let dir = TestDir::new();
        let manager = SessionManager::new(&dir.0);
        let session = manager.create();
        session
            .append_message(&ChatMessage::system("system"))
            .unwrap();
        session
            .append_message(&ChatMessage::user("old work"))
            .unwrap();
        session.append_compaction("goal + decisions", 1).unwrap();
        session
            .append_message(&ChatMessage::user("new work"))
            .unwrap();

        let messages = session.messages().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, Role::User);
        assert!(messages[0]
            .content
            .as_deref()
            .unwrap()
            .contains("goal + decisions"));
        assert_eq!(messages[1].content.as_deref(), Some("new work"));
    }

    #[test]
    fn title_is_persisted_and_excluded_from_messages() {
        let dir = TestDir::new();
        let manager = SessionManager::new(&dir.0);
        let session = manager.create();
        session
            .append_message(&ChatMessage::user("fix parser"))
            .unwrap();
        session.append_title("Fix markdown parser").unwrap();

        assert_eq!(
            session.title().unwrap().as_deref(),
            Some("Fix markdown parser")
        );
        assert_eq!(session.messages().unwrap().len(), 1);
        let summaries = manager.summaries().unwrap();
        assert_eq!(summaries.len(), 1);
        assert_eq!(
            summaries[0].title.as_deref(),
            Some("Fix markdown parser")
        );
    }

    #[test]
    fn rename_and_delete_round_trip_through_the_manager() {
        let dir = TestDir::new();
        let manager = SessionManager::new(&dir.0);
        let session = manager.create();
        session
            .append_message(&ChatMessage::user("work"))
            .unwrap();
        let id = session.id().to_string();

        manager.rename(&id, "Renamed by hand").unwrap();
        let summaries = manager.summaries().unwrap();
        assert_eq!(summaries[0].title.as_deref(), Some("Renamed by hand"));
        assert!(manager.rename(&id, "  ").is_err());
        assert!(manager.rename("missing", "x").is_err());

        manager.delete(&id).unwrap();
        assert!(manager.summaries().unwrap().is_empty());
        assert!(manager.delete(&id).is_err());
    }

    #[test]
    fn latest_returns_newest_session() {
        let dir = TestDir::new();
        let manager = SessionManager::new(&dir.0);
        let first = manager.create();
        first.append_message(&ChatMessage::user("first")).unwrap();
        let second = manager.create();
        second.append_message(&ChatMessage::user("second")).unwrap();
        assert_ne!(first.id(), second.id());
        let latest = manager.latest().unwrap().unwrap();
        assert_eq!(latest.id(), second.id());
        assert!(latest.path().ends_with(format!("{}.jsonl", second.id())));
    }

    #[test]
    fn list_returns_sessions_in_chronological_order() {
        let dir = TestDir::new();
        let manager = SessionManager::new(&dir.0);
        let first = manager.create();
        first.append_message(&ChatMessage::user("first")).unwrap();
        let second = manager.create();
        second.append_message(&ChatMessage::user("second")).unwrap();
        let sessions = manager.list().unwrap();
        assert_eq!(sessions.len(), 2);
        assert_eq!(sessions[0].id(), first.id());
        assert_eq!(sessions[1].id(), second.id());
    }

    /// `/new` names a session but nothing is written until a record lands.
    #[test]
    fn create_is_lazy_and_append_materialises_the_file() {
        let dir = TestDir::new();
        let manager = SessionManager::new(&dir.0);
        let session = manager.create();
        assert!(!session.path().exists());
        assert!(manager.list().unwrap().is_empty());
        session.append_message(&ChatMessage::user("hello")).unwrap();
        assert!(session.path().exists());
        assert_eq!(manager.list().unwrap().len(), 1);
    }

    /// Sessions recorded in the legacy per-workspace layout stay listable.
    #[test]
    fn legacy_sessions_are_merged_into_listings() {
        let dir = TestDir::new();
        let legacy = dir.0.join(".gonka-code").join("sessions");
        let old = SessionManager::from_dir(&legacy).create();
        old.append_message(&ChatMessage::user("old")).unwrap();
        let manager = SessionManager {
            dir: dir.0.join("global").join("sessions"),
            legacy_dir: Some(legacy),
        };
        let fresh = manager.create();
        fresh.append_message(&ChatMessage::user("new")).unwrap();
        let sessions = manager.list().unwrap();
        assert_eq!(sessions.len(), 2);
        assert_eq!(sessions[0].id(), old.id());
        assert_eq!(sessions[1].id(), fresh.id());
    }

    #[test]
    fn torn_utf8_record_is_skipped_but_valid_records_survive() {
        let dir = TestDir::new();
        let manager = SessionManager::new(&dir.0);
        let session = manager.create();
        session
            .append_message(&ChatMessage::user("before"))
            .unwrap();
        // Simulate a crash tearing a multi-byte character: raw invalid
        // UTF-8 bytes on their own line, then a valid record after them.
        // `BufRead::lines` would fail the whole read with InvalidData;
        // recovery must skip only the bad record.
        {
            let mut file = OpenOptions::new().append(true).open(session.path()).unwrap();
            file.write_all(&[0xff, 0xfe, b'\n']).unwrap();
        }
        session
            .append_message(&ChatMessage::user("after"))
            .unwrap();

        let messages = session.messages().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content.as_deref(), Some("before"));
        assert_eq!(messages[1].content.as_deref(), Some("after"));
    }

    #[test]
    fn records_propagates_real_io_errors() {
        let dir = TestDir::new();
        let manager = SessionManager::new(&dir.0);
        let session = manager.create();
        // A directory where the transcript should be is a real I/O error,
        // not a bad record to skip.
        fs::create_dir_all(session.path()).unwrap();
        assert!(session.records().is_err());
    }

    #[test]
    fn concurrent_appends_do_not_interleave_lines() {
        let dir = TestDir::new();
        let manager = SessionManager::new(&dir.0);
        let session = manager.create();
        let mut handles = Vec::new();
        for index in 0..8 {
            let session = session.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..10 {
                    session
                        .append_message(&ChatMessage::user(format!("writer-{index}")))
                        .unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        // Every append landed as one intact, parseable line.
        assert_eq!(session.records().unwrap().len(), 80);
        assert_eq!(session.messages().unwrap().len(), 80);
    }

    #[test]
    fn missing_directory_has_no_latest_session() {
        let dir = TestDir::new();
        let manager = SessionManager::new(&dir.0);
        assert!(manager.latest().unwrap().is_none());
    }
}
