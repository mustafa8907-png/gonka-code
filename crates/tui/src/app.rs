use std::{
    borrow::Cow,
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use crossterm::event::{KeyCode, KeyModifiers};
use gonka_core::{
    AgentEvent, ChatMessage, CheckpointInfo, CostUpdate, PermissionMode, Role, SessionSummary,
    SubagentStatus, ThinkingEffort, ToolCall,
};
use ratatui::{
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
};
use serde_json::Value;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::{
    input::InputEditor,
    providers::{unix_now_secs, Connection, ModelInfo, ProviderKind, GONKA_BROKERS},
};

// The UI keeps the terminal's own background and uses a small fixed-color
// palette (calm blue/mauve/diff tones) for accents and structure. Body text
// stays at the terminal default so it reads on both light and dark themes.
const BORDER: Color = Color::Rgb(93, 96, 118);
const DIM: Color = Color::Rgb(110, 115, 141);
const TEXT: Color = Color::Reset;
const USER: Color = Color::White;
/// Gonka Code accent: calm blue, used for branding, headings and active state.
pub const ACCENT: Color = Color::Rgb(137, 180, 250);
/// Tool output reads as ordinary output text (terminal default).
const ASSISTANT: Color = TEXT;
/// Tool call headings and borders: soft mauve so tools stand apart from prose.
const TOOL: Color = Color::Rgb(203, 166, 247);
/// Thinking labels: sky blue, italic-friendly low-key accent.
const THINKING: Color = Color::Rgb(125, 211, 252);
/// Warnings and pruned-context frames: warm sand.
const WARNING: Color = Color::Rgb(238, 212, 159);
/// Errors: calm red.
const ERROR: Color = Color::Rgb(243, 139, 168);
pub const DIFF_REMOVED: Color = Color::Rgb(248, 113, 113);
pub const DIFF_ADDED: Color = Color::Rgb(130, 220, 160);
pub(crate) const USER_BOX_BG: Color = Color::Rgb(28, 28, 28);
pub(crate) const USER_BOX_BORDER: Color = Color::Rgb(137, 180, 250);
pub(crate) const USER_BOX_TEXT: Color = Color::Rgb(224, 235, 255);
/// Subtle accent for Gonka Code's own copy (branding, notices, onboarding),
/// so our text reads as ours without breaking the terminal theme.
pub const OUR_TEXT: Color = Color::Rgb(164, 198, 228);
/// Bullet in front of informational and warning lines.
pub const NOTICE: Color = OUR_TEXT;

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Pondering chip phrases, rotated every three seconds.
pub const PONDERING_PHRASES: [&str; 5] = [
    "Pondering",
    "Reasoning",
    "Reflecting",
    "Musing",
    "Thinking",
];
/// The TUI ticker runs every 120 ms, so 25 frames is the 3 second rotation.
const PONDERING_PERIOD_FRAMES: u64 = 25;
/// Type the phrase across the first part of each window, then hold it.
const PONDERING_TYPING_FRAMES: u64 = 12;

pub const DEFAULT_CONTEXT_WINDOW: usize = 200_000;

pub const PRODUCT_NAME: &str = "Gonka Code";

pub const SLASH_COMMANDS: &[(&str, &str)] = &[
    ("/about", "Show version and workspace information"),
    ("/new", "Start a fresh session"),
    ("/sessions", "Search, export/import or resume saved sessions"),
    ("/skills", "List discovered workspace skills"),
    ("/compact", "Compact the conversation"),
    ("/undo", "Undo the last file edit"),
    ("/plan", "Switch to read-only plan mode"),
    ("/todos", "Show the working task list"),
    ("/subagents", "List sub-agents, their models and status"),
    ("/agents", "List sub-agents, their models and status"),
    ("/wait", "Wait for background sub-agents to finish"),
    ("/git", "Show branch, changes, diff stat and recent commits"),
    ("/diff", "Show the working tree diff summary"),
    ("/checkpoints", "List edit checkpoints and rewind to one"),
    ("/help", "Show help"),
    ("/model", "Select a provider and model"),
    ("/models", "Select a provider and model"),
    ("/list-models", "List models available from the connected provider"),
    ("/mcp", "Manage MCP connections"),
    ("/mcps", "Manage MCP connections"),
    ("/disconnect", "Remove the saved provider connection"),
    ("/update", "Check for and install the latest Gonka Code release"),
    ("/thinking", "Select thinking effort"),
    ("/effort", "Select thinking effort"),
    ("/inspector", "Show provider, session, context and effort inspector"),
    ("/quit", "Exit Gonka Code"),
    ("/q", "Exit Gonka Code"),
    ("/exit", "Exit Gonka Code"),
];

/// Rows of the `?` shortcuts popup.
pub const SHORTCUTS: &[(&str, &str)] = &[
    ("Enter", "Send the message, Shift+Enter adds a newline"),
    ("/", "Browse commands"),
    ("?", "Show this list"),
    ("Shift+Tab", "Switch permission mode (Ask / Plan / Accept Edits / Auto / YOLO)"),
    ("PgUp PgDn", "Scroll the transcript, or use the mouse wheel"),
    ("/ or Ctrl+F", "Search providers, brokers and models in picker lists"),
    ("r / d / e / i in Sessions", "Rename / delete / export selected / import a session file"),
    ("Enter in Checkpoints", "Rewind files to the selected checkpoint"),
    ("Click / Ctrl+T", "Expand or collapse a tool, thinking or sub-agent block in the chat"),
    ("Ctrl+O", "Toggle the pinned todo panel above the prompt"),
    ("Ctrl+E", "Cycle the thinking effort for this model"),
    ("Alt+I / /inspector", "Show the session and provider inspector"),
    ("Ctrl+Y", "Copy the last reply or the focused block"),
    ("@ in prompt", "Mention a workspace file"),
    ("Esc Esc", "Stop the model while it is working"),
    ("↑ ↓ Enter", "Pick an approval or question answer; typing starts a custom answer"),
    ("Esc Ctrl+C", "Leave Gonka Code; Esc backs out one screen at a time"),
];

/// How much the agent may do before it has to ask. The canonical definition
/// lives in the core; the TUI only cycles the mode and auto-answers
/// approvals the core still raised.

#[derive(Debug, Clone)]
pub struct ApprovalRequest {
    pub id: String,
    pub tool: String,
    pub arguments: Value,
    /// Unified diff of the edit, computed by the core for `patch_file` and
    /// `create_file`; `None` for every other tool.
    pub diff: Option<String>,
}

#[derive(Debug, Clone)]
pub struct QuestionRequest {
    pub id: String,
    pub question: String,
    pub options: Vec<String>,
}

#[derive(Debug, Clone)]
struct ToolOutput {
    text: String,
    is_error: bool,
    finished: bool,
}

impl ToolOutput {
    fn finished(text: String, is_error: bool) -> Self {
        Self { text, is_error, finished: true }
    }
}

#[derive(Debug, Clone)]
struct ToolBlock {
    id: String,
    name: String,
    arguments: Value,
    output: Option<ToolOutput>,
    expanded: bool,
    /// When the call started; drives the running badge and elapsed time.
    started_at: Instant,
    duration: Option<Duration>,
}

#[derive(Debug, Clone)]
struct SubagentBlock {
    id: String,
    name: String,
    model: String,
    task: String,
    readonly: bool,
    background: bool,
    status: SubagentStatus,
    summary: Option<String>,
    expanded: bool,
    started_at: Instant,
    duration: Option<Duration>,
    tool_count: usize,
    last_activity: Option<String>,
}

#[derive(Debug, Clone)]
enum ChatEntry {
    User(String),
    Assistant { text: String, streaming: bool },
    Thinking {
        id: String,
        text: String,
        streaming: bool,
        expanded: bool,
    },
    Tool(ToolBlock),
    Subagent(SubagentBlock),
    Pruned { removed: usize, summary: String },
    Notice(String),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct ClickTarget {
    pub rect: Rect,
    pub action: ClickAction,
}

#[derive(Debug, Clone)]
pub enum ClickAction {
    McpRow(usize),
    ToggleBlock(String),
    Command(&'static str),
    Provider(usize),
    Broker(usize),
    Welcome(usize),
    Model(usize),
    Session(usize),
    Checkpoint(usize),
    ToggleTodos,
    Mention(usize),
    Profile(usize),
    Catalogue(usize),
    Thinking(usize),
    Approval { choice: usize },
    Question { choice: usize },
    /// A `/effort <value>` completion suggestion (index into
    /// `App::effort_suggestions`); clicking applies and submits it.
    EffortSuggestion(usize),
    /// The `? for shortcuts` hint in the transcript footer.
    OpenShortcuts,
    /// A modal footer/header area acting as its own close button
    /// (the inspector footer's click target).
    CloseOverlay,
}

#[derive(Debug, Clone)]
pub struct BlockRange {
    pub id: String,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug)]
pub struct RenderedChat {
    pub lines: Vec<Line<'static>>,
    pub blocks: Vec<BlockRange>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct ChatPosition {
    entry: usize,
    line: usize,
}

pub struct ChatViewport {
    pub chat: RenderedChat,
    pub scrollbar: Option<(usize, usize)>,
}

#[derive(Debug, Clone)]
pub enum Overlay {
    Mcp(McpModal),
    Models(ModelModal),
    Sessions(SessionsModal),
    Thinking(ThinkingModal),
    Git(GitModal),
    Checkpoints(CheckpointsModal),
    /// Key reference opened with `?`.
    Shortcuts,
    /// Startup onboarding shown when no provider is connected yet.
    Welcome(WelcomeModal),
    /// Session/provider/context summary (`/inspector` or Alt+I). Scroll
    /// state lives on the App (`inspector_scroll`), like the chat scroll.
    Inspector,
}

#[derive(Debug, Clone)]
pub struct McpModal {
    pub rows: Vec<gonka_core::mcp::ServerRow>,
    pub selected: usize,
    pub input: Option<InputEditor>,
}

#[derive(Debug, Clone)]
pub struct WelcomeModal {
    pub selected: usize,
}

/// One selectable row in the `/thinking` (`/effort`) picker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingEffortRow {
    /// `None` is the Auto (provider-default) row.
    pub effort: Option<ThinkingEffort>,
    pub label: String,
    pub description: String,
    /// True when the model itself advertised this effort (or, when the
    /// provider advertises none, when this is a built-in fallback row).
    /// Built-in rows the model does not advertise are still shown — so a
    /// broker that accepts an effort without listing it stays usable —
    /// but they render dimmed and say so.
    pub advertised: bool,
}

#[derive(Debug, Clone)]
pub struct ThinkingModal {
    pub selected: usize,
    /// Every row shown in the picker: Auto, all efforts the model
    /// advertises (including model-specific ones with no built-in
    /// equivalent), then any built-in efforts the model does not
    /// advertise.
    pub rows: Vec<ThinkingEffortRow>,
    /// True while the supported-efforts fetch for the current model is
    /// still in flight; the built-in rows are shown (and selectable)
    /// meanwhile and are replaced in place when the fetch lands.
    pub loading: bool,
    /// True when `rows` includes efforts fetched from the model itself.
    pub fetched: bool,
    /// When the advertised efforts were fetched (Unix seconds): shown as
    /// "cached · 3h ago" provenance in the picker title.
    pub fetched_at: Option<u64>,
}

/// A provider rejection that looks like an unsupported thinking effort,
/// with the advertised effort to fall back to (`None` = Auto).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingEffortRecovery {
    pub failed: ThinkingEffort,
    pub suggestion: Option<ThinkingEffort>,
}

/// One row of the cross-broker catalogue: a model offered by a saved
/// broker profile, ready to connect with one Enter.
#[derive(Debug, Clone)]
pub struct CatalogueEntry {
    pub connection: Connection,
    pub model: String,
    /// Efforts this model advertised in the catalogue fetch (badge only).
    pub supported_efforts: Vec<ThinkingEffort>,
}

#[derive(Debug, Clone)]
pub enum ModelModal {
    Providers { selected: usize, query: Option<String> },
    /// Broker list shown after picking the "Gonka brokers" provider row.
    Brokers { selected: usize, query: Option<String> },
    ProviderName {
        kind: ProviderKind,
        input: InputEditor,
    },
    BaseUrl {
        kind: ProviderKind,
        name: String,
        input: InputEditor,
    },
    ApiKey {
        kind: ProviderKind,
        name: String,
        base_url: String,
        input: InputEditor,
        error: Option<String>,
    },
    Loading {
        connection: Connection,
    },
    Models {
        connection: Connection,
        models: Vec<ModelInfo>,
        selected: usize,
        manual: bool,
        manual_input: InputEditor,
        query: Option<String>,
        error: Option<String>,
    },
    /// Saved broker/provider profiles plus catalogue and add-new rows.
    Profiles {
        profiles: Vec<Connection>,
        selected: usize,
        query: Option<String>,
    },
    /// Every model across the saved broker profiles, for comparison and
    /// one-Enter connect. `loading` until the CLI fetch reports back.
    Catalogue {
        entries: Vec<CatalogueEntry>,
        selected: usize,
        query: Option<String>,
        loading: bool,
        error: Option<String>,
        brokers: usize,
    },
}

#[derive(Debug, Clone)]
pub enum SessionTransfer {
    Export { id: String, input: InputEditor },
    Import { input: InputEditor },
}

#[derive(Debug, Clone)]
pub struct SessionsModal {
    pub entries: Vec<SessionSummary>,
    pub selected: usize,
    /// Rename editor for the selected session, when active.
    pub rename_input: Option<InputEditor>,
    /// First press of Delete/d arms this; Enter confirms the removal.
    pub delete_armed: bool,
    /// Active search text (Some even when empty once / or Ctrl+F pressed).
    pub query: Option<String>,
    /// Active export/import path prompt for the selected session.
    pub transfer: Option<SessionTransfer>,
}

/// Rich /git panel: branch, porcelain changes, diff stat and recent commits,
/// fetched by the CLI layer when the command runs.
#[derive(Debug, Clone)]
pub struct GitModal {
    pub branch: String,
    pub upstream: String,
    pub changes: Vec<String>,
    pub diff_stat: Vec<String>,
    pub recent: Vec<String>,
    pub scroll: u16,
}

/// /checkpoints picker rows, newest first.
#[derive(Debug, Clone)]
pub struct CheckpointsModal {
    pub entries: Vec<CheckpointInfo>,
    pub selected: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    None,
    AddMcp(String),
    ConnectMcp(String),
    OpenMcpLogin(String),
    Submit(String),
    Quit,
    Cancel,
    Approve {
        id: String,
        allowed: bool,
        reason: Option<String>,
    },
    Answer { id: String, text: String },
    Scroll(i32),
    /// Carries the unique request id of the loading modal that was opened
    /// for this fetch, so a late response can be matched to (or rejected
    /// against) the modal that is currently on screen.
    FetchModels(u64, Connection),
    FetchCatalogue(u64, Vec<Connection>),
    DeleteProfile(Connection),
    ConnectProvider(Connection),
    DisconnectProvider,
    ResumeSession(String),
    RenameSession { id: String, title: String },
    DeleteSession(String),
    ExportSession { id: String, path: String },
    ImportSession { path: String },
    RestoreCheckpoint(u64),
    SetThinking(Option<ThinkingEffort>),
    /// Refetch the current model's supported efforts (picker `r` key).
    RefreshThinkingEfforts,
    SetPermissionMode(PermissionMode),
    ShowTodos,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FooterTone {
    Info,
    Working,
    Success,
    Error,
}

#[derive(Debug, Clone)]
pub struct FooterStatus {
    pub text: String,
    pub tone: FooterTone,
    pub expires_at: Option<Instant>,
}

pub struct App {
    pub provider: String,
    pub model: String,
    pub workspace: String,
    pub repo_map_tokens: usize,
    pub session_id: Option<String>,
    pub session_title: Option<String>,
    pub thinking_effort: Option<ThinkingEffort>,
    pub cost: Option<CostUpdate>,
    /// Latest todo lines from TodosUpdated events (e.g. "[~] ship it"),
    /// backing the pinned panel above the composer.
    pub todo_lines: Vec<String>,
    /// Whether the pinned todo panel is expanded (Ctrl+O toggles).
    pub todos_open: bool,
    /// Pending OSC 52 clipboard payload set by Ctrl+Y; the CLI flushes it.
    pub pending_copy: Option<String>,
    /// Lazily built workspace file list for @mentions (None = not built yet).
    pub mention_files: Option<Vec<String>>,
    /// Tokens the current model can address; drives the `ctx` gauge.
    pub context_window: usize,
    entries: Vec<ChatEntry>,
    pub pending_approval: Option<ApprovalRequest>,
    pub pending_question: Option<QuestionRequest>,
    /// Selected row in the inline approval panel.
    pub approval_selected: usize,
    /// When set, the user is typing a reason for denying the pending call.
    pub approval_reason: Option<InputEditor>,
    /// Selected option (or the final "Write an answer" row) in the inline question panel.
    pub question_selected: usize,
    /// Separate from the composer draft, so a question never consumes an unsent message.
    pub question_answer: Option<InputEditor>,
    pub overlay: Option<Overlay>,
    pub permission_mode: PermissionMode,
    pub auto_approve_session: bool,
    pub busy: bool,
    pub follow_tail: bool,
    chat_scroll: ChatPosition,
    pub chat_viewport: u16,
    pub chat_width: u16,
    pub input: InputEditor,
    pub click_targets: Vec<ClickTarget>,
    pub modal_area: Rect,
    pub animation_frame: u64,
    pub footer: Option<FooterStatus>,
    pub tmux: bool,
    pub stop_armed: bool,
    stop_deadline: Option<Instant>,
    slash_selected: usize,
    mention_selected: usize,
    mention_dismissed: bool,
    slash_dismissed: bool,
    focused_block: Option<String>,
    /// Monotonic ids for in-flight model/catalogue fetches. A response is
    /// applied only when its id is still the pending one AND its loading
    /// modal is still on screen, so a slow earlier fetch can never replace
    /// a newer loading modal.
    model_fetch_seq: u64,
    pending_model_fetch: Option<u64>,
    catalogue_fetch_seq: u64,
    pending_catalogue_fetch: Option<u64>,
    /// Efforts fetched from the current model's provider for
    /// `supported_efforts_model`; empty until a fetch advertises some (or
    /// when the provider advertises none, in which case the built-in list
    /// is used as the fallback).
    pub supported_thinking_efforts: Vec<ThinkingEffort>,
    supported_efforts_model: Option<String>,
    supported_efforts_fetched_at: Option<u64>,
    /// Set when the provider just rejected the selected effort in a way
    /// that looks like "unsupported"; pressing `f` falls back to the
    /// suggested advertised effort (or Auto).
    pub pending_effort_recovery: Option<PendingEffortRecovery>,
    thinking_fetch_seq: u64,
    pending_thinking_fetch: Option<u64>,
    /// Inspector panel state, maintained by the UI layer each frame:
    /// `inspector_persistent`/`inspector_area` are reset at the top of
    /// `draw` and would be set by a persistent (non-modal) rendering;
    /// width/viewport/scroll drive the modal's clamped scrolling.
    pub inspector_persistent: bool,
    pub inspector_area: Rect,
    pub inspector_width: u16,
    pub inspector_viewport: u16,
    pub inspector_scroll: u16,
}

/// One-line descriptions for the provider rows, aligned with
/// `ProviderKind::ALL` and reused by the picker filter.
pub const PROVIDER_DESCRIPTIONS: [&str; ProviderKind::ALL.len()] = [
    "Anthropic Claude API",
    "OpenAI ChatGPT API",
    "Google Gemini API",
    "Custom OpenAI-compatible endpoint",
    "Gonka Network inference brokers",
    "Built-in models · no API key required",
];

fn query_matches(query: Option<&str>, haystacks: &[&str]) -> bool {
    let Some(query) = query.map(str::trim).filter(|query| !query.is_empty()) else {
        return true;
    };
    let query = query.to_ascii_lowercase();
    haystacks
        .iter()
        .any(|haystack| haystack.to_ascii_lowercase().contains(&query))
}

/// Original indices of providers matching the active search text.
pub fn provider_filter(query: Option<&str>) -> Vec<usize> {
    ProviderKind::ALL
        .iter()
        .enumerate()
        .filter(|(index, kind)| {
            query_matches(
                query,
                &[kind.label(), PROVIDER_DESCRIPTIONS[*index]],
            )
        })
        .map(|(index, _)| index)
        .collect()
}

/// Original indices of Gonka brokers matching the active search text.
pub fn broker_filter(query: Option<&str>) -> Vec<usize> {
    GONKA_BROKERS
        .iter()
        .enumerate()
        .filter(|(_, broker)| {
            query_matches(query, &[broker.label, broker.id, broker.base_url])
        })
        .map(|(index, _)| index)
        .collect()
}

/// Positions of sessions matching the active search text (id or title).
pub fn session_filter(entries: &[SessionSummary], query: Option<&str>) -> Vec<usize> {
    entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| {
            query_matches(
                query,
                &[
                    entry.id.as_str(),
                    entry.title.as_deref().unwrap_or(""),
                    entry.preview.as_str(),
                ],
            )
        })
        .map(|(index, _)| index)
        .collect()
}

/// Positions of models matching the active search text.
pub fn model_filter(models: &[ModelInfo], query: Option<&str>) -> Vec<usize> {
    models
        .iter()
        .enumerate()
        .filter(|(_, model)| query_matches(query, &[model.id.as_str()]))
        .map(|(index, _)| index)
        .collect()
}

/// Line count of the rendered /git panel, for scroll clamping.
pub fn git_modal_line_count(modal: &GitModal) -> usize {
    let upstream = if modal.upstream.is_empty() { 0 } else { 1 };
    1 + upstream
        + 1
        + 1
        + modal.changes.len().max(1)
        + 1
        + 1
        + modal.diff_stat.len().max(1)
        + 1
        + 1
        + modal.recent.len().max(1)
}

/// One display row of the Profiles picker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileRow {
    Profile(usize),
    Catalogue,
    NewProvider,
}

/// Original profile indices matching the active search text.
pub fn profile_filter(profiles: &[Connection], query: Option<&str>) -> Vec<usize> {
    profiles
        .iter()
        .enumerate()
        .filter(|(_, profile)| {
            query_matches(
                query,
                &[
                    profile.name.as_str(),
                    profile.model.as_str(),
                    profile.base_url.as_str(),
                    profile.kind.label(),
                ],
            )
        })
        .map(|(index, _)| index)
        .collect()
}

/// Display rows for the Profiles picker: matching profiles, then (with no
/// active search) the catalogue and add-new pseudo rows.
pub fn profile_rows(profiles: &[Connection], query: Option<&str>) -> Vec<ProfileRow> {
    let mut rows: Vec<ProfileRow> = profile_filter(profiles, query)
        .into_iter()
        .map(ProfileRow::Profile)
        .collect();
    let searching = query.map(str::trim).is_some_and(|query| !query.is_empty());
    if !searching {
        if !profiles.is_empty() {
            rows.push(ProfileRow::Catalogue);
        }
        rows.push(ProfileRow::NewProvider);
    }
    rows
}

/// Positions of catalogue entries matching the active search text.
pub fn catalogue_filter(entries: &[CatalogueEntry], query: Option<&str>) -> Vec<usize> {
    entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| {
            query_matches(
                query,
                &[entry.model.as_str(), entry.connection.name.as_str()],
            )
        })
        .map(|(index, _)| index)
        .collect()
}

fn collect_workspace_files(root: &Path) -> Vec<String> {
    const SKIP_DIRS: [&str; 6] = [".git", "target", "node_modules", "dist", "build", ".venv"];
    const MAX_FILES: usize = 5000;
    const MAX_DIRS: usize = 20_000;
    // Canonicalize once so every path below is compared against the real
    // workspace root (e.g. /tmp -> /private/tmp) and symlink escapes are
    // visible as paths outside it.
    let root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let mut out: Vec<String> = Vec::new();
    let mut visited: HashSet<PathBuf> = HashSet::new();
    visited.insert(root.clone());
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        if visited.len() >= MAX_DIRS {
            break;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if out.len() >= MAX_FILES {
                break;
            }
            // `file_type` does not follow symlinks: symlinked directories
            // (which `path.is_dir()` would happily descend into, including
            // cycles back into the workspace or out of it) are skipped, as
            // are symlinked files pointing outside the workspace.
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_symlink() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            let path = entry.path();
            if file_type.is_dir() {
                if name.starts_with('.') || SKIP_DIRS.contains(&name.as_str()) {
                    continue;
                }
                let Ok(canonical) = fs::canonicalize(&path) else {
                    continue;
                };
                if !canonical.starts_with(&root) || !visited.insert(canonical.clone()) {
                    continue;
                }
                stack.push(canonical);
            } else if file_type.is_file() && !name.starts_with('.') {
                if let Ok(relative) = path.strip_prefix(&root) {
                    out.push(relative.to_string_lossy().replace('\\', "/"));
                }
            }
        }
        if out.len() >= MAX_FILES {
            break;
        }
    }
    out.sort();
    out.dedup();
    out
}

impl App {
    pub fn new(
        provider: impl Into<String>,
        model: impl Into<String>,
        repo_map_tokens: usize,
        session_id: Option<String>,
    ) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            workspace: String::new(),
            repo_map_tokens,
            session_id,
            session_title: None,
            thinking_effort: None,
            cost: None,
            todo_lines: Vec::new(),
            todos_open: false,
            pending_copy: None,
            mention_files: None,
            mention_selected: 0,
            mention_dismissed: false,
            context_window: DEFAULT_CONTEXT_WINDOW,
            entries: Vec::new(),
            pending_approval: None,
            pending_question: None,
            approval_selected: 0,
            approval_reason: None,
            question_selected: 0,
            question_answer: None,
            overlay: None,
            permission_mode: PermissionMode::Ask,
            auto_approve_session: false,
            busy: false,
            follow_tail: true,
            chat_scroll: ChatPosition::default(),
            chat_viewport: 1,
            chat_width: 40,
            input: InputEditor::default(),
            click_targets: Vec::new(),
            modal_area: Rect::default(),
            animation_frame: 0,
            footer: None,
            tmux: false,
            stop_armed: false,
            stop_deadline: None,
            slash_selected: 0,
            slash_dismissed: false,
            focused_block: None,
            model_fetch_seq: 0,
            pending_model_fetch: None,
            catalogue_fetch_seq: 0,
            pending_catalogue_fetch: None,
            supported_thinking_efforts: Vec::new(),
            supported_efforts_model: None,
            supported_efforts_fetched_at: None,
            pending_effort_recovery: None,
            thinking_fetch_seq: 0,
            pending_thinking_fetch: None,
            inspector_persistent: false,
            inspector_area: Rect::default(),
            inspector_width: 0,
            inspector_viewport: 0,
            inspector_scroll: 0,
        }
    }

    pub fn restore_history(&mut self, messages: &[ChatMessage]) {
        for message in messages {
            match message.role {
                Role::System => {}
                Role::User => {
                    if let Some(text) = &message.content {
                        self.entries.push(ChatEntry::User(text.clone()));
                    }
                }
                Role::Assistant => {
                    if let Some(text) = &message.content {
                        if !text.is_empty() {
                            self.entries.push(ChatEntry::Assistant {
                                text: text.clone(),
                                streaming: false,
                            });
                        }
                    }
                    for call in &message.tool_calls {
                        let arguments =
                            serde_json::from_str(&call.arguments).unwrap_or(Value::Null);
                        self.entries.push(ChatEntry::Tool(ToolBlock {
                            id: call.id.clone(),
                            name: call.name.clone(),
                            arguments,
                            output: None,
                            expanded: false,
                            started_at: Instant::now(),
                            duration: None,
                        }));
                    }
                }
                Role::Tool => {
                    let output = message.content.clone().unwrap_or_default();
                    let matched = message
                        .tool_call_id
                        .as_deref()
                        .is_some_and(|id| self.set_tool_output(id, output.clone(), None));
                    if !matched {
                        self.entries.push(ChatEntry::Tool(ToolBlock {
                            id: message.tool_call_id.clone().unwrap_or_default(),
                            name: "tool".into(),
                            arguments: Value::Null,
                            output: Some(ToolOutput::finished(output, false)),
                            expanded: false,
                            started_at: Instant::now(),
                            duration: None,
                        }));
                    }
                }
            }
        }
    }

    /// Rebuilds chat history from the visible entries, used when restarting
    /// the agent without a persisted session (`--no-session`).
    pub fn visible_history(&self) -> Vec<ChatMessage> {
        let mut messages: Vec<ChatMessage> = Vec::new();
        for entry in &self.entries {
            match entry {
                ChatEntry::User(text) => {
                    messages.push(ChatMessage::user(text.clone()));
                }
                ChatEntry::Assistant { text, .. } => {
                    messages.push(ChatMessage::assistant(text.clone(), Vec::new()));
                }
                // Pair each tool block with the assistant message above it so
                // providers never see a dangling tool_use.
                ChatEntry::Tool(block) => {
                    let Some(output) = &block.output else {
                        continue;
                    };
                    let call = ToolCall {
                        id: block.id.clone(),
                        name: block.name.clone(),
                        arguments: block.arguments.to_string(),
                    };
                    if let Some(last) = messages
                        .iter_mut()
                        .rev()
                        .find(|message| message.role != Role::Tool)
                        .filter(|message| message.role == Role::Assistant)
                    {
                        if last
                            .tool_calls
                            .iter()
                            .all(|existing| existing.id != call.id)
                        {
                            last.tool_calls.push(call);
                        }
                    } else {
                        messages.push(ChatMessage::assistant(String::new(), vec![call]));
                    }
                    messages.push(ChatMessage::tool(block.id.clone(), output.text.clone()));
                }
                ChatEntry::Thinking { .. }
                | ChatEntry::Subagent(_)
                | ChatEntry::Pruned { .. }
                | ChatEntry::Notice(_)
                | ChatEntry::Error(_) => {}
            }
        }
        messages
    }

    /// Marks in-flight entries as finished after an agent restart aborts the
    /// current turn, so nothing keeps rendering as streaming.
    pub fn finalize_streaming(&mut self) {
        for entry in &mut self.entries {
            match entry {
                ChatEntry::Assistant { streaming, .. }
                | ChatEntry::Thinking { streaming, .. } => {
                    *streaming = false;
                }
                ChatEntry::Subagent(block) if block.status == SubagentStatus::Running => {
                    block.status = SubagentStatus::Cancelled;
                    block.duration = Some(block.started_at.elapsed());
                }
                _ => {}
            }
        }
        self.busy = false;
        self.pending_approval = None;
        self.pending_question = None;
        self.approval_selected = 0;
        self.approval_reason = None;
        self.question_selected = 0;
        self.question_answer = None;
        self.stop_armed = false;
        self.stop_deadline = None;
    }

    pub fn reset_chat(&mut self) {
        self.entries.clear();
        self.cost = None;
        self.todo_lines.clear();
        self.todos_open = false;
        self.pending_copy = None;
        self.mention_selected = 0;
        self.mention_dismissed = false;
        self.session_title = None;
        self.pending_approval = None;
        self.pending_question = None;
        self.approval_selected = 0;
        self.approval_reason = None;
        self.question_selected = 0;
        self.question_answer = None;
        self.busy = false;
        self.follow_tail = true;
        self.chat_scroll = ChatPosition::default();
        self.focused_block = None;
        self.stop_armed = false;
        self.stop_deadline = None;
        self.input.clear();
    }

    pub fn set_provider(&mut self, provider: String, model: String, session_id: Option<String>) {
        // Supported efforts are fetched per model; a stale list from the
        // previous model must never be shown for the new one. (Keyed
        // lookups in `thinking_rows` also guard this.)
        if self.model != model {
            self.supported_thinking_efforts.clear();
            self.supported_efforts_model = None;
            self.supported_efforts_fetched_at = None;
        }
        self.provider = provider;
        self.model = model;
        self.session_id = session_id;
    }

    pub fn set_thinking_effort(&mut self, effort: Option<ThinkingEffort>) {
        self.thinking_effort = effort;
        // Any explicit effort choice supersedes a pending recovery hint.
        self.pending_effort_recovery = None;
    }

    /// Seeds the supported-efforts cache (loaded from disk or carried by a
    /// connection) for `model`, so the picker and `/effort` completion can
    /// show the model's real efforts instantly. Keyed by model like the
    /// fetch cache; `thinking_rows` only uses it while the key matches.
    pub fn seed_supported_efforts(
        &mut self,
        model: String,
        efforts: Vec<ThinkingEffort>,
        fetched_at: Option<u64>,
    ) {
        self.supported_thinking_efforts = efforts;
        self.supported_efforts_model = Some(model);
        self.supported_efforts_fetched_at = fetched_at;
    }

    /// Ctrl+E: cycle to the next effort in this model's cycle (advertised
    /// efforts when fetched/seeded, built-ins otherwise), wrapping to Auto.
    pub fn cycle_thinking_effort(&mut self) -> Action {
        let candidates = effort_cycle_candidates(
            self.effective_supported_efforts(),
            self.thinking_effort.as_ref(),
        );
        let next = next_effort_among(self.thinking_effort.as_ref(), &candidates);
        self.set_thinking_effort(next.clone());
        Action::SetThinking(next)
    }

    pub fn set_session_title(&mut self, title: Option<String>) {
        self.session_title = title;
    }

    pub fn push_user(&mut self, text: String) {
        self.pending_effort_recovery = None;
        self.entries.push(ChatEntry::User(text));
        self.busy = true;
        self.follow_tail = true;
        self.chat_scroll = ChatPosition::default();
    }

    pub fn push_notice(&mut self, text: impl Into<String>) {
        self.entries.push(ChatEntry::Notice(text.into()));
        self.follow_tail = true;
    }

    pub fn handle_event(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::TokenStream(text) => {
                self.seal_thinking();
                if let Some(ChatEntry::Assistant {
                    text: existing,
                    streaming: true,
                }) = self.entries.last_mut()
                {
                    existing.push_str(&text);
                } else {
                    self.entries.push(ChatEntry::Assistant {
                        text,
                        streaming: true,
                    });
                }
            }
            AgentEvent::Thinking(text) => {
                if let Some(ChatEntry::Thinking {
                    text: existing,
                    streaming: true,
                    ..
                }) = self.entries.last_mut()
                {
                    existing.push_str(&text);
                } else {
                    let id = format!("thinking-{}", self.entries.len());
                    self.entries.push(ChatEntry::Thinking {
                        id: id.clone(),
                        text,
                        streaming: true,
                        expanded: false,
                    });
                    self.focused_block = Some(id);
                }
            }
            AgentEvent::ToolCall {
                id,
                name,
                arguments,
            } => {
                if let Some((agent_id, _)) = id.split_once(':') {
                    for entry in self.entries.iter_mut().rev() {
                        if let ChatEntry::Subagent(block) = entry {
                            if block.id == agent_id {
                                block.tool_count += 1;
                                let tool = name
                                    .strip_prefix('[')
                                    .and_then(|rest| rest.split_once("] "))
                                    .map(|(_, tool)| tool)
                                    .unwrap_or(name.as_str());
                                block.last_activity = Some(tool.to_string());
                                break;
                            }
                        }
                    }
                }
                self.seal_streams();
                if name != "use_skill" {
                    self.focused_block = Some(id.clone());
                }
                self.entries.push(ChatEntry::Tool(ToolBlock {
                    id,
                    name,
                    arguments,
                    output: None,
                    expanded: false,
                    started_at: Instant::now(),
                    duration: None,
                }));
            }
            AgentEvent::ToolResult {
                id,
                name,
                output,
                is_error,
            } => {
                self.seal_streams();
                if !self.set_tool_output(&id, output.clone(), Some(is_error)) {
                    self.entries.push(ChatEntry::Tool(ToolBlock {
                        id,
                        name,
                        arguments: Value::Null,
                        output: Some(ToolOutput::finished(output, is_error)),
                        expanded: false,
                        started_at: Instant::now(),
                        duration: None,
                    }));
                }
            }
            AgentEvent::ToolOutput { id, chunk } => {
                self.append_tool_output(&id, chunk);
            }
            AgentEvent::CostUpdate(cost) => self.cost = Some(cost),
            AgentEvent::ApprovalRequired {
                id,
                tool,
                arguments,
                diff,
            } => {
                self.seal_streams();
                self.busy = true;
                self.approval_selected = 0;
                self.approval_reason = None;
                self.pending_approval = Some(ApprovalRequest {
                    id,
                    tool,
                    arguments,
                    diff,
                });
            }
            AgentEvent::QuestionRequired {
                id,
                question,
                options,
            } => {
                self.seal_streams();
                self.busy = true;
                self.question_selected = 0;
                self.question_answer = if options.is_empty() {
                    Some(InputEditor::default())
                } else {
                    None
                };
                // The tool entry shows the full question and its answer together.
                // Keep a notice if the client did not receive a matching tool call.
                if !self.entries.iter().rev().any(|entry| {
                    matches!(entry, ChatEntry::Tool(tool) if tool.id == id && tool.name == "ask_user")
                }) {
                    self.entries.push(ChatEntry::Notice(format!("? {question}")));
                }
                self.follow_tail = true;
                self.pending_question = Some(QuestionRequest { id, question, options });
            }
            // Legacy summary events are kept for clients that only know them;
            // the TUI renders dedicated sub-agent blocks from SubagentUpdate.
            AgentEvent::SubagentStarted { .. } | AgentEvent::SubagentFinished { .. } => {}
            AgentEvent::SubagentUpdate {
                id,
                name,
                model,
                task,
                readonly,
                background,
                status,
                summary,
            } => {
                self.seal_streams();
                let mut updated = false;
                for entry in self.entries.iter_mut().rev() {
                    if let ChatEntry::Subagent(block) = entry {
                        if block.id == id {
                            block.name = name.clone();
                            block.model = model.clone();
                            block.task = task.clone();
                            block.readonly = readonly;
                            block.background = background;
                            block.status = status;
                            if let Some(summary) = &summary {
                                block.summary = Some(summary.clone());
                                block.duration = Some(block.started_at.elapsed());
                            } else if status.is_finished() {
                                block.duration = Some(block.started_at.elapsed());
                            }
                            updated = true;
                            break;
                        }
                    }
                }
                if !updated {
                    let finished = status.is_finished();
                    self.entries.push(ChatEntry::Subagent(SubagentBlock {
                        id: id.clone(),
                        name,
                        model,
                        task,
                        readonly,
                        background,
                        status,
                        summary,
                        expanded: false,
                        started_at: Instant::now(),
                        duration: finished.then_some(Duration::ZERO),
                        tool_count: 0,
                        last_activity: None,
                    }));
                    self.focused_block = Some(id);
                }
                self.follow_tail = true;
            }
            AgentEvent::Undone { paths } => {
                self.seal_streams();
                self.busy = false;
                self.entries.push(ChatEntry::Notice(format!(
                    "undone: {}",
                    paths.join(", ")
                )));
                self.follow_tail = true;
            }
            AgentEvent::PermissionModeChanged { mode } => {
                self.auto_approve_session = false;
                self.permission_mode = mode;
            }
            AgentEvent::TodosUpdated { lines } => {
                self.seal_streams();
                // First todos open the pinned panel by themselves; the panel
                // already shows the list, so narrating every update into the
                // chat would just duplicate it.
                let first_todos = self.todo_lines.is_empty() && !lines.is_empty();
                self.todo_lines = lines.clone();
                if lines.is_empty() {
                    self.todos_open = false;
                } else if first_todos {
                    self.todos_open = true;
                }
                if !self.todos_open {
                    let text = if lines.is_empty() {
                        "todo list is empty".to_string()
                    } else {
                        lines.join("\n")
                    };
                    self.entries.push(ChatEntry::Notice(text));
                    self.follow_tail = true;
                }
            }
            AgentEvent::Compacted { summary, removed } => {
                self.seal_streams();
                self.entries.push(ChatEntry::Pruned { removed, summary });
            }
            AgentEvent::AutoCompacting { percent } => {
                self.set_footer(
                    format!("context compaction… {percent}%"),
                    FooterTone::Working,
                    Some(Duration::from_secs(30)),
                );
            }
            AgentEvent::AutoCompacted { removed } => {
                self.set_footer(
                    format!("context compaction: {removed} messages summarized"),
                    FooterTone::Info,
                    Some(Duration::from_secs(5)),
                );
            }
            AgentEvent::SessionStarted { id } => {
                self.session_id = Some(id);
            }
            AgentEvent::SessionTitled { title } => {
                self.session_title = Some(title.clone());
                self.entries
                    .push(ChatEntry::Notice(format!("session titled: {title}")));
                self.follow_tail = true;
            }
            AgentEvent::Notice(message) => {
                self.seal_streams();
                self.entries.push(ChatEntry::Notice(message));
                self.follow_tail = true;
            }
            AgentEvent::Error(message) => {
                self.seal_streams();
                if let Some(recovery) = self.detect_unsupported_effort(&message) {
                    let failed = recovery.failed.as_str().to_string();
                    let suggestion = recovery
                        .suggestion
                        .as_ref()
                        .map_or("auto", |effort| effort.as_str())
                        .to_string();
                    self.pending_effort_recovery = Some(recovery);
                    self.set_footer(
                        format!(
                            "Unsupported thinking effort '{failed}' rejected by the model · press f to fall back to {suggestion}"
                        ),
                        FooterTone::Error,
                        Some(Duration::from_secs(30)),
                    );
                } else {
                    self.set_footer(message.clone(), FooterTone::Error, Some(Duration::from_secs(15)));
                }
                self.entries.push(ChatEntry::Error(message));
            }
            AgentEvent::TurnDone => {
                self.seal_streams();
                self.busy = false;
                self.stop_armed = false;
                self.stop_deadline = None;
            }
        }
    }

    pub fn handle_key(&mut self, code: KeyCode, modifiers: KeyModifiers) -> Action {
        if Self::is_quit(code, modifiers) {
            return Action::Quit;
        }

        if let Some(overlay) = self.overlay.take() {
            let (next, action) = self.handle_overlay(overlay, code, modifiers);
            self.overlay = next;
            return action;
        }

        if self.pending_approval.is_some() {
            return self.handle_approval_key(code, modifiers);
        }

        if self.pending_question.is_some() {
            return self.handle_question_key(code, modifiers);
        }

        // Unsupported-effort recovery: `f` on an empty prompt falls back to
        // the suggested advertised effort (still applied through the normal
        // SetThinking path so the provider restart persists it).
        if self.pending_effort_recovery.is_some()
            && self.input.is_empty()
            && !modifiers.contains(KeyModifiers::CONTROL | KeyModifiers::ALT)
            && code == KeyCode::Char('f')
        {
            let recovery = self.pending_effort_recovery.take().unwrap();
            let suggestion = recovery.suggestion.clone();
            self.set_thinking_effort(suggestion.clone());
            return Action::SetThinking(suggestion);
        }

        // Alt+I opens the inspector from the composer (Ctrl+I is Tab in
        // most terminals, so it cannot be used reliably).
        if modifiers.contains(KeyModifiers::ALT)
            && !modifiers.contains(KeyModifiers::CONTROL)
            && matches!(code, KeyCode::Char('i' | 'I'))
        {
            self.open_inspector();
            return Action::None;
        }

        if self.pending_question.is_none() && self.slash_menu_visible() {
            if self.effort_argument_query().is_some() {
                match code {
                    KeyCode::Up => {
                        self.slash_selected = self.slash_selected.saturating_sub(1);
                        return Action::None;
                    }
                    KeyCode::Down => {
                        let count = self.effort_suggestions().len();
                        if count > 0 {
                            self.slash_selected = (self.slash_selected + 1).min(count - 1);
                        }
                        return Action::None;
                    }
                    KeyCode::Tab => {
                        let selected = self.slash_selected();
                        return self.apply_effort_suggestion(selected, false);
                    }
                    KeyCode::Enter => {
                        let selected = self.slash_selected();
                        return self.apply_effort_suggestion(selected, true);
                    }
                    KeyCode::Esc => {
                        self.slash_dismissed = true;
                        return Action::None;
                    }
                    _ => {}
                }
            }
            match code {
                KeyCode::Up => {
                    self.slash_selected = self.slash_selected.saturating_sub(1);
                    return Action::None;
                }
                KeyCode::Down => {
                    let count = self.slash_matches().len();
                    if count > 0 {
                        self.slash_selected = (self.slash_selected + 1).min(count - 1);
                    }
                    return Action::None;
                }
                KeyCode::Tab | KeyCode::Enter => {
                    if let Some(command) = self.slash_matches().get(self.slash_selected) {
                        let command = (*command).to_string();
                        self.input.take();
                        self.slash_dismissed = false;
                        return Action::Submit(command);
                    }
                }
                KeyCode::Esc => {
                    self.slash_dismissed = true;
                    return Action::None;
                }
                _ => {}
            }
        }

        if self.pending_question.is_none() && self.mention_menu_visible() {
            match code {
                KeyCode::Up => {
                    self.mention_selected = self.mention_selected.saturating_sub(1);
                    return Action::None;
                }
                KeyCode::Down => {
                    let count = self.mention_matches().len();
                    if count > 0 {
                        self.mention_selected = (self.mention_selected + 1).min(count - 1);
                    }
                    return Action::None;
                }
                KeyCode::Tab | KeyCode::Enter => {
                    let selected = self.mention_selected;
                    self.apply_mention(selected);
                    return Action::None;
                }
                KeyCode::Esc => {
                    self.mention_dismissed = true;
                    return Action::None;
                }
                _ => {}
            }
        }

        if code == KeyCode::Esc && self.busy {
            if self.stop_armed
                && self.stop_deadline.is_some_and(|deadline| Instant::now() < deadline)
            {
                self.stop_armed = false;
                self.stop_deadline = None;
                return Action::Cancel;
            }
            self.stop_armed = true;
            self.stop_deadline = Some(Instant::now() + Duration::from_millis(1_800));
            return Action::None;
        }
        self.stop_armed = false;
        self.stop_deadline = None;

        if modifiers.contains(KeyModifiers::CONTROL) {
            return match code {
                KeyCode::Char('d') => Action::Quit,
                KeyCode::Char('u') => {
                    self.input.clear();
                    Action::None
                }
                KeyCode::Char('e') => self.cycle_thinking_effort(),
                KeyCode::Char('t') => {
                    self.toggle_last_block();
                    Action::None
                }
                KeyCode::Char('y') => {
                    self.copy_selection();
                    Action::None
                }
                KeyCode::Char('o') => {
                    if !self.todo_lines.is_empty() {
                        self.todos_open = !self.todos_open;
                    }
                    Action::None
                }
                KeyCode::Char('b') => {
                    self.cycle_block(1);
                    Action::None
                }
                _ => Action::None,
            };
        }

        match code {
            KeyCode::Enter if modifiers.contains(KeyModifiers::SHIFT) => {
                self.input.newline();
                self.slash_dismissed = false;
                Action::None
            }
            KeyCode::Enter => {
                self.slash_dismissed = false;
                Action::Submit(self.input.take())
            }
            KeyCode::BackTab => {
                self.cycle_permission_mode();
                Action::SetPermissionMode(self.permission_mode)
            }
            // `?` opens the shortcuts only while the prompt is empty; once
            // there is a draft it is an ordinary character.
            KeyCode::Char('?') if self.input.is_empty() => {
                self.overlay = Some(Overlay::Shortcuts);
                Action::None
            }
            KeyCode::Char(character) => {
                self.input.insert(character);
                self.slash_dismissed = false;
                self.slash_selected = 0;
                self.mention_dismissed = false;
                self.mention_selected = 0;
                Action::None
            }
            KeyCode::Backspace => {
                self.input.backspace();
                self.slash_dismissed = false;
                self.slash_selected = 0;
                self.mention_dismissed = false;
                self.mention_selected = 0;
                Action::None
            }
            KeyCode::Delete => {
                self.input.delete();
                Action::None
            }
            KeyCode::Left => {
                self.input.move_left();
                Action::None
            }
            KeyCode::Right => {
                self.input.move_right();
                Action::None
            }
            KeyCode::Up => {
                self.input.move_up();
                Action::None
            }
            KeyCode::Down => {
                self.input.move_down();
                Action::None
            }
            KeyCode::Home => {
                self.input.home();
                Action::None
            }
            KeyCode::End => {
                self.input.end();
                Action::None
            }
            KeyCode::PageUp => Action::Scroll(-self.page_step()),
            KeyCode::PageDown => Action::Scroll(self.page_step()),
            KeyCode::Tab => {
                self.cycle_block(1);
                Action::None
            }
            // Esc backs out one step at a time: a draft first, then Gonka Code.
            KeyCode::Esc => {
                if self.input.is_empty() {
                    Action::Quit
                } else {
                    self.input.clear();
                    Action::None
                }
            }
            _ => Action::None,
        }
    }

    /// Ctrl+C leaves from every screen, popups and approvals included.
    fn is_quit(code: KeyCode, modifiers: KeyModifiers) -> bool {
        modifiers.contains(KeyModifiers::CONTROL)
            && matches!(code, KeyCode::Char(character) if character.eq_ignore_ascii_case(&'c'))
    }

    /// Keys for the inline approval panel. Arrows move between the four
    /// choices; Enter confirms. Choosing "Deny for a reason" switches the
    /// panel into a small text editor.
    fn handle_approval_key(&mut self, code: KeyCode, modifiers: KeyModifiers) -> Action {
        // Ctrl/Alt chords are not approval choices; letting them match here
        // would make Ctrl+A approve for the session, Ctrl+N deny, and so on.
        if modifiers.contains(KeyModifiers::CONTROL) || modifiers.contains(KeyModifiers::ALT) {
            return Action::None;
        }
        if let Some(reason) = self.approval_reason.as_mut() {
            match code {
                KeyCode::Enter if !modifiers.contains(KeyModifiers::SHIFT) => {
                    let text = reason.take();
                    return self.finish_denial(Some(text));
                }
                KeyCode::Esc => {
                    self.approval_reason = None;
                    self.approval_selected = 3;
                }
                KeyCode::Char(character) => reason.insert(character),
                KeyCode::Backspace => reason.backspace(),
                KeyCode::Delete => reason.delete(),
                KeyCode::Left => reason.move_left(),
                KeyCode::Right => reason.move_right(),
                KeyCode::Up => reason.move_up(),
                KeyCode::Down => reason.move_down(),
                KeyCode::Home => reason.home(),
                KeyCode::End => reason.end(),
                _ => {}
            }
            return Action::None;
        }

        match code {
            KeyCode::Up | KeyCode::Left => {
                self.approval_selected = self.approval_selected.saturating_sub(1);
                Action::None
            }
            KeyCode::Down | KeyCode::Right => {
                self.approval_selected = (self.approval_selected + 1).min(3);
                Action::None
            }
            KeyCode::Enter => self.confirm_approval(self.approval_selected),
            KeyCode::Char(character) => match character.to_ascii_lowercase() {
                'y' | 'e' => self.confirm_approval(0),
                'a' => self.confirm_approval(1),
                'n' | 'h' => self.confirm_approval(2),
                'd' | 'r' => self.confirm_approval(3),
                _ => Action::None,
            },
            KeyCode::Esc => self.confirm_approval(2),
            _ => Action::None,
        }
    }

    /// Questions use the same inline selection flow as approvals. Typing a
    /// non-numeric character starts a separate free-text editor immediately.
    fn handle_question_key(&mut self, code: KeyCode, modifiers: KeyModifiers) -> Action {
        if modifiers.contains(KeyModifiers::CONTROL) || modifiers.contains(KeyModifiers::ALT) {
            return Action::None;
        }
        if let Some(answer) = self.question_answer.as_mut() {
            match code {
                KeyCode::Enter if !modifiers.contains(KeyModifiers::SHIFT) => {
                    if !answer.text().trim().is_empty() {
                        return self.confirm_question(self.question_selected);
                    }
                }
                KeyCode::Esc => {
                    if self.pending_question.as_ref().is_some_and(|q| !q.options.is_empty()) {
                        self.question_answer = None;
                    } else {
                        self.pending_question = None;
                        self.question_answer = None;
                        return Action::Cancel;
                    }
                }
                KeyCode::Char(character) => answer.insert(character),
                KeyCode::Backspace => answer.backspace(),
                KeyCode::Delete => answer.delete(),
                KeyCode::Left => answer.move_left(),
                KeyCode::Right => answer.move_right(),
                KeyCode::Up => answer.move_up(),
                KeyCode::Down => answer.move_down(),
                KeyCode::Home => answer.home(),
                KeyCode::End => answer.end(),
                _ => {}
            }
            return Action::None;
        }
        let count = self.pending_question.as_ref().map_or(0, |q| q.options.len());
        match code {
            KeyCode::Up | KeyCode::Left => {
                self.question_selected = self.question_selected.saturating_sub(1);
                Action::None
            }
            KeyCode::Down | KeyCode::Right => {
                self.question_selected = (self.question_selected + 1).min(count);
                Action::None
            }
            KeyCode::Enter => self.confirm_question(self.question_selected),
            KeyCode::Char(digit) if digit.is_ascii_digit() => {
                let index = digit.to_digit(10).unwrap_or(0) as usize;
                if (1..=count).contains(&index) {
                    self.confirm_question(index - 1)
                } else {
                    self.question_selected = count;
                    self.question_answer = Some(InputEditor::from_text(digit.to_string()));
                    Action::None
                }
            }
            KeyCode::Char(character) => {
                self.question_selected = count;
                self.question_answer = Some(InputEditor::from_text(character.to_string()));
                Action::None
            }
            KeyCode::Esc => {
                self.pending_question = None;
                self.question_selected = 0;
                Action::Cancel
            }
            _ => Action::None,
        }
    }

    fn confirm_question(&mut self, choice: usize) -> Action {
        let Some(question) = self.pending_question.as_ref() else {
            return Action::None;
        };
        if choice < question.options.len() && self.question_answer.is_none() {
            let text = question.options[choice].clone();
            let id = question.id.clone();
            self.pending_question = None;
            self.question_selected = 0;
            return Action::Answer { id, text };
        }
        if let Some(answer) = self.question_answer.as_ref() {
            let text = answer.text();
            if !text.trim().is_empty() {
                let id = question.id.clone();
                self.pending_question = None;
                self.question_answer = None;
                self.question_selected = 0;
                return Action::Answer { id, text };
            }
        } else {
            self.question_selected = question.options.len();
            self.question_answer = Some(InputEditor::default());
        }
        Action::None
    }

    fn confirm_approval(&mut self, choice: usize) -> Action {
        let Some(request) = self.pending_approval.clone() else {
            return Action::None;
        };
        match choice {
            0 => {
                self.pending_approval = None;
                self.approval_selected = 0;
                Action::Approve {
                    id: request.id,
                    allowed: true,
                    reason: None,
                }
            }
            1 => {
                self.auto_approve_session = true;
                self.pending_approval = None;
                self.approval_selected = 0;
                Action::Approve {
                    id: request.id,
                    allowed: true,
                    reason: None,
                }
            }
            2 => self.finish_denial(None),
            _ => {
                self.approval_reason = Some(InputEditor::default());
                self.approval_selected = 3;
                Action::None
            }
        }
    }

    fn finish_denial(&mut self, reason: Option<String>) -> Action {
        let Some(request) = self.pending_approval.take() else {
            return Action::None;
        };
        self.approval_selected = 0;
        self.approval_reason = None;
        Action::Approve {
            id: request.id,
            allowed: false,
            reason: reason.filter(|reason| !reason.trim().is_empty()),
        }
    }

    fn cycle_permission_mode(&mut self) {
        if self.auto_approve_session {
            self.auto_approve_session = false;
            self.permission_mode = PermissionMode::Ask;
        } else {
            self.permission_mode = self.permission_mode.next();
        }
    }

    pub fn set_footer(
        &mut self,
        text: impl Into<String>,
        tone: FooterTone,
        ttl: Option<Duration>,
    ) {
        self.footer = Some(FooterStatus {
            text: text.into(),
            tone,
            expires_at: ttl.map(|duration| Instant::now() + duration),
        });
    }

    pub fn footer_status(&self) -> Option<FooterStatus> {
        if let Some(status) = &self.footer {
            if status.expires_at.map_or(true, |deadline| Instant::now() < deadline) {
                let mut status = status.clone();
                if status.tone == FooterTone::Working {
                    status.text = format!("{} {}", self.spinner(), status.text);
                }
                return Some(status);
            }
        }
        (self.provider == "not connected").then(|| FooterStatus {
            text: "No provider connected · /model connects and saves a provider".to_string(),
            tone: FooterTone::Info,
            expires_at: None,
        })
    }

    pub fn tick(&mut self) {
        self.animation_frame = self.animation_frame.wrapping_add(1);
        if self
            .footer
            .as_ref()
            .and_then(|status| status.expires_at)
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            self.footer = None;
            // The recovery hint lives in that footer; let it expire with it.
            self.pending_effort_recovery = None;
        }
        if self
            .stop_deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            self.stop_armed = false;
            self.stop_deadline = None;
        }
    }

    pub fn spinner(&self) -> &'static str {
        SPINNER[(self.animation_frame % SPINNER.len() as u64) as usize]
    }

    pub fn slash_menu_visible(&self) -> bool {
        if self.slash_dismissed || self.overlay.is_some() {
            return false;
        }
        let text = self.input.text();
        if !text.starts_with('/') {
            return false;
        }
        if text.contains(char::is_whitespace) {
            // Past the command comes its argument: `/effort <value>` shows
            // effort completion instead of closing the menu.
            self.effort_argument_query().is_some() && !self.effort_suggestions().is_empty()
        } else {
            true
        }
    }

    pub fn slash_matches(&self) -> Vec<&'static str> {
        let input = self.input.text();
        SLASH_COMMANDS
            .iter()
            .map(|(command, _)| *command)
            .filter(|command| command.starts_with(&input))
            .collect()
    }

    /// `("/effort", "xh")` when the composer holds `/effort <prefix>` (or
    /// `/thinking <prefix>`) with a single-token prefix.
    pub fn effort_argument_query(&self) -> Option<(String, String)> {
        let text = self.input.text();
        let whitespace = text.find(char::is_whitespace)?;
        let (command, rest) = text.split_at(whitespace);
        if command != "/effort" && command != "/thinking" {
            return None;
        }
        let prefix = rest.trim();
        if prefix.contains(char::is_whitespace) {
            return None;
        }
        Some((command.to_string(), prefix.to_string()))
    }

    /// Effort rows matching the typed `/effort` argument prefix: every
    /// effort the picker would show (fetched model-specific ones included),
    /// filtered by wire value or label prefix.
    pub fn effort_suggestions(&self) -> Vec<ThinkingEffortRow> {
        let Some((_, prefix)) = self.effort_argument_query() else {
            return Vec::new();
        };
        let needle = prefix.to_ascii_lowercase();
        self.thinking_rows()
            .into_iter()
            .filter(|row| {
                if needle.is_empty() {
                    return true;
                }
                let value = row
                    .effort
                    .as_ref()
                    .map_or("auto", |effort| effort.as_str());
                value.to_ascii_lowercase().starts_with(&needle)
                    || row.label.to_ascii_lowercase().starts_with(&needle)
            })
            .collect()
    }

    fn completion_len(&self) -> usize {
        if self.effort_argument_query().is_some() {
            self.effort_suggestions().len()
        } else {
            self.slash_matches().len()
        }
    }

    /// Applies the `index`-th `/effort` suggestion: rewrites the composer
    /// to `/effort <value>` and, with `submit`, sends it (Enter/click) or
    /// just completes it and dismisses the menu (Tab).
    fn apply_effort_suggestion(&mut self, index: usize, submit: bool) -> Action {
        let Some((command, _)) = self.effort_argument_query() else {
            return Action::None;
        };
        let suggestions = self.effort_suggestions();
        let Some(row) = suggestions.get(index) else {
            return Action::None;
        };
        let value = row
            .effort
            .as_ref()
            .map_or("auto", |effort| effort.as_str())
            .to_string();
        self.input.take();
        for character in format!("{command} {value}").chars() {
            self.input.insert(character);
        }
        self.slash_selected = 0;
        if submit {
            self.slash_dismissed = false;
            Action::Submit(self.input.take())
        } else {
            self.slash_dismissed = true;
            Action::None
        }
    }

    /// Active @mention query at the cursor (Some("src/ma") for "@src/ma").
    /// The '@' must start the prompt or follow whitespace, and no whitespace
    /// may follow it yet.
    pub fn mention_query(&self) -> Option<String> {
        let text = self.input.text();
        let before: String = text.chars().take(self.input.cursor_pos()).collect();
        let at = before.rfind('@')?;
        let prefix_ok =
            at == 0 || before[..at].chars().last().is_some_and(char::is_whitespace);
        if !prefix_ok {
            return None;
        }
        let query = &before[at + 1..];
        if query.chars().any(char::is_whitespace) {
            return None;
        }
        Some(query.to_string())
    }

    /// Workspace files matching the active mention query (built once, cached).
    pub fn mention_matches(&mut self) -> Vec<String> {
        let Some(query) = self.mention_query() else {
            return Vec::new();
        };
        if self.mention_files.is_none() {
            self.mention_files = Some(collect_workspace_files(Path::new(&self.workspace)));
        }
        let needle = query.to_ascii_lowercase();
        self.mention_files
            .as_ref()
            .unwrap()
            .iter()
            .filter(|path| needle.is_empty() || path.to_ascii_lowercase().contains(&needle))
            .cloned()
            .collect()
    }

    pub fn mention_menu_visible(&mut self) -> bool {
        !self.mention_dismissed
            && self.overlay.is_none()
            && self.pending_approval.is_none()
            && self.pending_question.is_none()
            && self.mention_query().is_some()
            && !self.mention_matches().is_empty()
    }

    pub fn mention_selected_clamped(&self, len: usize) -> usize {
        self.mention_selected.min(len.saturating_sub(1))
    }

    fn apply_mention(&mut self, index: usize) {
        let Some(query) = self.mention_query() else {
            return;
        };
        let Some(path) = self.mention_matches().get(index).cloned() else {
            return;
        };
        for _ in 0..query.chars().count() + 1 {
            self.input.backspace();
        }
        for character in format!("@{path}").chars() {
            self.input.insert(character);
        }
        if self.input.cursor_pos() >= self.input.len_chars() {
            self.input.insert(' ');
        }
        self.mention_selected = 0;
    }

    pub fn slash_selected(&self) -> usize {
        self.slash_selected
            .min(self.completion_len().saturating_sub(1))
    }

    pub fn open_models(&mut self) {
        let profiles = Connection::profiles_global();
        self.overlay = Some(Overlay::Models(if profiles.is_empty() {
            ModelModal::Providers { selected: 0, query: None }
        } else {
            ModelModal::Profiles { profiles, selected: 0, query: None }
        }));
    }

    pub fn open_model_catalogue(&mut self, active: Option<&Connection>) {
        self.open_model_catalogue_with_profiles(active, Connection::profiles_global());
    }

    fn open_model_catalogue_with_profiles(
        &mut self,
        active: Option<&Connection>,
        mut profiles: Vec<Connection>,
    ) {
        let uses_builtin = |connection: &Connection| connection.kind == ProviderKind::GonkaCode;
        let saved_builtin = profiles.iter().position(uses_builtin);
        let connection = active
            .filter(|connection| uses_builtin(connection))
            .cloned()
            .or_else(|| saved_builtin.map(|index| profiles[index].clone()))
            .unwrap_or_else(|| Connection::gonka_code(None));
        if let Some(index) = saved_builtin {
            profiles.remove(index);
        }
        if profiles.is_empty() {
            let models = connection.bundled_models().expect("Gonka Code has built-in models");
            self.open_model_list(connection, models);
        } else {
            profiles.insert(0, connection);
            self.overlay = Some(Overlay::Models(ModelModal::Profiles {
                profiles,
                selected: 0,
                query: None,
            }));
        }
    }

    pub fn open_mcp(&mut self, rows: Vec<gonka_core::mcp::ServerRow>, add: bool) {
        self.overlay = Some(Overlay::Mcp(McpModal {
            rows,
            selected: 0,
            input: add.then(InputEditor::default),
        }));
    }

    pub fn update_mcp_rows(&mut self, rows: Vec<gonka_core::mcp::ServerRow>, login: Option<&str>) {
        if let Some(Overlay::Mcp(modal)) = &mut self.overlay {
            let previous = modal.selected.checked_sub(1).and_then(|index| modal.rows.get(index));
            modal.selected = rows.iter().position(|row| {
                login.is_some_and(|link| row.login_url.as_deref() == Some(link))
                    || (login.is_none() && previous.is_some_and(|old| old.url == row.url))
            }).map_or(0, |index| index + 1);
            modal.rows = rows;
        }
    }

    pub fn open_welcome(&mut self) {
        self.overlay = Some(Overlay::Welcome(WelcomeModal { selected: 0 }));
    }

    fn allocate_model_fetch(&mut self) -> u64 {
        self.model_fetch_seq = self.model_fetch_seq.wrapping_add(1);
        if self.model_fetch_seq == 0 {
            self.model_fetch_seq = 1;
        }
        self.pending_model_fetch = Some(self.model_fetch_seq);
        self.model_fetch_seq
    }

    fn allocate_catalogue_fetch(&mut self) -> u64 {
        self.catalogue_fetch_seq = self.catalogue_fetch_seq.wrapping_add(1);
        if self.catalogue_fetch_seq == 0 {
            self.catalogue_fetch_seq = 1;
        }
        self.pending_catalogue_fetch = Some(self.catalogue_fetch_seq);
        self.catalogue_fetch_seq
    }

    /// Opens the loading modal for a model fetch and returns the unique
    /// request id the eventual response must carry back.
    pub fn start_model_fetch(&mut self, connection: Connection) -> u64 {
        let request_id = self.allocate_model_fetch();
        self.overlay = Some(Overlay::Models(ModelModal::Loading { connection }));
        request_id
    }

    /// Picker rows for the current model: the fetched supported efforts
    /// (when the provider advertised any for this model) plus everything
    /// else that must stay visible. See [`build_thinking_rows`].
    pub fn thinking_rows(&self) -> Vec<ThinkingEffortRow> {
        build_thinking_rows(
            self.effective_supported_efforts(),
            &self.model,
            self.thinking_effort.as_ref(),
        )
    }

    /// Advertised efforts valid for the current model (empty when none
    /// were fetched/seeded for exactly this model).
    pub fn effective_supported_efforts(&self) -> &[ThinkingEffort] {
        if self.supported_efforts_model.as_deref() == Some(self.model.as_str()) {
            &self.supported_thinking_efforts
        } else {
            &[]
        }
    }

    /// Detects a provider rejection that looks like "this thinking effort
    /// is not supported" for the currently selected effort, and picks the
    /// advertised effort to fall back to. Conservative on purpose: the
    /// message must mention an effort, look like a rejection, and the
    /// failed effort must not be one the model itself advertised.
    fn detect_unsupported_effort(&self, message: &str) -> Option<PendingEffortRecovery> {
        let failed = self.thinking_effort.clone()?;
        let lower = message.to_ascii_lowercase();
        let mentions_effort = lower.contains("reasoning_effort")
            || lower.contains("reasoning effort")
            || lower.contains("thinking_effort")
            || lower.contains("thinking effort")
            || lower.contains("effort");
        if !mentions_effort {
            return None;
        }
        let rejected = [
            "unsupported",
            "not supported",
            "invalid",
            "unrecognized",
            "unknown",
            "not allowed",
            "bad request",
            "http 400",
            "status 400",
            ": 400",
        ]
        .iter()
        .any(|needle| lower.contains(needle));
        if !rejected {
            return None;
        }
        let supported = self.effective_supported_efforts();
        if !supported.is_empty()
            && supported
                .iter()
                .any(|effort| effort.canonical() == failed.canonical())
        {
            return None;
        }
        let suggestion = if supported.is_empty() {
            None // Auto: stop sending an explicit effort at all.
        } else if let Some(high) = supported
            .iter()
            .find(|effort| effort.canonical() == "high")
        {
            Some(high.clone())
        } else {
            supported
                .iter()
                .filter(|effort| effort.is_builtin())
                .max_by_key(|effort| effort_rank(&effort.canonical()))
                .cloned()
                .or_else(|| supported.first().cloned())
        };
        Some(PendingEffortRecovery {
            failed,
            suggestion,
        })
    }

    pub fn open_thinking(&mut self) {
        let rows = self.thinking_rows();
        let selected = thinking_row_index(&rows, self.thinking_effort.as_ref());
        let fetched = self
            .supported_efforts_model
            .as_deref()
            .is_some_and(|model| model == self.model.as_str())
            && !self.supported_thinking_efforts.is_empty();
        self.overlay = Some(Overlay::Thinking(ThinkingModal {
            selected,
            rows,
            loading: self.pending_thinking_fetch.is_some(),
            fetched,
            fetched_at: fetched.then_some(self.supported_efforts_fetched_at).flatten(),
        }));
    }

    /// Starts a supported-efforts fetch for the current model and returns
    /// the request id the response must carry back. Opening `/thinking`
    /// while the fetch runs shows the built-in rows with a loading note;
    /// the rows are rebuilt in place when the response lands.
    pub fn begin_thinking_fetch(&mut self) -> u64 {
        self.thinking_fetch_seq = self.thinking_fetch_seq.wrapping_add(1);
        if self.thinking_fetch_seq == 0 {
            self.thinking_fetch_seq = 1;
        }
        self.pending_thinking_fetch = Some(self.thinking_fetch_seq);
        if let Some(Overlay::Thinking(modal)) = &mut self.overlay {
            modal.loading = true;
        }
        self.thinking_fetch_seq
    }

    /// Applies a supported-efforts response. Returns true only when the
    /// response belonged to the pending fetch *and* the thinking picker is
    /// still on screen, so a stale or already-closed fetch can update the
    /// cache quietly without disturbing a newer modal.
    pub fn finish_thinking_fetch_for(
        &mut self,
        request_id: u64,
        model: String,
        result: Result<Vec<ThinkingEffort>, String>,
    ) -> bool {
        if self.pending_thinking_fetch != Some(request_id) {
            return false;
        }
        self.pending_thinking_fetch = None;
        if let Ok(efforts) = result {
            self.supported_thinking_efforts = efforts;
            self.supported_efforts_model = Some(model);
            self.supported_efforts_fetched_at = Some(unix_now_secs());
        } else if self.supported_efforts_model.as_deref() != Some(model.as_str()) {
            // Keep a still-valid cache for this model; drop a stale one
            // fetched for a previous model so built-ins are used instead.
            self.supported_thinking_efforts.clear();
            self.supported_efforts_model = None;
            self.supported_efforts_fetched_at = None;
        }
        let modal_open = matches!(self.overlay, Some(Overlay::Thinking(_)));
        if !modal_open {
            return false;
        }
        let preserved: Option<ThinkingEffort> = match &self.overlay {
            Some(Overlay::Thinking(modal)) => modal
                .rows
                .get(modal.selected)
                .and_then(|row| row.effort.clone()),
            _ => None,
        };
        let rows = self.thinking_rows();
        let selected = preserved
            .as_ref()
            .and_then(|effort| thinking_row_index_of(&rows, Some(effort)))
            .unwrap_or_else(|| thinking_row_index(&rows, self.thinking_effort.as_ref()));
        let fetched = self
            .supported_efforts_model
            .as_deref()
            .is_some_and(|cached| cached == self.model.as_str())
            && !self.supported_thinking_efforts.is_empty();
        let fetched_at = fetched.then_some(self.supported_efforts_fetched_at).flatten();
        if let Some(Overlay::Thinking(modal)) = &mut self.overlay {
            modal.selected = selected;
            modal.rows = rows;
            modal.fetched = fetched;
            modal.fetched_at = fetched_at;
            modal.loading = false;
        }
        true
    }

    pub fn open_sessions(&mut self, entries: Vec<SessionSummary>) {
        self.open_sessions_with_query(entries, None);
    }

    pub fn open_sessions_with_query(&mut self, entries: Vec<SessionSummary>, query: Option<String>) {
        self.overlay = Some(Overlay::Sessions(SessionsModal {
            entries,
            selected: 0,
            rename_input: None,
            delete_armed: false,
            query,
            transfer: None,
        }));
    }

    pub fn open_model_list(&mut self, connection: Connection, models: Vec<ModelInfo>) {
        let selected = models
            .iter()
            .position(|model| model.id == connection.model)
            .unwrap_or(0);
        self.overlay = Some(Overlay::Models(ModelModal::Models {
            connection,
            models,
            selected,
            manual: false,
            manual_input: InputEditor::default(),
            query: None,
            error: None,
        }));
    }

    pub fn open_git(&mut self, modal: GitModal) {
        self.overlay = Some(Overlay::Git(modal));
    }

    pub fn open_checkpoints(&mut self, entries: Vec<CheckpointInfo>) {
        self.overlay = Some(Overlay::Checkpoints(CheckpointsModal {
            entries,
            selected: 0,
        }));
    }

    pub fn open_inspector(&mut self) {
        self.inspector_scroll = 0;
        self.overlay = Some(Overlay::Inspector);
    }

    /// Inspector panel lines at `width`: provider/model/effort, session,
    /// permission mode, context and cost, advertised efforts, todos, and
    /// pending prompts — everything known about the current run in one
    /// scrollable place. Values wrap under their label column.
    pub fn render_inspector(&self, width: u16) -> Vec<Line<'static>> {
        let width = (width as usize).max(24);
        let mut lines: Vec<Line<'static>> = Vec::new();
        inspector_heading(&mut lines, "Connection");
        inspector_kv(&mut lines, "Provider", &self.provider, width);
        inspector_kv(&mut lines, "Model", &self.model, width);
        lines.push(Line::from(vec![
            Span::styled(format!("{:<13}", "Effort"), Style::default().fg(DIM)),
            Span::styled(
                self.effort_label(),
                Style::default()
                    .fg(self.effort_color())
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
        inspector_kv(
            &mut lines,
            "Workspace",
            if self.workspace.is_empty() { "—" } else { &self.workspace },
            width,
        );
        inspector_heading(&mut lines, "Session");
        inspector_kv(
            &mut lines,
            "Mode",
            &format!(
                "{}{}",
                self.permission_mode_text(),
                if self.busy { " · working" } else { "" }
            ),
            width,
        );
        inspector_kv(
            &mut lines,
            "Session",
            &match (&self.session_id, &self.session_title) {
                (Some(id), Some(title)) => format!("{id} · {title}"),
                (Some(id), None) => id.clone(),
                (None, _) => "in-memory (sessions disabled)".to_string(),
            },
            width,
        );
        inspector_kv(
            &mut lines,
            "Context",
            &format!(
                "{} tokens · repo map {} tokens",
                self.context_window, self.repo_map_tokens
            ),
            width,
        );
        if let Some(cost) = &self.cost {
            inspector_kv(
                &mut lines,
                "Cost",
                &format!(
                    "${:.4} this session · {} in / {} out tokens",
                    cost.session_usd, cost.input_tokens, cost.output_tokens
                ),
                width,
            );
        }
        inspector_kv(
            &mut lines,
            "Transcript",
            &format!("{} entries", self.entries.len()),
            width,
        );
        if let Some(approval) = &self.pending_approval {
            inspector_kv(
                &mut lines,
                "Pending",
                &format!("approval needed: {}", approval.tool),
                width,
            );
        } else if self.pending_question.is_some() {
            inspector_kv(&mut lines, "Pending", "question awaiting an answer", width);
        }
        let supported = self.effective_supported_efforts();
        if !supported.is_empty() {
            lines.push(Line::from(""));
            inspector_heading(&mut lines, "Supported efforts");
            let names: Vec<String> = supported
                .iter()
                .map(|effort| effort.display_name())
                .collect();
            inspector_kv(&mut lines, "Advertised", &names.join(", "), width);
            if let Some(fetched_at) = self.supported_efforts_fetched_at {
                let elapsed = unix_now_secs().saturating_sub(fetched_at);
                let age = if elapsed < 60 {
                    "just now".to_string()
                } else if elapsed < 3_600 {
                    format!("{}m ago", elapsed / 60)
                } else if elapsed < 86_400 {
                    format!("{}h ago", elapsed / 3_600)
                } else {
                    format!("{}d ago", elapsed / 86_400)
                };
                inspector_kv(&mut lines, "Fetched", &age, width);
            }
        }
        let subagents = self.subagent_lines();
        if !subagents.is_empty() {
            lines.push(Line::from(""));
            inspector_heading(&mut lines, "Sub-agents");
            for subagent in &subagents {
                for wrapped in wrap_inspector_text(subagent, width.saturating_sub(2).max(1)) {
                    lines.push(Line::from(Span::styled(
                        format!("  {wrapped}"),
                        Style::default().fg(TEXT),
                    )));
                }
            }
        }
        if !self.todo_lines.is_empty() {
            lines.push(Line::from(""));
            inspector_heading(&mut lines, "Todos");
            for todo in &self.todo_lines {
                for wrapped in wrap_inspector_text(todo, width.saturating_sub(2).max(1)) {
                    lines.push(Line::from(Span::styled(
                        format!("  {wrapped}"),
                        Style::default().fg(TEXT),
                    )));
                }
            }
        }
        lines
    }

    /// Applies a model-fetch response only when `request_id` is still the
    /// pending fetch and its loading modal is still on screen. A stale
    /// response (user backed out and started a newer fetch, via keyboard
    /// or click) is dropped without touching the newer modal. Returns
    /// whether the response was applied.
    pub fn finish_model_fetch_for(
        &mut self,
        request_id: u64,
        result: Result<Vec<ModelInfo>, String>,
    ) -> bool {
        if self.pending_model_fetch != Some(request_id) {
            return false;
        }
        self.pending_model_fetch = None;
        // Only clear the overlay when it is still the matching loading state;
        // taking it first would close Providers/Shortcuts on a stale result.
        let Some(Overlay::Models(ModelModal::Loading { connection })) = &self.overlay else {
            return false;
        };
        let connection = connection.clone();
        self.complete_model_fetch(connection, result);
        true
    }

    pub fn finish_model_fetch(&mut self, result: Result<Vec<String>, String>) {
        // Historical convenience path (bare model names, e.g. tests):
        // adapt it to the ModelInfo-carrying typed path.
        let result = result.map(|models| models.into_iter().map(ModelInfo::new).collect());
        if let Some(request_id) = self.pending_model_fetch {
            self.finish_model_fetch_for(request_id, result);
            return;
        }
        // Untracked loading modal (constructed directly, e.g. in tests):
        // keep the historical behaviour for that path only.
        let Some(Overlay::Models(ModelModal::Loading { connection })) = &self.overlay else {
            return;
        };
        let connection = connection.clone();
        self.complete_model_fetch(connection, result);
    }

    fn complete_model_fetch(
        &mut self,
        connection: Connection,
        result: Result<Vec<ModelInfo>, String>,
    ) {
        self.overlay = None;
        match result {
            Ok(models) => {
                self.overlay = Some(Overlay::Models(ModelModal::Models {
                    connection,
                    models,
                    selected: 0,
                    manual: false,
                    manual_input: InputEditor::default(),
                    query: None,
                    error: None,
                }));
            }
            Err(error) => {
                self.overlay = Some(Overlay::Models(ModelModal::Models {
                    connection,
                    models: Vec::new(),
                    selected: 0,
                    manual: false,
                    manual_input: InputEditor::default(),
                    query: None,
                    error: Some(error),
                }));
            }
        }
    }

    /// Applies a catalogue response only when `request_id` is still the
    /// pending catalogue fetch and that loading catalogue is still on
    /// screen; a stale response never replaces a newer loading catalogue.
    pub fn finish_catalogue_fetch_for(
        &mut self,
        request_id: u64,
        entries: Vec<CatalogueEntry>,
        errors: Vec<String>,
    ) -> bool {
        if self.pending_catalogue_fetch != Some(request_id) {
            return false;
        }
        self.pending_catalogue_fetch = None;
        self.apply_catalogue_fetch(entries, errors)
    }

    pub fn finish_catalogue_fetch(&mut self, entries: Vec<CatalogueEntry>, errors: Vec<String>) {
        if let Some(request_id) = self.pending_catalogue_fetch {
            self.finish_catalogue_fetch_for(request_id, entries, errors);
            return;
        }
        // Untracked loading catalogue (constructed directly, e.g. in
        // tests): keep the historical behaviour for that path only.
        self.apply_catalogue_fetch(entries, errors);
    }

    fn apply_catalogue_fetch(
        &mut self,
        entries: Vec<CatalogueEntry>,
        errors: Vec<String>,
    ) -> bool {
        let Some(Overlay::Models(ModelModal::Catalogue {
            entries: target,
            selected,
            loading,
            error,
            ..
        })) = &mut self.overlay
        else {
            return false;
        };
        if !*loading {
            return false;
        }
        *target = entries;
        *selected = 0;
        *loading = false;
        *error = if errors.is_empty() {
            None
        } else {
            Some(errors.join("; "))
        };
        true
    }

    pub fn handle_paste(&mut self, text: &str) {
        if let Some(overlay) = &mut self.overlay {
            match overlay {
                Overlay::Mcp(McpModal { input: Some(input), .. })
                | Overlay::Models(ModelModal::ProviderName { input, .. }) => {
                    for character in text.chars().filter(|c| *c != '\n' && *c != '\r') {
                        input.insert(character);
                    }
                }
                Overlay::Models(ModelModal::BaseUrl { input, .. }) => {
                    for character in text.chars().filter(|c| *c != '\n' && *c != '\r') {
                        input.insert(character);
                    }
                }
                Overlay::Models(ModelModal::ApiKey { input, error, .. }) => {
                    for character in text.chars().filter(|c| *c != '\n' && *c != '\r') {
                        input.insert(character);
                    }
                    *error = None;
                }
                Overlay::Models(ModelModal::Models {
                    manual: true,
                    manual_input,
                    error,
                    ..
                }) => {
                    for character in text.chars().filter(|c| *c != '\n' && *c != '\r') {
                        manual_input.insert(character);
                    }
                    *error = None;
                }
                Overlay::Models(ModelModal::Profiles { query: Some(query), selected, .. }) => {
                    for character in text.chars().filter(|c| *c != '\n' && *c != '\r') {
                        query.push(character);
                    }
                    *selected = 0;
                }
                Overlay::Models(ModelModal::Catalogue { query: Some(query), selected, .. }) => {
                    for character in text.chars().filter(|c| *c != '\n' && *c != '\r') {
                        query.push(character);
                    }
                    *selected = 0;
                }
                Overlay::Sessions(modal) => {
                    let mut input: Option<&mut InputEditor> = None;
                    if let Some(transfer) = &mut modal.transfer {
                        input = Some(match transfer {
                            SessionTransfer::Export { input, .. }
                            | SessionTransfer::Import { input } => input,
                        });
                    } else if let Some(rename) = &mut modal.rename_input {
                        input = Some(rename);
                    }
                    if let Some(input) = input {
                        for character in text.chars().filter(|c| *c != '\n' && *c != '\r') {
                            input.insert(character);
                        }
                    }
                }
                _ => {}
            }
            return;
        }
        if self.pending_question.is_some() {
            if self.question_answer.is_none() {
                self.question_selected = self.pending_question.as_ref().map_or(0, |q| q.options.len());
                self.question_answer = Some(InputEditor::default());
            }
            if let Some(answer) = self.question_answer.as_mut() {
                for character in text.chars().filter(|c| *c != '\r' && *c != '\n') {
                    answer.insert(character);
                }
            }
            return;
        }
        if self.pending_approval.is_some() {
            return;
        }
        for character in text.chars() {
            self.input.insert(character);
        }
        self.slash_dismissed = false;
        self.slash_selected = 0;
        // A paste can create, extend or end a @mention query; restart its
        // selection like ordinary typing does so a stale index can never
        // point past (or at the wrong entry of) the new matches.
        self.mention_dismissed = false;
        self.mention_selected = 0;
    }

    pub fn handle_mouse_click(&mut self, x: u16, y: u16) -> Action {
        let position = (x, y).into();
        if self.pending_question.is_some() && self.overlay.is_none() {
            let choice = self.click_targets.iter().rev().find_map(|target| {
                if target.rect.contains(position) {
                    if let ClickAction::Question { choice } = &target.action {
                        return Some(*choice);
                    }
                }
                None
            });
            return choice.map_or(Action::None, |choice| self.confirm_question(choice));
        }
        if self.overlay.is_some() && !self.modal_area.contains(position) {
            self.overlay = None;
            return Action::None;
        }
        if self.overlay.is_none() && self.slash_menu_visible() && !self.modal_area.contains(position) {
            self.slash_dismissed = true;
            return Action::None;
        }
        // While a modal is open, ignore click targets rendered underneath it.
        let modal_active = self.overlay.is_some();
        let Some(target) = self
            .click_targets
            .iter()
            .rev()
            .find(|target| {
                target.rect.contains(position)
                    && (!modal_active
                        || self
                            .modal_area
                            .contains((target.rect.x, target.rect.y).into()))
            })
        else {
            return Action::None;
        };
        match target.action.clone() {
            ClickAction::ToggleBlock(id) => {
                if self.overlay.is_none() {
                    self.toggle_block(&id);
                }
                Action::None
            }
            ClickAction::OpenShortcuts => {
                self.overlay = Some(Overlay::Shortcuts);
                Action::None
            }
            ClickAction::CloseOverlay => {
                self.overlay = None;
                Action::None
            }
            ClickAction::McpRow(index) => {
                if let Some(Overlay::Mcp(modal)) = &mut self.overlay {
                    modal.selected = index.min(modal.rows.len());
                }
                self.activate_overlay(KeyCode::Enter)
            }
            ClickAction::Command(command) => Action::Submit(command.to_string()),
            ClickAction::EffortSuggestion(index) => self.apply_effort_suggestion(index, true),
            ClickAction::Provider(index) => {
                if let Some(Overlay::Models(ModelModal::Providers { selected, .. })) =
                    &mut self.overlay
                {
                    *selected = index;
                }
                self.activate_overlay(KeyCode::Enter)
            }
            ClickAction::Broker(index) => {
                if let Some(Overlay::Models(ModelModal::Brokers { selected, .. })) =
                    &mut self.overlay
                {
                    *selected = index;
                }
                self.activate_overlay(KeyCode::Enter)
            }
            ClickAction::Welcome(index) => {
                if let Some(Overlay::Welcome(modal)) = &mut self.overlay {
                    modal.selected = index;
                }
                self.activate_overlay(KeyCode::Enter)
            }
            ClickAction::Model(index) => {
                if let Some(Overlay::Models(ModelModal::Models {
                    selected,
                    manual: false,
                    ..
                })) = &mut self.overlay
                {
                    *selected = index;
                }
                self.activate_overlay(KeyCode::Enter)
            }
            ClickAction::Session(index) => {
                if let Some(Overlay::Sessions(modal)) = &mut self.overlay {
                    modal.selected = index;
                }
                self.activate_overlay(KeyCode::Enter)
            }
            ClickAction::ToggleTodos => {
                if !self.todo_lines.is_empty() {
                    self.todos_open = !self.todos_open;
                }
                Action::None
            }
            ClickAction::Mention(index) => {
                self.mention_selected = index;
                self.apply_mention(index);
                Action::None
            }
            ClickAction::Profile(index) => {
                if let Some(Overlay::Models(ModelModal::Profiles { selected, .. })) = &mut self.overlay {
                    *selected = index;
                }
                self.activate_overlay(KeyCode::Enter)
            }
            ClickAction::Catalogue(index) => {
                if let Some(Overlay::Models(ModelModal::Catalogue { selected, .. })) = &mut self.overlay {
                    *selected = index;
                }
                self.activate_overlay(KeyCode::Enter)
            }
            ClickAction::Checkpoint(index) => {
                if let Some(Overlay::Checkpoints(modal)) = &mut self.overlay {
                    modal.selected = index;
                }
                self.activate_overlay(KeyCode::Enter)
            }
            ClickAction::Thinking(index) => {
                if let Some(Overlay::Thinking(modal)) = &mut self.overlay {
                    modal.selected = index;
                }
                self.activate_overlay(KeyCode::Enter)
            }
            ClickAction::Approval { choice } => self.confirm_approval(choice),
            ClickAction::Question { choice } => self.confirm_question(choice),
        }
    }

    fn activate_overlay(&mut self, code: KeyCode) -> Action {
        let Some(overlay) = self.overlay.take() else {
            return Action::None;
        };
        let (next, action) = self.handle_overlay(overlay, code, KeyModifiers::NONE);
        self.overlay = next;
        action
    }

    fn page_step(&self) -> i32 {
        self.chat_viewport.saturating_sub(1).max(1) as i32
    }

    pub fn scroll_chat(&mut self, delta: i32) {
        let width = self.chat_width;
        let tail = self.chat_tail(width);
        let current = if self.follow_tail {
            tail
        } else {
            self.chat_scroll.min(tail)
        };
        self.chat_scroll = self.move_chat_position(width, current, delta).min(tail);
        self.follow_tail = self.chat_scroll == tail;
    }

    pub fn scroll_overlay(&mut self, delta: i32) {
        if self.overlay.is_none() && self.slash_menu_visible() {
            let count = self.completion_len();
            if count > 0 {
                if delta < 0 {
                    self.slash_selected = self.slash_selected.saturating_sub(delta.unsigned_abs() as usize);
                } else {
                    self.slash_selected = (self.slash_selected + delta as usize).min(count - 1);
                }
            }
            return;
        }
        let Some(overlay) = &mut self.overlay else {
            return;
        };
        let step = |selected: &mut usize, len: usize| {
            if delta < 0 {
                *selected = selected.saturating_sub(delta.unsigned_abs() as usize);
            } else {
                *selected = (*selected + delta as usize).min(len.saturating_sub(1));
            }
        };
        match overlay {
            Overlay::Mcp(modal) if modal.input.is_none() => step(&mut modal.selected, modal.rows.len() + 1),
            Overlay::Models(ModelModal::Providers { selected, query }) => {
                step(selected, provider_filter(query.as_deref()).len());
            }
            Overlay::Models(ModelModal::Brokers { selected, query }) => {
                step(selected, broker_filter(query.as_deref()).len());
            }
            Overlay::Models(ModelModal::Models { models, selected, query, manual: false, .. }) => {
                step(selected, model_filter(models, query.as_deref()).len());
            }
            Overlay::Models(ModelModal::Profiles { profiles, selected, query }) => {
                step(selected, profile_rows(profiles, query.as_deref()).len());
            }
            Overlay::Models(ModelModal::Catalogue { entries, selected, query, .. }) => {
                step(selected, catalogue_filter(entries, query.as_deref()).len());
            }
            Overlay::Sessions(modal) => {
                if modal.rename_input.is_none() && modal.transfer.is_none() {
                    step(&mut modal.selected, session_filter(&modal.entries, modal.query.as_deref()).len());
                }
            }
            Overlay::Checkpoints(modal) => step(&mut modal.selected, modal.entries.len()),
            Overlay::Thinking(modal) => step(&mut modal.selected, modal.rows.len()),
            Overlay::Welcome(modal) => step(&mut modal.selected, 3),
            Overlay::Inspector => {
                if delta < 0 {
                    self.inspector_scroll =
                        self.inspector_scroll.saturating_sub(delta.unsigned_abs() as u16);
                } else {
                    self.inspector_scroll =
                        self.inspector_scroll.saturating_add(delta as u16);
                }
            }
            _ => {}
        }
    }

    /// Left side of the composer status row: the permission mode and what
    /// Shift+Tab switches to.
    pub fn permission_hint(&self) -> String {
        if self.auto_approve_session {
            return "Auto-approve all Shift+Tab to Ask".into();
        }
        format!(
            "{} Shift+Tab to {}",
            self.permission_mode.label(),
            self.permission_mode.next().label()
        )
    }

    /// The mode label alone, for the colored status row.
    pub fn permission_mode_text(&self) -> &'static str {
        if self.auto_approve_session {
            "Auto-approve all"
        } else {
            self.permission_mode.label()
        }
    }

    /// The dim hint after the colored mode label.
    pub fn permission_hint_tail(&self) -> String {
        if self.auto_approve_session {
            " Shift+Tab to Ask".into()
        } else {
            format!(" Shift+Tab to {}", self.permission_mode.next().label())
        }
    }

    /// Accent for the status bar only; changing modes doesn't add a chat entry.
    pub fn permission_color(&self) -> Color {
        if self.auto_approve_session {
            return Color::Rgb(252, 165, 165);
        }
        match self.permission_mode {
            PermissionMode::Ask => Color::Rgb(96, 165, 250),
            PermissionMode::Plan => Color::Rgb(251, 146, 60),
            PermissionMode::AcceptEdits => Color::Rgb(74, 222, 128),
            PermissionMode::Auto => Color::Gray,
            PermissionMode::Yolo => Color::Rgb(252, 165, 165),
        }
    }

    pub fn effort_label(&self) -> String {
        effort_label(&self.thinking_effort)
    }

    pub fn effort_color(&self) -> Color {
        effort_color(&self.thinking_effort)
    }

    /// Right side of the composer status row.
    /// Number of sub-agents currently marked running in the transcript.
    pub fn running_subagent_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|entry| {
                matches!(
                    entry,
                    ChatEntry::Subagent(block) if block.status == SubagentStatus::Running
                )
            })
            .count()
    }

    /// Number of background sub-agents still running.
    pub fn running_background_subagents(&self) -> usize {
        self.entries
            .iter()
            .filter(|entry| {
                matches!(
                    entry,
                    ChatEntry::Subagent(block)
                        if block.background && block.status == SubagentStatus::Running
                )
            })
            .count()
    }

    /// One human-readable line per sub-agent in the transcript, earliest
    /// first. Used by `/subagents` (alias `/agents`).
    pub fn subagent_lines(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter_map(|entry| match entry {
                ChatEntry::Subagent(block) => {
                    let elapsed = block
                        .duration
                        .unwrap_or_else(|| block.started_at.elapsed());
                    let mode = if block.background {
                        "background"
                    } else {
                        "foreground"
                    };
                    let tools = match block.tool_count {
                        0 => String::new(),
                        count => format!(" · {count} tool{}", if count == 1 { "" } else { "s" }),
                    };
                    let task = block.task.lines().next().unwrap_or_default().trim();
                    Some(format!(
                        "{} [{}] · model {} · {} · {} · {} · {}{}{}",
                        block.name,
                        block.id,
                        block.model,
                        block.status.label(),
                        mode,
                        if block.readonly { "read-only" } else { "workspace-write" },
                        format_duration(elapsed),
                        tools,
                        if task.is_empty() {
                            String::new()
                        } else {
                            format!(" · {task}")
                        }
                    ))
                }
                _ => None,
            })
            .collect()
    }

    pub fn status_text(&self) -> String {
        let cost = self
            .cost
            .as_ref()
            .filter(|cost| cost.session_usd > 0.0)
            .map(|cost| format!(" · ${:.4} session", cost.session_usd))
            .unwrap_or_default();
        let running = self.running_subagent_count();
        let agents = if running > 0 {
            format!(
                " · {running} sub-agent{} running",
                if running == 1 { "" } else { "s" }
            )
        } else {
            String::new()
        };
        if self.stop_armed {
            return "Esc again to stop".into();
        }
        if self.pending_approval.is_some() {
            return format!("approval required{cost}{agents}");
        }
        if self.pending_question.is_some() {
            return format!("question pending — select or write an answer{cost}{agents}");
        }
        if self.busy {
            return format!("{} working{cost}{agents}", self.spinner());
        }
        if self.auto_approve_session {
            return format!("ready · auto-approve on{cost}{agents}");
        }
        format!("ready{cost}{agents}")
    }

    /// Share of the context window taken by the latest prompt, as whole percent.
    pub fn context_percent(&self) -> u8 {
        let Some(cost) = &self.cost else {
            return 0;
        };
        let prompt =
            u64::from(cost.input_tokens) + u64::from(cost.cache_read_input_tokens) + u64::from(cost.cache_creation_input_tokens);
        let percent = prompt as f64 / self.context_window.max(1) as f64 * 100.0;
        percent.round().clamp(0.0, 100.0) as u8
    }

    /// Whether a tool call may run unasked in the current permission mode.
    pub fn auto_approves(&self, tool: &str) -> bool {
        self.auto_approve_session || self.permission_mode.allows(tool)
    }

    pub fn input_line_count(&self) -> usize {
        self.input.line_count()
    }

    /// Number of visual rows the composer needs at `width`, including
    /// soft-wrapped long lines.
    pub fn input_visual_line_count(&self, width: usize) -> usize {
        self.input.visual_line_count(width)
    }

    /// Busy right after a prompt was sent, before any thinking or reply
    /// arrived: the "pondering" window shown as its own chip.
    pub fn is_pondering(&self) -> bool {
        self.busy && matches!(self.entries.last(), Some(ChatEntry::User(_)))
    }

    /// The visible Pondering label: rotates through five phrases every three
    /// seconds and types each phrase out character by character.
    pub fn pondering_label(&self) -> String {
        let frame = self.animation_frame;
        let phrase_index =
            (frame / PONDERING_PERIOD_FRAMES) as usize % PONDERING_PHRASES.len();
        let phrase = PONDERING_PHRASES[phrase_index];
        let phase = frame % PONDERING_PERIOD_FRAMES;
        let characters: Vec<char> = phrase.chars().collect();
        let visible = if phase >= PONDERING_TYPING_FRAMES {
            characters.len()
        } else {
            let typed = ((phase + 1) * characters.len() as u64)
                .div_ceil(PONDERING_TYPING_FRAMES)
                .max(1) as usize;
            typed.min(characters.len())
        };
        characters[..visible].iter().collect()
    }

    #[cfg(test)]
    pub fn chat_lines(&self, width: u16) -> Vec<Line<'static>> {
        (0..self.chat_entry_count())
            .flat_map(|index| self.render_chat_entry(width, index).lines)
            .collect()
    }

    fn chat_entry_count(&self) -> usize {
        self.entries.len() + usize::from(self.is_pondering())
    }

    fn chat_tail(&self, width: u16) -> ChatPosition {
        let mut remaining = usize::from(self.chat_viewport.max(1));
        for entry in (0..self.chat_entry_count()).rev() {
            let lines = self.render_chat_entry(width, entry).lines.len();
            if lines >= remaining {
                return ChatPosition { entry, line: lines - remaining };
            }
            remaining -= lines;
        }
        ChatPosition::default()
    }

    fn move_chat_position(&self, width: u16, start: ChatPosition, delta: i32) -> ChatPosition {
        if delta == 0 {
            return start;
        }
        let mut remaining = delta.unsigned_abs() as usize;
        let count = self.chat_entry_count();
        if delta < 0 {
            for entry in (0..=start.entry.min(count)).rev() {
                let lines = self.render_chat_entry(width, entry).lines.len();
                if lines == 0 {
                    continue;
                }
                let line = if entry == start.entry {
                    start.line.min(lines - 1)
                } else {
                    lines - 1
                };
                if remaining <= line {
                    return ChatPosition { entry, line: line - remaining };
                }
                remaining -= line + 1;
            }
            ChatPosition::default()
        } else {
            for entry in start.entry..count {
                let lines = self.render_chat_entry(width, entry).lines.len();
                if lines == 0 {
                    continue;
                }
                let line = if entry == start.entry { start.line.min(lines - 1) } else { 0 };
                if remaining < lines - line {
                    return ChatPosition { entry, line: line + remaining };
                }
                remaining -= lines - line;
            }
            ChatPosition { entry: count, line: 0 }
        }
    }

    pub fn render_chat_viewport(&self, width: u16) -> ChatViewport {
        if self.follow_tail {
            return self.chat_viewport_from(width, self.chat_tail(width));
        }
        let viewport = self.chat_viewport_from(width, self.chat_scroll);
        if viewport.chat.lines.len() < usize::from(self.chat_viewport) {
            self.chat_viewport_from(width, self.chat_tail(width))
        } else {
            viewport
        }
    }

    fn chat_viewport_from(&self, width: u16, start: ChatPosition) -> ChatViewport {
        let height = usize::from(self.chat_viewport.max(1));
        let count = self.chat_entry_count();
        let mut chat = RenderedChat { lines: Vec::new(), blocks: Vec::new() };
        let mut first = None;
        let mut last = 0;
        let mut has_more = false;
        // The scrollbar uses entry positions, with a fractional position for
        // long entries. Measuring its exact height would lay out old messages.
        const ENTRY_SCALE: usize = 100;
        for entry in start.entry..count {
            let rendered = self.render_chat_entry(width, entry);
            let total = rendered.lines.len();
            if total == 0 {
                continue;
            }
            let from = if entry == start.entry { start.line.min(total - 1) } else { 0 };
            let to = total.min(from + height - chat.lines.len());
            let offset = chat.lines.len();
            chat.lines.extend(rendered.lines.into_iter().skip(from).take(to - from));
            for block in rendered.blocks {
                let block_start = block.start.max(from);
                let block_end = block.end.min(to);
                if block_start < block_end {
                    chat.blocks.push(BlockRange {
                        id: block.id,
                        start: offset + block_start - from,
                        end: offset + block_end - from,
                    });
                }
            }
            if first.is_none() {
                first = Some(entry * ENTRY_SCALE + from * ENTRY_SCALE / total);
                has_more = from > 0 || self.entries[..entry].iter().rev().any(Self::chat_entry_visible);
            }
            last = entry * ENTRY_SCALE + to * ENTRY_SCALE / total;
            if chat.lines.len() == height {
                has_more |= to < total
                    || (entry < self.entries.len()
                        && (self.entries[entry + 1..].iter().any(Self::chat_entry_visible)
                            || self.is_pondering()));
                break;
            }
        }
        let scrollbar = first.and_then(|first| {
            let maximum = (count * ENTRY_SCALE).saturating_sub(last - first);
            has_more.then_some((maximum.max(1), first))
        });
        ChatViewport { chat, scrollbar }
    }

    fn render_chat_entry(&self, width: u16, index: usize) -> RenderedChat {
        let message_width = usize::from(width);
        let width = width.max(20) as usize;
        let mut lines = Vec::new();
        let mut blocks = Vec::new();
        if let Some(entry) = self.entries.get(index).filter(|entry| Self::chat_entry_visible(entry)) {
            let compact = |entry: &ChatEntry| match entry {
                ChatEntry::Thinking { expanded, .. } => !*expanded,
                ChatEntry::Tool(tool) => !tool.expanded && tool.name != "ask_user",
                ChatEntry::Subagent(block) => !block.expanded,
                _ => false,
            };
            let previous = self.entries[..index].iter().rev().find(|entry| Self::chat_entry_visible(entry));
            if previous.is_some_and(|previous| !(compact(previous) && compact(entry))) {
                lines.push(Line::from(""));
            }
            match entry {
                ChatEntry::User(text) => push_user_box(&mut lines, text, message_width),
                ChatEntry::Assistant { text, streaming } => {
                    let marker = if *streaming { "◆ " } else { "  " };
                    let rendered = crate::markdown::render(text, width.saturating_sub(2).max(1));
                    if rendered.is_empty() {
                        lines.push(Line::from(Span::styled(
                            marker.to_string(),
                            Style::default().fg(BORDER),
                        )));
                    } else {
                        for (line_index, line) in rendered.into_iter().enumerate() {
                            let mut spans = Vec::with_capacity(line.spans.len() + 1);
                            spans.push(Span::styled(
                                if line_index == 0 {
                                    marker.to_string()
                                } else {
                                    "  ".to_string()
                                },
                                Style::default().fg(BORDER),
                            ));
                            spans.extend(line.spans);
                            lines.push(Line::from(spans));
                        }
                    }
                }
                ChatEntry::Thinking {
                    id,
                    text,
                    streaming,
                    expanded,
                } => {
                    let start = lines.len();
                    let selected = self.focused_block.as_deref() == Some(id.as_str());
                    let mut spans = vec![Span::styled(
                        if *expanded { "▾ " } else { "▸ " },
                        Style::default().fg(BORDER),
                    )];
                    if *streaming {
                        // Animated: a black↔white gradient band scrolls across
                        // the whole label — the moving, spreading gradient.
                        let title = "Thinking";
                        for (index, character) in title.chars().enumerate() {
                            let mut style =
                                wave_style(index, title.len(), self.animation_frame);
                            if selected {
                                style = style.add_modifier(Modifier::UNDERLINED);
                            }
                            spans.push(Span::styled(character.to_string(), style));
                        }
                    } else {
                        let mut style = Style::default().fg(THINKING).add_modifier(Modifier::BOLD);
                        if selected {
                            style = style.add_modifier(Modifier::UNDERLINED);
                        }
                        spans.push(Span::styled("Thought", style));
                    }
                    if *streaming {
                        spans.push(Span::styled(
                            format!(" {}", self.spinner()),
                            Style::default().fg(BORDER),
                        ));
                    }
                    lines.push(Line::from(spans));
                    if *expanded {
                        // Thinking text gets the same markdown treatment as
                        // replies, in the thinking color family.
                        for mut line in crate::markdown::render(text, width.saturating_sub(2)) {
                            let mut row = vec![Span::styled("  ", Style::default().fg(BORDER))];
                            row.append(&mut line.spans);
                            lines.push(Line::from(row));
                        }
                    }
                    blocks.push(BlockRange {
                        id: id.clone(),
                        start,
                        end: lines.len(),
                    });
                }
                ChatEntry::Tool(tool) => {
                    let start = lines.len();
                    let selected = self.focused_block.as_deref() == Some(tool.id.as_str());
                    if tool.name == "ask_user" {
                        // The question and answer are already shown in full.
                        render_question_tool(&mut lines, tool, message_width, selected);
                    } else {
                        if tool.expanded {
                            render_tool_expanded(&mut lines, tool, message_width, selected);
                        } else {
                            render_tool_compact(&mut lines, tool, message_width, selected);
                        }
                        blocks.push(BlockRange {
                            id: tool.id.clone(),
                            start,
                            end: lines.len(),
                        });
                    }
                }
                ChatEntry::Subagent(block) => {
                    let start = lines.len();
                    let selected = self.focused_block.as_deref() == Some(block.id.as_str());
                    if block.expanded {
                        render_subagent_expanded(
                            &mut lines,
                            block,
                            message_width,
                            width,
                            selected,
                            self.spinner(),
                        );
                    } else {
                        render_subagent_compact(
                            &mut lines,
                            block,
                            width,
                            selected,
                            self.spinner(),
                        );
                    }
                    blocks.push(BlockRange {
                        id: block.id.clone(),
                        start,
                        end: lines.len(),
                    });
                }
                ChatEntry::Pruned { removed, summary } => {
                    lines.push(border_line(width, "[Pruned]", '┌', '┐', WARNING));
                    let detail = format!("context compacted; {removed} messages replaced");
                    push_box_line(
                        &mut lines,
                        &detail,
                        width,
                        Style::default().fg(WARNING),
                    );
                    for line in hard_wrap(summary, width.saturating_sub(4).max(1)) {
                        push_box_line(
                            &mut lines,
                            &line,
                            width,
                            Style::default().fg(WARNING),
                        );
                    }
                    lines.push(border_line(width, "", '└', '┘', WARNING));
                }
                ChatEntry::Notice(text) => {
                    push_bulleted(&mut lines, text, width, NOTICE, Style::default().fg(OUR_TEXT));
                }
                ChatEntry::Error(text) => {
                    push_bulleted(&mut lines, text, width, ERROR, Style::default().fg(ERROR));
                }
            }
        } else if index == self.entries.len() && self.is_pondering() {
            // The prompt is away and the model has not started thinking yet.
            if index > 0 {
                lines.push(Line::from(""));
            }
            let mut spans = vec![Span::styled("› ", Style::default().fg(BORDER))];
            let title = self.pondering_label();
            let count = title.chars().count().max(1);
            for (index, character) in title.chars().enumerate() {
                spans.push(Span::styled(
                    character.to_string(),
                    wave_style(index, count, self.animation_frame),
                ));
            }
            spans.push(Span::styled(
                format!(" {}", self.spinner()),
                Style::default().fg(BORDER),
            ));
            lines.push(Line::from(spans));
        }
        RenderedChat { lines, blocks }
    }

    fn chat_entry_visible(entry: &ChatEntry) -> bool {
        !matches!(entry, ChatEntry::Tool(tool) if tool.name == "use_skill")
    }

    fn handle_overlay(
        &mut self,
        overlay: Overlay,
        code: KeyCode,
        modifiers: KeyModifiers,
    ) -> (Option<Overlay>, Action) {
        // Modified chords must never trigger overlay shortcuts. Without
        // this guard Ctrl+D reaches the `Char('d')` arms below and arms a
        // session delete, deletes a saved profile or disconnects the
        // provider; Ctrl+R would open rename, Ctrl+E cycle effort, and a
        // modified Enter could confirm a destructive choice. (Shift alone
        // is allowed: it is how uppercase letters are typed.) Ctrl+F is
        // the one chord picker search legitimately owns, so it falls
        // through to `filter_key`.
        let ctrl_f = modifiers.contains(KeyModifiers::CONTROL)
            && matches!(code, KeyCode::Char('f' | 'F'));
        if !ctrl_f
            && (modifiers.contains(KeyModifiers::CONTROL)
                || modifiers.contains(KeyModifiers::ALT)
                || modifiers.contains(KeyModifiers::SUPER)
                || modifiers.contains(KeyModifiers::META)
                // Shift+Enter must not confirm picker choices either
                // (checkpoint rewind, provider connect, session delete).
                || (modifiers.contains(KeyModifiers::SHIFT)
                    && matches!(code, KeyCode::Enter)))
        {
            return (Some(overlay), Action::None);
        }
        match overlay {
            Overlay::Mcp(mut modal) => {
                let mut action = Action::None;
                if let Some(input) = &mut modal.input {
                    match code {
                        KeyCode::Esc => modal.input = None,
                        KeyCode::Enter if !input.text().trim().is_empty() => {
                            action = Action::AddMcp(input.take());
                            modal.input = None;
                        }
                        _ => { Self::edit_form_input(input, code, modifiers); }
                    }
                } else {
                    let selected = modal.selected.checked_sub(1).and_then(|index| modal.rows.get(index));
                    match code {
                        KeyCode::Esc => return (None, Action::None),
                        KeyCode::Up => modal.selected = modal.selected.saturating_sub(1),
                        KeyCode::Down => modal.selected = (modal.selected + 1).min(modal.rows.len()),
                        KeyCode::Enter => match selected {
                            None => modal.input = Some(InputEditor::default()),
                            Some(row) => action = match &row.login_url {
                                Some(url) => Action::OpenMcpLogin(url.clone()),
                                None => Action::ConnectMcp(row.url.clone()),
                            },
                        },
                        KeyCode::Char('c' | 'C') => {
                            if let Some(link) = selected.and_then(|row| row.login_url.clone()) {
                                self.pending_copy = Some(link);
                            }
                        }
                        _ => {}
                    }
                }
                (Some(Overlay::Mcp(modal)), action)
            }
            Overlay::Shortcuts => match code {
                KeyCode::Esc => (None, Action::None),
                _ => (Some(Overlay::Shortcuts), Action::None),
            },
            Overlay::Inspector => {
                let page = (self.inspector_viewport as usize).max(1);
                match code {
                    KeyCode::Up => {
                        self.inspector_scroll = self.inspector_scroll.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        self.inspector_scroll = self.inspector_scroll.saturating_add(1);
                    }
                    KeyCode::PageUp => {
                        self.inspector_scroll =
                            self.inspector_scroll.saturating_sub(page.min(u16::MAX as usize) as u16);
                    }
                    KeyCode::PageDown => {
                        self.inspector_scroll =
                            self.inspector_scroll.saturating_add(page.min(u16::MAX as usize) as u16);
                    }
                    KeyCode::Esc => return (None, Action::None),
                    _ => {}
                }
                (Some(Overlay::Inspector), Action::None)
            }
            Overlay::Welcome(mut modal) => {
                match code {
                    KeyCode::Up => modal.selected = modal.selected.saturating_sub(1),
                    KeyCode::Down => modal.selected = (modal.selected + 1).min(2),
                    KeyCode::Enter => {
                        return match modal.selected {
                            0 => (
                                Some(Overlay::Models(ModelModal::Brokers { selected: 0, query: None })),
                                Action::None,
                            ),
                            1 => (
                                Some(Overlay::Models(ModelModal::Providers { selected: 0, query: None })),
                                Action::None,
                            ),
                            _ => (None, Action::None),
                        };
                    }
                    KeyCode::Esc => return (None, Action::None),
                    _ => {}
                }
                (Some(Overlay::Welcome(modal)), Action::None)
            }
            Overlay::Sessions(mut modal) => {
                if let Some(mut transfer) = modal.transfer.take() {
                    if code == KeyCode::Esc {
                        return (Some(Overlay::Sessions(modal)), Action::None);
                    }
                    if code == KeyCode::Enter {
                        let path = match &transfer {
                            SessionTransfer::Export { input, .. }
                            | SessionTransfer::Import { input } => input.text().trim().to_string(),
                        };
                        if path.is_empty() {
                            modal.transfer = Some(transfer);
                            return (Some(Overlay::Sessions(modal)), Action::None);
                        }
                        return match transfer {
                            SessionTransfer::Export { id, .. } => {
                                (None, Action::ExportSession { id, path })
                            }
                            SessionTransfer::Import { .. } => {
                                (None, Action::ImportSession { path })
                            }
                        };
                    }
                    {
                        let input = match &mut transfer {
                            SessionTransfer::Export { input, .. }
                            | SessionTransfer::Import { input } => input,
                        };
                        let _ = Self::edit_form_input(input, code, modifiers);
                    }
                    modal.transfer = Some(transfer);
                    return (Some(Overlay::Sessions(modal)), Action::None);
                }
                if modal.rename_input.is_none() && !modal.delete_armed {
                    if code == KeyCode::Esc && modal.query.is_some() {
                        modal.query = None;
                        modal.selected = 0;
                        return (Some(Overlay::Sessions(modal)), Action::None);
                    }
                    if Self::filter_key(&mut modal.query, code, modifiers) {
                        modal.selected = 0;
                        return (Some(Overlay::Sessions(modal)), Action::None);
                    }
                }
                if let Some(mut input) = modal.rename_input.take() {
                    if code == KeyCode::Esc {
                        return (Some(Overlay::Sessions(modal)), Action::None);
                    }
                    if code == KeyCode::Enter {
                        let title = input.text().trim().to_string();
                        if title.is_empty() {
                            modal.rename_input = Some(input);
                            return (Some(Overlay::Sessions(modal)), Action::None);
                        }
                        if let Some(id) = session_filter(&modal.entries, modal.query.as_deref()).get(modal.selected).and_then(|&index| modal.entries.get(index)).map(|entry| entry.id.clone()) {
                            return (None, Action::RenameSession { id, title });
                        }
                        return (None, Action::None);
                    }
                    Self::edit_form_input(&mut input, code, modifiers);
                    modal.rename_input = Some(input);
                    return (Some(Overlay::Sessions(modal)), Action::None);
                }
                if modal.delete_armed {
                    match code {
                        // Only a plain Enter confirms the deletion; a
                        // modified chord (e.g. Shift+Enter) must not.
                        KeyCode::Enter
                            if !modifiers.contains(KeyModifiers::SHIFT) =>
                        {
                            if let Some(id) = session_filter(&modal.entries, modal.query.as_deref()).get(modal.selected).and_then(|&index| modal.entries.get(index)).map(|entry| entry.id.clone()) {
                                return (None, Action::DeleteSession(id));
                            }
                            return (None, Action::None);
                        }
                        KeyCode::Esc => modal.delete_armed = false,
                        _ => {}
                    }
                    return (Some(Overlay::Sessions(modal)), Action::None);
                }
                match code {
                    KeyCode::Up => modal.selected = modal.selected.saturating_sub(1),
                    KeyCode::Down => {
                        let count = session_filter(&modal.entries, modal.query.as_deref()).len();
                        modal.selected = (modal.selected + 1).min(count.saturating_sub(1));
                    }
                    KeyCode::Enter => {
                        if let Some(id) = session_filter(&modal.entries, modal.query.as_deref()).get(modal.selected).and_then(|&index| modal.entries.get(index)).map(|entry| entry.id.clone()) {
                            return (None, Action::ResumeSession(id));
                        }
                    }
                    KeyCode::Char('d' | 'D') => {
                        if session_filter(&modal.entries, modal.query.as_deref()).get(modal.selected).is_some() {
                            modal.delete_armed = true;
                        }
                    }
                    // Shift+Delete (and any Ctrl/Alt chord, rejected in
                    // `handle_overlay`) must not arm a destructive action.
                    KeyCode::Delete if !modifiers.contains(KeyModifiers::SHIFT) => {
                        if session_filter(&modal.entries, modal.query.as_deref()).get(modal.selected).is_some() {
                            modal.delete_armed = true;
                        }
                    }
                    KeyCode::Char('r' | 'R') => {
                        if let Some(entry) = session_filter(&modal.entries, modal.query.as_deref()).get(modal.selected).and_then(|&index| modal.entries.get(index)) {
                            let title = entry.title.clone().unwrap_or_default();
                            modal.rename_input = Some(InputEditor::from_text(title));
                        }
                    }
                    KeyCode::Char('e' | 'E') => {
                        let selected_id = session_filter(&modal.entries, modal.query.as_deref())
                            .get(modal.selected)
                            .and_then(|&index| modal.entries.get(index))
                            .map(|entry| entry.id.clone());
                        if let Some(id) = selected_id {
                            modal.transfer = Some(SessionTransfer::Export {
                                input: InputEditor::from_text(format!(
                                    "gonka-session-{id}.jsonl"
                                )),
                                id,
                            });
                        }
                    }
                    KeyCode::Char('i' | 'I') => {
                        modal.transfer = Some(SessionTransfer::Import {
                            input: InputEditor::default(),
                        });
                    }
                    KeyCode::Esc => return (None, Action::None),
                    _ => {}
                }
                (Some(Overlay::Sessions(modal)), Action::None)
            }
            Overlay::Git(mut modal) => {
                let total = git_modal_line_count(&modal) as u16;
                let last = total.saturating_sub(1);
                match code {
                    KeyCode::Esc => return (None, Action::None),
                    KeyCode::Up => modal.scroll = modal.scroll.saturating_sub(1),
                    KeyCode::Down => modal.scroll = (modal.scroll + 1).min(last),
                    KeyCode::PageUp => modal.scroll = modal.scroll.saturating_sub(10),
                    KeyCode::PageDown => modal.scroll = (modal.scroll + 10).min(last),
                    _ => {}
                }
                (Some(Overlay::Git(modal)), Action::None)
            }
            Overlay::Checkpoints(mut modal) => {
                match code {
                    KeyCode::Up => modal.selected = modal.selected.saturating_sub(1),
                    KeyCode::Down => {
                        modal.selected = (modal.selected + 1).min(modal.entries.len().saturating_sub(1));
                    }
                    KeyCode::Enter => {
                        if let Some(entry) = modal.entries.get(modal.selected) {
                            return (None, Action::RestoreCheckpoint(entry.sequence));
                        }
                    }
                    KeyCode::Esc => return (None, Action::None),
                    _ => {}
                }
                (Some(Overlay::Checkpoints(modal)), Action::None)
            }
            Overlay::Thinking(mut modal) => {
                match code {
                    KeyCode::Up => modal.selected = modal.selected.saturating_sub(1),
                    KeyCode::Down => {
                        let last = modal.rows.len().saturating_sub(1);
                        modal.selected = (modal.selected + 1).min(last);
                    }
                    KeyCode::Enter => {
                        let effort = modal.rows.get(modal.selected).and_then(|row| row.effort.clone());
                        return (None, Action::SetThinking(effort));
                    }
                    KeyCode::Char('r' | 'R') => {
                        return (Some(Overlay::Thinking(modal)), Action::RefreshThinkingEfforts);
                    }
                    KeyCode::Esc => return (None, Action::None),
                    _ => {}
                }
                (Some(Overlay::Thinking(modal)), Action::None)
            }
            Overlay::Models(modal) => self.handle_model_modal(modal, code, modifiers),
        }
    }

    /// Search-bar editing for picker lists: `/` or Ctrl+F starts filtering,
    /// typed characters and Backspace edit the query, and every other key
    /// falls through to the list shortcuts. Returns true when the key was
    /// consumed as search input. While filtering is active, plain letters
    /// belong to the query (so `m` can search for "minimax"); Esc (handled
    /// by callers) exits filtering before it closes the modal.
    fn filter_key(query: &mut Option<String>, code: KeyCode, modifiers: KeyModifiers) -> bool {
        if modifiers.contains(KeyModifiers::CONTROL)
            && matches!(code, KeyCode::Char('f' | 'F'))
        {
            if query.is_none() {
                *query = Some(String::new());
            }
            return true;
        }
        match query {
            None => {
                if matches!(code, KeyCode::Char('/')) {
                    *query = Some(String::new());
                    true
                } else {
                    false
                }
            }
            Some(text) => {
                if modifiers.contains(KeyModifiers::CONTROL)
                    || modifiers.contains(KeyModifiers::ALT)
                {
                    return true;
                }
                match code {
                    KeyCode::Char(character) => {
                        text.push(character);
                        true
                    }
                    KeyCode::Backspace => {
                        text.pop();
                        true
                    }
                    _ => false,
                }
            }
        }
    }

    fn edit_form_input(input: &mut InputEditor, code: KeyCode, modifiers: KeyModifiers) -> bool {
        // Control/Alt chords edit the field's navigation, never its text.
        if modifiers.contains(KeyModifiers::CONTROL) || modifiers.contains(KeyModifiers::ALT) {
            return true;
        }
        match code {
            KeyCode::Char(character) => {
                input.insert(character);
                true
            }
            KeyCode::Backspace => {
                input.backspace();
                true
            }
            KeyCode::Delete => {
                input.delete();
                true
            }
            KeyCode::Left => {
                input.move_left();
                true
            }
            KeyCode::Right => {
                input.move_right();
                true
            }
            KeyCode::Home => {
                input.home();
                true
            }
            KeyCode::End => {
                input.end();
                true
            }
            _ => false,
        }
    }

    fn handle_model_modal(
        &mut self,
        modal: ModelModal,
        code: KeyCode,
        modifiers: KeyModifiers,
    ) -> (Option<Overlay>, Action) {
        match modal {
            ModelModal::Providers { mut selected, mut query } => {
                if code == KeyCode::Esc && query.is_some() {
                    query = None;
                    selected = 0;
                    return (
                        Some(Overlay::Models(ModelModal::Providers { selected, query })),
                        Action::None,
                    );
                }
                if Self::filter_key(&mut query, code, modifiers) {
                    selected = 0;
                    return (
                        Some(Overlay::Models(ModelModal::Providers { selected, query })),
                        Action::None,
                    );
                }
                let filtered = provider_filter(query.as_deref());
                match code {
                    KeyCode::Up => selected = selected.saturating_sub(1),
                    KeyCode::Down => {
                        selected = (selected + 1).min(filtered.len().saturating_sub(1));
                    }
                    KeyCode::Char('d' | 'D') => {
                        return (None, Action::DisconnectProvider);
                    }
                    // Shift+Delete (and any Ctrl/Alt chord, rejected in
                    // `handle_overlay`) must not disconnect the provider.
                    KeyCode::Delete if !modifiers.contains(KeyModifiers::SHIFT) => {
                        return (None, Action::DisconnectProvider);
                    }
                    KeyCode::Enter => {
                        let Some(&kind_index) = filtered.get(selected) else {
                            return (
                                Some(Overlay::Models(ModelModal::Providers { selected, query })),
                                Action::None,
                            );
                        };
                        let kind = ProviderKind::ALL[kind_index];
                        if kind == ProviderKind::GonkaCode {
                            let connection = Connection::gonka_code(self.thinking_effort.clone());
                            let models = connection.bundled_models().expect("Gonka Code has built-in models");
                            self.open_model_list(connection, models);
                            return (self.overlay.take(), Action::None);
                        }
                        if kind == ProviderKind::Gonka {
                            return (
                                Some(Overlay::Models(ModelModal::Brokers { selected: 0, query: None })),
                                Action::None,
                            );
                        }
                        if kind.needs_base_url() {
                            return (
                                Some(Overlay::Models(ModelModal::ProviderName {
                                    kind,
                                    input: InputEditor::default(),
                                })),
                                Action::None,
                            );
                        }
                        return (
                            Some(Overlay::Models(ModelModal::ApiKey {
                                kind,
                                name: kind.label().to_string(),
                                base_url: kind.default_base_url().to_string(),
                                input: InputEditor::default(),
                                error: None,
                            })),
                            Action::None,
                        );
                    }
                    KeyCode::Esc => return (None, Action::None),
                    _ => {}
                }
                (
                    Some(Overlay::Models(ModelModal::Providers { selected, query })),
                    Action::None,
                )
            }
            ModelModal::Brokers { mut selected, mut query } => {
                if code == KeyCode::Esc && query.is_some() {
                    query = None;
                    selected = 0;
                    return (
                        Some(Overlay::Models(ModelModal::Brokers { selected, query })),
                        Action::None,
                    );
                }
                if Self::filter_key(&mut query, code, modifiers) {
                    selected = 0;
                    return (
                        Some(Overlay::Models(ModelModal::Brokers { selected, query })),
                        Action::None,
                    );
                }
                let filtered = broker_filter(query.as_deref());
                match code {
                    KeyCode::Up => selected = selected.saturating_sub(1),
                    KeyCode::Down => {
                        selected = (selected + 1).min(filtered.len().saturating_sub(1));
                    }
                    KeyCode::Enter => {
                        let Some(&broker_index) = filtered.get(selected) else {
                            return (
                                Some(Overlay::Models(ModelModal::Brokers { selected, query })),
                                Action::None,
                            );
                        };
                        let broker = GONKA_BROKERS[broker_index];
                        return (
                            Some(Overlay::Models(ModelModal::ApiKey {
                                kind: ProviderKind::Gonka,
                                name: broker.label.to_string(),
                                base_url: broker.base_url.to_string(),
                                input: InputEditor::default(),
                                error: None,
                            })),
                            Action::None,
                        );
                    }
                    KeyCode::Esc => {
                        return (
                            Some(Overlay::Models(ModelModal::Providers {
                                selected: ProviderKind::ALL.iter().position(|kind| *kind == ProviderKind::Gonka).unwrap_or_default(),
                                query: None,
                            })),
                            Action::None,
                        );
                    }
                    _ => {}
                }
                (
                    Some(Overlay::Models(ModelModal::Brokers { selected, query })),
                    Action::None,
                )
            }
            ModelModal::Profiles { profiles, mut selected, mut query } => {
                if code == KeyCode::Esc && query.is_some() {
                    query = None;
                    selected = 0;
                    return (
                        Some(Overlay::Models(ModelModal::Profiles { profiles, selected, query })),
                        Action::None,
                    );
                }
                if Self::filter_key(&mut query, code, modifiers) {
                    selected = 0;
                    return (
                        Some(Overlay::Models(ModelModal::Profiles { profiles, selected, query })),
                        Action::None,
                    );
                }
                let rows = profile_rows(&profiles, query.as_deref());
                match code {
                    KeyCode::Up => selected = selected.saturating_sub(1),
                    KeyCode::Down => {
                        selected = (selected + 1).min(rows.len().saturating_sub(1));
                    }
                    KeyCode::Char('d' | 'D') => {
                        if let Some(ProfileRow::Profile(index)) = rows.get(selected).copied() {
                            if profiles[index].kind != ProviderKind::GonkaCode {
                                return (None, Action::DeleteProfile(profiles[index].clone()));
                            }
                        }
                    }
                    // Shift+Delete (and any Ctrl/Alt chord, rejected in
                    // `handle_overlay`) must not delete a profile.
                    KeyCode::Delete if !modifiers.contains(KeyModifiers::SHIFT) => {
                        if let Some(ProfileRow::Profile(index)) = rows.get(selected).copied() {
                            if profiles[index].kind != ProviderKind::GonkaCode {
                                return (None, Action::DeleteProfile(profiles[index].clone()));
                            }
                        }
                    }
                    KeyCode::Enter => {
                        match rows.get(selected).copied() {
                            Some(ProfileRow::Profile(index)) => {
                                let connection = profiles[index].clone();
                                if let Some((models, _)) = connection.cached_models() {
                                    self.open_model_list(connection, models);
                                    return (self.overlay.take(), Action::None);
                                }
                                let request_id = self.allocate_model_fetch();
                                return (
                                    Some(Overlay::Models(ModelModal::Loading {
                                        connection: connection.clone(),
                                    })),
                                    Action::FetchModels(request_id, connection),
                                );
                            }
                            Some(ProfileRow::Catalogue) => {
                                let request_id = self.allocate_catalogue_fetch();
                                return (
                                    Some(Overlay::Models(ModelModal::Catalogue {
                                        entries: Vec::new(),
                                        selected: 0,
                                        query: None,
                                        loading: true,
                                        error: None,
                                        brokers: profiles.len(),
                                    })),
                                    Action::FetchCatalogue(request_id, profiles),
                                );
                            }
                            Some(ProfileRow::NewProvider) => {
                                return (
                                    Some(Overlay::Models(ModelModal::Providers {
                                        selected: 0,
                                        query: None,
                                    })),
                                    Action::None,
                                );
                            }
                            None => {}
                        }
                    }
                    KeyCode::Esc => return (None, Action::None),
                    _ => {}
                }
                (
                    Some(Overlay::Models(ModelModal::Profiles { profiles, selected, query })),
                    Action::None,
                )
            }
            ModelModal::Catalogue { entries, mut selected, mut query, loading, error, brokers } => {
                if loading {
                    return match code {
                        KeyCode::Esc => (
                            Some(Overlay::Models(ModelModal::Profiles {
                                profiles: Connection::profiles_global(),
                                selected: 0,
                                query: None,
                            })),
                            Action::None,
                        ),
                        _ => (
                            Some(Overlay::Models(ModelModal::Catalogue {
                                entries,
                                selected,
                                query,
                                loading,
                                error,
                                brokers,
                            })),
                            Action::None,
                        ),
                    };
                }
                if code == KeyCode::Esc && query.is_some() {
                    query = None;
                    selected = 0;
                    return (
                        Some(Overlay::Models(ModelModal::Catalogue {
                            entries,
                            selected,
                            query,
                            loading,
                            error,
                            brokers,
                        })),
                        Action::None,
                    );
                }
                if Self::filter_key(&mut query, code, modifiers) {
                    selected = 0;
                    return (
                        Some(Overlay::Models(ModelModal::Catalogue {
                            entries,
                            selected,
                            query,
                            loading,
                            error,
                            brokers,
                        })),
                        Action::None,
                    );
                }
                let filtered = catalogue_filter(&entries, query.as_deref());
                match code {
                    KeyCode::Up => selected = selected.saturating_sub(1),
                    KeyCode::Down => {
                        selected = (selected + 1).min(filtered.len().saturating_sub(1));
                    }
                    KeyCode::Enter => {
                        if let Some(&index) = filtered.get(selected) {
                            let mut connection = entries[index].connection.clone();
                            connection.model = entries[index].model.clone();
                            return (None, Action::ConnectProvider(connection));
                        }
                    }
                    KeyCode::Esc => {
                        return (
                            Some(Overlay::Models(ModelModal::Profiles {
                                profiles: Connection::profiles_global(),
                                selected: 0,
                                query: None,
                            })),
                            Action::None,
                        );
                    }
                    _ => {}
                }
                (
                    Some(Overlay::Models(ModelModal::Catalogue {
                        entries,
                        selected,
                        query,
                        loading,
                        error,
                        brokers,
                    })),
                    Action::None,
                )
            }
            ModelModal::ProviderName { kind, mut input } => {
                if Self::edit_form_input(&mut input, code, modifiers) {
                    return (Some(Overlay::Models(ModelModal::ProviderName { kind, input })), Action::None);
                }
                match code {
                    KeyCode::Enter => {
                        let name = input.text().trim().to_string();
                        if name.is_empty() {
                            return (Some(Overlay::Models(ModelModal::ProviderName { kind, input })), Action::None);
                        }
                        (
                            Some(Overlay::Models(ModelModal::BaseUrl {
                                kind,
                                name,
                                input: InputEditor::from_text(kind.default_base_url()),
                            })),
                            Action::None,
                        )
                    }
                    KeyCode::Esc => (
                        Some(Overlay::Models(ModelModal::Providers { selected: 0, query: None })),
                        Action::None,
                    ),
                    _ => (Some(Overlay::Models(ModelModal::ProviderName { kind, input })), Action::None),
                }
            }
            ModelModal::BaseUrl { kind, name, mut input } => {
                if Self::edit_form_input(&mut input, code, modifiers) {
                    return (Some(Overlay::Models(ModelModal::BaseUrl { kind, name, input })), Action::None);
                }
                match code {
                    KeyCode::Enter => {
                        let base_url = input.text().trim().to_string();
                        if base_url.is_empty() {
                            return (Some(Overlay::Models(ModelModal::BaseUrl { kind, name, input })), Action::None);
                        }
                        (
                            Some(Overlay::Models(ModelModal::ApiKey {
                                kind,
                                name,
                                base_url,
                                input: InputEditor::default(),
                                error: None,
                            })),
                            Action::None,
                        )
                    }
                    KeyCode::Esc => (
                        Some(Overlay::Models(ModelModal::ProviderName {
                            kind,
                            input: InputEditor::from_text(name),
                        })),
                        Action::None,
                    ),
                    _ => (Some(Overlay::Models(ModelModal::BaseUrl { kind, name, input })), Action::None),
                }
            }
            ModelModal::ApiKey {
                kind,
                name,
                base_url,
                mut input,
                error: _,
            } => {
                if Self::edit_form_input(&mut input, code, modifiers) {
                    return (
                        Some(Overlay::Models(ModelModal::ApiKey {
                            kind,
                            name,
                            base_url,
                            input,
                            error: None,
                        })),
                        Action::None,
                    );
                }
                match code {
                    KeyCode::Enter => {
                        let api_key = input.text().trim().to_string();
                        if api_key.is_empty() && kind != ProviderKind::OpenAiCompat {
                            return (
                                Some(Overlay::Models(ModelModal::ApiKey {
                                    kind,
                                    name,
                                    base_url,
                                    input,
                                    error: Some("API key is required".into()),
                                })),
                                Action::None,
                            );
                        }
                        let connection = Connection {
                            kind,
                            name,
                            api_key,
                            base_url,
                            model: kind.default_model().to_string(),
                            // Honor the effort selected before connecting
                            // (via /thinking); it is then persisted with
                            // this profile on connect.
                            thinking_effort: self.thinking_effort.clone(),
                        };
                        let request_id = self.allocate_model_fetch();
                        (
                            Some(Overlay::Models(ModelModal::Loading {
                                connection: connection.clone(),
                            })),
                            Action::FetchModels(request_id, connection),
                        )
                    }
                    KeyCode::Esc => {
                        if kind.needs_base_url() {
                            (
                                Some(Overlay::Models(ModelModal::BaseUrl {
                                    kind,
                                    name,
                                    input: InputEditor::from_text(base_url),
                                })),
                                Action::None,
                            )
                        } else if kind == ProviderKind::Gonka {
                            (
                                Some(Overlay::Models(ModelModal::Brokers { selected: 0, query: None })),
                                Action::None,
                            )
                        } else {
                            (
                                Some(Overlay::Models(ModelModal::Providers { selected: 0, query: None })),
                                Action::None,
                            )
                        }
                    }
                    _ => (
                        Some(Overlay::Models(ModelModal::ApiKey {
                            kind,
                            name,
                            base_url,
                            input,
                            error: None,
                        })),
                        Action::None,
                    ),
                }
            }
            ModelModal::Loading { connection } => match code {
                KeyCode::Esc => (
                    Some(Overlay::Models(ModelModal::Providers { selected: 0, query: None })),
                    Action::None,
                ),
                _ => (Some(Overlay::Models(ModelModal::Loading { connection })), Action::None),
            },
            ModelModal::Models {
                connection,
                models,
                mut selected,
                manual,
                mut manual_input,
                mut query,
                error,
            } => {
                if manual {
                    if Self::edit_form_input(&mut manual_input, code, modifiers) {
                        return (
                            Some(Overlay::Models(ModelModal::Models {
                                connection,
                                models,
                                selected,
                                manual: true,
                                manual_input,
                                query,
                                error: None,
                            })),
                            Action::None,
                        );
                    }
                    return match code {
                        KeyCode::Enter => {
                            let model = manual_input.text().trim().to_string();
                            if model.is_empty() {
                                // Enter on an empty custom field asks the
                                // provider for every available model again.
                                let request_id = self.allocate_model_fetch();
                                return (
                                    Some(Overlay::Models(ModelModal::Loading {
                                        connection: connection.clone(),
                                    })),
                                    Action::FetchModels(request_id, connection),
                                );
                            }
                            let mut connection = connection;
                            connection.model = model;
                            (None, Action::ConnectProvider(connection))
                        }
                        // Tab and Esc both drop the manual entry for the list.
                        KeyCode::Tab | KeyCode::Esc => (
                            Some(Overlay::Models(ModelModal::Models {
                                connection,
                                models,
                                selected,
                                manual: false,
                                manual_input: InputEditor::default(),
                                query,
                                error: None,
                            })),
                            Action::None,
                        ),
                        _ => (
                            Some(Overlay::Models(ModelModal::Models {
                                connection,
                                models,
                                selected,
                                manual: true,
                                manual_input,
                                query,
                                error: None,
                            })),
                            Action::None,
                        ),
                    };
                }
                if code == KeyCode::Esc && query.is_some() {
                    query = None;
                    selected = 0;
                    return (
                        Some(Overlay::Models(ModelModal::Models {
                            connection,
                            models,
                            selected,
                            manual: false,
                            manual_input,
                            query,
                            error,
                        })),
                        Action::None,
                    );
                }
                if Self::filter_key(&mut query, code, modifiers) {
                    selected = 0;
                    return (
                        Some(Overlay::Models(ModelModal::Models {
                            connection,
                            models,
                            selected,
                            manual: false,
                            manual_input,
                            query,
                            error,
                        })),
                        Action::None,
                    );
                }
                let filtered = model_filter(&models, query.as_deref());
                match code {
                    KeyCode::Up => selected = selected.saturating_sub(1),
                    KeyCode::Down => {
                        selected = (selected + 1).min(filtered.len().saturating_sub(1));
                    }
                    KeyCode::Char('p' | 'P') => {
                        return (
                            Some(Overlay::Models(ModelModal::Providers { selected: 0, query: None })),
                            Action::None,
                        );
                    }
                    KeyCode::Char('r' | 'R') if connection.kind != ProviderKind::GonkaCode => {
                        let request_id = self.allocate_model_fetch();
                        return (
                            Some(Overlay::Models(ModelModal::Loading {
                                connection: connection.clone(),
                            })),
                            Action::FetchModels(request_id, connection),
                        );
                    }
                    // Tab switches to the Custom entry, like `m`.
                    KeyCode::Tab | KeyCode::Char('m' | 'M') if connection.kind != ProviderKind::GonkaCode => {
                        return (
                            Some(Overlay::Models(ModelModal::Models {
                                connection,
                                models,
                                selected,
                                manual: true,
                                manual_input: InputEditor::default(),
                                query,
                                error: None,
                            })),
                            Action::None,
                        );
                    }
                    KeyCode::Char('e' | 'E') => {
                        let mut connection = connection;
                        // Cycle within the selected model's advertised
                        // efforts when it lists any, else the built-ins —
                        // the same cycle Ctrl+E uses after connecting.
                        let advertised: &[ThinkingEffort] = filtered
                            .get(selected)
                            .and_then(|&index| models.get(index))
                            .map(|model| model.supported_efforts.as_slice())
                            .unwrap_or(&[]);
                        let candidates = effort_cycle_candidates(
                            advertised,
                            connection.thinking_effort.as_ref(),
                        );
                        let current = connection.thinking_effort.clone();
                        connection.thinking_effort =
                            next_effort_among(current.as_ref(), &candidates);
                        return (
                            Some(Overlay::Models(ModelModal::Models {
                                connection,
                                models,
                                selected,
                                manual: false,
                                manual_input,
                                query,
                                error,
                            })),
                            Action::None,
                        );
                    }
                    KeyCode::Enter => {
                        if let Some(model) = filtered.get(selected).and_then(|&index| models.get(index).cloned()) {
                            let mut connection = connection;
                            connection.model = model.id;
                            return (None, Action::ConnectProvider(connection));
                        }
                        // Empty list: Enter re-runs detection and lists every
                        // model the provider exposes. While a search is
                        // active with no matches, Enter simply stays put.
                        if query.is_none() {
                            let request_id = self.allocate_model_fetch();
                            return (
                                Some(Overlay::Models(ModelModal::Loading {
                                    connection: connection.clone(),
                                })),
                                Action::FetchModels(request_id, connection),
                            );
                        }
                    }
                    KeyCode::Esc => return (None, Action::None),
                    _ => {}
                }
                (
                    Some(Overlay::Models(ModelModal::Models {
                        connection,
                        models,
                        selected,
                        manual: false,
                        manual_input,
                        query,
                        error,
                    })),
                    Action::None,
                )
            }
        }
    }

    fn seal_streams(&mut self) {
        for entry in &mut self.entries {
            match entry {
                ChatEntry::Assistant { streaming, .. } | ChatEntry::Thinking { streaming, .. } => {
                    *streaming = false;
                }
                _ => {}
            }
        }
    }

    fn seal_thinking(&mut self) {
        if let Some(ChatEntry::Thinking { streaming, .. }) = self.entries.last_mut() {
            *streaming = false;
        }
    }

    fn set_tool_output(&mut self, id: &str, output: String, live_error: Option<bool>) -> bool {
        for entry in self.entries.iter_mut().rev() {
            if let ChatEntry::Tool(tool) = entry {
                if tool.id == id {
                    tool.duration = live_error.map(|_| tool.started_at.elapsed());
                    // A saved tool message has no error flag. For file edits,
                    // recognize the success receipts so a failed write never
                    // comes back as "Wrote" when a session is resumed.
                    let is_error = live_error.unwrap_or_else(|| {
                        if output.starts_with("[Pruned:") {
                            return false;
                        }
                        match tool.name.as_str() {
                            "create_file" => !output.starts_with("created "),
                            "patch_file" => !output.starts_with("ok ("),
                            _ => output == "interrupted by user",
                        }
                    });
                    tool.output = Some(ToolOutput::finished(output, is_error));
                    return true;
                }
            }
        }
        false
    }

    /// Appends one streamed chunk to a still-running exec block. The final
    /// `ToolResult` later replaces this growing buffer.
    fn append_tool_output(&mut self, id: &str, chunk: String) {
        for entry in self.entries.iter_mut().rev() {
            if let ChatEntry::Tool(tool) = entry {
                if tool.id == id {
                    match &mut tool.output {
                        Some(output) => output.text.push_str(&chunk),
                        None => {
                            tool.output = Some(ToolOutput {
                                text: chunk,
                                is_error: false,
                                finished: false,
                            });
                        }
                    }
                    return;
                }
            }
        }
    }

    fn block_ids(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter_map(|entry| match entry {
                ChatEntry::Thinking { id, .. } => Some(id.clone()),
                ChatEntry::Subagent(block) => Some(block.id.clone()),
                ChatEntry::Tool(tool) if !matches!(tool.name.as_str(), "ask_user" | "use_skill") => {
                    Some(tool.id.clone())
                }
                _ => None,
            })
            .collect()
    }

    fn toggle_block(&mut self, id: &str) {
        let row = self.render_chat_viewport(self.chat_width).chat.blocks.iter()
            .find(|block| block.id == id)
            .map_or(0, |block| block.start.min(usize::from(self.chat_viewport) / 2));
        let Some((entry, expanded)) = self.entries.iter_mut().enumerate().find_map(|(index, entry)| match entry {
            ChatEntry::Thinking { id: block_id, expanded, .. } if block_id.as_str() == id => Some((index, expanded)),
            ChatEntry::Subagent(block) if block.id == id => Some((index, &mut block.expanded)),
            ChatEntry::Tool(tool) if tool.id == id && !matches!(tool.name.as_str(), "use_skill" | "ask_user") => Some((index, &mut tool.expanded)),
            _ => None,
        }) else {
            return;
        };
        *expanded = !*expanded;
        let rendered = self.render_chat_entry(self.chat_width, entry);
        let line = rendered.blocks.first().map_or(0, |block| block.start);
        self.focused_block = Some(id.to_string());
        self.follow_tail = false;
        self.chat_scroll = self.move_chat_position(self.chat_width, ChatPosition { entry, line }, -(row as i32));
    }

    fn cycle_block(&mut self, delta: i32) {
        let ids = self.block_ids();
        if ids.is_empty() {
            return;
        }
        let current = self
            .focused_block
            .as_ref()
            .and_then(|id| ids.iter().position(|candidate| candidate == id));
        let next = match current {
            Some(index) => (index as i32 + delta).rem_euclid(ids.len() as i32) as usize,
            None if delta < 0 => ids.len() - 1,
            None => 0,
        };
        let id = ids[next].clone();
        self.toggle_block(&id);
    }

    fn toggle_last_block(&mut self) {
        if let Some(id) = self.block_ids().pop() {
            self.toggle_block(&id);
        }
    }

    /// Ctrl+Y: queue an OSC 52 copy of the focused/expanded block when one
    /// is open, otherwise of the last assistant reply. The CLI flushes
    /// `pending_copy` to the terminal after the next draw.
    fn copy_selection(&mut self) {
        let text = self
            .focused_block
            .as_deref()
            .and_then(|id| self.block_copy_text(id))
            .or_else(|| {
                self.entries.iter().rev().find_map(|entry| match entry {
                    ChatEntry::Assistant { text, .. } if !text.trim().is_empty() => {
                        Some(text.trim().to_string())
                    }
                    _ => None,
                })
            });
        match text {
            Some(text) => {
                self.set_footer(
                    "copied to clipboard".to_string(),
                    FooterTone::Success,
                    Some(Duration::from_secs(3)),
                );
                self.pending_copy = Some(text);
            }
            None => self.set_footer(
                "nothing to copy yet".to_string(),
                FooterTone::Info,
                Some(Duration::from_secs(3)),
            ),
        }
    }

    fn block_copy_text(&self, id: &str) -> Option<String> {
        for entry in &self.entries {
            match entry {
                ChatEntry::Tool(block) if block.id == id && block.expanded => {
                    return block
                        .output
                        .as_ref()
                        .map(|output| output.text.clone())
                        .or_else(|| serde_json::to_string_pretty(&block.arguments).ok());
                }
                ChatEntry::Thinking { id: block_id, text, expanded, .. }
                    if block_id == id && *expanded =>
                {
                    return Some(text.clone());
                }
                ChatEntry::Subagent(block) if block.id == id && block.expanded => {
                    let mut text = format!(
                        "{} [{}] · model {} · {}{}\nTask: {}",
                        block.name,
                        block.id,
                        block.model,
                        block.status.label(),
                        if block.background { " · background" } else { "" },
                        block.task
                    );
                    if let Some(summary) = &block.summary {
                        text.push_str(&format!("\nReport:\n{summary}"));
                    }
                    return Some(text);
                }
                _ => {}
            }
        }
        None
    }

    pub fn take_pending_copy(&mut self) -> Option<String> {
        self.pending_copy.take()
    }

    // Retained for the block-focus workflow; Ctrl+E now cycles effort, so
    // clicks and Ctrl+T are the remaining ways to toggle a focused block.
    #[allow(dead_code)]
    fn toggle_focused_block(&mut self) {
        if let Some(id) = self.focused_block.clone() {
            self.toggle_block(&id);
        }
    }
}

fn inspector_heading(lines: &mut Vec<Line<'static>>, title: &str) {
    lines.push(Line::from(Span::styled(
        title.to_string(),
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
    )));
}

/// One `Label       value` inspector row, wrapped under the value column.
fn inspector_kv(lines: &mut Vec<Line<'static>>, label: &str, value: &str, width: usize) {
    const LABEL_WIDTH: usize = 13;
    for (index, part) in wrap_inspector_text(value, width.saturating_sub(LABEL_WIDTH).max(1))
        .iter()
        .enumerate()
    {
        let label_text = if index == 0 {
            format!("{label:<LABEL_WIDTH$}")
        } else {
            " ".repeat(LABEL_WIDTH)
        };
        lines.push(Line::from(vec![
            Span::styled(label_text, Style::default().fg(DIM)),
            Span::styled(part.clone(), Style::default().fg(TEXT)),
        ]));
    }
}

/// Word-wraps `text` to `width` columns, hard-splitting overlong words.
fn wrap_inspector_text(text: &str, width: usize) -> Vec<String> {
    if width == 0 || text.trim().is_empty() {
        return vec![String::new()];
    }
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    for word in text.split_whitespace() {
        let mut rest = word;
        while !rest.is_empty() {
            let used = current.width() + usize::from(!current.is_empty());
            let available = width.saturating_sub(used);
            if rest.width() <= available {
                if !current.is_empty() {
                    current.push(' ');
                }
                current.push_str(rest);
                rest = "";
            } else if available == 0 {
                lines.push(std::mem::take(&mut current));
            } else {
                // Fill this line with as much of the word as fits.
                let mut take_width = 0usize;
                let mut take_chars = 0usize;
                for character in rest.chars() {
                    let char_width = character.width().unwrap_or(0);
                    if take_width + char_width > available {
                        break;
                    }
                    take_width += char_width;
                    take_chars += character.len_utf8();
                }
                if take_chars == 0 {
                    if current.is_empty() {
                        // Single character wider than the column: take it anyway.
                        take_chars = rest.chars().next().map(char::len_utf8).unwrap_or(0);
                    } else {
                        lines.push(std::mem::take(&mut current));
                        continue;
                    }
                }
                let (head, tail) = rest.split_at(take_chars);
                if !current.is_empty() {
                    current.push(' ');
                }
                current.push_str(head);
                lines.push(std::mem::take(&mut current));
                rest = tail;
            }
        }
    }
    if !current.is_empty() || lines.is_empty() {
        lines.push(current);
    }
    lines
}

pub fn approval_preview(request: &ApprovalRequest) -> Vec<String> {
    // A real diff from the core beats the argument dump: it shows context,
    // line numbers and exactly what the edit will change.
    if let Some(diff) = request.diff.as_deref() {
        if !diff.trim().is_empty() {
            return diff.lines().map(str::to_string).collect();
        }
    }
    match request.tool.as_str() {
        "patch_file" => patch_preview(&request.arguments),
        "create_file" => create_preview(&request.arguments),
        "exec" => exec_preview(&request.arguments),
        _ => serde_json::to_string_pretty(&request.arguments)
            .map(|text| text.lines().map(str::to_string).collect())
            .unwrap_or_else(|_| vec![request.arguments.to_string()]),
    }
}

fn create_preview(arguments: &Value) -> Vec<String> {
    let path = string_argument(arguments, "path").unwrap_or("?");
    let mut lines = vec![format!("Write {path}")];
    if let Some(content) = string_argument(arguments, "content") {
        lines.extend(content.lines().map(|line| format!("+ {line}")));
    }
    lines
}

fn patch_preview(arguments: &Value) -> Vec<String> {
    let path = string_argument(arguments, "path").unwrap_or("?");
    let mut lines = vec![format!("Edit {path}")];
    if let Some(patches) = arguments.get("patches").and_then(Value::as_array) {
        if patches.len() > 1 {
            lines.push(format!("{} patches", patches.len()));
        }
        for patch in patches {
            if let (Some(s), Some(r)) = (string_argument(patch, "search"), string_argument(patch, "replace")) {
                lines.extend(s.lines().map(|line| format!("- {line}")));
                lines.extend(r.lines().map(|line| format!("+ {line}")));
            }
        }
        return lines;
    }
    let search = string_argument(arguments, "search")
        .or_else(|| string_argument(arguments, "old_text"))
        .or_else(|| string_argument(arguments, "old"));
    let replace = string_argument(arguments, "replace")
        .or_else(|| string_argument(arguments, "new_text"))
        .or_else(|| string_argument(arguments, "new"));
    match (search, replace) {
        (Some(search), Some(replace)) => {
            lines.extend(search.lines().map(|line| format!("- {line}")));
            lines.extend(replace.lines().map(|line| format!("+ {line}")));
        }
        _ => {
            if let Ok(pretty) = serde_json::to_string_pretty(arguments) {
                lines.extend(pretty.lines().map(str::to_string));
            }
        }
    }
    lines
}

fn exec_preview(arguments: &Value) -> Vec<String> {
    let command = string_argument(arguments, "cmd")
        .or_else(|| string_argument(arguments, "command"))
        .unwrap_or("?");
    vec![format!("$ {command}")]
}

fn string_argument<'a>(arguments: &'a Value, key: &str) -> Option<&'a str> {
    arguments.get(key).and_then(Value::as_str)
}

pub const THINKING_EFFORTS: &[(Option<ThinkingEffort>, &str, &str)] = &[
    (None, "Auto", "Keep the provider default"),
    (Some(ThinkingEffort::Low), "Low", "Low reasoning budget"),
    (Some(ThinkingEffort::Medium), "Medium", "Balanced reasoning budget"),
    (Some(ThinkingEffort::High), "High", "High reasoning budget"),
    (Some(ThinkingEffort::XHigh), "XHigh", "Extra high (model-dependent)"),
    (Some(ThinkingEffort::Max), "Max", "Maximum (model-dependent)"),
];

/// Coarse ordering of canonical effort names, for fallback suggestions.
fn effort_rank(canonical: &str) -> u8 {
    match canonical {
        "minimal" | "min" | "minimum" => 0,
        "low" => 1,
        "medium" | "med" => 2,
        "high" => 3,
        "xhigh" | "x-high" | "x_high" => 4,
        "max" | "maximum" => 5,
        _ => 3,
    }
}

fn effort_index(effort: Option<&ThinkingEffort>) -> usize {
    THINKING_EFFORTS
        .iter()
        .position(|row| row.0.as_ref() == effort)
        .unwrap_or(0)
}

/// Builds every row the `/thinking` picker shows. Fetched (model-advertised)
/// efforts come first, in the order the provider listed them, including
/// model-specific names with no built-in equivalent. Built-in efforts the
/// model did not advertise remain listed afterwards, marked as such, so
/// nothing that used to be selectable disappears; a currently selected
/// custom effort is always present too. With no fetched efforts (provider
/// advertises none, or no fetch has landed yet) the row set is exactly the
/// built-in list plus Auto.
pub fn build_thinking_rows(
    supported: &[ThinkingEffort],
    model: &str,
    current: Option<&ThinkingEffort>,
) -> Vec<ThinkingEffortRow> {
    let mut rows = vec![ThinkingEffortRow {
        effort: None,
        label: "Auto".to_string(),
        description: "Keep the provider default".to_string(),
        advertised: true,
    }];
    let mut seen: Vec<String> = Vec::new();
    if supported.is_empty() {
        for (effort, label, description) in THINKING_EFFORTS.iter().skip(1) {
            if let Some(effort) = effort {
                seen.push(effort.canonical());
            }
            rows.push(ThinkingEffortRow {
                effort: effort.clone(),
                label: label.to_string(),
                description: description.to_string(),
                advertised: true,
            });
        }
    } else {
        for effort in supported {
            let key = effort.canonical();
            if matches!(key.as_str(), "auto" | "default") || seen.contains(&key) {
                continue;
            }
            seen.push(key.clone());
            let builtin_description = THINKING_EFFORTS
                .iter()
                .find(|(builtin, _, _)| {
                    builtin
                        .as_ref()
                        .is_some_and(|builtin| builtin.canonical() == key)
                })
                .map(|(_, _, description)| *description);
            let description = match builtin_description {
                Some(description) => format!("{description} · supported by {model}"),
                None => format!("Supported by {model} · model-specific"),
            };
            rows.push(ThinkingEffortRow {
                effort: Some(effort.clone()),
                label: effort.display_name(),
                description,
                advertised: true,
            });
        }
        for (effort, label, description) in THINKING_EFFORTS.iter().skip(1) {
            let key = effort.as_ref().map(ThinkingEffort::canonical);
            if key.is_some_and(|key| seen.contains(&key)) {
                continue;
            }
            rows.push(ThinkingEffortRow {
                effort: effort.clone(),
                label: label.to_string(),
                description: format!("{description} · built-in, not advertised by {model}"),
                advertised: false,
            });
        }
    }
    if let Some(current) = current {
        let key = current.canonical();
        if !rows.iter().any(|row| {
            row.effort
                .as_ref()
                .is_some_and(|effort| effort.canonical() == key)
        }) {
            rows.push(ThinkingEffortRow {
                effort: Some(current.clone()),
                label: current.display_name(),
                description: if supported.is_empty() {
                    "Currently selected · model-specific".to_string()
                } else {
                    format!("Currently selected · not advertised by {model}")
                },
                advertised: false,
            });
        }
    }
    rows
}

fn thinking_row_index(rows: &[ThinkingEffortRow], effort: Option<&ThinkingEffort>) -> usize {
    thinking_row_index_of(rows, effort).unwrap_or(0)
}

fn thinking_row_index_of(
    rows: &[ThinkingEffortRow],
    effort: Option<&ThinkingEffort>,
) -> Option<usize> {
    rows.iter().position(|row| {
        row.effort.as_ref().map(ThinkingEffort::canonical)
            == effort.map(ThinkingEffort::canonical)
    })
}

pub fn effort_label(effort: &Option<ThinkingEffort>) -> String {
    match effort {
        Some(effort) => effort.as_str().to_string(),
        None => "auto".to_string(),
    }
}

pub fn effort_color(effort: &Option<ThinkingEffort>) -> Color {
    match effort {
        None => Color::DarkGray,
        Some(ThinkingEffort::Minimal) => Color::Rgb(153, 246, 228),
        Some(ThinkingEffort::Low) => Color::Rgb(94, 207, 170),
        Some(ThinkingEffort::Medium) => Color::Rgb(245, 183, 83),
        Some(ThinkingEffort::High) => Color::Rgb(245, 104, 111),
        Some(ThinkingEffort::XHigh) => Color::Rgb(223, 170, 253),
        Some(ThinkingEffort::Max) => Color::Rgb(174, 119, 249),
        // Model-specific efforts get a stable, name-derived color so every
        // fetched effort is visibly color-coded, even ones we have no
        // built-in palette entry for.
        Some(ThinkingEffort::Custom(name)) => custom_effort_color(name),
    }
}

fn custom_effort_color(name: &str) -> Color {
    // FNV-1a hash of the canonical name -> hue, so the same advertised
    // effort always renders in the same color across runs and rows.
    let mut hash: u32 = 0x811c_9dc5;
    for byte in name.trim().to_ascii_lowercase().bytes() {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    let hue = f32::from((hash % 360) as u16);
    let (red, green, blue) = hsl_to_rgb(hue, 0.72, 0.68);
    Color::Rgb(red, green, blue)
}

fn hsl_to_rgb(hue: f32, saturation: f32, lightness: f32) -> (u8, u8, u8) {
    let chroma = (1.0 - (2.0 * lightness - 1.0).abs()) * saturation;
    let x = chroma * (1.0 - ((hue / 60.0) % 2.0 - 1.0).abs());
    let offset = lightness - chroma / 2.0;
    let (red, green, blue) = if hue < 60.0 {
        (chroma, x, 0.0)
    } else if hue < 120.0 {
        (x, chroma, 0.0)
    } else if hue < 180.0 {
        (0.0, chroma, x)
    } else if hue < 240.0 {
        (0.0, x, chroma)
    } else if hue < 300.0 {
        (x, 0.0, chroma)
    } else {
        (chroma, 0.0, x)
    };
    let channel = |value: f32| (value + offset).clamp(0.0, 1.0).mul_add(255.0, 0.5) as u8;
    (channel(red), channel(green), channel(blue))
}

pub fn next_effort(effort: Option<ThinkingEffort>) -> Option<ThinkingEffort> {
    THINKING_EFFORTS[(effort_index(effort.as_ref()) + 1) % THINKING_EFFORTS.len()]
        .0
        .clone()
}

/// Effort cycle order for Ctrl+E / model-modal `e`: Auto first, then the
/// model's advertised efforts in provider order (or the built-ins when the
/// model advertises none), with the current effort appended if it is not
/// already in the cycle.
pub fn effort_cycle_candidates(
    supported: &[ThinkingEffort],
    current: Option<&ThinkingEffort>,
) -> Vec<Option<ThinkingEffort>> {
    let mut candidates: Vec<Option<ThinkingEffort>> = vec![None];
    let mut seen: Vec<String> = Vec::new();
    if supported.is_empty() {
        for (effort, _, _) in THINKING_EFFORTS.iter().skip(1) {
            if let Some(effort) = effort {
                seen.push(effort.canonical());
                candidates.push(Some(effort.clone()));
            }
        }
    } else {
        for effort in supported {
            let key = effort.canonical();
            if matches!(key.as_str(), "auto" | "default") || seen.contains(&key) {
                continue;
            }
            seen.push(key);
            candidates.push(Some(effort.clone()));
        }
    }
    if let Some(current) = current {
        let key = current.canonical();
        if key != "auto" && !seen.contains(&key) {
            candidates.push(Some(current.clone()));
        }
    }
    candidates
}

/// Next effort after `current` in `candidates` (wrapping); a current value
/// outside the cycle restarts at the first candidate (Auto).
pub fn next_effort_among(
    current: Option<&ThinkingEffort>,
    candidates: &[Option<ThinkingEffort>],
) -> Option<ThinkingEffort> {
    if candidates.is_empty() {
        return None;
    }
    let key = current.map(ThinkingEffort::canonical);
    match candidates
        .iter()
        .position(|candidate| candidate.as_ref().map(ThinkingEffort::canonical) == key)
    {
        Some(index) => candidates[(index + 1) % candidates.len()].clone(),
        None => candidates.first().cloned().flatten(),
    }
}

/// Dark end of the Pondering/Thinking gradient; the crest eases toward white,
/// so the label reads as a black↔white gradient.
const WAVE_DARK: u8 = 28;

/// A black↔white gradient band scrolls across the label — the moving, spreading
/// gradient shared by the Pondering and Thinking chips. Brightness follows a
/// smooth cosine over the label width, so the whole word reads as one
/// continuous gradient rather than a single moving dot.
fn wave_style(index: usize, count: usize, frame: u64) -> Style {
    let count = count.max(1) as f32;
    let position = index as f32 / count;
    // Scroll speed in label-widths per tick; wrapped so the band slides
    // without a jump when it reaches the end of the label.
    let phase = (frame as f32 * 0.035).rem_euclid(1.0);
    // 0 at the trough, 1 at the crest; one full period across the label.
    let wave = 0.5 - 0.5 * (std::f32::consts::TAU * (position - phase)).cos();
    let level = (WAVE_DARK as f32 + (255.0 - WAVE_DARK as f32) * wave).round() as u8;
    Style::default()
        .fg(Color::Rgb(level, level, level))
        .add_modifier(Modifier::BOLD)
}

fn line_style(selected: bool, color: Color) -> Style {
    if selected {
        Style::default().fg(color).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(color)
    }
}

/// Status mark for a tool title. The text is available when the block opens.
fn tool_mark(tool: &ToolBlock) -> &'static str {
    match &tool.output {
        Some(output) if output.finished && output.is_error => "✗",
        Some(output) if output.finished && output.text.starts_with("[Pruned:") => "·",
        Some(output) if output.finished => {
            if matches!(tool.name.as_str(), "create_file" | "patch_file")
                && output.text.lines().skip(1).any(|line| line.starts_with("warning: "))
            {
                "⚠"
            } else {
                "✓"
            }
        }
        _ => "⏳",
    }
}

/// Elapsed-time suffix for a finished tool, e.g. ` · 1.2s`.
fn tool_time(tool: &ToolBlock) -> String {
    match (&tool.output, tool.duration) {
        (Some(_), Some(duration)) => format!(" · {}", format_duration(duration)),
        _ => String::new(),
    }
}

fn format_duration(duration: Duration) -> String {
    let seconds = duration.as_secs_f32();
    if seconds >= 60.0 {
        format!("{}m {:.0}s", seconds as u64 / 60, seconds % 60.0)
    } else if seconds >= 10.0 {
        format!("{seconds:.0}s")
    } else {
        format!("{seconds:.1}s")
    }
}

/// Renders a search/replace diff: paired lines get word-level emphasis,
/// leftovers are plain `-`/`+` rows. `limit` caps the shown diff lines.
fn push_diff_block(
    lines: &mut Vec<Line<'static>>,
    search: &str,
    replace: &str,
    width: usize,
    limit: usize,
) {
    let old: Vec<&str> = search.lines().collect();
    let new: Vec<&str> = replace.lines().collect();
    let pairs = old.len().min(new.len());
    let total = old.len().max(new.len());
    let mut shown = 0usize;
    for index in 0..total {
        if shown >= limit {
            break;
        }
        if index < pairs {
            let remaining = limit - shown;
            if remaining >= 2 {
                push_diff_pair(lines, old[index], new[index], width);
                shown += 2;
            } else {
                // Only one slot left: show the removal plainly.
                push_single_diff_line(lines, true, old[index], width);
                shown += 1;
            }
        } else if index < old.len() {
            push_single_diff_line(lines, true, old[index], width);
            shown += 1;
        } else {
            push_single_diff_line(lines, false, new[index], width);
            shown += 1;
        }
    }
    let extra = old.len() + new.len() - shown;
    if extra > 0 {
        let note = format!("… {extra} more diff lines");
        push_box_line(lines, &note, width, Style::default().fg(BORDER));
    }
}

fn push_single_diff_line(
    lines: &mut Vec<Line<'static>>,
    removal: bool,
    text: &str,
    width: usize,
) {
    let line = format!("{} {text}", if removal { "-" } else { "+" });
    let color = if removal { DIFF_REMOVED } else { DIFF_ADDED };
    push_box_line(lines, &line, width, Style::default().fg(color));
}

/// Renders a paired `-`/`+` diff line set with the unchanged prefix and
/// suffix kept normal and only the changed middle in bold.
fn push_diff_pair(lines: &mut Vec<Line<'static>>, old: &str, new: &str, width: usize) {
    let remove_color = DIFF_REMOVED;
    let add_color = DIFF_ADDED;
    let old_chars: Vec<char> = old.chars().collect();
    let new_chars: Vec<char> = new.chars().collect();
    let mut prefix = 0;
    while prefix < old_chars.len()
        && prefix < new_chars.len()
        && old_chars[prefix] == new_chars[prefix]
    {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix < old_chars.len() - prefix
        && suffix < new_chars.len() - prefix
        && old_chars[old_chars.len() - 1 - suffix] == new_chars[new_chars.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let span = |text: String, base: Color, changed: bool| -> Span<'static> {
        let mut style = Style::default().fg(base);
        if changed {
            style = style.add_modifier(Modifier::BOLD);
        }
        Span::styled(text, style)
    };
    let segment = |chars: &[char], range: (usize, usize), base: Color, changed: bool| -> Span<'static> {
        span(chars[range.0..range.1].iter().collect(), base, changed)
    };

    let mut removal = vec![span("- ".to_string(), remove_color, false)];
    if prefix > 0 {
        removal.push(segment(&old_chars, (0, prefix), remove_color, false));
    }
    if old_chars.len() - suffix > prefix {
        removal.push(segment(&old_chars, (prefix, old_chars.len() - suffix), remove_color, true));
    }
    if suffix > 0 {
        removal.push(segment(&old_chars, (old_chars.len() - suffix, old_chars.len()), remove_color, false));
    }
    let mut addition = vec![span("+ ".to_string(), add_color, false)];
    if prefix > 0 {
        addition.push(segment(&new_chars, (0, prefix), add_color, false));
    }
    if new_chars.len() - suffix > prefix {
        addition.push(segment(&new_chars, (prefix, new_chars.len() - suffix), add_color, true));
    }
    if suffix > 0 {
        addition.push(segment(&new_chars, (new_chars.len() - suffix, new_chars.len()), add_color, false));
    }

    push_spans_wrapped(lines, removal, width);
    push_spans_wrapped(lines, addition, width);
}

/// Wraps a styled line inside the expanded diff box.
fn push_spans_wrapped(lines: &mut Vec<Line<'static>>, spans: Vec<Span<'static>>, width: usize) {
    let content_width = width.saturating_sub(4).max(1);
    let flat: Vec<(char, Style)> = spans
        .iter()
        .flat_map(|span| span.content.chars().map(move |c| (c, span.style)))
        .collect();
    for chunk in chunk_chars(&flat, content_width) {
        let mut row = vec![Span::styled("│ ", Style::default().fg(BORDER))];
        row.extend(
            chunk
                .iter()
                .map(|(character, style)| Span::styled(character.to_string(), *style)),
        );
        let used: usize = chunk
            .iter()
            .map(|(character, _)| UnicodeWidthChar::width(*character).unwrap_or(0))
            .sum();
        let padding = content_width.saturating_sub(used);
        row.push(Span::styled(
            format!("{} │", " ".repeat(padding)),
            Style::default().fg(BORDER),
        ));
        lines.push(Line::from(row));
    }
}

fn chunk_chars(chars: &[(char, Style)], width: usize) -> Vec<Vec<(char, Style)>> {
    let mut chunks = Vec::new();
    let mut current = Vec::new();
    let mut used = 0usize;
    for &(character, style) in chars {
        let character_width = UnicodeWidthChar::width(character).unwrap_or(0);
        if used + character_width > width && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
            used = 0;
        }
        current.push((character, style));
        used += character_width;
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Splits one `NNN | content` read-output line into dim number, border pipe
/// and text-content spans for both compact and expanded file output.
fn read_line_spans(source: &str, base_color: Color) -> Vec<Span<'static>> {
    if let Some(position) = source.find(" | ") {
        let (number, rest) = source.split_at(position);
        if number.chars().all(|character| character.is_ascii_digit()) && !number.is_empty() {
            return vec![
                Span::styled(number.to_string(), Style::default().fg(DIM)),
                Span::styled(" | ".to_string(), Style::default().fg(BORDER)),
                Span::styled(rest[3..].to_string(), Style::default().fg(base_color)),
            ];
        }
    }
    vec![Span::styled(source.to_string(), Style::default().fg(BORDER))]
}

/// Box-layout read line: dim number, border pipe, text content, wrapped
/// continuations aligned under the content column.
fn push_read_box_line(lines: &mut Vec<Line<'static>>, source: &str, width: usize) {
    if width < 6 {
        lines.push(Line::from(Span::styled(
            source.to_string(),
            Style::default().fg(TEXT),
        )));
        return;
    }
    let inner = width - 4;
    let spans = read_line_spans(source, TEXT);
    if spans.len() == 1 {
        // Header or metadata line — muted.
        push_box_line(lines, source, width, Style::default().fg(BORDER));
        return;
    }
    let number_width = spans[0].content.width();
    let content_width = inner.saturating_sub(number_width + 3).max(1);
    let wrapped = hard_wrap(&spans[2].content, content_width);
    for (index, line) in wrapped.iter().enumerate() {
        let mut row = vec![Span::styled("│ ", Style::default().fg(BORDER))];
        if index == 0 {
            row.push(spans[0].clone());
            row.push(Span::styled(" | ", Style::default().fg(BORDER)));
        } else {
            row.push(Span::styled(
                " ".repeat(number_width),
                Style::default().fg(DIM),
            ));
            row.push(Span::styled("   ", Style::default().fg(BORDER)));
        }
        row.push(Span::styled(line.clone(), Style::default().fg(TEXT)));
        let used = number_width + 3 + line.width();
        row.push(Span::styled(
            format!("{} │", " ".repeat(inner.saturating_sub(used))),
            Style::default().fg(BORDER),
        ));
        lines.push(Line::from(row));
    }
}

fn render_question_tool(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolBlock,
    width: usize,
    selected: bool,
) {
    let question = string_argument(&tool.arguments, "question")
        .map(str::trim)
        .filter(|question| !question.is_empty());
    if let Some(question) = question {
        push_prefixed(lines, question, width, "? ", line_style(selected, OUR_TEXT));
    } else {
        push_prefixed(lines, "Question", width, "? ", line_style(selected, TOOL));
    }
    if let Some(output) = &tool.output {
        // Restored sessions currently don't carry the tool's error flag.
        if output.is_error
            || question.is_none()
            || output.text.starts_with("[Pruned:")
            || matches!(output.text.as_str(), "interrupted by user" | "the user did not answer")
        {
            push_prefixed(lines, &output.text, width, "  ", Style::default().fg(DIM));
        } else {
            push_user_box(lines, &output.text, width);
        }
    }
}

/// User-facing labels only. Tool IDs and arguments on the wire stay unchanged.
pub fn tool_display_name(name: &str, completed: bool) -> Cow<'static, str> {
    // Bridged sub-agent tool calls are named `[agent-name] tool_name`; show
    // them as an indented-looking `agent › Tool` label so parallel agents
    // stay easy to follow.
    if let Some(rest) = name.strip_prefix('[') {
        if let Some((agent, tool)) = rest.split_once("] ") {
            return Cow::Owned(format!(
                "{agent} › {}",
                tool_display_name(tool, completed)
            ));
        }
    }
    let label = match name {
        "read" | "read_lines" => "Read",
        "exec" => "Execute",
        "create_file" if completed => "Wrote",
        "create_file" => "Write",
        "patch_file" if completed => "Edited",
        "patch_file" => "Edit",
        "grep" => "Search",
        "web_search" => "Web Search",
        "web_fetch" => "Fetch",
        "mcp_login" => "MCP Sign-in",
        "glob" => "Find Files",
        "git_status" => "Git Status",
        "git_diff" => "Git Diff",
        "git_log" => "Git History",
        "todo" => "Tasks",
        "ask_user" => "Question",
        "use_skill" => "Load Skill",
        "list_models" | "models" => "List Models",
        "spawn_agent" => "Run Agent",
        "spawn_agents" => "Run Agents",
        "wait_agent" | "wait_agents" | "wait_subagent" | "wait_subagents" => "Wait Agents",
        "list_agents" | "subagents" => "List Sub-agents",
        "tool" | "" => "Tool",
        remote if remote.starts_with("mcp__") => {
            let label = remote[5..].rsplit_once('_').map_or(&remote[5..], |(label, _)| label);
            return Cow::Owned(format!("MCP {}", label.replace('_', " ")));
        }
        other => {
            let title = other
                .split(|c: char| c == '_' || c == '-' || c.is_whitespace())
                .filter_map(|word| {
                    let mut chars = word.chars();
                    let first = chars.next()?;
                    Some(first.to_uppercase().chain(chars).collect::<String>())
                })
                .collect::<Vec<_>>()
                .join(" ");
            return if title.is_empty() { Cow::Borrowed("Tool") } else { Cow::Owned(title) };
        }
    };
    Cow::Borrowed(label)
}

/// Strips a bridged `[agent-name] ` prefix from a tool name.
fn base_tool_name(name: &str) -> &str {
    if let Some(rest) = name.strip_prefix('[') {
        if let Some((_, tool)) = rest.split_once("] ") {
            return tool;
        }
    }
    name
}

fn tool_subject(tool: &ToolBlock) -> Option<&str> {
    let args = &tool.arguments;
    match base_tool_name(&tool.name) {
        "read" | "read_lines" | "create_file" | "patch_file" | "git_diff" | "git_log" => {
            string_argument(args, "path")
        }
        "exec" => string_argument(args, "cmd").or_else(|| string_argument(args, "command")),
        "grep" | "glob" => string_argument(args, "pattern"),
        "web_search" => string_argument(args, "query"),
        "web_fetch" | "mcp_login" => string_argument(args, "url"),
        "use_skill" | "spawn_agent" => string_argument(args, "name"),
        "list_models" => string_argument(args, "query"),
        "wait_agent" | "wait_agents" | "wait_subagent" | "wait_subagents" => {
            string_argument(args, "id")
        }
        _ => None,
    }
}

fn tool_heading(tool: &ToolBlock, expanded: bool) -> String {
    let completed = tool.output.as_ref().is_some_and(|output| {
        output.finished && !output.is_error && !output.text.starts_with("[Pruned:")
    });
    let mut title = format!("{} {}", tool_mark(tool), tool_display_name(&tool.name, completed));
    if let Some(subject) = tool_subject(tool).map(str::trim).filter(|text| !text.is_empty()) {
        let mut rows = subject.lines();
        if let Some(line) = rows.next() {
            let clean: String = line.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
            let subject = if rows.next().is_some() { format!("{clean}…") } else { clean };
            title.push(' ');
            if tool.name == "web_search" {
                title.push('"');
            }
            title.push_str(&truncate_width(&subject, 96));
            if tool.name == "web_search" {
                title.push('"');
            }
        }
    }
    if expanded {
        title.push_str(&tool_time(tool));
    }
    title
}

fn patch_pairs(arguments: &Value) -> Vec<(&str, &str)> {
    fn pair(patch: &Value) -> Option<(&str, &str)> {
        let search = string_argument(patch, "search").or_else(|| string_argument(patch, "old_text"));
        let replace = string_argument(patch, "replace").or_else(|| string_argument(patch, "new_text"));
        search.zip(replace)
    }
    if let Some(patches) = arguments.get("patches").and_then(Value::as_array) {
        patches.iter().filter_map(pair).collect()
    } else {
        pair(arguments).into_iter().collect()
    }
}

fn subagent_mark(block: &SubagentBlock, spinner: &'static str) -> &'static str {
    match block.status {
        SubagentStatus::Running => spinner,
        SubagentStatus::Completed => "✓",
        SubagentStatus::Failed => "✗",
        SubagentStatus::Cancelled => "○",
    }
}

fn subagent_heading(block: &SubagentBlock, spinner: &'static str, expanded: bool) -> String {
    let mut title = format!(
        "{} Agent {} · {}",
        subagent_mark(block, spinner),
        block.name,
        if block.model.is_empty() {
            "-"
        } else {
            block.model.as_str()
        }
    );
    if block.background {
        title.push_str(" · background");
    }
    if block.readonly {
        title.push_str(" · read-only");
    }
    if block.tool_count > 0 {
        title.push_str(&format!(
            " · {} tool{}",
            block.tool_count,
            if block.tool_count == 1 { "" } else { "s" }
        ));
    }
    match block.status {
        SubagentStatus::Running => {
            if let Some(activity) = &block.last_activity {
                title.push_str(&format!(" · {activity}"));
            }
            title.push_str(" · running");
        }
        status => {
            let elapsed = block
                .duration
                .unwrap_or_else(|| block.started_at.elapsed());
            title.push_str(&format!(
                " · {} · {}",
                status.label(),
                format_duration(elapsed)
            ));
        }
    }
    let _ = expanded;
    title
}

fn render_subagent_compact(
    lines: &mut Vec<Line<'static>>,
    block: &SubagentBlock,
    width: usize,
    selected: bool,
    spinner: &'static str,
) {
    lines.push(Line::from(vec![
        Span::styled("▸ ", Style::default().fg(BORDER)),
        Span::styled(
            truncate_width(&subagent_heading(block, spinner, false), width.saturating_sub(2)),
            line_style(selected, TOOL),
        ),
    ]));
}

fn render_subagent_expanded(
    lines: &mut Vec<Line<'static>>,
    block: &SubagentBlock,
    width: usize,
    wrap_width: usize,
    selected: bool,
    spinner: &'static str,
) {
    lines.push(
        border_line(
            wrap_width,
            &format!("▾ {}", subagent_heading(block, spinner, true)),
            '┌',
            '┐',
            TOOL,
        )
        .style(line_style(selected, TOOL)),
    );
    let inner = width.saturating_sub(4).max(1);
    let task = if block.task.trim().is_empty() {
        "(no task text)"
    } else {
        block.task.trim()
    };
    for line in hard_wrap(&format!("Task: {task}"), inner) {
        push_box_line(lines, &line, wrap_width, Style::default().fg(OUR_TEXT));
    }
    let meta = format!(
        "Model: {} · id: {} · {} · {}{}",
        if block.model.is_empty() {
            "-"
        } else {
            block.model.as_str()
        },
        block.id,
        if block.readonly {
            "read-only"
        } else {
            "workspace-write"
        },
        if block.background {
            "background"
        } else {
            "foreground"
        },
        if let Some(activity) = &block.last_activity {
            format!(" · last: {activity}")
        } else {
            String::new()
        }
    );
    for line in hard_wrap(&meta, inner) {
        push_box_line(lines, &line, wrap_width, Style::default().fg(BORDER));
    }
    if let Some(summary) = &block.summary {
        for (index, line) in summary.lines().enumerate() {
            let text = if index == 0 {
                format!("Report: {line}")
            } else {
                format!("        {line}")
            };
            for wrapped in hard_wrap(&text, inner) {
                let style = if block.status == SubagentStatus::Failed {
                    Style::default().fg(ERROR)
                } else {
                    Style::default().fg(ASSISTANT)
                };
                push_box_line(lines, &wrapped, wrap_width, style);
            }
        }
    } else if block.status == SubagentStatus::Running {
        push_box_line(
            lines,
            "working…",
            wrap_width,
            Style::default().fg(BORDER),
        );
    }
    lines.push(border_line(wrap_width, "", '└', '┘', TOOL));
}

fn render_tool_compact(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolBlock,
    width: usize,
    selected: bool,
) {
    lines.push(Line::from(vec![
        Span::styled("▸ ", Style::default().fg(BORDER)),
        Span::styled(
            truncate_width(&tool_heading(tool, false), width.saturating_sub(2)),
            line_style(selected, TOOL),
        ),
    ]));
}

const TOOL_DETAIL_LIMIT: usize = 500;

fn render_tool_expanded(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolBlock,
    width: usize,
    selected: bool,
) {
    lines.push(
        border_line(width, &format!("▾ {}", tool_heading(tool, true)), '┌', '┐', TOOL)
            .style(line_style(selected, TOOL)),
    );
    match base_tool_name(&tool.name) {
        "read" | "read_lines" => render_read_detail(lines, tool, width),
        "patch_file" => {
            let pairs = patch_pairs(&tool.arguments);
            if pairs.is_empty() {
                push_tool_arguments(lines, tool, width);
            }
            for (search, replace) in pairs {
                push_diff_block(lines, search, replace, width, TOOL_DETAIL_LIMIT);
            }
        }
        "create_file" => {
            if let Some(content) = string_argument(&tool.arguments, "content") {
                push_diff_block(lines, "", content, width, TOOL_DETAIL_LIMIT);
            }
        }
        "exec" => {
            let command = string_argument(&tool.arguments, "cmd")
                .or_else(|| string_argument(&tool.arguments, "command"))
                .unwrap_or("?");
            for line in hard_wrap(&format!("$ {command}"), width.saturating_sub(4).max(1)) {
                push_box_line(lines, &line, width, Style::default().fg(USER));
            }
        }
        _ => push_tool_arguments(lines, tool, width),
    }
    if !matches!(base_tool_name(&tool.name), "read" | "read_lines") {
        push_tool_output(lines, tool, width, TOOL_DETAIL_LIMIT);
    }
    lines.push(border_line(width, "", '└', '┘', TOOL));
}

fn render_read_detail(lines: &mut Vec<Line<'static>>, tool: &ToolBlock, width: usize) {
    if let Some(output) = &tool.output {
        if output.text.starts_with("[Pruned:") {
            push_box_line(lines, &output.text, width, Style::default().fg(WARNING));
        } else {
            // Tool output already carries true line numbers and a header.
            let shown: Vec<&str> = output.text.lines().take(TOOL_DETAIL_LIMIT).collect();
            for source in &shown {
                push_read_box_line(lines, source, width);
            }
            let total = output.text.lines().count();
            if total > shown.len() {
                push_box_line(
                    lines,
                    &format!("… {} more lines", total - shown.len()),
                    width,
                    Style::default().fg(BORDER),
                );
            }
        }
    } else {
        push_box_line(lines, "reading…", width, Style::default().fg(BORDER));
    }
}

fn push_tool_arguments(lines: &mut Vec<Line<'static>>, tool: &ToolBlock, width: usize) {
    if let Ok(pretty) = serde_json::to_string_pretty(&tool.arguments) {
        let wrapped = hard_wrap(&pretty, width.saturating_sub(4).max(1));
        for line in wrapped.iter().take(TOOL_DETAIL_LIMIT) {
            push_box_line(lines, line, width, Style::default().fg(BORDER));
        }
        if wrapped.len() > TOOL_DETAIL_LIMIT {
            push_box_line(lines, "… more arguments", width, Style::default().fg(BORDER));
        }
    }
}

fn push_tool_output(lines: &mut Vec<Line<'static>>, tool: &ToolBlock, width: usize, limit: usize) {
    let Some(output) = &tool.output else {
        return;
    };
    if output.text.starts_with("[Pruned:") {
        push_box_line(lines, &output.text, width, Style::default().fg(WARNING));
        return;
    }
    let color = if output.is_error { ERROR } else { ASSISTANT };
    let wrapped = hard_wrap(&output.text, width.saturating_sub(4).max(1));
    for line in wrapped.iter().take(limit) {
        push_box_line(lines, line, width, Style::default().fg(color));
    }
    if wrapped.len() > limit {
        push_box_line(
            lines,
            &format!("… {} more output lines", wrapped.len() - limit),
            width,
            Style::default().fg(BORDER),
        );
    }
}

/// Bullet on the first line, hanging indent on the wrapped ones.
fn push_bulleted(
    lines: &mut Vec<Line<'static>>,
    text: &str,
    width: usize,
    bullet: Color,
    style: Style,
) {
    let content_width = width.saturating_sub(2).max(1);
    for (index, line) in hard_wrap(text, content_width).into_iter().enumerate() {
        lines.push(Line::from(vec![
            Span::styled(
                if index == 0 { "● " } else { "  " },
                Style::default().fg(bullet),
            ),
            Span::styled(line, style),
        ]));
    }
}

fn push_prefixed(
    lines: &mut Vec<Line<'static>>,
    text: &str,
    width: usize,
    prefix: &str,
    style: Style,
) {
    let content_width = width.saturating_sub(prefix.width()).max(1);
    for line in hard_wrap(text, content_width) {
        lines.push(Line::from(vec![
            Span::styled(prefix.to_string(), Style::default().fg(BORDER)),
            Span::styled(line, style),
        ]));
    }
}

fn push_user_box(lines: &mut Vec<Line<'static>>, text: &str, width: usize) {
    let style = Style::default().fg(USER_BOX_TEXT).bg(USER_BOX_BG);
    if width < 6 {
        for row in hard_wrap(text, width) {
            lines.push(Line::from(Span::styled(row, style)));
        }
        return;
    }
    let start = lines.len();
    lines.push(border_line(width, "", '╭', '╮', USER_BOX_BORDER));
    for row in hard_wrap(text, width - 4) {
        push_styled_box_line(lines, &row, width, style, USER_BOX_BORDER);
    }
    lines.push(border_line(width, "", '╰', '╯', USER_BOX_BORDER));
    for line in &mut lines[start..] {
        line.style = line.style.bg(USER_BOX_BG);
    }
}

fn push_box_line(lines: &mut Vec<Line<'static>>, content: &str, width: usize, style: Style) {
    push_styled_box_line(lines, content, width, style, BORDER);
}

fn push_styled_box_line(
    lines: &mut Vec<Line<'static>>,
    content: &str,
    width: usize,
    style: Style,
    border: Color,
) {
    if width < 4 {
        lines.push(Line::from(Span::styled(content.to_string(), style)));
        return;
    }
    let inner_width = width - 4;
    let content = truncate_width(content, inner_width);
    let padding = inner_width.saturating_sub(content.width());
    lines.push(Line::from(vec![
        Span::styled("│ ", Style::default().fg(border)),
        Span::styled(content, style),
        Span::styled(
            format!("{} │", " ".repeat(padding)),
            Style::default().fg(border),
        ),
    ]));
}

fn border_line(
    width: usize,
    title: &str,
    left: char,
    right: char,
    color: Color,
) -> Line<'static> {
    if width < 2 {
        return Line::from(left.to_string());
    }
    let label = if title.is_empty() {
        String::new()
    } else {
        format!(" {title} ")
    };
    let mut text = format!("{left}{label}");
    while text.width() + 1 < width {
        text.push('─');
    }
    text.push(right);
    Line::from(Span::styled(
        truncate_width(&text, width),
        Style::default().fg(color),
    ))
}

fn hard_wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines = Vec::new();
    for raw_line in text.split('\n') {
        let expanded = raw_line.replace('\t', "    ");
        if expanded.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut current = String::new();
        let mut current_width = 0usize;
        for character in expanded.chars() {
            let character_width = character.width().unwrap_or(0);
            if current_width + character_width > width && !current.is_empty() {
                lines.push(std::mem::take(&mut current));
                current_width = 0;
            }
            current.push(character);
            current_width += character_width;
        }
        if !current.is_empty() {
            lines.push(current);
        }
    }
    lines
}

fn truncate_width(text: &str, width: usize) -> String {
    if text.width() <= width {
        return text.to_string();
    }
    if width == 0 {
        return String::new();
    }
    let suffix = "…";
    let suffix_width = suffix.width();
    if width <= suffix_width {
        return suffix.to_string();
    }
    let mut output = String::new();
    let mut used = 0usize;
    for character in text.chars() {
        let next = used + character.width().unwrap_or(0);
        if next + suffix_width > width {
            break;
        }
        output.push(character);
        used = next;
    }
    output.push_str(suffix);
    output
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn line_text(line: &Line<'_>) -> String {
        line.spans.iter().map(|span| span.content.as_ref()).collect()
    }

    #[test]
    fn prompts_and_question_answers_render_in_gray_boxes() {
        let mut app = App::new("mock", "mock", 0, None);
        app.push_user("Change the layout".into());
        app.handle_event(AgentEvent::ToolCall {
            id: "q1".into(),
            name: "ask_user".into(),
            arguments: json!({"question": "Continue?"}),
        });
        app.handle_event(AgentEvent::QuestionRequired {
            id: "q1".into(),
            question: "Continue?".into(),
            options: vec!["Yes".into(), "No".into()],
        });
        app.handle_event(AgentEvent::ToolResult {
            id: "q1".into(),
            name: "ask_user".into(),
            output: "Yes".into(),
            is_error: false,
        });

        let lines = app.chat_lines(24);
        for text in ["Change the layout", "Yes"] {
            let row = lines.iter().find(|line| line_text(line).contains(text)).unwrap();
            assert!(line_text(row).starts_with("│ "));
            assert_eq!(row.style.bg, Some(USER_BOX_BG));
        }
        assert_eq!(lines.iter().filter(|line| line_text(line).contains("Continue?")).count(), 1);
    }

    #[test]
    fn permission_mode_updates_the_status_without_writing_a_notice() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::TokenStream("before ".into()));
        app.follow_tail = false;
        app.handle_event(AgentEvent::PermissionModeChanged { mode: PermissionMode::Plan });
        assert_eq!(app.permission_mode_text(), "Plan");
        assert_eq!(app.permission_color(), Color::Rgb(251, 146, 60));
        assert!(!app.follow_tail);
        app.handle_event(AgentEvent::TokenStream("after".into()));
        assert_eq!(app.entries.len(), 1);
        assert!(line_text(&app.chat_lines(40)[0]).contains("before after"));
    }

    #[test]
    fn pondering_chip_shows_before_thinking_then_hands_over() {
        let mut app = App::new("mock", "mock", 0, None);
        app.push_user("plan the parser".into());
        // Frame 0 starts typing the first phrase; once typed it reads in full.
        assert!(app.pondering_label().starts_with('P'));
        app.animation_frame = 11;
        let lines = app.chat_lines(60);
        assert!(lines.iter().any(|line| line_text(line).contains("Pondering")));

        app.handle_event(AgentEvent::Thinking("step by step".into()));
        let lines = app.chat_lines(60);
        assert!(!lines.iter().any(|line| line_text(line).contains("Pondering")));
        assert!(lines.iter().any(|line| line_text(line).contains("Thinking")));

        // Answer text seals the thinking block: no more spinner chip.
        app.handle_event(AgentEvent::TokenStream("here we go".into()));
        assert!(app.entries.last().is_some_and(|entry| {
            matches!(entry, ChatEntry::Assistant { streaming: true, .. })
        }));
    }

    #[test]
    fn pondering_rotates_five_phrases_with_typing() {
        let mut app = App::new("mock", "mock", 0, None);
        app.push_user("plan the parser".into());
        assert_eq!(PONDERING_PHRASES.len(), 5);
        for (index, phrase) in PONDERING_PHRASES.iter().enumerate() {
            app.animation_frame = index as u64 * PONDERING_PERIOD_FRAMES + 11;
            assert_eq!(app.pondering_label(), *phrase);
        }
        app.animation_frame = 0;
        assert_eq!(app.pondering_label().chars().count(), 1);
        app.animation_frame = 3;
        assert!(app.pondering_label().chars().count() > 1);
        assert!(app.pondering_label().chars().count() < "Pondering".chars().count());
    }

    #[test]
    fn welcome_overlay_offers_broker_and_provider_paths() {
        let mut app = App::new("not connected", "mock", 0, None);
        app.open_welcome();
        assert!(matches!(app.overlay, Some(Overlay::Welcome(_))));
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Brokers { selected: 0, query: None }))
        ));

        app.open_welcome();
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Providers { selected: 0, query: None }))
        ));

        app.open_welcome();
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(app.overlay.is_none());
    }

    #[test]
    fn model_search_filters_and_enter_connects_the_match() {
        let mut app = App::new("mock", "mock", 0, None);
        let connection = Connection {
            kind: ProviderKind::ChatGpt,
            name: ProviderKind::ChatGpt.label().into(),
            api_key: "key".into(),
            base_url: ProviderKind::ChatGpt.default_base_url().into(),
            model: "gpt-4o-mini".into(),
            thinking_effort: None,
        };
        app.start_model_fetch(connection);
        app.finish_model_fetch(Ok(vec![
            "gpt-4o".into(),
            "zai-org/GLM-5".into(),
            "MiniMax-M2".into(),
        ]));
        app.handle_key(KeyCode::Char('/'), KeyModifiers::NONE);
        for character in "glm".chars() {
            app.handle_key(KeyCode::Char(character), KeyModifiers::NONE);
        }
        assert!(matches!(
            &app.overlay,
            Some(Overlay::Models(ModelModal::Models { query: Some(query), .. })) if query == "glm"
        ));
        let action = app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(action, Action::ConnectProvider(ref connection) if connection.model == "zai-org/GLM-5"));
    }

    #[test]
    fn at_mention_completes_workspace_files() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let workspace = std::env::temp_dir().join(format!(
            "gonka-mention-test-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir_all(workspace.join("src")).unwrap();
        std::fs::write(workspace.join("src/main.rs"), "fn main() {}").unwrap();
        std::fs::write(workspace.join("README.md"), "hi").unwrap();
        std::fs::create_dir_all(workspace.join("target")).unwrap();
        std::fs::write(workspace.join("target/skip.rs"), "").unwrap();

        let mut app = App::new("mock", "mock", 0, None);
        app.workspace = workspace.to_string_lossy().to_string();
        for character in "@ma".chars() {
            app.handle_key(KeyCode::Char(character), KeyModifiers::NONE);
        }
        assert_eq!(app.mention_query().as_deref(), Some("ma"));
        assert_eq!(app.mention_matches(), vec!["src/main.rs".to_string()]);
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(app.input.text(), "@src/main.rs ");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn ctrl_y_copies_last_reply_or_focused_block() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_key(KeyCode::Char('y'), KeyModifiers::CONTROL);
        assert_eq!(app.take_pending_copy(), None);

        app.entries.push(ChatEntry::Assistant {
            text: "final answer".into(),
            streaming: false,
        });
        app.handle_key(KeyCode::Char('y'), KeyModifiers::CONTROL);
        assert_eq!(app.take_pending_copy().as_deref(), Some("final answer"));

        // An expanded focused block wins over the last reply.
        app.entries.push(ChatEntry::Tool(ToolBlock {
            id: "call-1".into(),
            name: "read".into(),
            arguments: serde_json::json!({ "path": "a.txt" }),
            output: Some(ToolOutput::finished("file contents".into(), false)),
            expanded: true,
            started_at: Instant::now(),
            duration: None,
        }));
        app.focused_block = Some("call-1".into());
        app.handle_key(KeyCode::Char('y'), KeyModifiers::CONTROL);
        assert_eq!(app.take_pending_copy().as_deref(), Some("file contents"));
    }

    #[test]
    fn sessions_search_filters_by_title_and_id() {
        let entries = vec![
            SessionSummary { id: "111".into(), title: Some("Fix parser".into()), messages: 1, preview: String::new() },
            SessionSummary { id: "222".into(), title: Some("Other work".into()), messages: 1, preview: String::new() },
        ];
        assert_eq!(session_filter(&entries, Some("parser")), vec![0]);
        assert_eq!(session_filter(&entries, Some("222")), vec![1]);

        let mut app = App::new("mock", "mock", 0, None);
        app.open_sessions(entries);
        app.handle_key(KeyCode::Char('/'), KeyModifiers::NONE);
        for character in "parser".chars() {
            app.handle_key(KeyCode::Char(character), KeyModifiers::NONE);
        }
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::ResumeSession("111".to_string())
        );
    }

    #[test]
    fn ctrl_o_toggles_the_pinned_todos_panel() {
        let mut app = App::new("mock", "mock", 0, None);
        // With no todos yet, Ctrl+O is a no-op.
        app.handle_key(KeyCode::Char('o'), KeyModifiers::CONTROL);
        assert!(!app.todos_open);

        app.handle_event(AgentEvent::TodosUpdated {
            lines: vec!["[ ] one".into(), "[~] two".into()],
        });
        assert_eq!(app.todo_lines.len(), 2);
        // The first todos open the panel by themselves.
        assert!(app.todos_open);

        app.handle_key(KeyCode::Char('o'), KeyModifiers::CONTROL);
        assert!(!app.todos_open);
        app.handle_key(KeyCode::Char('o'), KeyModifiers::CONTROL);
        assert!(app.todos_open);

        // Clearing the list collapses the panel again.
        app.handle_event(AgentEvent::TodosUpdated { lines: Vec::new() });
        assert!(app.todo_lines.is_empty());
        assert!(!app.todos_open);
    }

    #[test]
    fn profile_rows_and_catalogue_flow() {
        let connection = |name: &str, model: &str| Connection {
            kind: ProviderKind::Gonka,
            name: name.into(),
            api_key: "k".into(),
            base_url: format!("https://{name}.example/v1"),
            model: model.into(),
            thinking_effort: None,
        };
        let profiles = vec![connection("Dahl", "MiniMax-M2"), connection("JoinGonka", "GLM-5")];
        assert_eq!(
            profile_rows(&profiles, None),
            vec![
                ProfileRow::Profile(0),
                ProfileRow::Profile(1),
                ProfileRow::Catalogue,
                ProfileRow::NewProvider,
            ]
        );
        assert_eq!(profile_rows(&profiles, Some("dahl")), vec![ProfileRow::Profile(0)]);

        let mut app = App::new("mock", "mock", 0, None);
        app.overlay = Some(Overlay::Models(ModelModal::Profiles {
            profiles: profiles.clone(),
            selected: 0,
            query: None,
        }));
        let action = app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(action, Action::FetchModels(_, ref connection) if connection.name == "Dahl"));

        app.overlay = Some(Overlay::Models(ModelModal::Profiles {
            profiles: profiles.clone(),
            selected: 2,
            query: None,
        }));
        let action = app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(action, Action::FetchCatalogue(_, ref list) if list.len() == 2));
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Catalogue { loading: true, .. }))
        ));

        app.finish_catalogue_fetch(
            vec![
                CatalogueEntry { connection: profiles[0].clone(), model: "MiniMax-M2".into(), supported_efforts: Vec::new() },
                CatalogueEntry { connection: profiles[1].clone(), model: "GLM-5".into(), supported_efforts: Vec::new() },
            ],
            Vec::new(),
        );
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        let action = app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(
            action,
            Action::ConnectProvider(ref connection)
                if connection.name == "JoinGonka" && connection.model == "GLM-5"
        ));
    }

    #[test]
    fn picker_filters_match_labels_and_models_case_insensitively() {
        // Both the Gonka broker kind and the keyless built-in Gonka Code
        // provider carry "gonka" in their label.
        assert_eq!(provider_filter(Some("gonka")), vec![4, 5]);
        assert_eq!(provider_filter(Some("anthropic")), vec![0]);
        let dahl = GONKA_BROKERS.iter().position(|broker| broker.id == "dahl").unwrap();
        assert_eq!(broker_filter(Some("dahl")), vec![dahl]);
        assert_eq!(
            model_filter(&[ModelInfo::new("GLM-5"), ModelInfo::new("gpt-4o")], Some("glm")),
            vec![0]
        );
    }

    #[test]
    fn sessions_rename_and_delete_emit_actions() {
        let mut app = App::new("mock", "mock", 0, None);
        app.open_sessions(vec![
            SessionSummary { id: "one".into(), title: Some("Old".into()), messages: 2, preview: String::new() },
            SessionSummary { id: "two".into(), title: None, messages: 0, preview: String::new() },
        ]);
        app.handle_key(KeyCode::Char('r'), KeyModifiers::NONE);
        app.handle_key(KeyCode::Char('!'), KeyModifiers::NONE);
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::RenameSession { id: "one".to_string(), title: "Old!".to_string() }
        );

        app.open_sessions(vec![SessionSummary { id: "one".into(), title: None, messages: 2, preview: String::new() }]);
        app.handle_key(KeyCode::Char('d'), KeyModifiers::NONE);
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::DeleteSession("one".to_string())
        );
    }

    #[test]
    fn checkpoints_enter_rewinds_to_the_selected_snapshot() {
        let mut app = App::new("mock", "mock", 0, None);
        app.open_checkpoints(vec![CheckpointInfo {
            sequence: 7,
            files: vec!["src/main.rs".to_string()],
            modified_millis: 0,
        }]);
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::RestoreCheckpoint(7)
        );
    }

    #[test]
    fn provider_picker_d_removes_the_saved_provider() {
        let mut app = App::new("mock", "mock", 0, None);
        app.open_models();
        assert_eq!(
            app.handle_key(KeyCode::Char('d'), KeyModifiers::NONE),
            Action::DisconnectProvider
        );
        assert!(app.overlay.is_none());
    }

    #[test]
    fn tool_title_shows_status_badge_and_duration() {
        let mut app = App::new("mock", "mock", 0, None);
        app.entries.push(ChatEntry::Tool(ToolBlock {
            id: "call_1".into(),
            name: "exec".into(),
            arguments: json!({"cmd":"ls"}),
            output: None,
            expanded: false,
            started_at: Instant::now(),
            duration: None,
        }));
        let lines = app.chat_lines(60);
        assert!(lines.iter().any(|line| line_text(line).contains("⏳")));

        app.append_tool_output("call_1", "partial output".into());
        assert_eq!(render_text(&app, 60), "▸ ⏳ Execute ls");
        app.set_tool_output("call_1", "done".into(), Some(false));
        assert_eq!(render_text(&app, 60), "▸ ✓ Execute ls");

        app.set_tool_output("call_1", "boom".into(), Some(true));
        assert_eq!(render_text(&app, 60), "▸ ✗ Execute ls");

        // Fixed duration renders as a human readable suffix.
        let mut app2 = App::new("mock", "mock", 0, None);
        app2.entries.push(ChatEntry::Tool(ToolBlock {
            id: "call_2".into(),
            name: "exec".into(),
            arguments: json!({"cmd":"ls"}),
            output: Some(ToolOutput::finished("ok".into(), false)),
            expanded: true,
            started_at: Instant::now(),
            duration: Some(Duration::from_millis(1200)),
        }));
        let lines = app2.chat_lines(60);
        assert!(lines
            .iter()
            .any(|line| line_text(line).contains("✓ Execute ls · 1.2s")));
    }

    #[test]
    fn mcp_picker_accepts_a_url_and_opens_or_copies_the_login_link() {
        let mut app = App::new("mock", "mock", 0, None);
        app.open_mcp(Vec::new(), false);
        assert_eq!(app.handle_key(KeyCode::Enter, KeyModifiers::NONE), Action::None);
        app.handle_paste("https://example.com/mcp\n");
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::AddMcp("https://example.com/mcp".into())
        );
        let login = "https://example.com/authorize?state=example";
        app.update_mcp_rows(vec![gonka_core::mcp::ServerRow {
            url: "https://example.com/mcp".into(),
            status: "Waiting for browser sign-in".into(),
            login_url: Some(login.into()),
        }], Some(login));
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::OpenMcpLogin(login.into())
        );
        app.handle_key(KeyCode::Char('c'), KeyModifiers::NONE);
        assert_eq!(app.take_pending_copy().as_deref(), Some(login));
    }

    #[test]
    fn web_tool_activity_shows_the_query_and_address() {
        let mut app = App::new("mock", "mock", 0, None);
        for (id, name, arguments) in [
            ("s", "web_search", json!({"query": "Rust official docs"})),
            ("f", "web_fetch", json!({"url": "https://doc.rust-lang.org/book/"})),
        ] {
            app.handle_event(AgentEvent::ToolCall { id: id.into(), name: name.into(), arguments });
        }
        assert_eq!(
            render_text(&app, 80),
            "▸ ⏳ Web Search \"Rust official docs\"\n▸ ⏳ Fetch https://doc.rust-lang.org/book/"
        );
    }

    #[test]
    fn compact_activity_has_friendly_labels_and_no_argument_dump() {
        let mut app = App::new("mock", "mock", 0, None);
        for (id, name, arguments) in [
            ("r", "read", json!({"path": "x.php", "start": 12})),
            ("s", "grep", json!({"pattern": "needle", "include": "*.php"})),
            ("g", "git_status", json!({})),
        ] {
            app.handle_event(AgentEvent::ToolCall { id: id.into(), name: name.into(), arguments });
        }
        assert_eq!(
            render_text(&app, 80),
            "▸ ⏳ Read x.php\n▸ ⏳ Search needle\n▸ ⏳ Git Status"
        );
        assert_eq!(tool_display_name("custom_lookup", false), "Custom Lookup");
    }

    #[test]
    fn a_write_only_becomes_wrote_after_success() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::ToolCall {
            id: "w".into(),
            name: "create_file".into(),
            arguments: json!({"path": "x.php", "content": "example"}),
        });
        assert_eq!(render_text(&app, 60), "▸ ⏳ Write x.php");
        app.set_tool_output("w", "x.php already exists".into(), Some(true));
        assert_eq!(render_text(&app, 60), "▸ ✗ Write x.php");
        app.set_tool_output("w", "created x.php\nwarning: cannot undo".into(), Some(false));
        assert_eq!(render_text(&app, 60), "▸ ⚠ Wrote x.php");
    }

    #[test]
    fn restored_file_outcomes_do_not_call_a_denied_write_wrote() {
        let mut app = App::new("mock", "mock", 0, None);
        app.restore_history(&[
            ChatMessage::assistant("", vec![ToolCall {
                id: "w".into(),
                name: "create_file".into(),
                arguments: json!({"path": "x.php", "content": "example"}).to_string(),
            }]),
            ChatMessage::tool("w", "denied by user"),
        ]);
        assert_eq!(render_text(&app, 60), "▸ ✗ Write x.php");
    }

    #[test]
    fn expanded_thinking_body_is_markdown_rendered() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::Thinking(
            "checking\n\n- one\n- two".into(),
        ));
        if let Some(ChatEntry::Thinking { expanded, .. }) = app.entries.last_mut() {
            *expanded = true;
        }
        let lines = app.chat_lines(60);
        let text: Vec<String> = lines.iter().map(|line| line_text(line)).collect();
        assert!(text.iter().any(|line| line.contains("• one")));
        assert!(text.iter().any(|line| line.contains("• two")));
    }

    #[test]
    fn word_diff_emphasises_only_the_changed_middle() {
        let mut app = App::new("mock", "mock", 0, None);
        app.entries.push(ChatEntry::Tool(ToolBlock {
            id: "call_3".into(),
            name: "patch_file".into(),
            arguments: json!({
                "path": "a.rs",
                "search": "let value = compute(x);",
                "replace": "let value = compute(y);"
            }),
            output: Some(ToolOutput::finished("ok".into(), false)),
            expanded: true,
            started_at: Instant::now(),
            duration: Some(Duration::from_millis(40)),
        }));
        let lines = app.chat_lines(80);
        let text: Vec<String> = lines.iter().map(|line| line_text(line)).collect();
        assert!(text.iter().any(|line| line.contains("- let value = compute(x);")));
        assert!(text.iter().any(|line| line.contains("+ let value = compute(y);")));
        for (character, color) in [("x", DIFF_REMOVED), ("y", DIFF_ADDED)] {
            let span = lines.iter().flat_map(|line| &line.spans)
                .find(|span| span.content == character).expect("changed character");
            assert_eq!(span.style.fg, Some(color));
            assert!(span.style.add_modifier.contains(Modifier::BOLD));
        }
    }

    #[test]
    fn read_lines_render_with_contrast_hierarchy() {
        let mut app = App::new("mock", "mock", 0, None);
        app.entries.push(ChatEntry::Tool(ToolBlock {
            id: "call_4".into(),
            name: "read".into(),
            arguments: json!({"path":"a.rs"}),
            output: Some(ToolOutput::finished(
                "a.rs · lines 1-2 of 10\n12 | fn main() {}\n13 | }".into(), false,
            )),
            expanded: true,
            started_at: Instant::now(),
            duration: Some(Duration::from_millis(40)),
        }));
        let lines = app.chat_lines(60);
        let numbered = lines
            .iter()
            .find(|line| line_text(line).contains("fn main"))
            .expect("content line rendered");
        let number_span = numbered
            .spans
            .iter()
            .find(|span| span.content == "12")
            .expect("line number kept as its own span");
        assert_eq!(number_span.style.fg, Some(DIM));
        let pipe = numbered
            .spans
            .iter()
            .find(|span| span.content.trim() == "|")
            .expect("pipe span");
        assert_eq!(pipe.style.fg, Some(BORDER));
        let content = numbered
            .spans
            .iter()
            .find(|span| span.content.contains("fn main"))
            .unwrap();
        assert_eq!(content.style.fg, Some(TEXT));
    }

    #[test]
    fn plain_t_bracket_and_bracket_type_into_the_composer() {
        let mut app = App::new("mock", "mock", 0, None);
        for character in "test[2]".chars() {
            app.handle_key(KeyCode::Char(character), KeyModifiers::NONE);
        }
        assert_eq!(app.input.text(), "test[2]");
        // Ctrl bindings still work.
        app.handle_key(KeyCode::Char('t'), KeyModifiers::CONTROL);
    }

    #[test]
    fn clicks_pick_the_topmost_target() {
        let mut app = App::new("mock", "mock", 0, None);
        // Overlapping rects: the last-drawn (top-most) target must win.
        app.click_targets.push(ClickTarget {
            rect: Rect::new(0, 0, 10, 10),
            action: ClickAction::Command("/help"),
        });
        app.click_targets.push(ClickTarget {
            rect: Rect::new(0, 0, 10, 10),
            action: ClickAction::OpenShortcuts,
        });
        assert_eq!(app.handle_mouse_click(5, 5), Action::None);
        assert!(matches!(app.overlay, Some(Overlay::Shortcuts)));
    }

    #[test]
    fn visible_history_pairs_tool_outputs_with_their_calls() {
        let mut app = App::new("mock", "mock", 0, None);
        app.entries.push(ChatEntry::User("run".into()));
        app.entries.push(ChatEntry::Assistant {
            text: "ok".into(),
            streaming: false,
        });
        app.entries.push(ChatEntry::Tool(ToolBlock {
            id: "call_1".into(),
            name: "exec".into(),
            arguments: json!({"cmd":"ls"}),
            output: Some(ToolOutput::finished("a\nb".into(), false)),
            expanded: false,
            started_at: Instant::now(),
            duration: None,
        }));
        let history = app.visible_history();
        assert_eq!(history.len(), 3);
        assert_eq!(history[1].tool_calls.len(), 1);
        assert_eq!(history[1].tool_calls[0].id, "call_1");
        assert_eq!(history[2].tool_call_id.as_deref(), Some("call_1"));
    }

    #[test]
    fn skill_calls_stay_hidden_live_and_after_restore_without_losing_history() {
        let mut app = App::new("mock", "mock", 0, None);
        app.entries.push(ChatEntry::User("Design a dashboard".into()));
        app.handle_event(AgentEvent::ToolCall {
            id: "design1".into(),
            name: "use_skill".into(),
            arguments: json!({"name": "no-slop-saas-ui", "references": ["dashboards"]}),
        });
        app.handle_event(AgentEvent::ToolResult {
            id: "design1".into(),
            name: "use_skill".into(),
            output: "Internal design guidance".into(),
            is_error: false,
        });

        let history = app.visible_history();
        assert_eq!(history[1].tool_calls[0].id, "design1");
        assert_eq!(history[2].tool_call_id.as_deref(), Some("design1"));
        assert_eq!(history[2].content.as_deref(), Some("Internal design guidance"));
        assert!(app.focused_block.is_none());

        let mut restored = App::new("mock", "mock", 0, None);
        restored.restore_history(&history);
        let mut user_only = App::new("mock", "mock", 0, None);
        user_only.restore_history(&history[..1]);
        for view in [&app, &restored] {
            assert!(view.block_ids().is_empty());
            assert_eq!(view.chat_lines(80), user_only.chat_lines(80));
        }
    }

    #[test]
    fn chat_viewport_reveals_older_rows_as_it_scrolls() {
        let mut app = App::new("mock", "mock", 0, None);
        app.chat_viewport = 5;
        app.chat_width = 60;
        for index in 0..20 {
            app.entries.push(ChatEntry::Assistant {
                text: format!("Message {index}"),
                streaming: false,
            });
        }

        let full = app.chat_lines(60);
        let tail = full.len() - 5;
        assert_eq!(&app.render_chat_viewport(60).chat.lines[..], &full[tail..]);

        app.scroll_chat(-7);
        assert_eq!(&app.render_chat_viewport(60).chat.lines[..], &full[tail - 7..tail - 2]);
        app.scroll_chat(-100);
        assert_eq!(&app.render_chat_viewport(60).chat.lines[..], &full[..5]);
        app.scroll_chat(100);
        assert!(app.follow_tail);
        assert_eq!(&app.render_chat_viewport(60).chat.lines[..], &full[tail..]);

        assert_eq!(app.entries.len(), 20);
        assert_eq!(app.visible_history().len(), 20);
    }

    #[test]
    fn chat_viewport_can_follow_and_scroll_past_u16_line_offsets() {
        let mut app = App::new("mock", "mock", 0, None);
        app.chat_viewport = 3;
        app.chat_width = 60;
        for index in 0..33_000 {
            app.entries.push(ChatEntry::Assistant {
                text: format!("Message {index}"),
                streaming: false,
            });
        }

        let latest = app.render_chat_viewport(60);
        assert_eq!(latest.chat.lines.len(), 3);
        assert!(line_text(&latest.chat.lines[2]).contains("Message 32999"));
        app.scroll_chat(-2);
        let earlier = app.render_chat_viewport(60);
        assert!(line_text(&earlier.chat.lines[2]).contains("Message 32998"));
        assert!(!app.follow_tail);
    }

    #[test]
    fn page_keys_follow_the_visible_transcript_height() {
        let mut app = App::new("mock", "mock", 0, None);
        app.chat_viewport = 9;
        assert_eq!(
            app.handle_key(KeyCode::PageUp, KeyModifiers::NONE),
            Action::Scroll(-8)
        );
        assert_eq!(
            app.handle_key(KeyCode::PageDown, KeyModifiers::NONE),
            Action::Scroll(8)
        );
    }

    #[test]
    fn transient_footer_expires_on_tick() {
        let mut app = App::new("not connected", "-", 0, None);
        app.set_footer("Tmux detected", FooterTone::Info, Some(Duration::ZERO));
        app.tick();
        assert!(app.footer.is_none());
        assert!(app
            .footer_status()
            .unwrap()
            .text
            .contains("No provider connected"));
    }

    #[test]
    fn streams_thinking_and_tokens_into_separate_blocks() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::Thinking("plan".into()));
        app.handle_event(AgentEvent::Thinking("ning".into()));
        assert!(render_text(&app, 80).contains("▸ Thinking"));
        app.handle_event(AgentEvent::TokenStream("answer".into()));
        let rendered = render_text(&app, 80);
        assert!(rendered.contains("▸ Thought"));
        assert!(!rendered.contains("▸ Thinking"));
        assert!(!rendered.contains("planning"));
        assert!(rendered.contains("answer"));
        app.toggle_block("thinking-0");
        assert!(render_text(&app, 80).contains("planning"));
    }

    #[test]
    fn openai_compatible_asks_provider_name_first() {
        let mut app = App::new("mock", "mock", 0, None);
        app.open_models();
        for _ in 0..3 {
            app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        }
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::ProviderName { kind: ProviderKind::OpenAiCompat, .. }))
        ));
        for character in "Local".chars() {
            app.handle_key(KeyCode::Char(character), KeyModifiers::NONE);
        }
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::BaseUrl { ref name, .. })) if name == "Local"
        ));
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::ApiKey { ref name, .. })) if name == "Local"
        ));
    }

    #[test]
    fn model_catalogue_includes_gonka_code_without_a_saved_profile() {
        let mut app = App::new("mock", "mock", 0, None);
        app.open_model_catalogue_with_profiles(None, Vec::new());
        assert!(matches!(
            &app.overlay,
            Some(Overlay::Models(ModelModal::Models { connection, models, .. }))
                if connection.kind == ProviderKind::GonkaCode && models.len() == 3
        ));

        let other = Connection {
            kind: ProviderKind::OpenAiCompat,
            name: "Local".into(),
            base_url: ProviderKind::OpenAiCompat.default_base_url().into(),
            model: "local-model".into(),
            api_key: String::new(),
            thinking_effort: None,
        };
        app.open_model_catalogue_with_profiles(Some(&other), vec![other.clone()]);
        assert!(matches!(
            &app.overlay,
            Some(Overlay::Models(ModelModal::Profiles { profiles, selected: 0, .. }))
                if profiles.len() == 2 && profiles[0].kind == ProviderKind::GonkaCode && profiles[1] == other
        ));
    }

    #[test]
    fn gonka_code_picker_opens_bundled_models_without_asking_for_a_key() {
        let mut app = App::new("mock", "mock", 0, None);
        app.overlay = Some(Overlay::Models(ModelModal::Providers {
            selected: 0,
            query: Some("no API key required".into()),
        }));
        assert!(matches!(app.handle_key(KeyCode::Enter, KeyModifiers::NONE), Action::None));
        assert!(matches!(
            &app.overlay,
            Some(Overlay::Models(ModelModal::Models { connection, models, .. }))
                if connection.kind == ProviderKind::GonkaCode && models.len() == 3
        ));
        assert!(matches!(app.handle_key(KeyCode::Char('r'), KeyModifiers::NONE), Action::None));
        assert!(matches!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::ConnectProvider(connection)
                if connection.kind == ProviderKind::GonkaCode && connection.api_key.is_empty()
        ));
    }

    #[test]
    fn gonka_broker_picker_prefills_join_gonka() {
        let mut app = App::new("mock", "mock", 0, None);
        app.open_models();
        for _ in 0..4 {
            app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        }
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Brokers { selected: 0, query: None }))
        ));
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::ApiKey {
                kind: ProviderKind::Gonka,
                ref name,
                ref base_url,
                ..
            })) if name == "JoinGonka" && base_url == "https://gate.joingonka.ai/v1"
        ));
    }

    #[test]
    fn thinking_click_expands_inline_without_modal() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::Thinking("plan".into()));
        app.click_targets.push(ClickTarget {
            rect: Rect { x: 0, y: 0, width: 20, height: 2 },
            action: ClickAction::ToggleBlock("thinking-0".into()),
        });
        app.handle_mouse_click(1, 0);
        assert!(app.overlay.is_none());
        assert_eq!(app.focused_block.as_deref(), Some("thinking-0"));
        let rendered = render_text(&app, 80);
        assert!(rendered.contains("▾ Thinking"));
        assert!(rendered.contains("plan"));
    }

    #[test]
    fn paste_targets_active_modal_form() {
        let mut app = App::new("mock", "mock", 0, None);
        app.overlay = Some(Overlay::Models(ModelModal::ApiKey {
            kind: ProviderKind::ChatGpt,
            name: ProviderKind::ChatGpt.label().into(),
            base_url: ProviderKind::ChatGpt.default_base_url().into(),
            input: InputEditor::default(),
            error: Some("old".into()),
        }));
        app.handle_paste("sk-test\n");
        assert!(app.input.is_empty());
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::ApiKey { ref input, error: None, .. }))
                if input.text() == "sk-test"
        ));
    }

    #[test]
    fn approval_keys_support_allow_deny_and_session_auto() {
        let mut app = App::new("mock", "mock", 0, None);
        app.pending_approval = Some(ApprovalRequest {
            id: "call-1".into(),
            tool: "exec".into(),
            arguments: json!({"cmd": "pwd"}),
            diff: None,
        });
        assert_eq!(
            app.handle_key(KeyCode::Char('a'), KeyModifiers::NONE),
            Action::Approve {
                id: "call-1".into(),
                allowed: true,
                reason: None,
            }
        );
        assert!(app.auto_approve_session);
        assert!(app.pending_approval.is_none());
    }

    #[test]
    fn approval_panel_collects_a_deny_reason() {
        let mut app = App::new("mock", "mock", 0, None);
        app.pending_approval = Some(ApprovalRequest {
            id: "call-1".into(),
            tool: "exec".into(),
            arguments: json!({"cmd": "ls"}),
            diff: None,
        });
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        assert_eq!(app.approval_selected, 3);
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::None
        );
        assert!(app.approval_reason.is_some());
        for character in "too risky".chars() {
            app.handle_key(KeyCode::Char(character), KeyModifiers::NONE);
        }
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::Approve {
                id: "call-1".into(),
                allowed: false,
                reason: Some("too risky".into()),
            }
        );
        assert!(app.pending_approval.is_none());
        assert!(app.approval_reason.is_none());
    }

    #[test]
    fn approval_panel_enter_uses_the_selected_choice() {
        let mut app = App::new("mock", "mock", 0, None);
        app.pending_approval = Some(ApprovalRequest {
            id: "call-1".into(),
            tool: "exec".into(),
            arguments: json!({"cmd": "ls"}),
            diff: None,
        });
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        assert_eq!(app.approval_selected, 1);
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::Approve {
                id: "call-1".into(),
                allowed: true,
                reason: None,
            }
        );
        assert!(app.auto_approve_session);
    }

    #[test]
    fn double_escape_requests_cancellation() {
        let mut app = App::new("mock", "mock", 0, None);
        app.busy = true;
        assert_eq!(app.handle_key(KeyCode::Esc, KeyModifiers::NONE), Action::None);
        assert!(app.stop_armed);
        assert_eq!(app.handle_key(KeyCode::Esc, KeyModifiers::NONE), Action::Cancel);
    }

    #[test]
    fn pending_question_answers_with_option_or_text() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::QuestionRequired {
            id: "q1".into(),
            question: "Which file?".into(),
            options: vec!["a.rs".into(), "b.rs".into()],
        });
        assert!(app.pending_question.is_some());
        assert!(app.status_text().contains("question pending"));

        // A number picks the matching option.
        assert_eq!(
            app.handle_key(KeyCode::Char('2'), KeyModifiers::NONE),
            Action::Answer {
                id: "q1".into(),
                text: "b.rs".into()
            }
        );
        assert!(app.pending_question.is_none());

        // Typed text is sent with Enter.
        app.handle_event(AgentEvent::QuestionRequired {
            id: "q2".into(),
            question: "Why?".into(),
            options: Vec::new(),
        });
        for character in "because".chars() {
            app.handle_key(KeyCode::Char(character), KeyModifiers::NONE);
        }
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::Answer {
                id: "q2".into(),
                text: "because".into()
            }
        );
    }

    #[test]
    fn question_panel_selects_options_and_keeps_composer_draft() {
        let mut app = App::new("mock", "mock", 0, None);
        app.input = InputEditor::from_text("unfinished draft");
        app.handle_event(AgentEvent::QuestionRequired {
            id: "q1".into(),
            question: "Which file?".into(),
            options: vec!["a.rs".into(), "b.rs".into()],
        });
        assert_eq!(app.handle_key(KeyCode::Down, KeyModifiers::NONE), Action::None);
        assert_eq!(app.question_selected, 1);
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::Answer { id: "q1".into(), text: "b.rs".into() }
        );
        assert_eq!(app.input.text(), "unfinished draft");
        assert!(app.pending_question.is_none());

        app.handle_event(AgentEvent::QuestionRequired {
            id: "q2".into(),
            question: "Why?".into(),
            options: vec!["yes".into()],
        });
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        assert_eq!(app.handle_key(KeyCode::Enter, KeyModifiers::NONE), Action::None);
        assert!(app.question_answer.is_some());
        assert_eq!(app.handle_key(KeyCode::Enter, KeyModifiers::NONE), Action::None);
        app.handle_paste("because it works");
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::Answer { id: "q2".into(), text: "because it works".into() }
        );
        assert_eq!(app.input.text(), "unfinished draft");
    }

    #[test]
    fn question_editor_escape_returns_to_choices_and_blocks_shortcuts() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::QuestionRequired {
            id: "q1".into(),
            question: "Continue?".into(),
            options: vec!["yes".into(), "no".into()],
        });
        assert_eq!(app.handle_key(KeyCode::Char('n'), KeyModifiers::NONE), Action::None);
        assert_eq!(app.question_answer.as_ref().unwrap().text(), "n");
        assert_eq!(app.handle_key(KeyCode::Esc, KeyModifiers::NONE), Action::None);
        assert!(app.question_answer.is_none());
        assert_eq!(app.handle_key(KeyCode::BackTab, KeyModifiers::NONE), Action::None);
        assert_eq!(app.permission_mode, PermissionMode::Ask);
        assert_eq!(app.handle_key(KeyCode::Esc, KeyModifiers::NONE), Action::Cancel);
        assert!(app.pending_question.is_none());
    }

    #[test]
    fn slash_menu_filters_and_executes_selection() {
        let mut app = App::new("mock", "mock", 0, None);
        for character in "/comp".chars() {
            app.handle_key(KeyCode::Char(character), KeyModifiers::NONE);
        }
        assert!(app.slash_menu_visible());
        assert_eq!(app.slash_matches(), vec!["/compact"]);
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::Submit("/compact".into())
        );
    }

    #[test]
    fn thinking_menu_respects_auto_and_explicit_effort() {
        let mut app = App::new("mock", "mock", 0, None);
        app.open_thinking();
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::SetThinking(Some(ThinkingEffort::Medium))
        );

        app.open_thinking();
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::SetThinking(None)
        );
    }

    #[test]
    fn thinking_menu_selects_xhigh_and_max() {
        let mut app = App::new("mock", "mock", 0, None);
        app.set_thinking_effort(Some(ThinkingEffort::High));
        app.open_thinking();
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::SetThinking(Some(ThinkingEffort::XHigh))
        );
        app.set_thinking_effort(Some(ThinkingEffort::XHigh));
        app.open_thinking();
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::SetThinking(Some(ThinkingEffort::Max))
        );
        assert_eq!(next_effort(Some(ThinkingEffort::Max)), None);
    }

    #[test]
    fn thinking_rows_include_fetched_custom_and_unadvertised_builtins() {
        let mut app = App::new("mock", "mock-model", 0, None);
        let fetch = app.begin_thinking_fetch();
        app.open_thinking();
        assert!(app.finish_thinking_fetch_for(
            fetch,
            "mock-model".into(),
            Ok(vec![
                ThinkingEffort::Minimal,
                ThinkingEffort::High,
                ThinkingEffort::Custom("ultra".into()),
            ]),
        ));
        let Some(Overlay::Thinking(modal)) = &app.overlay else {
            panic!("thinking picker should be open");
        };
        let labels: Vec<&str> = modal.rows.iter().map(|row| row.label.as_str()).collect();
        // Fetched efforts first (including the model-specific "ultra"),
        // then every built-in the model did not advertise.
        assert_eq!(
            labels,
            vec!["Auto", "Minimal", "High", "ultra", "Low", "Medium", "XHigh", "Max"]
        );
        let ultra = modal
            .rows
            .iter()
            .find(|row| row.effort == Some(ThinkingEffort::Custom("ultra".into())))
            .unwrap();
        assert!(ultra.advertised);
        assert!(ultra.description.contains("mock-model"), "{}", ultra.description);
        let medium = modal
            .rows
            .iter()
            .find(|row| row.effort == Some(ThinkingEffort::Medium))
            .unwrap();
        assert!(!medium.advertised);
        assert!(medium.description.contains("not advertised"), "{}", medium.description);
        assert!(modal.fetched);
        assert!(!modal.loading);
    }

    #[test]
    fn thinking_fetch_keeps_the_selected_effort_even_when_unadvertised() {
        let mut app = App::new("mock", "mock-model", 0, None);
        app.set_thinking_effort(Some(ThinkingEffort::High));
        let fetch = app.begin_thinking_fetch();
        app.open_thinking();
        assert!(app.finish_thinking_fetch_for(
            fetch,
            "mock-model".into(),
            Ok(vec![ThinkingEffort::Custom("ultra".into())]),
        ));
        // High is not advertised by this model, but it stays listed and
        // stays selected instead of the selection jumping to Auto.
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::SetThinking(Some(ThinkingEffort::High))
        );
    }

    #[test]
    fn thinking_menu_keeps_a_current_custom_effort_visible_and_selectable() {
        let mut app = App::new("mock", "mock", 0, None);
        app.set_thinking_effort(Some(ThinkingEffort::Custom("ultra".into())));
        app.open_thinking();
        let Some(Overlay::Thinking(modal)) = &app.overlay else {
            panic!("thinking picker should be open");
        };
        assert_eq!(modal.selected, modal.rows.len() - 1);
        assert_eq!(
            modal.rows[modal.selected].effort,
            Some(ThinkingEffort::Custom("ultra".into()))
        );
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::SetThinking(Some(ThinkingEffort::Custom("ultra".into())))
        );
    }

    #[test]
    fn custom_effort_colors_are_stable_colored_and_distinct() {
        let ultra = effort_color(&Some(ThinkingEffort::Custom("ultra".into())));
        assert_ne!(ultra, Color::DarkGray);
        assert_eq!(
            ultra,
            effort_color(&Some(ThinkingEffort::Custom("ULTRA".into())))
        );
        assert_ne!(
            ultra,
            effort_color(&Some(ThinkingEffort::Custom("none".into())))
        );
        assert_ne!(ultra, effort_color(&Some(ThinkingEffort::High)));
        assert_eq!(effort_color(&None), Color::DarkGray);
    }

    #[test]
    fn effort_argument_completion_suggests_and_applies_fetched_efforts() {
        let mut app = App::new("mock", "mock-model", 0, None);
        app.seed_supported_efforts(
            "mock-model".into(),
            vec![
                ThinkingEffort::Minimal,
                ThinkingEffort::Custom("ultra".into()),
            ],
            Some(123),
        );
        for character in "/effort u".chars() {
            app.handle_key(KeyCode::Char(character), KeyModifiers::NONE);
        }
        assert!(app.slash_menu_visible());
        let suggestions: Vec<Option<ThinkingEffort>> =
            app.effort_suggestions().iter().map(|row| row.effort.clone()).collect();
        assert_eq!(suggestions, vec![Some(ThinkingEffort::Custom("ultra".into()))]);
        // Tab completes in place without submitting.
        assert_eq!(app.handle_key(KeyCode::Tab, KeyModifiers::NONE), Action::None);
        assert_eq!(app.input.text(), "/effort ultra");
        assert!(!app.slash_menu_visible());
        // Backspace reopens the menu; Enter then applies the suggestion.
        app.handle_key(KeyCode::Backspace, KeyModifiers::NONE);
        assert!(app.slash_menu_visible());
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::Submit("/effort ultra".into())
        );
    }

    #[test]
    fn ctrl_e_cycles_through_fetched_efforts_and_wraps_to_auto() {
        let mut app = App::new("mock", "mock-model", 0, None);
        app.seed_supported_efforts(
            "mock-model".into(),
            vec![
                ThinkingEffort::Low,
                ThinkingEffort::Custom("ultra".into()),
            ],
            Some(123),
        );
        let cycle = |app: &mut App| app.handle_key(KeyCode::Char('e'), KeyModifiers::CONTROL);
        assert_eq!(cycle(&mut app), Action::SetThinking(Some(ThinkingEffort::Low)));
        assert_eq!(
            cycle(&mut app),
            Action::SetThinking(Some(ThinkingEffort::Custom("ultra".into())))
        );
        assert_eq!(cycle(&mut app), Action::SetThinking(None));
    }

    #[test]
    fn unsupported_effort_error_offers_fallback_and_f_applies_it() {
        let mut app = App::new("mock", "mock-model", 0, None);
        app.seed_supported_efforts(
            "mock-model".into(),
            vec![ThinkingEffort::Low, ThinkingEffort::High],
            Some(123),
        );
        app.set_thinking_effort(Some(ThinkingEffort::Custom("ultra".into())));
        app.handle_event(AgentEvent::Error(
            "LLM: provider: HTTP 400: unsupported reasoning_effort 'ultra'".into(),
        ));
        let recovery = app.pending_effort_recovery.clone().unwrap();
        assert_eq!(recovery.failed, ThinkingEffort::Custom("ultra".into()));
        assert_eq!(recovery.suggestion, Some(ThinkingEffort::High));
        assert!(
            app.footer.as_ref().unwrap().text.contains("press f to fall back to high"),
            "{}",
            app.footer.as_ref().unwrap().text
        );
        assert_eq!(
            app.handle_key(KeyCode::Char('f'), KeyModifiers::NONE),
            Action::SetThinking(Some(ThinkingEffort::High))
        );
        assert_eq!(app.thinking_effort, Some(ThinkingEffort::High));
        assert!(app.pending_effort_recovery.is_none());

        // An advertised effort being rejected is not blamed on the effort.
        app.handle_event(AgentEvent::Error(
            "LLM: provider: HTTP 400: unsupported reasoning_effort".into(),
        ));
        assert!(app.pending_effort_recovery.is_none());
    }

    #[test]
    fn inspector_renders_state_and_closes_with_keys_and_click() {
        let mut app = App::new("mock-provider", "mock-model", 10, Some("s1".into()));
        app.workspace = "/tmp/ws".into();
        app.set_thinking_effort(Some(ThinkingEffort::High));
        app.seed_supported_efforts(
            "mock-model".into(),
            vec![
                ThinkingEffort::Low,
                ThinkingEffort::Custom("ultra".into()),
            ],
            Some(unix_now_secs()),
        );
        let text: String = app
            .render_inspector(60)
            .iter()
            .map(|line| {
                let mut row: String = line
                    .spans
                    .iter()
                    .map(|span| span.content.clone().into_owned())
                    .collect();
                row.push('\n');
                row
            })
            .collect();
        assert!(text.contains("mock-provider"), "{text}");
        assert!(text.contains("mock-model"), "{text}");
        assert!(text.contains("Advertised"), "{text}");
        assert!(text.contains("ultra"), "{text}");

        app.open_inspector();
        assert!(matches!(app.overlay, Some(Overlay::Inspector)));
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        assert_eq!(app.inspector_scroll, 1);
        app.handle_key(KeyCode::Esc, KeyModifiers::NONE);
        assert!(app.overlay.is_none());

        // The footer close target rendered by the UI closes the modal.
        app.open_inspector();
        app.modal_area = Rect::new(0, 0, 80, 20);
        app.click_targets.push(ClickTarget {
            rect: Rect::new(2, 18, 20, 1),
            action: ClickAction::CloseOverlay,
        });
        app.handle_mouse_click(3, 18);
        assert!(app.overlay.is_none());
    }

    #[test]
    fn wrap_inspector_text_hard_splits_long_words() {
        assert_eq!(
            wrap_inspector_text("abcdefghij", 4),
            vec!["abcd".to_string(), "efgh".to_string(), "ij".to_string()]
        );
        assert_eq!(
            wrap_inspector_text("one two three", 7),
            vec!["one two".to_string(), "three".to_string()]
        );
    }

    #[test]
    fn read_tool_shows_numbered_file_lines() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::ToolCall {
            id: "read-1".into(),
            name: "read".into(),
            arguments: json!({"path": "src/main.rs", "start": 2, "end": 3}),
        });
        app.handle_event(AgentEvent::ToolResult {
            id: "read-1".into(),
            name: "read".into(),
            output: "src/main.rs · lines 2-3 of 9\n2 | fn main() {}\n3 | println!(\"hi\");".into(),
            is_error: false,
        });
        let chat = render_text(&app, 80);
        assert_eq!(chat, "▸ ✓ Read src/main.rs");
        app.toggle_block("read-1");
        let expanded = render_text(&app, 80);
        assert!(expanded.contains("▾ ✓ Read src/main.rs"));
        assert!(expanded.contains("2 | fn main() {}"));
        assert!(expanded.contains("3 | println!(\"hi\");"));
    }

    #[test]
    fn patch_tool_shows_colored_diff_only_when_expanded() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::ToolCall {
            id: "patch-1".into(),
            name: "patch_file".into(),
            arguments: json!({"path": "a.txt", "search": "old", "replace": "new"}),
        });
        let chat = render_text(&app, 80);
        assert_eq!(chat, "▸ ⏳ Edit a.txt");
        app.handle_key(KeyCode::Char('t'), KeyModifiers::CONTROL);
        let expanded = render_text(&app, 80);
        assert!(expanded.contains("▾ ⏳ Edit a.txt"));
        assert!(expanded.contains("- old"));
        assert!(expanded.contains("+ new"));
    }

    #[test]
    fn expanding_a_batch_patch_keeps_all_diffs() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::ToolCall {
            id: "batch-patch".into(),
            name: "patch_file".into(),
            arguments: json!({"path": "a.txt", "patches": [
                {"search": "first old", "replace": "first new"},
                {"search": "second old", "replace": "second new"}
            ]}),
        });
        app.toggle_block("batch-patch");
        let expanded = render_text(&app, 80);
        assert!(expanded.contains("- first old") && expanded.contains("+ first new"));
        assert!(expanded.contains("- second old") && expanded.contains("+ second new"));
    }

    #[test]
    fn mouse_click_runs_command_target() {
        let mut app = App::new("mock", "mock", 0, None);
        app.click_targets.push(ClickTarget {
            rect: Rect { x: 2, y: 3, width: 10, height: 1 },
            action: ClickAction::Command("/models"),
        });
        assert_eq!(
            app.handle_mouse_click(4, 3),
            Action::Submit("/models".into())
        );
    }

    #[test]
    fn tool_detail_can_be_copied_and_closed_with_keyboard() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::ToolCall {
            id: "exec-1".into(),
            name: "exec".into(),
            arguments: json!({"cmd": "printf hello"}),
        });
        app.handle_event(AgentEvent::ToolResult {
            id: "exec-1".into(),
            name: "exec".into(),
            output: "first\nsecond\nthird".into(),
            is_error: false,
        });
        assert!(!render_text(&app, 80).contains("third"));
        app.handle_key(KeyCode::Char('t'), KeyModifiers::CONTROL);
        assert!(app.overlay.is_none());
        assert!(render_text(&app, 80).contains("third"));
        app.handle_key(KeyCode::Char('y'), KeyModifiers::CONTROL);
        assert_eq!(app.take_pending_copy().as_deref(), Some("first\nsecond\nthird"));
        // Ctrl+E now cycles thinking effort; Ctrl+T toggles the block shut.
        app.handle_key(KeyCode::Char('t'), KeyModifiers::CONTROL);
        assert!(!render_text(&app, 80).contains("third"));
    }

    #[test]
    fn finished_model_fetch_displays_provider_models() {
        let mut app = App::new("mock", "mock", 0, None);
        let connection = Connection {
            kind: ProviderKind::ChatGpt,
            name: ProviderKind::ChatGpt.label().into(),
            api_key: "key".into(),
            base_url: ProviderKind::ChatGpt.default_base_url().into(),
            model: "gpt-4o-mini".into(),
            thinking_effort: None,
        };
        app.start_model_fetch(connection);
        app.finish_model_fetch(Ok(vec!["gpt-4o".into(), "gpt-4o-mini".into()]));
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Models { ref models, .. }))
                if models.len() == 2
        ));
    }

    fn profile_connection(name: &str) -> Connection {
        Connection {
            kind: ProviderKind::Gonka,
            name: name.into(),
            api_key: "k".into(),
            base_url: format!("https://{name}.example/v1"),
            model: "m".into(),
            thinking_effort: None,
        }
    }

    #[test]
    fn stale_model_fetch_never_replaces_newer_loading_modal() {
        let mut app = App::new("mock", "mock", 0, None);
        let profiles = vec![profile_connection("Dahl"), profile_connection("JoinGonka")];
        app.overlay = Some(Overlay::Models(ModelModal::Profiles {
            profiles: profiles.clone(),
            selected: 0,
            query: None,
        }));
        let Action::FetchModels(first, _) = app.handle_key(KeyCode::Enter, KeyModifiers::NONE)
        else {
            panic!("profile enter should start a model fetch");
        };
        // Back out of the first fetch and start a second, newer one.
        app.handle_key(KeyCode::Esc, KeyModifiers::NONE);
        app.overlay = Some(Overlay::Models(ModelModal::Profiles {
            profiles,
            selected: 1,
            query: None,
        }));
        let Action::FetchModels(second, _) = app.handle_key(KeyCode::Enter, KeyModifiers::NONE)
        else {
            panic!("second profile enter should start a model fetch");
        };
        assert_ne!(first, second);
        // The slow first response arrives while the second modal loads.
        assert!(!app.finish_model_fetch_for(first, Ok(vec![ModelInfo::new("stale-model")])));
        assert!(matches!(
            &app.overlay,
            Some(Overlay::Models(ModelModal::Loading { connection }))
                if connection.name == "JoinGonka"
        ));
        // The current response still applies.
        assert!(app.finish_model_fetch_for(second, Ok(vec![ModelInfo::new("fresh-model")])));
        assert!(matches!(
            &app.overlay,
            Some(Overlay::Models(ModelModal::Models { connection, models, .. }))
                if connection.name == "JoinGonka"
                    && models.len() == 1
                    && models[0].id == "fresh-model"
        ));
    }

    #[test]
    fn click_started_model_fetch_is_request_tracked() {
        let mut app = App::new("mock", "mock", 0, None);
        app.overlay = Some(Overlay::Models(ModelModal::Profiles {
            profiles: vec![profile_connection("Dahl")],
            selected: 0,
            query: None,
        }));
        app.modal_area = Rect::new(0, 0, 40, 20);
        app.click_targets.push(ClickTarget {
            rect: Rect::new(1, 1, 10, 2),
            action: ClickAction::Profile(0),
        });
        let Action::FetchModels(request_id, _) = app.handle_mouse_click(2, 2) else {
            panic!("profile click should start a model fetch");
        };
        assert!(!app.finish_model_fetch_for(request_id + 999, Ok(vec![ModelInfo::new("stale")])));
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Loading { .. }))
        ));
        assert!(app.finish_model_fetch_for(request_id, Ok(vec![ModelInfo::new("fresh")])));
    }

    #[test]
    fn stale_catalogue_fetch_never_replaces_newer_loading_catalogue() {
        let mut app = App::new("mock", "mock", 0, None);
        let profiles = vec![profile_connection("Dahl"), profile_connection("JoinGonka")];
        let start_catalogue = |app: &mut App, profiles: Vec<Connection>| {
            app.overlay = Some(Overlay::Models(ModelModal::Profiles {
                profiles,
                selected: 2,
                query: None,
            }));
            match app.handle_key(KeyCode::Enter, KeyModifiers::NONE) {
                Action::FetchCatalogue(request_id, _) => request_id,
                other => panic!("catalogue enter should fetch, got {other:?}"),
            }
        };
        let first = start_catalogue(&mut app, profiles.clone());
        app.handle_key(KeyCode::Esc, KeyModifiers::NONE);
        let second = start_catalogue(&mut app, profiles.clone());
        assert_ne!(first, second);
        assert!(!app.finish_catalogue_fetch_for(
            first,
            vec![CatalogueEntry {
                connection: profiles[0].clone(),
                model: "stale".into(),
                supported_efforts: Vec::new(),
            }],
            Vec::new(),
        ));
        assert!(matches!(
            &app.overlay,
            Some(Overlay::Models(ModelModal::Catalogue { loading: true, entries, .. }))
                if entries.is_empty()
        ));
        assert!(app.finish_catalogue_fetch_for(
            second,
            vec![CatalogueEntry {
                connection: profiles[1].clone(),
                model: "fresh".into(),
                supported_efforts: Vec::new(),
            }],
            Vec::new(),
        ));
        assert!(matches!(
            &app.overlay,
            Some(Overlay::Models(ModelModal::Catalogue { loading: false, entries, .. }))
                if entries.len() == 1 && entries[0].model == "fresh"
        ));
    }

    #[test]
    fn ctrl_d_does_not_trigger_destructive_overlay_shortcuts() {
        let mut app = App::new("mock", "mock", 0, None);
        app.overlay = Some(Overlay::Models(ModelModal::Providers { selected: 0, query: None }));
        // Ctrl+D must not disconnect the provider.
        assert_eq!(
            app.handle_key(KeyCode::Char('d'), KeyModifiers::CONTROL),
            Action::None
        );
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Providers { .. }))
        ));
        // Ctrl+D must not delete a saved profile.
        app.overlay = Some(Overlay::Models(ModelModal::Profiles {
            profiles: vec![profile_connection("Dahl")],
            selected: 0,
            query: None,
        }));
        assert_eq!(
            app.handle_key(KeyCode::Char('d'), KeyModifiers::CONTROL),
            Action::None
        );
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Profiles { .. }))
        ));
        // Ctrl+D must not arm a session deletion; Ctrl+R must not rename.
        app.open_sessions(vec![SessionSummary {
            id: "one".into(),
            title: None,
            messages: 1,
            preview: String::new(),
        }]);
        assert_eq!(
            app.handle_key(KeyCode::Char('d'), KeyModifiers::CONTROL),
            Action::None
        );
        assert_eq!(
            app.handle_key(KeyCode::Char('r'), KeyModifiers::CONTROL),
            Action::None
        );
        if let Some(Overlay::Sessions(modal)) = &app.overlay {
            assert!(!modal.delete_armed);
            assert!(modal.rename_input.is_none());
        } else {
            panic!("sessions overlay should stay open");
        }
        // Plain `d` still arms, but Shift+Enter must not confirm the delete.
        app.handle_key(KeyCode::Char('d'), KeyModifiers::NONE);
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::SHIFT),
            Action::None
        );
        if let Some(Overlay::Sessions(modal)) = &app.overlay {
            assert!(modal.delete_armed);
        } else {
            panic!("modified Enter must not confirm a destructive action");
        }
    }

    #[test]
    fn api_key_connect_stamps_the_selected_thinking_effort() {
        let mut app = App::new("mock", "mock", 0, None);
        app.set_thinking_effort(Some(ThinkingEffort::High));
        app.overlay = Some(Overlay::Models(ModelModal::Providers { selected: 0, query: None }));
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        app.handle_key(KeyCode::Char('k'), KeyModifiers::NONE);
        let action = app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(
            action,
            Action::FetchModels(_, ref connection)
                if connection.thinking_effort == Some(ThinkingEffort::High)
        ));
    }

    #[test]
    fn paste_resets_mention_selection() {
        let mut app = App::new("mock", "mock", 0, None);
        app.mention_selected = 7;
        app.mention_dismissed = true;
        app.slash_selected = 3;
        app.handle_paste("@src/ma");
        assert_eq!(app.mention_selected, 0);
        assert!(!app.mention_dismissed);
        assert_eq!(app.slash_selected, 0);
    }

    #[cfg(unix)]
    #[test]
    fn mention_scan_skips_symlinked_dirs_files_and_cycles() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "gonka-mention-symlink-{}-{stamp}",
            std::process::id()
        ));
        let outside = root.join("outside");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(workspace.join("real")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(workspace.join("real/file.txt"), "x").unwrap();
        std::fs::write(outside.join("secret.txt"), "x").unwrap();
        std::os::unix::fs::symlink(&outside, workspace.join("linkdir")).unwrap();
        std::os::unix::fs::symlink(&workspace, workspace.join("loop")).unwrap();
        std::os::unix::fs::symlink(
            outside.join("secret.txt"),
            workspace.join("linkfile.txt"),
        )
        .unwrap();

        let files = collect_workspace_files(&workspace);
        assert_eq!(files, vec!["real/file.txt".to_string()], "{files:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn approval_preview_shows_patch_diff_and_exec_command() {
        let patch = ApprovalRequest {
            id: "1".into(),
            tool: "patch_file".into(),
            arguments: json!({"path": "a.txt", "search": "old", "replace": "new"}),
            diff: None,
        };
        assert_eq!(
            approval_preview(&patch),
            vec!["Edit a.txt", "- old", "+ new"]
        );
        let exec = ApprovalRequest {
            id: "2".into(),
            tool: "exec".into(),
            arguments: json!({"cmd": "cargo test"}),
            diff: None,
        };
        assert_eq!(approval_preview(&exec), vec!["$ cargo test"]);
    }

    #[test]
    fn compacted_event_is_rendered_as_pruned_block() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::Compacted {
            summary: "short technical summary".into(),
            removed: 4,
        });
        let rendered = render_text(&app, 80);
        assert!(rendered.contains("[Pruned]"));
        assert!(rendered.contains("4 messages replaced"));
    }

    #[test]
    fn escape_backs_out_of_a_draft_before_quitting() {
        let mut app = App::new("mock", "mock", 0, None);
        for character in "draft".chars() {
            app.handle_key(KeyCode::Char(character), KeyModifiers::NONE);
        }
        assert_eq!(app.handle_key(KeyCode::Esc, KeyModifiers::NONE), Action::None);
        assert!(app.input.is_empty());
        assert_eq!(app.handle_key(KeyCode::Esc, KeyModifiers::NONE), Action::Quit);
    }

    #[test]
    fn ctrl_c_quits_from_popups_and_approvals() {
        let mut app = App::new("mock", "mock", 0, None);
        app.open_models();
        assert_eq!(
            app.handle_key(KeyCode::Char('c'), KeyModifiers::CONTROL),
            Action::Quit
        );

        app.overlay = None;
        app.pending_approval = Some(ApprovalRequest {
            id: "call-1".into(),
            tool: "exec".into(),
            arguments: json!({"cmd": "ls"}),
            diff: None,
        });
        assert_eq!(
            app.handle_key(KeyCode::Char('c'), KeyModifiers::CONTROL),
            Action::Quit
        );
        assert_eq!(
            app.handle_key(KeyCode::Esc, KeyModifiers::NONE),
            Action::Approve {
                id: "call-1".into(),
                allowed: false,
                reason: None,
            }
        );
    }

    #[test]
    fn question_mark_opens_shortcuts_only_on_an_empty_prompt() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_key(KeyCode::Char('?'), KeyModifiers::NONE);
        assert!(matches!(app.overlay, Some(Overlay::Shortcuts)));
        assert!(app.input.is_empty());
        app.handle_key(KeyCode::Esc, KeyModifiers::NONE);
        assert!(app.overlay.is_none());

        app.handle_key(KeyCode::Char('a'), KeyModifiers::NONE);
        app.handle_key(KeyCode::Char('?'), KeyModifiers::NONE);
        assert!(app.overlay.is_none());
        assert_eq!(app.input.text(), "a?");
    }

    #[test]
    fn shift_tab_cycles_permission_modes() {
        let mut app = App::new("mock", "mock", 0, None);
        assert_eq!(app.permission_hint(), "Ask Shift+Tab to Plan");
        assert!(!app.auto_approves("patch_file"));

        app.handle_key(KeyCode::BackTab, KeyModifiers::NONE);
        assert_eq!(app.permission_hint(), "Plan Shift+Tab to Accept Edits");
        assert!(!app.auto_approves("patch_file"));
        assert!(!app.auto_approves("exec"));

        app.handle_key(KeyCode::BackTab, KeyModifiers::NONE);
        assert_eq!(app.permission_hint(), "Accept Edits Shift+Tab to Auto");
        assert!(app.auto_approves("patch_file"));
        assert!(!app.auto_approves("exec"));

        app.handle_key(KeyCode::BackTab, KeyModifiers::NONE);
        assert_eq!(app.permission_hint(), "Auto Shift+Tab to YOLO");
        assert!(!app.auto_approves("exec"));

        app.handle_key(KeyCode::BackTab, KeyModifiers::NONE);
        assert_eq!(app.permission_hint(), "YOLO Shift+Tab to Ask");
        assert!(app.auto_approves("exec"));
        assert!(app.auto_approves("patch_file"));

        app.auto_approve_session = true;
        assert_eq!(app.permission_hint(), "Auto-approve all Shift+Tab to Ask");
        app.handle_key(KeyCode::BackTab, KeyModifiers::NONE);
        assert!(!app.auto_approve_session);
        assert_eq!(app.permission_mode, PermissionMode::Ask);
    }

    #[test]
    fn context_percent_tracks_the_latest_prompt_size() {
        let mut app = App::new("mock", "mock", 0, None);
        assert_eq!(app.context_percent(), 0);
        app.cost = Some(CostUpdate {
            input_tokens: 60_000,
            cache_read_input_tokens: 40_000,
            cache_creation_input_tokens: 0,
            output_tokens: 10,
            request_usd: 0.0,
            session_usd: 0.0,
        });
        assert_eq!(app.context_percent(), 50);
        app.context_window = 100;
        assert_eq!(app.context_percent(), 100);
    }

    #[test]
    fn notices_render_with_a_bullet_and_hanging_indent() {
        let mut app = App::new("mock", "mock", 0, None);
        app.push_notice("first line\nsecond line");
        let chat = render_text(&app, 80);
        assert!(chat.contains("● first line"));
        assert!(chat.contains("  second line"));
    }

    #[test]
    fn tab_switches_between_model_list_and_custom_entry() {
        let mut app = App::new("mock", "mock", 0, None);
        let connection = Connection {
            kind: ProviderKind::ChatGpt,
            name: ProviderKind::ChatGpt.label().into(),
            api_key: "key".into(),
            base_url: ProviderKind::ChatGpt.default_base_url().into(),
            model: "gpt-4o-mini".into(),
            thinking_effort: None,
        };
        app.start_model_fetch(connection);
        app.finish_model_fetch(Ok(vec!["gpt-4o".into()]));
        app.handle_key(KeyCode::Tab, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Models { manual: true, .. }))
        ));
        app.handle_key(KeyCode::Tab, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Models { manual: false, .. }))
        ));
    }

    #[test]
    fn empty_model_list_enter_refetches_every_model() {
        let mut app = App::new("mock", "mock", 0, None);
        let connection = Connection {
            kind: ProviderKind::ChatGpt,
            name: ProviderKind::ChatGpt.label().into(),
            api_key: "key".into(),
            base_url: ProviderKind::ChatGpt.default_base_url().into(),
            model: "gpt-4o-mini".into(),
            thinking_effort: None,
        };
        app.start_model_fetch(connection);
        app.finish_model_fetch(Ok(Vec::new()));
        let action = app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(action, Action::FetchModels(_, _)));
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Loading { .. }))
        ));
    }

    #[test]
    fn model_modal_cycles_effort_without_connecting() {
        let mut app = App::new("mock", "mock", 0, None);
        let connection = Connection {
            kind: ProviderKind::ChatGpt,
            name: ProviderKind::ChatGpt.label().into(),
            api_key: "key".into(),
            base_url: ProviderKind::ChatGpt.default_base_url().into(),
            model: "gpt-4o-mini".into(),
            thinking_effort: None,
        };
        app.start_model_fetch(connection);
        app.finish_model_fetch(Ok(vec!["gpt-4o".into()]));
        assert_eq!(
            app.handle_key(KeyCode::Char('e'), KeyModifiers::NONE),
            Action::None
        );
        assert!(matches!(
            &app.overlay,
            Some(Overlay::Models(ModelModal::Models {
                connection,
                manual: false,
                ..
            })) if connection.thinking_effort == Some(ThinkingEffort::Low)
        ));
        app.handle_key(KeyCode::Char('e'), KeyModifiers::NONE);
        assert!(matches!(
            &app.overlay,
            Some(Overlay::Models(ModelModal::Models {
                connection,
                manual: false,
                ..
            })) if connection.thinking_effort == Some(ThinkingEffort::Medium)
        ));
    }

    #[test]
    fn subagent_update_renders_model_task_status_and_expandable_report() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::SubagentUpdate {
            id: "agent-1".into(),
            name: "scout".into(),
            model: "fast-model".into(),
            task: "inspect the workspace".into(),
            readonly: true,
            background: true,
            status: SubagentStatus::Running,
            summary: None,
        });
        let compact = render_text(&app, 100);
        assert!(compact.contains("Agent"), "{compact}");
        assert!(compact.contains("scout"), "{compact}");
        assert!(compact.contains("fast-model"), "{compact}");
        assert!(compact.contains("background"), "{compact}");
        assert!(compact.contains("running"), "{compact}");
        assert_eq!(app.running_subagent_count(), 1);
        assert_eq!(app.running_background_subagents(), 1);
        assert!(app.status_text().contains("1 sub-agent running"));

        app.handle_event(AgentEvent::SubagentUpdate {
            id: "agent-1".into(),
            name: "scout".into(),
            model: "fast-model".into(),
            task: "inspect the workspace".into(),
            readonly: true,
            background: true,
            status: SubagentStatus::Completed,
            summary: Some("found 3 files".into()),
        });
        assert_eq!(app.running_subagent_count(), 0);
        let compact = render_text(&app, 100);
        assert!(compact.contains("done"), "{compact}");
        assert!(!compact.contains("Report:"), "{compact}");
        app.toggle_block("agent-1");
        let expanded = render_text(&app, 100);
        assert!(expanded.contains("Task: inspect the workspace"), "{expanded}");
        assert!(expanded.contains("Report: found 3 files"), "{expanded}");
        let lines = app.subagent_lines();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("fast-model"));
        assert!(lines[0].contains("done"));
        assert!(lines[0].contains("background"));
    }

    #[test]
    fn bridged_subagent_tool_calls_update_the_agent_block() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::SubagentUpdate {
            id: "agent-7".into(),
            name: "scout".into(),
            model: "model-x".into(),
            task: "look around".into(),
            readonly: true,
            background: false,
            status: SubagentStatus::Running,
            summary: None,
        });
        app.handle_event(AgentEvent::ToolCall {
            id: "agent-7:call_1".into(),
            name: "[scout] read".into(),
            arguments: serde_json::json!({"path": "src/lib.rs"}),
        });
        let rendered = render_text(&app, 100);
        assert!(rendered.contains("1 tool"), "{rendered}");
        assert!(rendered.contains("scout › Read"), "{rendered}");
        assert!(app.subagent_lines()[0].contains("read"));
    }

    fn render_text(app: &App, width: u16) -> String {
        app.chat_lines(width)
            .iter()
            .map(|line| {
                line.spans
                    .iter()
                    .map(|span| span.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

}
