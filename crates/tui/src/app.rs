use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use crossterm::event::{KeyCode, KeyModifiers};
use gonka_core::{
    AgentEvent, ChatMessage, CheckpointInfo, CostUpdate, PermissionMode, Role, SessionSummary,
    ThinkingEffort,
    ToolCall,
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
    providers::{Connection, ProviderKind, GONKA_BROKERS},
};

// The UI paints no background of its own: neutral text follows the terminal
// theme and only the accents use fixed colors.
const BORDER: Color = Color::DarkGray;
const DIM: Color = Color::DarkGray;
const TEXT: Color = Color::Reset;
const USER: Color = Color::White;
/// Gonka Code is monochrome: white on the terminal's black background.
pub const ACCENT: Color = Color::White;
const ASSISTANT: Color = ACCENT;
const TOOL: Color = Color::White;
const THINKING: Color = Color::Gray;
const WARNING: Color = Color::Gray;
const ERROR: Color = Color::White;
/// Subtle accent for Gonka Code's own copy (branding, notices, onboarding),
/// so our text reads as ours without breaking the monochrome terminal theme.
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
    ("/sessions", "Resume a saved session"),
    ("/skills", "List discovered workspace skills"),
    ("/compact", "Compact the conversation"),
    ("/undo", "Undo the last file edit"),
    ("/plan", "Switch to read-only plan mode"),
    ("/todos", "Show the working task list"),
    ("/git", "Show branch, changes, diff stat and recent commits"),
    ("/diff", "Show the working tree diff summary"),
    ("/checkpoints", "List edit checkpoints and rewind to one"),
    ("/help", "Show help"),
    ("/model", "Select a provider and model"),
    ("/models", "Select a provider and model"),
    ("/disconnect", "Remove the saved provider connection"),
    ("/update", "Check for and install the latest Gonka Code release"),
    ("/thinking", "Select thinking effort"),
    ("/effort", "Select thinking effort"),
    ("/quit", "Exit Gonka Code"),
    ("/q", "Exit Gonka Code"),
];

/// Rows of the `?` shortcuts popup.
pub const SHORTCUTS: &[(&str, &str)] = &[
    ("Enter", "Send the message, Shift+Enter adds a newline"),
    ("/", "Browse commands"),
    ("?", "Show this list"),
    ("Shift+Tab", "Switch permission mode (Ask / Plan / Accept Edits / Auto / YOLO)"),
    ("PgUp PgDn", "Scroll the transcript, or use the mouse wheel"),
    ("/ or Ctrl+F", "Search providers, brokers and models in picker lists"),
    ("r / d in Sessions", "Rename / delete the selected session"),
    ("Enter in Checkpoints", "Rewind files to the selected checkpoint"),
    ("Click Ctrl+t", "Expand a tool or thinking block"),
    ("Ctrl+O", "Toggle the pinned todo panel above the prompt"),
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
    CloseOverlay,
    /// The `? for shortcuts` hint in the transcript footer.
    OpenShortcuts,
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

#[derive(Debug, Clone)]
pub enum Overlay {
    Models(ModelModal),
    Sessions(SessionsModal),
    Thinking(ThinkingModal),
    Inspector(String),
    Git(GitModal),
    Checkpoints(CheckpointsModal),
    /// Key reference opened with `?`.
    Shortcuts,
    /// Startup onboarding shown when no provider is connected yet.
    Welcome(WelcomeModal),
}

#[derive(Debug, Clone)]
pub struct WelcomeModal {
    pub selected: usize,
}

#[derive(Debug, Clone)]
pub struct ThinkingModal {
    pub selected: usize,
}

/// One row of the cross-broker catalogue: a model offered by a saved
/// broker profile, ready to connect with one Enter.
#[derive(Debug, Clone)]
pub struct CatalogueEntry {
    pub connection: Connection,
    pub model: String,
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
        models: Vec<String>,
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
pub struct SessionsModal {
    pub entries: Vec<SessionSummary>,
    pub selected: usize,
    /// Rename editor for the selected session, when active.
    pub rename_input: Option<InputEditor>,
    /// First press of Delete/d arms this; Enter confirms the removal.
    pub delete_armed: bool,
    /// Active search text (Some even when empty once / or Ctrl+F pressed).
    pub query: Option<String>,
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
    FetchModels(Connection),
    FetchCatalogue(Vec<Connection>),
    DeleteProfile(Connection),
    ConnectProvider(Connection),
    DisconnectProvider,
    ResumeSession(String),
    RenameSession { id: String, title: String },
    DeleteSession(String),
    RestoreCheckpoint(u64),
    SetThinking(Option<ThinkingEffort>),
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
    pub chat_scroll: u16,
    pub chat_viewport: u16,
    pub chat_width: u16,
    pub input: InputEditor,
    pub click_targets: Vec<ClickTarget>,
    pub inspector_area: Rect,
    pub modal_area: Rect,
    pub inspector_scroll: u16,
    pub inspector_viewport: u16,
    pub inspector_width: u16,
    pub inspector_persistent: bool,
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
}

/// One-line descriptions for the provider rows, aligned with
/// `ProviderKind::ALL` and reused by the picker filter.
pub const PROVIDER_DESCRIPTIONS: [&str; 5] = [
    "Anthropic Claude API",
    "OpenAI ChatGPT API",
    "Google Gemini API",
    "Custom OpenAI-compatible endpoint",
    "Gonka Network inference brokers",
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
                &[entry.id.as_str(), entry.title.as_deref().unwrap_or("")],
            )
        })
        .map(|(index, _)| index)
        .collect()
}

/// Positions of models matching the active search text.
pub fn model_filter(models: &[String], query: Option<&str>) -> Vec<usize> {
    models
        .iter()
        .enumerate()
        .filter(|(_, model)| query_matches(query, &[model.as_str()]))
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
    let mut out: Vec<String> = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if out.len() >= MAX_FILES {
                break;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            let path = entry.path();
            if path.is_dir() {
                if !name.starts_with('.') && !SKIP_DIRS.contains(&name.as_str()) {
                    stack.push(path);
                }
            } else if path.is_file() && !name.starts_with('.') {
                if let Ok(relative) = path.strip_prefix(root) {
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
            chat_scroll: 0,
            chat_viewport: 1,
            chat_width: 40,
            input: InputEditor::default(),
            click_targets: Vec::new(),
            inspector_area: Rect::default(),
            modal_area: Rect::default(),
            inspector_scroll: 0,
            inspector_viewport: 1,
            inspector_width: 40,
            inspector_persistent: false,
            animation_frame: 0,
            footer: None,
            tmux: false,
            stop_armed: false,
            stop_deadline: None,
            slash_selected: 0,
            slash_dismissed: false,
            focused_block: None,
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
                        .is_some_and(|id| self.set_tool_output(id, output.clone(), false));
                    if !matched {
                        self.entries.push(ChatEntry::Tool(ToolBlock {
                            id: message.tool_call_id.clone().unwrap_or_default(),
                            name: "tool".into(),
                            arguments: Value::Null,
                            output: Some(ToolOutput {
                                text: output,
                                is_error: false,
                            }),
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
                        .find(|message| message.role == Role::Assistant)
                    {
                        if last
                            .tool_calls
                            .iter()
                            .all(|existing| existing.id != call.id)
                        {
                            last.tool_calls.push(call);
                        }
                    }
                    messages.push(ChatMessage::tool(block.id.clone(), output.text.clone()));
                }
                ChatEntry::Thinking { .. }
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
            if let ChatEntry::Assistant { streaming, .. } | ChatEntry::Thinking { streaming, .. } =
                entry
            {
                *streaming = false;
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
        self.chat_scroll = 0;
        self.focused_block = None;
        self.stop_armed = false;
        self.stop_deadline = None;
        self.input.clear();
    }

    pub fn set_provider(&mut self, provider: String, model: String, session_id: Option<String>) {
        self.provider = provider;
        self.model = model;
        self.session_id = session_id;
    }

    pub fn set_thinking_effort(&mut self, effort: Option<ThinkingEffort>) {
        self.thinking_effort = effort;
    }

    pub fn set_session_title(&mut self, title: Option<String>) {
        self.session_title = title;
    }

    pub fn push_user(&mut self, text: String) {
        self.entries.push(ChatEntry::User(text));
        self.busy = true;
        self.follow_tail = true;
        self.chat_scroll = 0;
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
                    self.inspector_scroll = 0;
                }
            }
            AgentEvent::ToolCall {
                id,
                name,
                arguments,
            } => {
                self.seal_streams();
                self.entries.push(ChatEntry::Tool(ToolBlock {
                    id: id.clone(),
                    name,
                    arguments,
                    output: None,
                    expanded: false,
                    started_at: Instant::now(),
                    duration: None,
                }));
                self.focused_block = Some(id);
                self.inspector_scroll = 0;
            }
            AgentEvent::ToolResult {
                id,
                name,
                output,
                is_error,
            } => {
                self.seal_streams();
                if !self.set_tool_output(&id, output.clone(), is_error) {
                    self.entries.push(ChatEntry::Tool(ToolBlock {
                        id,
                        name,
                        arguments: Value::Null,
                        output: Some(ToolOutput {
                            text: output,
                            is_error,
                        }),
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
                // Keep the full question in the transcript if it is longer than
                // the inline panel's preview, and as a record after answering.
                self.entries.push(ChatEntry::Notice(format!("? {question}")));
                self.follow_tail = true;
                self.pending_question = Some(QuestionRequest { id, question, options });
            }
            AgentEvent::SubagentStarted { name } => {
                self.seal_streams();
                self.entries
                    .push(ChatEntry::Notice(format!("sub-agent '{name}' started")));
                self.follow_tail = true;
            }
            AgentEvent::SubagentFinished { name, summary } => {
                self.seal_streams();
                self.entries.push(ChatEntry::Notice(format!(
                    "sub-agent '{name}' finished: {}",
                    summary.lines().next().unwrap_or_default()
                )));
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
                self.seal_streams();
                self.auto_approve_session = false;
                self.permission_mode = mode;
                self.entries.push(ChatEntry::Notice(format!(
                    "permission mode: {}",
                    mode.label()
                )));
                self.follow_tail = true;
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
                self.set_footer(message.clone(), FooterTone::Error, Some(Duration::from_secs(15)));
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

        if self.pending_question.is_none() && self.slash_menu_visible() {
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
                KeyCode::Char('e') => {
                    self.toggle_focused_block();
                    Action::None
                }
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
        !self.slash_dismissed
            && self.overlay.is_none()
            && self.input.text().starts_with('/')
            && !self.input.text().contains(char::is_whitespace)
    }

    pub fn slash_matches(&self) -> Vec<&'static str> {
        let input = self.input.text();
        SLASH_COMMANDS
            .iter()
            .map(|(command, _)| *command)
            .filter(|command| command.starts_with(&input))
            .collect()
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
        self.slash_selected.min(self.slash_matches().len().saturating_sub(1))
    }

    pub fn open_models(&mut self) {
        let profiles = Connection::profiles_global();
        self.overlay = Some(Overlay::Models(if profiles.is_empty() {
            ModelModal::Providers { selected: 0, query: None }
        } else {
            ModelModal::Profiles { profiles, selected: 0, query: None }
        }));
    }

    pub fn open_welcome(&mut self) {
        self.overlay = Some(Overlay::Welcome(WelcomeModal { selected: 0 }));
    }

    pub fn start_model_fetch(&mut self, connection: Connection) {
        self.overlay = Some(Overlay::Models(ModelModal::Loading { connection }));
    }

    pub fn open_thinking(&mut self) {
        let selected = match self.thinking_effort {
            None => 0,
            Some(ThinkingEffort::Low) => 1,
            Some(ThinkingEffort::Medium) => 2,
            Some(ThinkingEffort::High) => 3,
        };
        self.overlay = Some(Overlay::Thinking(ThinkingModal { selected }));
    }

    pub fn open_sessions(&mut self, entries: Vec<SessionSummary>) {
        self.overlay = Some(Overlay::Sessions(SessionsModal {
            entries,
            selected: 0,
            rename_input: None,
            delete_armed: false,
            query: None,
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

    pub fn finish_model_fetch(&mut self, result: Result<Vec<String>, String>) {
        // Only clear the overlay when it is still the matching loading state;
        // taking it first would close Providers/Shortcuts on a stale result.
        let Some(Overlay::Models(ModelModal::Loading { connection })) = &self.overlay else {
            return;
        };
        let connection = connection.clone();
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

    pub fn finish_catalogue_fetch(&mut self, entries: Vec<CatalogueEntry>, errors: Vec<String>) {
        let Some(Overlay::Models(ModelModal::Catalogue {
            entries: target,
            selected,
            loading,
            error,
            ..
        })) = &mut self.overlay
        else {
            return;
        };
        if !*loading {
            return;
        }
        *target = entries;
        *selected = 0;
        *loading = false;
        *error = if errors.is_empty() {
            None
        } else {
            Some(errors.join("; "))
        };
    }

    pub fn handle_paste(&mut self, text: &str) {
        if let Some(overlay) = &mut self.overlay {
            match overlay {
                Overlay::Models(ModelModal::ProviderName { input, .. }) => {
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
                self.select_block(&id);
                Action::None
            }
            ClickAction::CloseOverlay => {
                self.overlay = None;
                Action::None
            }
            ClickAction::OpenShortcuts => {
                self.overlay = Some(Overlay::Shortcuts);
                Action::None
            }
            ClickAction::Command(command) => Action::Submit(command.to_string()),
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
        let total = self.render_chat(self.chat_width).lines.len() as u32;
        let viewport = self.chat_viewport.max(1) as u32;
        let maximum = total.saturating_sub(viewport);
        let current = if self.follow_tail {
            maximum
        } else {
            self.chat_scroll as u32
        };
        let next = if delta < 0 {
            current.saturating_sub(delta.unsigned_abs())
        } else {
            current.saturating_add(delta as u32).min(maximum)
        };
        if next == maximum {
            self.follow_tail = true;
            self.chat_scroll = 0;
        } else {
            self.follow_tail = false;
            // Paragraph::scroll takes u16; saturate instead of wrapping on
            // transcripts longer than u16::MAX lines.
            self.chat_scroll = next.min(u16::MAX as u32) as u16;
        }
    }

    pub fn scroll_inspector(&mut self, delta: i32) {
        let total = self.render_inspector(self.inspector_width).len() as u32;
        let viewport = self.inspector_viewport.max(1) as u32;
        let maximum = total.saturating_sub(viewport);
        let current = self.inspector_scroll as u32;
        let next = if delta < 0 {
            current.saturating_sub(delta.unsigned_abs())
        } else {
            current.saturating_add(delta as u32).min(maximum)
        };
        self.inspector_scroll = next.min(u16::MAX as u32) as u16;
    }

    pub fn scroll_overlay(&mut self, delta: i32) {
        if self.overlay.is_none() && self.slash_menu_visible() {
            let count = self.slash_matches().len();
            if count > 0 {
                if delta < 0 {
                    self.slash_selected = self.slash_selected.saturating_sub(delta.unsigned_abs() as usize);
                } else {
                    self.slash_selected = (self.slash_selected + delta as usize).min(count - 1);
                }
            }
            return;
        }
        if matches!(self.overlay, Some(Overlay::Inspector(_))) {
            self.scroll_inspector(delta);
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
                if modal.rename_input.is_none() {
                    step(&mut modal.selected, session_filter(&modal.entries, modal.query.as_deref()).len());
                }
            }
            Overlay::Checkpoints(modal) => step(&mut modal.selected, modal.entries.len()),
            Overlay::Thinking(modal) => step(&mut modal.selected, 4),
            Overlay::Welcome(modal) => step(&mut modal.selected, 3),
            _ => {}
        }
    }

    pub fn current_scroll(&self, total_lines: usize) -> u16 {
        let maximum = total_lines.saturating_sub(self.chat_viewport as usize);
        let maximum = maximum.min(u16::MAX as usize) as u16;
        if self.follow_tail {
            maximum
        } else {
            self.chat_scroll.min(maximum)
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

    /// Accent color for the current permission mode (monochrome theme).
    pub fn permission_color(&self) -> Color {
        if self.auto_approve_session {
            return Color::White;
        }
        match self.permission_mode {
            PermissionMode::Ask => Color::Gray,
            PermissionMode::Plan => Color::Rgb(96, 165, 250),
            PermissionMode::AcceptEdits => Color::White,
            PermissionMode::Auto => Color::Gray,
            PermissionMode::Yolo => Color::White,
        }
    }

    pub fn effort_label(&self) -> &'static str {
        effort_label(self.thinking_effort)
    }

    pub fn effort_color(&self) -> Color {
        effort_color(self.thinking_effort)
    }

    /// Right side of the composer status row.
    pub fn status_text(&self) -> String {
        let cost = self
            .cost
            .as_ref()
            .filter(|cost| cost.session_usd > 0.0)
            .map(|cost| format!(" · ${:.4} session", cost.session_usd))
            .unwrap_or_default();
        if self.stop_armed {
            return "Esc again to stop".into();
        }
        if self.pending_approval.is_some() {
            return format!("approval required{cost}");
        }
        if self.pending_question.is_some() {
            return format!("question pending — select or write an answer{cost}");
        }
        if self.busy {
            return format!("{} working{cost}", self.spinner());
        }
        if self.auto_approve_session {
            return format!("ready · auto-approve on{cost}");
        }
        format!("ready{cost}")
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
        self.render_chat(width).lines
    }

    pub fn render_chat(&self, width: u16) -> RenderedChat {
        let width = width.max(20) as usize;
        let mut lines = Vec::new();
        let mut blocks = Vec::new();
        for (index, entry) in self.entries.iter().enumerate() {
            if index > 0 {
                lines.push(Line::from(""));
            }
            match entry {
                ChatEntry::User(text) => {
                    push_prefixed(
                        &mut lines,
                        text,
                        width,
                        "› ",
                        Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
                    );
                }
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
                    let mut spans = Vec::new();
                    spans.push(Span::styled("› ", Style::default().fg(BORDER)));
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
                        spans.push(Span::styled("Thinking", style));
                    }
                    spans.push(Span::styled(
                        if *expanded { " [-]" } else { " [+]" },
                        Style::default().fg(BORDER),
                    ));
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
                    render_tool_compact(&mut lines, tool, width, selected);
                    blocks.push(BlockRange {
                        id: tool.id.clone(),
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
        }
        // The prompt is away and the model has not started thinking yet.
        if self.is_pondering() {
            if !lines.is_empty() {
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

    pub fn render_inspector(&self, width: u16) -> Vec<Line<'static>> {
        let width = width.max(20) as usize;
        let Some(id) = &self.focused_block else {
            return vec![
                Line::from(Span::styled("Inspector", Style::default().fg(TOOL).add_modifier(Modifier::BOLD))),
                Line::from(""),
                Line::from(Span::styled("Select a tool or thinking chip.", Style::default().fg(BORDER))),
            ];
        };
        let mut lines = Vec::new();
        for entry in &self.entries {
            match entry {
                ChatEntry::Thinking { id: block_id, text, .. } if block_id == id => {
                    lines.push(border_line(width, "thinking", '┌', '┐', THINKING));
                    for line in crate::markdown::render(text, width.saturating_sub(6).max(8)) {
                        push_spans_wrapped(&mut lines, line.spans, width, "", true);
                    }
                    lines.push(border_line(width, "", '└', '┘', THINKING));
                    return lines;
                }
                ChatEntry::Tool(tool) if &tool.id == id => {
                    render_tool_detail(&mut lines, tool, width);
                    return lines;
                }
                _ => {}
            }
        }
        lines.push(Line::from(Span::styled("Selection no longer available.", Style::default().fg(BORDER))));
        lines
    }

    fn handle_overlay(
        &mut self,
        overlay: Overlay,
        code: KeyCode,
        modifiers: KeyModifiers,
    ) -> (Option<Overlay>, Action) {
        match overlay {
            Overlay::Shortcuts => match code {
                KeyCode::Esc => (None, Action::None),
                _ => (Some(Overlay::Shortcuts), Action::None),
            },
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
            Overlay::Inspector(id) => match code {
                KeyCode::Up | KeyCode::PageUp => {
                    self.scroll_inspector(-3);
                    (Some(Overlay::Inspector(id)), Action::None)
                }
                KeyCode::Down | KeyCode::PageDown => {
                    self.scroll_inspector(3);
                    (Some(Overlay::Inspector(id)), Action::None)
                }
                KeyCode::Esc => (None, Action::None),
                _ => (Some(Overlay::Inspector(id)), Action::None),
            },
            Overlay::Sessions(mut modal) => {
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
                        KeyCode::Enter => {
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
                    KeyCode::Char('d' | 'D') | KeyCode::Delete => {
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
                    KeyCode::Down => modal.selected = (modal.selected + 1).min(3),
                    KeyCode::Enter => {
                        let effort = match modal.selected {
                            1 => Some(ThinkingEffort::Low),
                            2 => Some(ThinkingEffort::Medium),
                            3 => Some(ThinkingEffort::High),
                            _ => None,
                        };
                        return (None, Action::SetThinking(effort));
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
                    KeyCode::Char('d' | 'D') | KeyCode::Delete => {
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
                                selected: ProviderKind::ALL.len() - 1,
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
                    KeyCode::Char('d' | 'D') | KeyCode::Delete => {
                        if let Some(ProfileRow::Profile(index)) = rows.get(selected).copied() {
                            return (None, Action::DeleteProfile(profiles[index].clone()));
                        }
                    }
                    KeyCode::Enter => {
                        match rows.get(selected).copied() {
                            Some(ProfileRow::Profile(index)) => {
                                let connection = profiles[index].clone();
                                return (
                                    Some(Overlay::Models(ModelModal::Loading {
                                        connection: connection.clone(),
                                    })),
                                    Action::FetchModels(connection),
                                );
                            }
                            Some(ProfileRow::Catalogue) => {
                                return (
                                    Some(Overlay::Models(ModelModal::Catalogue {
                                        entries: Vec::new(),
                                        selected: 0,
                                        query: None,
                                        loading: true,
                                        error: None,
                                        brokers: profiles.len(),
                                    })),
                                    Action::FetchCatalogue(profiles),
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
                            thinking_effort: None,
                        };
                        (
                            Some(Overlay::Models(ModelModal::Loading {
                                connection: connection.clone(),
                            })),
                            Action::FetchModels(connection),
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
                                return (
                                    Some(Overlay::Models(ModelModal::Loading {
                                        connection: connection.clone(),
                                    })),
                                    Action::FetchModels(connection),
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
                    // Tab switches to the Custom entry, like `m`.
                    KeyCode::Tab | KeyCode::Char('m' | 'M') => {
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
                        connection.thinking_effort = next_effort(connection.thinking_effort);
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
                            connection.model = model;
                            return (None, Action::ConnectProvider(connection));
                        }
                        // Empty list: Enter re-runs detection and lists every
                        // model the provider exposes. While a search is
                        // active with no matches, Enter simply stays put.
                        if query.is_none() {
                            return (
                                Some(Overlay::Models(ModelModal::Loading {
                                    connection: connection.clone(),
                                })),
                                Action::FetchModels(connection),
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

    fn set_tool_output(&mut self, id: &str, output: String, is_error: bool) -> bool {
        for entry in self.entries.iter_mut().rev() {
            if let ChatEntry::Tool(tool) = entry {
                if tool.id == id {
                    tool.duration = Some(Instant::now().saturating_duration_since(tool.started_at));
                    tool.output = Some(ToolOutput {
                        text: output,
                        is_error,
                    });
                    return true;
                }
            }
        }
        false
    }

    /// Appends one streamed chunk to a still-running exec block. The final
    /// `ToolResult` later replaces this growing buffer.
    fn append_tool_output(&mut self, id: &str, chunk: String) {
        self.follow_tail = true;
        for entry in self.entries.iter_mut().rev() {
            if let ChatEntry::Tool(tool) = entry {
                if tool.id == id {
                    match &mut tool.output {
                        Some(output) => output.text.push_str(&chunk),
                        None => {
                            tool.output = Some(ToolOutput {
                                text: chunk,
                                is_error: false,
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
                ChatEntry::Tool(tool) => Some(tool.id.clone()),
                _ => None,
            })
            .collect()
    }

    fn select_block(&mut self, id: &str) {
        self.focused_block = Some(id.to_string());
        for entry in &mut self.entries {
            if let ChatEntry::Thinking {
                id: block_id,
                expanded,
                ..
            } = entry
            {
                if block_id.as_str() == id {
                    *expanded = !*expanded;
                    return;
                }
            }
        }
        self.inspector_scroll = 0;
        if !self.inspector_persistent {
            self.overlay = Some(Overlay::Inspector(id.to_string()));
        }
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
        self.select_block(&id);
    }

    fn toggle_last_block(&mut self) {
        if let Some(id) = self.block_ids().pop() {
            self.select_block(&id);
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
                _ => {}
            }
        }
        None
    }

    pub fn take_pending_copy(&mut self) -> Option<String> {
        self.pending_copy.take()
    }

    fn toggle_focused_block(&mut self) {
        if let Some(id) = self.focused_block.clone() {
            self.select_block(&id);
        }
    }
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
    let mut lines = vec![format!("create_file {path}")];
    if let Some(content) = string_argument(arguments, "content") {
        lines.extend(content.lines().map(|line| format!("+ {line}")));
    }
    lines
}

fn patch_preview(arguments: &Value) -> Vec<String> {
    let path = string_argument(arguments, "path").unwrap_or("?");
    let mut lines = vec![format!("patch_file {path}")];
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

fn render_tool_detail(lines: &mut Vec<Line<'static>>, tool: &ToolBlock, width: usize) {
    let mut detail = tool.clone();
    detail.expanded = true;
    render_tool(lines, &detail, width, None);
}

pub fn effort_label(effort: Option<ThinkingEffort>) -> &'static str {
    match effort {
        None => "auto",
        Some(ThinkingEffort::Low) => "low",
        Some(ThinkingEffort::Medium) => "medium",
        Some(ThinkingEffort::High) => "high",
    }
}

pub fn effort_color(effort: Option<ThinkingEffort>) -> Color {
    match effort {
        None => Color::DarkGray,
        Some(ThinkingEffort::Low) => Color::Gray,
        Some(ThinkingEffort::Medium) => Color::White,
        Some(ThinkingEffort::High) => Color::White,
    }
}

pub fn next_effort(effort: Option<ThinkingEffort>) -> Option<ThinkingEffort> {
    match effort {
        None => Some(ThinkingEffort::Low),
        Some(ThinkingEffort::Low) => Some(ThinkingEffort::Medium),
        Some(ThinkingEffort::Medium) => Some(ThinkingEffort::High),
        Some(ThinkingEffort::High) => None,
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

/// Status mark for a tool title: running, succeeded or failed.
fn tool_mark(tool: &ToolBlock) -> &'static str {
    match &tool.output {
        None => "⏳",
        Some(output) => {
            if output.is_error {
                "✗"
            } else {
                "✓"
            }
        }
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
    indent: &str,
    boxed: bool,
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
                push_diff_pair(lines, old[index], new[index], width, indent, boxed, ERROR, ASSISTANT);
                shown += 2;
            } else {
                // Only one slot left: show the removal plainly.
                push_single_diff_line(lines, true, old[index], width, indent, boxed);
                shown += 1;
            }
        } else if index < old.len() {
            push_single_diff_line(lines, true, old[index], width, indent, boxed);
            shown += 1;
        } else {
            push_single_diff_line(lines, false, new[index], width, indent, boxed);
            shown += 1;
        }
    }
    if total > shown {
        let extra = total - shown;
        let note = format!("… {} more diff lines", extra);
        if boxed {
            push_box_line(lines, &note, width, Style::default().fg(BORDER));
        } else {
            push_prefixed(lines, &note, width, indent, Style::default().fg(BORDER));
        }
    }
}

fn push_single_diff_line(
    lines: &mut Vec<Line<'static>>,
    removal: bool,
    text: &str,
    width: usize,
    indent: &str,
    boxed: bool,
) {
    let line = format!("{} {text}", if removal { "-" } else { "+" });
    let color = if removal { ERROR } else { ASSISTANT };
    if boxed {
        push_box_line(lines, &line, width, Style::default().fg(color));
    } else {
        push_prefixed(lines, &line, width, indent, Style::default().fg(color));
    }
}

/// Renders a paired `-`/`+` diff line set with the unchanged prefix and
/// suffix kept normal and only the truly changed middle in bold. `boxed`
/// selects the inspector box layout; otherwise the compact indent is used.
fn push_diff_pair(
    lines: &mut Vec<Line<'static>>,
    old: &str,
    new: &str,
    width: usize,
    indent: &str,
    boxed: bool,
    remove_color: Color,
    add_color: Color,
) {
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

    push_spans_wrapped(lines, removal, width, indent, boxed);
    push_spans_wrapped(lines, addition, width, indent, boxed);
}

/// Wraps a styled span list as one logical line, in the box (`│ … │`) or
/// compact-indent layout.
fn push_spans_wrapped(
    lines: &mut Vec<Line<'static>>,
    spans: Vec<Span<'static>>,
    width: usize,
    indent: &str,
    boxed: bool,
) {
    let content_width = if boxed {
        width.saturating_sub(4).max(1)
    } else {
        width.saturating_sub(indent.width() + 2).max(1)
    };
    let flat: Vec<(char, Style)> = spans
        .iter()
        .flat_map(|span| span.content.chars().map(move |c| (c, span.style)))
        .collect();
    for chunk in chunk_chars(&flat, content_width) {
        let mut row = Vec::new();
        if boxed {
            row.push(Span::styled("│ ".to_string(), Style::default().fg(BORDER)));
        } else {
            row.push(Span::styled(indent.to_string(), Style::default().fg(BORDER)));
        }
        row.extend(
            chunk
                .iter()
                .map(|(character, style)| Span::styled(character.to_string(), *style)),
        );
        if boxed {
            let used: usize = chunk
                .iter()
                .map(|(character, _)| UnicodeWidthChar::width(*character).unwrap_or(0))
                .sum();
            let padding = content_width.saturating_sub(used);
            row.push(Span::styled(
                format!("{} │", " ".repeat(padding)),
                Style::default().fg(BORDER),
            ));
        }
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
/// and text-content spans so the inspector has a clear contrast hierarchy.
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

/// Compact transcript read line with the same number/pipe/content hierarchy.
fn push_read_compact_line(
    lines: &mut Vec<Line<'static>>,
    source: &str,
    width: usize,
    indent: &str,
) {
    let spans = read_line_spans(source, TEXT);
    if spans.len() == 1 {
        push_prefixed(lines, source, width, indent, Style::default().fg(BORDER));
        return;
    }
    let number_width = spans[0].content.width();
    let content_width = width
        .saturating_sub(indent.width() + number_width + 3)
        .max(1);
    let wrapped = hard_wrap(&spans[2].content, content_width);
    for (index, line) in wrapped.iter().enumerate() {
        let mut row = vec![Span::styled(indent.to_string(), Style::default().fg(BORDER))];
        if index == 0 {
            row.push(spans[0].clone());
            row.push(Span::styled(" | ", Style::default().fg(BORDER)));
        } else {
            row.push(Span::styled(
                " ".repeat(number_width + 3),
                Style::default().fg(BORDER),
            ));
        }
        row.push(Span::styled(line.clone(), Style::default().fg(TEXT)));
        lines.push(Line::from(row));
    }
}

fn render_tool_compact(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolBlock,
    width: usize,
    selected: bool,
) {
    let indent = "  ";
    match tool.name.as_str() {
        "read" | "read_lines" => {
            let path = string_argument(&tool.arguments, "path").unwrap_or("?");
            let start = tool.arguments.get("start").and_then(Value::as_u64).unwrap_or(1);
            let end = tool
                .arguments
                .get("end")
                .and_then(Value::as_u64)
                .unwrap_or_else(|| start.saturating_add(199));
            lines.push(Line::from(Span::styled(
                format!("› {} read {path}:{start}-{end}{}", tool_mark(tool), tool_time(tool)),
                line_style(selected, TOOL),
            )));
            if let Some(output) = &tool.output {
                if output.text.starts_with("[Pruned:") {
                    push_prefixed(lines, &output.text, width, indent, Style::default().fg(WARNING));
                } else {
                    // Tool output already carries true line numbers.
                    let shown: Vec<&str> = output.text.lines().take(5).collect();
                    for source in &shown {
                        push_read_compact_line(lines, source, width, indent);
                    }
                    let total = output.text.lines().count();
                    if total > shown.len() {
                        push_prefixed(
                            lines,
                            &format!("… {} more lines", total - shown.len()),
                            width,
                            indent,
                            Style::default().fg(BORDER),
                        );
                    }
                }
            }
        }
        "create_file" => {
            let path = string_argument(&tool.arguments, "path").unwrap_or("?");
            lines.push(Line::from(Span::styled(
                format!("› {} create_file {path}{}", tool_mark(tool), tool_time(tool)),
                line_style(selected, TOOL),
            )));
            if let Some(content) = string_argument(&tool.arguments, "content") {
                let limit = if tool.expanded { 500 } else { 6 };
                push_diff_block(lines, "", &content, width, indent, false, limit);
            }
            push_compact_status(lines, tool, width, indent);
        }
        "patch_file" => {
            let path = string_argument(&tool.arguments, "path").unwrap_or("?");
            lines.push(Line::from(Span::styled(
                format!("› {} patch_file {path}{}", tool_mark(tool), tool_time(tool)),
                line_style(selected, TOOL),
            )));
            let mut pairs: Vec<(&str, &str)> = Vec::new();
            if let Some(patches) = tool.arguments.get("patches").and_then(Value::as_array) {
                for patch in patches {
                    if let (Some(search), Some(replace)) = (
                        string_argument(patch, "search"),
                        string_argument(patch, "replace"),
                    ) {
                        pairs.push((search, replace));
                    }
                }
            } else if let (Some(search), Some(replace)) = (
                string_argument(&tool.arguments, "search"),
                string_argument(&tool.arguments, "replace"),
            ) {
                pairs.push((search, replace));
            }
            for (search, replace) in pairs {
                push_diff_block(lines, search, replace, width, indent, false, 6);
            }
            push_compact_status(lines, tool, width, indent);
        }
        "exec" => {
            lines.push(Line::from(Span::styled(
                format!("› {} exec{}", tool_mark(tool), tool_time(tool)),
                line_style(selected, TOOL),
            )));
            let command = string_argument(&tool.arguments, "cmd")
                .or_else(|| string_argument(&tool.arguments, "command"))
                .unwrap_or("?");
            push_prefixed(lines, &format!("$ {command}"), width, indent, Style::default().fg(USER));
            push_compact_output(lines, tool, width, indent, 2);
            push_compact_status(lines, tool, width, indent);
        }
        _ => {
            lines.push(Line::from(Span::styled(
                format!("› {} {}{}", tool_mark(tool), tool.name, tool_time(tool)),
                line_style(selected, TOOL),
            )));
            push_prefixed(
                lines,
                &tool_summary(&tool.name, &tool.arguments),
                width,
                indent,
                Style::default().fg(BORDER),
            );
            push_compact_output(lines, tool, width, indent, 2);
            push_compact_status(lines, tool, width, indent);
        }
    }
}

fn push_compact_output(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolBlock,
    width: usize,
    indent: &str,
    limit: usize,
) {
    let Some(output) = &tool.output else {
        return;
    };
    if output.text.starts_with("[Pruned:") {
        push_prefixed(lines, &output.text, width, indent, Style::default().fg(WARNING));
        return;
    }
    let color = if output.is_error { ERROR } else { ASSISTANT };
    let content_width = width.saturating_sub(indent.width()).max(1);
    let wrapped = hard_wrap(&output.text, content_width);
    for line in wrapped.iter().take(limit) {
        push_prefixed(lines, line, width, indent, Style::default().fg(color));
    }
    if wrapped.len() > limit {
        push_prefixed(
            lines,
            &format!("… {} more output lines", wrapped.len() - limit),
            width,
            indent,
            Style::default().fg(BORDER),
        );
    }
}

fn push_compact_status(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolBlock,
    width: usize,
    indent: &str,
) {
    let Some(output) = &tool.output else {
        return;
    };
    if output.text.starts_with("[Pruned:") {
        return;
    }
    let (label, color) = if output.is_error {
        ("error", ERROR)
    } else {
        ("ok", ASSISTANT)
    };
    push_prefixed(lines, label, width, indent, Style::default().fg(color));
}

fn render_tool(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolBlock,
    width: usize,
    focused: Option<&str>,
) {
    let color = if focused == Some(tool.id.as_str()) {
        Color::White
    } else {
        TOOL
    };
    match tool.name.as_str() {
        "read" | "read_lines" => render_read_tool(lines, tool, width, color),
        "patch_file" => render_patch_tool(lines, tool, width, color),
        "create_file" => render_create_tool(lines, tool, width, color),
        "exec" => render_exec_tool(lines, tool, width, color),
        _ => render_generic_tool(lines, tool, width, color),
    }
}

fn render_read_tool(lines: &mut Vec<Line<'static>>, tool: &ToolBlock, width: usize, color: Color) {
    let path = string_argument(&tool.arguments, "path").unwrap_or("?");
    let start = tool.arguments.get("start").and_then(Value::as_u64).unwrap_or(1);
    let end = tool
        .arguments
        .get("end")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| start.saturating_add(199));
    let title = format!("{} read {path}:{start}-{end}{}", tool_mark(tool), tool_time(tool));
    lines.push(border_line(width, &title, '┌', '┐', color));
    if let Some(output) = &tool.output {
        if output.text.starts_with("[Pruned:") {
            push_box_line(lines, &output.text, width, Style::default().fg(WARNING));
        } else {
            // Tool output already carries true line numbers and a header.
            let shown: Vec<&str> = output.text.lines().take(if tool.expanded { 500 } else { 4 }).collect();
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
    lines.push(border_line(width, "", '└', '┘', color));
}

fn render_patch_tool(lines: &mut Vec<Line<'static>>, tool: &ToolBlock, width: usize, color: Color) {
    let path = string_argument(&tool.arguments, "path").unwrap_or("?");
    let title = format!("{} patch_file {path}{}", tool_mark(tool), tool_time(tool));
    lines.push(border_line(width, &title, '┌', '┐', color));
    let search = string_argument(&tool.arguments, "search")
        .or_else(|| string_argument(&tool.arguments, "old_text"));
    let replace = string_argument(&tool.arguments, "replace")
        .or_else(|| string_argument(&tool.arguments, "new_text"));
    let limit = if tool.expanded { 500 } else { 8 };
    match (search, replace) {
        (Some(search), Some(replace)) => {
            push_diff_block(lines, &search, &replace, width, "", true, limit);
        }
        _ => {
            if let Ok(pretty) = serde_json::to_string_pretty(&tool.arguments) {
                for line in hard_wrap(&pretty, width.saturating_sub(4).max(1)).iter().take(limit) {
                    push_box_line(lines, line, width, Style::default().fg(BORDER));
                }
            }
        }
    }
    push_tool_status(lines, tool, width);
    lines.push(border_line(width, "", '└', '┘', color));
}

fn render_create_tool(lines: &mut Vec<Line<'static>>, tool: &ToolBlock, width: usize, color: Color) {
    let path = string_argument(&tool.arguments, "path").unwrap_or("?");
    let title = format!("{} create_file {path}{}", tool_mark(tool), tool_time(tool));
    lines.push(border_line(width, &title, '┌', '┐', color));
    let limit = if tool.expanded { 500 } else { 8 };
    if let Some(content) = string_argument(&tool.arguments, "content") {
        push_diff_block(lines, "", &content, width, "", true, limit);
    }
    push_tool_status(lines, tool, width);
    lines.push(border_line(width, "", '└', '┘', color));
}

fn render_exec_tool(lines: &mut Vec<Line<'static>>, tool: &ToolBlock, width: usize, color: Color) {
    lines.push(border_line(width, &format!("{} exec{}", tool_mark(tool), tool_time(tool)), '┌', '┐', color));
    let command = string_argument(&tool.arguments, "cmd")
        .or_else(|| string_argument(&tool.arguments, "command"))
        .unwrap_or("?");
    for line in hard_wrap(&format!("$ {command}"), width.saturating_sub(4).max(1)) {
        push_box_line(lines, &line, width, Style::default().fg(USER));
    }
    push_tool_output(lines, tool, width, if tool.expanded { 500 } else { 2 });
    push_tool_status(lines, tool, width);
    lines.push(border_line(width, "", '└', '┘', color));
}

fn render_generic_tool(lines: &mut Vec<Line<'static>>, tool: &ToolBlock, width: usize, color: Color) {
    lines.push(border_line(width, &format!("{} {}{}", tool_mark(tool), tool.name, tool_time(tool)), '┌', '┐', color));
    let summary = tool_summary(&tool.name, &tool.arguments);
    for line in hard_wrap(&summary, width.saturating_sub(4).max(1)) {
        push_box_line(lines, &line, width, Style::default().fg(BORDER));
    }
    if tool.expanded {
        if let Ok(pretty) = serde_json::to_string_pretty(&tool.arguments) {
            for line in hard_wrap(&pretty, width.saturating_sub(4).max(1)).iter().take(40) {
                push_box_line(lines, line, width, Style::default().fg(BORDER));
            }
        }
    }
    push_tool_output(lines, tool, width, if tool.expanded { 500 } else { 2 });
    push_tool_status(lines, tool, width);
    lines.push(border_line(width, "", '└', '┘', color));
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

fn push_tool_status(lines: &mut Vec<Line<'static>>, tool: &ToolBlock, width: usize) {
    let Some(output) = &tool.output else {
        return;
    };
    if output.text.starts_with("[Pruned:") {
        return;
    }
    let (label, color) = if output.is_error {
        ("[err]", ERROR)
    } else {
        ("[ok]", ASSISTANT)
    };
    push_box_line(lines, label, width, Style::default().fg(color));
}

fn tool_summary(name: &str, arguments: &Value) -> String {
    match name {
        "read" | "read_lines" => {
            let path = string_argument(arguments, "path").unwrap_or("?");
            let start = arguments.get("start").and_then(Value::as_u64).unwrap_or(1);
            let end = arguments
                .get("end")
                .and_then(Value::as_u64)
                .unwrap_or_else(|| start.saturating_add(199));
            format!("{path}:{start}-{end}")
        }
        "patch_file" | "create_file" => string_argument(arguments, "path").unwrap_or("?").to_string(),
        "exec" => format!(
            "$ {}",
            string_argument(arguments, "cmd")
                .or_else(|| string_argument(arguments, "command"))
                .unwrap_or("?")
        ),
        _ => serde_json::to_string(arguments).unwrap_or_else(|_| arguments.to_string()),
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

fn push_box_line(lines: &mut Vec<Line<'static>>, content: &str, width: usize, style: Style) {
    if width < 4 {
        lines.push(Line::from(Span::styled(content.to_string(), style)));
        return;
    }
    let inner_width = width - 4;
    let content = truncate_width(content, inner_width);
    let padding = inner_width.saturating_sub(content.width());
    lines.push(Line::from(vec![
        Span::styled("│ ", Style::default().fg(BORDER)),
        Span::styled(content, style),
        Span::styled(
            format!("{} │", " ".repeat(padding)),
            Style::default().fg(BORDER),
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
            output: Some(ToolOutput { text: "file contents".into(), is_error: false }),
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
            SessionSummary { id: "111".into(), title: Some("Fix parser".into()), messages: 1 },
            SessionSummary { id: "222".into(), title: Some("Other work".into()), messages: 1 },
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
        assert!(matches!(action, Action::FetchModels(ref connection) if connection.name == "Dahl"));

        app.overlay = Some(Overlay::Models(ModelModal::Profiles {
            profiles: profiles.clone(),
            selected: 2,
            query: None,
        }));
        let action = app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(matches!(action, Action::FetchCatalogue(ref list) if list.len() == 2));
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Catalogue { loading: true, .. }))
        ));

        app.finish_catalogue_fetch(
            vec![
                CatalogueEntry { connection: profiles[0].clone(), model: "MiniMax-M2".into() },
                CatalogueEntry { connection: profiles[1].clone(), model: "GLM-5".into() },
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
        assert_eq!(provider_filter(Some("gonka")), vec![4]);
        assert_eq!(provider_filter(Some("anthropic")), vec![0]);
        let dahl = GONKA_BROKERS.iter().position(|broker| broker.id == "dahl").unwrap();
        assert_eq!(broker_filter(Some("dahl")), vec![dahl]);
        assert_eq!(
            model_filter(&["GLM-5".to_string(), "gpt-4o".to_string()], Some("glm")),
            vec![0]
        );
    }

    #[test]
    fn sessions_rename_and_delete_emit_actions() {
        let mut app = App::new("mock", "mock", 0, None);
        app.open_sessions(vec![
            SessionSummary { id: "one".into(), title: Some("Old".into()), messages: 2 },
            SessionSummary { id: "two".into(), title: None, messages: 0 },
        ]);
        app.handle_key(KeyCode::Char('r'), KeyModifiers::NONE);
        app.handle_key(KeyCode::Char('!'), KeyModifiers::NONE);
        assert_eq!(
            app.handle_key(KeyCode::Enter, KeyModifiers::NONE),
            Action::RenameSession { id: "one".to_string(), title: "Old!".to_string() }
        );

        app.open_sessions(vec![SessionSummary { id: "one".into(), title: None, messages: 2 }]);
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

        app.set_tool_output("call_1", "done".into(), false);
        let lines = app.chat_lines(60);
        assert!(lines
            .iter()
            .any(|line| line_text(line).contains("✓ exec")));

        app.set_tool_output("call_1", "boom".into(), true);
        let lines = app.chat_lines(60);
        assert!(lines
            .iter()
            .any(|line| line_text(line).contains("✗ exec")));

        // Fixed duration renders as a human readable suffix.
        let mut app2 = App::new("mock", "mock", 0, None);
        app2.entries.push(ChatEntry::Tool(ToolBlock {
            id: "call_2".into(),
            name: "exec".into(),
            arguments: json!({"cmd":"ls"}),
            output: Some(ToolOutput { text: "ok".into(), is_error: false }),
            expanded: false,
            started_at: Instant::now(),
            duration: Some(Duration::from_millis(1200)),
        }));
        let lines = app2.chat_lines(60);
        assert!(lines
            .iter()
            .any(|line| line_text(line).contains("✓ exec · 1.2s")));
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
            output: Some(ToolOutput { text: "ok".into(), is_error: false }),
            expanded: false,
            started_at: Instant::now(),
            duration: Some(Duration::from_millis(40)),
        }));
        let lines = app.chat_lines(80);
        let text: Vec<String> = lines.iter().map(|line| line_text(line)).collect();
        assert!(text.iter().any(|line| line.contains("- let value = compute(x);")));
        assert!(text.iter().any(|line| line.contains("+ let value = compute(y);")));
        // The changed character is bold in both rows.
        let changed: Vec<&Line<'static>> = lines
            .iter()
            .filter(|line| line_text(line).contains("compute("))
            .collect();
        assert!(changed.iter().any(|line| line
            .spans
            .iter()
            .any(|span| span.content == "x" || span.content.contains('x')
                && span.style.add_modifier.contains(Modifier::BOLD))));
    }

    #[test]
    fn read_lines_render_with_contrast_hierarchy() {
        let mut app = App::new("mock", "mock", 0, None);
        app.entries.push(ChatEntry::Tool(ToolBlock {
            id: "call_4".into(),
            name: "read".into(),
            arguments: json!({"path":"a.rs"}),
            output: Some(ToolOutput {
                text: "a.rs · lines 1-2 of 10\n12 | fn main() {}\n13 | }".into(),
                is_error: false,
            }),
            expanded: false,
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
        app.overlay = Some(Overlay::Shortcuts);
        // Overlapping rects: the last-drawn (top-most) target must win.
        app.click_targets.push(ClickTarget {
            rect: Rect::new(0, 0, 10, 10),
            action: ClickAction::ToggleBlock("bottom".into()),
        });
        app.click_targets.push(ClickTarget {
            rect: Rect::new(0, 0, 10, 10),
            action: ClickAction::CloseOverlay,
        });
        app.handle_mouse_click(5, 5);
        assert!(app.overlay.is_none(), "top-most target should win");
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
            output: Some(ToolOutput {
                text: "a\nb".into(),
                is_error: false,
            }),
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
        app.handle_event(AgentEvent::TokenStream("answer".into()));
        let rendered = render_text(&app, 80);
        assert!(rendered.contains("› Thinking"));
        assert!(!rendered.contains("planning"));
        assert!(rendered.contains("answer"));
        app.focused_block = Some("thinking-0".into());
        assert!(render_inspector_text(&app, 80).contains("planning"));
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
        assert!(rendered.contains("[-]"));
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
        assert!(chat.contains("✓ read src/main.rs:2-3"));
        let inspector = render_inspector_text(&app, 80);
        assert!(inspector.contains("read src/main.rs:2-3"));
        assert!(inspector.contains("2 | fn main() {}"));
        assert!(inspector.contains("3 | println!(\"hi\");"));
    }

    #[test]
    fn patch_tool_shows_diff_without_expansion() {
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(AgentEvent::ToolCall {
            id: "patch-1".into(),
            name: "patch_file".into(),
            arguments: json!({"path": "a.txt", "search": "old", "replace": "new"}),
        });
        let chat = render_text(&app, 80);
        assert!(chat.contains("⏳ patch_file a.txt"));
        let inspector = render_inspector_text(&app, 80);
        assert!(inspector.contains("patch_file a.txt"));
        assert!(inspector.contains("- old"));
        assert!(inspector.contains("+ new"));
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
    fn tool_chip_click_opens_inspector_on_narrow_layout() {
        let mut app = App::new("mock", "mock", 0, None);
        app.inspector_persistent = false;
        app.handle_event(AgentEvent::ToolCall {
            id: "read-1".into(),
            name: "read_lines".into(),
            arguments: json!({"path": "a.rs", "start": 1, "end": 2}),
        });
        app.click_targets.push(ClickTarget {
            rect: Rect { x: 0, y: 0, width: 20, height: 1 },
            action: ClickAction::ToggleBlock("read-1".into()),
        });
        app.handle_mouse_click(2, 0);
        assert!(matches!(app.overlay, Some(Overlay::Inspector(ref id)) if id == "read-1"));
    }

    #[test]
    fn tool_chip_click_selects_persistent_inspector() {
        let mut app = App::new("mock", "mock", 0, None);
        app.inspector_persistent = true;
        app.handle_event(AgentEvent::ToolCall {
            id: "read-1".into(),
            name: "read_lines".into(),
            arguments: json!({"path": "a.rs", "start": 1, "end": 2}),
        });
        app.click_targets.push(ClickTarget {
            rect: Rect { x: 0, y: 0, width: 20, height: 1 },
            action: ClickAction::ToggleBlock("read-1".into()),
        });
        app.handle_mouse_click(2, 0);
        assert!(app.overlay.is_none());
        assert_eq!(app.focused_block.as_deref(), Some("read-1"));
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
            vec!["patch_file a.txt", "- old", "+ new"]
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
        assert!(matches!(action, Action::FetchModels(_)));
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

    fn render_inspector_text(app: &App, width: u16) -> String {
        app.render_inspector(width)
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
