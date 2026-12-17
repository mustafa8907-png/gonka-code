use std::{env, path::PathBuf, sync::Arc, time::Duration};

use crossterm::event::{Event, EventStream, KeyEventKind, MouseButton, MouseEventKind};
use futures_util::StreamExt;
use gonka_core::{
    context_window_for_model, Agent, AgentConfig, AgentError, AgentEvent, ChatMessage,
    CheckpointStore, LlmProvider, ModelCatalog, PermissionMode, Pricing, RepoMap, Session,
    SessionManager, SkillRegistry, ThinkingEffort, UnconfiguredProvider, UserCommand,
    DEFAULT_LLM_RETRIES, DEFAULT_MAX_STEPS, DEFAULT_RETRY_DELAY_MS,
};
use gonka_core::mcp::McpManager;
use ratatui::{backend::CrosstermBackend, Terminal};
use tokio::sync::mpsc;

use crate::{
    app::{Action, App, CatalogueEntry, FooterTone, GitModal},
    providers::{
        unix_now_secs, Connection, ConnectionCatalog, ModelInfo,
        SUPPORTED_EFFORTS_CACHE_TTL_SECS,
    },
    terminal, ui, update,
};

const HELP: &str = "Gonka Code TUI commands:\n\
  /about      show version and workspace information\n\
  /new        start a fresh session\n\
  /sessions   list, search, export/import and resume saved sessions\n\
  /skills     list discovered workspace skills\n\
  /compact    summarize and compact the conversation\n\
  /undo       undo the last file edit\n\
  /plan       switch to read-only plan mode (Shift+Tab cycles modes)\n\
  /todos      show the working task list\n\
  /subagents  list sub-agents, their models and status (/agents alias)\n\
  /wait       wait for background sub-agents and print their reports\n\
  /git        show branch, changes, diff stat and recent commits\n\
  /diff       show the working tree diff summary\n\
  /checkpoints  list edit checkpoints and rewind to one\n\
  /help       show this help\n\
  /model      connect a provider and choose a model\n\
  /models     select a provider and model\n\
  /list-models  list model ids available from the connected provider\n\
  /mcp        manage MCP connections; /mcps is an alias\n\
  /mcp add    enter a remote MCP server URL\n\
  /disconnect remove the saved provider connection\n\
  /update     check for and install the latest release\n\
  /thinking   select thinking effort: Auto, every effort the model advertises\n\
              (fetched live, incl. model-specific ones), plus the built-ins\n\
  /effort     alias for /thinking; /effort <value> (e.g. xhigh) sets it directly\n\
              /inspector  (or Alt+I) show provider, session, context and effort details\n\
  /quit       exit (also /q, /exit)\n\
  \n\
  Enter sends; Shift+Enter inserts a newline.\n\
  Shift+Tab switches the permission mode; ? lists shortcuts.\n\
  PgUp/PgDn or mouse wheel scroll the chat.\n\
  Click a tool or thinking block to expand/collapse it in the chat. Ctrl+t toggles the latest block.\n\
  Press Esc once, then Esc again, to stop the active model.\n\
  Sessions: / search · r rename · d delete · e export · i import\n\
  Approvals: ↑/↓ picks Allow, Allow for this session, Deny or Deny for a reason.\n\
  Questions: ↑/↓ picks an option or Write an answer; Enter confirms.\n\
  Ctrl+C, or Esc on an empty prompt, exits Gonka Code.";

#[derive(Debug, Clone)]
struct Options {
    mode: PermissionMode,
    auto_approve: bool,
    resume: bool,
    session: bool,
    upgrade: bool,
    model: Option<String>,
    workspace: Option<PathBuf>,
    session_id: Option<String>,
    no_update: bool,
    no_mcp: bool,
}

struct AgentHandle {
    command_tx: mpsc::Sender<UserCommand>,
    event_rx: mpsc::Receiver<AgentEvent>,
    task: tokio::task::JoinHandle<()>,
}

struct Runtime {
    workspace: PathBuf,
    config: AgentConfig,
    session: Option<Session>,
    connection: Option<Connection>,
    thinking_effort: Option<ThinkingEffort>,
    sessions_enabled: bool,
    update_running: bool,
    mcp_tx: mpsc::Sender<McpEvent>,
    agent: AgentHandle,
}

enum McpEvent {
    Connection(Result<Option<String>, String>),
    BrowserUnavailable(String),
}

enum UpdateEvent {
    Start,
    Status(FooterTone, String),
    Finished(Result<String, String>),
}

#[tokio::main]
pub async fn entry() {
    if update::maybe_apply_from_args() {
        return;
    }
    if let Err(error) = run().await {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let options = match parse_args() {
        Ok(options) => options,
        Err(error) => {
            eprintln!("error: {error}\n");
            print_help();
            std::process::exit(2);
        }
    };

    if options.upgrade {
        return upgrade_from_cli().await;
    }

    let current_dir = env::current_dir()?;
    let workspace = match options.workspace.as_ref() {
        Some(directory) => {
            let path = if directory.is_absolute() {
                directory.clone()
            } else {
                current_dir.join(directory)
            };
            if !path.is_dir() {
                return Err(format!("workspace directory not found: {}", path.display()).into());
            }
            path
        }
        None => current_dir,
    };
    // A saved provider.json wins over ambient environment variables: the
    // user's explicit /model choice must survive launches where the shell
    // exports a default API key.
    let saved_connection = Connection::load_global(&workspace);
    let mut profile_migration_error: Option<String> = None;
    if let Some(saved) = &saved_connection {
        // Migrate the single saved connection into the profile list once.
        // A failure (e.g. a corrupt profiles file) is surfaced on screen
        // below instead of being silently swallowed.
        profile_migration_error = saved.save_profile_global().err();
    }
    let mut connection = saved_connection.or_else(|| Connection::from_env());
    let mut connection_notice: Option<String> = None;
    if let Some(model) = options.model.as_deref() {
        match connection.as_mut() {
            Some(active) => active.model = model.to_string(),
            None => {
                connection_notice = Some(format!(
                    "--model {model} ignored: no provider connected; use /model to connect one"
                ));
            }
        }
    }
    let provider: Arc<dyn LlmProvider> = match &connection {
        Some(current) => match current.provider() {
            Ok(provider) => provider,
            Err(error) => {
                connection_notice = Some(format!(
                    "saved provider could not start: {error}; /model to reconnect"
                ));
                connection = None;
                Arc::new(UnconfiguredProvider::new())
            }
        },
        None => {
            if connection_notice.is_none() {
                connection_notice = Some(
                    "No provider connected. Choose a Gonka-compatible broker with /model.".into(),
                );
            }
            Arc::new(UnconfiguredProvider::new())
        }
    };
    if let Some(error) = profile_migration_error {
        connection_notice = Some(match connection_notice {
            Some(notice) => format!("{notice}; saved profiles could not be updated: {error}"),
            None => format!("saved profiles could not be updated: {error}"),
        });
    }

    let mut config = AgentConfig::new(&workspace);
    let mcp_error = if options.no_mcp {
        None
    } else {
        match McpManager::load(&workspace) {
            Ok(mcp) => {
                mcp.restore();
                config.mcp = Some(mcp);
                None
            }
            Err(error) => Some(error),
        }
    };
    config.mode = options.mode;
    config.max_steps = env_usize("GONKA_MAX_STEPS", DEFAULT_MAX_STEPS)?.max(1);
    config.llm_retries = env_usize("GONKA_LLM_RETRIES", DEFAULT_LLM_RETRIES)?;
    config.retry_delay_ms = env_u64("GONKA_RETRY_DELAY_MS", DEFAULT_RETRY_DELAY_MS)?;
    config.prune_after_turns =
        env_usize("GONKA_PRUNE_AFTER_TURNS", config.prune_after_turns)?.max(1);
    config.prune_min_chars = env_usize("GONKA_PRUNE_MIN_CHARS", config.prune_min_chars)?;
    config.repo_map_tokens = env_usize("GONKA_REPO_MAP_TOKENS", config.repo_map_tokens)?;
    config.context_window = env_usize(
        "GONKA_CONTEXT_WINDOW",
        context_window_for_model(provider.model()),
    )?;
    let input_price = env_f64("GONKA_INPUT_PRICE", 0.0)?;
    let output_price = env_f64("GONKA_OUTPUT_PRICE", 0.0)?;
    config.pricing = Pricing {
        input_per_million: input_price,
        output_per_million: output_price,
        cache_read_per_million: env_f64("GONKA_CACHE_READ_PRICE", input_price * 0.1)?,
        cache_write_per_million: env_f64("GONKA_CACHE_WRITE_PRICE", input_price * 1.25)?,
    };

    let (session, history, session_notice) = if options.session {
        let manager = SessionManager::for_workspace(&workspace);
        if let Some(id) = options.session_id.as_deref() {
            let session = manager
                .list()?
                .into_iter()
                .find(|session| session.id() == id)
                .ok_or_else(|| format!("session not found: {id}"))?;
            let messages = session.messages()?;
            let notice = format!(
                "resumed session {} ({} messages)",
                session.id(),
                messages.len()
            );
            (Some(session), messages, notice)
        } else if options.resume {
            match manager.latest_with_messages()? {
                Some((session, messages)) => {
                    let notice = format!(
                        "resumed session {} ({} messages)",
                        session.id(),
                        messages.len()
                    );
                    (Some(session), messages, notice)
                }
                None => {
                    let notice =
                        "no previous session; a new one starts with your first message".to_string();
                    (None, Vec::new(), notice)
                }
            }
        } else {
            let notice = "session starts with your first message".to_string();
            (None, Vec::new(), notice)
        }
    } else {
        if options.resume {
            eprintln!("warning: --resume ignored because sessions are disabled");
        }
        (None, Vec::new(), "session recording disabled".to_string())
    };

    let repo_map_tokens = RepoMap::build(&workspace, config.repo_map_tokens).estimated_tokens();
    let provider_name = connection
        .as_ref()
        .map(|connection| connection.name.clone())
        .unwrap_or_else(|| provider.name().to_string());
    let provider_model = provider.model().to_string();
    let session_id = session.as_ref().map(|session| session.id().to_string());
    let history_for_agent = history.clone();
    let lazy_session = if options.session && session.is_none() {
        Some(SessionManager::for_workspace(&workspace))
    } else {
        None
    };
    let thinking_effort = connection
        .as_ref()
        .and_then(|connection| connection.thinking_effort.clone());
    let catalog: Option<Arc<dyn ModelCatalog>> = connection
        .as_ref()
        .map(|connection| Arc::new(ConnectionCatalog::new(connection.clone())) as Arc<dyn ModelCatalog>);
    let agent = spawn_agent(
        &config,
        provider,
        catalog,
        session.clone(),
        lazy_session,
        history_for_agent,
    )?;
    let (update_tx, mut update_rx) = mpsc::channel::<UpdateEvent>(4);
    let (mcp_tx, mut mcp_rx) = mpsc::channel(8);
    let mut runtime = Runtime {
        workspace,
        config,
        session,
        connection,
        thinking_effort,
        sessions_enabled: options.session,
        update_running: false,
        mcp_tx,
        agent,
    };

    let mut app = App::new(provider_name, provider_model, repo_map_tokens, session_id);
    app.permission_mode = options.mode;
    app.session_title = runtime
        .session
        .as_ref()
        .and_then(|session| session.title().ok().flatten());
    app.auto_approve_session = options.auto_approve;
    app.workspace = runtime.workspace.display().to_string();
    app.tmux = env::var("TMUX").is_ok_and(|value| !value.trim().is_empty());
    if app.tmux {
        app.set_footer(
            "Tmux detected · PgUp/PgDn scroll · prefix+PgUp enters tmux copy mode",
            FooterTone::Info,
            Some(Duration::from_secs(4)),
        );
    }
    app.set_thinking_effort(runtime.thinking_effort.clone());
    if let Some(connection) = &runtime.connection {
        if let Some((efforts, fetched_at)) = connection.cached_supported_efforts() {
            app.seed_supported_efforts(connection.model.clone(), efforts, Some(fetched_at));
        }
    }
    app.restore_history(&history);
    app.push_notice(session_notice);
    if let Some(notice) = connection_notice {
        app.push_notice(notice);
    }
    if let Some(error) = mcp_error {
        app.push_notice(format!("Could not load MCP connections: {error}"));
    }
    let discovered = SkillRegistry::discover(&runtime.workspace);
    let skill_count = discovered.skills().len() + discovered.injected().len();
    if skill_count > 0 {
        app.push_notice(format!(
            "{skill_count} workspace skill{} found: {}; /skills lists them",
            if skill_count == 1 { "" } else { "s" },
            discovered.summary()
        ));
    }
    app.push_notice("Gonka Code ready. Type / for commands, ? for shortcuts.");
    if runtime.connection.is_none() {
        app.open_welcome();
    }
    app.context_window = runtime.config.context_window;

    if !options.no_update {
        let startup_update = update_tx.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(2)).await;
            let _ = startup_update.send(UpdateEvent::Start).await;
        });
    }
    // Fetch responses carry the request id of the loading modal they were
    // started for, so a stale response can never replace a newer modal.
    let (fetch_tx, mut fetch_rx) =
        mpsc::channel::<(u64, Connection, Result<Vec<ModelInfo>, String>)>(1);
    let (catalogue_tx, mut catalogue_rx) =
        mpsc::channel::<(u64, Vec<CatalogueEntry>, Vec<String>)>(1);
    let (thinking_tx, mut thinking_rx) =
        mpsc::channel::<(u64, Connection, Result<Vec<ThinkingEffort>, String>)>(1);
    terminal::install_panic_hook();
    // Fullscreen viewport: stay in this terminal, start at the top, and use the
    // whole TUI area without opening an external terminal or alternate screen.
    let _terminal_guard = terminal::TerminalGuard::enter()?;
    let mut terminal = Terminal::new(CrosstermBackend::new(std::io::stdout()))?;
    terminal.clear()?;
    let mut key_events = EventStream::new();
    let mut ticker = tokio::time::interval(std::time::Duration::from_millis(120));

    loop {
        terminal.draw(|frame| {
            terminal::record_viewport_bottom(frame.area().bottom());
            ui::draw(frame, &mut app);
        })?;
        if let Some(text) = app.take_pending_copy() {
            use std::io::Write as _;
            let mut backend = terminal.backend_mut();
            let _ = backend.write_all(osc52_sequence(&text).as_bytes());
            let _ = backend.flush();
        }
        tokio::select! {
            biased;
            terminal_event = key_events.next() => {
                let Some(terminal_event) = terminal_event else {
                    return Err("terminal event stream closed".into());
                };
                match terminal_event? {
                    Event::Key(key) => {
                        if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
                            continue;
                        }
                        let action = app.handle_key(key.code, key.modifiers);
                        if handle_action(action, &mut app, &mut runtime, &fetch_tx, &catalogue_tx, &thinking_tx, &update_tx).await? {
                            break;
                        }
                    }
                    Event::Mouse(mouse) => match mouse.kind {
                        MouseEventKind::Down(MouseButton::Left) => {
                            let action = app.handle_mouse_click(mouse.column, mouse.row);
                            if handle_action(action, &mut app, &mut runtime, &fetch_tx, &catalogue_tx, &thinking_tx, &update_tx).await? {
                                break;
                            }
                        }
                        MouseEventKind::ScrollUp => {
                            if app.modal_area.contains((mouse.column, mouse.row).into()) {
                                app.scroll_overlay(-1);
                            } else {
                                app.scroll_chat(-3);
                            }
                        }
                        MouseEventKind::ScrollDown => {
                            if app.modal_area.contains((mouse.column, mouse.row).into()) {
                                app.scroll_overlay(1);
                            } else {
                                app.scroll_chat(3);
                            }
                        }
                        _ => {}
                    },
                    Event::Paste(text) => app.handle_paste(&text),
                    Event::Resize(_, _) => {
                        terminal.autoresize()?;
                        app.tmux = env::var("TMUX").is_ok_and(|value| !value.trim().is_empty());
                    }
                    Event::FocusGained | Event::FocusLost => {}
                }
            }
            agent_event = runtime.agent.event_rx.recv() => {
                let Some(agent_event) = agent_event else {
                    app.push_notice("agent channel closed");
                    break;
                };
                if let AgentEvent::SessionStarted { id } = &agent_event {
                    if let Ok(sessions) = SessionManager::for_workspace(&runtime.workspace).list() {
                        if let Some(session) = sessions.into_iter().find(|session| session.id() == id.as_str()) {
                            runtime.session = Some(session);
                        }
                    }
                }
                app.handle_event(agent_event);
                if let Some(request) = app.pending_approval.take() {
                    if app.auto_approves(&request.tool) {
                        runtime
                            .agent
                            .command_tx
                            .send(UserCommand::Approve {
                                id: request.id,
                                allowed: true,
                                reason: None,
                            })
                            .await?;
                    } else {
                        app.pending_approval = Some(request);
                    }
                }
            }
            catalogue_result = catalogue_rx.recv() => {
                if let Some((request_id, entries, errors)) = catalogue_result {
                    app.finish_catalogue_fetch_for(request_id, entries, errors);
                }
            }
            thinking_result = thinking_rx.recv() => {
                if let Some((request_id, connection, result)) = thinking_result {
                    let model = connection.model.clone();
                    if let Ok(efforts) = &result {
                        // Persist per endpoint+model so the picker (and
                        // /effort completion) is instant next launch.
                        let _ = connection.store_supported_efforts_cache(efforts);
                    }
                    let error = result.as_ref().err().cloned();
                    if app.finish_thinking_fetch_for(request_id, model, result) {
                        if let Some(error) = error {
                            app.set_footer(
                                format!("Supported efforts fetch failed: {error} · showing built-in efforts"),
                                FooterTone::Error,
                                Some(Duration::from_secs(15)),
                            );
                        }
                    }
                }
            }
            fetch_result = fetch_rx.recv() => {
                if let Some((request_id, connection, result)) = fetch_result {
                    if let Ok(models) = &result {
                        // Persist the fetched catalogue so `/models` and saved
                        // profiles open instantly next time without a fetch.
                        let _ = connection.store_models_cache(models);
                    }
                    let error = result.as_ref().err().cloned();
                    // Only an accepted (still-current) response may put up
                    // the error footer or replace the loading modal.
                    if app.finish_model_fetch_for(request_id, result) {
                        if let Some(error) = error {
                            app.set_footer(
                                format!("Model list failed: {error} · Tab enters a model manually"),
                                FooterTone::Error,
                                Some(Duration::from_secs(15)),
                            );
                        }
                    }
                }
            }
            update_event = update_rx.recv() => {
                let Some(update_event) = update_event else {
                    continue;
                };
                match update_event {
                    UpdateEvent::Start => start_update(&mut app, &mut runtime, &update_tx),
                    UpdateEvent::Status(tone, message) => app.set_footer(message, tone, None),
                    UpdateEvent::Finished(Ok(message)) => {
                        runtime.update_running = false;
                        app.set_footer(message, FooterTone::Success, Some(Duration::from_secs(8)));
                    }
                    UpdateEvent::Finished(Err(error)) => {
                        runtime.update_running = false;
                        app.set_footer(error, FooterTone::Error, Some(Duration::from_secs(12)));
                    }
                }
            }
            Some(event) = mcp_rx.recv() => match event {
                McpEvent::Connection(Ok(login)) => {
                    if let Some(mcp) = &runtime.config.mcp {
                        app.update_mcp_rows(mcp.rows(), login.as_deref());
                    }
                    if login.is_some() {
                        app.set_footer("MCP sign-in ready · use /mcp to open or copy the link", FooterTone::Info, Some(Duration::from_secs(10)));
                    } else {
                        app.set_footer("MCP connected", FooterTone::Success, Some(Duration::from_secs(6)));
                    }
                }
                McpEvent::Connection(Err(error)) => {
                    app.push_notice(format!("MCP connection failed: {error}"));
                    app.set_footer(format!("MCP: {error}"), FooterTone::Error, Some(Duration::from_secs(12)));
                }
                McpEvent::BrowserUnavailable(url) => {
                    app.pending_copy = Some(url.clone());
                    app.push_notice(format!("Open this MCP sign-in link in your browser:\n{url}"));
                    app.set_footer("Browser unavailable · sign-in link sent to clipboard", FooterTone::Info, Some(Duration::from_secs(10)));
                }
            },
            _ = ticker.tick() => {
                app.tick();
                if matches!(app.overlay, Some(crate::app::Overlay::Mcp(_))) {
                    if let Some(mcp) = &runtime.config.mcp {
                        app.update_mcp_rows(mcp.rows(), None);
                    }
                }
            },
        }
    }

    let _ = runtime.agent.command_tx.send(UserCommand::Quit).await;
    runtime.agent.task.abort();
    terminal.show_cursor()?;
    Ok(())
}

async fn handle_action(
    action: Action,
    app: &mut App,
    runtime: &mut Runtime,
    fetch_tx: &mpsc::Sender<(u64, Connection, Result<Vec<ModelInfo>, String>)>,
    catalogue_tx: &mpsc::Sender<(u64, Vec<CatalogueEntry>, Vec<String>)>,
    thinking_tx: &mpsc::Sender<(u64, Connection, Result<Vec<ThinkingEffort>, String>)>,
    update_tx: &mpsc::Sender<UpdateEvent>,
) -> Result<bool, Box<dyn std::error::Error>> {
    match action {
        Action::None => {}
        Action::AddMcp(url) => start_mcp_connection(app, runtime, url, true),
        Action::ConnectMcp(url) => start_mcp_connection(app, runtime, url, false),
        Action::OpenMcpLogin(url) => {
            let sender = runtime.mcp_tx.clone();
            tokio::spawn(async move {
                if !open_browser(&url).await {
                    let _ = sender.send(McpEvent::BrowserUnavailable(url)).await;
                }
            });
        }
        Action::Quit => {
            let _ = runtime.agent.command_tx.send(UserCommand::Quit).await;
            return Ok(true);
        }
        Action::Cancel => {
            app.push_notice("stop requested");
            let _ = runtime.agent.command_tx.send(UserCommand::Cancel).await;
        }
        Action::Submit(text) => {
            if submit_command(text, app, runtime, fetch_tx, thinking_tx, update_tx).await? {
                return Ok(true);
            }
        }
        Action::Approve {
            id,
            allowed,
            reason,
        } => {
            runtime
                .agent
                .command_tx
                .send(UserCommand::Approve {
                    id,
                    allowed,
                    reason,
                })
                .await?;
        }
        Action::Answer { id, text } => {
            runtime
                .agent
                .command_tx
                .send(UserCommand::Answer { id, text })
                .await?;
        }
        Action::Scroll(delta) => app.scroll_chat(delta),
        Action::SetPermissionMode(mode) => {
            app.auto_approve_session = false;
            app.permission_mode = mode;
            runtime
                .agent
                .command_tx
                .send(UserCommand::SetPermissionMode(mode))
                .await?;
        }
        Action::ShowTodos => {
            runtime.agent.command_tx.send(UserCommand::ShowTodos).await?;
        }
        Action::FetchModels(request_id, connection) => {
            let tx = fetch_tx.clone();
            tokio::spawn(async move {
                let result = connection.fetch_model_infos().await;
                let _ = tx.send((request_id, connection, result)).await;
            });
        }
        Action::SetThinking(effort) => {
            apply_thinking_effort(app, runtime, effort).await?;
        }
        Action::RefreshThinkingEfforts => {
            start_thinking_fetch(app, runtime, thinking_tx);
        }
        Action::ConnectProvider(connection) => {
            switch_provider(app, runtime, connection, SwitchKind::FullReset).await?;
        }
        Action::DisconnectProvider => {
            disconnect_provider(app, runtime).await?;
        }
        Action::ResumeSession(id) => {
            resume_session(app, runtime, &id).await?;
        }
        Action::FetchCatalogue(request_id, connections) => {
            let tx = catalogue_tx.clone();
            tokio::spawn(async move {
                let mut entries: Vec<CatalogueEntry> = Vec::new();
                let mut errors: Vec<String> = Vec::new();
                for connection in &connections {
                    let fetched = match connection.cached_models() {
                        Some((models, _)) => Ok(models),
                        None => match connection.fetch_model_infos().await {
                            Ok(models) => {
                                let _ = connection.store_models_cache(&models);
                                Ok(models)
                            }
                            Err(error) => Err(error),
                        },
                    };
                    match fetched {
                        Ok(models) => {
                            entries.extend(models.into_iter().map(|model| CatalogueEntry {
                                connection: connection.clone(),
                                model: model.id,
                                supported_efforts: model.supported_efforts,
                            }));
                        }
                        Err(error) => errors.push(format!("{}: {error}", connection.name)),
                    }
                }
                let _ = tx.send((request_id, entries, errors)).await;
            });
        }
        Action::DeleteProfile(connection) => {
            let is_active = runtime.connection.as_ref().is_some_and(|active| {
                active.kind == connection.kind
                    && active.name == connection.name
                    && active.base_url == connection.base_url
            });
            match connection.remove_profile_global() {
                Ok(()) => {
                    app.push_notice(format!("deleted profile {}", connection.name));
                    if is_active {
                        disconnect_provider(app, runtime).await?;
                    } else {
                        app.open_models();
                    }
                }
                // A failed delete (unreadable/corrupt profiles file, lock
                // timeout, write error) must not disconnect the active
                // provider or drop its saved connection: stay connected,
                // surface the error, and reopen the profiles list.
                Err(error) => {
                    app.push_notice(format!("could not delete profile {}", connection.name));
                    app.set_footer(
                        format!("could not delete profile: {error}"),
                        FooterTone::Error,
                        Some(Duration::from_secs(12)),
                    );
                    app.open_models();
                }
            }
        }
        Action::RenameSession { id, title } => {
            let manager = SessionManager::for_workspace(&runtime.workspace);
            match manager.rename(&id, &title) {
                Ok(()) => app.push_notice(format!("session renamed to \"{title}\"")),
                Err(error) => app.push_notice(format!("could not rename session: {error}")),
            }
            reopen_sessions(app, runtime);
        }
        Action::DeleteSession(id) => {
            let manager = SessionManager::for_workspace(&runtime.workspace);
            match manager.delete(&id) {
                Ok(()) => app.push_notice(format!("deleted session {id}")),
                Err(error) => app.push_notice(format!("could not delete session: {error}")),
            }
            reopen_sessions(app, runtime);
        }
        Action::ExportSession { id, path } => {
            let manager = SessionManager::for_workspace(&runtime.workspace);
            let target = resolve_session_path(&runtime.workspace, &path);
            match manager.export_to(&id, &target) {
                Ok(count) => {
                    let message = format!(
                        "exported session {id} ({count} records) to {}",
                        target.display()
                    );
                    app.push_notice(message.clone());
                    app.set_footer(message, FooterTone::Success, Some(Duration::from_secs(8)));
                }
                Err(error) => {
                    let message = format!("could not export session: {error}");
                    app.push_notice(message.clone());
                    app.set_footer(message, FooterTone::Error, Some(Duration::from_secs(12)));
                }
            }
            reopen_sessions(app, runtime);
        }
        Action::ImportSession { path } => {
            let manager = SessionManager::for_workspace(&runtime.workspace);
            let source = resolve_session_path(&runtime.workspace, &path);
            match manager.import_from(&source) {
                Ok(session) => {
                    let message = format!("imported session as {}", session.id());
                    app.push_notice(message.clone());
                    app.set_footer(message, FooterTone::Success, Some(Duration::from_secs(8)));
                }
                Err(error) => {
                    let message = format!("could not import session: {error}");
                    app.push_notice(message.clone());
                    app.set_footer(message, FooterTone::Error, Some(Duration::from_secs(12)));
                }
            }
            reopen_sessions(app, runtime);
        }
        Action::RestoreCheckpoint(sequence) => {
            let store = CheckpointStore::for_workspace(&runtime.workspace);
            match store.restore_sequence(sequence) {
                Ok(restored) => app.push_notice(format!(
                    "rewound to checkpoint #{sequence:06}: {}",
                    restored.join(", ")
                )),
                Err(error) => {
                    app.push_notice(format!("could not rewind to checkpoint #{sequence:06}: {error}"))
                }
            }
            app.open_checkpoints(store.list_snapshots());
        }
    }
    Ok(false)
}

fn start_mcp_connection(app: &mut App, runtime: &Runtime, url: String, add: bool) {
    let Some(mcp) = runtime.config.mcp.clone() else {
        app.push_notice("MCP connections could not be loaded");
        return;
    };
    app.set_footer("Connecting to MCP…", FooterTone::Working, Some(Duration::from_secs(10)));
    let sender = runtime.mcp_tx.clone();
    tokio::spawn(async move {
        let result = if add { mcp.add(&url).await } else { mcp.login(&url).await };
        let _ = sender.send(McpEvent::Connection(result)).await;
    });
}

async fn open_browser(url: &str) -> bool {
    #[cfg(target_os = "macos")]
    let (program, args) = ("open", vec![url]);
    #[cfg(target_os = "windows")]
    let (program, args) = ("rundll32", vec!["url.dll,FileProtocolHandler", url]);
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let (program, args) = ("xdg-open", vec![url]);
    tokio::process::Command::new(program).args(args)
        .stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null())
        .status().await.is_ok_and(|status| status.success())
}

/// Applies a thinking-effort choice (picker selection or `/effort <value>`):
/// updates the runtime/app state and restarts the provider with the new
/// effort stamped onto the saved connection.
async fn apply_thinking_effort(
    app: &mut App,
    runtime: &mut Runtime,
    effort: Option<ThinkingEffort>,
) -> Result<(), Box<dyn std::error::Error>> {
    runtime.thinking_effort = effort.clone();
    app.set_thinking_effort(effort.clone());
    if let Some(mut connection) = runtime.connection.clone() {
        connection.thinking_effort = effort.clone();
        switch_provider(app, runtime, connection, SwitchKind::Thinking).await?;
    }
    let label = effort
        .as_ref()
        .map_or("auto (provider default)", |effort| effort.as_str());
    app.push_notice(format!("thinking effort: {label}"));
    Ok(())
}

/// Begins a background supported-efforts fetch for the connected model
/// (if any) and spawns it; the response lands on the thinking channel and
/// rebuilds an open picker in place.
fn start_thinking_fetch(
    app: &mut App,
    runtime: &Runtime,
    thinking_tx: &mpsc::Sender<(u64, Connection, Result<Vec<ThinkingEffort>, String>)>,
) {
    let Some(connection) = runtime.connection.clone() else {
        return;
    };
    let request_id = app.begin_thinking_fetch();
    let tx = thinking_tx.clone();
    tokio::spawn(async move {
        let fetched = connection.fetch_supported_efforts().await;
        let _ = tx.send((request_id, connection, fetched)).await;
    });
}

async fn submit_command(
    text: String,
    app: &mut App,
    runtime: &mut Runtime,
    fetch_tx: &mpsc::Sender<(u64, Connection, Result<Vec<ModelInfo>, String>)>,
    thinking_tx: &mpsc::Sender<(u64, Connection, Result<Vec<ThinkingEffort>, String>)>,
    update_tx: &mpsc::Sender<UpdateEvent>,
) -> Result<bool, Box<dyn std::error::Error>> {
    let text = text.trim();
    if text.is_empty() {
        return Ok(false);
    }
    match text {
        "/quit" | "/q" | "/exit" => {
            let _ = runtime.agent.command_tx.send(UserCommand::Quit).await;
            return Ok(true);
        }
        "/help" => app.push_notice(HELP),
        "/about" => app.push_notice(format!(
            "Gonka Code CLI v{}\nWorkspace: {}\nProvider: {}\nModel: {}\nRepo map: {} tok",
            env!("CARGO_PKG_VERSION"),
            runtime.workspace.display(),
            app.provider,
            app.model,
            app.repo_map_tokens
        )),
        "/model" => {
            if let Some(connection) = runtime.connection.clone() {
                if let Some((models, _)) = connection.cached_models() {
                    app.open_model_list(connection, models);
                } else {
                    let request_id = app.start_model_fetch(connection.clone());
                    let tx = fetch_tx.clone();
                    tokio::spawn(async move {
                        let result = connection.fetch_model_infos().await;
                        let _ = tx.send((request_id, connection, result)).await;
                    });
                }
            } else {
                app.open_models();
            }
        }
        // Always reachable so a new provider (including a custom
        // OpenAI-compatible endpoint) can be connected while one is active.
        "/models" => app.open_models(),
        "/list-models"
        | "/models-list"
        | "/available-models"
        | "/models list"
        | "/gonka-models" => {
            if let Some(connection) = runtime.connection.clone() {
                let (models, source) = match connection.cached_models() {
                    Some((models, _)) => (models, "cached"),
                    None => {
                        app.set_footer(
                            "Fetching models from the connected provider…",
                            FooterTone::Working,
                            Some(Duration::from_secs(20)),
                        );
                        match connection.fetch_model_infos().await {
                            Ok(models) => {
                                let _ = connection.store_models_cache(&models);
                                (models, "live")
                            }
                            Err(error) => {
                                app.push_notice(format!("could not list models: {error}"));
                                app.set_footer(
                                    format!("Model list failed: {error}"),
                                    FooterTone::Error,
                                    Some(Duration::from_secs(12)),
                                );
                                return Ok(false);
                            }
                        }
                    }
                };
                if models.is_empty() {
                    app.push_notice(format!(
                        "{} returned no models",
                        connection.name
                    ));
                } else {
                    let lines: Vec<String> = models
                        .iter()
                        .map(|model| {
                            format!(
                                "- {}{}",
                                model.id,
                                if model.id == connection.model {
                                    " (current)"
                                } else {
                                    ""
                                }
                            )
                        })
                        .collect();
                    app.push_notice(format!(
                        "Models from {} ({source}):\n{}",
                        connection.name,
                        lines.join("\n")
                    ));
                }
            } else {
                app.push_notice(
                    "no provider connected; use /model to connect a Gonka broker",
                );
            }
        }
        "/subagents" | "/agents" => {
            let lines = app.subagent_lines();
            if lines.is_empty() {
                app.push_notice("no sub-agents in this session yet");
            } else {
                for line in lines {
                    app.push_notice(format!("agent {line}"));
                }
            }
        }
        command if command == "/wait" || command.starts_with("/wait ") => {
            let ids: Vec<String> = command
                .split_whitespace()
                .skip(1)
                .map(str::to_string)
                .collect();
            let running = app.running_background_subagents();
            let message = if ids.is_empty() {
                format!(
                    "Waiting for {running} background sub-agent{}…",
                    if running == 1 { "" } else { "s" }
                )
            } else {
                format!("Waiting for background sub-agents: {}…", ids.join(", "))
            };
            app.busy = true;
            app.set_footer(message, FooterTone::Working, None);
            runtime
                .agent
                .command_tx
                .send(UserCommand::WaitSubagents {
                    ids,
                    timeout_secs: None,
                })
                .await?;
        }
        "/mcp" | "/mcps" | "/mcp add" | "/mcps add" => {
            if let Some(mcp) = &runtime.config.mcp {
                app.open_mcp(mcp.rows(), text.ends_with(" add"));
            } else {
                app.push_notice("MCP connections could not be loaded");
            }
        }
        "/disconnect" | "/remove-provider" => disconnect_provider(app, runtime).await?,
        "/inspector" => app.open_inspector(),
        "/thinking" | "/effort" => {
            // Fetch the efforts the connected model itself advertises so
            // the picker can show every one of them — including names
            // outside our built-in list. The picker opens immediately on
            // the cached/built-in rows and is rebuilt in place when the
            // fetch lands; with no provider connected there is nothing to
            // fetch from.
            // A fresh on-disk cache (< TTL) is seeded and trusted as-is —
            // no spinner on every open. Stale or missing cache refetches in
            // the background; `r` in the picker forces a refetch any time.
            let fresh_cache = runtime.connection.as_ref().and_then(|connection| {
                connection.cached_supported_efforts().map(|(efforts, fetched_at)| {
                    (
                        connection.model.clone(),
                        efforts,
                        fetched_at,
                        unix_now_secs().saturating_sub(fetched_at)
                            < SUPPORTED_EFFORTS_CACHE_TTL_SECS,
                    )
                })
            });
            match fresh_cache {
                Some((model, efforts, fetched_at, true)) => {
                    app.seed_supported_efforts(model, efforts, Some(fetched_at));
                }
                _ => start_thinking_fetch(app, runtime, thinking_tx),
            }
            app.open_thinking();
        }
        "/update" => start_update(app, runtime, update_tx),
        "/sessions" => {
            let manager = SessionManager::for_workspace(&runtime.workspace);
            let mut entries = manager.summaries()?;
            entries.reverse();
            app.open_sessions(entries);
        }
        command if command.starts_with("/sessions ") => {
            let query = command.trim_start_matches("/sessions").trim();
            let manager = SessionManager::for_workspace(&runtime.workspace);
            let mut entries = manager.summaries()?;
            entries.reverse();
            app.open_sessions_with_query(
                entries,
                (!query.is_empty()).then(|| query.to_string()),
            );
        }
        "/skills" => {
            let registry = SkillRegistry::discover(&runtime.workspace);
            let total = registry.skills().len() + registry.injected().len();
            if total == 0 {
                app.push_notice(
                    "no workspace skills found; put SKILL.md under skills/, .claude/skills/ \
                     or .cursor/rules/, or an AGENTS.md in the workspace root",
                );
            } else {
                for skill in registry.injected() {
                    app.push_notice(format!(
                        "skill {} — {} (injected into the system prompt)",
                        skill.name, skill.description
                    ));
                }
                for skill in registry.skills() {
                    app.push_notice(format!("skill {} — {}", skill.name, skill.description));
                }
            }
        }
        "/new" => {
            new_session(app, runtime).await?;
        }
        "/compact" => {
            app.push_notice("[compact] summarizing the conversation...");
            app.busy = true;
            runtime.agent.command_tx.send(UserCommand::Compact).await?;
        }
        "/undo" => {
            runtime.agent.command_tx.send(UserCommand::Undo).await?;
        }
        "/plan" => {
            app.auto_approve_session = false;
            app.permission_mode = PermissionMode::Plan;
            runtime
                .agent
                .command_tx
                .send(UserCommand::SetPermissionMode(PermissionMode::Plan))
                .await?;
        }
        "/todos" => {
            runtime.agent.command_tx.send(UserCommand::ShowTodos).await?;
        }
        "/git" | "/diff" => {
            app.open_git(fetch_git_modal(&runtime.workspace));
        }
        "/checkpoints" => {
            let store = CheckpointStore::for_workspace(&runtime.workspace);
            app.open_checkpoints(store.list_snapshots());
        }
        // Direct form: `/effort xhigh`, `/thinking ultra` — any single-token
        // effort name works, including model-specific ones outside the
        // built-in list. Without an argument the picker opens (above).
        command
            if command.starts_with("/thinking ")
                || command.starts_with("/effort ") =>
        {
            let argument = command.split_whitespace().nth(1).unwrap_or_default();
            match ThinkingEffort::from_config(argument) {
                Ok(effort) => apply_thinking_effort(app, runtime, effort).await?,
                Err(error) => app.push_notice(format!(
                    "unsupported thinking effort '{argument}': {error}; open /thinking to see every effort the model advertises"
                )),
            }
        }
        other if other.starts_with('/') => {
            app.push_notice("unknown command; type /help");
        }
        prompt => {
            app.push_user(prompt.to_string());
            app.busy = true;
            runtime
                .agent
                .command_tx
                .send(UserCommand::Prompt(prompt.to_string()))
                .await?;
        }
    }
    Ok(false)
}

async fn new_session(
    app: &mut App,
    runtime: &mut Runtime,
) -> Result<(), Box<dyn std::error::Error>> {
    let notice = if runtime.sessions_enabled {
        "started a new session; it starts with your first message".to_string()
    } else {
        "started a new in-memory session".to_string()
    };
    app.reset_chat();
    let connection = runtime.connection.clone();
    restart_agent(app, runtime, connection, None, Vec::new(), true).await?;
    app.push_notice(notice);
    Ok(())
}

fn resolve_session_path(workspace: &PathBuf, path: &str) -> PathBuf {
    let path = path.trim();
    if let Some(rest) = path.strip_prefix("~/") {
        if let Ok(home) = env::var("HOME").or_else(|_| env::var("USERPROFILE")) {
            return PathBuf::from(home).join(rest);
        }
    }
    let path = PathBuf::from(path);
    if path.is_absolute() {
        path
    } else {
        workspace.join(path)
    }
}

fn reopen_sessions(app: &mut App, runtime: &Runtime) {
    let manager = SessionManager::for_workspace(&runtime.workspace);
    match manager.summaries() {
        Ok(mut entries) => {
            entries.reverse();
            app.open_sessions(entries);
        }
        Err(error) => app.push_notice(format!("could not list sessions: {error}")),
    }
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let first = chunk[0] as u32;
        let second = *chunk.get(1).unwrap_or(&0) as u32;
        let third = *chunk.get(2).unwrap_or(&0) as u32;
        let combined = (first << 16) | (second << 8) | third;
        out.push(TABLE[(combined >> 18) as usize & 63] as char);
        out.push(TABLE[(combined >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { TABLE[(combined >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[combined as usize & 63] as char } else { '=' });
    }
    out
}

/// OSC 52 clipboard escape: terminals forward the payload to the local
/// clipboard, including over SSH, with no extra crate.
fn osc52_sequence(text: &str) -> String {
    format!("\u{1b}]52;c;{}\u{7}", base64_encode(text.as_bytes()))
}

fn run_git(workspace: &PathBuf, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(workspace)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim_end().to_string())
}

/// Fetches everything the /git panel shows with plain git plumbing (argv
/// only, no shell), best-effort per section so one failure never empties
/// the whole panel.
fn fetch_git_modal(workspace: &PathBuf) -> GitModal {
    let Some(status) = run_git(workspace, &["status", "--porcelain=v1", "-b"]) else {
        return GitModal {
            branch: "not a git repository".to_string(),
            upstream: String::new(),
            changes: vec!["no git repository in this workspace".to_string()],
            diff_stat: Vec::new(),
            recent: Vec::new(),
            scroll: 0,
        };
    };
    let mut lines = status.lines();
    let header = lines.next().unwrap_or_default().strip_prefix("## ").unwrap_or_default();
    let changes: Vec<String> = lines.map(str::to_string).collect();
    let branch_part = header.split("...").next().unwrap_or_default().trim();
    let branch = if branch_part == "HEAD" || branch_part.is_empty() {
        match run_git(workspace, &["rev-parse", "--short", "HEAD"]) {
            Some(short) => format!("detached ({short})"),
            None => "detached".to_string(),
        }
    } else {
        branch_part.to_string()
    };
    let diff_stat = run_git(workspace, &["diff", "--stat", "HEAD"])
        .or_else(|| run_git(workspace, &["diff", "--stat"]))
        .map(|text| text.lines().filter(|line| !line.trim().is_empty()).map(str::to_string).collect())
        .unwrap_or_default();
    let recent = run_git(workspace, &["log", "--oneline", "-5"])
        .map(|text| text.lines().map(str::to_string).collect())
        .unwrap_or_default();
    GitModal {
        branch,
        upstream: header.to_string(),
        changes,
        diff_stat,
        recent,
        scroll: 0,
    }
}

async fn resume_session(
    app: &mut App,
    runtime: &mut Runtime,
    id: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let manager = SessionManager::for_workspace(&runtime.workspace);
    let session = manager
        .list()?
        .into_iter()
        .find(|session| session.id() == id)
        .ok_or_else(|| format!("session not found: {id}"))?;
    let history = session.messages()?;
    let notice = format!(
        "resumed session {} ({} messages)",
        session.id(),
        history.len()
    );
    app.reset_chat();
    let connection = runtime.connection.clone();
    restart_agent(app, runtime, connection, Some(session), history, true).await?;
    app.push_notice(notice);
    Ok(())
}

/// How a provider switch interacts with the visible chat.
enum SwitchKind {
    /// Provider/model change: rebuild the chat from the transcript.
    FullReset,
    /// Thinking-effort change: keep the visible conversation and cost.
    Thinking,
}

async fn switch_provider(
    app: &mut App,
    runtime: &mut Runtime,
    connection: Connection,
    kind: SwitchKind,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut connection = connection;
    let preserve_chat = matches!(kind, SwitchKind::Thinking);
    if preserve_chat {
        // A /thinking change: the just-selected effort is authoritative.
        connection.thinking_effort = runtime.thinking_effort.clone();
    }
    // On a plain connect, honor the effort carried by the connection the
    // user picked — the per-profile value, a catalogue entry's value, or
    // an `e`-cycle in the model list — instead of overwriting it with
    // whatever effort the previously connected provider happened to use.
    // (New ApiKey connections are stamped with the currently selected
    // effort in the TUI, so a pre-connect /thinking choice still applies.)
    if let Err(error) = connection.provider() {
        app.push_notice(format!("provider connection failed: {error}"));
        return Ok(());
    }
    runtime.thinking_effort = connection.thinking_effort.clone();
    app.set_thinking_effort(connection.thinking_effort.clone());
    let history = if preserve_chat {
        match runtime.session.as_ref() {
            Some(session) => session.messages()?,
            // Without a transcript, rebuild from what is on screen so the
            // restarted agent keeps the conversation in context.
            None => app.visible_history(),
        }
    } else {
        runtime
            .session
            .as_ref()
            .map(|session| session.messages())
            .transpose()?
            // Without a transcript, keep the visible conversation in the new
            // agent's context instead of silently wiping it.
            .unwrap_or_else(|| app.visible_history())
    };
    if preserve_chat {
        app.finalize_streaming();
    } else {
        app.reset_chat();
    }
    let session = runtime.session.clone();
    let saved = connection.clone();
    restart_agent(app, runtime, Some(connection), session, history, !matches!(kind, SwitchKind::Thinking)).await?;
    if preserve_chat {
        // Thinking effort lives in the saved connection; persist it even when
        // the visible chat and footer stay untouched.
        if let Err(error) = saved.save_global() {
            app.set_footer(
                format!("thinking effort changed, but could not be saved: {error}"),
                FooterTone::Error,
                Some(Duration::from_secs(12)),
            );
        }
        return Ok(());
    }
    if let Err(error) = saved.save_global() {
        app.set_footer(
            format!("provider connected, but could not be saved: {error}"),
            FooterTone::Error,
            Some(Duration::from_secs(12)),
        );
    } else {
        app.set_footer(
            format!("Provider saved · {} · {}", app.provider, app.model),
            FooterTone::Success,
            Some(Duration::from_secs(5)),
        );
    }
    app.push_notice("provider/model connected");
    Ok(())
}

async fn disconnect_provider(
    app: &mut App,
    runtime: &mut Runtime,
) -> Result<(), Box<dyn std::error::Error>> {
    let removed = Connection::remove_saved(&runtime.workspace);
    let history = match runtime.session.as_ref() {
        Some(session) => session.messages()?,
        None => app.visible_history(),
    };
    let session = runtime.session.clone();
    app.reset_chat();
    restart_agent(app, runtime, None, session, history, true).await?;
    app.open_welcome();
    match removed {
        Ok(true) => {
            app.push_notice("provider removed; choose a broker to connect again");
            app.set_footer(
                "Provider removed",
                FooterTone::Success,
                Some(Duration::from_secs(5)),
            );
        }
        Ok(false) => {
            app.push_notice("provider disconnected; choose a broker to connect");
            app.set_footer(
                "Provider disconnected",
                FooterTone::Success,
                Some(Duration::from_secs(5)),
            );
        }
        Err(error) => {
            app.set_footer(
                format!("provider disconnected, but the saved file could not be removed: {error}"),
                FooterTone::Error,
                Some(Duration::from_secs(12)),
            );
        }
    }
    Ok(())
}

async fn restart_agent(
    app: &mut App,
    runtime: &mut Runtime,
    connection: Option<Connection>,
    session: Option<Session>,
    history: Vec<ChatMessage>,
    restore_chat: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let provider: Arc<dyn LlmProvider> = match &connection {
        Some(connection) => connection.provider()?,
        None => Arc::new(UnconfiguredProvider::new()),
    };
    let provider_name = connection
        .as_ref()
        .map(|connection| connection.name.clone())
        .unwrap_or_else(|| provider.name().to_string());
    let provider_model = provider.model().to_string();
    let session_id = session.as_ref().map(|session| session.id().to_string());
    let history_for_agent = history.clone();

    let _ = runtime.agent.command_tx.send(UserCommand::Quit).await;
    runtime.agent.task.abort();
    // A respawn (new session, resume, provider/model switch) must keep the
    // permission mode the user currently sees in the UI.
    runtime.config.mode = app.permission_mode;
    // A model switch changes the window the context percentage is measured
    // against, so both the agent and the footer follow the new model.
    runtime.config.context_window = env_usize(
        "GONKA_CONTEXT_WINDOW",
        context_window_for_model(&provider_model),
    )?;
    app.context_window = runtime.config.context_window;
    let lazy_session = if runtime.sessions_enabled && session.is_none() {
        Some(SessionManager::for_workspace(&runtime.workspace))
    } else {
        None
    };
    let catalog: Option<Arc<dyn ModelCatalog>> = connection
        .as_ref()
        .map(|connection| Arc::new(ConnectionCatalog::new(connection.clone())) as Arc<dyn ModelCatalog>);
    runtime.agent = spawn_agent(
        &runtime.config,
        provider,
        catalog,
        session.clone(),
        lazy_session,
        history_for_agent,
    )?;
    runtime.session = session;
    runtime.connection = connection;
    app.set_provider(provider_name, provider_model, session_id);
    // Seed the new model's cached efforts after set_provider (which clears
    // the previous model's cache on a model change).
    if let Some(connection) = &runtime.connection {
        if let Some((efforts, fetched_at)) = connection.cached_supported_efforts() {
            app.seed_supported_efforts(connection.model.clone(), efforts, Some(fetched_at));
        }
    }
    app.set_session_title(
        runtime
            .session
            .as_ref()
            .and_then(|session| session.title().ok().flatten()),
    );
    if restore_chat {
        app.restore_history(&history);
    }
    Ok(())
}

fn spawn_agent(
    config: &AgentConfig,
    provider: Arc<dyn LlmProvider>,
    catalog: Option<Arc<dyn ModelCatalog>>,
    session: Option<Session>,
    lazy_session: Option<SessionManager>,
    history: Vec<ChatMessage>,
) -> Result<AgentHandle, AgentError> {
    let mut agent = Agent::new(provider, config.clone())?;
    if let Some(catalog) = catalog {
        agent = agent.with_model_catalog(catalog);
    }
    let (command_tx, command_rx) = mpsc::channel::<UserCommand>(32);
    let (event_tx, event_rx) = mpsc::channel::<AgentEvent>(256);
    let task = tokio::spawn(async move {
        let result = if let Some(manager) = lazy_session {
            agent
                .run_with_lazy_session(command_rx, event_tx, manager, history)
                .await
        } else {
            agent
                .run_with_session(command_rx, event_tx, session, history)
                .await
        };
        if let Err(error) = result {
            eprintln!("[agent stopped] {error}");
        }
    });
    Ok(AgentHandle {
        command_tx,
        event_rx,
        task,
    })
}

fn start_update(app: &mut App, runtime: &mut Runtime, update_tx: &mpsc::Sender<UpdateEvent>) {
    if runtime.update_running {
        app.set_footer(
            "An update is already running",
            FooterTone::Info,
            Some(Duration::from_secs(3)),
        );
        return;
    }
    runtime.update_running = true;
    app.set_footer("Checking npm for updates", FooterTone::Working, None);
    let tx = update_tx.clone();
    tokio::spawn(async move {
        let _ = tx
            .send(UpdateEvent::Status(
                FooterTone::Working,
                "Checking npm for updates".to_string(),
            ))
            .await;
        let result = async {
            let info = update::check().await?;
            if !info.available() {
                return Ok::<_, String>(format!("Gonka Code {} is up to date", info.current));
            }
            let _ = tx
                .send(UpdateEvent::Status(
                    FooterTone::Working,
                    format!("Downloading Gonka Code {} from npm", info.latest),
                ))
                .await;
            let root = update::install(&info.latest).await?;
            update::schedule_apply(&root)?;
            Ok(format!(
                "Gonka Code {} ready · restart to apply the update",
                info.latest
            ))
        }
        .await;
        let _ = tx.send(UpdateEvent::Finished(result)).await;
    });
}

async fn upgrade_from_cli() -> Result<(), Box<dyn std::error::Error>> {
    println!("Checking npm for the latest Gonka Code release...");
    let info = update::check().await?;
    if !info.available() {
        println!("Gonka Code {} is up to date.", info.current);
        return Ok(());
    }
    println!("Downloading Gonka Code {} from npm...", info.latest);
    let root = update::install(&info.latest).await?;
    update::schedule_apply(&root)?;
    println!(
        "Gonka Code {} is ready; the update will be applied as this process exits.",
        info.latest
    );
    Ok(())
}

fn parse_args() -> Result<Options, String> {
    let mut options = Options {
        mode: PermissionMode::Ask,
        auto_approve: false,
        resume: false,
        session: true,
        upgrade: false,
        model: None,
        workspace: None,
        session_id: None,
        no_update: false,
        no_mcp: false,
    };
    let arguments: Vec<String> = env::args().skip(1).collect();
    let mut index = 0;
    while index < arguments.len() {
        match arguments[index].as_str() {
            "--yes" | "-y" => {
                options.mode = PermissionMode::Yolo;
                options.auto_approve = true;
            }
            "--mode" => {
                index += 1;
                let value = arguments.get(index).ok_or("--mode needs a value")?;
                options.mode = PermissionMode::parse(value)?;
                // The last flag wins: `--yes --mode ask` must not keep the
                // session-wide auto-approval that `--yes` enabled.
                options.auto_approve = false;
            }
            "--resume" | "--continue" | "-c" => options.resume = true,
            "--session" => {
                index += 1;
                let value = arguments.get(index).ok_or("--session needs an id")?;
                options.session_id = Some(value.to_string());
            }
            "--model" => {
                index += 1;
                let value = arguments.get(index).ok_or("--model needs a value")?;
                if value.trim().is_empty() {
                    return Err("--model needs a non-empty value".into());
                }
                options.model = Some(value.trim().to_string());
            }
            "--workspace" | "-C" => {
                index += 1;
                let value = arguments.get(index).ok_or("--workspace needs a directory")?;
                options.workspace = Some(PathBuf::from(value));
            }
            "--no-session" => options.session = false,
            "--no-update" => options.no_update = true,
            "--no-mcp" => options.no_mcp = true,
            "--upgrade" => options.upgrade = true,
            "--version" | "-V" => {
                println!("Gonka Code {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        index += 1;
    }
    if options.session_id.is_some() && !options.session {
        return Err("--session cannot be combined with --no-session".into());
    }
    Ok(options)
}

fn print_help() {
    println!(
        "Gonka Code TUI\n\
         \n\
         usage: gonka [--mode ask|plan|accept-edits|auto|yolo] [--yes] [--resume|--continue]\n\
                      [--session ID] [--model NAME] [--workspace DIR] [--no-session]\n\
                      [--no-update] [--no-mcp] [--upgrade] [--version]\n\
         \n\
         --upgrade     install the latest release, then exit\n\
         --version     print the version and exit (-V)\n\
         --mode        permission mode: ask (default), plan (read-only), accept-edits (edits run\n\
                       unasked, commands are approved), auto (approver agent,\n\
                       falls back to ask), yolo (everything unasked)\n\
         --yes         shorthand for --mode yolo\n\
         --resume      load the newest session transcript for this workspace (--continue, -c)\n\
         --session     resume a specific saved session id\n\
         --model       override the connected model for this run only\n\
         --workspace   use DIR as the working directory instead of the current one (-C)\n\
         --no-session  disable transcript recording\n\
         --no-update   skip the automatic startup update check\n\
         --no-mcp      do not load MCP connections for this run\n\
         \n\
         Without a connected provider Gonka Code starts idle; use /model inside\n\
         the TUI to connect a Gonka Network broker, Claude, ChatGPT, Gemini or a\n\
         local OpenAI-compatible endpoint. The choice is saved in the global\n\
         data directory and restored on the next launch.\n\
         \n\
         env: GONKA_PROVIDER=openai|anthropic|gemini|gonka\n\
              GONKA_BROKER_URL / GONKA_BROKER_API_KEY / GONKA_MODEL\n\
              OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY\n\
              OPENAI_BASE_URL / ANTHROPIC_BASE_URL / GEMINI_BASE_URL\n\
              OPENAI_MODEL / ANTHROPIC_MODEL / GEMINI_MODEL\n\
              GONKA_INPUT_PRICE / GONKA_OUTPUT_PRICE (USD per 1M tokens)\n\
              GONKA_CACHE_READ_PRICE / GONKA_CACHE_WRITE_PRICE\n\
              GONKA_CONTEXT_WINDOW (tokens, drives the ctx gauge)\n\
              GONKA_PRUNE_AFTER_TURNS, GONKA_PRUNE_MIN_CHARS\n\
              GONKA_REPO_MAP_TOKENS (0 disables the repo map)\n\
              GONKA_THINKING_EFFORT=auto|low|medium|high|xhigh|max|<any effort the model advertises>\n\
         \n\
         commands: /about, /new, /sessions [query], /compact, /undo, /plan, /todos, /help, /model, /models, /mcp, /mcps, /disconnect, /update, /thinking, /effort, /inspector, /quit, /q, /exit\n\
         sessions: Enter resume, / search, r rename, d delete, e export, i import\n\
         approvals: y/e allow, n/h deny, a auto; double Esc stops the model\n\
         tmux: PgUp/PgDn scroll; prefix+PgUp enters tmux copy mode"
    );
}

fn env_u64(name: &str, default: u64) -> Result<u64, String> {
    let Some(value) = env::var(name).ok() else {
        return Ok(default);
    };
    value
        .trim()
        .parse()
        .map_err(|_| format!("{name} must be a non-negative integer"))
}

fn env_usize(name: &str, default: usize) -> Result<usize, String> {
    let Some(value) = env::var(name).ok() else {
        return Ok(default);
    };
    value
        .trim()
        .parse()
        .map_err(|_| format!("{name} must be a non-negative integer"))
}

fn env_f64(name: &str, default: f64) -> Result<f64, String> {
    let Some(value) = env::var(name).ok() else {
        return Ok(default);
    };
    value
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("{name} must be a number"))
        .and_then(|value| {
            if value.is_finite() && value >= 0.0 {
                Ok(value)
            } else {
                Err(format!("{name} must be a finite non-negative number"))
            }
        })
}
