use std::{
    env,
    io::{self, BufRead, Write},
    path::PathBuf,
    sync::Arc,
};

use gonka_core::{
    context_window_for_model, Agent, AgentConfig, AgentEvent, LlmProvider, PermissionMode,
    Pricing, SessionManager, UserCommand, DEFAULT_LLM_RETRIES, DEFAULT_MAX_STEPS,
    DEFAULT_RETRY_DELAY_MS,
};
use serde_json::Value;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
struct Options {
    mode: PermissionMode,
    resume: bool,
    session: bool,
    model: Option<String>,
    workspace: Option<PathBuf>,
    session_id: Option<String>,
}

#[tokio::main]
async fn main() {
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
    let provider: Arc<dyn LlmProvider> =
        gonka_core::providers::from_env_with_model(options.model.as_deref())?;

    let mut config = AgentConfig::new(&workspace);
    config.mode = options.mode;
    config.max_steps = env_usize("GONKA_MAX_STEPS", DEFAULT_MAX_STEPS)?.max(1);
    config.llm_retries = env_usize("GONKA_LLM_RETRIES", DEFAULT_LLM_RETRIES)?;
    config.retry_delay_ms = env_u64("GONKA_RETRY_DELAY_MS", DEFAULT_RETRY_DELAY_MS)?;
    config.prune_after_turns = env_usize(
        "GONKA_PRUNE_AFTER_TURNS",
        config.prune_after_turns,
    )?
    .max(1);
    config.prune_min_chars =
        env_usize("GONKA_PRUNE_MIN_CHARS", config.prune_min_chars)?;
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

    let (session, lazy_session, history) = if options.session {
        let manager = SessionManager::for_workspace(&workspace);
        if let Some(id) = options.session_id.as_deref() {
            let session = manager
                .list()?
                .into_iter()
                .find(|session| session.id() == id)
                .ok_or_else(|| format!("session not found: {id}"))?;
            let messages = session.messages()?;
            println!(
                "resumed session {} ({} messages) <- {}",
                session.id(),
                messages.len(),
                session.path().display()
            );
            (Some(session), None, messages)
        } else if options.resume {
            match manager.latest_with_messages()? {
                Some((session, messages)) => {
                    println!(
                        "resumed session {} ({} messages) <- {}",
                        session.id(),
                        messages.len(),
                        session.path().display()
                    );
                    (Some(session), None, messages)
                }
                None => {
                    println!("no previous session; a new one starts with your first message");
                    (None, Some(manager), Vec::new())
                }
            }
        } else {
            (None, Some(manager), Vec::new())
        }
    } else {
        if options.resume {
            eprintln!("warning: --resume ignored because sessions are disabled");
        }
        (None, None, Vec::new())
    };

    println!(
        "Gonka Code | provider={} model={} | workspace={}",
        provider.name(),
        provider.model(),
        workspace.display()
    );
    println!(
        "token engines: prune after {} turns | repo map budget {} tokens",
        config.prune_after_turns, config.repo_map_tokens
    );
    println!("type /help for commands; approval: y = allow, n = deny");

    let agent = Agent::new(provider, config)?
        .with_model_catalog(Arc::new(gonka_core::EnvModelCatalog));
    let (command_tx, command_rx) = mpsc::channel::<UserCommand>(32);
    let (event_tx, mut event_rx) = mpsc::channel::<AgentEvent>(256);
    let agent_task = tokio::spawn(async move {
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

    let (line_tx, mut line_rx) = mpsc::channel::<String>(8);
    tokio::task::spawn_blocking(move || {
        let stdin = io::stdin();
        let mut input = stdin.lock();
        loop {
            let mut line = String::new();
            match input.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if line_tx.blocking_send(line).is_err() {
                        break;
                    }
                }
            }
        }
    });

    print!("> ");
    io::stdout().flush()?;

    let mut pending_approval: Option<String> = None;
    let mut pending_question: Option<String> = None;
    let mut streamed = false;
    let mut input_closed = false;
    let mut turn_active = false;
    // Lines read while a turn is running are buffered here so the next
    // approval/question can consume them in order. Sending them straight to
    // the agent turns a piped `task\ny\n` into a second prompt instead of an
    // approval, and the approval then waits forever (or until EOF).
    let mut inbox: std::collections::VecDeque<String> = std::collections::VecDeque::new();

    loop {
        // Answer a pending question from buffered input.
        if let Some(id) = pending_question.clone() {
            if let Some(line) = inbox.pop_front() {
                let answer = line.trim();
                if answer.is_empty() {
                    print!("answer (number or text): ");
                    io::stdout().flush()?;
                    continue;
                }
                pending_question = None;
                if command_tx
                    .send(UserCommand::Answer {
                        id,
                        text: answer.to_string(),
                    })
                    .await
                    .is_err()
                {
                    break;
                }
                continue;
            }
        // Answer a pending approval from buffered input.
        } else if let Some(id) = pending_approval.clone() {
            if let Some(line) = inbox.pop_front() {
                let line = line.trim();
                if line.is_empty() {
                    print!("allow? [y/N] ");
                    io::stdout().flush()?;
                    continue;
                }
                match parse_approval_answer(line) {
                    Some((allowed, reason)) => {
                        pending_approval = None;
                        if command_tx
                            .send(UserCommand::Approve {
                                id,
                                allowed,
                                reason,
                            })
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    None => {
                        println!("answer y (allow), n (deny) or n <reason>");
                        print!("allow? [y/N] ");
                        io::stdout().flush()?;
                    }
                }
                continue;
            }
        // Process buffered input once the agent is idle.
        } else if !turn_active {
            if let Some(line) = inbox.pop_front() {
                let line = line.trim().to_string();
                if line.is_empty() {
                    print!("> ");
                    io::stdout().flush()?;
                    continue;
                }
                if matches!(line.as_str(), "/quit" | "/exit" | "/q") {
                    let _ = command_tx.send(UserCommand::Quit).await;
                    break;
                }
                match line.as_str() {
                    "/help" => print_help(),
                    "/compact" => {
                        if command_tx.send(UserCommand::Compact).await.is_err() {
                            break;
                        }
                        turn_active = true;
                        println!("[compact] summarizing the conversation...");
                    }
                    "/undo" => {
                        if command_tx.send(UserCommand::Undo).await.is_err() {
                            break;
                        }
                        println!("[undo] restoring the last file edit...");
                    }
                    "/plan" => {
                        if command_tx
                            .send(UserCommand::SetPermissionMode(PermissionMode::Plan))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    "/todos" => {
                        if command_tx.send(UserCommand::ShowTodos).await.is_err() {
                            break;
                        }
                    }
                    "/wait" => {
                        if command_tx
                            .send(UserCommand::WaitSubagents {
                                ids: Vec::new(),
                                timeout_secs: None,
                            })
                            .await
                            .is_err()
                        {
                            break;
                        }
                        turn_active = true;
                        println!("[wait] waiting for background sub-agents...");
                    }
                    "/models" | "/list-models" => {
                        match gonka_core::ModelCatalog::fetch_models(&gonka_core::EnvModelCatalog).await {
                            Ok(models) => {
                                println!("[models] {} available:", models.len());
                                for model in models {
                                    println!("  {model}");
                                }
                            }
                            Err(error) => println!("[models] could not list models: {error}"),
                        }
                        print!("> ");
                        io::stdout().flush()?;
                    }
                    other if other.starts_with('/') => {
                        println!("unknown command; type /help");
                        print!("> ");
                        io::stdout().flush()?;
                    }
                    prompt => {
                        if command_tx
                            .send(UserCommand::Prompt(prompt.to_string()))
                            .await
                            .is_err()
                        {
                            break;
                        }
                        turn_active = true;
                    }
                }
                continue;
            }
        }

        // No more input can arrive: stop when the agent is idle, or cancel a
        // pending approval/question that can never be answered. A running
        // turn is allowed to finish first so piped `task\n` still produces a
        // reply instead of being cancelled at EOF.
        if input_closed
            && inbox.is_empty()
            && (!turn_active || pending_approval.is_some() || pending_question.is_some())
        {
            let _ = command_tx.send(UserCommand::Quit).await;
            break;
        }

        tokio::select! {
            line = line_rx.recv(), if !input_closed => {
                match line {
                    Some(line) => inbox.push_back(line),
                    None => input_closed = true,
                }
            }
            event = event_rx.recv() => {
                let Some(event) = event else {
                    eprintln!("\n[agent channel closed]");
                    break;
                };
                match event {
                    AgentEvent::TokenStream(text) => {
                        print!("{text}");
                        io::stdout().flush()?;
                        streamed = true;
                    }
                    AgentEvent::Thinking(text) => {
                        print!("[thinking] {text}");
                        io::stdout().flush()?;
                        streamed = true;
                    }
                    AgentEvent::ToolOutput { chunk, .. } => {
                        print!("{chunk}");
                        io::stdout().flush()?;
                    }
                    AgentEvent::ToolCall { name, arguments, .. } => {
                        end_stream(&mut streamed);
                        println!("[tool] {name} {}", compact_json(&arguments));
                    }
                    AgentEvent::ToolResult { name, output, is_error, .. } => {
                        end_stream(&mut streamed);
                        let label = if is_error { "[tool error]" } else { "[tool result]" };
                        println!("{label} {name}: {}", terminal_text(&output, 4_000));
                    }
                    AgentEvent::CostUpdate(cost) => {
                        end_stream(&mut streamed);
                        println!(
                            "[tokens] {} in ({} cache read / {} cache write) / {} out | ${:.6} req, ${:.6} session",
                            cost.input_tokens,
                            cost.cache_read_input_tokens,
                            cost.cache_creation_input_tokens,
                            cost.output_tokens,
                            cost.request_usd,
                            cost.session_usd
                        );
                    }
                    AgentEvent::ApprovalRequired {
                        id,
                        tool,
                        arguments,
                        diff,
                    } => {
                        end_stream(&mut streamed);
                        println!("[approval] {tool} {}", compact_json(&arguments));
                        if let Some(diff) = diff {
                            println!("{diff}");
                        }
                        print!("allow? [y/N] ");
                        io::stdout().flush()?;
                        pending_approval = Some(id);
                    }
                    AgentEvent::QuestionRequired { id, question, options } => {
                        end_stream(&mut streamed);
                        println!("[question] {question}");
                        for (index, option) in options.iter().enumerate() {
                            println!("  {}. {option}", index + 1);
                        }
                        print!("answer (number or text): ");
                        io::stdout().flush()?;
                        pending_question = Some(id);
                    }
                    AgentEvent::SubagentStarted { .. }
                    | AgentEvent::SubagentFinished { .. } => {}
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
                        end_stream(&mut streamed);
                        if status == gonka_core::SubagentStatus::Running {
                            println!(
                                "[sub-agent] {name} ({id}, model {model}{}{}) started: {task}",
                                if background { ", background" } else { "" },
                                if readonly { ", read-only" } else { "" }
                            );
                        } else {
                            println!(
                                "[sub-agent] {name} ({id}, model {model}) {}: {}",
                                status.label(),
                                terminal_text(summary.as_deref().unwrap_or(""), 2_000)
                            );
                        }
                    }
                    AgentEvent::Compacted { summary, removed } => {
                        end_stream(&mut streamed);
                        if removed == 0 {
                            println!("[compact] nothing to compact");
                        } else {
                            println!(
                                "[compact] replaced {removed} messages; summary:\n{}",
                                terminal_text(&summary, 2_000)
                            );
                        }
                    }
                    AgentEvent::AutoCompacting { percent } => {
                        end_stream(&mut streamed);
                        println!("[compact] context compaction at {percent}%");
                    }
                    AgentEvent::AutoCompacted { removed } => {
                        end_stream(&mut streamed);
                        println!("[compact] auto compaction replaced {removed} messages");
                    }
                    AgentEvent::Undone { paths } => {
                        end_stream(&mut streamed);
                        println!("[undo] {}", paths.join(", "));
                    }
                    AgentEvent::PermissionModeChanged { mode } => {
                        end_stream(&mut streamed);
                        println!("[mode] {}", mode.label());
                    }
                    AgentEvent::TodosUpdated { lines } => {
                        end_stream(&mut streamed);
                        if lines.is_empty() {
                            println!("[todos] todo list is empty");
                        } else {
                            println!("[todos]");
                            for line in &lines {
                                println!("  {line}");
                            }
                        }
                    }
                    AgentEvent::SessionStarted { id } => {
                        end_stream(&mut streamed);
                        println!("[session] started {id}");
                    }
                    AgentEvent::SessionTitled { title } => {
                        end_stream(&mut streamed);
                        println!("[session] {title}");
                    }
                    AgentEvent::Notice(message) => {
                        end_stream(&mut streamed);
                        println!("[notice] {message}");
                    }
                    AgentEvent::Error(message) => {
                        end_stream(&mut streamed);
                        eprintln!("[error] {message}");
                    }
                    AgentEvent::TurnDone => {
                        end_stream(&mut streamed);
                        turn_active = false;
                        if !input_closed && inbox.is_empty() {
                            print!("> ");
                            io::stdout().flush()?;
                        }
                    }
                }
            }
        }
    }

    drop(command_tx);
    agent_task.abort();
    let _ = agent_task.await;
    println!();
    Ok(())
}

fn parse_args() -> Result<Options, String> {
    let mut options = Options {
        mode: PermissionMode::Ask,
        resume: false,
        session: true,
        model: None,
        workspace: None,
        session_id: None,
    };
    let arguments: Vec<String> = env::args().skip(1).collect();
    let mut index = 0;
    while index < arguments.len() {
        match arguments[index].as_str() {
            "--yes" | "-y" => options.mode = PermissionMode::Yolo,
            "--mode" => {
                index += 1;
                let value = arguments.get(index).ok_or("--mode needs a value")?;
                options.mode = PermissionMode::parse(value)?;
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

/// Parses a piped approval line. Returns (allowed, optional denial reason).
fn parse_approval_answer(line: &str) -> Option<(bool, Option<String>)> {
    let answer = line.trim().to_ascii_lowercase();
    let reason = answer
        .strip_prefix("n ")
        .or_else(|| answer.strip_prefix("no "))
        .map(str::trim)
        .filter(|reason| !reason.is_empty())
        .map(str::to_string);
    let allowed = match answer.as_str() {
        "y" | "yes" | "e" | "evet" => true,
        "n" | "no" | "h" | "hayir" | "hayır" => false,
        _ if reason.is_some() => false,
        _ => return None,
    };
    Some((allowed, reason))
}

fn print_help() {
    println!(
        "Gonka Code stdin/stdout CLI\n\
         \n\
         usage: gonka-cli [--mode ask|plan|accept-edits|auto|yolo] [--yes]\n\
                          [--resume|--continue] [--session ID] [--model NAME]\n\
                          [--workspace DIR] [--no-session] [--version]\n\
         \n\
         --mode        permission mode: ask (default), plan (read-only; the model\n\
                       records a plan with the todo tool and makes no edits),\n\
                       accept-edits (edits run unasked, commands are approved),\n\
                       auto (approver agent, falls back to ask), yolo (everything unasked)\n\
         --yes         shorthand for --mode yolo\n\
         --resume      load the newest session transcript for this workspace (--continue, -c)\n\
         --session     resume a specific saved session id\n\
         --model       override the provider model for this run only\n\
         --workspace   use DIR as the working directory instead of the current one (-C)\n\
         --no-session  disable transcript recording\n\
         --version     print the version and exit (-V)\n\
         \n\
         env: GONKA_PROVIDER=gonka-code|openai|anthropic|gemini\n\
              OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL, OPENAI_MAX_TOKENS,\n\
              OPENAI_PROMPT_CACHE_KEY\n\
              ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL, ANTHROPIC_MODEL, ANTHROPIC_MAX_TOKENS\n\
              GEMINI_API_KEY (or GOOGLE_API_KEY), GEMINI_MODEL, GEMINI_MAX_TOKENS\n\
              GONKA_INPUT_PRICE / GONKA_OUTPUT_PRICE (USD per 1M tokens)\n\
              GONKA_CACHE_READ_PRICE / GONKA_CACHE_WRITE_PRICE\n\
              GONKA_PRUNE_AFTER_TURNS, GONKA_PRUNE_MIN_CHARS\n\
              GONKA_REPO_MAP_TOKENS (0 disables the repo map)\n\
              GONKA_THINKING_EFFORT=auto|low|medium|high|xhigh|max|<any effort the model advertises>\n\
         \n\
         commands: /help, /compact, /undo, /plan, /todos, /models, /wait, /quit, /q, /exit; approvals: y = allow, n = deny"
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

fn compact_json(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "<invalid json>".into())
}

fn terminal_text(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut output: String = text.chars().take(max_chars).collect();
    output.push_str("\n[terminal output truncated]");
    output
}

fn end_stream(streamed: &mut bool) {
    if *streamed {
        println!();
        *streamed = false;
    }
}
