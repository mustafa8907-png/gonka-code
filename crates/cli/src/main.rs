use std::{
    env,
    io::{self, BufRead, Write},
    sync::Arc,
};

use gonka_core::{
    Agent, AgentConfig, AgentEvent, LlmProvider, PermissionMode, Pricing, SessionManager,
    UserCommand, DEFAULT_LLM_RETRIES, DEFAULT_MAX_STEPS, DEFAULT_RETRY_DELAY_MS,
};
use serde_json::Value;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy)]
struct Options {
    mode: PermissionMode,
    resume: bool,
    session: bool,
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
            return Ok(());
        }
    };

    let workspace = env::current_dir()?;
    let provider: Arc<dyn LlmProvider> = gonka_core::providers::from_env()?;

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
    let input_price = env_f64("GONKA_INPUT_PRICE", 0.0)?;
    let output_price = env_f64("GONKA_OUTPUT_PRICE", 0.0)?;
    config.pricing = Pricing {
        input_per_million: input_price,
        output_per_million: output_price,
        cache_read_per_million: env_f64("GONKA_CACHE_READ_PRICE", input_price * 0.1)?,
        cache_write_per_million: env_f64("GONKA_CACHE_WRITE_PRICE", input_price * 1.25)?,
    };

    let (session, history) = if options.session {
        let manager = SessionManager::for_workspace(&workspace);
        if options.resume {
            match manager.latest_with_messages()? {
                Some((session, messages)) => {
                    println!(
                        "resumed session {} ({} messages) <- {}",
                        session.id(),
                        messages.len(),
                        session.path().display()
                    );
                    (Some(session), messages)
                }
                None => {
                    let session = manager.create();
                    println!(
                        "no previous session; started {} <- {}",
                        session.id(),
                        session.path().display()
                    );
                    (Some(session), Vec::new())
                }
            }
        } else {
            let session = manager.create();
            println!(
                "session {} <- {}",
                session.id(),
                session.path().display()
            );
            (Some(session), Vec::new())
        }
    } else {
        if options.resume {
            eprintln!("warning: --resume ignored because sessions are disabled");
        }
        (None, Vec::new())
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

    let agent = Agent::new(provider, config)?;
    let (command_tx, command_rx) = mpsc::channel::<UserCommand>(32);
    let (event_tx, mut event_rx) = mpsc::channel::<AgentEvent>(256);
    let agent_task = tokio::spawn(async move {
        if let Err(error) = agent
            .run_with_session(command_rx, event_tx, session, history)
            .await
        {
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

    loop {
        tokio::select! {
            line = line_rx.recv(), if !input_closed => {
                let Some(line) = line else {
                    if command_tx.send(UserCommand::Quit).await.is_err() {
                        break;
                    }
                    input_closed = true;
                    continue;
                };
                let line = line.trim();
                if line.is_empty() {
                    if pending_approval.is_none() && pending_question.is_none() {
                        print!("> ");
                        io::stdout().flush()?;
                    }
                    continue;
                }

                if let Some(id) = pending_question.take() {
                    if command_tx
                        .send(UserCommand::Answer {
                            id,
                            text: line.to_string(),
                        })
                        .await
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }

                if matches!(line, "/quit" | "/exit") {
                    if command_tx.send(UserCommand::Quit).await.is_err() {
                        break;
                    }
                    input_closed = true;
                    continue;
                }

                if let Some(id) = pending_approval.take() {
                    let answer = line.to_ascii_lowercase();
                    let reason = answer
                        .strip_prefix("n ")
                        .or_else(|| answer.strip_prefix("no "))
                        .map(str::trim)
                        .filter(|reason| !reason.is_empty())
                        .map(str::to_string);
                    let allowed = match answer.as_str() {
                        "y" | "yes" | "e" | "evet" => Some(true),
                        "n" | "no" | "h" | "hayir" | "hayır" => Some(false),
                        _ if reason.is_some() => Some(false),
                        _ => None,
                    };
                    match allowed {
                        Some(allowed) => {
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
                            pending_approval = Some(id);
                            print!("allow? [y/N] ");
                            io::stdout().flush()?;
                        }
                    }
                    continue;
                }

                match line {
                    "/help" => print_help(),
                    "/compact" => {
                        if command_tx.send(UserCommand::Compact).await.is_err() {
                            break;
                        }
                        println!("[compact] summarizing the conversation...");
                    }
                    "/undo" => {
                        if command_tx.send(UserCommand::Undo).await.is_err() {
                            break;
                        }
                        println!("[undo] restoring the last file edit...");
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
                    }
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
                    AgentEvent::ApprovalRequired { id, tool, arguments } => {
                        end_stream(&mut streamed);
                        println!("[approval] {tool} {}", compact_json(&arguments));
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
                    AgentEvent::SubagentStarted { name } => {
                        end_stream(&mut streamed);
                        println!("[sub-agent] {name} started");
                    }
                    AgentEvent::SubagentFinished { name, summary } => {
                        end_stream(&mut streamed);
                        println!(
                            "[sub-agent] {name} finished: {}",
                            terminal_text(&summary, 2_000)
                        );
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
                    AgentEvent::Undone { paths } => {
                        end_stream(&mut streamed);
                        println!("[undo] {}", paths.join(", "));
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
                        print!("> ");
                        io::stdout().flush()?;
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
            "--resume" => options.resume = true,
            "--no-session" => options.session = false,
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        index += 1;
    }
    Ok(options)
}

fn print_help() {
    println!(
        "Gonka Code stdin/stdout CLI\n\
         \n\
         usage: gonka-cli [--mode ask|accept-edits|auto|yolo] [--yes] [--resume] [--no-session]\n\
         \n\
         --mode        permission mode: ask (default), accept-edits (edits run\n\
                       unasked, commands are approved), auto (approver agent,\n\
                       falls back to ask), yolo (everything unasked)\n\
         --yes         shorthand for --mode yolo\n\
         --resume      load the newest session transcript for this workspace\n\
         --no-session  disable transcript recording\n\
         \n\
         env: GONKA_PROVIDER=openai|anthropic|gemini\n\
              OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL, OPENAI_MAX_TOKENS,\n\
              OPENAI_PROMPT_CACHE_KEY\n\
              ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL, ANTHROPIC_MODEL, ANTHROPIC_MAX_TOKENS\n\
              GEMINI_API_KEY (or GOOGLE_API_KEY), GEMINI_MODEL, GEMINI_MAX_TOKENS\n\
              GONKA_INPUT_PRICE / GONKA_OUTPUT_PRICE (USD per 1M tokens)\n\
              GONKA_CACHE_READ_PRICE / GONKA_CACHE_WRITE_PRICE\n\
              GONKA_PRUNE_AFTER_TURNS, GONKA_PRUNE_MIN_CHARS\n\
              GONKA_REPO_MAP_TOKENS (0 disables the repo map)\n\
             GONKA_THINKING_EFFORT=auto|low|medium|high\n\
         \n\
         commands: /help, /compact, /undo, /quit; approvals: y = allow, n = deny"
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
