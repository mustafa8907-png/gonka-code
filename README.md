# Gonka Code

An open-source terminal coding agent for the [Gonka Network](https://gonka.ai) — a decentralized GPU network for AI inference. Gonka Code runs the whole coding loop (read, patch, run, verify) on models served by Gonka brokers through their OpenAI-compatible APIs.

## Install with npm

[![npm version](https://img.shields.io/npm/v/%40gonkacode%2fgonka-code)](https://www.npmjs.com/package/@gonkacode/gonka-code)

```bash
npm install -g @gonkacode/gonka-code
gonka        # primary command (TUI)
gonkacode    # same TUI app, long name
gonkac       # same TUI app, short alias
gonka-cli    # separate thin stdin/stdout client (not the TUI)
```

npm installs the platform package matching your system automatically — `@gonkacode/gonka-code-linux-x64-gnu` (Linux x64), `@gonkacode/gonka-code-win32-x64-msvc` (Windows x64), or `@gonkacode/gonka-code-darwin-arm64` (macOS arm64). Node.js 18 or newer is required. Update at any time with `gonka --upgrade` (or `/update` inside the TUI), which downloads the latest release from the npm registry, or simply re-run the `npm install -g` command above. The TUI also checks the npm registry shortly after startup and stages a newer release in the background; restart to apply it.

## Why Gonka Code

- **Decentralized inference.** Pick a Gonka broker, paste its API key, and every model call goes through the Gonka Network instead of a single centralized provider.
- **Terminal-native.** A fast Ratatui TUI with inline diffs, tool approvals, sessions, sub-agents, skills, web tools and remote MCP connections — no browser, no IDE lock-in.
- **Lightweight terminal-native theme.** The TUI paints no background of its own: primary text uses the terminal's default foreground over whatever background your terminal provides, so it stays readable on light as well as dark terminals. Styling is sparse but colored: a calm blue accent for branding, headings and active state, soft mauve/sky tones for tool and thinking blocks, green/red for diffs, warm sand for warnings, and calm red for errors, with dim secondary text throughout.
- **Bring your own key.** No middleman account, no subscription. Use any broker you like.

## Build from source

```bash
cargo build --release --workspace
./target/release/gonka        # primary command (TUI)
./target/release/gonkacode    # same TUI app, long name
./target/release/gonkac       # same TUI app, short alias
./target/release/gonka-cli    # separate thin stdin/stdout client (not the TUI)
```

On Windows the binaries are `gonka.exe`, `gonkacode.exe`, `gonkac.exe` and `gonka-cli.exe`.

`cargo install --path .` installs only the root `gonka-code` package — the three TUI commands above (`gonka`, `gonkacode`, `gonkac`). It does not install `gonka-cli`, which is the separate `crates/cli` package/binary; build the workspace (as above) or run `cargo build --release -p gonka-cli` for it. The in-app updater (`/update`, `gonka --upgrade`, and the startup update check) instead downloads the matching platform package from the npm registry (`@gonkacode/gonka-code`) and swaps all four binaries (`gonka`, `gonkacode`, `gonkac`, `gonka-cli`) in place; it no longer checks crates.io or builds from source.

## Connect to Gonka

The TUI starts with **Gonka Code** when no provider is already configured. Open `/models` to pick from `deepseek-ai/DeepSeek-V4-Flash-0731`, `zai-org/GLM-5.3-Flash`, and `MiniMaxAI/MiniMax-M2.7`. If you have other saved profiles, **Gonka Code** is the first entry. These models require no API key, and the list is bundled with the app. For the line-oriented CLI, use `GONKA_PROVIDER=gonka-code gonka-cli`, optionally with `--model <id>`.

To use your own API key, choose **Gonka brokers**, pick a broker, and paste the API key you created on that broker's dashboard. The model list is fetched from `GET /v1/models` and cached in `models.json` so later launches reopen it instantly; press `r` in the model picker to refresh.

| Broker | Base URL |
| --- | --- |
| JoinGonka | `https://gate.joingonka.ai/v1` |
| Gonka API | `https://api.gonka-api.org/v1` |
| Dahl Inference | `https://inference.dahl.global/v1` |
| Gonka Broker | `https://proxy.gonkabroker.com/v1` |
| GonkaGate | `https://api.gonkagate.com/v1` |
| GonkaRouter | `https://api.gonkarouter.io/v1` |
| Gonka.gg | `https://api.proxy.gonka.gg/v1` |
| Gonka24 | `https://api.gonka24.com/v1` |
| Mingles Router | `https://router.mingles.ai/v1` |

Brokers are independent operators: pricing, billing, models and limits are set by each broker, so check their site before going live.

When Gonka Code starts without a saved provider it opens a short onboarding panel: **Choose a Gonka broker**, **Use another provider**, or **Skip for now**. To remove the saved connection later, run `/disconnect` (or press `d` in the provider picker); the saved `provider.json` is deleted and the onboarding panel returns.

### Environment variables

The official Gonka quickstart variables work out of the box:

```bash
export GONKA_BROKER_URL=https://gate.joingonka.ai/v1
export GONKA_BROKER_API_KEY=jg-...
export GONKA_MODEL=zai-org/GLM-5.3-Flash
gonka
```

A provider saved with `/model` wins over ambient environment variables. Connection settings are stored in `$GONKA_HOME/provider.json` (default: `~/.local/share/gonka-code/provider.json`).

Other providers (Claude, ChatGPT, Gemini and any custom OpenAI-compatible endpoint) remain selectable, so you can switch backends without changing the agent loop.

## Agent tools and workflows

The agent can use these built-in tools:

- **Files and search:** `read`, `grep`, `glob`, `patch_file`, `create_file`
- **Shell and Git:** `exec` (including an optional persistent Unix shell), `git_status`, `git_diff`, `git_log`
- **Planning and interaction:** `todo`, `ask_user`, `use_skill`, `session_search`
- **Sub-agents:** `spawn_agent` and `spawn_agents` for isolated or parallel self-contained tasks. Each sub-agent can run on a different model (`model`, discoverable with `list_models`), and `background: true` starts detached sub-agents whose reports are collected with `wait_agent` (or `list_agents` to inspect status). The TUI shows each sub-agent as an expandable block with name, model, task, status, tool activity and report.
- **Web:** `web_search` and `web_fetch` for public web search and reading HTTP/HTTPS pages as Markdown
- **MCP:** connected remote MCP tools, plus `mcp_login` when a server needs browser sign-in

Line-numbered unified diff previews appear before file edits, and on-disk checkpoints let `/undo` walk back through earlier edits (the newest 50 edits per workspace). Plan mode (`/plan` or Shift+Tab) restricts the agent to read-only investigation and plan presentation. Switching into Plan while a task is already running is declined with a notice so the in-flight task keeps its current mode; switch after the task finishes.

### Sessions and context

Sessions are created lazily with your first message, so opening Gonka Code without asking anything does not leave an empty transcript behind. A short title is generated from your first request. Saved sessions can be listed and searched (`/sessions <query>` or `/` in the picker, matching title, id and message previews), resumed, renamed (`r`), deleted (`d`), exported as portable JSONL (`e`) and imported (`i`) from `/sessions`; `--resume`/`--continue` loads the newest session for the workspace, `--session <id>` resumes a specific one, and `--no-session` disables transcript recording.

Transcripts are append-only JSONL files under `$GONKA_HOME/sessions/<workspace-hash>/`. When a session exists, the agent also gets `session_search` to search the original transcript — including messages removed from the active context by compaction — and page through older matches.

Compaction summarizes older history while retaining a bounded recent suffix (including complete tool exchanges). Automatic compaction runs around the 85/90/95% context-pressure thresholds, stale tool output is pruned, and a deterministic repo map is kept in the system prompt.

### Remote MCP connections

Manage remote MCP servers from the TUI with `/mcp` (alias `/mcps`). Use `/mcp add` to enter a server URL, or press Enter on the first row in the picker. Saved servers are stored per workspace under `$GONKA_HOME/mcp/<workspace-hash>/`.

- Endpoints must use HTTPS (HTTP is allowed only on localhost), with no embedded credentials, query string or fragment.
- A server that requires OAuth uses browser sign-in with PKCE S256 and dynamic client registration; Gonka Code opens the link when possible. In the `/mcp` picker, Enter reconnects or opens/copies the sign-in link (`c` copies it).
- Connected tools are exposed to the agent with names like `mcp__<label>_<hash>` and appear in approvals with their server URL and arguments.
- MCP tools are unavailable in read-only Plan mode. `mcp_login` runs without approval; remote tool calls ask for approval in the normal modes and run unasked in YOLO mode. The agent can also request a sign-in link with `mcp_login`.

### Built-in and workspace skills

On startup Gonka Code discovers workspace instruction files (`AGENTS.md`, `CLAUDE.md`, `.cursorrules`) and skill definitions (`SKILL.md` under `skills/`, `.claude/skills/` or `.cursor/rules/`, plus loose `.mdc` rule files). Workspace instructions are injected into the system prompt; skills load on demand through `use_skill`, and `/skills` lists what was found.

Built-in skills stay available even when the workspace has no skills of its own:

- `no-slop-saas-ui` — substantive SaaS web UI/UX design, redesign, implementation and review, with optional references `landing-pages`, `dashboards` and `ux-flows`
- `ui-design` — smaller interface changes across web, app or terminal UIs
- `code-change` — substantial features, debugging and behavior-preserving refactors, with optional references `implementation`, `debugging` and `refactoring`
- `code-review` — reviewing code or a diff for defects and regressions
- `security-audit` — defensive cybersecurity audits and static vulnerability review of code, diffs, dependencies, and configuration; adapted from [Trail of Bits' `sharp-edges`](https://github.com/trailofbits/skills/tree/main/plugins/sharp-edges). The agent is prompted to call `use_skill` with `security-audit` before it starts a security review.

A `use_skill` call can include up to three matching references in the same request; combined skill output is capped at 16,000 characters.

## Features

- **Terminal UI:** streaming markdown, inline diffs, expandable tool/thinking blocks (click or Ctrl+T), mouse wheel and PgUp/PgDn scrolling, `@` workspace file mentions, and Ctrl+Y to copy the last reply or focused block. Long prompts soft-wrap inside the composer (preferring word boundaries) so drafts stay readable on narrow terminals.
- **Inspector:** `/inspector` or Alt+I opens a scrollable summary of provider, model, effort, workspace, session, permission mode, context/cost, transcript size, pending prompts, supported efforts and todos.
- **Pickers and panels:** searchable provider, broker, model and saved-session pickers (`/` or Ctrl+F); `/git` for branch, upstream, working-tree changes, diff stat and recent commits; `/diff` for the working-tree diff summary; `/checkpoints` to list and rewind to edit snapshots.
- **Sessions:** `/sessions` (optionally `/sessions <query>`) lists saved sessions; inside the picker `/` searches titles, ids and message previews, `r` renames, `d` deletes, `e` exports the selected session as portable JSONL and `i` imports a session file.
- **Saved broker profiles and model cache:** reconnect in one Enter from `/model`, or browse every saved broker's models in a single catalogue and compare before connecting. Fetched model lists are persisted in `models.json` next to `provider.json` so `/models` and profiles reopen without a network round-trip; `r` in the model picker refreshes. **Gonka brokers**, **Claude**, **ChatGPT**, **Gemini** and custom OpenAI-compatible endpoints are all available.
- **Permission modes:** Ask, Accept Edits, Auto and YOLO, with inline approvals, per-session allowance and a destructive-command filter that runs in every mode. Auto mode asks the configured model to approve, deny or escalate each call.
- **Thinking effort:** `/thinking` (alias `/effort`) fetches the reasoning efforts the connected model advertises from the provider's model list and shows every one of them — including model-specific names outside the built-in Auto/Low/Medium/High/XHigh/Max list, each color-coded — alongside the built-ins the model did not advertise. `/effort <value>` sets an effort directly, with Tab-completion over the fetched efforts while typing. Fetched efforts are cached per endpoint+model (24h) in `efforts.json` next to `provider.json`, badged by count in the model/catalogue pickers, and cycled with Ctrl+E; if a provider rejects the selected effort as unsupported, pressing `f` falls back to an advertised one.
- **Resilience:** retry handling with silent reconnect for flaky brokers, partial-reply recovery after interrupted streams, bounded tool output and context pruning.
- **Commands:** `/about`, `/new`, `/sessions [query]`, `/skills`, `/compact`, `/undo`, `/plan`, `/todos`, `/subagents` (`/agents`), `/wait [ids]`, `/git`, `/diff`, `/checkpoints`, `/help`, `/model`, `/models`, `/list-models`, `/mcp` (`/mcps`), `/disconnect`, `/update`, `/thinking` (`/effort`), `/inspector`, `/quit` (`/q`, `/exit`).
- **CLI flags:** `gonka --help` lists `--mode`, `--yes`, `--resume`/`--continue`, `--session <id>`, `--model <name>`, `--workspace <dir>` (`-C`), `--no-session`, `--no-update`, `--no-mcp`, `--upgrade` and `--version` (`-V`); `gonka-cli` supports `--mode`, `--yes`, `--resume`/`--continue`, `--session`, `--model`, `--workspace`/`-C`, `--no-session` and `--version`.
- **Shortcuts:** `?` lists shortcuts, Shift+Tab cycles permission modes, Ctrl+E cycles thinking effort, Ctrl+O toggles the pinned todo panel, Esc Esc stops the active model, and Alt+I opens the inspector.

## Workspace layout

```text
crates/core/   gonka-core: agent loop, provider adapters, tools, MCP, event protocol
crates/cli/    gonka-cli package: separate thin stdin/stdout client binary (not a TUI alias)
crates/tui/    gonka-code TUI sources (root package binaries: gonka, gonkacode, gonkac)
skills/        built-in skill documents and references
npm/           npm wrapper package template and platform package preparation script
```

## Builds and releases

All builds run on GitHub Actions (`.github/workflows/build.yml`):

- Tests run on Ubuntu and Windows, including a Tmux smoke test of the TUI on Ubuntu.
- Release binaries for Linux (x86_64), Windows (x86_64) and macOS (arm64) are built for every push to `master` and can be downloaded from the workflow's artifacts.
- Each release archive contains the three TUI commands (`gonka`, `gonkacode`, `gonkac`) plus `gonka-cli`, the separate stdin/stdout client, together with `README.md` and `LICENSE`. `gonka-cli` ships in the same archive for convenience; it is not part of the root `gonka-code` package that `cargo install --path .` installs.
- Pushing a tag also publishes to npm: the three platform packages (`@gonkacode/gonka-code-linux-x64-gnu`, `@gonkacode/gonka-code-win32-x64-msvc`, `@gonkacode/gonka-code-darwin-arm64`) followed by the `@gonkacode/gonka-code` wrapper (template in `npm/`, published with provenance by the `npm-publish` job, all on GitHub Actions). The in-app updater checks and downloads from this registry. Every push to `master` additionally publishes a prerelease (`<version>-dev.<run number>`) under the `dev` dist-tag, so the newest build is always installable with `npm install -g @gonkacode/gonka-code@dev`. Linux and Windows publish independently of macOS: the macOS build runs in its own job (macOS arm64 runners are frequently queued) and its package is published separately under the same version once that build succeeds.
- Pushing a tag publishes a GitHub Release with all three archives attached. The tag must exactly match the workspace version in `Cargo.toml` (`[workspace.package] version`, currently `0.2.4`): the workflow verifies this before building and fails on a mismatch, so a tag can never label binaries built from a different version. For example, with the current version:

```bash
git tag v0.2.4
git push origin v0.2.4
```

## License

MIT
