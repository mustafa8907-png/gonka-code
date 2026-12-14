# Gonka Code

An open-source terminal coding agent for the [Gonka Network](https://gonka.ai) — a decentralized GPU network for AI inference. Gonka Code runs the whole coding loop (read, patch, run, verify) on models served by Gonka brokers through their OpenAI-compatible APIs.

## Why Gonka Code

- **Decentralized inference.** Pick a Gonka broker, paste its API key, and every model call goes through the Gonka Network instead of a single centralized provider.
- **Terminal-native.** A fast Ratatui TUI with inline diffs, tool approvals, sessions, sub-agents and skills — no browser, no IDE lock-in.
- **Monochrome by design.** Black-and-white theme: white text on the terminal's black background, no brand colors competing with your code.
- **Bring your own key.** No middleman account, no subscription. Use any broker you like.

## Install and run

```bash
cargo build --release
./target/release/gonka        # primary command
./target/release/gonkacode    # same app, long name
./target/release/gonkac       # short alias
```

On Windows the binaries are `gonka.exe`, `gonkacode.exe` and `gonkac.exe`.

Install into `~/.cargo/bin` with `cargo install --path .`.

## Connect to Gonka

Inside the TUI run `/model`, choose **Gonka brokers**, pick a broker, and paste the API key you created on that broker's dashboard. The model list is fetched live from `GET /v1/models`; pick one and start coding.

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

## Features

- Agent tools: `read`, `grep`, `glob`, `patch_file`, `create_file`, `exec` (persistent shell), `git_status`, `git_diff`, `git_log` and `todo`.
- Line-numbered unified diff preview before edits, and on-disk checkpoints so `/undo` walks back through earlier file edits (newest 50 edits per workspace).
- Plan mode (`/plan` or Shift+Tab): read-only investigation before approving an implementation.
- `/git` panel with branch, upstream, working-tree changes, diff stat and recent commits; `/checkpoints` lists edit snapshots and rewinds to the selected point.
- Searchable provider, broker and model pickers (press `/` and type), and rename (`r`) / delete (`d`) for saved sessions.
- Saved broker profiles: reconnect in one Enter from `/model`, or browse every saved broker's models in a single catalogue and compare before connecting.
- Permission modes (Ask, Accept Edits, Auto, Yolo), inline approvals and per-session allowances.
- Sessions with automatic compaction (85/90/95% thresholds), context pruning and a deterministic repo map.
- Parallel sub-agents, auto-discovered skills and `/compact`, `/todos`, `/thinking`, `/sessions`, `/disconnect` commands.
- Streaming markdown rendering, token/cost accounting and retry handling for flaky brokers.

## Workspace layout

```text
crates/core/   gonka-core: agent loop, provider adapters, tools, event protocol
crates/cli/    gonka-cli: thin stdin/stdout client
crates/tui/    gonka-code package: terminal app (binaries: gonka, gonkacode, gonkac)
```

## Builds and releases

All builds run on GitHub Actions (`.github/workflows/build.yml`):

- Tests run on Ubuntu, including a Tmux smoke test of the TUI.
- Release binaries for Linux (x86_64), Windows (x86_64) and macOS (arm64) are built for every push to `master` and can be downloaded from the workflow's artifacts.
- Pushing a `v*` tag (for example `v0.3.0`) publishes a GitHub Release with all three archives attached:

```bash
git tag v0.3.0
git push origin v0.3.0
```

## License

MIT
