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

npm installs the platform package matching your system automatically — `@gonkacode/gonka-code-linux-x64-gnu` (Linux x64), `@gonkacode/gonka-code-win32-x64-msvc` (Windows x64), or `@gonkacode/gonka-code-darwin-arm64` (macOS arm64). Node.js 18 or newer is required. Update at any time with `gonka --upgrade` (or `/update` inside the TUI), which downloads the latest release from the npm registry, or simply re-run the `npm install -g` command above.

## Why Gonka Code

- **Decentralized inference.** Pick a Gonka broker, paste its API key, and every model call goes through the Gonka Network instead of a single centralized provider.
- **Terminal-native.** A fast Ratatui TUI with inline diffs, tool approvals, sessions, sub-agents and skills — no browser, no IDE lock-in.
- **Terminal-native neutral theme.** The TUI paints no background of its own: primary text uses the terminal's default foreground over whatever background your terminal provides, so it stays readable on light as well as dark terminals. Styling is mostly monochrome, with dim gray secondary text and restrained functional color only where it carries meaning (diff +/- lines, the context-pressure bar, and effort/permission indicators).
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

`cargo install --path .` installs only the root `gonka-code` package — the three TUI commands above (`gonka`, `gonkacode`, `gonkac`). It does not install `gonka-cli`, which is the separate `crates/cli` package/binary; build the workspace (as above) or run `cargo build --release -p gonka-cli` for it. The in-app updater (`/update`, `gonka --upgrade`) instead downloads the matching platform package from the npm registry (`@gonkacode/gonka-code`) and swaps all four binaries (`gonka`, `gonkacode`, `gonkac`, `gonka-cli`) in place; it no longer checks crates.io or builds from source.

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
- Parallel sub-agents, auto-discovered skills and `/compact`, `/todos`, `/thinking`, `/sessions`, `/disconnect` commands. `/thinking` (alias `/effort`) fetches the reasoning efforts the connected model itself advertises from the provider's model list and shows every one of them — including model-specific names outside the built-in Auto/Low/Medium/High/XHigh/Max list, each color-coded — alongside the built-ins the model did not advertise. `/effort <value>` sets an effort directly, with Tab-completion over the fetched efforts while typing. Fetched efforts are cached per endpoint+model (24h) in `efforts.json` next to `provider.json`, badged by count in the model/catalogue pickers, and cycled with Ctrl+E; if a provider rejects the selected effort as unsupported, pressing `f` falls back to an advertised one.
- Streaming markdown rendering, token/cost accounting and retry handling for flaky brokers.

## Workspace layout

```text
crates/core/   gonka-core: agent loop, provider adapters, tools, event protocol
crates/cli/    gonka-cli package: separate thin stdin/stdout client binary (not a TUI alias)
crates/tui/    gonka-code TUI sources (root package binaries: gonka, gonkacode, gonkac)
```

## Builds and releases

All builds run on GitHub Actions (`.github/workflows/build.yml`):

- Tests run on Ubuntu, including a Tmux smoke test of the TUI.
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
