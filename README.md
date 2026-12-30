<img src="docs/brand/mark.svg" width="64" height="64" alt="Keel jade and rust sail" />

# Keel Code

[![CI](https://github.com/olivermikkola/keel-code/actions/workflows/ci.yml/badge.svg)](https://github.com/olivermikkola/keel-code/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**A coding agent for small local models, in your terminal.** Point `keel` at a
model on your own machine (2–27B, for example Bonsai or Qwen on llama.cpp), say
what you want changed, and it reads, edits and tests code while you approve the
risky parts. Think Claude Code, except the model is yours.

It is early: version 0.1.0, for Linux and macOS.

## What it does

- **Edits your project.** Reads files, searches code, applies patches and runs
  shell commands in the folder you point it at. It refuses `~` or `/`.
- **Asks before risky steps.** Edits in the folder are allowed by default; shell
  commands ask first. Change that with `--read-only`, `--safety-mode safe` or `--yolo`.
- **Remembers.** Every run is a JSONL log you can resume from the CLI, the TUI
  or Keel Desktop.
- **Copes with weak models.** It parses tool calls written as plain text, breaks
  repeat loops, and compacts to your server's real context window.

## Build and try it

You need a stable [Rust toolchain](https://rustup.rs/) and an OpenAI-compatible
server with a model loaded (`llama-server`, Ollama, LM Studio). This example uses
`llama-server` on port 8080 with the alias `bonsai-9b`.

```bash
git clone https://github.com/olivermikkola/keel-code.git
cd keel-code
cargo build --release

export KEEL_BASE_URL=http://localhost:8080/v1 KEEL_MODEL=bonsai-9b
./target/release/keel "explain this repo"     # one task, in the current folder
./target/release/keel tui                     # the terminal app
./target/release/keel resume                  # continue the last session in this folder
./target/release/keel doctor                  # check your setup and how to fix it
./target/release/keel bench --runs 3          # smoke-test your model
```

Once a release is on [GitHub Releases](https://github.com/olivermikkola/keel-code/releases),
you can use its ready-made binary instead of building: save the file for your
computer as `~/.local/bin/keel` and run `chmod +x ~/.local/bin/keel`.

`keel update` then installs the newest signed release, and updates Keel Desktop
too if you have it (`--check` only looks). A build inside this repository is
left alone: use `git pull` and `cargo build --release`.

`keel help` lists the everyday commands, and `keel help --all` everything.

You can also save the server and model in `~/.keel/config.json`. For a hosted
API, set `DEEPSEEK_API_KEY`, or pass `--base-url` and `--api-key`.

## Terminal app (`keel tui`)

Past sessions on the left, the live run in the middle, status on the right. You
can keep typing while it works; Enter queues the next message.

| Key | Action |
|---|---|
| `Tab` | cycle Log book → Wake → Wake line |
| `j` / `k`, `↑` / `↓` | move or scroll |
| `Enter` | send, or queue while running |
| `Esc` | leave composer / interrupt from the wake |
| `n` / `s` / `/` | new wake / focus log book / search log book |
| `d` / `v` | details / ship rail |
| `D` | review the workspace git diff |
| `y` / `a` / `n` | approval: allow once / always / deny |
| `m` | model picker (Bonsai 2B/4B/9B/27B, Qwen, Kat, DeepSeek) |
| `Ctrl-P`, `:` | command palette |
| `x` | interrupt |
| `?` / `q` | help / quit (`Ctrl-C` also quits) |

## Does it work? (`keel bench`)

`keel bench` runs nine small tasks, such as creating a file, renaming a function
or fixing an obvious bug. It is a smoke test for a model and harness together. It
is **not** comparable to public benchmarks and does not show that Keel beats anything.

These results are from the first six tasks, before the other three were added,
on `llama-server` with Vulkan. Two runs per task, one for Qwen:

| Model | Size | Pass Rate | `create_file` | `find_value` | `fix_bug` | `rename_symbol` | `locate_def` | `misleading_error` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ternary-Bonsai-2-2B (`Q2_0`)** | 522 MB | **4/12 (33%)** | 2/2 (1.2s) | 0/2 (5.7s) | 0/2 (6.1s) | 0/2 (23.1s) | 2/2 (2.2s) | 0/2 (25.4s) |
| **Ternary-Bonsai-2-4B (`Q2_0`)** | 1.2 GB | **10/12 (83%)** | 2/2 (3.3s) | 2/2 (2.3s) | 2/2 (6.9s) | 1/2 (18.0s) | 2/2 (2.1s) | 1/2 (25.1s) |
| **Ternary-Bonsai-2-9B (`Q2_0`)** | 2.4 GB | **12/12 (100%)** | 2/2 (4.2s) | 2/2 (10.2s) | 2/2 (9.7s) | 2/2 (22.8s) | 2/2 (3.4s) | 2/2 (59.3s) |
| **Ternary-Bonsai-2-27B (`Q2_0`)** | 7.2 GB | **12/12 (100%)** | 2/2 (14.8s) | 2/2 (10.8s) | 2/2 (33.1s) | 2/2 (62.9s) | 2/2 (9.8s) | 2/2 (131.4s) |
| **Qwen3.8-27B-abliterated (`Q4_K_M`)** | 21.0 GB | **6/6 (100%)** | 1/1 (55.5s) | 1/1 (23.6s) | 1/1 (67.1s) | 1/1 (144.5s) | 1/1 (24.0s) | 1/1 (300.4s) |

Larger, repeatable comparisons belong in [Keel Arena](https://github.com/olivermikkola/keel-arena).

## Under the hood

- **Plugins on a small kernel.** The model adapter, tools, log, sandbox, approvals
  and compaction are plugins. `--profile minimal`, `standard` or `full` chooses
  the set (`full` is the default); `keel --dump-config` lists what is loaded.
- **One provider type:** OpenAI-compatible chat completions. No native Anthropic
  or Gemini adapters.
- **Sandbox:** on Linux, Landlock limits `shell` to writing in the project and
  `/tmp`. File tools stay in the project on every system. No seccomp.
- **Made to be driven:** `keel --acp` or `keel run --json`, see
  [docs/JSON-PROTOCOL.md](docs/JSON-PROTOCOL.md). [Keel Desktop](https://github.com/olivermikkola/keel-desktop)
  and [MoE Deck](https://github.com/olivermikkola/moedeck-community) both do this.

```
crates/keel-kernel   plugin kernel
crates/keel-agent    agent loop, tools, sandbox, provider
crates/keel-cli      the `keel` binary, `keel tui`, `keel bench`
```

Notes: [where the time goes on a local model](docs/HARNESS-RND.md) · [what we borrow, with licences](docs/REFERENCES.md) · [product vision](docs/VISION.md)

## Status

The basics come before features. These modules are **frozen** until the core is
solid: epistemic memory, swarm, exploration tree, speculate, cascade, recorder
and the daemon.

1. **Now:** make the loop, tools, sandbox, approvals, resume and compaction
   reliable with small local models.
2. **Next:** compare Keel with other harnesses on the same small model, in
   [Keel Arena](https://github.com/olivermikkola/keel-arena).
3. **Later:** native providers, and unfreezing what the comparison shows is worth it.

## The Keel family

| Product | What it is |
| --- | --- |
| [Keel Desktop](https://github.com/olivermikkola/keel-desktop) | The everyday app for Mac, Windows and Linux |
| [Keel for iPhone and iPad](https://moesystems.com/keel/mobile/) | Runs the model on the phone. On the App Store |
| [Keel Web](https://moesystems.com/keel/web/) | Runs in your browser, nothing to install |
| **Keel Code** (this repo) | Coding agent for the terminal |
| [Keel for Android](https://github.com/olivermikkola/keel-mobile-android) | Pre-alpha, build it from source |
| [Keel Arena](https://github.com/olivermikkola/keel-arena) | Benchmarks for local models and agents |

## Contributing

Read [AGENTS.md](AGENTS.md) first. Every PR needs a real run under `## Proof`,
stays under 600 changed lines and adds no new modules without approval. CI checks this.

## License

MIT, see [LICENSE](LICENSE).
