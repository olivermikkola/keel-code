//! `keel "prompt"` - one-shot headless run. `keel bench [filter]` - run the benchmark tasks.
//! `keel patch <file> [diff]` - apply unified diff or search/replace hunks (supports stdin).
//! `keel edit <file> --old <str> --new <str>` - surgical fuzzy replacement.
//! `keel checkpoint <save|restore|list|diff>` - git shadow snapshots and instant rollback.
//! `keel undo` - revert workspace to most recent snapshot.
//! `keel mcp <list|call|test>` - Model Context Protocol (MCP) client hub.
//! `keel memory <show|add-fact|set-hypothesis|record-failure|clear>` - epistemic working memory.
//!
//! Env: KEEL_THINKING=0 disables model thinking (Qwen templates). KEEL_BASE_URL (default https://api.deepseek.com), KEEL_API_KEY (or DEEPSEEK_API_KEY),
//! KEEL_MODEL (default deepseek-chat). Flags: --yolo (allow mutating tools), --no-sandbox (disable Landlock), --log <file>.
//! Default policy is `standard`: workspace edits are auto-allowed, shell and
//! sensitive paths ask on stdin. --read-only denies all mutation, --yolo allows all.

use anyhow::Context as _;
use keel_agent::Chunk;
use keel_agent::{
    cascade::CascadeProvider,
    checkpoint::{CheckpointManager, CheckpointPlugin},
    compaction::{
        AdaptiveCompactor, AdaptiveCompactorPlugin, ContextBudget, ToolResultPrunerPlugin,
        WorkspaceContextPlugin, WorkspaceInstructions,
    },
    daemon::DaemonConfig,
    epistemic::{EpistemicMemoryPlugin, EpistemicStore},
    guard::{EnvironmentCircuitBreakerPlugin, RepeatToolReminderPlugin},
    lsp::{LspPlugin, LspService},
    mcp::{McpClient, McpPlugin, McpServerConfig},
    plan::PlanPlugin,
    provider::OpenAiCompat,
    repomap::{RepoMap, RepoMapPlugin},
    sandbox::LandlockPlugin,
    speculate::{SpeculatePlugin, SpeculationConfig, SpeculationEngine},
    subagent::{run_subagent, SubagentLlmPlugin, SubagentPlugin, SubagentRole},
    tools::BuiltinToolsPlugin,
    vfs::{TransactionalVfs, VfsMode, VfsPlugin},
    Agent, AllowAll, ApprovalPolicy, Approver, ApproverPlugin, FlightRecorder,
    FlightRecorderPlugin, InteractiveApprover, Llm, LlmPlugin, Message, PrewarmEngine,
    PrewarmPlugin, ReadOnly, ReplayEngine, ReplayEnginePlugin, SentinelPlugin, SessionLog,
    SessionLogPlugin, StreamingSentinel, StreamingSentinelMode, ToolResult, ToolStart,
};
use keel_kernel::{Context, Plugin, Scope};
use serde_json::json;
use std::io::Write;
use std::sync::Arc;

mod args;
mod bench;
mod doctor;
mod line_reader;
mod tui;
mod update;
use line_reader::LineReader;

/// Live terminal output: answer text on stdout, reasoning dimmed on stderr.
struct Printer;
impl Plugin for Printer {
    fn name(&self) -> &str {
        "printer"
    }
    fn apply(&self, s: &mut Scope) {
        let last_tool = std::sync::Arc::new(std::sync::Mutex::new(None::<String>));
        let lt = last_tool.clone();
        s.on::<Chunk, _>(move |c| match c {
            Chunk::Text(t) => {
                let mut guard = lt.lock().unwrap();
                if guard.is_some() {
                    eprintln!();
                    *guard = None;
                }
                print!("{t}");
                let _ = std::io::stdout().flush();
            }
            Chunk::Reasoning(t) => {
                let mut guard = lt.lock().unwrap();
                if guard.is_some() {
                    eprintln!();
                    *guard = None;
                }
                eprint!("\x1b[2m{t}\x1b[0m");
                let _ = std::io::stderr().flush();
            }
            Chunk::ToolCallDelta {
                name, args_delta, ..
            } => {
                if let Some(n) = name {
                    let mut guard = lt.lock().unwrap();
                    if guard.as_deref() != Some(n) {
                        eprint!("\x1b[36m[{n}]\x1b[0m ");
                        let _ = std::io::stderr().flush();
                        *guard = Some(n.to_string());
                    }
                } else if !args_delta.is_empty() {
                    // Argument tokens streaming for active tool call
                }
            }
            Chunk::SentinelVeto { tool_name, reason } => {
                let mut guard = lt.lock().unwrap();
                *guard = None;
                eprintln!(
                    "\n\x1b[1;31m[EARLY SECURITY SENTINEL VETO] `{tool_name}`: {reason}\x1b[0m"
                );
                let _ = std::io::stderr().flush();
            }
        });
    }
}

/// Machine-readable NDJSON streaming output for calling agents and automated harnesses.
struct JsonPrinter;
impl Plugin for JsonPrinter {
    fn name(&self) -> &str {
        "json-printer"
    }
    fn apply(&self, s: &mut Scope) {
        s.on::<Chunk, _>(|c| match c {
            Chunk::Text(t) => {
                println!("{}", serde_json::json!({ "type": "text", "content": t }));
                let _ = std::io::stdout().flush();
            }
            Chunk::Reasoning(t) => {
                println!(
                    "{}",
                    serde_json::json!({ "type": "reasoning", "content": t })
                );
                let _ = std::io::stdout().flush();
            }
            Chunk::ToolCallDelta {
                index,
                id,
                name,
                args_delta,
            } => {
                println!(
                    "{}",
                    serde_json::json!({
                        "type": "tool_call_delta",
                        "index": index,
                        "id": id,
                        "name": name,
                        "args_delta": args_delta,
                    })
                );
                let _ = std::io::stdout().flush();
            }
            Chunk::SentinelVeto { tool_name, reason } => {
                println!(
                    "{}",
                    serde_json::json!({
                        "type": "sentinel_veto",
                        "tool_name": tool_name,
                        "reason": reason,
                    })
                );
                let _ = std::io::stdout().flush();
            }
        });
        s.on::<ToolStart, _>(|ts| {
            println!(
                "{}",
                serde_json::json!({
                    "type": "tool_call",
                    "id": ts.0.id,
                    "name": ts.0.name,
                    "arguments": ts.0.args,
                })
            );
            let _ = std::io::stdout().flush();
        });
        s.on::<ToolResult, _>(|tr| {
            println!(
                "{}",
                serde_json::json!({
                    "type": "tool_result",
                    "id": tr.0,
                    "output": tr.1,
                })
            );
            let _ = std::io::stdout().flush();
        });
        s.on::<keel_agent::FileEdit, _>(|edit| {
            let mut event = serde_json::json!({
                "type": "file_edit",
                "path": edit.path,
                "diff": edit.diff,
            });
            if let Some(id) = &edit.tool_call_id {
                event["tool_call_id"] = serde_json::json!(id);
            }
            println!("{event}");
            let _ = std::io::stdout().flush();
        });
        s.on::<keel_agent::TurnSummary, _>(|summary| {
            println!(
                "{}",
                serde_json::json!({
                    "type": "turn_summary",
                    "summary": summary,
                })
            );
            let _ = std::io::stdout().flush();
        });
        s.on::<keel_agent::subagent::SubagentStart, _>(|ev| {
            println!(
                "{}",
                serde_json::json!({
                    "type": "subagent_start",
                    "label": ev.0,
                })
            );
            let _ = std::io::stdout().flush();
        });
        s.on::<keel_agent::subagent::SubagentEnd, _>(|ev| {
            println!(
                "{}",
                serde_json::json!({
                    "type": "subagent_end",
                    "label": ev.0,
                })
            );
            let _ = std::io::stdout().flush();
        });
    }
}

/// Prints a clean summary line at the end of each completed turn.
struct TurnSummaryPrinter;
impl Plugin for TurnSummaryPrinter {
    fn name(&self) -> &str {
        "turn-summary-printer"
    }
    fn apply(&self, s: &mut Scope) {
        s.on::<keel_agent::TurnSummary, _>(|summary| {
            println!("\n{}", summary.render_line());
        });
    }
}

/// Automatically prints colorized unified diff of staged changes at turn end when `--diff` is enabled.
struct StagedDiffPrinter(Arc<TransactionalVfs>);
impl Plugin for StagedDiffPrinter {
    fn name(&self) -> &str {
        "staged-diff-printer"
    }
    fn apply(&self, s: &mut Scope) {
        let vfs = self.0.clone();
        s.on::<keel_agent::TurnSummary, _>(move |summary| {
            if !summary.modified_files.is_empty() {
                let d = vfs.diff();
                if !d.trim().is_empty() {
                    println!("\n--- Staged Diff ---\n{d}");
                }
            }
        });
    }
}

const REPL_COMMANDS: &[&str] = &[
    "/help",
    "/?",
    "/status",
    "/diff",
    "/undo",
    "/save",
    "/checkpoint",
    "/checkpoints",
    "/vfs",
    "/commit",
    "/rollback",
    "/context",
    "/budget",
    "/memory",
    "/tree",
    "/sentinel",
    "/replay",
    "/recordings",
    "/clear",
    "/history",
    "/test",
    "/oracle",
];

const REPL_HELP: &str = "REPL commands:
  /status               show harness status (model, tokens, modified files)
  /diff                 show uncommitted or shadow VFS differences
  /save <description>   snapshot workspace into a git shadow checkpoint
  /undo                 revert workspace to the most recent checkpoint
  /checkpoint [cmd]     manage checkpoints (list, save <desc>, restore <id>, diff <id>)
  /vfs [cmd]            transactional VFS (status, diff, commit, rollback)
  /test [filter]        run workspace tests through the diagnostic oracle
  /oracle               alias for /test
  /context              show token budget usage and compaction metrics
  /memory               show epistemic working memory
  /tree                 show the branching exploration tree
  /sentinel             show streaming-sentinel security metrics
  /replay               list recent session recordings
  /history              show conversation depth
  /clear                reset conversation history
  /help, /?             show this help
  exit, quit            leave the REPL (Ctrl-D also works)
Prefix with `//` to send a prompt starting with `/` to the model.
Anything else is sent to the model.
";

const SHORT_HELP: &str = r#"Keel is a coding agent for the model on your own computer.

  keel                    open the terminal app in this folder
  keel "fix the test"     do one task, then stop
  keel resume             continue the last session from this folder
  keel undo               put files back as they were before the last change
  keel doctor             check your setup and say how to fix it
  keel bench              try your model on a few small tasks
  keel update             get the newest version, of Keel Desktop too

Useful options:
  --read-only             look, but change nothing
  --yolo                  don't ask before changes and commands
  --model <name>, --base-url <url>    use another model or server

keel help <command>       one command, for example `keel help patch`
keel help --all           every command and option
"#;

const FULL_HELP: &str = r#"usage:
  keel                             terminal cockpit (same as `keel tui`) when run by hand
  keel [options] "prompt"          run one-shot agent turn
  keel run [options] "prompt"      explicit run command
  keel repl [options]              interactive multi-turn REPL
  keel tui [options] [prompt]      terminal cockpit (log book, wake, ship)
  keel patch <file> [diff]         apply diff or search/replace hunks (supports stdin)
  keel edit <file> --old S --new S surgical fuzzy replacement
  keel checkpoint <cmd>            git shadow snapshots (save, restore, list, diff)
  keel undo                        revert workspace to most recent snapshot
  keel mcp <list|call|test>        Model Context Protocol (MCP) client hub
  keel lsp <check|def|hover>       Language Server & compiler diagnostics hub
  keel vfs <status|diff|commit|rollback> transactional CoW / shadow VFS control
  keel speculate "prompt" [opts]   parallel best-of-N speculative sandbox tournament
  keel daemon [options]            ACP bidirectional JSON-RPC 2.0 daemon (stdio, socket, tcp)
  keel memory <cmd>                epistemic belief state (show, add-fact, set-hypothesis, clear)
  keel handoff <cmd>               sovereign cross-harness context distillation (Helm swarm)
  keel oracle <cmd>                test diagnostic oracle & regression sentinel (test, baseline, diff)
  keel symbols <cmd>               structural symbol index & outline navigator (outline, search, get)
  keel tree <cmd>                  branching exploration tree DAG (status, fork, switch, backtrack)
  keel sentinel <cmd>              streaming tool-call interception & early veto sentinel (status, check, rules)
  keel replay <cmd>                deterministic session flight recorder & time-travel (list, info, inspect, restore, fork)
  keel subagent "prompt" [opts]    run isolated read-only subagent query (roles: researcher, navigator, auditor)
  keel repomap [options]           ranked repository map
  keel bench [filter] [--runs N] [--json] run benchmark suite
  keel update [--check]            update keel, and Keel Desktop if installed
  keel resume [options]            open the last session from this folder in the cockpit
  keel doctor                      check the model server, settings, sandbox and git
  keel help [command | --all]      everyday commands, one command, or everything
  keel version                     print version (same as --version)

options:
  --model <name>                   LLM model identifier (e.g. kat-coder, bonsai-9b, deepseek-chat)
  --base-url <url>                 OpenAI-compatible chat completions endpoint
  --api-key <key>                  API key for LLM provider
  --role <role>                    subagent role (researcher, navigator, auditor; default: researcher)
  --steps <N>                      maximum agent execution steps
  --sentinel <mode>                regression sentinel mode (warn, rollback, strict)
  --handoff <file>                 bootstrap session directly from handoff envelope
  --listen <addr>                  listen on TCP address (e.g. 127.0.0.1:4040)
  --socket <path>                  listen on Unix domain socket (e.g. ~/.keel/daemon.sock)
  --auth-token <token>             enforce bearer authentication token
  --json                           emit NDJSON events (text, tool_call, file_edit, ...)
  --acp                            speak Agent Client Protocol (ACP JSON-RPC 2.0) over stdio
  --dry-run                        preview patch/edit without writing
  --yolo                           allow mutating tools (write/edit/patch/shell)
  --allow-protected               permit modifications to .git, .env, .ssh, .keel
  --diff                          display unified diff of modified files after turn completion
  --read-only                      deny all mutating tools
  --safety-mode <mode>             approval policy (or KEEL_SAFETY_MODE)
  --shadow                         in-memory shadow VFS (no writes until commit)
  --no-sandbox                     disable Linux Landlock sandbox
  --sandbox-allow-read <path>      extra readable path (repeatable)
  --sandbox-allow-write <path>     extra writable path (repeatable)
  --no-toolchains                  skip toolchain directory discovery
  --max-context-tokens <N>         context window budget (or KEEL_MAX_CONTEXT_TOKENS)
  --compaction-keep-turns <N>      recent turns kept verbatim when compacting
  --cascade <model>                escalate to a frontier model on repeated failure
  --candidates <N>                 speculate: candidate count (1-4)
  --apply                          speculate: apply the winning candidate
  --runs <N>                       bench: runs per task
  -i, --interactive                force REPL even with a prompt
  --                               end of options; rest is the prompt
  --auto-rollback                  automatically revert workspace if verification fails
  --verify <cmd>                   enforce verification command gate
  --mcp-server <name=cmd...>       attach ad-hoc stdio MCP server
  --root <dir>                     workspace root directory
  --log <file>                     session JSONL log path
  --resume <file>                  resume session from previous JSONL log
  --dump-config                    display composed kernel plugin tree
  --profile <name>                 plugin profile (minimal, standard, full; or KEEL_PROFILE / config.json)
"#;

/// Options that only make sense with one command, shown in its help.
fn command_options(command: &str) -> &'static [&'static str] {
    match command {
        "patch" | "edit" => &["--dry-run"],
        "bench" => &["--runs <N>", "--model", "--base-url", "--json"],
        "speculate" => &["--candidates", "--verify", "--apply"],
        "subagent" => &["--role", "--steps"],
        "daemon" => &["--listen", "--socket", "--auth-token"],
        _ => &[],
    }
}

/// The parts of the full help about one command, or `None` if there is no such command.
fn command_help(command: &str) -> Option<String> {
    let (commands, options) = FULL_HELP.split_once("\noptions:\n")?;
    let usage: Vec<&str> = commands
        .lines()
        .filter(|l| l.split_whitespace().nth(1) == Some(command))
        .collect();
    if usage.is_empty() || command.starts_with(['-', '[', '"']) {
        return None;
    }
    let wanted = command_options(command);
    let options: Vec<&str> = options
        .lines()
        .filter(|l| wanted.iter().any(|w| l.trim_start().starts_with(w)))
        .collect();
    let mut help = format!("usage:\n{}\n", usage.join("\n"));
    if !options.is_empty() {
        help.push_str(&format!("\noptions:\n{}\n", options.join("\n")));
    }
    if matches!(command, "run" | "repl" | "tui" | "resume") {
        help.push_str("\nThe options are listed in `keel help --all`.\n");
    }
    Some(help)
}

/// What `keel help ...` or `keel ... --help` prints. `None` when the words are
/// a task, such as "help me fix this".
fn help_text(args: &[String]) -> Option<String> {
    let asked = args.first().is_some_and(|a| a == "help");
    let words = if asked { &args[1..] } else { args };
    match words {
        [] => Some(SHORT_HELP.into()),
        [all] if all == "--all" => Some(FULL_HELP.into()),
        [command] if asked => command_help(command),
        [command, ..] if !asked => Some(command_help(command).unwrap_or_else(|| SHORT_HELP.into())),
        _ => None,
    }
}

fn cli_patch(mut args: Vec<String>) -> anyhow::Result<()> {
    let dry_run = take_flag(&mut args, "--dry-run");
    let json_mode = take_flag(&mut args, "--json");
    if args.is_empty() {
        eprintln!("usage: keel patch <file> [patch_file_or_dash] [--dry-run] [--json]");
        std::process::exit(2);
    }
    let target_path = &args[0];
    let patch_content = if args.len() > 1 && args[1] != "-" {
        std::fs::read_to_string(&args[1])
            .with_context(|| format!("reading patch file {}", args[1]))?
    } else {
        use std::io::Read;
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .context("reading patch from stdin")?;
        buf
    };

    let target_text = std::fs::read_to_string(target_path)
        .with_context(|| format!("reading target file {target_path}"))?;
    let outcome = keel_agent::patch::apply_patch(&target_text, &patch_content)?;

    if !dry_run {
        std::fs::write(target_path, &outcome.modified_text)
            .with_context(|| format!("writing patched file {target_path}"))?;
    }

    if json_mode {
        println!(
            "{}",
            serde_json::json!({
                "status": "ok",
                "file": target_path,
                "dry_run": dry_run,
                "hunks_applied": outcome.hunks_applied,
                "quality": outcome.quality.to_string(),
            })
        );
    } else {
        println!(
            "{} {target_path} ({} hunk(s) applied via {})",
            if dry_run { "would patch" } else { "patched" },
            outcome.hunks_applied,
            outcome.quality
        );
    }
    Ok(())
}

fn cli_edit(mut args: Vec<String>) -> anyhow::Result<()> {
    let dry_run = take_flag(&mut args, "--dry-run");
    let json_mode = take_flag(&mut args, "--json");
    let old_text = take_opt(&mut args, "--old");
    let new_text = take_opt(&mut args, "--new");
    if args.is_empty() || old_text.is_none() || new_text.is_none() {
        eprintln!("usage: keel edit <file> --old <search> --new <replace> [--dry-run] [--json]");
        std::process::exit(2);
    }
    let target_path = &args[0];
    let old = old_text.unwrap();
    let new = new_text.unwrap();

    let target_text = std::fs::read_to_string(target_path)
        .with_context(|| format!("reading target file {target_path}"))?;
    let (modified, quality) = keel_agent::patch::fuzzy_replace(&target_text, &old, &new)?;

    if !dry_run {
        std::fs::write(target_path, &modified)
            .with_context(|| format!("writing edited file {target_path}"))?;
    }

    if json_mode {
        println!(
            "{}",
            serde_json::json!({
                "status": "ok",
                "file": target_path,
                "dry_run": dry_run,
                "quality": quality.to_string(),
            })
        );
    } else {
        println!(
            "{} {target_path} ({quality})",
            if dry_run { "would edit" } else { "edited" },
        );
    }
    Ok(())
}

/// Keel keeps per-project state in `<root>/.keel/` (session recordings with
/// every prompt, checkpoints, the tree cache). A `.gitignore` of `*` inside it
/// keeps all of that out of commits in any repo, without touching the repo's
/// own `.gitignore`. Never overwrites one the person wrote.
fn keep_keel_state_out_of_git(root: &std::path::Path) {
    let dir = root.join(".keel");
    let ignore = dir.join(".gitignore");
    if ignore.exists() {
        return;
    }
    if std::fs::create_dir_all(&dir).is_ok() {
        let _ = std::fs::write(
            &ignore,
            "# Keel Code's local state (session recordings, checkpoints). Not for commits.\n*\n",
        );
    }
}

/// Resolves the workspace (`--root`, else the current directory) and refuses
/// the home folder or `/`: the agent would see shell history, keys and every
/// other project, and Landlock would let the shell write to all of it.
/// Started there by hand in a terminal, Keel asks which project to use instead.
fn workspace_root(root_opt: Option<String>) -> anyhow::Result<std::path::PathBuf> {
    use std::io::IsTerminal;
    let explicit = root_opt.is_some();
    let root = match root_opt {
        Some(r) => std::fs::canonicalize(&r).map_err(|e| anyhow::anyhow!("--root {r}: {e}"))?,
        None => std::env::current_dir()?,
    };
    let home = std::env::var_os("HOME").and_then(|h| std::fs::canonicalize(h).ok());
    let refused =
        |path: &std::path::Path| path == std::path::Path::new("/") || Some(path) == home.as_deref();
    let by_hand = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    if refused(&root) && !explicit && by_hand {
        if let Some(home) = &home {
            if let Some(picked) = tui::pick_workspace(home)? {
                let picked = std::fs::canonicalize(&picked)?;
                if !refused(&picked) {
                    std::env::set_current_dir(&picked)?;
                    eprintln!("keel: working in {}", picked.display());
                    return Ok(picked);
                }
            }
        }
    }
    if refused(&root) {
        anyhow::bail!(
            "refusing to use {} as the workspace: Keel would see your whole {}. \
             cd into a project folder or pass --root <project>.",
            root.display(),
            if root == std::path::Path::new("/") {
                "filesystem"
            } else {
                "home folder (shell history, keys, every project)"
            }
        );
    }
    Ok(root)
}

fn cli_checkpoint(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let json_mode = take_flag(&mut args, "--json");
    let root = workspace_root(root_opt)?;
    let mgr = CheckpointManager::new(root);

    let subcmd = args.first().map(String::as_str).unwrap_or("list");
    match subcmd {
        "save" => {
            let desc = if args.len() > 1 {
                args[1..].join(" ")
            } else {
                "manual checkpoint".into()
            };
            let ckpt = mgr.save(&desc)?;
            if json_mode {
                println!("{}", serde_json::to_string(&ckpt)?);
            } else {
                println!("Saved checkpoint {} ({})", ckpt.id, ckpt.description);
            }
        }
        "restore" => {
            let target = if args.len() > 1 { &args[1] } else { "latest" };
            let rep = mgr.restore(target)?;
            if json_mode {
                println!("{}", serde_json::to_string(&rep)?);
            } else {
                println!(
                    "Restored checkpoint {} (restored {} files, removed {} newly created files)",
                    rep.checkpoint_id, rep.restored_files, rep.removed_files
                );
            }
        }
        "diff" => {
            let target = args.get(1).map(String::as_str);
            let diff_out = mgr.diff(target)?;
            print!("{diff_out}");
        }
        "list" => {
            let list = mgr.list()?;
            if json_mode {
                println!("{}", serde_json::to_string(&list)?);
            } else if list.is_empty() {
                println!("No checkpoints recorded yet.");
            } else {
                println!("Checkpoints ({}):", list.len());
                for c in list {
                    println!(
                        "  - {} [{}] ({})",
                        c.id,
                        c.commit_hash.chars().take(7).collect::<String>(),
                        c.description
                    );
                }
            }
        }
        other => {
            eprintln!(
                "unknown checkpoint subcommand `{other}`. Available: save, restore, diff, list"
            );
            std::process::exit(2);
        }
    }
    Ok(())
}

fn cli_undo(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let json_mode = take_flag(&mut args, "--json");
    let root = workspace_root(root_opt)?;
    let mgr = CheckpointManager::new(root);
    let rep = mgr.undo()?;
    if json_mode {
        println!("{}", serde_json::to_string(&rep)?);
    } else {
        println!(
            "Restored checkpoint {} (restored {} files, removed {} newly created files)",
            rep.checkpoint_id, rep.restored_files, rep.removed_files
        );
    }
    Ok(())
}

fn cli_mcp(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let json_mode = take_flag(&mut args, "--json");
    let root = workspace_root(root_opt)?;

    let subcmd = args.first().map(String::as_str).unwrap_or("list");
    match subcmd {
        "list" => {
            let servers = McpPlugin::load_config(&root);
            if servers.is_empty() {
                if json_mode {
                    println!("[]");
                } else {
                    println!("No MCP servers configured in .keel/mcp.json");
                }
                return Ok(());
            }

            let mut all_tools = Vec::new();
            for (name, cfg) in &servers {
                match McpClient::spawn(name, cfg) {
                    Ok(client) => {
                        for t in client.tools() {
                            all_tools.push(serde_json::json!({
                                "server": name,
                                "name": t.name,
                                "exposed_name": format!("mcp__{}__{}", name, t.name),
                                "description": t.description,
                                "input_schema": t.input_schema,
                            }));
                        }
                    }
                    Err(e) => {
                        eprintln!("warning: failed to connect to MCP server `{name}`: {e:#}");
                    }
                }
            }

            if json_mode {
                println!("{}", serde_json::to_string_pretty(&all_tools)?);
            } else if all_tools.is_empty() {
                println!("No tools exposed by configured MCP servers.");
            } else {
                println!("MCP Tools ({}):", all_tools.len());
                for t in all_tools {
                    println!(
                        "  - {} (server: {}) - {}",
                        t["exposed_name"].as_str().unwrap_or(""),
                        t["server"].as_str().unwrap_or(""),
                        t["description"].as_str().unwrap_or("")
                    );
                }
            }
        }
        "call" => {
            if args.len() < 3 {
                eprintln!("usage: keel mcp call <server> <tool> '<json_arguments>' [--json]");
                std::process::exit(2);
            }
            let server_name = &args[1];
            let tool_name = &args[2];
            let raw_args = if args.len() > 3 { &args[3] } else { "{}" };
            let parsed_args: serde_json::Value = serde_json::from_str(raw_args)
                .with_context(|| format!("parsing JSON arguments `{raw_args}`"))?;

            let servers = McpPlugin::load_config(&root);
            let cfg = servers
                .get(server_name)
                .with_context(|| format!("server `{server_name}` not found in .keel/mcp.json"))?;

            let client = McpClient::spawn(server_name, cfg)?;
            let res = client.call_tool(tool_name, &parsed_args)?;

            if json_mode {
                println!(
                    "{}",
                    serde_json::json!({
                        "status": "ok",
                        "server": server_name,
                        "tool": tool_name,
                        "result": res,
                    })
                );
            } else {
                println!("{res}");
            }
        }
        "test" => {
            if args.len() < 2 {
                eprintln!("usage: keel mcp test <command> [args...]");
                std::process::exit(2);
            }
            let cmd = &args[1];
            let cmd_args = args[2..].to_vec();
            let cfg = McpServerConfig {
                command: cmd.clone(),
                args: cmd_args,
                env: std::collections::HashMap::new(),
            };
            println!("Testing MCP handshake with `{cmd}`...");
            let client = McpClient::spawn("test", &cfg)?;
            println!(
                "Handshake successful! Discovered {} tools:",
                client.tools().len()
            );
            for t in client.tools() {
                println!("  - {}: {}", t.name, t.description.as_deref().unwrap_or(""));
            }
        }
        other => {
            eprintln!("unknown mcp subcommand `{other}`. Available: list, call, test");
            std::process::exit(2);
        }
    }
    Ok(())
}

fn cli_lsp(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let json_mode = take_flag(&mut args, "--json");
    let root = workspace_root(root_opt)?;
    let configs = LspService::load_config(&root);
    let svc = LspService::new(root, configs, true);

    let subcmd = args.first().map(String::as_str).unwrap_or("check");
    match subcmd {
        "check" | "diagnostics" => {
            if args.len() < 2 {
                eprintln!("usage: keel lsp check <file> [--json]");
                std::process::exit(2);
            }
            let file = &args[1];
            let items = svc.check_file(std::path::Path::new(file));
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&items)?);
            } else if items.is_empty() {
                println!("No diagnostics for {file}");
            } else {
                for item in items {
                    println!("{}", item.format_compact());
                }
            }
        }
        "def" | "definition" => {
            if args.len() < 4 {
                eprintln!("usage: keel lsp def <file> <line> <column> [--json]");
                std::process::exit(2);
            }
            let file = &args[1];
            let line: usize = args[2].parse().unwrap_or(1);
            let col: usize = args[3].parse().unwrap_or(1);
            let res = svc.definition(file, line, col)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        "hover" => {
            if args.len() < 4 {
                eprintln!("usage: keel lsp hover <file> <line> <column> [--json]");
                std::process::exit(2);
            }
            let file = &args[1];
            let line: usize = args[2].parse().unwrap_or(1);
            let col: usize = args[3].parse().unwrap_or(1);
            let res = svc.hover(file, line, col)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        other => {
            eprintln!("unknown lsp subcommand `{other}`. Available: check, def, hover");
            std::process::exit(2);
        }
    }
    Ok(())
}

fn cli_memory(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let json_mode = take_flag(&mut args, "--json");
    let root = workspace_root(root_opt)?;
    let persist = EpistemicMemoryPlugin::persist_file(&root);
    let store = EpistemicStore::new(Some(persist));

    let subcmd = args.first().map(String::as_str).unwrap_or("show");
    match subcmd {
        "show" => {
            let state = store.get();
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&state)?);
            } else if state.is_empty() {
                println!("Epistemic working memory is currently empty.");
            } else {
                print!("{}", state.render_markdown());
            }
        }
        "add-fact" => {
            if args.len() < 2 {
                eprintln!("usage: keel memory add-fact \"<fact>\" [--json]");
                std::process::exit(2);
            }
            let fact = args[1..].join(" ");
            store.add_fact(&fact)?;
            if json_mode {
                println!("{}", serde_json::json!({ "status": "ok", "fact": fact }));
            } else {
                println!("Recorded fact: {fact}");
            }
        }
        "set-hypothesis" => {
            if args.len() < 2 {
                eprintln!("usage: keel memory set-hypothesis \"<hypothesis>\" [--json]");
                std::process::exit(2);
            }
            let hyp = args[1..].join(" ");
            store.set_hypothesis(Some(hyp.clone()))?;
            if json_mode {
                println!(
                    "{}",
                    serde_json::json!({ "status": "ok", "hypothesis": hyp })
                );
            } else {
                println!("Updated hypothesis: {hyp}");
            }
        }
        "record-failure" => {
            if args.len() < 3 {
                eprintln!("usage: keel memory record-failure \"<approach>\" \"<reason>\" [--json]");
                std::process::exit(2);
            }
            let approach = &args[1];
            let reason = args[2..].join(" ");
            store.record_failure(approach, &reason)?;
            if json_mode {
                println!(
                    "{}",
                    serde_json::json!({ "status": "ok", "approach": approach, "reason": reason })
                );
            } else {
                println!("Logged failed attempt: {approach} -> {reason}");
            }
        }
        "clear" => {
            store.clear()?;
            if json_mode {
                println!("{}", serde_json::json!({ "status": "ok", "cleared": true }));
            } else {
                println!("Epistemic memory cleared.");
            }
        }
        "graph" => {
            let mermaid_mode = take_flag(&mut args, "--mermaid");
            if json_mode {
                let state = store.get();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "nodes": state.nodes,
                        "edges": state.edges,
                        "mermaid": store.render_mermaid()
                    }))?
                );
            } else if mermaid_mode {
                println!("{}", store.render_mermaid());
            } else {
                let state = store.get();
                println!(
                    "Epistemic Graph ({} nodes, {} edges):",
                    state.nodes.len(),
                    state.edges.len()
                );
                for n in &state.nodes {
                    println!(
                        "  [{}] ({}) {} (confidence: {}%)",
                        n.id,
                        n.category.as_str(),
                        n.statement,
                        n.confidence
                    );
                }
                for e in &state.edges {
                    println!("  {} --[{}]--> {}", e.from, e.relation.as_str(), e.to);
                }
            }
        }
        "link" => {
            if args.len() < 4 {
                eprintln!("usage: keel memory link <from> <to> <relation> [--json]");
                std::process::exit(2);
            }
            let from = &args[1];
            let to = &args[2];
            let rel_str = &args[3];
            let rel = keel_agent::RelationType::from_str_lossy(rel_str);
            let from_id =
                store.add_fact_node(from, keel_agent::FactCategory::ToolObservation, 80, None)?;
            let to_id =
                store.add_fact_node(to, keel_agent::FactCategory::ToolObservation, 80, None)?;
            store.add_edge(&from_id, &to_id, rel)?;
            if json_mode {
                println!(
                    "{}",
                    serde_json::json!({ "status": "ok", "from": from_id, "to": to_id, "relation": rel.as_str() })
                );
            } else {
                println!(
                    "Linked `{from_id}` -> `{to_id}` with relationship `{}`.",
                    rel.as_str()
                );
            }
        }
        "check" => {
            let alerts = store.detect_contradictions();
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&alerts)?);
            } else if alerts.is_empty() {
                println!("✅ Zero contradictions detected in epistemic knowledge graph.");
            } else {
                println!("⚠️ Detected {} contradiction(s):", alerts.len());
                for a in alerts {
                    println!("  - {}", a.reason);
                }
            }
        }
        other => {
            eprintln!(
                "unknown memory subcommand `{other}`. Available: show, add-fact, set-hypothesis, record-failure, graph, link, check, clear"
            );
            std::process::exit(2);
        }
    }
    Ok(())
}

fn cli_handoff(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let sub = if !args.is_empty() {
        args.remove(0)
    } else {
        "ingest".to_string()
    };
    let root = workspace_root(root_opt)?;
    match sub.as_str() {
        "ingest" => {
            use std::io::Read;
            let file_arg = args.first().cloned();
            let raw_json = if let Some(path) = file_arg {
                if path == "-" {
                    let mut s = String::new();
                    std::io::stdin()
                        .take((keel_agent::swarm::MAX_HANDOFF_JSON_BYTES + 1) as u64)
                        .read_to_string(&mut s)?;
                    s
                } else {
                    let p = std::path::Path::new(&path);
                    if !p.is_file() {
                        anyhow::bail!(
                            "handoff file does not exist or is not a regular file: {path}"
                        );
                    }
                    let meta = std::fs::metadata(p)?;
                    if meta.len() > keel_agent::swarm::MAX_HANDOFF_JSON_BYTES as u64 {
                        anyhow::bail!("handoff file exceeds 4MB limit: {path}");
                    }
                    std::fs::read_to_string(&path)
                        .with_context(|| format!("reading handoff file {path}"))?
                }
            } else {
                let mut s = String::new();
                std::io::stdin()
                    .take((keel_agent::swarm::MAX_HANDOFF_JSON_BYTES + 1) as u64)
                    .read_to_string(&mut s)?;
                s
            };
            let envelope = keel_agent::swarm::HandoffEnvelope::from_json_str(&raw_json)?;
            println!(
                "Ingesting handoff envelope from {} (session: {})...",
                envelope.source_harness, envelope.source_conversation_id
            );
            println!("  Goal: {}", envelope.goal);
            println!("  Relevant files: {:?}", envelope.relevant_files);
            println!(
                "  Tasks: {} open / {} completed",
                envelope.open_tasks.len(),
                envelope.completed_tasks.len()
            );

            let epistemic = keel_agent::epistemic::EpistemicStore::new(Some(
                keel_agent::epistemic::EpistemicMemoryPlugin::persist_file(&root),
            ));
            let _ = epistemic.set_hypothesis(Some(envelope.goal.clone()));
            for f in &envelope.relevant_files {
                let _ = epistemic.add_fact(&format!("Relevant file: {f}"));
            }
            if !envelope.context_summary.is_empty() {
                let _ =
                    epistemic.add_fact(&format!("Context summary: {}", envelope.context_summary));
            }
            let _ = epistemic.save_to_file();
            println!("  Epistemic belief state updated in {}", root.display());
            println!(
                "\nSynthesized prompt:\n---\n{}\n---",
                envelope.synth_prompt()
            );
            Ok(())
        }
        "export" => {
            let target_harness = take_opt(&mut args, "--target").unwrap_or_else(|| "helm".into());
            let epistemic = keel_agent::epistemic::EpistemicStore::new(Some(
                keel_agent::epistemic::EpistemicMemoryPlugin::persist_file(&root),
            ));
            let state = epistemic.get();
            let goal = state
                .hypothesis
                .clone()
                .unwrap_or_else(|| "Keel workspace".into());
            let mut relevant_files = Vec::new();
            for f in &state.facts {
                if let Some(p) = f.strip_prefix("Relevant file: ") {
                    relevant_files.push(p.to_string());
                }
            }
            relevant_files.sort();
            let envelope = keel_agent::swarm::HandoffEnvelope {
                source_conversation_id: format!("keel-{}", std::process::id()),
                source_harness: "keel".into(),
                target_harness,
                goal,
                relevant_files,
                open_tasks: Vec::new(),
                completed_tasks: Vec::new(),
                context_summary: state.render_markdown(),
            };
            println!("{}", envelope.to_json_pretty()?);
            Ok(())
        }
        other => {
            eprintln!("unknown handoff subcommand `{other}`. Usage: keel handoff <ingest|export>");
            std::process::exit(2);
        }
    }
}

fn cli_oracle(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let sub = if !args.is_empty() {
        args.remove(0)
    } else {
        "test".to_string()
    };
    let json_mode = take_flag(&mut args, "--json");
    let cmd_opt = take_opt(&mut args, "--cmd");
    let root = workspace_root(root_opt)?;
    let oracle = keel_agent::oracle::DiagnosticOracle::new(
        root,
        cmd_opt,
        keel_agent::oracle::SentinelMode::Warn,
    );
    match sub.as_str() {
        "test" | "run" => {
            let snap = oracle.run_tests()?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&snap)?);
            } else {
                println!(
                    "Oracle test run completed in {}ms: {} total, {} passed, {} failed, {} ignored.",
                    snap.elapsed_ms, snap.total, snap.passed, snap.failed, snap.ignored
                );
                for f in &snap.failures {
                    println!("  ❌ {}", f.name);
                    if let Some(loc) = &f.location {
                        println!("     Location: {loc}");
                    }
                    if let Some(ass) = &f.assertion {
                        println!("     Assertion: {ass}");
                    }
                }
            }
            if snap.counts_unreliable() && !json_mode {
                println!(
                    "No reliable result. Output of the test command:\n{}",
                    snap.raw_output
                );
            }
            if snap.failed > 0 || snap.exit_code != Some(0) {
                std::process::exit(1);
            }
            Ok(())
        }
        "baseline" => {
            let snap = oracle.capture_baseline()?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&snap)?);
            } else {
                println!(
                    "Captured test baseline: {} passed, {} failed across {} tests.",
                    snap.passed, snap.failed, snap.total
                );
            }
            Ok(())
        }
        "diff" => {
            let delta = oracle.check_delta()?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&delta)?);
            } else if delta.is_clean {
                println!("✅ Zero test regressions detected.");
                if !delta.pre_existing_failures.is_empty() {
                    println!(
                        "   (quarantined {} pre-existing failures)",
                        delta.pre_existing_failures.len()
                    );
                }
            } else if let Some(rem) = delta.render_remediation() {
                println!("{rem}");
                std::process::exit(1);
            }
            Ok(())
        }
        other => {
            eprintln!(
                "unknown oracle subcommand `{other}`. Usage: keel oracle <test|baseline|diff> [--cmd \"...\"] [--json]"
            );
            std::process::exit(2);
        }
    }
}

fn cli_symbols(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let sub = if !args.is_empty() && !args[0].starts_with('-') {
        args.remove(0)
    } else {
        "search".to_string()
    };
    let json_mode = take_flag(&mut args, "--json");
    let root = workspace_root(root_opt)?;
    let index = keel_agent::SymbolIndex::new();

    match sub.as_str() {
        "outline" => {
            let file = args.first().cloned().unwrap_or_default();
            if file.is_empty() {
                eprintln!("Usage: keel symbols outline <file> [--json]");
                std::process::exit(2);
            }
            let abs = keel_agent::tools::confine(&root, &file)?;
            let outline = index.outline_file(&abs, &file)?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&outline)?);
            } else {
                print!("{}", keel_agent::render_outline_markdown(&outline));
            }
            Ok(())
        }
        "search" => {
            let query = args.first().cloned().unwrap_or_default();
            if query.is_empty() {
                eprintln!(
                    "Usage: keel symbols search <query> [--path <filter>] [--limit <n>] [--json]"
                );
                std::process::exit(2);
            }
            let path_filter = take_opt(&mut args, "--path");
            let limit = take_opt(&mut args, "--limit")
                .and_then(|v| v.parse().ok())
                .unwrap_or(20);
            let matches = index.search_symbols(&root, &query, path_filter.as_deref(), limit)?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&matches)?);
            } else if matches.is_empty() {
                println!("No symbols found matching `{query}`.");
            } else {
                println!("Symbol Matches for `{query}`:");
                for m in matches {
                    println!(
                        "  [{}] {} (score: {})",
                        m.symbol.kind.as_str(),
                        m.symbol.name,
                        m.score
                    );
                    println!(
                        "    File: {}:{}-{}",
                        m.path, m.symbol.start_line, m.symbol.end_line
                    );
                    println!("    Sig:  {}", m.symbol.signature);
                }
            }
            Ok(())
        }
        "get" => {
            if args.len() < 2 {
                eprintln!("Usage: keel symbols get <file> <symbol_name>");
                std::process::exit(2);
            }
            let file = &args[0];
            let name = &args[1];
            let abs = keel_agent::tools::confine(&root, file)?;
            match index.get_symbol_source(&abs, file, name)? {
                Some((sym, code)) => {
                    println!(
                        "Symbol `{}` ({} L{}-L{}):",
                        sym.name,
                        sym.kind.as_str(),
                        sym.start_line,
                        sym.end_line
                    );
                    println!("{code}");
                }
                None => {
                    eprintln!("Symbol `{name}` not found in `{file}`.");
                    std::process::exit(1);
                }
            }
            Ok(())
        }
        other => {
            eprintln!(
                "unknown symbols subcommand `{other}`. Usage: keel symbols <outline|search|get> ..."
            );
            std::process::exit(2);
        }
    }
}

fn cli_tree(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let sub = if !args.is_empty() && !args[0].starts_with('-') {
        args.remove(0)
    } else {
        "status".to_string()
    };
    let json_mode = take_flag(&mut args, "--json");
    let root = workspace_root(root_opt)?;
    let cp = keel_agent::checkpoint::CheckpointManager::new(root.clone());
    let mut tree = keel_agent::ExplorationTree::load_or_init(&root, &cp)?;

    match sub.as_str() {
        "status" => {
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&tree)?);
            } else {
                println!("Exploration Tree (current: `{}`):", tree.current_id);
                print!("{}", tree.render_ascii());
            }
            Ok(())
        }
        "fork" => {
            let label = args.join(" ");
            let label = if label.is_empty() {
                "Branch".to_string()
            } else {
                label
            };
            let node = tree.fork(&label, &cp)?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&node)?);
            } else {
                println!(
                    "Forked new branch `{}` (node `{}`) from `{}`.",
                    node.label,
                    node.id,
                    node.parent_id.as_deref().unwrap_or("none")
                );
            }
            Ok(())
        }
        "switch" => {
            let node_id = args.first().cloned().unwrap_or_default();
            if node_id.is_empty() {
                eprintln!("Usage: keel tree switch <node_id> [--json]");
                std::process::exit(2);
            }
            let node = tree.switch_to(&node_id, &cp)?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&node)?);
            } else {
                println!(
                    "Switched to node `{}` (\"{}\"). Workspace restored.",
                    node.id, node.label
                );
            }
            Ok(())
        }
        "backtrack" => {
            let parent = tree.backtrack(&cp)?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&parent)?);
            } else {
                println!(
                    "Backtracked to parent node `{}` (\"{}\"). Workspace restored.",
                    parent.id, parent.label
                );
            }
            Ok(())
        }
        "prune" => {
            let node_id = args.first().cloned().unwrap_or_default();
            if node_id.is_empty() {
                eprintln!("Usage: keel tree prune <node_id> [--json]");
                std::process::exit(2);
            }
            let count = tree.prune(&node_id)?;
            if json_mode {
                println!("{}", serde_json::json!({ "pruned_count": count }));
            } else {
                println!("Pruned {count} nodes under `{node_id}`.");
            }
            Ok(())
        }
        "accept" => {
            let node_id = args.first().cloned().unwrap_or_default();
            if node_id.is_empty() {
                eprintln!("Usage: keel tree accept <node_id> [--json]");
                std::process::exit(2);
            }
            let node = tree.accept(&node_id)?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&node)?);
            } else {
                println!(
                    "Accepted node `{}` (\"{}\") as active state.",
                    node.id, node.label
                );
            }
            Ok(())
        }
        other => {
            eprintln!(
                "unknown tree subcommand `{other}`. Usage: keel tree <status|fork|switch|backtrack|prune|accept> ..."
            );
            std::process::exit(2);
        }
    }
}

fn cli_vfs(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let json_mode = take_flag(&mut args, "--json");
    let root = workspace_root(root_opt)?;
    let vfs = TransactionalVfs::new(root, VfsMode::MaterializedCow, true);

    let subcmd = args.first().map(String::as_str).unwrap_or("status");
    match subcmd {
        "status" => {
            let items = vfs.status();
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&items)?);
            } else if items.is_empty() {
                println!("No uncommitted VFS transaction changes.");
            } else {
                for i in items {
                    println!(
                        "  {} [{}] ({}B -> {}B)",
                        i.path, i.status, i.original_bytes, i.staged_bytes
                    );
                }
            }
        }
        "diff" => {
            let d = vfs.diff();
            if json_mode {
                println!("{}", serde_json::json!({ "diff": d }));
            } else if d.is_empty() {
                println!("No diff in active VFS transaction.");
            } else {
                print!("{d}");
            }
        }
        "commit" => {
            let rep = vfs.commit()?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!(
                    "Committed {} file(s) in VFS transaction.",
                    rep.committed_files
                );
            }
        }
        "rollback" => {
            let rep = vfs.rollback()?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!(
                    "Rolled back VFS transaction (restored {} file(s), removed {} newly created file(s)).",
                    rep.restored_files, rep.removed_files
                );
            }
        }
        other => {
            eprintln!(
                "unknown vfs subcommand `{other}`. Available: status, diff, commit, rollback"
            );
            std::process::exit(2);
        }
    }
    Ok(())
}

fn cli_sentinel(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let json_mode = take_flag(&mut args, "--json");
    let mode_opt = take_opt(&mut args, "--mode");
    let tool_opt = take_opt(&mut args, "--tool");
    let root = workspace_root(root_opt)?;

    let sentinel_mode = match mode_opt.as_deref() {
        Some("warn") => StreamingSentinelMode::Warn,
        Some("disabled") => StreamingSentinelMode::Disabled,
        _ => StreamingSentinelMode::Strict,
    };
    let sentinel = StreamingSentinel::new(sentinel_mode);
    let prewarm = PrewarmEngine::new(root);

    let subcmd = args.first().map(String::as_str).unwrap_or("status");
    match subcmd {
        "status" => {
            let metrics = serde_json::json!({
                "sentinel": sentinel.metrics(),
                "prewarm": prewarm.metrics(),
            });
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&metrics)?);
            } else {
                println!("=== Keel Streaming Sentinel ===");
                println!("Mode: {:?}", sentinel.mode());
                println!("Rules active: {}", sentinel.metrics()["rule_count"]);
                println!("Vetoes recorded: {}", sentinel.metrics()["veto_count"]);
                println!(
                    "Prewarm requests: {}",
                    prewarm.metrics()["prewarm_requests"]
                );
                println!("Prewarm cache hits: {}", prewarm.metrics()["cache_hits"]);
            }
            Ok(())
        }
        "check" => {
            let cmd = if args.len() > 1 {
                args[1..].join(" ")
            } else {
                eprintln!("Usage: keel sentinel check <command> [--tool <tool>] [--json]");
                std::process::exit(2);
            };
            let tool = tool_opt.as_deref().unwrap_or("bash");
            let mut fields = std::collections::HashMap::new();
            if tool == "bash" {
                fields.insert("command".into(), cmd.clone());
            } else {
                fields.insert("path".into(), cmd.clone());
            }
            let veto = sentinel.inspect(tool, &fields);
            if json_mode {
                println!(
                    "{}",
                    serde_json::json!({
                        "tool": tool,
                        "target": cmd,
                        "vetoed": veto.is_some(),
                        "veto": veto,
                    })
                );
            } else if let Some(v) = veto {
                println!("\x1b[1;31m[VETO TRIGGERED]\x1b[0m");
                println!("  Category: {:?}", v.category);
                println!("  Pattern: {}", v.matched_pattern);
                println!("  Reason: {}", v.reason);
            } else {
                println!("\x1b[1;32m[ALLOWED]\x1b[0m No sentinel veto triggered for `{cmd}`.");
            }
            Ok(())
        }
        "rules" => {
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&sentinel.metrics())?);
            } else {
                println!("Built-in Sentinel Rules:");
                println!("  1. Destructive Shell Removal (rm -rf /, mkfs, dd if=/dev, forkbomb)");
                println!("  2. Force Branch Push (git push --force origin main/master)");
                println!("  3. Credential Scraping (cat ~/.ssh, /etc/shadow, ~/.aws)");
                println!("  4. Path Traversal Escapes (../../.., /etc/passwd)");
                println!("  5. Protected Repository Structures (.git/objects, refs, HEAD)");
            }
            Ok(())
        }
        other => {
            eprintln!(
                "unknown sentinel subcommand `{other}`. Usage: keel sentinel <status|check|rules> ..."
            );
            std::process::exit(2);
        }
    }
}

fn cli_replay(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let json_mode = take_flag(&mut args, "--json");
    let turn_opt = take_opt(&mut args, "--turn").and_then(|s| s.parse::<usize>().ok());
    let step_opt = take_opt(&mut args, "--step").and_then(|s| s.parse::<usize>().ok());
    let new_sid_opt = take_opt(&mut args, "--new-session");
    let root = workspace_root(root_opt)?;

    let engine = ReplayEngine::new(&root);
    let cp = CheckpointManager::new(root.clone());

    let subcmd = args.first().map(String::as_str).unwrap_or("list");
    match subcmd {
        "list" => {
            let recordings = engine.list_recordings()?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&recordings)?);
            } else if recordings.is_empty() {
                println!("No session recordings found in .keel/recordings.");
            } else {
                println!(
                    "Recorded Sessions ({}) in {}:",
                    recordings.len(),
                    engine.recordings_dir().display()
                );
                for r in recordings {
                    println!(
                        "  - {} [{}] {} turn(s), {} step(s), status: {} ({}ms)",
                        r.session_id,
                        r.model,
                        r.total_turns,
                        r.total_steps,
                        r.last_status,
                        r.duration_ms
                    );
                    if !r.modified_files.is_empty() {
                        println!("    modified: {}", r.modified_files.join(", "));
                    }
                }
            }
            Ok(())
        }
        "info" => {
            let sid = if args.len() > 1 {
                &args[1]
            } else {
                eprintln!("Usage: keel replay info <session_id> [--json]");
                std::process::exit(2);
            };
            let sess = engine.load_session(sid)?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&sess)?);
            } else {
                println!("=== Session Recording: {} ===", sess.session_id);
                println!("Model: {}", sess.model);
                println!("Workspace: {}", sess.workspace_root.display());
                println!("Total Turns: {}", sess.total_turns());
                println!("Total Steps: {}", sess.total_steps());
                println!("Duration: {}ms", sess.duration_ms());
                println!("User Prompts:");
                for (i, p) in sess.user_prompts().iter().enumerate() {
                    println!("  {}. \"{}\"", i + 1, p);
                }
                let mods = sess.modified_files();
                if !mods.is_empty() {
                    println!("Files Touched: {}", mods.join(", "));
                }
            }
            Ok(())
        }
        "inspect" => {
            let sid = if args.len() > 1 {
                &args[1]
            } else {
                eprintln!("Usage: keel replay inspect <session_id> [--turn T] [--step S] [--json]");
                std::process::exit(2);
            };
            let turn_idx = turn_opt.unwrap_or(0);
            let step_idx = step_opt.unwrap_or(0);
            let step = engine.inspect_step(sid, turn_idx, step_idx)?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&step)?);
            } else {
                println!(
                    "=== Step Inspection: {} (Turn {}, Step {}) ===",
                    sid, turn_idx, step_idx
                );
                if let Some(ref th) = step.thinking {
                    println!("Thinking: {}", th);
                }
                println!("Response: {}", step.response_text);
                println!("Checkpoint ID: {:?}", step.checkpoint_id);
                println!("Tool Calls ({}):", step.tool_calls.len());
                for (c, r) in step.tool_calls.iter().zip(&step.tool_results) {
                    println!("  - `{}` ({}) -> result len: {}", c.name, c.args, r.1.len());
                }
            }
            Ok(())
        }
        "restore" => {
            let sid = if args.len() > 1 {
                &args[1]
            } else {
                eprintln!("Usage: keel replay restore <session_id> [--turn T] [--step S] [--json]");
                std::process::exit(2);
            };
            let turn_idx = turn_opt.unwrap_or(0);
            let step_idx = step_opt.unwrap_or(0);
            let rep = engine.restore_step(sid, turn_idx, step_idx, &cp)?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!(
                    "Workspace restored to session `{}` at Turn {}, Step {} (checkpoint `{}`). Restored {} file(s).",
                    sid, turn_idx, step_idx, rep.restored_checkpoint_id, rep.restored_files_count
                );
            }
            Ok(())
        }
        "fork" => {
            let sid = if args.len() > 1 {
                &args[1]
            } else {
                eprintln!(
                    "Usage: keel replay fork <session_id> [--turn T] [--step S] [--new-session <id>] [--json]"
                );
                std::process::exit(2);
            };
            let turn_idx = turn_opt.unwrap_or(0);
            let step_idx = step_opt.unwrap_or(0);
            let ts = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0);
            let new_sid = new_sid_opt.unwrap_or_else(|| format!("fork-{ts}"));
            let rep = engine.fork_step(sid, turn_idx, step_idx, &new_sid, &cp)?;
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!(
                    "Forked session `{}` into `{}` from Turn {}, Step {} (restored checkpoint `{}`). Conversation history primed with {} message(s).",
                    sid, rep.new_session_id, turn_idx, step_idx, rep.checkpoint_id, rep.conversation_length
                );
            }
            Ok(())
        }
        other => {
            eprintln!(
                "unknown replay subcommand `{other}`. Usage: keel replay <list|info|inspect|restore|fork> ..."
            );
            std::process::exit(2);
        }
    }
}

fn cli_repomap(mut args: Vec<String>, root_opt: Option<String>) -> anyhow::Result<()> {
    let max_tokens: usize = take_opt(&mut args, "--max-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);
    let focus_opt = take_opt(&mut args, "--focus");
    let json_mode = take_flag(&mut args, "--json");
    let root = workspace_root(root_opt)?;

    let map = RepoMap::discover(&root);
    let focus_vec: Option<Vec<String>> = focus_opt.map(|f| {
        f.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });

    if json_mode {
        let mut top_files: Vec<_> = map
            .ranks
            .iter()
            .map(|(path, &rank)| json!({ "path": path, "rank": rank }))
            .collect();
        top_files.sort_by(|a, b| {
            b["rank"]
                .as_f64()
                .unwrap_or(0.0)
                .partial_cmp(&a["rank"].as_f64().unwrap_or(0.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "nodeCount": map.graph.node_count(),
                "topFiles": top_files,
            }))?
        );
    } else {
        let rendered = map.render(max_tokens, focus_vec.as_deref());
        println!("{rendered}");
    }
    Ok(())
}

fn cli_subagent(
    prompt: &str,
    role_str: Option<&str>,
    steps_opt: Option<usize>,
    root: &std::path::Path,
    llm: Arc<dyn Llm>,
    landlock_enabled: bool,
    json_mode: bool,
) -> anyhow::Result<()> {
    if prompt.trim().is_empty() {
        eprintln!(
            "usage: keel subagent \"<prompt>\" [--role researcher|navigator|auditor] [--steps N] [--json]"
        );
        std::process::exit(2);
    }
    let role = role_str
        .map(SubagentRole::from_str_lossy)
        .unwrap_or(SubagentRole::Researcher);
    let max_steps = steps_opt.unwrap_or(8).clamp(1, 20);

    let report = run_subagent(root, llm, prompt, role, max_steps, landlock_enabled, None)?;

    if json_mode {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("=== Subagent Report ({:?}) ===", report.role);
        println!("Prompt: {}", report.prompt);
        println!("Steps Taken: {}", report.steps_taken);
        let tools_str = if report.tools_called.is_empty() {
            "none".to_string()
        } else {
            report.tools_called.join(", ")
        };
        println!("Tools Called: {}", tools_str);
        println!(
            "Status: {}",
            if report.success { "success" } else { "failed" }
        );
        println!("----------------------------------------");
        println!("{}", report.answer);
    }

    Ok(())
}

fn main() -> anyhow::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();

    if take_flag(&mut args, "--help") || take_flag(&mut args, "-h") {
        print!("{}", help_text(&args).unwrap_or_else(|| SHORT_HELP.into()));
        return Ok(());
    }
    if args.first().is_some_and(|a| a == "help") {
        if let Some(text) = help_text(&args) {
            print!("{text}");
            return Ok(());
        }
    }
    if args == ["doctor"] {
        std::process::exit(i32::from(doctor::run() > 0));
    }
    if take_flag(&mut args, "--version") || take_flag(&mut args, "-V") || args == ["version"] {
        println!("keel {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    if update::is_update_command(&args) {
        return update::run(&args[1..]);
    }

    let root_opt = take_opt(&mut args, "--root");

    if args.first().map(String::as_str) == Some("patch") {
        args.remove(0);
        return cli_patch(args);
    }
    if args.first().map(String::as_str) == Some("edit") {
        args.remove(0);
        return cli_edit(args);
    }
    if args.first().map(String::as_str) == Some("checkpoint") {
        args.remove(0);
        return cli_checkpoint(args, root_opt);
    }
    if args.first().map(String::as_str) == Some("undo") {
        args.remove(0);
        return cli_undo(args, root_opt);
    }
    if args.first().map(String::as_str) == Some("mcp") {
        args.remove(0);
        return cli_mcp(args, root_opt);
    }
    if args.first().map(String::as_str) == Some("lsp") {
        args.remove(0);
        return cli_lsp(args, root_opt);
    }
    if args.first().map(String::as_str) == Some("vfs") {
        args.remove(0);
        return cli_vfs(args, root_opt);
    }
    if args.first().map(String::as_str) == Some("memory") {
        args.remove(0);
        return cli_memory(args, root_opt);
    }
    if args.first().map(String::as_str) == Some("handoff") {
        args.remove(0);
        return cli_handoff(args, root_opt);
    }
    if args.first().map(String::as_str) == Some("oracle") {
        args.remove(0);
        return cli_oracle(args, root_opt);
    }
    if args.first().map(String::as_str) == Some("symbols") {
        args.remove(0);
        return cli_symbols(args, root_opt);
    }
    if args.first().map(String::as_str) == Some("tree") {
        args.remove(0);
        return cli_tree(args, root_opt);
    }
    if args.first().map(String::as_str) == Some("sentinel") {
        args.remove(0);
        return cli_sentinel(args, root_opt);
    }
    if args.first().map(String::as_str) == Some("replay") {
        args.remove(0);
        return cli_replay(args, root_opt);
    }
    if args.first().map(String::as_str) == Some("repomap") {
        args.remove(0);
        return cli_repomap(args, root_opt);
    }

    let literal_tail = args::split_literal_tail(&mut args);
    let mut interactive = take_flag(&mut args, "-i") || take_flag(&mut args, "--interactive");
    if args.first().map(String::as_str) == Some("repl") {
        args.remove(0);
        interactive = true;
    }
    if args.first().map(String::as_str) == Some("run") {
        args.remove(0);
    }

    let yolo = take_flag(&mut args, "--yolo");
    let allow_protected = take_flag(&mut args, "--allow-protected");
    let show_diff = take_flag(&mut args, "--diff");
    let read_only = take_flag(&mut args, "--read-only");
    let shadow_vfs = take_flag(&mut args, "--shadow");
    let safety_mode_opt = take_opt(&mut args, "--safety-mode");
    let no_sandbox = take_flag(&mut args, "--no-sandbox");
    let sandbox_allow_read: Vec<std::path::PathBuf> =
        take_all_opts(&mut args, "--sandbox-allow-read")
            .into_iter()
            .map(std::path::PathBuf::from)
            .collect();
    let sandbox_allow_write: Vec<std::path::PathBuf> =
        take_all_opts(&mut args, "--sandbox-allow-write")
            .into_iter()
            .map(std::path::PathBuf::from)
            .collect();
    let no_toolchains = take_flag(&mut args, "--no-toolchains");
    let max_context_tokens: Option<usize> = take_opt(&mut args, "--max-context-tokens")
        .or_else(|| std::env::var("KEEL_MAX_CONTEXT_TOKENS").ok())
        .and_then(|s| s.parse().ok());
    let keep_recent_turns: usize = take_opt(&mut args, "--compaction-keep-turns")
        .or_else(|| std::env::var("KEEL_COMPACTION_KEEP_TURNS").ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let dump_config = take_flag(&mut args, "--dump-config");
    let json_mode = take_flag(&mut args, "--json");
    let acp_mode = take_flag(&mut args, "--acp");
    let auto_rollback = take_flag(&mut args, "--auto-rollback");
    let mcp_server_opts = take_all_opts(&mut args, "--mcp-server");
    let mut log_opt = take_opt(&mut args, "--log");
    let resume_opt = take_opt(&mut args, "--resume");
    let verify_cmd = take_opt(&mut args, "--verify");
    let cfg = load_cli_config().inspect_err(|error| {
        if json_mode {
            println!(
                "{}",
                json!({"type":"done","status":"error","error":format!("{error:#}")})
            );
        }
    })?;
    let env_non_empty = |k: &str| {
        std::env::var(k)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let model_opt = take_opt(&mut args, "--model")
        .or_else(|| env_non_empty("KEEL_MODEL"))
        .or(cfg.model);
    let base_url_opt = take_opt(&mut args, "--base-url")
        .or_else(|| env_non_empty("KEEL_BASE_URL"))
        .or(cfg.base_url);
    let api_key_opt = take_opt(&mut args, "--api-key")
        .or_else(|| env_non_empty("KEEL_API_KEY"))
        .or_else(|| env_non_empty("DEEPSEEK_API_KEY"))
        .or(cfg.api_key);
    let (local_model_cfg, llama_server_cfg) = (cfg.local_model, cfg.llama_server);

    let runs: usize = take_opt(&mut args, "--runs")
        .and_then(|r| r.parse().ok())
        .unwrap_or(1);
    let candidates_opt: usize = take_opt(&mut args, "--candidates")
        .and_then(|c| c.parse().ok())
        .unwrap_or(2);
    let cascade_model_opt =
        take_opt(&mut args, "--cascade").or_else(|| std::env::var("KEEL_CASCADE_MODEL").ok());
    let subagent_model_opt =
        take_opt(&mut args, "--subagent-model").or_else(|| env_non_empty("KEEL_SUBAGENT_MODEL"));
    let subagent_base_url_opt = take_opt(&mut args, "--subagent-base-url")
        .or_else(|| env_non_empty("KEEL_SUBAGENT_BASE_URL"));
    let apply_winner = take_flag(&mut args, "--apply");
    let handoff_opt = take_opt(&mut args, "--handoff");
    let sentinel_opt = take_opt(&mut args, "--sentinel");
    let listen_opt = take_opt(&mut args, "--listen");
    let socket_opt = take_opt(&mut args, "--socket");
    let auth_token_opt =
        take_opt(&mut args, "--auth-token").or_else(|| std::env::var("KEEL_DAEMON_TOKEN").ok());
    let role_opt = take_opt(&mut args, "--role");
    let steps_opt: Option<usize> = take_opt(&mut args, "--steps").and_then(|s| s.parse().ok());
    let profile_opt = take_opt(&mut args, "--profile")
        .or_else(|| env_non_empty("KEEL_PROFILE"))
        .or(cfg.profile);
    let plugin_profile = PluginProfile::resolve(profile_opt.as_deref(), cfg.plugins.as_deref())
        .inspect_err(|error| {
            if json_mode {
                println!(
                    "{}",
                    json!({"type":"done","status":"error","error":format!("{error:#}")})
                );
            }
        })?;
    let tui_mode = args.first().map(String::as_str) == Some("tui");
    if tui_mode {
        args.remove(0);
    }
    // `keel resume` alone; "resume the refactor" is a task.
    let resume_last = args == ["resume"]
        && literal_tail.is_empty()
        && !interactive
        && !json_mode
        && !acp_mode
        && resume_opt.is_none();
    if resume_last {
        args.clear();
    }
    let tui_mode = tui_mode || resume_last;
    // `keel` typed by hand with nothing else opens the cockpit, not the bare
    // line REPL (still `keel repl` / `-i`). Pipes and scripts are unchanged.
    let tui_mode = tui_mode || {
        use std::io::IsTerminal;
        args.is_empty()
            && literal_tail.is_empty()
            && !interactive
            && !json_mode
            && !acp_mode
            && !dump_config
            && resume_opt.is_none()
            && handoff_opt.is_none()
            && verify_cmd.is_none()
            && std::io::stdin().is_terminal()
            && std::io::stdout().is_terminal()
    };
    let daemon_mode = args.first().map(String::as_str) == Some("daemon");
    if daemon_mode {
        args.remove(0);
    }
    let subagent_mode = args.first().map(String::as_str) == Some("subagent");
    if subagent_mode {
        args.remove(0);
    }
    let speculate_mode = args.first().map(String::as_str) == Some("speculate");
    if speculate_mode {
        args.remove(0);
    }
    let bench_mode = args.first().map(String::as_str) == Some("bench");
    if bench_mode {
        args.remove(0);
    }
    let any_mode =
        daemon_mode || subagent_mode || speculate_mode || bench_mode || tui_mode || acp_mode;
    if let Err(msg) = args::validate_remaining(&args).and_then(|()| {
        if any_mode || interactive || !literal_tail.is_empty() {
            Ok(())
        } else {
            args::check_subcommand_typo(&args)
        }
    }) {
        eprintln!("error: {msg}\n\nrun `keel --help` for usage");
        std::process::exit(2);
    }
    // `keel desktop` typed by hand: ask before starting a model for one word.
    if !any_mode && !interactive && literal_tail.is_empty() && !json_mode {
        use std::io::IsTerminal;
        if let Some(word) = args::lone_unknown_word(&args) {
            if std::io::stdin().is_terminal() && std::io::stderr().is_terminal() {
                eprint!("{}", args::lone_word_question(word));
                let mut answer = String::new();
                let _ = std::io::stdin().read_line(&mut answer);
                if !matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
                    std::process::exit(2);
                }
            }
        }
    }
    args.extend(literal_tail);
    let mut prompt = args.join(" ");

    let cancel = keel_agent::CancelToken::new();
    let explicit_log_opt = log_opt.clone();
    let acp_boot = if acp_mode && !dump_config {
        match acp_wait_for_first_prompt(&cancel, root_opt.as_deref(), explicit_log_opt.as_deref())?
        {
            Some(boot) => Some(boot),
            None => return Ok(()),
        }
    } else {
        None
    };

    let mut needs_project_pick = false;
    let root = if let Some(ref boot) = acp_boot {
        boot.first_root.clone()
    } else if bench_mode {
        std::env::temp_dir()
    } else if tui_mode && root_opt.is_none() {
        let cwd = std::env::current_dir()?;
        let home = std::env::var_os("HOME").and_then(|h| std::fs::canonicalize(h).ok());
        let refused = cwd == std::path::Path::new("/") || Some(cwd.as_path()) == home.as_deref();
        if refused {
            needs_project_pick = true;
            cwd
        } else {
            workspace_root(None)?
        }
    } else {
        workspace_root(root_opt).inspect_err(|error| {
            if json_mode {
                println!(
                    "{}",
                    json!({"type":"done","status":"error","error":format!("{error:#}")})
                );
            }
        })?
    };
    if let Some(ref boot) = acp_boot {
        log_opt = Some(boot.first_log.clone());
    }
    let resume_session = if resume_last {
        anyhow::ensure!(
            !needs_project_pick,
            "`keel resume` continues the last session from a project folder. Go to it first: cd <project>"
        );
        Some(tui::last_session_in(&root).with_context(|| {
            format!(
                "no earlier session is known for {}. Sessions from before this keel version did not note their folder; open those from the log book in `keel tui`",
                root.display()
            )
        })?)
    } else {
        None
    };
    if !bench_mode && !needs_project_pick {
        keep_keel_state_out_of_git(&root);
    }

    // Validate before mounting plugins, creating logs, or making model calls.
    // Explicit resume must never silently turn into a fresh conversation.
    let resumed_history = if !any_mode && !dump_config {
        resume_opt.as_ref().map(|path| {
            let result = SessionLog::read_history(path).and_then(|messages| {
                anyhow::ensure!(!messages.is_empty(), "session contains no conversation messages");
                Ok(messages)
            });
            result.map_err(|error| {
                let message = format!("Cannot resume session from {path}: {error:#}. The original log was not modified. Choose a valid session or omit --resume to start fresh.");
                if json_mode { println!("{}", json!({"type":"done","status":"error","error":message})); }
                anyhow::anyhow!(message)
            })
        }).transpose()?
    } else {
        None
    };

    if log_opt.is_none() {
        if let Some(r) = &resume_opt {
            log_opt = Some(r.clone());
        } else if let Ok(home) = std::env::var("HOME") {
            let ts = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0);
            let dir = format!("{home}/.keel/sessions");
            keel_agent::retention::prune_oldest(
                std::path::Path::new(&dir),
                "jsonl",
                199,
                512 * 1024 * 1024,
                None,
            );
            log_opt = Some(format!("{dir}/session-{ts}.jsonl"));
        }
    }

    // Nothing chosen and nothing running: start a local model for this session
    // (bench and daemon modes manage their own models).
    let mut model_opt = model_opt;
    let mut base_url_opt = base_url_opt;
    let mut _local_server = None;
    let nothing_chosen = model_opt.is_none()
        && base_url_opt.is_none()
        && api_key_opt.as_deref().is_none_or(|k| k.trim().is_empty());
    if nothing_chosen
        && !dump_config
        && !bench_mode
        && !daemon_mode
        && probe_local_server(None).is_none()
    {
        let model = local_model_cfg
            .map(std::path::PathBuf::from)
            .or_else(pick_local_model);
        let server = llama_server_cfg
            .map(std::path::PathBuf::from)
            .or_else(find_llama_server);
        if let (Some(model), Some(server)) = (model, server) {
            let started = LocalModelServer::start(&server, &model).inspect_err(|error| {
                if json_mode {
                    println!(
                        "{}",
                        json!({"type":"done","status":"error","error":format!("{error:#}")})
                    );
                }
                if let Some(ref boot) = acp_boot {
                    boot.send_first_prompt_error(error);
                }
            })?;
            model_opt = Some(started.model_id.clone());
            base_url_opt = Some(started.base_url.clone());
            _local_server = Some(started);
        }
    }

    let (model_name, base_url) = match resolve_provider_settings(
        model_opt,
        base_url_opt,
        api_key_opt.as_deref(),
        dump_config,
    ) {
        Ok(pair) => pair,
        Err(_) if tui_mode => (
            "bonsai-9b".to_string(),
            "http://127.0.0.1:8080/v1".to_string(),
        ),
        Err(error) => {
            if json_mode {
                println!(
                    "{}",
                    json!({"type":"done","status":"error","error":format!("{error:#}")})
                );
            }
            if let Some(ref boot) = acp_boot {
                boot.send_first_prompt_error(&error);
            }
            return Err(error);
        }
    };

    if tui_mode {
        return tui::run(tui::Config {
            root,
            needs_project_pick,
            model: model_name,
            base_url,
            api_key: api_key_opt,
            yolo,
            read_only,
            safety_mode: safety_mode_opt,
            shadow_vfs,
            no_sandbox,
            allow_protected,
            thinking: std::env::var("KEEL_THINKING").ok(),
            steps: steps_opt,
            max_context_tokens,
            prompt: (!prompt.trim().is_empty()).then_some(prompt),
            resume: resume_session,
        });
    }

    let streaming_sentinel = Arc::new(StreamingSentinel::default());
    let prewarm_engine = Arc::new(PrewarmEngine::new(root.clone()));

    let primary_llm: Arc<dyn Llm> = Arc::new(OpenAiCompat {
        base_url: base_url.clone(),
        api_key: api_key_opt.clone(),
        model: model_name.clone(),
        enable_thinking: std::env::var("KEEL_THINKING").ok().map(|v| v != "0"),
        thinking_budget: thinking_budget_from_env(),
        sentinel: Some(streaming_sentinel.clone()),
        prewarm: (!bench_mode).then_some(prewarm_engine.clone()),
        cancel: Some(cancel.clone()),
    });
    let llm: Arc<dyn Llm> = if let Some(frontier_model) = cascade_model_opt {
        let frontier: Arc<dyn Llm> = Arc::new(OpenAiCompat {
            base_url: std::env::var("KEEL_CASCADE_URL")
                .unwrap_or_else(|_| "https://api.deepseek.com".into()),
            api_key: api_key_opt.clone(),
            model: frontier_model,
            enable_thinking: Some(true),
            thinking_budget: thinking_budget_from_env(),
            sentinel: Some(streaming_sentinel.clone()),
            prewarm: (!bench_mode).then_some(prewarm_engine.clone()),
            cancel: Some(cancel.clone()),
        });
        Arc::new(CascadeProvider::new(primary_llm, frontier, 2))
    } else {
        primary_llm
    };
    if bench_mode {
        return bench::run(llm, args.first().map(String::as_str), runs, json_mode);
    }
    if subagent_mode {
        return cli_subagent(
            &prompt,
            role_opt.as_deref(),
            steps_opt,
            &root,
            llm,
            !no_sandbox,
            json_mode,
        );
    }
    if let Some(path) = handoff_opt {
        use std::io::Read;
        let raw_json = if path == "-" {
            let mut s = String::new();
            std::io::stdin()
                .take((keel_agent::swarm::MAX_HANDOFF_JSON_BYTES + 1) as u64)
                .read_to_string(&mut s)?;
            s
        } else {
            let p = std::path::Path::new(&path);
            if !p.is_file() {
                anyhow::bail!("handoff file does not exist or is not a regular file: {path}");
            }
            let meta = std::fs::metadata(p)?;
            if meta.len() > keel_agent::swarm::MAX_HANDOFF_JSON_BYTES as u64 {
                anyhow::bail!("handoff file exceeds 4MB limit: {path}");
            }
            std::fs::read_to_string(&path)
                .with_context(|| format!("reading handoff file {path}"))?
        };
        let envelope = keel_agent::swarm::HandoffEnvelope::from_json_str(&raw_json)?;
        if prompt.trim().is_empty() {
            prompt = envelope.synth_prompt();
        }
        let epistemic = keel_agent::epistemic::EpistemicStore::new(Some(
            keel_agent::epistemic::EpistemicMemoryPlugin::persist_file(&root),
        ));
        let _ = epistemic.set_hypothesis(Some(envelope.goal.clone()));
        for f in &envelope.relevant_files {
            let _ = epistemic.add_fact(&format!("Relevant file: {f}"));
        }
        if !envelope.context_summary.is_empty() {
            let _ = epistemic.add_fact(&format!("Context summary: {}", envelope.context_summary));
        }
        let _ = epistemic.save_to_file();
    }
    if daemon_mode {
        let policy = if yolo {
            ApprovalPolicy::Yolo
        } else if read_only {
            ApprovalPolicy::ReadOnly
        } else {
            safety_mode_opt
                .or_else(|| std::env::var("KEEL_SAFETY_MODE").ok())
                .map(|s| ApprovalPolicy::from_str_lossy(&s))
                .unwrap_or(ApprovalPolicy::Standard)
        };
        let cfg = DaemonConfig {
            root,
            policy,
            landlock_enabled: !no_sandbox,
            vfs_mode: if shadow_vfs {
                VfsMode::ShadowMemory
            } else {
                VfsMode::MaterializedCow
            },
            verify_command: verify_cmd,
            sandbox_allow_read,
            sandbox_allow_write,
            discover_toolchains: !no_toolchains,
            max_context_tokens,
            keep_recent_turns: Some(keep_recent_turns),
        };
        if let Some(addr) = listen_opt {
            return keel_agent::daemon::serve_acp_tcp(&addr, cfg, llm, auth_token_opt);
        }
        #[cfg(unix)]
        if let Some(sock_path) = socket_opt {
            return keel_agent::daemon::serve_acp_unix(
                std::path::Path::new(&sock_path),
                cfg,
                llm,
                auth_token_opt,
            );
        }
        #[cfg(not(unix))]
        if let Some(_) = socket_opt {
            anyhow::bail!("Unix domain sockets are not supported on this platform");
        }
        let stdin = std::io::stdin();
        let reader = std::io::BufReader::new(stdin.lock());
        let writer = Box::new(std::io::stdout());
        return keel_agent::daemon::serve_acp_with_auth(reader, writer, cfg, llm, auth_token_opt);
    }
    if speculate_mode {
        if prompt.trim().is_empty() {
            eprintln!(
                "usage: keel speculate \"<prompt>\" [--candidates N] [--verify \"<cmd>\"] [--apply] [--json]"
            );
            std::process::exit(2);
        }
        let engine = SpeculationEngine {
            config: SpeculationConfig {
                root,
                candidates: candidates_opt,
                max_steps: 20,
                verify_command: verify_cmd,
                apply_winner: apply_winner || yolo,
                landlock_enabled: !no_sandbox,
            },
            llm,
        };
        let rep = engine.run(&prompt)?;
        if json_mode {
            println!("{}", serde_json::to_string_pretty(&rep)?);
        } else {
            println!(
                "Speculation complete ({} candidates, winner: {:?}, applied: {}):",
                rep.candidates_run, rep.winner_id, rep.applied_to_workspace
            );
            for c in &rep.candidates {
                println!(
                    "  [Candidate #{}] verified={} steps={} time={}ms files={:?}",
                    c.candidate_id, c.verification_passed, c.steps, c.elapsed_ms, c.modified_files
                );
            }
        }
        return Ok(());
    }
    let session = log_opt
        .as_ref()
        .map(|path| SessionLog::file(path).with_root(&root))
        .unwrap_or_else(SessionLog::none);
    let acp_state = acp_boot
        .as_ref()
        .map(|b| b.state.clone())
        .or_else(|| acp_mode.then(|| Arc::new(AcpState::new())));
    let approver: Arc<dyn Approver> = if yolo {
        Arc::new(AllowAll)
    } else if read_only {
        Arc::new(ReadOnly)
    } else {
        let policy = safety_mode_opt
            .or_else(|| std::env::var("KEEL_SAFETY_MODE").ok())
            .map(|s| ApprovalPolicy::from_str_lossy(&s))
            .unwrap_or(ApprovalPolicy::Standard);
        if let Some(ref st) = acp_state {
            Arc::new(AcpApprover::new(policy, st.clone()))
        } else {
            Arc::new(InteractiveApprover::new(policy, json_mode))
        }
    };

    // Size compaction to the model's real window when a local server says it.
    let max_context_tokens = max_context_tokens
        .or_else(|| keel_agent::compaction::probe_context_window(&base_url, &model_name));
    let context_window =
        max_context_tokens.unwrap_or_else(|| ContextBudget::default().max_context_tokens);

    // Everything is mounted as a plugin onto the kernel Context.
    let ctx = Context::new();
    if let Some(ref st) = acp_state {
        ctx.mount(&AcpEventSink(st.clone()));
    } else if json_mode {
        ctx.mount(&JsonPrinter);
        if !dump_config {
            println!(
                "{}",
                json!({"type":"capabilities","approval_protocol":"stdio-line-v1","stop_protocol":if cfg!(unix) {Some("sigint-shell-v1")} else {None},"sandbox":keel_agent::sandbox::platform_sandbox_kind(),"context_window":context_window})
            );
            let _ = std::io::stdout().flush();
        }
    } else {
        ctx.mount(&Printer);
        ctx.mount(&TurnSummaryPrinter);
    }
    keel_agent::interrupt::install_sigint_cancel(&cancel);
    let _p_cancel = ctx.mount(&keel_agent::CancelTokenPlugin(cancel.clone()));
    let _p_llm = ctx.mount(&LlmPlugin(llm));
    let _p_approver = ctx.mount(&ApproverPlugin(approver));
    let _p_log = ctx.mount(&SessionLogPlugin(session));
    let _p_vfs = ctx.mount(&VfsPlugin {
        root: root.clone(),
        mode: if shadow_vfs {
            VfsMode::ShadowMemory
        } else {
            VfsMode::MaterializedCow
        },
        persist: !shadow_vfs,
    });
    let _p_landlock = ctx.mount(&LandlockPlugin {
        workspace: root.clone(),
        enabled: !no_sandbox,
        extra_read_paths: sandbox_allow_read,
        extra_write_paths: sandbox_allow_write,
        discover_toolchains: !no_toolchains,
    });
    let _p_tools = ctx.mount(&BuiltinToolsPlugin {
        root: root.clone(),
        landlock_enabled: !no_sandbox,
        allow_protected,
    });
    let _p_guard = ctx.mount(&RepeatToolReminderPlugin::default());
    let _p_breaker = ctx.mount(&EnvironmentCircuitBreakerPlugin::default());
    let _p_pruner = ctx.mount(&ToolResultPrunerPlugin::default());
    let budget = match max_context_tokens {
        Some(max_tok) => ContextBudget::builder()
            .max_context_tokens(max_tok)
            .compaction_threshold_tokens(((max_tok as f32) * 0.75) as usize)
            .target_tokens(((max_tok as f32) * 0.50) as usize)
            .keep_recent_turns(keep_recent_turns)
            .build(),
        None => ContextBudget::builder()
            .keep_recent_turns(keep_recent_turns)
            .build(),
    };
    let _p_compactor = ctx.mount(&AdaptiveCompactorPlugin::new(
        AdaptiveCompactor::with_default_summarizer(budget),
    ));
    let _p_ws = ctx.mount(&WorkspaceContextPlugin { root: root.clone() });
    let _p_plan = (plugin_profile.has("plan") || verify_cmd.is_some()).then(|| {
        ctx.mount(&PlanPlugin {
            root: root.clone(),
            verify_command: verify_cmd.clone(),
        })
    });
    let _p_subagent_llm =
        (subagent_model_opt.is_some() || subagent_base_url_opt.is_some()).then(|| {
            let worker_llm: Arc<dyn Llm> = Arc::new(OpenAiCompat {
                base_url: subagent_base_url_opt
                    .clone()
                    .unwrap_or_else(|| base_url.clone()),
                api_key: api_key_opt.clone(),
                model: subagent_model_opt
                    .clone()
                    .unwrap_or_else(|| model_name.clone()),
                enable_thinking: std::env::var("KEEL_SUBAGENT_THINKING")
                    .or_else(|_| std::env::var("KEEL_THINKING"))
                    .ok()
                    .map(|v| v != "0"),
                thinking_budget: thinking_budget_from_env(),
                sentinel: None,
                prewarm: None,
                cancel: Some(cancel.clone()),
            });
            ctx.mount(&SubagentLlmPlugin(worker_llm))
        });
    let _p_subagent = plugin_profile.has("subagent").then(|| {
        ctx.mount(&SubagentPlugin {
            root: root.clone(),
            landlock_enabled: !no_sandbox,
        })
    });
    let _p_speculate = plugin_profile.has("speculate").then(|| {
        ctx.mount(&SpeculatePlugin {
            root: root.clone(),
            landlock_enabled: !no_sandbox,
        })
    });
    let _p_ckpt = (plugin_profile.has("checkpoint") || auto_rollback).then(|| {
        ctx.mount(&CheckpointPlugin {
            root: root.clone(),
            auto_checkpoint: true,
            auto_rollback,
        })
    });
    let _p_epistemic = plugin_profile
        .has("epistemic")
        .then(|| ctx.mount(&EpistemicMemoryPlugin { root: root.clone() }));
    let _p_lsp = plugin_profile.has("lsp").then(|| {
        ctx.mount(&LspPlugin {
            root: root.clone(),
            extra_servers: std::collections::HashMap::new(),
            auto_post_edit_check: !shadow_vfs,
        })
    });
    let _p_diff_printer = if show_diff && !json_mode {
        ctx.service::<Arc<TransactionalVfs>>()
            .map(|vfs| ctx.mount(&StagedDiffPrinter((*vfs).clone())))
    } else {
        None
    };
    let _p_oracle = (plugin_profile.has("oracle") || sentinel_opt.is_some()).then(|| {
        ctx.mount(&keel_agent::OraclePlugin {
            root: root.clone(),
            test_command: verify_cmd.clone(),
            mode: sentinel_opt
                .as_deref()
                .map(keel_agent::SentinelMode::from_str_lossy)
                .unwrap_or(keel_agent::SentinelMode::Warn),
            auto_baseline: sentinel_opt.is_some(),
        })
    });
    let _p_symbols = plugin_profile
        .has("symbols")
        .then(|| ctx.mount(&keel_agent::SymbolPlugin { root: root.clone() }));
    let _p_repomap = plugin_profile
        .has("repomap")
        .then(|| ctx.mount(&RepoMapPlugin::new(root.clone())));
    let _p_tree = plugin_profile
        .has("tree")
        .then(|| ctx.mount(&keel_agent::TreePlugin { root: root.clone() }));
    let _p_sentinel = ctx.mount(&SentinelPlugin(streaming_sentinel.clone()));
    let _p_prewarm = plugin_profile
        .has("prewarm")
        .then(|| ctx.mount(&PrewarmPlugin(prewarm_engine.clone())));
    let _p_replay = plugin_profile.has("replay").then(|| {
        ctx.mount(&ReplayEnginePlugin(Arc::new(ReplayEngine::new(
            root.clone(),
        ))))
    });
    let _p_recorder = if plugin_profile.has("recorder") {
        let rec_dir = root.join(".keel").join("recordings");
        let rec_ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        FlightRecorder::create(
            &rec_dir,
            &format!("session-{rec_ts}"),
            root.clone(),
            "keel",
            None,
        )
        .ok()
        .map(|r| ctx.mount(&FlightRecorderPlugin(Arc::new(r))))
    } else {
        None
    };

    let mut extra_servers = std::collections::HashMap::new();
    for spec in mcp_server_opts {
        if let Some((name, cmd_line)) = spec.split_once('=') {
            let parts: Vec<String> = cmd_line.split_whitespace().map(String::from).collect();
            if !parts.is_empty() {
                extra_servers.insert(
                    name.to_string(),
                    McpServerConfig {
                        command: parts[0].clone(),
                        args: parts[1..].to_vec(),
                        env: std::collections::HashMap::new(),
                    },
                );
            }
        }
    }
    let _p_mcp = (plugin_profile.has("mcp") || !extra_servers.is_empty()).then(|| {
        ctx.mount(&McpPlugin {
            root: root.clone(),
            extra_servers,
        })
    });

    if dump_config {
        println!(
            "# keel composed plugin tree (profile: {}, root: {})",
            plugin_profile.name,
            root.display()
        );
        for (i, name) in ctx.mounted_plugins().iter().enumerate() {
            println!("{}. {}", i + 1, name);
        }
        return Ok(());
    }

    let mut sys_text = format!(
        "You are a coding agent working in {}. Use tools to inspect and change files. Be concise.",
        root.display()
    );
    if let Some(ws) = ctx.service::<WorkspaceInstructions>() {
        if !ws.extra_system_prompt.is_empty() {
            sys_text.push_str("\n\n");
            sys_text.push_str(&ws.extra_system_prompt);
        }
    }
    let mut history = vec![Message::System {
        text: sys_text.clone(),
    }];

    if let Some(boot) = acp_boot {
        return run_acp_stdio(
            &ctx,
            &root,
            &cancel,
            boot,
            &sys_text,
            explicit_log_opt.as_deref(),
            steps_opt,
        );
    }

    if let Some(previous) = resumed_history {
        if !json_mode {
            println!(
                "Loaded {} previous messages from {}",
                previous.len(),
                resume_opt.as_deref().unwrap_or_default()
            );
        }
        history.extend(previous);
    }

    if prompt.is_empty() || interactive {
        println!(
            "keel v{} (interactive REPL, root: {})",
            env!("CARGO_PKG_VERSION"),
            root.display()
        );
        println!("Type /help for commands, exit to quit.\n");
        let mut reader = LineReader::new();
        loop {
            let line = match reader.read_line("keel> ", REPL_COMMANDS)? {
                Some(l) => l,
                None => {
                    println!();
                    break;
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if matches!(trimmed, "exit" | "quit") {
                break;
            }
            reader.add_history(trimmed);
            let prompt_to_run = if trimmed.starts_with("//") {
                &trimmed[1..]
            } else if trimmed.starts_with('/') {
                let (cmd, args) = match trimmed.split_once(char::is_whitespace) {
                    Some((c, a)) => (c, a.trim()),
                    None => (trimmed, ""),
                };

                if cmd == "/help" || cmd == "/?" {
                    println!("{REPL_HELP}");
                    continue;
                }
                if cmd == "/status" {
                    println!("=== Keel Harness Status ===");
                    println!("  Workspace root : {}", root.display());
                    println!("  Model          : {} ({})", model_name, base_url);
                    if let Some(compactor) = ctx.service::<AdaptiveCompactor>() {
                        let est_tokens = compactor.estimate_history_tokens(&history);
                        let budget = &compactor.budget;
                        println!(
                            "  Context tokens : ~{} / {} max (threshold: {})",
                            est_tokens,
                            budget.max_context_tokens,
                            budget.compaction_threshold_tokens
                        );
                    }
                    println!("  History depth  : {} messages", history.len());
                    if let Some(vfs) = ctx.service::<Arc<TransactionalVfs>>() {
                        let st = vfs.status();
                        let mode_str = match vfs.mode() {
                            VfsMode::ShadowMemory => "ShadowMemory (in-memory overlay)",
                            VfsMode::MaterializedCow => "MaterializedCoW (atomic rollback journal)",
                        };
                        println!("  VFS Mode       : {}", mode_str);
                        if st.is_empty() {
                            println!("  Modified files : (none)");
                        } else {
                            println!("  Modified files ({}):", st.len());
                            for f in st {
                                println!("    [{:?}] {}", f.status, f.path);
                            }
                        }
                    }
                    if let Some(mgr) = ctx.service::<CheckpointManager>() {
                        if let Ok(list) = mgr.list() {
                            println!("  Checkpoints    : {} snapshots recorded", list.len());
                        }
                    }
                    println!();
                    continue;
                }
                if cmd == "/diff" {
                    let mut shown = false;
                    if let Some(vfs) = ctx.service::<Arc<TransactionalVfs>>() {
                        let d = vfs.diff();
                        if !d.trim().is_empty() {
                            println!("--- VFS Uncommitted Diff ---\n{d}");
                            shown = true;
                        }
                    }
                    if !shown {
                        if let Some(mgr) = ctx.service::<CheckpointManager>() {
                            if let Ok(list) = mgr.list() {
                                if let Some(last) = list.last() {
                                    if let Ok(d) = mgr.diff(Some(&last.id)) {
                                        if !d.trim().is_empty() {
                                            println!(
                                                "--- Diff since checkpoint {} ({}) ---\n{d}",
                                                last.id, last.description
                                            );
                                            shown = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !shown {
                        println!("No modified files or uncommitted diff in workspace.\n");
                    } else {
                        println!();
                    }
                    continue;
                }
                if cmd == "/save" || cmd == "/checkpoint" || cmd == "/checkpoints" {
                    if let Some(mgr) = ctx.service::<CheckpointManager>() {
                        let sub = args.split_whitespace().collect::<Vec<_>>();
                        if cmd == "/save" || (!args.is_empty() && sub[0] == "save") {
                            let desc = if cmd == "/save" {
                                args
                            } else {
                                args.strip_prefix("save").unwrap_or("").trim()
                            };
                            let desc = if desc.is_empty() {
                                "manual checkpoint"
                            } else {
                                desc
                            };
                            match mgr.save(desc) {
                                Ok(info) => println!(
                                    "Saved checkpoint {} ({})\n",
                                    info.id, info.description
                                ),
                                Err(e) => eprintln!("Failed to save checkpoint: {e:#}\n"),
                            }
                        } else if !sub.is_empty() && sub[0] == "restore" {
                            let id = sub.get(1).copied().unwrap_or("latest");
                            match mgr.restore(id) {
                                Ok(rep) => println!(
                                    "Restored checkpoint {} (restored {} files, removed {} newly created files)\n",
                                    rep.checkpoint_id, rep.restored_files, rep.removed_files
                                ),
                                Err(e) => eprintln!("Failed to restore checkpoint: {e:#}\n"),
                            }
                        } else if !sub.is_empty() && sub[0] == "diff" {
                            let id = sub.get(1).copied().unwrap_or("latest");
                            match mgr.diff(Some(id)) {
                                Ok(d) if !d.trim().is_empty() => println!("{d}\n"),
                                Ok(_) => {
                                    println!("No differences found against checkpoint {id}.\n")
                                }
                                Err(e) => eprintln!("Failed to diff checkpoint: {e:#}\n"),
                            }
                        } else {
                            match mgr.list() {
                                Ok(list) => {
                                    if list.is_empty() {
                                        println!("No checkpoints recorded yet. Use `/save <description>` to snapshot.\n");
                                    } else {
                                        println!("Checkpoints ({}):", list.len());
                                        for c in list {
                                            println!(
                                                "  - {} [{}] ({})",
                                                c.id,
                                                c.commit_hash.chars().take(7).collect::<String>(),
                                                c.description
                                            );
                                        }
                                        println!();
                                    }
                                }
                                Err(e) => eprintln!("Failed to list checkpoints: {e:#}\n"),
                            }
                        }
                    } else {
                        println!("Checkpoint manager is not active.\n");
                    }
                    continue;
                }
                if cmd == "/undo" {
                    if let Some(mgr) = ctx.service::<CheckpointManager>() {
                        match mgr.undo() {
                            Ok(rep) => {
                                println!(
                                    "Restored checkpoint {} (restored {} files, removed {} newly created files).\n",
                                    rep.checkpoint_id, rep.restored_files, rep.removed_files
                                );
                            }
                            Err(e) => eprintln!("Failed to undo: {e:#}\n"),
                        }
                    } else {
                        println!("Checkpoint manager is not active.\n");
                    }
                    continue;
                }
                if cmd == "/vfs" {
                    if let Some(vfs) = ctx.service::<Arc<TransactionalVfs>>() {
                        match args {
                            "commit" => match vfs.commit() {
                                Ok(rep) => println!(
                                    "Committed {} staged files to workspace disk.\n",
                                    rep.committed_files
                                ),
                                Err(e) => eprintln!("Failed to commit VFS: {e:#}\n"),
                            },
                            "rollback" => match vfs.rollback() {
                                Ok(rep) => println!(
                                    "Rolled back {} files in workspace.\n",
                                    rep.restored_files + rep.removed_files
                                ),
                                Err(e) => eprintln!("Failed to rollback VFS: {e:#}\n"),
                            },
                            "diff" => {
                                let d = vfs.diff();
                                if d.trim().is_empty() {
                                    println!("No staged VFS changes.\n");
                                } else {
                                    println!("{d}\n");
                                }
                            }
                            _ => {
                                let st = vfs.status();
                                if st.is_empty() {
                                    println!(
                                        "VFS status: clean (0 modified files, mode: {:?})\n",
                                        vfs.mode()
                                    );
                                } else {
                                    println!(
                                        "VFS status ({} modified files, mode: {:?}):",
                                        st.len(),
                                        vfs.mode()
                                    );
                                    for f in st {
                                        println!("  [{:?}] {}", f.status, f.path);
                                    }
                                    println!(
                                        "\nUse `/vfs commit` to persist or `/vfs rollback` to discard.\n"
                                    );
                                }
                            }
                        }
                    } else {
                        println!("Transactional VFS is not active.\n");
                    }
                    continue;
                }
                if cmd == "/commit" {
                    if let Some(vfs) = ctx.service::<Arc<TransactionalVfs>>() {
                        match vfs.commit() {
                            Ok(rep) => println!(
                                "Committed {} staged files to workspace disk.\n",
                                rep.committed_files
                            ),
                            Err(e) => eprintln!("Failed to commit VFS: {e:#}\n"),
                        }
                    } else {
                        println!("Transactional VFS is not active.\n");
                    }
                    continue;
                }
                if cmd == "/rollback" {
                    if let Some(vfs) = ctx.service::<Arc<TransactionalVfs>>() {
                        match vfs.rollback() {
                            Ok(rep) => println!(
                                "Rolled back {} files in workspace.\n",
                                rep.restored_files + rep.removed_files
                            ),
                            Err(e) => eprintln!("Failed to rollback VFS: {e:#}\n"),
                        }
                    } else {
                        println!("Transactional VFS is not active.\n");
                    }
                    continue;
                }
                if cmd == "/test" || cmd == "/oracle" {
                    if let Some(oracle) = ctx.service::<Arc<keel_agent::oracle::DiagnosticOracle>>()
                    {
                        let filter = if args.is_empty() { None } else { Some(args) };
                        println!("Running workspace tests...");
                        match oracle.run_tests_filtered(filter) {
                            Ok(snap) => {
                                println!(
                                    "Tests completed in {}ms: {} total, {} passed, {} failed, {} ignored.",
                                    snap.elapsed_ms, snap.total, snap.passed, snap.failed, snap.ignored
                                );
                                if snap.counts_unreliable() {
                                    println!(
                                        "No reliable result. Output of the test command:\n{}",
                                        snap.raw_output
                                    );
                                }
                                if let Some(baseline) = oracle.get_baseline() {
                                    let delta = keel_agent::oracle::RegressionDelta::compute(
                                        &baseline, &snap,
                                    );
                                    if !delta.is_clean {
                                        println!(
                                            "\n⚠️ Regression detected vs baseline ({} new regressions):",
                                            delta.new_regressions.len()
                                        );
                                        for f in &delta.new_regressions {
                                            println!("  ❌ {}", f.name);
                                            if let Some(loc) = &f.location {
                                                println!("     Location: {loc}");
                                            }
                                            if let Some(assert_msg) = &f.assertion {
                                                println!("     Assertion: {assert_msg}");
                                            }
                                        }
                                    }
                                    if !delta.resolved_tests.is_empty() {
                                        println!(
                                            "\n✅ Fixed tests: {}",
                                            delta.resolved_tests.join(", ")
                                        );
                                    }
                                } else if !snap.failures.is_empty() {
                                    println!("\nFailures:");
                                    for f in &snap.failures {
                                        println!("  ❌ {}", f.name);
                                        if let Some(loc) = &f.location {
                                            println!("     Location: {loc}");
                                        }
                                        if let Some(assert_msg) = &f.assertion {
                                            println!("     Assertion: {assert_msg}");
                                        }
                                    }
                                }
                                println!();
                            }
                            Err(e) => eprintln!("Test execution failed: {e:#}\n"),
                        }
                    } else {
                        println!("Diagnostic oracle service is not active.\n");
                    }
                    continue;
                }
                if cmd == "/context" || cmd == "/budget" {
                    if let Some(compactor) = ctx.service::<AdaptiveCompactor>() {
                        let est_tokens = compactor.estimate_history_tokens(&history);
                        let budget = &compactor.budget;
                        let pct = if budget.max_context_tokens > 0 {
                            (est_tokens as f64 / budget.max_context_tokens as f64) * 100.0
                        } else {
                            0.0
                        };
                        let threshold_pct = if budget.max_context_tokens > 0 {
                            (budget.compaction_threshold_tokens as f64
                                / budget.max_context_tokens as f64)
                                * 100.0
                        } else {
                            0.0
                        };
                        println!("Context Usage & Budget:");
                        println!("  Current tokens   : ~{} ({:.1}% of max)", est_tokens, pct);
                        println!(
                            "  Threshold tokens : {} ({:.1}% of max)",
                            budget.compaction_threshold_tokens, threshold_pct
                        );
                        println!("  Max tokens       : {}", budget.max_context_tokens);
                        println!("  Keep turns       : {}", budget.keep_recent_turns);
                        let sys_count = history
                            .iter()
                            .filter(|m| matches!(m, Message::System { .. }))
                            .count();
                        let user_count = history
                            .iter()
                            .filter(|m| matches!(m, Message::User { .. }))
                            .count();
                        let asst_count = history
                            .iter()
                            .filter(|m| matches!(m, Message::Assistant { .. }))
                            .count();
                        let tool_count = history
                            .iter()
                            .filter(|m| matches!(m, Message::Tool { .. }))
                            .count();
                        println!(
                            "  Messages         : {} total (system: {}, user: {}, assistant: {}, tool: {})\n",
                            history.len(),
                            sys_count,
                            user_count,
                            asst_count,
                            tool_count
                        );
                    } else {
                        println!("Adaptive compactor is not active.\n");
                    }
                    continue;
                }
                if cmd == "/tree" {
                    if let Some(tree_arc) =
                        ctx.service::<Arc<std::sync::Mutex<keel_agent::ExplorationTree>>>()
                    {
                        let tree = tree_arc.lock().unwrap();
                        print!("{}", tree.render_ascii());
                    }
                    continue;
                }
                if cmd == "/sentinel" {
                    if let Some(sentinel) = ctx.service::<Arc<StreamingSentinel>>() {
                        let m = sentinel.metrics();
                        println!(
                            "Streaming Sentinel: Mode={:?}, Rules={}, Vetoes={}\n",
                            sentinel.mode(),
                            m["rule_count"],
                            m["veto_count"]
                        );
                    } else {
                        println!("Streaming Sentinel is not mounted.\n");
                    }
                    continue;
                }
                if cmd == "/memory" {
                    if let Some(store) = ctx.service::<EpistemicStore>() {
                        let state = store.get();
                        if state.is_empty() {
                            println!("Epistemic working memory is currently empty.\n");
                        } else {
                            println!("{}", state.render_markdown());
                        }
                    } else {
                        println!("Epistemic store is not active.\n");
                    }
                    continue;
                }
                if cmd == "/replay" || cmd == "/recordings" {
                    if let Some(engine) = ctx.service::<Arc<ReplayEngine>>() {
                        match engine.list_recordings() {
                            Ok(recs) => {
                                if recs.is_empty() {
                                    println!("No session recordings found in .keel/recordings.\n");
                                } else {
                                    println!("Session Recordings ({}):", recs.len());
                                    for r in recs.iter().take(5) {
                                        println!(
                                            "  - {} [{}] ({} turns, {} steps, {}ms)",
                                            r.session_id,
                                            r.model,
                                            r.total_turns,
                                            r.total_steps,
                                            r.duration_ms
                                        );
                                    }
                                    println!();
                                }
                            }
                            Err(e) => eprintln!("Failed to list recordings: {e:#}\n"),
                        }
                    }
                    continue;
                }
                if cmd == "/clear" {
                    history.truncate(1);
                    println!("History cleared.\n");
                    continue;
                }
                if cmd == "/history" {
                    println!("Active conversation depth: {} messages.\n", history.len());
                    continue;
                }

                // If cmd starts with '/' but looks like a filesystem path, send it as a prompt.
                // Otherwise report an unknown command with a did-you-mean suggestion.
                let looks_like_path = cmd[1..].contains('/') || std::path::Path::new(cmd).exists();
                if !looks_like_path {
                    let mut msg = format!("unknown command '{cmd}'");
                    if let Some(s) = args::suggest(cmd, REPL_COMMANDS, 2) {
                        msg.push_str(&format!(" (did you mean `{s}`?)"));
                    }
                    msg.push_str("\ntype `/help` for available commands, or prefix with `//` to send text starting with `/` to the model\n");
                    eprintln!("{msg}");
                    continue;
                }
                trimmed
            } else {
                trimmed
            };

            cancel.reset();
            if let Err(e) = Agent::run_from_context(&ctx, &mut history, prompt_to_run, 40) {
                eprintln!("\nerror: {e:#}\n");
            } else {
                println!();
            }
        }
    } else {
        match Agent::run_from_context(&ctx, &mut history, &prompt, 40) {
            Ok(ans) => {
                if json_mode {
                    println!(
                        "{}",
                        serde_json::json!({
                            "type": "done",
                            "status": "ok",
                            "answer": ans,
                        })
                    );
                } else {
                    println!();
                }
            }
            Err(e) => {
                if json_mode {
                    println!(
                        "{}",
                        serde_json::json!({
                            "type": "done",
                            "status": "error",
                            "error": format!("{e:#}"),
                        })
                    );
                    std::process::exit(1);
                } else {
                    return Err(e);
                }
            }
        }
    }

    Ok(())
}

fn take_flag(a: &mut Vec<String>, f: &str) -> bool {
    let n = a.len();
    a.retain(|x| x != f);
    a.len() != n
}

fn take_opt(a: &mut Vec<String>, f: &str) -> Option<String> {
    let i = a.iter().position(|x| x == f)?;
    if i + 1 >= a.len() {
        return None;
    }
    let v = a.remove(i + 1);
    a.remove(i);
    Some(v)
}

fn take_all_opts(a: &mut Vec<String>, f: &str) -> Vec<String> {
    let mut out = Vec::new();
    while let Some(v) = take_opt(a, f) {
        out.push(v);
    }
    out
}

const OPTIONAL_PLUGINS: &[&str] = &[
    "plan",
    "subagent",
    "speculate",
    "checkpoint",
    "epistemic",
    "lsp",
    "oracle",
    "symbols",
    "repomap",
    "tree",
    "prewarm",
    "replay",
    "recorder",
    "mcp",
];

#[derive(Debug, PartialEq, Eq)]
struct PluginProfile {
    name: String,
    enabled: std::collections::BTreeSet<String>,
}

impl PluginProfile {
    fn resolve(
        profile_opt: Option<&str>,
        custom_plugins: Option<&[String]>,
    ) -> anyhow::Result<Self> {
        if let Some(list) = custom_plugins {
            if profile_opt.is_none() {
                let mut enabled = std::collections::BTreeSet::new();
                for item in list {
                    let key = item.trim().to_ascii_lowercase();
                    anyhow::ensure!(
                        OPTIONAL_PLUGINS.contains(&key.as_str()),
                        "unknown plugin `{item}` in config (known: {})",
                        OPTIONAL_PLUGINS.join(", ")
                    );
                    enabled.insert(key);
                }
                return Ok(Self {
                    name: "custom".into(),
                    enabled,
                });
            }
        }
        let name = profile_opt.unwrap_or("full").trim().to_ascii_lowercase();
        let items: &[&str] = match name.as_str() {
            "minimal" => &[],
            "standard" => &["plan", "checkpoint", "lsp", "symbols", "repomap", "mcp"],
            "full" => OPTIONAL_PLUGINS,
            other => anyhow::bail!(
                "unknown plugin profile `{other}` (expected: minimal, standard, full)"
            ),
        };
        Ok(Self {
            name,
            enabled: items.iter().map(|s| (*s).to_string()).collect(),
        })
    }

    fn has(&self, plugin: &str) -> bool {
        self.enabled.contains(plugin)
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
struct CliConfig {
    base_url: Option<String>,
    model: Option<String>,
    api_key: Option<String>,
    /// `.gguf` Keel starts itself when no model server is running.
    local_model: Option<String>,
    /// llama-server binary for `local_model` (default: Keel Desktop's, then PATH).
    llama_server: Option<String>,
    /// Named plugin profile (`minimal`, `standard`, `full`).
    profile: Option<String>,
    /// Explicit list of optional plugins to mount when `profile` is unset.
    plugins: Option<Vec<String>>,
}

fn load_cli_config_from(path: &std::path::Path) -> anyhow::Result<CliConfig> {
    let raw = match std::fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(CliConfig::default()),
        Err(err) => {
            return Err(err).with_context(|| format!("reading config file {}", path.display()))
        }
    };
    let val: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("invalid JSON in config file {}", path.display()))?;
    anyhow::ensure!(
        val.is_object(),
        "config file {} must contain a JSON object",
        path.display()
    );
    let non_empty = |key: &str| {
        val.get(key)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
    };
    let plugins = match val.get("plugins") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    anyhow::anyhow!("`plugins` entries in {} must be strings", path.display())
                })?;
                out.push(s.trim().to_string());
            }
            Some(out)
        }
        Some(_) => anyhow::bail!(
            "`plugins` in {} must be a JSON array of strings",
            path.display()
        ),
    };
    Ok(CliConfig {
        base_url: non_empty("base_url"),
        model: non_empty("model"),
        api_key: non_empty("api_key"),
        local_model: non_empty("local_model"),
        llama_server: non_empty("llama_server"),
        profile: non_empty("profile"),
        plugins,
    })
}

/// Default cap on hidden reasoning per reply, in tokens. See `KEEL_THINKING_BUDGET`.
const DEFAULT_THINKING_BUDGET: u32 = 1024;

/// `KEEL_THINKING_BUDGET`: a token count, or `0`/`off` for no cap. Unset uses
/// [`DEFAULT_THINKING_BUDGET`].
fn thinking_budget_from_env() -> Option<u32> {
    parse_thinking_budget(std::env::var("KEEL_THINKING_BUDGET").ok().as_deref())
}

fn parse_thinking_budget(raw: Option<&str>) -> Option<u32> {
    match raw.map(str::trim) {
        None | Some("") => Some(DEFAULT_THINKING_BUDGET),
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") => None,
        Some(v) => v.parse().ok().or(Some(DEFAULT_THINKING_BUDGET)),
    }
}

fn load_cli_config() -> anyhow::Result<CliConfig> {
    let base = std::env::var_os("KEEL_HOME")
        .or_else(|| std::env::var_os("HOME"))
        .map(std::path::PathBuf::from);
    let Some(home) = base else {
        return Ok(CliConfig::default());
    };
    load_cli_config_from(&home.join(".keel").join("config.json"))
}

fn probe_openai_models(addr: &str) -> Option<String> {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;

    let sock: SocketAddr = addr.parse().ok()?;
    let mut stream = TcpStream::connect_timeout(&sock, Duration::from_millis(150)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(150)));
    let req = format!("GET /v1/models HTTP/1.0\r\nHost: {addr}\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let mut buf = Vec::new();
    let _ = stream.take(64 * 1024).read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);
    let (head, body) = text.split_once("\r\n\r\n")?;
    let status_line = head.lines().next()?;
    if !status_line.contains(" 200 ") {
        return None;
    }
    let val: serde_json::Value = serde_json::from_str(body.trim()).ok()?;
    val.get("data")?
        .as_array()?
        .first()?
        .get("id")?
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn local_addr_from_url(url: &str) -> Option<String> {
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))?;
    let host_port = rest.split('/').next()?;
    let (host, port) = host_port.split_once(':')?;
    let ip = match host {
        "127.0.0.1" | "localhost" => "127.0.0.1",
        _ => return None,
    };
    if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(format!("{ip}:{port}"))
}

fn probe_local_server(explicit_addr: Option<&str>) -> Option<(String, String)> {
    if let Some(addr) = explicit_addr {
        return probe_openai_models(addr).map(|model| (model, format!("http://{addr}/v1")));
    }
    // 18180 is Keel Desktop's own model runner: with Desktop open, reuse its
    // already-loaded (and prompt-cached) model instead of loading a second copy.
    for addr in [
        "127.0.0.1:8080",
        "127.0.0.1:8085",
        "127.0.0.1:18180",
        "127.0.0.1:11434",
    ] {
        if let Some(model) = probe_openai_models(addr) {
            return Some((model, format!("http://{addr}/v1")));
        }
    }
    None
}

fn find_sample_local_model_hint() -> Option<String> {
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from)?;
    let dirs = [
        home.join(".local/share/keel-desktop/models"),
        home.join("Models"),
    ];
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
                return Some(path.to_string_lossy().into_owned());
            }
        }
    }
    None
}

/// Folders where local `.gguf` models live: Keel Desktop's, then `~/models`.
fn local_model_dirs() -> Vec<std::path::PathBuf> {
    let Some(home) = std::env::var_os("HOME").map(std::path::PathBuf::from) else {
        return Vec::new();
    };
    vec![
        home.join(".local/share/keel-desktop/models"),
        home.join("models"),
        home.join("Models"),
    ]
}

/// Chooses a chat model when none is configured: the largest `.gguf` that
/// uses at most a quarter of the memory, so the rest of the machine stays
/// usable. Vision projectors and LoRA adapters are not chat models.
fn pick_local_model() -> Option<std::path::PathBuf> {
    let memory = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|info| {
            let kb = info.lines().next()?.split_whitespace().nth(1)?;
            kb.parse::<u64>().ok()
        })
        .map_or(16 << 30, |kb| kb * 1024);
    let mut models: Vec<(u64, std::path::PathBuf)> = local_model_dirs()
        .iter()
        .filter_map(|dir| std::fs::read_dir(dir).ok())
        .flat_map(|entries| entries.flatten())
        .map(|entry| entry.path())
        .filter(|path| {
            let name = path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_lowercase();
            name.ends_with(".gguf") && !name.contains("mmproj") && !name.contains("lora")
        })
        .filter_map(|path| Some((std::fs::metadata(&path).ok()?.len(), path)))
        .filter(|(size, _)| *size <= memory / 4)
        .collect();
    models.sort();
    models.pop().map(|(_, path)| path)
}

/// Keel Desktop's newest llama-server (it reads every model Desktop
/// downloads), preferring the graphics build, else `llama-server` on PATH.
fn find_llama_server() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from)?;
    let runtime = home.join(".local/share/keel-desktop/runtime");
    let mut builds: Vec<(bool, std::time::SystemTime, std::path::PathBuf)> =
        std::fs::read_dir(&runtime)
            .into_iter()
            .flatten()
            .flatten()
            .flat_map(|build| {
                std::fs::read_dir(build.path())
                    .into_iter()
                    .flatten()
                    .flatten()
            })
            .map(|dir| dir.path().join("llama-server"))
            .filter(|bin| bin.is_file())
            .filter_map(|bin| {
                let gpu = bin.to_string_lossy().contains("vulkan");
                Some((gpu, std::fs::metadata(&bin).ok()?.modified().ok()?, bin))
            })
            .collect();
    builds.sort();
    if let Some((_, _, bin)) = builds.pop() {
        return Some(bin);
    }
    std::env::var_os("PATH")?
        .to_string_lossy()
        .split(':')
        .map(|dir| std::path::Path::new(dir).join("llama-server"))
        .find(|bin| bin.is_file())
}

/// A llama-server Keel started for this session. It is stopped when Keel
/// exits, also when Keel is killed (Linux parent-death signal).
struct LocalModelServer {
    child: std::process::Child,
    model_id: String,
    base_url: String,
}

impl LocalModelServer {
    fn start(server: &std::path::Path, model: &std::path::Path) -> anyhow::Result<Self> {
        use std::time::{Duration, Instant};
        anyhow::ensure!(model.is_file(), "local model {} not found", model.display());
        let model_id = model.file_stem().map_or_else(
            || "local-model".into(),
            |s| s.to_string_lossy().into_owned(),
        );
        let port = std::net::TcpListener::bind("127.0.0.1:0")?
            .local_addr()?
            .port();
        let log_path = std::env::temp_dir().join(format!("keel-llama-server-{port}.log"));
        let log = std::fs::File::create(&log_path)?;
        eprintln!("keel: starting local model {model_id} …");
        let parallel: usize = std::env::var("KEEL_PARALLEL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
            .clamp(1, 8);
        let parallel_str = parallel.to_string();
        let mut command = std::process::Command::new(server);
        command
            .arg("-m")
            .arg(model)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args([
                "-c",
                "32768",
                "-ctk",
                "q8_0",
                "-ctv",
                "q8_0",
                "--parallel",
                &parallel_str,
            ])
            .args(["--alias", &model_id, "--jinja"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(log);
        // Keel Desktop's builds ship their libraries next to the binary.
        if let Some(dir) = server.parent() {
            command.env("LD_LIBRARY_PATH", dir);
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            // SAFETY: prctl is async-signal-safe and touches no Rust state.
            unsafe {
                command.pre_exec(|| {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                    Ok(())
                });
            }
        }
        let child = command
            .spawn()
            .with_context(|| format!("could not start {}", server.display()))?;
        let mut started = Self {
            child,
            model_id,
            base_url: format!("http://127.0.0.1:{port}/v1"),
        };
        let begun = Instant::now();
        let addr = format!("127.0.0.1:{port}");
        while begun.elapsed() < Duration::from_secs(300) {
            if let Some(status) = started.child.try_wait()? {
                let log = std::fs::read_to_string(&log_path).unwrap_or_default();
                let tail: Vec<&str> = log.lines().rev().take(8).collect();
                anyhow::bail!(
                    "the local model server stopped ({status}) while loading {}:\n{}",
                    model.display(),
                    tail.into_iter().rev().collect::<Vec<_>>().join("\n")
                );
            }
            if probe_openai_models(&addr).is_some() && http_ok(&addr, "/health") {
                eprintln!("keel: local model ready in {:.0?}", begun.elapsed());
                let _ = std::fs::remove_file(&log_path);
                return Ok(started);
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        anyhow::bail!("the local model server did not get ready within 5 minutes")
    }
}

impl Drop for LocalModelServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// True when `GET path` on a local address answers 200.
fn http_ok(addr: &str, path: &str) -> bool {
    use std::io::{Read, Write};
    let Ok(sock) = addr.parse() else { return false };
    let timeout = std::time::Duration::from_millis(300);
    let Ok(mut stream) = std::net::TcpStream::connect_timeout(&sock, timeout) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let request = format!("GET {path} HTTP/1.0\r\nHost: {addr}\r\n\r\n");
    let mut head = [0u8; 16];
    stream.write_all(request.as_bytes()).is_ok()
        && stream
            .read(&mut head)
            .is_ok_and(|n| head[..n].windows(5).any(|w| w == b" 200 "))
}

fn infer_base_url_for_model(model: &str) -> String {
    if model.contains("kat-coder") || model.contains("kat") {
        "http://127.0.0.1:8085/v1".into()
    } else if model.contains("bonsai") || model.contains("qwen") {
        "http://127.0.0.1:8080/v1".into()
    } else {
        "https://api.deepseek.com".into()
    }
}

fn resolve_provider_settings(
    model_opt: Option<String>,
    base_url_opt: Option<String>,
    api_key: Option<&str>,
    dump_config: bool,
) -> anyhow::Result<(String, String)> {
    resolve_provider_settings_with_probe(
        model_opt,
        base_url_opt,
        api_key,
        dump_config,
        probe_local_server,
    )
}

fn resolve_provider_settings_with_probe<F>(
    model_opt: Option<String>,
    base_url_opt: Option<String>,
    api_key: Option<&str>,
    dump_config: bool,
    probe: F,
) -> anyhow::Result<(String, String)>
where
    F: FnOnce(Option<&str>) -> Option<(String, String)>,
{
    match (model_opt, base_url_opt) {
        (Some(m), Some(u)) => Ok((m, u)),
        (Some(m), None) => {
            let u = infer_base_url_for_model(&m);
            Ok((m, u))
        }
        (None, Some(u)) => {
            let m = if let Some(addr) = local_addr_from_url(&u) {
                probe(Some(&addr))
                    .map(|(detected, _)| detected)
                    .unwrap_or_else(|| "local-model".into())
            } else {
                "deepseek-chat".into()
            };
            Ok((m, u))
        }
        (None, None) => {
            if api_key.is_some_and(|k| !k.trim().is_empty()) {
                return Ok(("deepseek-chat".into(), "https://api.deepseek.com".into()));
            }
            if let Some((detected_model, detected_url)) = probe(None) {
                return Ok((detected_model, detected_url));
            }
            if dump_config {
                return Ok(("local-model".into(), "http://127.0.0.1:8080/v1".into()));
            }
            let model_hint = find_sample_local_model_hint()
                .unwrap_or_else(|| "~/.local/share/keel-desktop/models/<model>.gguf".into());
            anyhow::bail!(
                "no local model server is running on 127.0.0.1:8080 (or :8085/:11434) and no API key is set.\n\
                 Start a local llama-server:\n  \
                 llama-server -m {model_hint} --port 8080\n\
                 Or pass --base-url <url> --model <name> (or save them in ~/.keel/config.json)."
            );
        }
    }
}

struct AcpState {
    stdout: std::sync::Mutex<()>,
    session_id: std::sync::Mutex<String>,
    pending_perms: std::sync::Mutex<
        std::collections::HashMap<String, std::sync::mpsc::Sender<serde_json::Value>>,
    >,
    next_perm_id: std::sync::atomic::AtomicU64,
}

impl AcpState {
    fn new() -> Self {
        Self {
            stdout: std::sync::Mutex::new(()),
            session_id: std::sync::Mutex::new(String::new()),
            pending_perms: std::sync::Mutex::new(std::collections::HashMap::new()),
            next_perm_id: std::sync::atomic::AtomicU64::new(1),
        }
    }

    fn send_json(&self, val: &serde_json::Value) {
        let _guard = self.stdout.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "{val}");
        let _ = out.flush();
    }

    fn emit_update(&self, update: serde_json::Value) {
        let sid = self
            .session_id
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if sid.is_empty() {
            return;
        }
        self.send_json(&json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": { "sessionId": sid, "update": update }
        }));
    }

    fn set_session(&self, sid: &str) {
        *self.session_id.lock().unwrap_or_else(|e| e.into_inner()) = sid.to_string();
    }
}

struct AcpEventSink(Arc<AcpState>);
impl Plugin for AcpEventSink {
    fn name(&self) -> &str {
        "acp-event-sink"
    }
    fn apply(&self, s: &mut Scope) {
        let st = self.0.clone();
        s.on::<Chunk, _>(move |c| match c {
            Chunk::Text(t) => st.emit_update(json!({
                "sessionUpdate": "agent_message_chunk",
                "content": { "type": "text", "text": t }
            })),
            Chunk::Reasoning(t) => st.emit_update(json!({
                "sessionUpdate": "agent_thought_chunk",
                "content": { "type": "text", "text": t }
            })),
            Chunk::SentinelVeto { tool_name, reason } => st.emit_update(json!({
                "sessionUpdate": "agent_thought_chunk",
                "content": { "type": "text", "text": format!("[sentinel veto `{tool_name}`: {reason}]") }
            })),
            Chunk::ToolCallDelta { .. } => {}
        });
        let st = self.0.clone();
        s.on::<ToolStart, _>(move |ts| {
            st.emit_update(json!({
                "sessionUpdate": "tool_call",
                "toolCallId": ts.0.id,
                "title": ts.0.name,
                "status": "in_progress",
                "rawInput": ts.0.args,
            }));
        });
        let st = self.0.clone();
        s.on::<ToolResult, _>(move |tr| {
            st.emit_update(json!({
                "sessionUpdate": "tool_call_update",
                "toolCallId": tr.0,
                "status": "completed",
                "rawOutput": tr.1,
            }));
        });
        let st = self.0.clone();
        s.on::<keel_agent::ToolDenied, _>(move |td| {
            st.emit_update(json!({"sessionUpdate":"tool_call_update","toolCallId":td.0.id,"status":"failed","rawOutput":"denied"}));
        });
        let st = self.0.clone();
        s.on::<keel_agent::FileEdit, _>(move |fe| {
            st.emit_update(json!({
                "sessionUpdate": "tool_call_update",
                "toolCallId": fe.tool_call_id.as_deref().unwrap_or(""),
                "status": "completed",
                "content": [{
                    "type": "diff",
                    "path": fe.path,
                    "oldText": fe.old_text,
                    "newText": fe.new_text,
                    "diff": fe.diff,
                }]
            }));
        });
        let st = self.0.clone();
        s.on::<keel_agent::TurnSummary, _>(move |summary| {
            st.emit_update(json!({
                "sessionUpdate": "turn_summary",
                "summary": summary,
            }));
        });
        let st = self.0.clone();
        s.on::<keel_agent::subagent::SubagentStart, _>(move |ev| {
            st.emit_update(json!({
                "sessionUpdate": "subagent_start",
                "label": ev.0,
            }));
        });
        let st = self.0.clone();
        s.on::<keel_agent::subagent::SubagentEnd, _>(move |ev| {
            st.emit_update(json!({
                "sessionUpdate": "subagent_end",
                "label": ev.0,
            }));
        });
    }
}

struct AcpApprover {
    policy: ApprovalPolicy,
    state: Arc<AcpState>,
    allowed_tools: std::sync::Mutex<std::collections::HashSet<String>>,
}

impl AcpApprover {
    fn new(policy: ApprovalPolicy, state: Arc<AcpState>) -> Self {
        Self {
            policy,
            state,
            allowed_tools: std::sync::Mutex::new(std::collections::HashSet::new()),
        }
    }
}

impl Approver for AcpApprover {
    fn decide(&self, call: &keel_agent::ToolCall, mutating: bool) -> keel_agent::Decision {
        if !mutating {
            return keel_agent::Decision::Allow;
        }
        match self.policy {
            ApprovalPolicy::Yolo => return keel_agent::Decision::Allow,
            ApprovalPolicy::ReadOnly => {
                return keel_agent::Decision::Deny("read-only mode".into());
            }
            ApprovalPolicy::Standard if !keel_agent::runs_code(&call.name) => {
                return keel_agent::Decision::Allow;
            }
            ApprovalPolicy::Safe | ApprovalPolicy::Standard => {}
        }
        if self
            .allowed_tools
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&call.name)
        {
            return keel_agent::Decision::Allow;
        }

        let id_num = self
            .state
            .next_perm_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let req_id = format!("perm-{id_num}");
        let (tx, rx) = std::sync::mpsc::channel();
        self.state
            .pending_perms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(req_id.clone(), tx);

        let sid = self
            .state
            .session_id
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let kind = match call.name.as_str() {
            "write_file" | "edit_file" | "patch_file" => "edit",
            "shell" | "test_run" => "execute",
            _ => "other",
        };
        self.state.send_json(&json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/request_permission",
            "params": {
                "sessionId": sid,
                "toolCall": {
                    "toolCallId": call.id,
                    "title": call.name,
                    "kind": kind,
                    "rawInput": call.args,
                },
                "options": [
                    { "optionId": "allow_once", "name": "Allow once", "kind": "allow_once" },
                    { "optionId": "allow_always", "name": "Always allow (this run)", "kind": "allow_always" },
                    { "optionId": "reject_once", "name": "Deny", "kind": "reject_once" }
                ]
            }
        }));

        let resp = match rx.recv() {
            Ok(v) => v,
            Err(_) => {
                return keel_agent::Decision::Deny(
                    "ACP client disconnected before approval".into(),
                );
            }
        };
        let outcome = &resp["result"]["outcome"];
        let kind_str = outcome["outcome"].as_str().unwrap_or("");
        if kind_str == "selected" {
            match outcome["optionId"].as_str().unwrap_or("") {
                "allow_once" => keel_agent::Decision::Allow,
                "allow_always" => {
                    self.allowed_tools
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(call.name.clone());
                    keel_agent::Decision::Allow
                }
                _ => keel_agent::Decision::Deny("denied by ACP client".into()),
            }
        } else {
            keel_agent::Decision::Deny("cancelled or denied by ACP client".into())
        }
    }
}

fn extract_acp_prompt_text(prompt: &serde_json::Value) -> String {
    if let Some(s) = prompt.as_str() {
        return s.to_string();
    }
    if let Some(arr) = prompt.as_array() {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                parts.push(t);
            }
        }
        return parts.join("\n");
    }
    String::new()
}

/// Handle `initialize`, `session/new`, and `session/load` before touching the
/// workspace or starting a local model server, so ACP client health probes run
/// from `$HOME` without failing or spawning `llama-server`.
fn acp_wait_for_first_prompt(
    cancel: &keel_agent::CancelToken,
    root_opt: Option<&str>,
    default_log: Option<&str>,
) -> anyhow::Result<Option<AcpBootstrap>> {
    use std::io::BufRead;

    let state = Arc::new(AcpState::new());
    let (req_tx, req_rx) = std::sync::mpsc::channel::<serde_json::Value>();
    let reader_state = state.clone();
    let reader_cancel = cancel.clone();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let Ok(line) = line else { break };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(msg) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                continue;
            };
            if let Some(method) = msg.get("method").and_then(|v| v.as_str()) {
                if method == "session/cancel" {
                    reader_cancel.cancel();
                    continue;
                }
                if req_tx.send(msg).is_err() {
                    break;
                }
            } else if let Some(id_val) = msg.get("id") {
                let key = id_val
                    .as_str()
                    .map(String::from)
                    .unwrap_or_else(|| id_val.to_string());
                if let Some(tx) = reader_state
                    .pending_perms
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&key)
                {
                    let _ = tx.send(msg);
                }
            }
        }
        reader_state
            .pending_perms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    });

    acp_drive_loop(
        state,
        req_rx,
        std::collections::HashMap::new(),
        0,
        None,
        cancel,
        root_opt,
        default_log,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn acp_drive_loop(
    state: Arc<AcpState>,
    req_rx: std::sync::mpsc::Receiver<serde_json::Value>,
    mut sessions: std::collections::HashMap<String, AcpSessionState>,
    mut seq: u64,
    mut pending_first: Option<serde_json::Value>,
    cancel: &keel_agent::CancelToken,
    root_opt: Option<&str>,
    default_log: Option<&str>,
    runtime: Option<(&Context, &std::path::Path, &str, usize)>,
) -> anyhow::Result<Option<AcpBootstrap>> {
    loop {
        let req = match pending_first.take() {
            Some(r) => r,
            None => match req_rx.recv() {
                Ok(r) => r,
                Err(_) => return Ok(None),
            },
        };
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let check_active_cwd = |active_root: &std::path::Path| -> Result<(), (i32, String)> {
            let Some(cwd) = acp_non_empty(&params, "cwd") else {
                return Ok(());
            };
            match workspace_root(Some(cwd)) {
                Ok(r) if r == active_root => Ok(()),
                Ok(r) => Err((
                    -32000,
                    format!(
                        "session cwd {} differs from active workspace {}",
                        r.display(),
                        active_root.display()
                    ),
                )),
                Err(e) => Err((-32000, format!("{e:#}"))),
            }
        };

        let reply = match method {
            "initialize" => Ok(json!({
                "protocolVersion": 1,
                "agentInfo": {
                    "name": "keel",
                    "version": env!("CARGO_PKG_VERSION"),
                },
                "agentCapabilities": {
                    "loadSession": true,
                },
                // Same facts the --json `capabilities` line reports: clients such
                // as Keel Desktop refuse to run commands on a Mac without
                // Seatbelt confinement, so they need the sandbox kind up front.
                "_meta": {
                    "keel": {
                        "sandbox": keel_agent::sandbox::platform_sandbox_kind(),
                    }
                }
            })),
            "session/new" => match runtime.map_or(Ok(()), |(_, root, _, _)| check_active_cwd(root))
            {
                Err(e) => Err(e),
                Ok(()) => {
                    seq += 1;
                    let ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_millis())
                        .unwrap_or(0);
                    let sid = format!("acp_{ts}_{seq}");
                    state.set_session(&sid);
                    let explicit_log = acp_non_empty(&params, "logPath");
                    let log_path = explicit_log
                        .clone()
                        .unwrap_or_else(|| acp_default_log_path(&sid, default_log));
                    let log_started =
                        runtime.is_some() || explicit_log.is_some() || default_log.is_some();
                    if log_started {
                        let _ = SessionLog::file(&log_path).append(
                            "session_start",
                            json!({"session_id": sid, "protocol": "acp"}),
                        );
                    }
                    let history = runtime
                        .map(|(_, _, sys, _)| vec![Message::System { text: sys.into() }])
                        .unwrap_or_default();
                    sessions.insert(
                        sid.clone(),
                        AcpSessionState {
                            requested_cwd: acp_non_empty(&params, "cwd"),
                            log_path,
                            log_started,
                            history,
                        },
                    );
                    Ok(json!({ "sessionId": sid }))
                }
            },
            "session/load" => {
                match runtime.map_or(Ok(()), |(_, root, _, _)| check_active_cwd(root)) {
                    Err(e) => Err(e),
                    Ok(()) => {
                        let sid = params["sessionId"].as_str().unwrap_or("").to_string();
                        let log_path = acp_non_empty(&params, "logPath")
                            .unwrap_or_else(|| acp_default_log_path(&sid, default_log));
                        match SessionLog::read_history(std::path::Path::new(&log_path)) {
                            Ok(prev) => {
                                let mut history = runtime
                                    .map(|(_, _, sys, _)| {
                                        vec![Message::System { text: sys.into() }]
                                    })
                                    .unwrap_or_default();
                                history.extend(prev);
                                state.set_session(&sid);
                                sessions.insert(
                                    sid.clone(),
                                    AcpSessionState {
                                        requested_cwd: acp_non_empty(&params, "cwd"),
                                        log_path,
                                        log_started: true,
                                        history,
                                    },
                                );
                                Ok(json!({ "sessionId": sid }))
                            }
                            Err(e) => Err((-32000, format!("failed to load session {sid}: {e:#}"))),
                        }
                    }
                }
            }
            "session/prompt" => {
                let sid = params["sessionId"].as_str().unwrap_or("").to_string();
                match (runtime, sessions.get_mut(&sid)) {
                    (_, None) => Err((-32602, format!("unknown sessionId: {sid}"))),
                    (None, Some(sess)) => {
                        let root_arg = sess
                            .requested_cwd
                            .clone()
                            .or_else(|| root_opt.map(String::from));
                        match workspace_root(root_arg) {
                            Ok(first_root) => {
                                if !sess.log_started {
                                    let _ = SessionLog::file(&sess.log_path).append(
                                        "session_start",
                                        json!({"session_id": sid, "protocol": "acp"}),
                                    );
                                    sess.log_started = true;
                                }
                                let first_log = sess.log_path.clone();
                                return Ok(Some(AcpBootstrap {
                                    state,
                                    req_rx,
                                    sessions,
                                    seq,
                                    first_prompt: req,
                                    first_root,
                                    first_log,
                                }));
                            }
                            Err(e) => Err((-32000, format!("{e:#}"))),
                        }
                    }
                    (Some((ctx, _, _, steps)), Some(sess)) => {
                        let text = extract_acp_prompt_text(&params["prompt"]);
                        state.set_session(&sid);
                        cancel.reset();
                        match Agent::run_from_context(ctx, &mut sess.history, &text, steps) {
                            Ok(_) => Ok(json!({ "stopReason": "end_turn" })),
                            Err(_) if cancel.is_cancelled() => {
                                Ok(json!({ "stopReason": "cancelled" }))
                            }
                            Err(e) => Err((-32000, format!("{e:#}"))),
                        }
                    }
                }
            }
            other => Err((-32601, format!("method not found: {other}"))),
        };

        if let Some(req_id) = id {
            let msg = match reply {
                Ok(result) => json!({ "jsonrpc": "2.0", "id": req_id, "result": result }),
                Err((code, message)) => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": { "code": code, "message": message }
                }),
            };
            state.send_json(&msg);
        }
    }
}

fn run_acp_stdio(
    ctx: &Context,
    root: &std::path::Path,
    cancel: &keel_agent::CancelToken,
    mut boot: AcpBootstrap,
    sys_text: &str,
    default_log: Option<&str>,
    steps_opt: Option<usize>,
) -> anyhow::Result<()> {
    for sess in boot.sessions.values_mut() {
        sess.history.insert(
            0,
            Message::System {
                text: sys_text.into(),
            },
        );
    }
    acp_drive_loop(
        boot.state,
        boot.req_rx,
        boot.sessions,
        boot.seq,
        Some(boot.first_prompt),
        cancel,
        None,
        default_log,
        Some((ctx, root, sys_text, steps_opt.unwrap_or(16))),
    )?;
    Ok(())
}

struct AcpSessionState {
    requested_cwd: Option<String>,
    log_path: String,
    log_started: bool,
    history: Vec<Message>,
}

struct AcpBootstrap {
    state: Arc<AcpState>,
    req_rx: std::sync::mpsc::Receiver<serde_json::Value>,
    sessions: std::collections::HashMap<String, AcpSessionState>,
    seq: u64,
    first_prompt: serde_json::Value,
    first_root: std::path::PathBuf,
    first_log: String,
}

impl AcpBootstrap {
    fn send_first_prompt_error(&self, error: &anyhow::Error) {
        if let Some(req_id) = self.first_prompt.get("id") {
            self.state.send_json(&json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": { "code": -32000, "message": format!("{error:#}") }
            }));
        }
    }
}

fn acp_non_empty(params: &serde_json::Value, key: &str) -> Option<String> {
    params
        .get(key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn acp_default_log_path(sid: &str, default_log: Option<&str>) -> String {
    if let Some(p) = default_log {
        return p.to_string();
    }
    let base = std::env::var("HOME")
        .map(|h| std::path::PathBuf::from(h).join(".keel/sessions"))
        .unwrap_or_else(|_| std::env::temp_dir().join("keel-sessions"));
    base.join(format!("{sid}.jsonl"))
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::{
        args, help_text, load_cli_config_from, local_addr_from_url, parse_thinking_budget,
        resolve_provider_settings_with_probe, CliConfig, DEFAULT_THINKING_BUDGET, FULL_HELP,
        SHORT_HELP,
    };

    #[test]
    fn cli_config_reads_optional_fields() {
        let dir = std::env::temp_dir().join(format!("keel_cfg_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("config.json");
        std::fs::write(
            &path,
            r#"{"base_url":"http://127.0.0.1:8080/v1","model":"bonsai-9b","api_key":""}"#,
        )
        .unwrap();
        assert_eq!(
            load_cli_config_from(&path).unwrap(),
            CliConfig {
                base_url: Some("http://127.0.0.1:8080/v1".into()),
                model: Some("bonsai-9b".into()),
                api_key: None,
                ..CliConfig::default()
            }
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_config_missing_file_returns_default() {
        let path =
            std::env::temp_dir().join(format!("keel_cfg_missing_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        assert_eq!(load_cli_config_from(&path).unwrap(), CliConfig::default());
    }

    #[test]
    fn cli_config_invalid_json_returns_error() {
        let dir = std::env::temp_dir().join(format!("keel_cfg_bad_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("config.json");
        std::fs::write(&path, "{not valid json").unwrap();
        let err = load_cli_config_from(&path).unwrap_err().to_string();
        assert!(err.contains("invalid JSON in config file"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_provider_prefers_local_probe_when_unconfigured() {
        let res = resolve_provider_settings_with_probe(None, None, None, false, |addr| {
            assert_eq!(addr, None);
            Some(("bonsai-9b".into(), "http://127.0.0.1:8080/v1".into()))
        })
        .unwrap();
        assert_eq!(res, ("bonsai-9b".into(), "http://127.0.0.1:8080/v1".into()));
    }

    #[test]
    fn resolve_provider_probes_explicit_local_base_url() {
        assert_eq!(
            local_addr_from_url("http://localhost:8199/v1").as_deref(),
            Some("127.0.0.1:8199")
        );
        let res = resolve_provider_settings_with_probe(
            None,
            Some("http://localhost:8199/v1".into()),
            None,
            false,
            |addr| {
                assert_eq!(addr, Some("127.0.0.1:8199"));
                Some(("qwen-local".into(), "http://127.0.0.1:8199/v1".into()))
            },
        )
        .unwrap();
        assert_eq!(
            res,
            ("qwen-local".into(), "http://localhost:8199/v1".into())
        );
    }

    #[test]
    fn resolve_provider_fails_clearly_when_no_server_and_no_key() {
        let err = resolve_provider_settings_with_probe(None, None, None, false, |_| None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no local model server is running"));
        assert!(err.contains("llama-server"));
    }

    #[test]
    fn resolve_provider_keeps_deepseek_when_api_key_is_present() {
        let res =
            resolve_provider_settings_with_probe(None, None, Some("sk-test"), false, |_| None)
                .unwrap();
        assert_eq!(
            res,
            ("deepseek-chat".into(), "https://api.deepseek.com".into())
        );
    }

    #[test]
    fn plugin_profile_resolves_builtin_and_custom_lists() {
        use super::PluginProfile;
        let minimal = PluginProfile::resolve(Some("minimal"), None).unwrap();
        assert_eq!(minimal.name, "minimal");
        assert!(!minimal.has("plan"));
        assert!(!minimal.has("epistemic"));

        let standard = PluginProfile::resolve(Some("standard"), None).unwrap();
        assert!(standard.has("plan"));
        assert!(standard.has("lsp"));
        assert!(!standard.has("speculate"));
        assert!(!standard.has("epistemic"));

        let full = PluginProfile::resolve(None, None).unwrap();
        assert_eq!(full.name, "full");
        assert!(full.has("epistemic"));
        assert!(full.has("mcp"));

        let custom =
            PluginProfile::resolve(None, Some(&["plan".into(), "checkpoint".into()])).unwrap();
        assert_eq!(custom.name, "custom");
        assert!(custom.has("plan"));
        assert!(custom.has("checkpoint"));
        assert!(!custom.has("lsp"));

        assert!(PluginProfile::resolve(Some("bogus"), None).is_err());
        assert!(PluginProfile::resolve(None, Some(&["not_a_plugin".into()])).is_err());
    }

    #[test]
    fn cli_config_reads_profile_and_plugins() {
        let dir = std::env::temp_dir().join(format!("keel_prof_cfg_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("config.json");
        std::fs::write(
            &path,
            r#"{"profile":"minimal","plugins":["plan","checkpoint"]}"#,
        )
        .unwrap();
        let cfg = load_cli_config_from(&path).unwrap();
        assert_eq!(cfg.profile.as_deref(), Some("minimal"));
        assert_eq!(
            cfg.plugins,
            Some(vec!["plan".to_string(), "checkpoint".to_string()])
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn thinking_budget_env_values() {
        assert_eq!(parse_thinking_budget(None), Some(DEFAULT_THINKING_BUDGET));
        assert_eq!(
            parse_thinking_budget(Some("")),
            Some(DEFAULT_THINKING_BUDGET)
        );
        assert_eq!(parse_thinking_budget(Some("2048")), Some(2048));
        assert_eq!(parse_thinking_budget(Some("0")), None);
        assert_eq!(parse_thinking_budget(Some("OFF")), None);
        assert_eq!(
            parse_thinking_budget(Some("lots")),
            Some(DEFAULT_THINKING_BUDGET)
        );
    }

    #[test]
    fn help_covers_every_command_and_leaves_tasks_alone() {
        let ask = |s: &str| help_text(&s.split(' ').map(String::from).collect::<Vec<_>>());
        for command in args::SUBCOMMANDS {
            let help = ask(&format!("help {command}")).unwrap_or_default();
            assert!(
                help.contains(&format!("  keel {command}")),
                "{command}: {help}"
            );
        }
        assert_eq!(ask("help"), Some(SHORT_HELP.into()));
        assert_eq!(ask("help --all"), Some(FULL_HELP.into()));
        let patch = ask("patch").unwrap();
        assert!(
            patch.contains("--dry-run") && !patch.contains("keel edit"),
            "{patch}"
        );
        assert_eq!(ask("help me fix this"), None);
        assert_eq!(ask("help me"), None);
    }
}
