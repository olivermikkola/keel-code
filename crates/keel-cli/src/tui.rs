//! Keel's terminal cockpit: a session-centric "wake" over the JSON event
//! stream of `keel run --json`.
//!
//! The TUI deliberately does not reimplement the agent loop. It launches the
//! same `keel` binary, renders the streaming NDJSON events, keeps the session
//! log as the source of truth, and lets the composer queue the next prompt
//! while the current turn is still running.

use anyhow::Result;
use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use ratatui::prelude::*;
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, List, ListItem, ListState, Padding, Paragraph, Scrollbar,
    ScrollbarOrientation, ScrollbarState, Wrap,
};
use serde_json::Value;
use std::io::{BufRead, BufReader, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// Canonical Keel palette (see docs/brand/README.md).
const INK: Color = Color::Rgb(10, 17, 18);
const SURFACE: Color = Color::Rgb(16, 26, 28);
const SURFACE_RAISED: Color = Color::Rgb(22, 36, 38);
const BORDER_SUBTLE: Color = Color::Rgb(35, 56, 59);
const FOAM: Color = Color::Rgb(238, 244, 242);
const MUTED: Color = Color::Rgb(140, 163, 160);
const JADE: Color = Color::Rgb(54, 179, 148);
const JADE_BRIGHT: Color = Color::Rgb(118, 223, 194);
const RUST: Color = Color::Rgb(220, 118, 72);
const RUST_BRIGHT: Color = Color::Rgb(240, 148, 103);
const AMBER: Color = Color::Rgb(251, 191, 36);
const ROSE: Color = Color::Rgb(251, 113, 133);
const DIFF_ADD_BG: Color = Color::Rgb(14, 38, 32);
const DIFF_DEL_BG: Color = Color::Rgb(45, 20, 26);
const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const POLL: Duration = Duration::from_millis(60);

const SLASH_COMMANDS: [(&str, PaletteAction, &str); 10] = [
    (
        "/project",
        PaletteAction::SwitchProject,
        "choose project folder",
    ),
    ("/new", PaletteAction::NewSession, "start a fresh session"),
    (
        "/model",
        PaletteAction::ModelPicker,
        "choose local or API model",
    ),
    (
        "/diff",
        PaletteAction::ShowDiff,
        "review workspace git diff",
    ),
    (
        "/sessions",
        PaletteAction::ToggleLogbook,
        "toggle sessions drawer",
    ),
    (
        "/ship",
        PaletteAction::ToggleSidebar,
        "toggle ship status drawer",
    ),
    (
        "/details",
        PaletteAction::ToggleDetails,
        "toggle thinking and tool output",
    ),
    (
        "/clear",
        PaletteAction::ClearWake,
        "clear current transcript view",
    ),
    ("/help", PaletteAction::Help, "show keyboard shortcuts"),
    ("/quit", PaletteAction::Quit, "leave Keel TUI"),
];

const KNOWN_MODELS: [(&str, &str, &str); 7] = [
    (
        "bonsai-9b",
        "Bonsai 2 9B (Local)",
        "http://127.0.0.1:8080/v1",
    ),
    (
        "bonsai-4b",
        "Bonsai 2 4B (Local)",
        "http://127.0.0.1:8080/v1",
    ),
    (
        "bonsai-2b",
        "Bonsai 2 2B (Local)",
        "http://127.0.0.1:8080/v1",
    ),
    (
        "bonsai-27b",
        "Bonsai 2 27B (Local)",
        "http://127.0.0.1:8080/v1",
    ),
    (
        "qwen-27b",
        "Qwen 3.8 27B (Local)",
        "http://127.0.0.1:8080/v1",
    ),
    (
        "kat-coder",
        "Kat Coder (Local :8085)",
        "http://127.0.0.1:8085/v1",
    ),
    (
        "deepseek-chat",
        "DeepSeek V3 (API)",
        "https://api.deepseek.com",
    ),
];

#[derive(Default)]
pub struct Config {
    pub root: PathBuf,
    pub needs_project_pick: bool,
    pub model: String,
    pub base_url: String,
    pub api_key: Option<String>,
    pub yolo: bool,
    pub read_only: bool,
    pub safety_mode: Option<String>,
    pub shadow_vfs: bool,
    pub no_sandbox: bool,
    pub allow_protected: bool,
    pub thinking: Option<String>,
    pub steps: Option<usize>,
    pub max_context_tokens: Option<usize>,
    pub prompt: Option<String>,
    /// Session to open at the start (`keel resume`).
    pub resume: Option<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Focus {
    Logbook,
    Wake,
    Composer,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PaletteAction {
    SwitchProject,
    NewSession,
    ToggleLogbook,
    SearchSessions,
    ModelPicker,
    ToggleSidebar,
    ToggleDetails,
    ShowDiff,
    Help,
    Interrupt,
    ClearWake,
    Quit,
}

impl PaletteAction {
    const ALL: [PaletteAction; 12] = [
        PaletteAction::SwitchProject,
        PaletteAction::NewSession,
        PaletteAction::ToggleLogbook,
        PaletteAction::SearchSessions,
        PaletteAction::ModelPicker,
        PaletteAction::ToggleSidebar,
        PaletteAction::ToggleDetails,
        PaletteAction::ShowDiff,
        PaletteAction::Help,
        PaletteAction::Interrupt,
        PaletteAction::ClearWake,
        PaletteAction::Quit,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::SwitchProject => "Switch project",
            Self::NewSession => "New wake",
            Self::ToggleLogbook => "Toggle log book",
            Self::SearchSessions => "Search log book",
            Self::ModelPicker => "Choose model",
            Self::ToggleSidebar => "Toggle ship status",
            Self::ToggleDetails => "Toggle reasoning/tool detail",
            Self::ShowDiff => "Show git diff",
            Self::Help => "Keyboard help",
            Self::Interrupt => "Interrupt current turn",
            Self::ClearWake => "Clear the wake view",
            Self::Quit => "Quit Keel",
        }
    }

    fn hint(self) -> &'static str {
        match self {
            Self::SwitchProject => "choose which project folder to work in",
            Self::NewSession => "start a fresh session log",
            Self::ToggleLogbook => "show or hide past sessions drawer",
            Self::SearchSessions => "filter the log book by title",
            Self::ModelPicker => "pick a local or API model",
            Self::ToggleSidebar => "show model, sandbox, usage and diffs",
            Self::ToggleDetails => "expand reasoning and tool output",
            Self::ShowDiff => "review the workspace git diff",
            Self::Help => "show every key binding",
            Self::Interrupt => "stop the running keel process",
            Self::ClearWake => "hide the current transcript without deleting the log",
            Self::Quit => "leave the TUI",
        }
    }
}

struct PaletteState {
    query: String,
    selected: usize,
}

struct ModelPickerState {
    selected: usize,
}

struct ProjectPickerState {
    home: PathBuf,
    all: Vec<PathBuf>,
    query: String,
    selected: usize,
    offset: usize,
    list_area: Rect,
}

struct ApprovalPrompt {
    tool: String,
    args: String,
}

struct SessionMeta {
    path: PathBuf,
    title: String,
    turns: usize,
    updated: SystemTime,
}

enum Item {
    User(String),
    Assistant(String),
    Reasoning(String),
    ToolCall { name: String, args: String },
    ToolResult { id: String, output: String },
    FileEdit { path: String, diff: String },
    Notice(String),
    Veto { tool: String, reason: String },
}

struct TurnStats {
    duration_ms: u64,
    tool_calls: usize,
    modified_files: Vec<String>,
    lines_added: usize,
    lines_deleted: usize,
    tests_passed: Option<usize>,
    tests_regressions: Option<usize>,
    estimated_tokens: Option<usize>,
}

impl TurnStats {
    fn from_json(value: &Value) -> Option<Self> {
        Some(Self {
            duration_ms: value.get("duration_ms")?.as_u64().unwrap_or(0),
            tool_calls: value.get("tool_calls").and_then(Value::as_u64).unwrap_or(0) as usize,
            modified_files: value
                .get("modified_files")
                .and_then(Value::as_array)
                .map(|files| {
                    files
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default(),
            lines_added: value
                .get("lines_added")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
            lines_deleted: value
                .get("lines_deleted")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
            tests_passed: value
                .get("tests_passed")
                .and_then(Value::as_u64)
                .map(|n| n as usize),
            tests_regressions: value
                .get("tests_regressions")
                .and_then(Value::as_u64)
                .map(|n| n as usize),
            estimated_tokens: value
                .get("estimated_tokens")
                .and_then(Value::as_u64)
                .map(|n| n as usize),
        })
    }
}

struct App {
    config: Config,
    sessions: Vec<SessionMeta>,
    session_idx: usize,
    session_state: ListState,
    current_log: Option<PathBuf>,
    session_title: String,
    items: Vec<Item>,
    model: String,
    base_url: String,
    running: bool,
    interrupted: bool,
    child_pid: Option<i32>,
    child_stdin: Option<std::process::ChildStdin>,
    pending_approval: Option<ApprovalPrompt>,
    pending_prompts: Vec<String>,
    input: Vec<char>,
    cursor: usize,
    history: Vec<String>,
    history_idx: Option<usize>,
    slash_selected: usize,
    logbook_area: Rect,
    wake_area: Rect,
    composer_area: Rect,
    focus: Focus,
    message_scroll: usize,
    auto_scroll: bool,
    show_logbook: bool,
    show_sidebar: bool,
    show_details: bool,
    show_help: bool,
    show_diff: bool,
    diff_text: String,
    diff_error: Option<String>,
    diff_scroll: usize,
    palette: Option<PaletteState>,
    model_picker: Option<ModelPickerState>,
    project_picker: Option<ProjectPickerState>,
    search_active: bool,
    search_query: String,
    last_stats: Option<TurnStats>,
    stderr_tail: Vec<String>,
    status: String,
    error: Option<String>,
    animation: u64,
    quit: bool,
    rx: Option<Receiver<AgentEvent>>,
}

enum AgentEvent {
    Line(String),
    Stderr(String),
    Exited(Option<i32>),
}

impl App {
    fn new(config: Config) -> Self {
        let model = config.model.clone();
        let base_url = config.base_url.clone();
        let needs_pick = config.needs_project_pick;
        let mut app = Self {
            config,
            sessions: Vec::new(),
            session_idx: 0,
            session_state: ListState::default(),
            current_log: None,
            session_title: "New wake".to_string(),
            items: Vec::new(),
            model,
            base_url,
            running: false,
            interrupted: false,
            child_pid: None,
            child_stdin: None,
            pending_approval: None,
            pending_prompts: Vec::new(),
            input: Vec::new(),
            cursor: 0,
            history: Vec::new(),
            history_idx: None,
            slash_selected: 0,
            logbook_area: Rect::default(),
            wake_area: Rect::default(),
            composer_area: Rect::default(),
            focus: Focus::Composer,
            message_scroll: 0,
            auto_scroll: true,
            show_logbook: false,
            show_sidebar: false,
            show_details: false,
            show_help: false,
            show_diff: false,
            diff_text: String::new(),
            diff_error: None,
            diff_scroll: 0,
            palette: None,
            model_picker: None,
            project_picker: None,
            search_active: false,
            search_query: String::new(),
            last_stats: None,
            stderr_tail: Vec::new(),
            status: "Ready".to_string(),
            error: None,
            animation: 0,
            quit: false,
            rx: None,
        };
        if needs_pick {
            app.open_project_picker();
        }
        app
    }

    fn scan_sessions(&mut self) {
        self.sessions = scan_sessions();
        self.session_idx = self.session_idx.min(self.sessions.len().saturating_sub(1));
        self.session_state
            .select((!self.sessions.is_empty()).then_some(self.session_idx));
    }

    fn filtered_sessions(&self) -> Vec<usize> {
        let query = self.search_query.trim().to_lowercase();
        self.sessions
            .iter()
            .enumerate()
            .filter(|(_, session)| {
                query.is_empty() || session.title.to_lowercase().contains(&query)
            })
            .map(|(index, _)| index)
            .collect()
    }

    fn move_session(&mut self, delta: isize) {
        let visible = self.filtered_sessions();
        if visible.is_empty() {
            return;
        }
        let current = visible
            .iter()
            .position(|index| *index == self.session_idx)
            .unwrap_or(0);
        let next = (current as isize + delta).rem_euclid(visible.len() as isize) as usize;
        self.session_idx = visible[next];
    }

    fn load_session(&mut self, index: usize) {
        let Some(session) = self.sessions.get(index) else {
            return;
        };
        self.current_log = Some(session.path.clone());
        self.session_title = session.title.clone();
        self.items = load_session_items(&session.path);
        self.session_idx = index;
        self.message_scroll = 0;
        self.auto_scroll = true;
        self.focus = Focus::Wake;
        self.status = format!("Loaded {}", session.path.display());
        self.last_stats = None;
        self.stderr_tail.clear();
    }

    fn new_session(&mut self) {
        if self.running {
            self.interrupt();
        }
        self.current_log = None;
        self.session_title = "New wake".to_string();
        self.items.clear();
        self.last_stats = None;
        self.stderr_tail.clear();
        self.message_scroll = 0;
        self.auto_scroll = true;
        self.focus = Focus::Composer;
        self.status = "New wake".to_string();
    }

    fn log_path(&self) -> PathBuf {
        if let Some(path) = &self.current_log {
            return path.clone();
        }
        let sessions = sessions_dir();
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_millis())
            .unwrap_or(0);
        sessions.join(format!("tui-{stamp}.jsonl"))
    }

    fn start_turn(&mut self, prompt: String) {
        if prompt.trim().is_empty() || self.running {
            return;
        }
        if self.config.needs_project_pick {
            self.pending_prompts.push(prompt);
            self.open_project_picker();
            self.status = "Pick a project first".to_string();
            return;
        }
        let log = self.log_path();
        self.current_log = Some(log.clone());
        if self.session_title == "New wake" {
            self.session_title = truncate(&prompt, 36);
        }
        self.items.push(Item::User(prompt.clone()));
        let mut command = Command::new(std::env::current_exe().unwrap_or_else(|_| "keel".into()));
        command
            .arg("run")
            .arg("--json")
            .arg("--root")
            .arg(&self.config.root)
            .arg("--model")
            .arg(&self.model)
            .arg("--base-url")
            .arg(&self.base_url)
            .arg("--log")
            .arg(&log)
            .current_dir(&self.config.root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if log.exists()
            && std::fs::metadata(&log)
                .map(|m| m.len() > 0)
                .unwrap_or(false)
        {
            command.arg("--resume").arg(&log);
        }
        if self.config.yolo {
            command.arg("--yolo");
        }
        if self.config.read_only {
            command.arg("--read-only");
        }
        if self.config.shadow_vfs {
            command.arg("--shadow");
        }
        if self.config.no_sandbox {
            command.arg("--no-sandbox");
        }
        if self.config.allow_protected {
            command.arg("--allow-protected");
        }
        if let Some(mode) = &self.config.safety_mode {
            command.arg("--safety-mode").arg(mode);
        }
        if let Some(steps) = self.config.steps {
            command.arg("--steps").arg(steps.to_string());
        }
        if let Some(tokens) = self.config.max_context_tokens {
            command.arg("--max-context-tokens").arg(tokens.to_string());
        }
        if let Some(thinking) = &self.config.thinking {
            command.env("KEEL_THINKING", thinking);
        }
        if let Some(api_key) = &self.config.api_key {
            command.env("KEEL_API_KEY", api_key);
        }
        command.arg("--").arg(&prompt);
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }

        match command.spawn() {
            Ok(mut child) => {
                let pid = child.id() as i32;
                self.child_stdin = child.stdin.take();
                let stdout = child.stdout.take();
                let stderr = child.stderr.take();
                let (tx, rx) = mpsc::channel();
                if let Some(stdout) = stdout {
                    let tx = tx.clone();
                    std::thread::spawn(move || read_lines(stdout, tx, false));
                }
                if let Some(stderr) = stderr {
                    let tx = tx.clone();
                    std::thread::spawn(move || read_lines(stderr, tx, true));
                }
                std::thread::spawn(move || {
                    let code = child.wait().ok().and_then(|status| status.code());
                    // Give the stdout reader a moment to flush the last events
                    // before the TUI decides the turn is over.
                    std::thread::sleep(Duration::from_millis(120));
                    let _ = tx.send(AgentEvent::Exited(code));
                });
                self.rx = Some(rx);
                self.child_pid = Some(pid);
                self.running = true;
                self.interrupted = false;
                self.error = None;
                self.status = format!("Running · {}", self.model);
                self.auto_scroll = true;
            }
            Err(error) => {
                self.error = Some(format!("cannot start keel: {error}"));
                self.running = false;
                self.child_stdin = None;
            }
        }
    }

    fn answer_approval(&mut self, decision: &str) {
        if let Some(stdin) = self.child_stdin.as_mut() {
            let _ = writeln!(stdin, "{decision}");
            let _ = stdin.flush();
        }
        self.pending_approval = None;
        self.status = format!("Approval: {decision}");
    }

    fn interrupt(&mut self) {
        if !self.running {
            return;
        }
        if let Some(pid) = self.child_pid {
            #[cfg(unix)]
            unsafe {
                if libc::kill(-pid, libc::SIGTERM) != 0 {
                    libc::kill(pid, libc::SIGTERM);
                }
            }
            #[cfg(not(unix))]
            {
                let _ = pid;
            }
        }
        self.interrupted = true;
        self.status = "Interrupting…".to_string();
    }

    fn slash_matches(&self) -> Vec<(&'static str, PaletteAction, &'static str)> {
        if self.focus != Focus::Composer || !self.input.starts_with(&['/']) {
            return Vec::new();
        }
        let text: String = self.input.iter().collect();
        if text.contains('\n') || text.contains(' ') {
            return Vec::new();
        }
        let needle = text.to_lowercase();
        SLASH_COMMANDS
            .into_iter()
            .filter(|(cmd, _, _)| cmd.starts_with(&needle))
            .collect()
    }

    fn history_step(&mut self, older: bool) {
        if self.history.is_empty() {
            return;
        }
        let next = match (self.history_idx, older) {
            (None, true) => Some(self.history.len() - 1),
            (None, false) => None,
            (Some(0), true) => Some(0),
            (Some(i), true) => Some(i - 1),
            (Some(i), false) if i + 1 < self.history.len() => Some(i + 1),
            (Some(_), false) => None,
        };
        self.history_idx = next;
        self.input = next
            .map(|i| self.history[i].chars().collect())
            .unwrap_or_default();
        self.cursor = self.input.len();
    }

    fn submit(&mut self) {
        let matches = self.slash_matches();
        if !matches.is_empty() {
            let idx = self.slash_selected.min(matches.len() - 1);
            let (_, action, _) = matches[idx];
            self.input.clear();
            self.cursor = 0;
            self.slash_selected = 0;
            self.execute_palette_action(action);
            return;
        }
        let prompt: String = self.input.iter().collect();
        let prompt = prompt.trim().to_string();
        if prompt.is_empty() {
            return;
        }
        if self.history.last().map(String::as_str) != Some(prompt.as_str()) {
            self.history.push(prompt.clone());
        }
        self.history_idx = None;
        self.input.clear();
        self.cursor = 0;
        self.slash_selected = 0;
        if self.running {
            self.pending_prompts.push(prompt);
            self.status = format!("Running · {} queued", self.pending_prompts.len());
            return;
        }
        self.start_turn(prompt);
    }

    fn drain_agent(&mut self) {
        let Some(rx) = self.rx.take() else {
            return;
        };
        let mut keep_receiver = true;
        loop {
            match rx.try_recv() {
                Ok(AgentEvent::Line(line)) => self.handle_agent_line(&line),
                Ok(AgentEvent::Stderr(line)) => {
                    if !line.trim().is_empty() {
                        self.stderr_tail.push(line);
                        if self.stderr_tail.len() > 20 {
                            self.stderr_tail.remove(0);
                        }
                    }
                }
                Ok(AgentEvent::Exited(code)) => {
                    self.running = false;
                    self.child_pid = None;
                    self.child_stdin = None;
                    self.pending_approval = None;
                    self.rx = None;
                    keep_receiver = false;
                    if let Some(prompt) = self.pending_prompts.first().cloned() {
                        self.pending_prompts.remove(0);
                        self.start_turn(prompt);
                    } else if self.interrupted {
                        self.status = "Interrupted".to_string();
                        self.interrupted = false;
                    } else if code == Some(0) {
                        self.status = "Turn complete".to_string();
                    } else {
                        self.status = format!("Exited with {:?}", code);
                    }
                    self.scan_sessions();
                    break;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.rx = None;
                    keep_receiver = false;
                    break;
                }
            }
        }
        if keep_receiver {
            self.rx = Some(rx);
        }
    }

    fn handle_agent_line(&mut self, line: &str) {
        let Ok(value) = serde_json::from_str::<Value>(line.trim()) else {
            return;
        };
        match value.get("type").and_then(Value::as_str).unwrap_or("") {
            "text" => {
                let text = value
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if text.is_empty() {
                    return;
                }
                if let Some(Item::Assistant(existing)) = self.items.last_mut() {
                    existing.push_str(text);
                } else {
                    self.items.push(Item::Assistant(text.to_string()));
                }
                self.auto_scroll = true;
            }
            "reasoning" => {
                let text = value
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if text.is_empty() {
                    return;
                }
                if let Some(Item::Reasoning(existing)) = self.items.last_mut() {
                    existing.push_str(text);
                } else {
                    self.items.push(Item::Reasoning(text.to_string()));
                }
                self.auto_scroll = true;
            }
            "tool_call" => {
                let name = value
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("tool")
                    .to_string();
                let args = value
                    .get("arguments")
                    .map(format_tool_args)
                    .unwrap_or_default();
                self.items.push(Item::ToolCall { name, args });
                self.auto_scroll = true;
            }
            "tool_result" => {
                let id = value
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let output = value
                    .get("output")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                self.items.push(Item::ToolResult { id, output });
                self.auto_scroll = true;
            }
            "file_edit" => {
                let path = value
                    .get("path")
                    .and_then(Value::as_str)
                    .unwrap_or("file")
                    .to_string();
                let diff = value
                    .get("diff")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                self.items.push(Item::FileEdit { path, diff });
                self.auto_scroll = true;
            }
            "turn_summary" => {
                if let Some(summary) = value.get("summary") {
                    self.last_stats = TurnStats::from_json(summary);
                }
            }
            "sentinel_veto" => {
                self.items.push(Item::Veto {
                    tool: value
                        .get("tool_name")
                        .and_then(Value::as_str)
                        .unwrap_or("tool")
                        .to_string(),
                    reason: value
                        .get("reason")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                });
            }
            "approval_request" => {
                let tool = value
                    .get("tool")
                    .and_then(Value::as_str)
                    .unwrap_or("tool")
                    .to_string();
                let args = value
                    .get("arguments")
                    .map(|args| compact_json(args, 240))
                    .unwrap_or_default();
                self.pending_approval = Some(ApprovalPrompt {
                    tool: tool.clone(),
                    args,
                });
                self.status = format!("Approval required: {tool}");
            }
            "done" => {
                let status = value.get("status").and_then(Value::as_str).unwrap_or("ok");
                if status != "ok" {
                    let error = value
                        .get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("turn failed");
                    self.items.push(Item::Notice(error.to_string()));
                }
            }
            _ => {}
        }
    }

    fn handle_key(&mut self, key: KeyEvent) {
        if key.kind == KeyEventKind::Release {
            return;
        }
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            self.quit = true;
            return;
        }
        if self.pending_approval.is_some() {
            match key.code {
                KeyCode::Char('y') | KeyCode::Enter => self.answer_approval("allow"),
                KeyCode::Char('a') => self.answer_approval("always"),
                KeyCode::Char('n') | KeyCode::Esc => self.answer_approval("deny"),
                _ => {}
            }
            return;
        }
        if self.show_diff {
            match key.code {
                KeyCode::Esc | KeyCode::Char('q') => self.show_diff = false,
                KeyCode::Char('j') | KeyCode::Down => {
                    self.diff_scroll = self.diff_scroll.saturating_add(1);
                }
                KeyCode::Char('k') | KeyCode::Up => {
                    self.diff_scroll = self.diff_scroll.saturating_sub(1);
                }
                KeyCode::PageDown => {
                    self.diff_scroll = self.diff_scroll.saturating_add(15);
                }
                KeyCode::PageUp => {
                    self.diff_scroll = self.diff_scroll.saturating_sub(15);
                }
                KeyCode::Char('g') => self.diff_scroll = 0,
                KeyCode::Char('G') => self.diff_scroll = usize::MAX / 2,
                _ => {}
            }
            return;
        }
        if self.show_help {
            if matches!(
                key.code,
                KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('?')
            ) {
                self.show_help = false;
            }
            return;
        }
        if self.palette.is_some() {
            self.handle_palette_key(key);
            return;
        }
        if self.model_picker.is_some() {
            self.handle_model_picker_key(key);
            return;
        }
        if self.project_picker.is_some() {
            self.handle_project_picker_key(key);
            return;
        }
        if key.code == KeyCode::Char('p') && key.modifiers.contains(KeyModifiers::CONTROL) {
            self.palette = Some(PaletteState {
                query: String::new(),
                selected: 0,
            });
            return;
        }
        if key.code == KeyCode::Char('b') && key.modifiers.contains(KeyModifiers::CONTROL) {
            self.toggle_logbook();
            return;
        }
        if self.search_active {
            match key.code {
                KeyCode::Esc => {
                    self.search_active = false;
                    self.search_query.clear();
                }
                KeyCode::Enter => {
                    self.search_active = false;
                    self.load_session(self.session_idx);
                }
                KeyCode::Backspace => {
                    self.search_query.pop();
                }
                KeyCode::Down => self.move_session(1),
                KeyCode::Up => self.move_session(-1),
                KeyCode::Char(character)
                    if !key.modifiers.contains(KeyModifiers::CONTROL)
                        && !key.modifiers.contains(KeyModifiers::ALT) =>
                {
                    self.search_query.push(character);
                }
                _ => {}
            }
            return;
        }

        match key.code {
            KeyCode::Tab => {
                let matches = self.slash_matches();
                if !matches.is_empty() {
                    let idx = self.slash_selected.min(matches.len() - 1);
                    self.input = matches[idx].0.chars().collect();
                    self.cursor = self.input.len();
                    self.slash_selected = 0;
                    return;
                }
                self.focus = match self.focus {
                    Focus::Logbook => Focus::Wake,
                    Focus::Wake => Focus::Composer,
                    Focus::Composer => {
                        if self.show_logbook {
                            Focus::Logbook
                        } else {
                            Focus::Wake
                        }
                    }
                };
            }
            KeyCode::Esc => {
                if self.focus == Focus::Composer {
                    self.focus = Focus::Wake;
                } else if self.running {
                    self.interrupt();
                } else {
                    self.focus = Focus::Wake;
                }
            }
            KeyCode::PageUp => {
                self.auto_scroll = false;
                self.message_scroll = self.message_scroll.saturating_sub(10);
            }
            KeyCode::PageDown => {
                self.message_scroll = self.message_scroll.saturating_add(10);
            }
            _ => {}
        }

        match self.focus {
            Focus::Logbook => match key.code {
                KeyCode::Char('q') => self.quit = true,
                KeyCode::Char('j') | KeyCode::Down => self.move_session(1),
                KeyCode::Char('k') | KeyCode::Up => self.move_session(-1),
                KeyCode::Enter => self.load_session(self.session_idx),
                KeyCode::Char('n') => self.new_session(),
                KeyCode::Char('s') => self.toggle_logbook(),
                KeyCode::Char('/') => {
                    self.search_active = true;
                    self.search_query.clear();
                }
                KeyCode::Char('i') => self.focus = Focus::Composer,
                KeyCode::Char('?') => self.show_help = true,
                KeyCode::Char('D') => self.open_diff(),
                KeyCode::Char('m') => self.open_model_picker(),
                KeyCode::Char('p') => self.open_project_picker(),
                KeyCode::Char(':') => {
                    self.palette = Some(PaletteState {
                        query: String::new(),
                        selected: 0,
                    })
                }
                _ => {}
            },
            Focus::Wake => match key.code {
                KeyCode::Char('q') => self.quit = true,
                KeyCode::Char('j') | KeyCode::Down => {
                    self.auto_scroll = false;
                    self.message_scroll = self.message_scroll.saturating_add(1);
                }
                KeyCode::Char('k') | KeyCode::Up => {
                    self.auto_scroll = false;
                    self.message_scroll = self.message_scroll.saturating_sub(1);
                }
                KeyCode::Char('g') => {
                    self.auto_scroll = false;
                    self.message_scroll = 0;
                }
                KeyCode::Char('G') => self.auto_scroll = true,
                KeyCode::Char('i') => self.focus = Focus::Composer,
                KeyCode::Char('n') => self.new_session(),
                KeyCode::Char('s') => self.toggle_logbook(),
                KeyCode::Char('v') => self.show_sidebar = !self.show_sidebar,
                KeyCode::Char('d') => self.show_details = !self.show_details,
                KeyCode::Char('D') => self.open_diff(),
                KeyCode::Char('m') => self.open_model_picker(),
                KeyCode::Char('p') => self.open_project_picker(),
                KeyCode::Char('?') => self.show_help = true,
                KeyCode::Char(':') => {
                    self.palette = Some(PaletteState {
                        query: String::new(),
                        selected: 0,
                    })
                }
                KeyCode::Char('x') => self.interrupt(),
                _ => {}
            },
            Focus::Composer => match key.code {
                KeyCode::Enter
                    if key.modifiers.contains(KeyModifiers::SHIFT)
                        || key.modifiers.contains(KeyModifiers::ALT) =>
                {
                    self.input.insert(self.cursor, '\n');
                    self.cursor += 1;
                    self.slash_selected = 0;
                }
                KeyCode::Char('j') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.input.insert(self.cursor, '\n');
                    self.cursor += 1;
                    self.slash_selected = 0;
                }
                KeyCode::Enter => self.submit(),
                KeyCode::Up => {
                    let matches = self.slash_matches();
                    if !matches.is_empty() {
                        self.slash_selected = self
                            .slash_selected
                            .checked_sub(1)
                            .unwrap_or(matches.len() - 1);
                    } else {
                        self.history_step(true);
                    }
                }
                KeyCode::Down => {
                    let matches = self.slash_matches();
                    if !matches.is_empty() {
                        self.slash_selected = (self.slash_selected + 1) % matches.len();
                    } else {
                        self.history_step(false);
                    }
                }
                KeyCode::Backspace => {
                    if self.cursor > 0 {
                        self.cursor -= 1;
                        self.input.remove(self.cursor);
                        self.slash_selected = 0;
                        self.history_idx = None;
                    }
                }
                KeyCode::Delete => {
                    if self.cursor < self.input.len() {
                        self.input.remove(self.cursor);
                        self.slash_selected = 0;
                    }
                }
                KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
                KeyCode::Right => {
                    if self.cursor < self.input.len() {
                        self.cursor += 1;
                    }
                }
                KeyCode::Home => self.cursor = 0,
                KeyCode::End => self.cursor = self.input.len(),
                KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.input.clear();
                    self.cursor = 0;
                    self.slash_selected = 0;
                    self.history_idx = None;
                }
                KeyCode::Char('w') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    while self.cursor > 0 && self.input[self.cursor - 1].is_whitespace() {
                        self.cursor -= 1;
                        self.input.remove(self.cursor);
                    }
                    while self.cursor > 0 && !self.input[self.cursor - 1].is_whitespace() {
                        self.cursor -= 1;
                        self.input.remove(self.cursor);
                    }
                    self.slash_selected = 0;
                }
                KeyCode::Char(character)
                    if !key.modifiers.contains(KeyModifiers::CONTROL)
                        && !key.modifiers.contains(KeyModifiers::ALT) =>
                {
                    self.input.insert(self.cursor, character);
                    self.cursor += 1;
                    self.slash_selected = 0;
                    self.history_idx = None;
                }
                _ => {}
            },
        }
    }

    fn handle_mouse(&mut self, mouse: MouseEvent) {
        let (col, row) = (mouse.column, mouse.row);
        if let Some(picker) = self.project_picker.as_mut() {
            let shown = filter_folders(&picker.all, &picker.query, &picker.home);
            match mouse.kind {
                MouseEventKind::ScrollUp => {
                    picker.selected = picker.selected.saturating_sub(1);
                }
                MouseEventKind::ScrollDown if !shown.is_empty() => {
                    picker.selected = (picker.selected + 1).min(shown.len() - 1);
                }
                MouseEventKind::Down(MouseButton::Left) => {
                    if let Some(idx) =
                        clicked_row(picker.list_area, picker.offset, shown.len(), col, row)
                    {
                        if let Some(picked) = shown.get(idx).cloned() {
                            self.choose_project(picked);
                        }
                    }
                }
                _ => {}
            }
            return;
        }
        if self.palette.is_some() {
            let count = self.filtered_palette_actions().len();
            if let Some(palette) = self.palette.as_mut() {
                match mouse.kind {
                    MouseEventKind::ScrollUp if count > 0 => {
                        palette.selected = palette.selected.saturating_sub(1);
                    }
                    MouseEventKind::ScrollDown if count > 0 => {
                        palette.selected = (palette.selected + 1).min(count - 1);
                    }
                    _ => {}
                }
            }
            return;
        }
        if let Some(picker) = self.model_picker.as_mut() {
            match mouse.kind {
                MouseEventKind::ScrollUp => {
                    picker.selected = picker.selected.saturating_sub(1);
                }
                MouseEventKind::ScrollDown => {
                    picker.selected = (picker.selected + 1).min(KNOWN_MODELS.len() - 1);
                }
                _ => {}
            }
            return;
        }
        match mouse.kind {
            MouseEventKind::ScrollUp => {
                if self.show_diff {
                    self.diff_scroll = self.diff_scroll.saturating_sub(3);
                } else if self.show_logbook && rect_contains(self.logbook_area, col, row) {
                    self.move_session(-1);
                } else {
                    self.auto_scroll = false;
                    self.message_scroll = self.message_scroll.saturating_sub(3);
                }
            }
            MouseEventKind::ScrollDown => {
                if self.show_diff {
                    self.diff_scroll = self.diff_scroll.saturating_add(3);
                } else if self.show_logbook && rect_contains(self.logbook_area, col, row) {
                    self.move_session(1);
                } else {
                    self.message_scroll = self.message_scroll.saturating_add(3);
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if self.pending_approval.is_some()
                    || self.show_help
                    || self.palette.is_some()
                    || self.model_picker.is_some()
                    || self.project_picker.is_some()
                    || self.show_diff
                {
                    return;
                }
                if rect_contains(self.composer_area, col, row) {
                    self.focus = Focus::Composer;
                } else if self.show_logbook && rect_contains(self.logbook_area, col, row) {
                    self.focus = Focus::Logbook;
                    let inner = self.logbook_area.inner(Margin::new(1, 1));
                    let visible = self.filtered_sessions();
                    if let Some(rel) = row.checked_sub(inner.y) {
                        let idx = self.session_state.offset() + usize::from(rel / 2);
                        if let Some(&session_idx) = visible.get(idx) {
                            self.session_idx = session_idx;
                            self.load_session(session_idx);
                        }
                    }
                } else if rect_contains(self.wake_area, col, row) {
                    self.focus = Focus::Wake;
                }
            }
            _ => {}
        }
    }

    fn open_model_picker(&mut self) {
        let selected = KNOWN_MODELS
            .iter()
            .position(|(id, _, _)| *id == self.model)
            .unwrap_or(0);
        self.model_picker = Some(ModelPickerState { selected });
    }

    fn open_diff(&mut self) {
        self.show_diff = true;
        self.diff_scroll = 0;
        self.diff_error = None;
        self.diff_text.clear();
        let mut command = Command::new("git");
        command.arg("diff").arg("--no-color");
        if let Some(stats) = &self.last_stats {
            if !stats.modified_files.is_empty() {
                command.arg("--");
                for file in &stats.modified_files {
                    command.arg(file);
                }
            }
        }
        command.current_dir(&self.config.root);
        match command.output() {
            Ok(output) if output.status.success() => {
                let text = String::from_utf8_lossy(&output.stdout).to_string();
                if text.trim().is_empty() {
                    self.diff_error = Some("No changes in the workspace.".to_string());
                } else {
                    self.diff_text = text;
                }
            }
            Ok(output) => {
                self.diff_error = Some(String::from_utf8_lossy(&output.stderr).trim().to_string());
            }
            Err(error) => {
                self.diff_error = Some(format!("cannot run git diff: {error}"));
            }
        }
    }

    fn open_project_picker(&mut self) {
        let home = std::env::var_os("HOME")
            .and_then(|h| std::fs::canonicalize(h).ok())
            .unwrap_or_else(|| PathBuf::from("/"));
        let all = project_folders(&home);
        self.project_picker = Some(ProjectPickerState {
            home,
            all,
            query: String::new(),
            selected: 0,
            offset: 0,
            list_area: Rect::default(),
        });
    }

    fn choose_project(&mut self, picked: PathBuf) {
        let home = self
            .project_picker
            .as_ref()
            .map(|p| p.home.clone())
            .or_else(|| std::env::var_os("HOME").and_then(|h| std::fs::canonicalize(h).ok()));
        let canonical = std::fs::canonicalize(&picked).unwrap_or(picked);
        if canonical == Path::new("/") || home.as_deref() == Some(canonical.as_path()) {
            self.error = Some("Pick a project folder, not home or /".to_string());
            return;
        }
        if let Some(home) = &home {
            remember_workspace(home, &canonical);
        }
        let _ = std::env::set_current_dir(&canonical);
        self.config.root = canonical.clone();
        self.config.needs_project_pick = false;
        self.project_picker = None;
        self.error = None;
        self.focus = Focus::Composer;
        self.status = format!("Project: {}", canonical.display());
        if !self.pending_prompts.is_empty() && !self.running {
            let next = self.pending_prompts.remove(0);
            self.start_turn(next);
        }
    }

    fn handle_project_picker_key(&mut self, key: KeyEvent) {
        let Some(picker) = self.project_picker.as_mut() else {
            return;
        };
        let shown = filter_folders(&picker.all, &picker.query, &picker.home);
        match key.code {
            KeyCode::Esc => {
                if self.config.needs_project_pick {
                    self.quit = true;
                } else {
                    self.project_picker = None;
                }
            }
            KeyCode::Up => {
                picker.selected = picker.selected.saturating_sub(1);
            }
            KeyCode::Down if !shown.is_empty() => {
                picker.selected = (picker.selected + 1).min(shown.len() - 1);
            }
            KeyCode::Enter => {
                let idx = picker.selected.min(shown.len().saturating_sub(1));
                if let Some(picked) = shown.get(idx).cloned() {
                    self.choose_project(picked);
                }
            }
            KeyCode::Backspace => {
                picker.query.pop();
                picker.selected = 0;
            }
            KeyCode::Char(c)
                if !key.modifiers.contains(KeyModifiers::CONTROL)
                    && !key.modifiers.contains(KeyModifiers::ALT) =>
            {
                picker.query.push(c);
                picker.selected = 0;
            }
            _ => {}
        }
    }

    fn handle_model_picker_key(&mut self, key: KeyEvent) {
        if self.model_picker.is_none() {
            return;
        }
        match key.code {
            KeyCode::Esc => self.model_picker = None,
            KeyCode::Up | KeyCode::Char('k') => {
                if let Some(picker) = self.model_picker.as_mut() {
                    picker.selected = picker
                        .selected
                        .checked_sub(1)
                        .unwrap_or(KNOWN_MODELS.len() - 1);
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if let Some(picker) = self.model_picker.as_mut() {
                    picker.selected = (picker.selected + 1) % KNOWN_MODELS.len();
                }
            }
            KeyCode::Enter => {
                let selected = self
                    .model_picker
                    .as_ref()
                    .map(|picker| picker.selected)
                    .unwrap_or(0);
                let (model, label, base_url) = KNOWN_MODELS[selected];
                self.model = model.to_string();
                self.base_url = base_url.to_string();
                self.status = format!("Model: {label}");
                self.model_picker = None;
            }
            _ => {}
        }
    }

    fn handle_palette_key(&mut self, key: KeyEvent) {
        if self.palette.is_none() {
            return;
        }
        match key.code {
            KeyCode::Esc => self.palette = None,
            KeyCode::Enter => {
                let selected = self
                    .palette
                    .as_ref()
                    .map(|palette| palette.selected)
                    .unwrap_or(0);
                let action = self.filtered_palette_actions().get(selected).copied();
                self.palette = None;
                if let Some(action) = action {
                    self.execute_palette_action(action);
                }
            }
            KeyCode::Up => {
                let count = self.filtered_palette_actions().len();
                if let Some(palette) = self.palette.as_mut() {
                    if count > 0 {
                        palette.selected = palette.selected.checked_sub(1).unwrap_or(count - 1);
                    }
                }
            }
            KeyCode::Down => {
                let count = self.filtered_palette_actions().len();
                if let Some(palette) = self.palette.as_mut() {
                    if count > 0 {
                        palette.selected = (palette.selected + 1) % count;
                    }
                }
            }
            KeyCode::Backspace => {
                if let Some(palette) = self.palette.as_mut() {
                    palette.query.pop();
                    palette.selected = 0;
                }
            }
            KeyCode::Char(character)
                if !key.modifiers.contains(KeyModifiers::CONTROL)
                    && !key.modifiers.contains(KeyModifiers::ALT) =>
            {
                if let Some(palette) = self.palette.as_mut() {
                    palette.query.push(character);
                    palette.selected = 0;
                }
            }
            _ => {}
        }
    }

    fn filtered_palette_actions(&self) -> Vec<PaletteAction> {
        let query = self
            .palette
            .as_ref()
            .map(|palette| palette.query.trim().to_lowercase())
            .unwrap_or_default();
        PaletteAction::ALL
            .into_iter()
            .filter(|action| {
                query.is_empty()
                    || action.label().to_lowercase().contains(&query)
                    || action.hint().to_lowercase().contains(&query)
            })
            .collect()
    }

    fn toggle_logbook(&mut self) {
        self.show_logbook = !self.show_logbook;
        if self.show_logbook {
            self.focus = Focus::Logbook;
        } else if self.focus == Focus::Logbook {
            self.focus = Focus::Composer;
        }
    }

    fn execute_palette_action(&mut self, action: PaletteAction) {
        match action {
            PaletteAction::SwitchProject => self.open_project_picker(),
            PaletteAction::NewSession => self.new_session(),
            PaletteAction::ToggleLogbook => self.toggle_logbook(),
            PaletteAction::SearchSessions => {
                self.show_logbook = true;
                self.focus = Focus::Logbook;
                self.search_active = true;
                self.search_query.clear();
            }
            PaletteAction::ModelPicker => self.open_model_picker(),
            PaletteAction::ToggleSidebar => self.show_sidebar = !self.show_sidebar,
            PaletteAction::ToggleDetails => self.show_details = !self.show_details,
            PaletteAction::ShowDiff => self.open_diff(),
            PaletteAction::Help => self.show_help = true,
            PaletteAction::Interrupt => self.interrupt(),
            PaletteAction::ClearWake => {
                self.items.clear();
                self.auto_scroll = true;
            }
            PaletteAction::Quit => self.quit = true,
        }
    }

    fn has_modal(&self) -> bool {
        self.pending_approval.is_some()
            || self.show_help
            || self.palette.is_some()
            || self.model_picker.is_some()
            || self.project_picker.is_some()
            || self.show_diff
    }

    fn spinner(&self) -> &'static str {
        SPINNER[((self.animation / 2) as usize) % SPINNER.len()]
    }

    fn render(&mut self, frame: &mut Frame) {
        let area = frame.area();
        frame.render_widget(
            Block::default().style(Style::default().bg(INK).fg(FOAM)),
            area,
        );
        let vertical = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Min(5),
                Constraint::Length(1),
            ])
            .split(area);
        self.render_header(frame, vertical[0]);

        let mut constraints = Vec::with_capacity(3);
        if self.show_logbook {
            constraints.push(Constraint::Length(28));
        }
        constraints.push(Constraint::Min(30));
        if self.show_sidebar {
            constraints.push(Constraint::Length(30));
        }
        let body = Layout::default()
            .direction(Direction::Horizontal)
            .constraints(constraints)
            .split(vertical[1]);
        let mut slot = 0;
        if self.show_logbook {
            self.logbook_area = body[slot];
            self.render_logbook(frame, body[slot]);
            slot += 1;
        } else {
            self.logbook_area = Rect::default();
        }
        self.render_wake(frame, body[slot]);
        slot += 1;
        if self.show_sidebar {
            self.render_ship(frame, body[slot]);
        }
        self.render_footer(frame, vertical[2]);

        // Float active modal over the live cockpit.
        if self.pending_approval.is_some() {
            self.render_approval(frame, area);
        } else if self.show_help {
            self.render_help(frame, area);
        } else if self.palette.is_some() {
            self.render_palette(frame, area);
        } else if self.model_picker.is_some() {
            self.render_model_picker(frame, area);
        } else if self.project_picker.is_some() {
            self.render_project_picker(frame, area);
        } else if self.show_diff {
            self.render_diff(frame, area);
        }
    }

    fn render_header(&self, frame: &mut Frame, area: Rect) {
        let workspace = self
            .config
            .root
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("workspace");
        let status_span = if self.running {
            Span::styled(
                format!(" {} running ", self.spinner()),
                Style::new().bg(SURFACE_RAISED).fg(JADE_BRIGHT).bold(),
            )
        } else {
            Span::styled(" ● ready ", Style::new().fg(JADE))
        };
        let safety_color = if self.config.yolo {
            ROSE
        } else if self.config.read_only {
            AMBER
        } else {
            MUTED
        };
        let sep = Span::styled(" · ", Style::new().fg(BORDER_SUBTLE));
        let compact = area.width < 92;
        let title_max = if compact { 16 } else { 28 };
        let model_max = if compact {
            area.width.saturating_sub(42).clamp(12, 24) as usize
        } else {
            30
        };
        let mut spans = vec![
            Span::styled(" ◢ KEEL ", Style::new().bg(JADE).fg(INK).bold()),
            Span::styled("◣ ", Style::new().fg(RUST).bg(SURFACE)),
            Span::styled(
                truncate(&self.session_title, title_max),
                Style::new().fg(FOAM).bold(),
            ),
            sep.clone(),
            status_span,
            Span::raw(" "),
            Span::styled(
                format!(" {} ", truncate(&self.model, model_max)),
                Style::new().bg(SURFACE_RAISED).fg(FOAM),
            ),
        ];
        if !compact {
            spans.extend([
                sep.clone(),
                Span::styled(truncate(workspace, 24), Style::new().fg(MUTED)),
                sep,
                Span::styled(safety_label(&self.config), Style::new().fg(safety_color)),
            ]);
        }
        let line = Line::from(spans);
        frame.render_widget(
            Paragraph::new(line).style(Style::default().bg(SURFACE)),
            area,
        );
    }

    fn render_logbook(&mut self, frame: &mut Frame, area: Rect) {
        let visible = self.filtered_sessions();
        let focused = self.focus == Focus::Logbook;
        let items: Vec<ListItem> = visible
            .iter()
            .map(|index| {
                let session = &self.sessions[*index];
                let selected = *index == self.session_idx;
                let marker = if selected { "▎ " } else { "  " };
                let first = Line::from(vec![
                    Span::styled(marker, Style::default().fg(JADE_BRIGHT)),
                    Span::styled(
                        truncate(&session.title, 22),
                        Style::default()
                            .fg(if selected { FOAM } else { MUTED })
                            .add_modifier(if selected {
                                Modifier::BOLD
                            } else {
                                Modifier::empty()
                            }),
                    ),
                ]);
                let second = Line::from(vec![Span::styled(
                    format!(
                        "  {} turns · {}",
                        session.turns,
                        relative_time(session.updated)
                    ),
                    Style::default().fg(MUTED),
                )]);
                ListItem::new(vec![first, second])
            })
            .collect();
        let title = if self.search_active {
            format!(" SESSIONS · /{} ", truncate(&self.search_query, 12))
        } else {
            format!(" SESSIONS · {} ", visible.len())
        };
        let border_color = if focused { JADE_BRIGHT } else { BORDER_SUBTLE };
        let block = Block::default()
            .borders(Borders::RIGHT)
            .border_style(Style::default().fg(border_color))
            .style(Style::default().bg(SURFACE))
            .padding(Padding::new(1, 1, 1, 0))
            .title(Span::styled(
                title,
                Style::default()
                    .fg(if focused { JADE_BRIGHT } else { MUTED })
                    .add_modifier(Modifier::BOLD),
            ));
        if items.is_empty() {
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    "No sessions yet.\nPress n to start one.",
                    Style::default().fg(MUTED),
                )))
                .block(block)
                .wrap(Wrap { trim: false }),
                area,
            );
            return;
        }
        let selected = visible
            .iter()
            .position(|index| *index == self.session_idx)
            .unwrap_or(0);
        let list = List::new(items)
            .block(block)
            .highlight_style(Style::default().bg(SURFACE_RAISED))
            .highlight_symbol("");
        self.session_state.select(Some(selected));
        frame.render_stateful_widget(list, area, &mut self.session_state);
    }

    fn render_wake(&mut self, frame: &mut Frame, area: Rect) {
        let input_lines = self.input.iter().filter(|&&c| c == '\n').count() + 1;
        let composer_height = (input_lines.clamp(1, 6) as u16) + 2;
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(4), Constraint::Length(composer_height)])
            .split(area);
        self.wake_area = chunks[0];
        self.composer_area = chunks[1];
        let mut lines: Vec<Line<'static>> = Vec::new();
        if self.items.is_empty() {
            let m = Style::new().fg(MUTED);
            let f = Style::new().fg(FOAM);
            let sb = if self.config.no_sandbox {
                "sandbox off"
            } else {
                "Landlock sandbox"
            };
            let kv = |k: &'static str, v: String, c: Color| {
                Line::from(vec![
                    Span::styled(format!("  {k:<11}"), m),
                    Span::styled(v, Style::new().fg(c)),
                ])
            };
            lines.extend([
                Line::from(""),
                Line::from(vec![
                    Span::styled("  ◢", Style::new().fg(JADE_BRIGHT)),
                    Span::styled("◣  ", Style::new().fg(RUST)),
                    Span::styled("Keel Code", f.bold()),
                    Span::styled("  ·  local-first coding agent", m),
                ]),
                Line::from(""),
                kv(
                    "model",
                    format!("{}  ({})", self.model, self.base_url),
                    JADE_BRIGHT,
                ),
                kv("workspace", self.config.root.display().to_string(), FOAM),
                kv(
                    "safety",
                    format!("{}  ·  {sb}", safety_label(&self.config)),
                    RUST_BRIGHT,
                ),
                Line::from(""),
                Line::from(Span::styled(
                    "  Type a prompt below · Ctrl-P commands · Ctrl-B sessions · ? keys",
                    m,
                )),
            ]);
        }
        for item in &self.items {
            match item {
                Item::User(text) => {
                    lines.push(Line::from(""));
                    lines.push(Line::from(vec![
                        Span::styled("▎ ", Style::default().fg(JADE_BRIGHT)),
                        Span::styled(
                            "you",
                            Style::default()
                                .fg(JADE_BRIGHT)
                                .add_modifier(Modifier::BOLD),
                        ),
                    ]));
                    push_text(&mut lines, text, FOAM);
                }
                Item::Assistant(text) => {
                    lines.push(Line::from(""));
                    lines.push(Line::from(vec![
                        Span::styled("▎ ", Style::new().fg(JADE)),
                        Span::styled("keel", Style::new().fg(JADE).bold()),
                    ]));
                    push_markdown(&mut lines, text);
                }
                Item::Reasoning(text) => {
                    if self.show_details {
                        lines.push(Line::from(Span::styled(
                            "  │ thinking",
                            Style::new().fg(MUTED).italic(),
                        )));
                        for line in text.lines() {
                            lines.push(Line::from(vec![
                                Span::styled("  │ ", Style::new().fg(BORDER_SUBTLE)),
                                Span::styled(line.to_string(), Style::new().fg(MUTED).italic()),
                            ]));
                        }
                    } else {
                        let count = text.lines().count().max(1);
                        lines.push(Line::from(Span::styled(
                            format!("  ◇ thought ({count} lines · press d to expand)"),
                            Style::new().fg(MUTED),
                        )));
                    }
                }
                Item::ToolCall { name, args } => {
                    let mut spans = vec![
                        Span::styled("  ▸ ", Style::new().fg(RUST)),
                        Span::styled(name.clone(), Style::new().fg(RUST_BRIGHT).bold()),
                    ];
                    if !args.is_empty() {
                        spans.push(Span::styled(
                            format!("  {}", truncate(args, 96)),
                            Style::new().fg(MUTED),
                        ));
                    }
                    lines.push(Line::from(spans));
                }
                Item::ToolResult { id, output } => {
                    if self.show_details {
                        lines.push(Line::from(Span::styled(
                            format!("  │ ↳ {id}"),
                            Style::new().fg(MUTED),
                        )));
                        for line in output.lines().take(16) {
                            lines.push(Line::from(vec![
                                Span::styled("  │   ", Style::new().fg(BORDER_SUBTLE)),
                                Span::styled(truncate(line, 110), Style::new().fg(MUTED)),
                            ]));
                        }
                    } else if let Some(first) = output.lines().find(|l| !l.trim().is_empty()) {
                        let total = output.lines().count();
                        let extra = if total > 1 {
                            format!(" (+{} lines)", total - 1)
                        } else {
                            String::new()
                        };
                        lines.push(Line::from(Span::styled(
                            format!("  └ {}{extra}", truncate(first.trim(), 78)),
                            Style::new().fg(MUTED),
                        )));
                    }
                }
                Item::FileEdit { path, diff } => {
                    push_inline_diff(&mut lines, path, diff, self.show_details);
                }
                Item::Notice(text) => {
                    lines.push(Line::from(Span::styled(
                        format!("  ▲ {}", truncate(text, 120)),
                        Style::default().fg(AMBER),
                    )));
                }
                Item::Veto { tool, reason } => {
                    lines.push(Line::from(Span::styled(
                        format!("  ✕ {tool}: {}", truncate(reason, 100)),
                        Style::default().fg(ROSE).add_modifier(Modifier::BOLD),
                    )));
                }
            }
        }
        if self.running {
            lines.push(Line::from(""));
            let q = if self.pending_prompts.is_empty() {
                String::new()
            } else {
                format!(" · {} queued", self.pending_prompts.len())
            };
            lines.push(Line::from(vec![
                Span::styled(
                    format!("  {} ", self.spinner()),
                    Style::new().fg(JADE_BRIGHT).bold(),
                ),
                Span::styled(format!("Keel is working…{q}"), Style::new().fg(MUTED)),
            ]));
        } else if let Some(stats) = &self.last_stats {
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                format!(
                    "  ─── {:.1}s · {} tools · {} files (+{}/-{})",
                    stats.duration_ms as f64 / 1000.0,
                    stats.tool_calls,
                    stats.modified_files.len(),
                    stats.lines_added,
                    stats.lines_deleted
                ),
                Style::default().fg(MUTED),
            )));
        }

        let stream_block = Block::default()
            .style(Style::default().bg(INK))
            .padding(Padding::new(2, 2, 1, 0));
        let inner = stream_block.inner(chunks[0]);
        let content_height = wrapped_line_count(&lines, inner.width.max(1));
        let max_scroll = content_height.saturating_sub(inner.height as usize);
        if self.auto_scroll {
            self.message_scroll = max_scroll;
        } else {
            self.message_scroll = self.message_scroll.min(max_scroll);
        }
        let paragraph = Paragraph::new(Text::from(lines))
            .block(stream_block)
            .wrap(Wrap { trim: false })
            .scroll((self.message_scroll.min(u16::MAX as usize) as u16, 0));
        frame.render_widget(paragraph, chunks[0]);
        if max_scroll > 0 {
            let mut sb_state = ScrollbarState::new(max_scroll).position(self.message_scroll);
            frame.render_stateful_widget(
                Scrollbar::new(ScrollbarOrientation::VerticalRight)
                    .thumb_style(Style::default().fg(BORDER_SUBTLE))
                    .track_style(Style::default().fg(INK)),
                chunks[0],
                &mut sb_state,
            );
        }
        self.render_composer(frame, chunks[1]);
        self.render_slash_menu(frame, chunks[0], chunks[1]);
    }

    fn render_slash_menu(&self, frame: &mut Frame, wake_area: Rect, composer_area: Rect) {
        let matches = self.slash_matches();
        if matches.is_empty() || wake_area.height < 4 {
            return;
        }
        let rows = matches
            .len()
            .min(wake_area.height.saturating_sub(2) as usize);
        let height = (rows as u16) + 2;
        let width = 56u16.min(composer_area.width.saturating_sub(2));
        let popup = Rect {
            x: composer_area.x.saturating_add(1),
            y: composer_area.y.saturating_sub(height),
            width,
            height,
        };
        frame.render_widget(Clear, popup);
        let selected = self.slash_selected.min(matches.len() - 1);
        let lines: Vec<Line<'static>> = matches
            .iter()
            .take(rows)
            .enumerate()
            .map(|(idx, (cmd, _, hint))| {
                let is_sel = idx == selected;
                let bg = if is_sel { SURFACE_RAISED } else { SURFACE };
                Line::from(vec![
                    Span::styled(
                        if is_sel { "▸ " } else { "  " },
                        Style::new().fg(JADE_BRIGHT).bg(bg),
                    ),
                    Span::styled(
                        format!("{cmd:<10}"),
                        Style::new()
                            .fg(if is_sel { JADE_BRIGHT } else { FOAM })
                            .bg(bg)
                            .bold(),
                    ),
                    Span::styled(format!(" {hint}"), Style::new().fg(MUTED).bg(bg)),
                ])
            })
            .collect();
        let block = modal_block(" Commands (Tab complete · Enter run) ", JADE);
        frame.render_widget(Paragraph::new(Text::from(lines)).block(block), popup);
    }

    fn render_composer(&self, frame: &mut Frame, area: Rect) {
        let focused = self.focus == Focus::Composer;
        let input: String = self.input.iter().collect();
        let accent = if focused { JADE_BRIGHT } else { BORDER_SUBTLE };
        let prompt = Span::styled("❯ ", Style::new().fg(accent).bold());
        let lines: Vec<Line<'static>> = if input.is_empty() {
            vec![Line::from(vec![
                prompt,
                Span::styled(
                    "Ask Keel anything… (/ for commands)",
                    Style::new().fg(MUTED),
                ),
            ])]
        } else {
            input
                .split('\n')
                .enumerate()
                .map(|(idx, raw)| {
                    let prefix = if idx == 0 {
                        prompt.clone()
                    } else {
                        Span::styled("  ", Style::new().fg(MUTED))
                    };
                    Line::from(vec![
                        prefix,
                        Span::styled(raw.to_string(), Style::new().fg(FOAM)),
                    ])
                })
                .collect()
        };
        let (cursor_row, cursor_col) = cursor_row_col(&self.input, self.cursor);
        let visible_rows = area.height.saturating_sub(2) as usize;
        let scroll_y = cursor_row.saturating_sub(visible_rows.saturating_sub(1));
        let title = if self.running {
            format!(
                " {} running{} · Enter queues · x interrupts ",
                self.spinner(),
                if self.pending_prompts.is_empty() {
                    String::new()
                } else {
                    format!(" · {} queued", self.pending_prompts.len())
                }
            )
        } else if focused {
            " Enter send · Shift+Enter newline · / commands ".to_string()
        } else {
            " i to type ".to_string()
        };
        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::new().fg(accent))
            .style(Style::new().bg(SURFACE))
            .title_bottom(Line::from(Span::styled(title, Style::new().fg(MUTED))).right_aligned());
        let composer_area = area.inner(Margin::new(1, 0));
        frame.render_widget(
            Paragraph::new(Text::from(lines))
                .block(block)
                .scroll((scroll_y.min(u16::MAX as usize) as u16, 0)),
            composer_area,
        );
        if focused && !self.has_modal() {
            let x = composer_area
                .x
                .saturating_add(3)
                .saturating_add(cursor_col as u16)
                .min(composer_area.right().saturating_sub(2));
            let y = composer_area
                .y
                .saturating_add(1)
                .saturating_add((cursor_row - scroll_y) as u16)
                .min(composer_area.bottom().saturating_sub(2));
            frame.set_cursor_position((x, y));
        }
    }

    fn render_ship(&self, frame: &mut Frame, area: Rect) {
        let mut lines: Vec<Line<'static>> = Vec::new();
        lines.push(ship_line("model", &self.model));
        lines.push(ship_line("provider", &self.base_url));
        lines.push(ship_line("root", &self.config.root.display().to_string()));
        lines.push(ship_line(
            "thinking",
            self.config.thinking.as_deref().unwrap_or("auto"),
        ));
        lines.push(ship_line("safety", &safety_label(&self.config)));
        lines.push(ship_line(
            "sandbox",
            if self.config.no_sandbox {
                "disabled"
            } else {
                "Landlock"
            },
        ));
        lines.push(ship_line(
            "vfs",
            if self.config.shadow_vfs {
                "shadow"
            } else {
                "direct"
            },
        ));
        if let Some(worker) = std::env::var("KEEL_SUBAGENT_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("KEEL_SUBAGENT_BASE_URL")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
        {
            lines.push(ship_line("workers", &worker));
        }
        if let Some(tokens) = self.config.max_context_tokens {
            lines.push(ship_line("context", &format!("{tokens} tokens")));
        }
        if let Some(stats) = &self.last_stats {
            if let Some(used) = stats.estimated_tokens {
                let cap = self.config.max_context_tokens.unwrap_or(32_768).max(1);
                lines.push(context_meter_line(used, cap));
            }
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                " LAST TURN",
                Style::default().fg(JADE).add_modifier(Modifier::BOLD),
            )));
            lines.push(ship_line(
                "duration",
                &format!("{:.1}s", stats.duration_ms as f64 / 1000.0),
            ));
            lines.push(ship_line("tools", &stats.tool_calls.to_string()));
            lines.push(ship_line(
                "tokens",
                &stats
                    .estimated_tokens
                    .map(|tokens| tokens.to_string())
                    .unwrap_or_else(|| "?".to_string()),
            ));
            if let Some(passed) = stats.tests_passed {
                lines.push(ship_line("tests", &passed.to_string()));
            }
            if let Some(regressions) = stats.tests_regressions {
                lines.push(ship_line("regressions", &regressions.to_string()));
            }
            if !stats.modified_files.is_empty() {
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    " CHANGED",
                    Style::default()
                        .fg(RUST_BRIGHT)
                        .add_modifier(Modifier::BOLD),
                )));
                for file in stats.modified_files.iter().take(8) {
                    lines.push(Line::from(Span::styled(
                        format!("  {}", truncate(file, 26)),
                        Style::default().fg(MUTED),
                    )));
                }
            }
        }
        if !self.stderr_tail.is_empty() {
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                " STDERR",
                Style::default().fg(AMBER).add_modifier(Modifier::BOLD),
            )));
            for line in self.stderr_tail.iter().rev().take(5).rev() {
                lines.push(Line::from(Span::styled(
                    format!("  {}", truncate(line, 26)),
                    Style::default().fg(MUTED),
                )));
            }
        }
        let block = Block::default()
            .borders(Borders::LEFT)
            .border_style(Style::default().fg(BORDER_SUBTLE))
            .style(Style::default().bg(SURFACE))
            .padding(Padding::new(1, 1, 1, 0))
            .title(Span::styled(
                " SHIP ",
                Style::default().fg(JADE).add_modifier(Modifier::BOLD),
            ));
        frame.render_widget(
            Paragraph::new(Text::from(lines))
                .block(block)
                .wrap(Wrap { trim: false }),
            area,
        );
    }

    fn render_footer(&self, frame: &mut Frame, area: Rect) {
        let line = if let Some(error) = &self.error {
            Line::from(vec![
                Span::styled(" ✕ ", Style::default().fg(ROSE)),
                Span::styled(truncate(error, 110), Style::default().fg(ROSE)),
            ])
        } else {
            let hints = match self.focus {
                Focus::Logbook => "j/k move|Enter load|/ search|n new|s close|Ctrl-P commands|q quit",
                Focus::Wake => "i type|j/k scroll|d details|D diff|s sessions|v ship|m model|Ctrl-P commands|? help",
                Focus::Composer => "Enter send|Esc scroll|Ctrl-B sessions|Ctrl-P commands|Ctrl-C quit",
            };
            let mut spans = vec![Span::raw(" ")];
            for (idx, part) in hints.split('|').enumerate() {
                if idx > 0 {
                    spans.push(Span::styled(" · ", Style::new().fg(BORDER_SUBTLE)));
                }
                if let Some((key, label)) = part.split_once(' ') {
                    spans.push(Span::styled(key, Style::new().fg(FOAM).bold()));
                    spans.push(Span::styled(format!(" {label}"), Style::new().fg(MUTED)));
                }
            }
            Line::from(spans)
        };
        frame.render_widget(
            Paragraph::new(line).style(Style::default().bg(SURFACE)),
            area,
        );
    }

    fn render_approval(&self, frame: &mut Frame, area: Rect) {
        frame.render_widget(Clear, area);
        let vertical = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Fill(1),
                Constraint::Length(14.min(area.height)),
                Constraint::Fill(1),
            ])
            .split(area);
        let horizontal = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Fill(1),
                Constraint::Length(86.min(area.width)),
                Constraint::Fill(1),
            ])
            .split(vertical[1]);
        let box_area = horizontal[1];
        let Some(approval) = &self.pending_approval else {
            return;
        };
        let mut lines = vec![
            Line::from(Span::styled(
                "Keel needs permission before it runs this tool.",
                Style::default().fg(AMBER).add_modifier(Modifier::BOLD),
            )),
            Line::from(""),
            Line::from(vec![
                Span::styled("tool   ", Style::default().fg(MUTED)),
                Span::styled(
                    approval.tool.clone(),
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                ),
            ]),
            Line::from(vec![
                Span::styled("input  ", Style::default().fg(MUTED)),
                Span::styled(
                    truncate(&approval.args, 72),
                    Style::default().fg(Color::Gray),
                ),
            ]),
            Line::from(""),
            Line::from(Span::styled(
                "y / Enter  allow once",
                Style::default().fg(JADE_BRIGHT),
            )),
            Line::from(Span::styled(
                "a          always allow this call",
                Style::default().fg(RUST_BRIGHT),
            )),
            Line::from(Span::styled("n / Esc    deny", Style::default().fg(ROSE))),
        ];
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "The turn stays suspended until you answer.",
            Style::default().fg(MUTED),
        )));
        let block = modal_block(" APPROVAL REQUIRED ", AMBER);
        frame.render_widget(
            Paragraph::new(Text::from(lines))
                .block(block)
                .wrap(Wrap { trim: false }),
            box_area,
        );
    }

    fn render_help(&self, frame: &mut Frame, area: Rect) {
        frame.render_widget(Clear, area);
        let vertical = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Fill(1),
                Constraint::Length(22.min(area.height)),
                Constraint::Fill(1),
            ])
            .split(area);
        let horizontal = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Fill(1),
                Constraint::Length(76.min(area.width)),
                Constraint::Fill(1),
            ])
            .split(vertical[1]);
        let text = Text::from(vec![
            Line::from(Span::styled(
                "KEEL CODE",
                Style::default()
                    .fg(JADE_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from("  Tab              cycle visible panes"),
            Line::from("  j / k, ↑ / ↓     move or scroll"),
            Line::from("  Enter            send, or queue while a turn runs"),
            Line::from("  Esc              leave composer, or interrupt a running turn"),
            Line::from("  n                new wake (new session log)"),
            Line::from("  s / Ctrl-B       toggle sessions drawer"),
            Line::from("  /                search sessions"),
            Line::from("  d                expand reasoning and tool output"),
            Line::from("  D                review the workspace git diff"),
            Line::from("  v                toggle ship status drawer"),
            Line::from("  m                model picker"),
            Line::from("  Ctrl-P or :      command palette"),
            Line::from("  x                interrupt the running turn"),
            Line::from("  ?                this help"),
            Line::from("  q / Ctrl-C       quit"),
            Line::from(""),
            Line::from(Span::styled(
                "Sessions live in ~/.keel/sessions/. Closing the TUI never deletes a wake.",
                Style::default().fg(MUTED),
            )),
        ]);
        let block = modal_block(" Keys ", JADE);
        frame.render_widget(
            Paragraph::new(text).block(block).wrap(Wrap { trim: false }),
            horizontal[1],
        );
    }

    fn render_palette(&self, frame: &mut Frame, area: Rect) {
        frame.render_widget(Clear, area);
        let vertical = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Fill(1),
                Constraint::Length(19.min(area.height)),
                Constraint::Fill(1),
            ])
            .split(area);
        let horizontal = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Fill(1),
                Constraint::Length(78.min(area.width)),
                Constraint::Fill(1),
            ])
            .split(vertical[1]);
        let box_area = horizontal[1];
        let Some(palette) = &self.palette else {
            return;
        };
        let actions = self.filtered_palette_actions();
        let mut lines: Vec<Line<'static>> = Vec::new();
        lines.push(Line::from(vec![
            Span::styled(" ❯ ", Style::default().fg(JADE_BRIGHT)),
            Span::styled(palette.query.clone(), Style::default().fg(FOAM)),
        ]));
        lines.push(Line::from(""));
        if actions.is_empty() {
            lines.push(Line::from(Span::styled(
                "No matching actions.",
                Style::default().fg(MUTED),
            )));
        } else {
            for (index, action) in actions.iter().enumerate() {
                let selected = index == palette.selected;
                let style = if selected {
                    Style::default().bg(SURFACE_RAISED).fg(FOAM)
                } else {
                    Style::default().fg(MUTED)
                };
                lines.push(Line::from(vec![
                    Span::styled(
                        if selected { " ▸ " } else { "   " },
                        Style::default().fg(JADE_BRIGHT),
                    ),
                    Span::styled(action.label(), style.add_modifier(Modifier::BOLD)),
                    Span::raw("  "),
                    Span::styled(truncate(action.hint(), 44), Style::default().fg(MUTED)),
                ]));
            }
        }
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Enter run · ↑/↓ move · Esc close",
            Style::default().fg(MUTED),
        )));
        let block = modal_block(" Command palette ", JADE);
        let inner = block.inner(box_area);
        frame.render_widget(
            Paragraph::new(Text::from(lines))
                .block(block)
                .wrap(Wrap { trim: false }),
            box_area,
        );
        let cursor_x = inner
            .x
            .saturating_add(3)
            .saturating_add(palette.query.chars().count() as u16)
            .min(inner.right().saturating_sub(1));
        frame.set_cursor_position((cursor_x, inner.y));
    }

    fn render_diff(&self, frame: &mut Frame, area: Rect) {
        frame.render_widget(Clear, area);
        let vertical = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Fill(1),
                Constraint::Length(30.min(area.height)),
                Constraint::Fill(1),
            ])
            .split(area);
        let horizontal = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Fill(1),
                Constraint::Length(110.min(area.width)),
                Constraint::Fill(1),
            ])
            .split(vertical[1]);
        let box_area = horizontal[1];
        let mut lines: Vec<Line<'static>> = Vec::new();
        if let Some(error) = &self.diff_error {
            lines.push(Line::from(Span::styled(
                error.clone(),
                Style::default().fg(AMBER),
            )));
        } else {
            for line in self.diff_text.lines() {
                let color = if line.starts_with("+++") || line.starts_with("---") {
                    MUTED
                } else if line.starts_with('+') {
                    JADE_BRIGHT
                } else if line.starts_with('-') {
                    ROSE
                } else if line.starts_with("@@") || line.starts_with("diff --git") {
                    RUST_BRIGHT
                } else {
                    FOAM
                };
                lines.push(Line::from(Span::styled(
                    line.to_string(),
                    Style::default().fg(color),
                )));
            }
        }
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "j/k scroll · PgUp/PgDn page · g/G top/bottom · Esc close",
            Style::default().fg(MUTED),
        )));
        let content_height = wrapped_line_count(&lines, box_area.width.saturating_sub(4));
        let max_scroll = content_height.saturating_sub(box_area.height.saturating_sub(2) as usize);
        let scroll = self.diff_scroll.min(max_scroll);
        let block = modal_block(
            Span::styled(
                format!(
                    " DIFF · {} ",
                    truncate(&self.config.root.display().to_string(), 60)
                ),
                Style::default()
                    .fg(JADE_BRIGHT)
                    .add_modifier(Modifier::BOLD),
            ),
            JADE,
        );
        frame.render_widget(
            Paragraph::new(Text::from(lines))
                .block(block)
                .wrap(Wrap { trim: false })
                .scroll((scroll.min(u16::MAX as usize) as u16, 0)),
            box_area,
        );
    }

    fn render_model_picker(&self, frame: &mut Frame, area: Rect) {
        frame.render_widget(Clear, area);
        let vertical = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Fill(1),
                Constraint::Length(20.min(area.height)),
                Constraint::Fill(1),
            ])
            .split(area);
        let horizontal = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Fill(1),
                Constraint::Length(78.min(area.width)),
                Constraint::Fill(1),
            ])
            .split(vertical[1]);
        let box_area = horizontal[1];
        let Some(picker) = &self.model_picker else {
            return;
        };
        let mut lines: Vec<Line<'static>> = Vec::new();
        for (index, (model, label, base_url)) in KNOWN_MODELS.iter().enumerate() {
            let selected = index == picker.selected;
            let style = if selected {
                Style::default().bg(SURFACE_RAISED).fg(FOAM)
            } else {
                Style::default().fg(MUTED)
            };
            lines.push(Line::from(vec![
                Span::styled(
                    if selected { " ▸ " } else { "   " },
                    Style::default().fg(JADE_BRIGHT),
                ),
                Span::styled(*label, style.add_modifier(Modifier::BOLD)),
                Span::styled(format!("  {model}"), Style::default().fg(MUTED)),
            ]));
            lines.push(Line::from(Span::styled(
                format!("     {base_url}"),
                Style::default().fg(MUTED),
            )));
        }
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "j/k move · Enter choose · Esc close",
            Style::default().fg(MUTED),
        )));
        let block = modal_block(" Model / provider ", JADE);
        frame.render_widget(
            Paragraph::new(Text::from(lines))
                .block(block)
                .wrap(Wrap { trim: false }),
            box_area,
        );
    }

    fn render_project_picker(&mut self, frame: &mut Frame, area: Rect) {
        let Some(picker) = self.project_picker.as_mut() else {
            return;
        };
        let shown = filter_folders(&picker.all, &picker.query, &picker.home);
        if !shown.is_empty() {
            picker.selected = picker.selected.min(shown.len() - 1);
        } else {
            picker.selected = 0;
        }
        let vertical = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Fill(1),
                Constraint::Length(22.min(area.height)),
                Constraint::Fill(1),
            ])
            .split(area);
        let horizontal = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Fill(1),
                Constraint::Length(82.min(area.width)),
                Constraint::Fill(1),
            ])
            .split(vertical[1]);
        let box_area = horizontal[1];
        frame.render_widget(Clear, box_area);

        let block = modal_block(" Choose project ", JADE_BRIGHT);
        let inner = block.inner(box_area);
        frame.render_widget(block, box_area);

        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(2),
                Constraint::Min(3),
                Constraint::Length(1),
            ])
            .split(inner);
        let search_line = Line::from(vec![
            Span::styled("❯ ", Style::new().fg(JADE_BRIGHT).bold()),
            if picker.query.is_empty() {
                Span::styled("Filter projects or type a path…", Style::new().fg(MUTED))
            } else {
                Span::styled(picker.query.clone(), Style::new().fg(FOAM))
            },
        ]);
        frame.render_widget(Paragraph::new(search_line), rows[0]);
        let cursor_x = rows[0]
            .x
            .saturating_add(2)
            .saturating_add(picker.query.chars().count() as u16)
            .min(rows[0].right().saturating_sub(1));
        frame.set_cursor_position((cursor_x, rows[0].y));

        picker.list_area = rows[1];
        let max_rows = (rows[1].height as usize).max(1);
        if picker.selected < picker.offset {
            picker.offset = picker.selected;
        } else if picker.selected >= picker.offset + max_rows {
            picker.offset = picker.selected + 1 - max_rows;
        }
        let row_width = rows[1].width as usize;
        let path_max = row_width.saturating_sub(28).max(12);
        let mut lines = Vec::new();
        if shown.is_empty() {
            lines.push(Line::from(Span::styled(
                "No matching folders. Type any path to open it.",
                Style::new().fg(MUTED),
            )));
        } else {
            for (idx, path) in shown.iter().enumerate().skip(picker.offset).take(max_rows) {
                let is_sel = idx == picker.selected;
                let bg = if is_sel { SURFACE_RAISED } else { SURFACE };
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                let name_col = format!("{:<24} ", truncate(&name, 24));
                let path_col = truncate(&tilde(path, &picker.home), path_max);
                let used = 2 + name_col.chars().count() + path_col.chars().count();
                let pad = " ".repeat(row_width.saturating_sub(used));
                lines.push(Line::from(vec![
                    Span::styled(
                        if is_sel { "▸ " } else { "  " },
                        Style::new().fg(JADE_BRIGHT).bg(bg),
                    ),
                    Span::styled(
                        name_col,
                        Style::new()
                            .fg(if is_sel { FOAM } else { MUTED })
                            .bg(bg)
                            .bold(),
                    ),
                    Span::styled(path_col, Style::new().fg(MUTED).bg(bg)),
                    Span::styled(pad, Style::new().bg(bg)),
                ]));
            }
        }
        frame.render_widget(Paragraph::new(Text::from(lines)), rows[1]);
        let hint = if self.config.needs_project_pick {
            "↑/↓ or click · Enter open · Esc quit"
        } else {
            "↑/↓ or click · Enter switch · Esc close"
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(hint, Style::new().fg(MUTED)))),
            rows[2],
        );
    }
}

fn modal_block(title: impl Into<Line<'static>>, border: Color) -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(border))
        .style(Style::default().bg(SURFACE).fg(FOAM))
        .padding(Padding::horizontal(1))
        .title(title)
}

fn ship_line(label: &str, value: &str) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!(" {label:<9}"), Style::default().fg(MUTED)),
        Span::styled(truncate(value, 18), Style::default().fg(FOAM)),
    ])
}

fn context_meter_line(used: usize, cap: usize) -> Line<'static> {
    let pct = ((used.saturating_mul(100)) / cap.max(1)).min(100);
    let width = 12usize;
    let filled = (pct * width) / 100;
    let bar = format!("{}{}", "█".repeat(filled), "░".repeat(width - filled));
    let color = if pct >= 90 {
        ROSE
    } else if pct >= 75 {
        AMBER
    } else {
        JADE
    };
    Line::from(vec![
        Span::styled(" ctx      ", Style::new().fg(MUTED)),
        Span::styled(bar, Style::new().fg(color)),
        Span::styled(format!(" {pct:>3}%"), Style::new().fg(FOAM)),
    ])
}

fn safety_label(config: &Config) -> String {
    if config.yolo {
        "YOLO".to_string()
    } else if config.read_only {
        "READ-ONLY".to_string()
    } else if let Some(mode) = &config.safety_mode {
        mode.to_uppercase()
    } else {
        "STANDARD".to_string()
    }
}

fn push_text(lines: &mut Vec<Line<'static>>, text: &str, color: Color) {
    if text.is_empty() {
        lines.push(Line::from(""));
        return;
    }
    for line in text.lines() {
        lines.push(Line::from(Span::styled(
            format!("  {line}"),
            Style::default().fg(color),
        )));
    }
}

fn push_markdown(lines: &mut Vec<Line<'static>>, text: &str) {
    if text.is_empty() {
        lines.push(Line::from(""));
        return;
    }
    let mut in_code = false;
    for raw in text.lines() {
        let trimmed = raw.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if !in_code {
                in_code = true;
                let lang = rest.trim();
                let header = if lang.is_empty() {
                    "  ╭─ code".to_string()
                } else {
                    format!("  ╭─ {lang}")
                };
                lines.push(Line::from(Span::styled(
                    header,
                    Style::new().fg(RUST_BRIGHT).bold(),
                )));
            } else {
                in_code = false;
                lines.push(Line::from(Span::styled(
                    "  ╰────────────────────",
                    Style::new().fg(BORDER_SUBTLE),
                )));
            }
            continue;
        }
        if in_code {
            lines.push(Line::from(vec![
                Span::styled("  │ ", Style::new().fg(BORDER_SUBTLE)),
                Span::styled(format!(" {raw} "), Style::new().bg(SURFACE).fg(FOAM)),
            ]));
            continue;
        }
        if matches!(trimmed, "---" | "***" | "___") {
            lines.push(Line::from(Span::styled(
                "  ────────────────────────",
                Style::new().fg(BORDER_SUBTLE),
            )));
        } else if let Some(h) = trimmed.strip_prefix("### ") {
            lines.push(Line::from(Span::styled(
                format!("  {h}"),
                Style::new().fg(RUST_BRIGHT).bold(),
            )));
        } else if let Some(h) = trimmed.strip_prefix("## ") {
            lines.push(Line::from(Span::styled(
                format!("  {h}"),
                Style::new().fg(JADE).bold(),
            )));
        } else if let Some(h) = trimmed.strip_prefix("# ") {
            lines.push(Line::from(Span::styled(
                format!("  {h}"),
                Style::new().fg(JADE_BRIGHT).bold(),
            )));
        } else if let Some(q) = trimmed.strip_prefix("> ") {
            lines.push(Line::from(vec![
                Span::styled("  │ ", Style::new().fg(JADE)),
                Span::styled(q.to_string(), Style::new().fg(MUTED).italic()),
            ]));
        } else if let Some(item) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            let indent = raw.len().saturating_sub(trimmed.len());
            let mut spans = vec![Span::styled(
                format!("  {}• ", " ".repeat(indent)),
                Style::new().fg(JADE),
            )];
            spans.extend(parse_inline_spans(item, Style::new().fg(FOAM)));
            lines.push(Line::from(spans));
        } else {
            let mut spans = vec![Span::raw("  ")];
            spans.extend(parse_inline_spans(raw, Style::new().fg(FOAM)));
            lines.push(Line::from(spans));
        }
    }
    if in_code {
        lines.push(Line::from(Span::styled(
            "  ╰────────────────────",
            Style::new().fg(BORDER_SUBTLE),
        )));
    }
}

fn parse_inline_spans(text: &str, base: Style) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut rest = text;
    let mut buf = String::new();
    let flush = |buf: &mut String, spans: &mut Vec<Span<'static>>| {
        if !buf.is_empty() {
            spans.push(Span::styled(std::mem::take(buf), base));
        }
    };
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix('`') {
            if let Some(end) = after.find('`') {
                flush(&mut buf, &mut spans);
                spans.push(Span::styled(
                    format!(" {} ", &after[..end]),
                    Style::new().bg(SURFACE_RAISED).fg(JADE_BRIGHT),
                ));
                rest = &after[end + 1..];
                continue;
            }
        }
        if let Some(after) = rest.strip_prefix("**") {
            if let Some(end) = after.find("**") {
                if end > 0 {
                    flush(&mut buf, &mut spans);
                    spans.push(Span::styled(after[..end].to_string(), base.bold()));
                    rest = &after[end + 2..];
                    continue;
                }
            }
        }
        if let Some(after) = rest.strip_prefix('*') {
            if !after.starts_with('*') && !after.starts_with(' ') {
                if let Some(end) = after.find('*') {
                    if end > 0 {
                        flush(&mut buf, &mut spans);
                        spans.push(Span::styled(after[..end].to_string(), base.italic()));
                        rest = &after[end + 1..];
                        continue;
                    }
                }
            }
        }
        let ch = rest.chars().next().unwrap();
        buf.push(ch);
        rest = &rest[ch.len_utf8()..];
    }
    flush(&mut buf, &mut spans);
    spans
}

fn push_inline_diff(lines: &mut Vec<Line<'static>>, path: &str, diff: &str, expanded: bool) {
    let mut added = 0usize;
    let mut removed = 0usize;
    let body: Vec<&str> = diff
        .lines()
        .filter(|l| !l.starts_with("--- ") && !l.starts_with("+++ "))
        .collect();
    for line in &body {
        if line.starts_with('+') {
            added += 1;
        } else if line.starts_with('-') {
            removed += 1;
        }
    }
    lines.push(Line::from(vec![
        Span::styled("  ╭─ ", Style::new().fg(BORDER_SUBTLE)),
        Span::styled("edit ", Style::new().fg(RUST_BRIGHT).bold()),
        Span::styled(path.to_string(), Style::new().fg(FOAM).bold()),
        Span::styled(format!("  +{added}"), Style::new().fg(JADE_BRIGHT)),
        Span::styled(format!(" -{removed}"), Style::new().fg(ROSE)),
    ]));
    let limit = if expanded { body.len() } else { 20 };
    for line in body.iter().take(limit) {
        let style = if line.starts_with('+') {
            Style::new().bg(DIFF_ADD_BG).fg(JADE_BRIGHT)
        } else if line.starts_with('-') {
            Style::new().bg(DIFF_DEL_BG).fg(ROSE)
        } else if line.starts_with("@@") {
            Style::new().bg(SURFACE).fg(RUST_BRIGHT)
        } else {
            Style::new().bg(SURFACE).fg(MUTED)
        };
        lines.push(Line::from(vec![
            Span::styled("  │ ", Style::new().fg(BORDER_SUBTLE)),
            Span::styled(format!(" {} ", truncate(line, 112)), style),
        ]));
    }
    if body.len() > limit {
        lines.push(Line::from(Span::styled(
            format!(
                "  │ … {} more lines (press d to expand)",
                body.len() - limit
            ),
            Style::new().fg(MUTED),
        )));
    }
    lines.push(Line::from(Span::styled(
        "  ╰────────────────────",
        Style::new().fg(BORDER_SUBTLE),
    )));
}

fn wrapped_line_count(lines: &[Line], width: u16) -> usize {
    let width = width.max(1) as usize;
    lines
        .iter()
        .map(|line| {
            let line_width = line.width();
            if line_width == 0 {
                1
            } else {
                line_width.div_ceil(width)
            }
        })
        .sum()
}

fn read_lines<R: Read>(reader: R, tx: mpsc::Sender<AgentEvent>, stderr: bool) {
    for line in BufReader::new(reader).lines() {
        match line {
            Ok(line) => {
                let event = if stderr {
                    AgentEvent::Stderr(line)
                } else {
                    AgentEvent::Line(line)
                };
                if tx.send(event).is_err() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

fn sessions_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".keel")
        .join("sessions")
}

fn scan_sessions() -> Vec<SessionMeta> {
    let dir = sessions_dir();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut sessions: Vec<SessionMeta> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("jsonl") {
                return None;
            }
            let metadata = entry.metadata().ok()?;
            let (title, turns) = session_title_and_turns(&path);
            Some(SessionMeta {
                path,
                title,
                turns,
                updated: metadata.modified().unwrap_or(UNIX_EPOCH),
            })
        })
        .collect();
    sessions.sort_by_key(|session| std::cmp::Reverse(session.updated));
    sessions.truncate(100);
    sessions
}

/// The newest session whose last task ran in `root`.
pub fn last_session_in(root: &Path) -> Option<PathBuf> {
    let root = root.to_str()?;
    scan_sessions()
        .into_iter()
        .map(|session| session.path)
        .find(|path| session_root(path).as_deref() == Some(root))
}

fn session_root(path: &Path) -> Option<String> {
    let file = std::fs::File::open(path).ok()?;
    BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter_map(|line| serde_json::from_str::<Value>(&line).ok())
        .filter(|value| value["kind"] == "user")
        .filter_map(|value| value["data"]["root"].as_str().map(String::from))
        .last()
}

fn session_title_and_turns(path: &Path) -> (String, usize) {
    let Ok(file) = std::fs::File::open(path) else {
        return (file_stem(path), 0);
    };
    let mut title = None;
    let mut turns = 0;
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let Ok(value) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if value.get("kind").and_then(Value::as_str) == Some("user") {
            turns += 1;
            if title.is_none() {
                if let Some(text) = value
                    .get("data")
                    .and_then(|data| data.get("text"))
                    .and_then(Value::as_str)
                {
                    title = Some(text.trim().replace('\n', " "));
                }
            }
        }
    }
    (
        title
            .filter(|title| !title.is_empty())
            .map(|title| truncate(&title, 36))
            .unwrap_or_else(|| file_stem(path)),
        turns,
    )
}

fn load_session_items(path: &Path) -> Vec<Item> {
    let Ok(file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let mut items = Vec::new();
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let Ok(value) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let Some(kind) = value.get("kind").and_then(Value::as_str) else {
            continue;
        };
        let data = &value["data"];
        match kind {
            "user" => {
                if let Some(text) = data.get("text").and_then(Value::as_str) {
                    items.push(Item::User(text.to_string()));
                }
            }
            "assistant" => {
                if let Some(text) = data.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        items.push(Item::Assistant(text.to_string()));
                    }
                }
                if let Some(tool_calls) = data.get("tool_calls").and_then(Value::as_array) {
                    for tool_call in tool_calls {
                        let name = tool_call
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("tool");
                        let args = tool_call
                            .get("args")
                            .map(|args| compact_json(args, 180))
                            .unwrap_or_default();
                        items.push(Item::ToolCall {
                            name: name.to_string(),
                            args,
                        });
                    }
                }
            }
            "tool" => {
                if let Some(content) = data.get("content").and_then(Value::as_str) {
                    items.push(Item::ToolResult {
                        id: data
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                        output: content.to_string(),
                    });
                }
            }
            _ => {}
        }
    }
    items
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("session")
        .to_string()
}

fn format_tool_args(value: &Value) -> String {
    let Some(map) = value.as_object() else {
        return compact_json(value, 120);
    };
    if map.is_empty() {
        return String::new();
    }
    if let Some(cmd) = map.get("command").and_then(Value::as_str) {
        return truncate(cmd, 100);
    }
    if let Some(todos) = map.get("todos").and_then(Value::as_array) {
        let active = todos
            .iter()
            .find(|t| t.get("status").and_then(Value::as_str) == Some("in_progress"))
            .and_then(|t| t.get("description").and_then(Value::as_str));
        return match active {
            Some(desc) => format!("{} items · {}", todos.len(), truncate(desc, 64)),
            None => format!("{} items", todos.len()),
        };
    }
    if let Some(prompt) = map.get("prompt").and_then(Value::as_str) {
        return match map.get("role").and_then(Value::as_str) {
            Some(role) => format!("[{role}] {}", truncate(prompt, 76)),
            None => truncate(prompt, 92),
        };
    }
    let path = map
        .get("path")
        .or_else(|| map.get("file_path"))
        .and_then(Value::as_str);
    let query = map
        .get("pattern")
        .or_else(|| map.get("query"))
        .and_then(Value::as_str);
    match (query, path) {
        (Some(q), Some(p)) => format!("\"{}\" in {}", truncate(q, 40), truncate(p, 50)),
        (Some(q), None) => format!("\"{}\"", truncate(q, 80)),
        (None, Some(p)) => truncate(p, 96),
        (None, None) => compact_json(value, 100),
    }
}

fn compact_json(value: &Value, max: usize) -> String {
    let text = value.to_string();
    truncate(&text, max)
}

fn truncate(value: &str, max: usize) -> String {
    if value.chars().count() <= max {
        return value.to_string();
    }
    let mut truncated: String = value.chars().take(max.saturating_sub(1)).collect();
    truncated.push('…');
    truncated
}

/// Remembered picks, newest first: `~/.keel/recent-workspaces`.
fn recent_workspaces_file(home: &Path) -> PathBuf {
    home.join(".keel").join("recent-workspaces")
}

/// When a folder was last worked in: the newer of the folder itself and its
/// git index (which changes on checkout, add and commit).
fn last_used(path: &Path) -> SystemTime {
    [path.to_path_buf(), path.join(".git").join("index")]
        .iter()
        .filter_map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
        .max()
        .unwrap_or(UNIX_EPOCH)
}

/// Folders to offer: recent picks first, then everything in the usual
/// project parents (newest first), then git repositories directly in home.
fn project_folders(home: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_to_string(recent_workspaces_file(home))
        .unwrap_or_default()
        .lines()
        .map(PathBuf::from)
        .filter(|path| path.is_dir())
        .collect();
    let parents = ["Projects", "projects", "code", "src", "dev", ""];
    // On case-insensitive disks (macOS) `Projects` and `projects` are one
    // folder: scan each real folder once.
    let mut scanned = Vec::new();
    for parent in parents.map(|name| home.join(name)) {
        let Ok(real) = std::fs::canonicalize(&parent) else {
            continue;
        };
        #[cfg(unix)]
        let identity = {
            use std::os::unix::fs::MetadataExt;
            let Ok(meta) = std::fs::metadata(&real) else {
                continue;
            };
            format!("{}:{}", meta.dev(), meta.ino())
        };
        #[cfg(not(unix))]
        let identity = real.display().to_string().to_lowercase();
        if scanned.contains(&identity) {
            continue;
        }
        scanned.push(identity);
        let Ok(entries) = std::fs::read_dir(&parent) else {
            continue;
        };
        let mut dirs: Vec<(SystemTime, PathBuf)> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                let skip = path.file_name().is_none_or(|name| {
                    let s = name.to_string_lossy();
                    s.starts_with('.')
                        || matches!(
                            s.as_ref(),
                            "node_modules" | "target" | "__pycache__" | "dist" | "build"
                        )
                });
                // Directly in home only git repos count: skips Downloads etc.
                !skip && path.is_dir() && (parent != home || path.join(".git").exists())
            })
            .map(|path| (last_used(&path), path))
            .collect();
        dirs.sort_by_key(|(used, _)| std::cmp::Reverse(*used));
        for (_, path) in dirs {
            if !found.contains(&path) {
                found.push(path);
            }
        }
    }
    found
}

fn remember_workspace(home: &Path, picked: &Path) {
    let file = recent_workspaces_file(home);
    let old = std::fs::read_to_string(&file).unwrap_or_default();
    let mut lines = vec![picked.display().to_string()];
    lines.extend(
        old.lines()
            .filter(|line| Path::new(line) != picked)
            .take(19)
            .map(String::from),
    );
    if let Some(dir) = file.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(&file, lines.join("\n") + "\n");
}

/// Shows `~` instead of the home path.
fn tilde(path: &Path, home: &Path) -> String {
    match path.strip_prefix(home) {
        Ok(rest) => format!("~/{}", rest.display()),
        Err(_) => path.display().to_string(),
    }
}

/// Folders matching the typed filter. A typed path to an existing folder
/// (`~/x`, `/x`) comes first so any folder can be opened, listed or not.
fn filter_folders(all: &[PathBuf], filter: &str, home: &Path) -> Vec<PathBuf> {
    let needle = filter.trim().to_lowercase();
    let mut shown = Vec::new();
    let typed = match filter.trim().strip_prefix('~') {
        Some(rest) => Some(home.join(rest.trim_start_matches('/'))),
        None if filter.trim().starts_with('/') => Some(PathBuf::from(filter.trim())),
        None => None,
    };
    if let Some(path) = typed.filter(|p| p.is_dir()) {
        if path != home && path != Path::new("/") {
            shown.push(path);
        }
    }
    for path in all {
        if !shown.contains(path) && tilde(path, home).to_lowercase().contains(&needle) {
            shown.push(path.clone());
        }
    }
    shown
}

fn rect_contains(rect: Rect, col: u16, row: u16) -> bool {
    col >= rect.x
        && col < rect.x.saturating_add(rect.width)
        && row >= rect.y
        && row < rect.y.saturating_add(rect.height)
}

fn cursor_row_col(input: &[char], cursor: usize) -> (usize, usize) {
    let mut row = 0usize;
    let mut col = 0usize;
    for &ch in input.iter().take(cursor) {
        if ch == '\n' {
            row += 1;
            col = 0;
        } else {
            col += 1;
        }
    }
    (row, col)
}

/// Which list row a mouse click on screen row `row` hit, if any.
fn clicked_row(list: Rect, offset: usize, len: usize, column: u16, row: u16) -> Option<usize> {
    let inside = column >= list.x
        && column < list.x + list.width
        && row >= list.y
        && row < list.y + list.height;
    let index = offset + usize::from(row.checked_sub(list.y)?);
    (inside && index < len).then_some(index)
}

/// Asks which project folder to work in, for when Keel was started in a
/// folder it refuses (home or `/`). Click a folder, or use the arrow keys
/// and Enter; typing filters the list or takes a path. `None` = cancelled.
pub fn pick_workspace(home: &Path) -> Result<Option<PathBuf>> {
    use crossterm::event::{DisableMouseCapture, EnableMouseCapture, MouseButton, MouseEventKind};

    let all = project_folders(home);
    let mut filter = String::new();
    let mut state = ListState::default().with_selected(Some(0));
    let mut list_area = Rect::default();
    let mut terminal = ratatui::init();
    crossterm::execute!(std::io::stdout(), EnableMouseCapture)?;
    let result: Result<Option<PathBuf>> = (|| loop {
        let shown = filter_folders(&all, &filter, home);
        if state.selected().is_none_or(|i| i >= shown.len()) {
            state.select(Some(0));
        }
        terminal.draw(|frame| {
            let [intro, input, list] = Layout::vertical([
                Constraint::Length(3),
                Constraint::Length(3),
                Constraint::Min(3),
            ])
            .areas(frame.area());
            frame.render_widget(
                Paragraph::new(vec![
                    Line::from(Span::styled(
                        "Which project should Keel work in?",
                        Style::default().fg(JADE_BRIGHT).bold(),
                    )),
                    Line::from(Span::styled(
                        "Click a folder, or use ↑ ↓ and Enter. Type to search or paste a path. Esc quits.",
                        Style::default().fg(MUTED),
                    )),
                ]),
                intro.inner(Margin::new(1, 0)),
            );
            frame.render_widget(
                Paragraph::new(format!("› {filter}▏")).block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_type(BorderType::Rounded)
                        .border_style(Style::default().fg(JADE))
                        .title(" search "),
                ),
                input,
            );
            let items: Vec<ListItem> = shown
                .iter()
                .map(|path| {
                    let name = path.file_name().map_or_else(
                        || path.display().to_string(),
                        |n| n.to_string_lossy().into_owned(),
                    );
                    ListItem::new(Line::from(vec![
                        Span::styled(format!("{name:<28} "), Style::default().bold()),
                        Span::styled(
                            format!("{:<44} ", truncate(&tilde(path, home), 44)),
                            Style::default().fg(MUTED),
                        ),
                        Span::styled(relative_time(last_used(path)), Style::default().fg(MUTED)),
                    ]))
                })
                .collect();
            let block = Block::default()
                .borders(Borders::ALL)
                .title(format!(" folders ({}) ", shown.len()));
            list_area = block.inner(list);
            frame.render_stateful_widget(
                List::new(items)
                    .block(block)
                    .highlight_style(Style::default().fg(INK).bg(JADE))
                    .highlight_symbol("▶ "),
                list,
                &mut state,
            );
        })?;
        let selected = state.selected().unwrap_or(0);
        match event::read()? {
            Event::Key(key) if key.kind != KeyEventKind::Release => match key.code {
                KeyCode::Esc => return Ok(None),
                KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    return Ok(None);
                }
                KeyCode::Enter => {
                    if let Some(path) = shown.get(selected) {
                        return Ok(Some(path.clone()));
                    }
                }
                KeyCode::Up => state.select(Some(selected.saturating_sub(1))),
                KeyCode::Down => {
                    state.select(Some((selected + 1).min(shown.len().saturating_sub(1))))
                }
                KeyCode::PageUp => state.select(Some(selected.saturating_sub(10))),
                KeyCode::PageDown => {
                    state.select(Some((selected + 10).min(shown.len().saturating_sub(1))))
                }
                KeyCode::Backspace => {
                    filter.pop();
                }
                KeyCode::Char(character) => filter.push(character),
                _ => {}
            },
            Event::Paste(text) => filter.push_str(text.trim()),
            Event::Mouse(mouse) => match mouse.kind {
                MouseEventKind::Down(MouseButton::Left) => {
                    let hit = clicked_row(
                        list_area,
                        state.offset(),
                        shown.len(),
                        mouse.column,
                        mouse.row,
                    );
                    if let Some(path) = hit.and_then(|index| shown.get(index)) {
                        return Ok(Some(path.clone()));
                    }
                }
                MouseEventKind::ScrollUp => state.select(Some(selected.saturating_sub(1))),
                MouseEventKind::ScrollDown => {
                    state.select(Some((selected + 1).min(shown.len().saturating_sub(1))))
                }
                _ => {}
            },
            _ => {}
        }
    })();
    let _ = crossterm::execute!(std::io::stdout(), DisableMouseCapture);
    ratatui::restore();
    if let Ok(Some(path)) = &result {
        remember_workspace(home, path);
    }
    result
}

fn relative_time(updated: SystemTime) -> String {
    let elapsed = SystemTime::now()
        .duration_since(updated)
        .unwrap_or_default()
        .as_secs();
    if elapsed < 60 {
        "now".to_string()
    } else if elapsed < 3_600 {
        format!("{}m", elapsed / 60)
    } else if elapsed < 86_400 {
        format!("{}h", elapsed / 3_600)
    } else {
        format!("{}d", elapsed / 86_400)
    }
}

/// Run the terminal cockpit. Restores the terminal before returning.
pub fn run(config: Config) -> Result<()> {
    if !std::io::stdout().is_terminal() {
        anyhow::bail!("keel tui needs an interactive terminal (stdout is not a TTY)");
    }
    let initial_prompt = config.prompt.clone();
    let resume = config.resume.clone();
    let mut app = App::new(config);
    app.scan_sessions();
    if let Some(path) = resume {
        if let Some(index) = app.sessions.iter().position(|s| s.path == path) {
            app.load_session(index);
            app.focus = Focus::Composer;
        }
    }
    if let Some(prompt) = initial_prompt {
        app.start_turn(prompt);
    }

    let mut terminal = ratatui::init();
    let _ = crossterm::execute!(std::io::stdout(), EnableMouseCapture);
    let result: Result<()> = (|| {
        loop {
            app.drain_agent();
            terminal.draw(|frame| app.render(frame))?;
            if event::poll(POLL)? {
                match event::read()? {
                    Event::Key(key) => app.handle_key(key),
                    Event::Mouse(mouse) => app.handle_mouse(mouse),
                    Event::Paste(text) if app.focus == Focus::Composer => {
                        for character in text.chars() {
                            app.input.insert(app.cursor, character);
                            app.cursor += 1;
                        }
                    }
                    _ => {}
                }
            }
            app.animation = app.animation.wrapping_add(1);
            if app.quit {
                break;
            }
        }
        Ok(())
    })();
    let _ = crossterm::execute!(std::io::stdout(), DisableMouseCapture);
    ratatui::restore();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncates_on_character_boundaries() {
        assert_eq!(truncate("hello", 10), "hello");
        assert_eq!(truncate("hello world", 6), "hello…");
        assert_eq!(truncate("ääkkösiä", 4), "ääk…");
    }

    #[test]
    fn folder_filter_matches_names_and_takes_typed_paths() {
        let home = std::env::temp_dir().join(format!("keel-pick-{}", std::process::id()));
        let alpha = home.join("Projects").join("alpha");
        let beta = home.join("Projects").join("beta");
        std::fs::create_dir_all(&alpha).unwrap();
        std::fs::create_dir_all(&beta).unwrap();
        std::fs::create_dir_all(home.join("Downloads")).unwrap();
        std::fs::create_dir_all(home.join("repo").join(".git")).unwrap();
        // Stands in for a case-insensitive disk, where `projects` is `Projects`.
        #[cfg(unix)]
        let _ = std::os::unix::fs::symlink(home.join("Projects"), home.join("projects"));

        let all = project_folders(&home);
        assert!(all.contains(&alpha) && all.contains(&beta));
        assert!(
            all.contains(&home.join("repo")),
            "git repo in home is offered"
        );
        assert!(
            !all.contains(&home.join("Downloads")),
            "plain home folders are not"
        );

        assert_eq!(
            filter_folders(&all, "ALP", &home),
            vec![alpha.clone()],
            "listed once"
        );
        let typed = filter_folders(&all, "~/Downloads", &home);
        assert_eq!(typed.first(), Some(&home.join("Downloads")));
        assert!(
            filter_folders(&all, "~", &home).first() != Some(&home),
            "home itself is never offered"
        );

        remember_workspace(&home, &beta);
        assert_eq!(
            project_folders(&home).first(),
            Some(&beta),
            "last pick comes first"
        );
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn click_maps_to_the_scrolled_row() {
        let list = Rect::new(1, 7, 60, 5);
        assert_eq!(clicked_row(list, 0, 3, 10, 7), Some(0));
        assert_eq!(clicked_row(list, 4, 20, 10, 9), Some(6));
        assert_eq!(
            clicked_row(list, 0, 3, 10, 10),
            None,
            "below the last folder"
        );
        assert_eq!(clicked_row(list, 0, 3, 10, 6), None, "on the border");
        assert_eq!(clicked_row(list, 0, 3, 0, 7), None, "left of the list");
    }

    #[test]
    fn relative_time_has_compact_buckets() {
        assert_eq!(relative_time(SystemTime::now()), "now");
    }

    #[test]
    fn parses_turn_summary() {
        let value = serde_json::json!({
            "duration_ms": 1500,
            "tool_calls": 3,
            "modified_files": ["src/main.rs"],
            "lines_added": 4,
            "lines_deleted": 1,
            "tests_passed": 12,
            "tests_regressions": 0,
            "estimated_tokens": 99
        });
        let stats = TurnStats::from_json(&value).unwrap();
        assert_eq!(stats.tool_calls, 3);
        assert_eq!(stats.modified_files, vec!["src/main.rs"]);
        assert_eq!(stats.estimated_tokens, Some(99));
    }

    #[test]
    fn renders_stream_and_toggleable_drawers() {
        let mut app = App::new(Config {
            root: PathBuf::from("/tmp/demo-app"),
            model: "bonsai-9b".into(),
            base_url: "http://127.0.0.1:8080/v1".into(),
            ..Default::default()
        });
        assert!(!app.show_logbook && !app.show_sidebar);
        let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(100, 28)).unwrap();
        let draw = |t: &mut ratatui::Terminal<ratatui::backend::TestBackend>, a: &mut App| {
            t.draw(|f| a.render(f)).unwrap();
            t.backend()
                .buffer()
                .content()
                .iter()
                .map(|c| c.symbol())
                .collect::<String>()
        };
        let idle = draw(&mut term, &mut app);
        assert!(idle.contains("KEEL") && idle.contains("Keel Code") && !idle.contains("SESSIONS"));
        app.toggle_logbook();
        app.show_sidebar = true;
        app.running = true;
        let open = draw(&mut term, &mut app);
        assert!(
            open.contains("SESSIONS") && open.contains("SHIP") && open.contains("Keel is working")
        );
    }

    #[test]
    fn renders_markdown_and_inline_file_edit_diff() {
        let mut lines = Vec::new();
        push_markdown(
            &mut lines,
            "# Heading\n- **bold** and `code` and *ital*\n```rust\nfn main() {}\n```",
        );
        let joined: String = lines
            .iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("Heading"));
        assert!(joined.contains("• bold and  code  and ital"));
        assert!(joined.contains("╭─ rust"));
        assert!(joined.contains("fn main() {}"));

        let mut app = App::new(Config {
            root: PathBuf::from("/tmp/demo-app"),
            model: "bonsai-9b".into(),
            base_url: "http://127.0.0.1:8080/v1".into(),
            ..Default::default()
        });
        app.handle_agent_line(
            r#"{"type":"file_edit","path":"src/lib.rs","diff":"--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,1 +1,1 @@\n-old\n+new\n"}"#,
        );
        let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(100, 24)).unwrap();
        term.draw(|f| app.render(f)).unwrap();
        let screen: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(screen.contains("edit src/lib.rs"));
        assert!(screen.contains("+1 -1"));
        assert!(screen.contains("-old"));
        assert!(screen.contains("+new"));
    }

    #[test]
    fn multiline_slash_commands_and_mouse_scroll() {
        let mut app = App::new(Config {
            root: PathBuf::from("/tmp/demo-app"),
            model: "bonsai-9b".into(),
            base_url: "http://127.0.0.1:8080/v1".into(),
            ..Default::default()
        });
        // Multiline input with Shift+Enter
        for ch in "line1".chars() {
            app.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT));
        for ch in "line2".chars() {
            app.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert_eq!(cursor_row_col(&app.input, app.cursor), (1, 5));

        // Slash command filtering + Enter execution (/ship toggles sidebar)
        app.input = "/sh".chars().collect();
        app.cursor = app.input.len();
        assert_eq!(app.slash_matches().first().map(|m| m.0), Some("/ship"));
        let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(100, 28)).unwrap();
        term.draw(|f| app.render(f)).unwrap();
        let screen: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(screen.contains("Commands") && screen.contains("/ship"));

        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(app.show_sidebar);
        assert!(app.input.is_empty());

        // Mouse wheel scrolls wake
        app.message_scroll = 10;
        app.handle_mouse(MouseEvent {
            kind: MouseEventKind::ScrollUp,
            column: 20,
            row: 10,
            modifiers: KeyModifiers::NONE,
        });
        assert_eq!(app.message_scroll, 7);
        assert!(!app.auto_scroll);
    }

    #[test]
    fn opens_project_picker_in_menu_and_switches_root() {
        let dir = std::env::temp_dir().join(format!("keel-proj-pick-{}", std::process::id()));
        let alpha = dir.join("Projects").join("alpha");
        std::fs::create_dir_all(&alpha).unwrap();
        let mut app = App::new(Config {
            root: dir.clone(),
            needs_project_pick: true,
            model: "bonsai-9b".into(),
            base_url: "http://127.0.0.1:8080/v1".into(),
            ..Default::default()
        });
        assert!(app.project_picker.is_some());
        if let Some(picker) = app.project_picker.as_mut() {
            picker.home = dir.clone();
            picker.all = vec![alpha.clone()];
        }
        let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(100, 28)).unwrap();
        term.draw(|f| app.render(f)).unwrap();
        let screen: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(screen.contains("Choose project") && screen.contains("alpha"));

        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(app.project_picker.is_none());
        assert!(!app.config.needs_project_pick);
        assert_eq!(app.config.root, std::fs::canonicalize(&alpha).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn formats_tool_args_and_skips_node_modules() {
        assert_eq!(format_tool_args(&serde_json::json!({})), "");
        assert_eq!(
            format_tool_args(&serde_json::json!({"path": "Sources/ContentView.swift"})),
            "Sources/ContentView.swift"
        );
        assert_eq!(
            format_tool_args(&serde_json::json!({"command": "cargo test"})),
            "cargo test"
        );
        assert_eq!(
            format_tool_args(&serde_json::json!({"pattern": "foo", "path": "src"})),
            "\"foo\" in src"
        );
        assert_eq!(
            format_tool_args(&serde_json::json!({
                "todos": [{"description": "Audit UI", "status": "in_progress"}]
            })),
            "1 items · Audit UI"
        );
        assert_eq!(
            format_tool_args(&serde_json::json!({
                "role": "auditor",
                "prompt": "Check auth boundary"
            })),
            "[auditor] Check auth boundary"
        );
        let meter = context_meter_line(16_384, 32_768).to_string();
        assert!(meter.contains("50%") && meter.contains("██████░░░░░░"));

        let dir = std::env::temp_dir().join(format!("keel-nm-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("Projects").join("node_modules")).unwrap();
        std::fs::create_dir_all(dir.join("Projects").join("real-app")).unwrap();
        let found = project_folders(&dir);
        assert!(found.contains(&dir.join("Projects").join("real-app")));
        assert!(!found.contains(&dir.join("Projects").join("node_modules")));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
