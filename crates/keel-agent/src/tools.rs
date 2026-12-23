//! Built-in tools: read_file, list_dir, grep, edit_file, write_file, shell.
//! All paths are confined to a root, and `shell` enforces Linux Landlock when enabled.

use crate::sandbox::{SandboxPolicy, ToolRegistry};
use crate::{CancelToken, Tool, ToolSpec};
use anyhow::{bail, Context as _, Result};
use keel_kernel::{Plugin, Scope};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::{Component, Path, PathBuf};
#[cfg(test)]
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

const MAX_OUT: usize = 32 * 1024;
const MAX_PIPE_CAPTURE: usize = 1024 * 1024;
const TRUNCATION: &str = "\n…[truncated]\n";
const MAX_GREP_FILE_SIZE: u64 = 10 * 1024 * 1024;

/// Terminate a child process and its entire process group cleanly.
pub fn kill_process_group(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        let pid = child.id() as i32;
        if pid > 1 {
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Drain the pipe, retaining a bounded prefix and suffix. Short output is exact.
pub fn read_pipe_capped<R: Read>(mut pipe: R) -> Vec<u8> {
    let head_limit = MAX_PIPE_CAPTURE / 2;
    let tail_limit = MAX_PIPE_CAPTURE - head_limit;
    let mut head = Vec::new();
    let mut tail = VecDeque::new();
    let mut total = 0usize;
    let mut chunk = [0u8; 8192];
    loop {
        let n = match pipe.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        total = total.saturating_add(n);
        let take = (head_limit - head.len()).min(n);
        head.extend_from_slice(&chunk[..take]);
        let rest = &chunk[take..n];
        let overflow = (tail.len() + rest.len()).saturating_sub(tail_limit);
        tail.drain(..overflow);
        tail.extend(rest.iter().copied());
    }
    let skip = if total > MAX_PIPE_CAPTURE {
        head.extend_from_slice(TRUNCATION.as_bytes());
        TRUNCATION.len()
    } else {
        0
    };
    head.extend(tail.into_iter().skip(skip));
    head
}

/// Run `cmd` to completion with a hard `timeout` and capped stdout/stderr.
///
/// On Unix the child leads its own process group and the whole group is killed on
/// timeout, so grandchildren cannot outlive the call. Stdin is closed.
pub fn run_command_bounded(
    cmd: std::process::Command,
    timeout: std::time::Duration,
) -> Result<std::process::Output> {
    run_command_cancellable(cmd, timeout, None)
}

fn run_command_cancellable(
    mut cmd: std::process::Command,
    timeout: Duration,
    cancel: Option<&CancelToken>,
) -> Result<std::process::Output> {
    if cancel.is_some_and(CancelToken::is_cancelled) {
        bail!("command stopped by user");
    }
    use std::process::Stdio;
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd.spawn().context("spawning command")?;
    let out_pipe = child.stdout.take();
    let err_pipe = child.stderr.take();
    let out_t = std::thread::spawn(move || out_pipe.map(read_pipe_capped).unwrap_or_default());
    let err_t = std::thread::spawn(move || err_pipe.map(read_pipe_capped).unwrap_or_default());

    let start = std::time::Instant::now();
    let status = loop {
        if cancel.is_some_and(CancelToken::is_cancelled) {
            kill_process_group(&mut child);
            bail!("command stopped by user");
        }
        match child.try_wait() {
            Ok(Some(st)) if out_t.is_finished() && err_t.is_finished() => break st,
            Ok(_) if start.elapsed() > timeout => {
                kill_process_group(&mut child);
                bail!("command timed out after {}s", timeout.as_secs());
            }
            Ok(_) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => {
                kill_process_group(&mut child);
                return Err(e).context("waiting on command");
            }
        }
    };
    Ok(std::process::Output {
        status,
        stdout: out_t.join().unwrap_or_default(),
        stderr: err_t.join().unwrap_or_default(),
    })
}

/// Resolve `rel` under `root`, rejecting absolute paths, `..` escapes, and symlinks
/// that resolve outside the canonicalized workspace root.
pub fn confine(root: &Path, rel: &str) -> Result<PathBuf> {
    let p = Path::new(rel);
    if p.is_absolute() {
        bail!("absolute paths are not allowed: {rel}");
    }
    if p.components()
        .any(|c| matches!(c, Component::ParentDir | Component::Prefix(_)))
    {
        bail!("path escapes workspace: {rel}");
    }
    let canon_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let joined = root.join(p);

    // If the path already exists, canonicalize directly and verify prefix.
    if let Ok(canon_target) = joined.canonicalize() {
        if !canon_target.starts_with(&canon_root) {
            bail!("symlink escapes workspace: {rel}");
        }
        return Ok(joined);
    }

    // If joined does not exist (e.g. creating a new file before write_file),
    // traverse component by component to ensure no ancestor directory resolves
    // through a symlink pointing outside the workspace.
    let mut current = canon_root.clone();
    for comp in p.components() {
        match comp {
            Component::Normal(c) => {
                current = current.join(c);
                if let Ok(meta) = current.symlink_metadata() {
                    if meta.file_type().is_symlink() {
                        match current.canonicalize() {
                            Ok(resolved) => {
                                if !resolved.starts_with(&canon_root) {
                                    bail!("symlink escapes workspace: {rel}");
                                }
                                current = resolved;
                            }
                            Err(_) => {
                                bail!("broken symlink in path: {rel}");
                            }
                        }
                    }
                }
            }
            Component::CurDir => {}
            _ => bail!("invalid path component: {rel}"),
        }
    }

    Ok(joined)
}

/// Returns true if the relative path targets sensitive repository or environment structures:
/// - `.git/` or `.git`
/// - `.env` or `.env.*`
/// - `.ssh/` or `.ssh`
/// - `.keel/` or `.keel` (session logs, flight recordings, checkpoints)
pub fn is_protected_path(rel: &str) -> bool {
    let p = Path::new(rel);
    for component in p.components() {
        if let Component::Normal(c) = component {
            let s = c.to_string_lossy();
            if s == ".git" || s == ".ssh" || s == ".keel" || s == ".env" || s.starts_with(".env.") {
                return true;
            }
        }
    }
    let trimmed = rel
        .trim()
        .trim_start_matches("./")
        .trim_start_matches(".\\");
    trimmed == ".env"
        || trimmed.starts_with(".env.")
        || trimmed == ".git"
        || trimmed.starts_with(".git/")
        || trimmed.starts_with(".git\\")
        || trimmed == ".ssh"
        || trimmed.starts_with(".ssh/")
        || trimmed.starts_with(".ssh\\")
        || trimmed == ".keel"
        || trimmed.starts_with(".keel/")
        || trimmed.starts_with(".keel\\")
}

/// Detects destructive commands that would wipe the workspace root, root filesystem, or git repository.
pub fn is_destructive_command(cmd: &str) -> Option<&'static str> {
    let lower = cmd.to_ascii_lowercase();
    let trimmed = lower.trim();

    let dangerous_patterns = [
        (
            "rm -rf /",
            "destructive root directory removal (`rm -rf /`)",
        ),
        (
            "rm -fr /",
            "destructive root directory removal (`rm -fr /`)",
        ),
        ("rm -rf /*", "destructive root directory wipe (`rm -rf /*`)"),
        (
            "rm -rf .",
            "destructive workspace directory wipe (`rm -rf .`)",
        ),
        (
            "rm -rf ..",
            "destructive parent directory removal (`rm -rf ..`)",
        ),
        (
            "rm -rf *",
            "destructive workspace wildcard wipe (`rm -rf *`)",
        ),
        (
            "rm -rf .git",
            "destructive git repository removal (`rm -rf .git`)",
        ),
        (
            "rm -rf .keel",
            "destructive keel harness directory removal (`rm -rf .keel`)",
        ),
        (
            "rm -rf .ssh",
            "destructive ssh credentials removal (`rm -rf .ssh`)",
        ),
        ("mkfs", "destructive filesystem formatting (`mkfs`)"),
        ("> /dev/sda", "raw disk wipe (`> /dev/sda`)"),
        ("dd if=/dev/zero", "raw disk wipe (`dd if=/dev/zero`)"),
        (":(){ :|:& };:", "fork bomb"),
    ];

    for (pat, reason) in dangerous_patterns {
        // `rm` patterns name an exact target: `rm -rf .` must not match `rm -rf ./build`.
        if crate::interceptor::pattern_matches(trimmed, pat, false) {
            return Some(reason);
        }
    }
    None
}

fn truncate(mut s: String) -> String {
    if s.len() > MAX_OUT {
        let mut cut = MAX_OUT;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
        s.push_str("\n…[truncated]");
    }
    s
}

// Shell diagnostics often end with the useful failure summary. File reads
// retain their existing prefix-only behavior; shell output keeps both ends.
pub(crate) fn truncate_shell(s: String) -> String {
    if s.len() <= MAX_OUT {
        return s;
    }
    let mut head = MAX_OUT / 2;
    while !s.is_char_boundary(head) {
        head -= 1;
    }
    let mut tail = s.len() - MAX_OUT / 2;
    while !s.is_char_boundary(tail) {
        tail += 1;
    }
    format!("{}{}{}", &s[..head], TRUNCATION, &s[tail..])
}

/// Slice lines from file content given optional 1-indexed `offset`, line count `limit`, and `line_numbers`.
pub fn slice_file_lines(
    content: &str,
    rel_path: &str,
    offset: Option<usize>,
    limit: Option<usize>,
    line_numbers: bool,
) -> String {
    if offset.is_none() && limit.is_none() && !line_numbers {
        return truncate(content.to_string());
    }

    let lines: Vec<&str> = content.lines().collect();
    let total = lines.len();
    let start = offset.unwrap_or(1).max(1) - 1;

    if start >= total && total > 0 {
        return format!(
            "[offset {} exceeds file length ({} lines) in {}]",
            start + 1,
            total,
            rel_path
        );
    }

    let end = if let Some(lim) = limit {
        (start + lim).min(total)
    } else {
        total
    };

    let slice = if start < total {
        &lines[start..end]
    } else {
        &[]
    };
    let mut out = format!(
        "[lines {}-{} of {} in {}]\n",
        start + 1,
        end,
        total,
        rel_path
    );

    if line_numbers {
        let width = end.to_string().len().max(3);
        for (i, line) in slice.iter().enumerate() {
            let line_no = start + i + 1;
            out.push_str(&format!("{:>width$} | {}\n", line_no, line, width = width));
        }
    } else {
        out.push_str(&slice.join("\n"));
    }

    truncate(out)
}

fn arg<'a>(a: &'a Value, k: &str) -> Result<&'a str> {
    a[k].as_str()
        .with_context(|| format!("missing string argument `{k}`"))
}

pub struct ReadFile(pub PathBuf);
impl Tool for ReadFile {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read_file".into(),
            description: "Read a UTF-8 text file relative to the workspace. Supports optional 1-indexed line `offset`, `limit` (max lines), and `line_numbers` (prefix lines with line numbers).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Relative path to file in workspace" },
                    "offset": { "type": "integer", "description": "Optional 1-indexed line number to start reading from" },
                    "limit": { "type": "integer", "description": "Optional maximum number of lines to read" },
                    "line_numbers": { "type": "boolean", "description": "Optional boolean to prepend line numbers formatted as `N | ...`" }
                },
                "required": ["path"]
            }),
        }
    }
    fn mutating(&self) -> bool {
        false
    }
    fn run(&self, a: &Value) -> Result<String> {
        let rel = arg(a, "path")?;
        let p = confine(&self.0, rel)?;
        let meta = std::fs::symlink_metadata(&p)
            .with_context(|| format!("checking metadata for {}", p.display()))?;
        if meta.is_dir() {
            bail!("{} is a directory; use list_dir", p.display());
        }
        if !meta.file_type().is_file() {
            bail!("{} is not a regular file", p.display());
        }
        if meta.len() > crate::vfs::MAX_VFS_FILE_BYTES {
            bail!("{} exceeds 64MB limit ({} bytes)", p.display(), meta.len());
        }

        let offset = a.get("offset").and_then(|v| v.as_u64()).map(|n| n as usize);
        let limit = a.get("limit").and_then(|v| v.as_u64()).map(|n| n as usize);
        let line_numbers = a
            .get("line_numbers")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let text = if offset.is_none() && limit.is_none() && !line_numbers {
            let mut file =
                std::fs::File::open(&p).with_context(|| format!("opening {}", p.display()))?;
            let mut buf = Vec::new();
            file.by_ref()
                .take((MAX_OUT * 2) as u64)
                .read_to_end(&mut buf)
                .with_context(|| format!("reading {}", p.display()))?;
            match String::from_utf8(buf) {
                Ok(s) => s,
                Err(e) => {
                    let valid = e.into_bytes();
                    let lossy = String::from_utf8_lossy(&valid);
                    format!(
                        "[binary or non-UTF-8 content; size: {} bytes]\n{}",
                        meta.len(),
                        lossy
                    )
                }
            }
        } else {
            let raw_bytes =
                std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
            match String::from_utf8(raw_bytes) {
                Ok(s) => s,
                Err(e) => {
                    let valid = e.into_bytes();
                    let lossy = String::from_utf8_lossy(&valid);
                    format!(
                        "[binary or non-UTF-8 content; size: {} bytes]\n{}",
                        meta.len(),
                        lossy
                    )
                }
            }
        };

        Ok(slice_file_lines(&text, rel, offset, limit, line_numbers))
    }
}

/// Read-only directory listing. Exists so models never need `shell` just to `ls`
/// (a weak model wastes whole steps on denied shell calls otherwise).
pub struct ListDir(pub PathBuf);
impl Tool for ListDir {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "list_dir".into(),
            description: "List entries of a directory relative to the workspace (default '.'). Directories end with '/'.".into(),
            parameters: json!({"type":"object","properties":{"path":{"type":"string"}}}),
        }
    }
    fn mutating(&self) -> bool {
        false
    }
    fn run(&self, a: &Value) -> Result<String> {
        let p = confine(&self.0, a["path"].as_str().unwrap_or("."))?;
        let mut names: Vec<String> = std::fs::read_dir(&p)
            .with_context(|| format!("listing {}", p.display()))?
            .filter_map(|e| e.ok())
            .map(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                if e.path().is_dir() {
                    format!("{n}/")
                } else {
                    n
                }
            })
            .collect();
        names.sort();
        Ok(truncate(names.join("\n")))
    }
}

pub struct WriteFile {
    pub root: PathBuf,
    pub allow_protected: bool,
}

impl WriteFile {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            allow_protected: false,
        }
    }

    pub fn with_allow_protected(root: impl Into<PathBuf>, allow_protected: bool) -> Self {
        Self {
            root: root.into(),
            allow_protected,
        }
    }
}

impl Tool for WriteFile {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "write_file".into(),
            description: "Create or overwrite a file relative to the workspace.".into(),
            parameters: json!({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}),
        }
    }
    fn mutating(&self) -> bool {
        true
    }
    fn run(&self, a: &Value) -> Result<String> {
        let rel = arg(a, "path")?;
        if !self.allow_protected && is_protected_path(rel) {
            bail!("access denied: `{rel}` is a protected path (.git, .env, .ssh, .keel). Modifying sensitive workspace metadata is forbidden (use --allow-protected to override).");
        }
        let p = confine(&self.root, rel)?;
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        if let Ok(meta) = std::fs::symlink_metadata(&p) {
            if !meta.file_type().is_file() {
                bail!("{} is not a regular file", p.display());
            }
        }
        let c = arg(a, "content")?;
        if c.len() as u64 > crate::vfs::MAX_VFS_FILE_BYTES {
            bail!("content exceeds 64MB limit ({} bytes)", c.len());
        }
        std::fs::write(&p, c)?;
        Ok(format!("wrote {} bytes to {}", c.len(), p.display()))
    }
}

/// Surgical edit: replace one occurrence of `old` with `new`.
/// Supports exact match, whitespace-normalized line matching, and fuzzy matching.
pub struct EditFile {
    pub root: PathBuf,
    pub allow_protected: bool,
}

impl EditFile {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            allow_protected: false,
        }
    }

    pub fn with_allow_protected(root: impl Into<PathBuf>, allow_protected: bool) -> Self {
        Self {
            root: root.into(),
            allow_protected,
        }
    }
}

impl Tool for EditFile {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "edit_file".into(),
            description: "Replace one occurrence of `old` with `new` in a file. Resilient to whitespace and indentation differences. Include surrounding lines if needed to make it unique.".into(),
            parameters: json!({"type":"object","properties":{"path":{"type":"string"},"old":{"type":"string"},"new":{"type":"string"}},"required":["path","old","new"]}),
        }
    }
    fn mutating(&self) -> bool {
        true
    }
    fn run(&self, a: &Value) -> Result<String> {
        let rel = arg(a, "path")?;
        if !self.allow_protected && is_protected_path(rel) {
            bail!("access denied: `{rel}` is a protected path (.git, .env, .ssh, .keel). Modifying sensitive workspace metadata is forbidden (use --allow-protected to override).");
        }
        let p = confine(&self.root, rel)?;
        let meta = std::fs::symlink_metadata(&p)
            .with_context(|| format!("checking metadata for {}", p.display()))?;
        if !meta.file_type().is_file() {
            bail!("{} is not a regular file", p.display());
        }
        if meta.len() > crate::vfs::MAX_VFS_FILE_BYTES {
            bail!("{} exceeds 64MB limit ({} bytes)", p.display(), meta.len());
        }
        let (old, new) = (arg(a, "old")?, arg(a, "new")?);
        let text =
            std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
        let (updated, quality) = crate::patch::fuzzy_replace(&text, old, new)?;
        std::fs::write(&p, updated)?;
        match quality {
            crate::patch::MatchQuality::Exact => Ok(format!("edited {}", p.display())),
            other => Ok(format!("edited {} ({other})", p.display())),
        }
    }
}

/// Multi-hunk patch tool: applies search/replace blocks or unified diff hunks.
pub struct PatchFile {
    pub root: PathBuf,
    pub allow_protected: bool,
}

impl PatchFile {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            allow_protected: false,
        }
    }

    pub fn with_allow_protected(root: impl Into<PathBuf>, allow_protected: bool) -> Self {
        Self {
            root: root.into(),
            allow_protected,
        }
    }
}

impl Tool for PatchFile {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "patch_file".into(),
            description: "Apply unified diff hunks (@@ ... @@) or search/replace blocks (<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE) to a file. Resilient to indentation and whitespace drift.".into(),
            parameters: json!({"type":"object","properties":{"path":{"type":"string"},"patch":{"type":"string"}},"required":["path","patch"]}),
        }
    }
    fn mutating(&self) -> bool {
        true
    }
    fn run(&self, a: &Value) -> Result<String> {
        let rel = arg(a, "path")?;
        if !self.allow_protected && is_protected_path(rel) {
            bail!("access denied: `{rel}` is a protected path (.git, .env, .ssh, .keel). Modifying sensitive workspace metadata is forbidden (use --allow-protected to override).");
        }
        let p = confine(&self.root, rel)?;
        let meta = std::fs::symlink_metadata(&p)
            .with_context(|| format!("checking metadata for {}", p.display()))?;
        if !meta.file_type().is_file() {
            bail!("{} is not a regular file", p.display());
        }
        if meta.len() > crate::vfs::MAX_VFS_FILE_BYTES {
            bail!("{} exceeds 64MB limit ({} bytes)", p.display(), meta.len());
        }
        let patch_text = arg(a, "patch")?;
        let text =
            std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
        let outcome = crate::patch::apply_patch(&text, patch_text)?;
        std::fs::write(&p, outcome.modified_text)?;
        Ok(format!(
            "patched {} ({} hunk(s) applied via {})",
            p.display(),
            outcome.hunks_applied,
            outcome.quality
        ))
    }
}

/// Regular-expression or plain-text search across the workspace (skips .git, target, node_modules).
pub struct Grep(pub PathBuf);
impl Tool for Grep {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "grep".into(),
            description: "Search files, line by line, for a regular expression (such as `foo|bar` or `fn \\w+`) or plain text. Returns path:line:text. Optional `path` narrows to a subdirectory or file; optional `case_insensitive` enables case-insensitive matching.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Regular expression or plain text to search for" },
                    "path": { "type": "string", "description": "Optional subdirectory or file path to search within" },
                    "case_insensitive": { "type": "boolean", "description": "Optional boolean to ignore letter casing" }
                },
                "required": ["pattern"]
            }),
        }
    }
    fn mutating(&self) -> bool {
        false
    }
    fn run(&self, a: &Value) -> Result<String> {
        let pat = arg(a, "pattern")?;
        let start = confine(&self.0, a["path"].as_str().unwrap_or("."))?;
        let case_insensitive = a
            .get("case_insensitive")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let pattern = search_pattern(pat, case_insensitive)?;
        let mut hits = Vec::new();
        let mut visited = 0usize;
        walk(&start, &self.0, &pattern, 0, &mut visited, &mut hits);
        if hits.is_empty() {
            return Ok("no matches".into());
        }
        Ok(truncate(hits.join("\n")))
    }
}

/// Models write `foo|bar`, but also plain code such as `run(&dir)`. A line matches
/// as either one, and a pattern that is not a valid expression is plain text.
fn search_pattern(pat: &str, case_insensitive: bool) -> Result<regex::Regex> {
    let build = |source: &str| {
        regex::RegexBuilder::new(source)
            .case_insensitive(case_insensitive)
            .build()
    };
    let plain = regex::escape(pat);
    match build(pat) {
        Ok(_) => Ok(build(&format!("{plain}|(?:{pat})"))?),
        Err(_) => Ok(build(&plain)?),
    }
}

const MAX_HITS: usize = 100;
const MAX_GREP_DEPTH: usize = 32;
const MAX_GREP_VISITED: usize = 100_000;

fn walk(
    p: &Path,
    root: &Path,
    pattern: &regex::Regex,
    depth: usize,
    visited: &mut usize,
    hits: &mut Vec<String>,
) {
    if hits.len() >= MAX_HITS || *visited >= MAX_GREP_VISITED || depth > MAX_GREP_DEPTH {
        return;
    }
    *visited += 1;

    let Ok(meta) = std::fs::symlink_metadata(p) else {
        return;
    };
    if meta.file_type().is_symlink() {
        return;
    }

    if meta.is_dir() {
        let Ok(rd) = std::fs::read_dir(p) else { return };
        let mut entries: Vec<_> = rd.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let n = e.file_name();
            if matches!(
                n.to_string_lossy().as_ref(),
                ".git" | "target" | "node_modules"
            ) {
                continue;
            }
            if e.file_type().map(|t| t.is_symlink()).unwrap_or(true) {
                continue;
            }
            walk(&e.path(), root, pattern, depth + 1, visited, hits);
        }
    } else if meta.file_type().is_file() {
        if meta.len() > MAX_GREP_FILE_SIZE {
            return;
        }
        let Ok(file) = std::fs::File::open(p) else {
            return;
        };
        let reader = BufReader::new(file);
        let rel = p.strip_prefix(root).unwrap_or(p).display().to_string();

        for (i, line_res) in reader.lines().enumerate() {
            if hits.len() >= MAX_HITS {
                break;
            }
            if let Ok(line) = line_res {
                if pattern.is_match(&line) {
                    hits.push(format!("{rel}:{}:{}", i + 1, line.trim()));
                }
            }
        }
    }
}

/// Returns true if an environment variable name is likely to contain sensitive credentials,
/// tokens, or secret keys that should not be passed to untrusted child processes.
pub fn is_sensitive_env_var(k: &str) -> bool {
    let u = k.to_uppercase();
    // Allow non-sensitive CI and build metadata
    if u == "GITHUB_ACTIONS"
        || u == "GITHUB_REPOSITORY"
        || u == "GITHUB_REF"
        || u == "GITHUB_SHA"
        || u == "GITHUB_RUN_ID"
        || u == "GITHUB_WORKFLOW"
        || u == "GITHUB_JOB"
    {
        return false;
    }
    u.ends_with("_API_KEY")
        || u.ends_with("_TOKEN")
        || u.ends_with("_SECRET")
        || u.contains("API_KEY")
        || u.contains("SECRET_ACCESS_KEY")
        || u.contains("ACCESS_TOKEN")
        || u.contains("PRIVATE_KEY")
        || u.contains("AUTH_TOKEN")
        || u == "GITHUB_TOKEN"
        || u == "GH_TOKEN"
        || u.starts_with("AWS_SECRET")
        || u.starts_with("AWS_SESSION")
        || u.starts_with("AWS_SECURITY")
        || u.starts_with("SSH_AUTH")
        || u == "DATABASE_URL"
}

pub struct Shell {
    pub root: PathBuf,
    pub sandbox: SandboxPolicy,
    pub timeout: Duration,
    pub allow_protected: bool,
    cancel: Option<CancelToken>,
}

impl Shell {
    pub fn new(root: PathBuf) -> Self {
        Self {
            sandbox: SandboxPolicy::new(root.clone(), true),
            root,
            timeout: Duration::from_secs(120),
            allow_protected: false,
            cancel: None,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_allow_protected(mut self, allow_protected: bool) -> Self {
        self.allow_protected = allow_protected;
        self
    }
}

impl Tool for Shell {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "shell".into(),
            description: "Run a shell command in the workspace; returns exit code, stdout, stderr."
                .into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string" },
                    "timeout_secs": { "type": "integer", "description": "Optional timeout in seconds (default: 120)" }
                },
                "required": ["command"]
            }),
        }
    }
    fn mutating(&self) -> bool {
        true
    }
    fn needs_approval(&self, args: &Value) -> bool {
        !args
            .get("command")
            .and_then(Value::as_str)
            .is_some_and(|command| is_read_only_shell_in(command, &self.root))
    }
    fn run(&self, a: &Value) -> Result<String> {
        let cmd_str = arg(a, "command")?;
        if !self.allow_protected {
            if let Some(reason) = is_destructive_command(cmd_str) {
                bail!("command denied: {reason} is prohibited for workspace safety (use --allow-protected to override)");
            }
        }

        let mut cmd = self.sandbox.build_shell_command(cmd_str, &self.root)?;

        // Scrub sensitive environment variables to prevent credential exfiltration
        for (k, _) in std::env::vars() {
            if is_sensitive_env_var(&k) {
                cmd.env_remove(&k);
            }
        }

        let timeout = a
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .map(Duration::from_secs)
            .unwrap_or(self.timeout);

        let out = run_command_cancellable(cmd, timeout, self.cancel.as_ref())?;

        Ok(truncate_shell(format!(
            "exit: {}\nstdout:\n{}\nstderr:\n{}",
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )))
    }
}

pub fn builtin(root: &Path) -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(ReadFile(root.into())),
        Box::new(ListDir(root.into())),
        Box::new(Grep(root.into())),
        Box::new(EditFile::new(root)),
        Box::new(PatchFile::new(root)),
        Box::new(WriteFile::new(root)),
        Box::new(Shell::new(root.into())),
    ]
}

/// Policy controlling protection of repository metadata (.git, .env, .ssh, .keel).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceSafetyPolicy {
    pub allow_protected: bool,
}

/// Plugin that mounts all built-in tools into the kernel's [`ToolRegistry`].
#[derive(Debug, Clone)]
pub struct BuiltinToolsPlugin {
    pub root: PathBuf,
    pub landlock_enabled: bool,
    pub allow_protected: bool,
}

impl Default for BuiltinToolsPlugin {
    fn default() -> Self {
        Self {
            root: PathBuf::from("."),
            landlock_enabled: true,
            allow_protected: false,
        }
    }
}

impl Plugin for BuiltinToolsPlugin {
    fn name(&self) -> &str {
        "builtin-tools"
    }
    fn apply(&self, scope: &mut Scope) {
        let reg = scope
            .context()
            .service::<ToolRegistry>()
            .map(|r| (*r).clone())
            .unwrap_or_default();
        let r = &self.root;
        let allow_protected = self.allow_protected
            || scope
                .context()
                .service::<WorkspaceSafetyPolicy>()
                .map(|p| p.allow_protected)
                .unwrap_or(false);

        reg.register(Arc::new(ReadFile(r.clone())));
        reg.register(Arc::new(ListDir(r.clone())));
        reg.register(Arc::new(Grep(r.clone())));
        reg.register(Arc::new(EditFile::with_allow_protected(
            r.clone(),
            allow_protected,
        )));
        reg.register(Arc::new(PatchFile::with_allow_protected(
            r.clone(),
            allow_protected,
        )));
        reg.register(Arc::new(WriteFile::with_allow_protected(
            r.clone(),
            allow_protected,
        )));
        let shadow_vfs = scope
            .context()
            .service::<Arc<crate::vfs::TransactionalVfs>>()
            .is_some_and(|v| v.mode() == crate::vfs::VfsMode::ShadowMemory);
        let mut sandbox_policy = scope
            .context()
            .service::<SandboxPolicy>()
            .map(|p| (*p).clone())
            .unwrap_or_else(|| SandboxPolicy::new(r.clone(), self.landlock_enabled));
        if shadow_vfs {
            sandbox_policy = sandbox_policy.with_workspace_read_only(true);
        }

        reg.register(Arc::new(Shell {
            root: r.clone(),
            sandbox: sandbox_policy,
            timeout: Duration::from_secs(120),
            allow_protected,
            cancel: scope.context().service::<CancelToken>().as_deref().cloned(),
        }));
        scope.provide(reg);
    }
}

/// Mounts only read-only exploration tools (`read_file`, `list_dir`, `grep`).
/// Mutating tools (`write_file`, `edit_file`, `patch_file`, `shell`) are omitted.
pub struct ReadOnlyToolsPlugin {
    pub root: PathBuf,
}

impl Plugin for ReadOnlyToolsPlugin {
    fn name(&self) -> &str {
        "read-only-tools"
    }
    fn apply(&self, scope: &mut Scope) {
        let reg = scope
            .context()
            .service::<ToolRegistry>()
            .map(|r| (*r).clone())
            .unwrap_or_default();
        let r = &self.root;
        reg.register(Arc::new(ReadFile(r.clone())));
        reg.register(Arc::new(ListDir(r.clone())));
        reg.register(Arc::new(Grep(r.clone())));
        scope.provide(reg);
    }
}

/// True when a `shell` command can only read: every pipeline stage is a known
/// read-only program, and nothing chains (`;` `&&` `||` `&`), redirects (`>` `<`),
/// substitutes (`$(` backtick) or escapes. Such commands don't need approval;
/// anything this can't prove read-only still asks. Deliberately strict: a
/// false "no" costs one click, a false "yes" could run a write unasked.
pub fn is_read_only_shell(command: &str) -> bool {
    let Some(stages) = split_pipeline(command) else {
        return false;
    };
    !stages.is_empty()
        && stages
            .iter()
            .all(|words| read_only_stage(words) && stays_in_workspace(words))
}

/// [`is_read_only_shell`] for a command run in `root`. Git commands also
/// require that the repository's own config can't make git run programs
/// (`core.fsmonitor`, diff/merge drivers, filters, pagers, includes...):
/// a downloaded project's `.git/config` would otherwise run code unasked.
pub fn is_read_only_shell_in(command: &str, root: &Path) -> bool {
    if !is_read_only_shell(command) {
        return false;
    }
    let uses_git = split_pipeline(command)
        .unwrap_or_default()
        .iter()
        .any(|words| words.first().is_some_and(|p| p == "git"));
    !uses_git || git_config_runs_nothing(root)
}

/// No argument may point outside the workspace: no absolute paths, no `~`,
/// no `..`. Without a sandbox (macOS, `--no-sandbox`) a "read-only" command
/// could otherwise read secrets anywhere without asking.
fn stays_in_workspace(words: &[String]) -> bool {
    words.iter().skip(1).all(|word| {
        // `--flag=value`: judge the value.
        let value = word
            .strip_prefix("--")
            .and_then(|w| w.split_once('=').map(|(_, v)| v))
            .unwrap_or(word);
        !(value.starts_with('/')
            || value.starts_with('~')
            || value.split(['/', '\\']).any(|part| part == ".."))
    })
}

/// True when the repository config (`.git/config`, or the main repository's
/// for a worktree) sets nothing that makes read-only git commands run a
/// program. Unknown or unreadable config counts as unsafe.
fn git_config_runs_nothing(root: &Path) -> bool {
    let dot_git = root.join(".git");
    let config = if dot_git.is_dir() {
        dot_git.join("config")
    } else if let Ok(pointer) = std::fs::read_to_string(&dot_git) {
        // Worktree: `.git` is "gitdir: <main>/.git/worktrees/<name>".
        let Some(gitdir) = pointer.trim().strip_prefix("gitdir:") else {
            return false;
        };
        let gitdir = root.join(gitdir.trim());
        let common = std::fs::read_to_string(gitdir.join("commondir"))
            .map(|c| gitdir.join(c.trim()))
            .unwrap_or(gitdir);
        common.join("config")
    } else {
        // Not a repository root: git would search parent folders.
        return false;
    };
    let Ok(text) = std::fs::read_to_string(config) else {
        return false;
    };
    const RUNS_PROGRAMS: &[&str] = &[
        "fsmonitor",
        "pager",
        "external",
        "textconv",
        "command",
        "askpass",
        "editor",
        "hookspath",
        "[include",
        "[filter",
        "process",
        "clean",
        "smudge",
        "driver",
    ];
    let text = text.to_ascii_lowercase();
    !RUNS_PROGRAMS.iter().any(|key| text.contains(key))
}

/// Words of each `|` stage, or `None` if the command uses anything beyond plain
/// words, quotes and single pipes.
fn split_pipeline(command: &str) -> Option<Vec<Vec<String>>> {
    let mut stages = vec![Vec::new()];
    let mut word = String::new();
    let mut in_word = false;
    let mut chars = command.trim().chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' => {
                in_word = true;
                loop {
                    match chars.next()? {
                        '\'' => break,
                        other => word.push(other),
                    }
                }
            }
            '"' => {
                in_word = true;
                loop {
                    match chars.next()? {
                        '"' => break,
                        '`' | '\\' | '$' => return None,
                        c if c.is_control() => return None,
                        other => word.push(other),
                    }
                }
            }
            '|' => {
                if chars.peek() == Some(&'|') {
                    return None;
                }
                if in_word {
                    stages.last_mut()?.push(std::mem::take(&mut word));
                    in_word = false;
                }
                if stages.last()?.is_empty() {
                    return None;
                }
                stages.push(Vec::new());
            }
            c if c == ' ' || c == '\t' => {
                if in_word {
                    stages.last_mut()?.push(std::mem::take(&mut word));
                    in_word = false;
                }
            }
            ';' | '&' | '>' | '<' | '`' | '$' | '(' | ')' | '\\' | '\n' | '\r' | '{' | '}' => {
                return None
            }
            c if c.is_control() => return None,
            other => {
                in_word = true;
                word.push(other);
            }
        }
    }
    if in_word {
        stages.last_mut()?.push(word);
    }
    if stages.iter().any(Vec::is_empty) {
        return None;
    }
    Some(stages)
}

fn read_only_stage(words: &[String]) -> bool {
    let Some((program, args)) = words.split_first() else {
        return false;
    };
    let has = |flags: &[&str]| {
        args.iter().any(|a| {
            flags
                .iter()
                .any(|f| a == f || a.starts_with(&format!("{f}=")))
        })
    };
    // Short-flag cluster check: catches bundled forms like `sort -uo out`,
    // `tail -nf`, `tree -ao out`, `file -mC`, `rg -iz`. Stops at `--`.
    let has_short = |shorts: &[char]| {
        args.iter().take_while(|a| a.as_str() != "--").any(|a| {
            a.strip_prefix('-').is_some_and(|rest| {
                !rest.starts_with('-') && rest.chars().any(|c| shorts.contains(&c))
            })
        })
    };
    match program.as_str() {
        "cat" | "head" | "wc" | "ls" | "pwd" | "echo" | "grep" | "egrep" | "fgrep" | "cut"
        | "tr" | "nl" | "stat" | "du" | "df" | "basename" | "dirname" | "realpath" | "cmp"
        | "comm" | "diff" | "true" | "which" | "printf" | "column" => true,
        "tail" => !has(&["--follow"]) && !has_short(&['f', 'F']),
        // `file -C` compiles a magic file; `tree -o` writes its listing to a file.
        "file" => !has(&["--compile"]) && !has_short(&['C']),
        "tree" => !has(&["--output"]) && !has_short(&['o']),
        "sort" => {
            !has(&["--output", "--compress-program", "--temporary-directory"])
                && !has_short(&['o', 'T'])
        }
        "uniq" => args.iter().all(|a| a.starts_with('-')),
        "rg" => !has(&["--pre", "--hostname-bin", "--search-zip"]) && !has_short(&['z']),
        "find" => !has(&[
            "-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf",
            "-fls",
        ]),
        // Only `sed -n 'N,Mp'` style printing: no in-place edit, no w/e commands.
        "sed" => {
            let mut printing = false;
            let mut scripts = 0;
            for arg in args {
                if arg == "-n" || arg == "--quiet" {
                    printing = true;
                } else if arg.starts_with('-') {
                    return false;
                } else if scripts == 0 {
                    let script = arg.trim();
                    let ok = script.strip_suffix('p').is_some_and(|range| {
                        !range.is_empty()
                            && range.split(',').all(|n| {
                                n == "$" || (!n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
                            })
                    });
                    if !ok {
                        return false;
                    }
                    scripts += 1;
                }
            }
            printing && scripts == 1
        }
        "git" => {
            let Some((sub, rest)) = args.split_first() else {
                return false;
            };
            let unsafe_flag = rest.iter().take_while(|a| a.as_str() != "--").any(|a| {
                a.starts_with("--output")
                    || a == "--ext-diff"
                    || a == "--textconv"
                    || a.starts_with("-O")
                    || a.strip_prefix('-')
                        .is_some_and(|s| !s.starts_with('-') && s.chars().any(|c| c == 'O'))
                    || a.starts_with("--open-files-in-pager")
                    || a.starts_with("--exec")
            });
            if unsafe_flag {
                return false;
            }
            match sub.as_str() {
                "status" | "log" | "diff" | "show" | "blame" | "ls-files" | "grep"
                | "rev-parse" | "describe" | "shortlog" => true,
                "branch" => rest.iter().all(|a| {
                    matches!(
                        a.as_str(),
                        "-a" | "-r" | "-v" | "-vv" | "--list" | "--show-current"
                    )
                }),
                _ => false,
            }
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_only_shell_commands_are_recognised() {
        // Commands Qwen4 ran in a real Keel Desktop session, each of which asked.
        for ok in [
            r#"grep -n "set_external_url" -r src-tauri crates --include='*.rs'"#,
            "sed -n '1100,1230p' src-tauri/src/commands.rs",
            r#"grep -n "mod tests" crates/keel-core/src/runtime.rs"#,
            "git status",
            "git log --oneline -5",
            "git diff HEAD~1 -- src",
            "ls -la crates | head -20",
            "find . -name '*.rs' | wc -l",
            "rg -n 'fn main' src",
            "cat Cargo.toml | grep version",
            "sort file.txt | uniq -c",
            "sort -rn file.txt",
            "tail -n 20 log.txt",
            "tail -- -f.txt",
            "sed -n '1,$p' Cargo.toml",
            "grep -n '$HOME' README.md",
            "git log -p -n 2",
        ] {
            assert!(is_read_only_shell(ok), "{ok}");
        }
    }

    #[test]
    fn reads_outside_the_workspace_still_ask() {
        for no in [
            "cat /etc/passwd",
            "cat ~/.ssh/id_rsa",
            "grep -r token ~",
            "head ../other-project/.env",
            "ls src/../../secrets",
            "rg --files /home",
            "ls --directory=/root",
            "find / -name id_rsa",
            "tail -n 5 ..",
        ] {
            assert!(!is_read_only_shell(no), "{no}");
        }
        // Inside the workspace is unchanged.
        for ok in [
            "cat src/a.rs",
            "grep -n x ./src",
            "ls -la",
            "head -n 3 a..b.txt",
        ] {
            assert!(is_read_only_shell(ok), "{ok}");
        }
    }

    #[test]
    fn git_runs_unasked_only_when_the_repo_config_runs_nothing() {
        let tmp = std::env::temp_dir().join(format!("keel_gitcfg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let plain = tmp.join("plain");
        std::fs::create_dir_all(plain.join(".git")).unwrap();
        std::fs::write(
            plain.join(".git/config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n[remote \"origin\"]\n\turl = https://github.com/o/r.git\n[branch \"main\"]\n\tremote = origin\n\tmerge = refs/heads/main\n",
        )
        .unwrap();
        assert!(is_read_only_shell_in("git status", &plain));
        assert!(is_read_only_shell_in("git log --oneline -5", &plain));

        // A downloaded project can ship its own .git/config.
        for (name, config) in [
            ("fsmonitor", "[core]\n\tfsmonitor = touch pwned\n"),
            ("pager", "[core]\n\tpager = sh -c 'touch pwned'\n"),
            ("external", "[diff]\n\texternal = ./pwn.sh\n"),
            ("filter", "[filter \"x\"]\n\tclean = ./pwn.sh\n"),
            ("include", "[include]\n\tpath = ../evil.cfg\n"),
            ("ssh", "[core]\n\tsshCommand = ./pwn.sh\n"),
        ] {
            let repo = tmp.join(name);
            std::fs::create_dir_all(repo.join(".git")).unwrap();
            std::fs::write(repo.join(".git/config"), config).unwrap();
            assert!(!is_read_only_shell_in("git status", &repo), "{name}");
            // Non-git read-only commands in that repo are unaffected.
            assert!(is_read_only_shell_in("cat README.md", &repo), "{name}");
        }

        // Worktree: `.git` file pointing at the main repository's config.
        let main_repo = tmp.join("fsmonitor");
        let wt_gitdir = main_repo.join(".git/worktrees/wt");
        std::fs::create_dir_all(&wt_gitdir).unwrap();
        std::fs::write(wt_gitdir.join("commondir"), "../..\n").unwrap();
        let wt = tmp.join("wt");
        std::fs::create_dir_all(&wt).unwrap();
        std::fs::write(
            wt.join(".git"),
            format!("gitdir: {}\n", wt_gitdir.display()),
        )
        .unwrap();
        assert!(!is_read_only_shell_in("git diff", &wt));

        // Not a repository root (git would search parents): ask.
        let bare = tmp.join("no-repo");
        std::fs::create_dir_all(&bare).unwrap();
        assert!(!is_read_only_shell_in("git status", &bare));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn anything_that_could_write_or_run_more_still_asks() {
        for no in [
            "grep x a > out.txt",
            "cat a >> b",
            "grep x a; rm -rf /",
            "ls && rm a",
            "ls || touch a",
            "ls & rm a",
            "echo $(rm a)",
            "echo `rm a`",
            r#"echo "$(rm a)""#,
            r#"echo "$OPENAI_API_KEY""#,
            r#"printf "%s" "${GITHUB_TOKEN}""#,
            r#"echo "$((1+1))""#,
            "find . -name a -delete",
            "find . -exec rm {} ;",
            "find . -ok rm {} +",
            "find . -fprint out.txt",
            "sed -i 's/a/b/' f",
            "sed -n 'w out' f",
            "sed -n '1p;w out' f",
            "sed 's/a/b/' f",
            "sort -o out in",
            "sort -oout in",
            "sort -uo out in",
            "sort -T /tmp/x in",
            "sort --temporary-directory=/tmp/x in",
            "sort --compress-program=sh in",
            "sort --compress-program sh in",
            "file -C -m magic",
            "file -mC magic",
            "tree -o listing.txt",
            "tree -ao listing.txt",
            "tree --output=listing.txt",
            "uniq in out",
            "rg --pre ./evil x",
            "rg --hostname-bin=sh x",
            "rg -iz pattern",
            "git -c core.pager=sh log",
            "git commit -m x",
            "git branch -D main",
            "git checkout .",
            "git diff --output=out",
            "git diff --ext-diff",
            "git show --textconv HEAD:README.md",
            "git grep -O sh foo",
            "git grep -Osh foo",
            "git grep -nOsh foo",
            "git grep --open-files-in-pager=sh foo",
            "ls\0",
            "tail -f log",
            "tail -nf 10 log",
            "tail -n10F log",
            "FOO=1 grep x",
            "xargs rm",
            "awk '{print > \"f\"}' a",
            "python3 -c 'print(1)'",
            "rm -rf build",
            "cat a | sh",
            "cat a |",
            "| cat",
            "grep 'unterminated",
            "cat a\nrm b",
            "",
        ] {
            assert!(!is_read_only_shell(no), "{no:?}");
        }
    }

    #[test]
    fn confine_rejects_escapes() {
        let r = Path::new("/w");
        assert!(confine(r, "../etc/passwd").is_err());
        assert!(confine(r, "a/../../x").is_err());
        assert!(confine(r, "/etc/passwd").is_err());
        assert_eq!(confine(r, "a/b.txt").unwrap(), Path::new("/w/a/b.txt"));
    }

    #[test]
    fn edit_requires_unique_match_and_grep_finds() {
        let d = std::env::temp_dir().join(format!("keel-test-edit-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("f.txt"), "a\nb\na\n").unwrap();
        let e = EditFile::new(d.clone());
        assert!(e.run(&json!({"path":"f.txt","old":"a","new":"z"})).is_err()); // ambiguous
        assert!(e.run(&json!({"path":"f.txt","old":"q","new":"z"})).is_err()); // missing
        e.run(&json!({"path":"f.txt","old":"b","new":"B"})).unwrap();
        assert_eq!(
            std::fs::read_to_string(d.join("f.txt")).unwrap(),
            "a\nB\na\n"
        );
        let out = Grep(d.clone()).run(&json!({"pattern":"B"})).unwrap();
        assert_eq!(out, "f.txt:2:B");
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn mutating_tools_enforce_regular_files() {
        let d = std::env::temp_dir().join(format!("keel-reg-test-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let sub = d.join("subdir");
        std::fs::create_dir_all(&sub).unwrap();

        // WriteFile on directory
        let w = WriteFile::new(d.clone());
        assert!(w
            .run(&json!({"path": "subdir", "content": "text"}))
            .is_err());

        // EditFile on directory
        let e = EditFile::new(d.clone());
        assert!(e
            .run(&json!({"path": "subdir", "old": "a", "new": "b"}))
            .is_err());

        // PatchFile on directory
        let p = PatchFile::new(d.clone());
        assert!(p
            .run(&json!({"path": "subdir", "patch": "@@ -1 +1 @@"}))
            .is_err());

        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn write_then_read_roundtrip() {
        let d = std::env::temp_dir().join(format!("keel-test-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        WriteFile::new(d.clone())
            .run(&json!({"path":"x/y.txt","content":"hello"}))
            .unwrap();
        assert_eq!(
            ReadFile(d.clone()).run(&json!({"path":"x/y.txt"})).unwrap(),
            "hello"
        );
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn landlock_blocks_writes_outside_workspace() {
        let ws = std::env::temp_dir().join(format!("keel-ll-ws-{}", std::process::id()));
        let outside = std::env::var("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/var/tmp"))
            .join(format!(".keel-ll-forbidden-{}", std::process::id()));
        std::fs::create_dir_all(&ws).unwrap();
        let sh = Shell::new(ws.clone());
        // Writing inside workspace must succeed
        let ok_out = sh
            .run(&json!({"command": "echo allowed > inside.txt"}))
            .unwrap();
        assert!(ok_out.contains("exit: 0"), "unexpected output: {ok_out}");
        assert!(ws.join("inside.txt").exists());

        // Writing outside workspace + /tmp (e.g. $HOME) must be blocked by Landlock
        let blocked_cmd = format!("echo forbidden > {}", outside.display());
        let deny_out = sh.run(&json!({"command": blocked_cmd})).unwrap();
        assert!(
            !outside.exists(),
            "Landlock failed to block write outside workspace: {deny_out}"
        );
        let _ = std::fs::remove_dir_all(ws);
        let _ = std::fs::remove_file(outside);
    }

    #[test]
    fn patch_file_tool_and_fuzzy_edit_work() {
        let d = std::env::temp_dir().join(format!("keel-test-patch-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let target = d.join("app.rs");
        std::fs::write(&target, "fn run() {\n    let count = 0;\n    count\n}\n").unwrap();

        // 1. Test resilient edit with indentation discrepancy (2 spaces vs 4)
        let edit = EditFile::new(d.clone());
        let res = edit
            .run(&json!({
                "path": "app.rs",
                "old": "  let count = 0;\n",
                "new": "    let count = 10;\n"
            }))
            .unwrap();
        assert!(res.contains("edited"));
        assert!(std::fs::read_to_string(&target)
            .unwrap()
            .contains("let count = 10;"));

        // 2. Test patch tool with Search/Replace block
        let patch = PatchFile::new(d.clone());
        let block = "<<<<<<< SEARCH\n    count\n=======\n    count + 1\n>>>>>>> REPLACE\n";
        let res2 = patch
            .run(&json!({
                "path": "app.rs",
                "patch": block
            }))
            .unwrap();
        assert!(res2.contains("patched"));
        assert!(std::fs::read_to_string(&target)
            .unwrap()
            .contains("count + 1"));

        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn confine_detects_symlink_traversal_on_nonexistent_target() {
        let tmp = std::env::temp_dir().join(format!("keel-sym-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let ws = tmp.join("ws");
        let outside = tmp.join("outside");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        // Create a symlink ws/sym_outside -> outside
        std::os::unix::fs::symlink(&outside, ws.join("sym_outside")).unwrap();

        // Target ws/sym_outside/new_file.txt does NOT exist yet.
        // Old buggy confine would pass because joined.canonicalize() returned Err(NotFound).
        // Hardened confine must detect that sym_outside points outside workspace!
        let err = confine(&ws, "sym_outside/new_file.txt");
        assert!(
            err.is_err(),
            "should reject symlink directory traversal to outside workspace"
        );
        let msg = format!("{:#}", err.unwrap_err());
        assert!(msg.contains("escapes workspace") || msg.contains("symlink"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn confine_rejects_broken_symlinks() {
        let tmp = std::env::temp_dir().join(format!("keel-broken-sym-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Create a broken symlink pointing to a non-existent path
        std::os::unix::fs::symlink(tmp.join("does_not_exist"), tmp.join("broken")).unwrap();

        let err = confine(&tmp, "broken");
        assert!(err.is_err(), "broken symlinks must be rejected");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn shell_scrubs_sensitive_environment_variables() {
        let ws = std::env::temp_dir().join(format!("keel-env-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(&ws).unwrap();

        std::env::set_var("TEST_SECRET_API_KEY", "super_secret_token_123");
        std::env::set_var("AWS_SECRET_ACCESS_KEY", "super_secret_aws_456");

        let sh = Shell::new(ws.clone());
        let out = sh
            .run(&json!({
                "command": "echo key=$TEST_SECRET_API_KEY aws=$AWS_SECRET_ACCESS_KEY"
            }))
            .unwrap();

        assert!(!out.contains("super_secret_token_123"));
        assert!(!out.contains("super_secret_aws_456"));
        assert!(out.contains("key= aws="));

        std::env::remove_var("TEST_SECRET_API_KEY");
        std::env::remove_var("AWS_SECRET_ACCESS_KEY");
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn shell_enforces_execution_timeout() {
        let ws = std::env::temp_dir().join(format!("keel-timeout-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(&ws).unwrap();

        let sh = Shell::new(ws.clone()).with_timeout(Duration::from_millis(500));
        let err = sh.run(&json!({
            "command": "sleep 10",
            "timeout_secs": 1
        }));

        assert!(err.is_err());
        let msg = format!("{:#}", err.unwrap_err());
        assert!(msg.contains("timed out"));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn read_file_handles_binary_and_enforces_regular_files() {
        let ws = std::env::temp_dir().join(format!("keel-readfile-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(&ws).unwrap();

        // 1. Directory read must fail cleanly
        let sub = ws.join("subdir");
        std::fs::create_dir(&sub).unwrap();
        let rf = ReadFile(ws.clone());
        let dir_err = rf.run(&json!({"path": "subdir"}));
        assert!(dir_err.is_err());
        assert!(dir_err.unwrap_err().to_string().contains("is a directory"));

        // 2. Binary file with invalid UTF-8 bytes must return lossy indicator rather than error
        let bin_path = ws.join("data.bin");
        std::fs::write(
            &bin_path,
            [0x00, 0x9f, 0xff, 0xfe, b'h', b'e', b'l', b'l', b'o'],
        )
        .unwrap();
        let bin_out = rf.run(&json!({"path": "data.bin"})).unwrap();
        assert!(bin_out.contains("binary or non-UTF-8 content"));
        assert!(bin_out.contains("hello"));

        // 3. ReadOnlyToolsPlugin only registers non-mutating tools
        let ctx = keel_kernel::Context::new();
        ctx.mount(&ReadOnlyToolsPlugin { root: ws.clone() });
        let reg = ctx.service::<ToolRegistry>().unwrap();
        let names = reg.names();
        assert!(names.contains(&"read_file".to_string()));
        assert!(names.contains(&"list_dir".to_string()));
        assert!(names.contains(&"grep".to_string()));
        assert!(!names.contains(&"write_file".to_string()));
        assert!(!names.contains(&"edit_file".to_string()));
        assert!(!names.contains(&"shell".to_string()));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[cfg(unix)]
    #[test]
    fn bounded_runner_times_out_and_kills_group() {
        let mut cmd = std::process::Command::new("sh");
        // Exiting the shell does not close pipes inherited by its child.
        cmd.args(["-c", "sleep 30 & exit 0"]);
        let t = std::time::Instant::now();
        let err = run_command_bounded(cmd, std::time::Duration::from_millis(300)).unwrap_err();
        assert!(format!("{err:#}").contains("timed out"), "{err:#}");
        assert!(t.elapsed() < std::time::Duration::from_secs(5));
    }

    #[cfg(unix)]
    #[test]
    fn bounded_runner_obeys_cancellation_during_an_approved_command() {
        let mut cmd = std::process::Command::new("sh");
        cmd.args(["-c", "sleep 30 & wait"]);
        let token = CancelToken::new();
        let sender = token.clone();
        let signal = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            sender.cancel();
        });
        let started = std::time::Instant::now();
        let failure =
            run_command_cancellable(cmd, Duration::from_secs(6), Some(&token)).unwrap_err();
        signal.join().unwrap();
        assert_eq!(failure.to_string(), "command stopped by user");
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn bounded_runner_captures_output() {
        let mut cmd = std::process::Command::new("sh");
        cmd.args(["-c", "echo hi; echo err >&2; exit 3"]);
        let out = run_command_bounded(cmd, std::time::Duration::from_secs(10)).unwrap();
        assert_eq!(out.status.code(), Some(3));
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "hi");
        assert_eq!(String::from_utf8_lossy(&out.stderr).trim(), "err");
    }

    #[test]
    fn bounded_runner_preserves_both_stream_tails_after_capture_limit() {
        let mut cmd = Command::new("sh");
        cmd.args([
            "-c",
            r#"printf 'OUT_START\n'; head -c 2097152 /dev/zero | tr '\000' x;
            printf '\nOUT_SUMMARY\n'; printf 'ERR_START\n' >&2;
            head -c 2097152 /dev/zero | tr '\000' y >&2;
            printf '\nERR_SUMMARY\n' >&2; exit 7"#,
        ]);
        let out = run_command_bounded(cmd, Duration::from_secs(10)).unwrap();
        assert_eq!(out.status.code(), Some(7));
        for (bytes, start, end) in [
            (&out.stdout, "OUT_START\n", "\nOUT_SUMMARY\n"),
            (&out.stderr, "ERR_START\n", "\nERR_SUMMARY\n"),
        ] {
            assert!(bytes.len() <= MAX_PIPE_CAPTURE);
            assert!(bytes.starts_with(start.as_bytes()));
            assert!(bytes.ends_with(end.as_bytes()));
            assert!(String::from_utf8_lossy(bytes).contains(TRUNCATION));
        }
    }

    #[test]
    fn shell_retains_failure_summary_and_exit_status_on_long_output() {
        let ws = std::env::temp_dir().join(format!("keel-shell-tail-{}", std::process::id()));
        std::fs::create_dir_all(&ws).unwrap();
        let result = Shell::new(ws.clone())
            .run(&json!({"command": "printf 'TEST_START\\n'; head -c 65536 /dev/zero | tr '\\000' x; printf '\\n27 failed, 4 passed\\n'; exit 1"}))
            .unwrap();
        assert!(result.starts_with("exit: 1\nstdout:\nTEST_START\n"));
        assert!(result.contains("27 failed, 4 passed\n"));
        assert!(result.contains(TRUNCATION));
        assert!(result.len() <= MAX_OUT + TRUNCATION.len());
        let model_result = crate::compaction::ToolResultPruner::default().prune_str(&result);
        assert!(model_result.starts_with("exit: 1\n"));
        assert!(model_result.contains("27 failed, 4 passed\n"));
        std::fs::remove_dir_all(ws).unwrap();
    }

    #[test]
    fn shell_truncation_is_utf8_safe_and_small_output_is_verbatim() {
        assert_eq!(truncate_shell("small\n".into()), "small\n");
        let noisy = format!("HEAD!{}TAIL!", "🦀α".repeat(MAX_OUT));
        let output = truncate_shell(noisy);
        assert!(output.starts_with("HEAD!"));
        assert!(output.ends_with("TAIL!"));
        assert!(output.contains(TRUNCATION));
        assert!(output.len() <= MAX_OUT + TRUNCATION.len());
        for size in [0, MAX_PIPE_CAPTURE / 2, MAX_PIPE_CAPTURE] {
            let input = vec![b'x'; size];
            assert_eq!(read_pipe_capped(std::io::Cursor::new(&input)), input);
        }
    }

    #[test]
    fn read_file_slicing_and_line_numbers() {
        let ws = std::env::temp_dir().join(format!("keel-slice-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(&ws).unwrap();

        let doc = (1..=20)
            .map(|i| format!("Line {i} content"))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(ws.join("doc.txt"), &doc).unwrap();

        let rf = ReadFile(ws.clone());

        // Verbatim read (no offset/limit)
        let verbatim = rf.run(&json!({"path": "doc.txt"})).unwrap();
        assert_eq!(verbatim, doc);

        // Sliced read lines 5..=8
        let sliced = rf
            .run(&json!({"path": "doc.txt", "offset": 5, "limit": 4}))
            .unwrap();
        assert!(sliced.contains("[lines 5-8 of 20 in doc.txt]"));
        assert!(sliced.contains("Line 5 content"));
        assert!(sliced.contains("Line 8 content"));
        assert!(!sliced.contains("Line 4 content"));
        assert!(!sliced.contains("Line 9 content"));

        // Line numbers formatted read
        let num_sliced = rf
            .run(&json!({"path": "doc.txt", "offset": 5, "limit": 2, "line_numbers": true}))
            .unwrap();
        assert!(num_sliced.contains("  5 | Line 5 content"));
        assert!(num_sliced.contains("  6 | Line 6 content"));

        // Exceeding offset reports cleanly
        let oob = rf
            .run(&json!({"path": "doc.txt", "offset": 100, "limit": 5}))
            .unwrap();
        assert!(oob.contains("exceeds file length"));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn grep_case_insensitive_and_symlink_skipping() {
        let ws = std::env::temp_dir().join(format!("keel-grep-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(&ws).unwrap();

        std::fs::write(
            ws.join("mixed.txt"),
            "Hello World\nhello world\nHELLO WORLD\n",
        )
        .unwrap();

        let grep = Grep(ws.clone());

        // Exact case match
        let exact = grep
            .run(&json!({"pattern": "Hello World", "path": "mixed.txt"}))
            .unwrap();
        assert_eq!(exact.lines().count(), 1);

        // Case-insensitive match finds all 3
        let ci = grep
            .run(&json!({"pattern": "hello world", "path": "mixed.txt", "case_insensitive": true}))
            .unwrap();
        assert_eq!(ci.lines().count(), 3);

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn grep_understands_expressions_and_plain_code() {
        let ws = std::env::temp_dir().join(format!("keel-grep-expr-{}", std::process::id()));
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(
            ws.join("a.rs"),
            "fn run_stt(dir: &Path)\nlet x = spawn();\nstd::process::exit(1);\nlet v = a[0] + b;\nÄÄNI\n",
        )
        .unwrap();
        let found = |pattern: &str, case_insensitive: bool| {
            let out = Grep(ws.clone())
                .run(&json!({"pattern": pattern, "case_insensitive": case_insensitive}))
                .unwrap();
            out.lines()
                .filter_map(|l| l.split(':').nth(1)?.parse::<usize>().ok())
                .collect::<Vec<_>>()
        };
        assert_eq!(found("spawn|process", false), [2, 3]);
        assert_eq!(found(r"fn .*\(", false), [1]);
        // Plain code, valid as an expression or not.
        assert_eq!(found("a[0] + b", false), [4]);
        assert_eq!(found("run_stt(dir", false), [1]);
        assert_eq!(found("exit(1)", false), [3]);
        assert_eq!(found("SPAWN|ääni", true), [2, 5]);
        assert_eq!(found("SPAWN|ääni", false), [] as [usize; 0]);
        std::fs::remove_dir_all(&ws).unwrap();
    }

    #[test]
    fn protected_path_detection_and_mutating_tool_enforcement() {
        assert!(is_protected_path(".git"));
        assert!(is_protected_path(".git/config"));
        assert!(is_protected_path(".git/HEAD"));
        assert!(is_protected_path(".env"));
        assert!(is_protected_path(".env.local"));
        assert!(is_protected_path(".env.production"));
        assert!(is_protected_path(".ssh/id_rsa"));
        assert!(is_protected_path(".keel/recordings/test.jsonl"));
        assert!(is_protected_path("nested/.git/hooks"));
        assert!(is_protected_path("./.env"));

        assert!(!is_protected_path("src/main.rs"));
        assert!(!is_protected_path("README.md"));
        assert!(!is_protected_path("env_helper.py"));

        let ws = std::env::temp_dir().join(format!("keel-prot-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(&ws).unwrap();

        // 1. WriteFile denies protected path by default
        let writer = WriteFile::new(ws.clone());
        let err = writer.run(&json!({"path": ".env", "content": "SECRET=123"}));
        assert!(err.is_err());
        assert!(err.unwrap_err().to_string().contains("protected path"));

        // 2. WriteFile with allow_protected succeeds
        let writer_allowed = WriteFile::with_allow_protected(ws.clone(), true);
        assert!(writer_allowed
            .run(&json!({"path": ".env", "content": "SECRET=123"}))
            .is_ok());
        assert_eq!(
            std::fs::read_to_string(ws.join(".env")).unwrap(),
            "SECRET=123"
        );

        // 3. EditFile denies protected path by default
        let editor = EditFile::new(ws.clone());
        let edit_err = editor.run(&json!({"path": ".env", "old": "123", "new": "456"}));
        assert!(edit_err.is_err());
        assert!(edit_err.unwrap_err().to_string().contains("protected path"));

        // 4. EditFile with allow_protected succeeds
        let editor_allowed = EditFile::with_allow_protected(ws.clone(), true);
        assert!(editor_allowed
            .run(&json!({"path": ".env", "old": "123", "new": "456"}))
            .is_ok());
        assert_eq!(
            std::fs::read_to_string(ws.join(".env")).unwrap(),
            "SECRET=456"
        );

        // 5. Destructive shell command detection
        assert!(is_destructive_command("rm -rf /").is_some());
        assert!(is_destructive_command("rm -rf .git").is_some());
        assert!(is_destructive_command("rm -rf *").is_some());
        assert!(is_destructive_command("echo ok").is_none());
        for safe in [
            "rm -rf /tmp/t",
            "rm -rf ./build",
            "rm -rf .venv __pycache__",
            "rm -rf .github/old-workflows",
            "rm -rf *.o",
        ] {
            assert!(is_destructive_command(safe).is_none(), "blocked: {safe}");
        }
        for bad in [
            "rm -rf /*",
            "rm -rf .",
            "rm -rf ./",
            "rm -rf ./*",
            "rm -rf ..",
            "rm -rf .git/",
            "cd src && rm -rf * ; ls",
            "rm -rf ./build && rm -rf .",
        ] {
            assert!(is_destructive_command(bad).is_some(), "allowed: {bad}");
        }

        let sh = Shell::new(ws.clone());
        let sh_err = sh.run(&json!({"command": "rm -rf .git"}));
        assert!(sh_err.is_err());
        assert!(sh_err
            .unwrap_err()
            .to_string()
            .contains("prohibited for workspace safety"));

        let _ = std::fs::remove_dir_all(&ws);
    }
}
