//! Linux Landlock sandbox plugin (`keel-agent::sandbox`).
//!
//! Enforces kernel-level filesystem confinement on spawned `shell` child processes
//! via `CommandExt::pre_exec` (between `fork()` and `execve()`), so even a compromised
//! or hallucinating command cannot overwrite files outside the workspace + `/tmp`.
//!
//! Features:
//! - Resilient developer toolchain discovery: auto-permits read-only execution of toolchains
//!   discovered in `$PATH`, `$CARGO_HOME`, `$RUSTUP_HOME`, `$GOPATH`, `$NODE_PATH`, etc., as well
//!   as standard user roots (`~/.cargo`, `~/.rustup`, `~/.local`, `~/.nvm`, `~/.pyenv`, etc.).
//! - Standard POSIX device nodes (`/dev/null`, `/dev/zero`, `/dev/urandom`, `/dev/tty`, etc.)
//!   for standard I/O redirection and piping.
//! - Configurable user overrides: `extra_read_paths` and `extra_write_paths` for custom dev trees.

use crate::Tool;
use anyhow::Result;
#[cfg(target_os = "linux")]
use landlock::{
    Access, AccessFs, PathBeneath, PathFd, Ruleset, RulesetAttr, RulesetCreatedAttr, RulesetStatus,
    ABI,
};
use std::collections::HashSet;
use std::env;
use std::path::{Path, PathBuf};

/// Identifies the OS-level shell confinement mechanism available on this platform.
pub fn platform_sandbox_kind() -> &'static str {
    if cfg!(target_os = "linux") {
        "landlock"
    } else if cfg!(target_os = "macos") {
        if Path::new("/usr/bin/sandbox-exec").is_file() {
            "seatbelt"
        } else {
            "none"
        }
    } else {
        "none"
    }
}

/// Default device nodes that should be accessible for standard I/O redirection.
pub const DEFAULT_DEVICE_NODES: &[&str] = &[
    "/dev/null",
    "/dev/zero",
    "/dev/urandom",
    "/dev/random",
    "/dev/tty",
    "/dev/stdin",
    "/dev/stdout",
    "/dev/stderr",
];

/// Common user-level toolchain root directories to inspect under `$HOME`.
pub const COMMON_TOOLCHAIN_ROOTS: &[&str] = &[
    ".cargo",
    ".rustup",
    ".local",
    ".nvm",
    ".pyenv",
    ".virtualenvs",
    ".bun",
    ".deno",
    ".go",
    ".node_modules",
];

/// Environment variable names whose values (colon-separated paths) should be
/// inspected for toolchain directories.
pub const TOOLCHAIN_ENV_VARS: &[&str] = &[
    "PATH",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "GOPATH",
    "NODE_PATH",
    "PYTHONPATH",
    "BUN_INSTALL",
    "DENO_INSTALL",
];

#[derive(Clone, Debug)]
pub struct SandboxPolicy {
    pub workspace: PathBuf,
    pub enabled: bool,
    pub workspace_read_only: bool,
    pub extra_read_paths: Vec<PathBuf>,
    pub extra_write_paths: Vec<PathBuf>,
    pub discover_toolchains: bool,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self {
            workspace: PathBuf::from("."),
            enabled: true,
            workspace_read_only: false,
            extra_read_paths: Vec::new(),
            extra_write_paths: Vec::new(),
            discover_toolchains: true,
        }
    }
}

impl SandboxPolicy {
    /// Creates a new `SandboxPolicy` with the given workspace and enabled flag.
    pub fn new(workspace: impl Into<PathBuf>, enabled: bool) -> Self {
        Self {
            workspace: workspace.into(),
            enabled,
            ..Default::default()
        }
    }

    /// Restricts the workspace to read-only (e.g. under `--shadow` VFS mode).
    pub fn with_workspace_read_only(mut self, read_only: bool) -> Self {
        self.workspace_read_only = read_only;
        self
    }

    /// Adds a path to the list of extra read-only paths.
    pub fn with_extra_read(mut self, path: impl Into<PathBuf>) -> Self {
        self.extra_read_paths.push(path.into());
        self
    }

    /// Adds a path to the list of extra read-write paths.
    pub fn with_extra_write(mut self, path: impl Into<PathBuf>) -> Self {
        self.extra_write_paths.push(path.into());
        self
    }

    /// Enables or disables automatic toolchain discovery.
    pub fn with_toolchains(mut self, enabled: bool) -> Self {
        self.discover_toolchains = enabled;
        self
    }

    /// Discovers toolchain directories from environment variables and common user-level roots.
    pub fn discover_toolchain_paths(&self) -> Vec<PathBuf> {
        if !self.discover_toolchains {
            return Vec::new();
        }

        let mut discovered = Vec::new();
        let mut seen = HashSet::new();

        // Inspect PATH and other env vars for toolchain directories.
        for var in TOOLCHAIN_ENV_VARS {
            if let Some(val) = env::var_os(var) {
                for part in env::split_paths(&val) {
                    if part.exists() && seen.insert(part.clone()) {
                        discovered.push(part);
                    }
                }
            }
        }

        // Inspect common user toolchain roots under $HOME.
        if let Some(home) = env::var_os("HOME") {
            let home_path = PathBuf::from(home);
            for root in COMMON_TOOLCHAIN_ROOTS {
                let candidate = home_path.join(root);
                if candidate.exists() && seen.insert(candidate.clone()) {
                    discovered.push(candidate);
                }
            }
        }

        discovered
    }

    /// Returns the combined set of read-only paths to grant access to.
    pub fn read_only_paths(&self) -> Vec<PathBuf> {
        let mut paths = Vec::new();

        // System directories that should be read-only.
        for dir in [
            "/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/proc", "/dev", "/var",
        ] {
            paths.push(PathBuf::from(dir));
        }

        // Discovered toolchain paths.
        paths.extend(self.discover_toolchain_paths());

        // User-configured extra read-only paths.
        paths.extend(self.extra_read_paths.clone());

        // A git worktree keeps its history in the main repository.
        paths.extend(worktree_common_dir(&self.workspace));

        if self.workspace_read_only {
            paths.push(self.workspace.clone());
        }

        // Deduplicate
        let mut seen = HashSet::new();
        paths.retain(|p| seen.insert(p.clone()));

        paths
    }

    /// Returns the combined set of read-write paths to grant access to.
    pub fn write_paths(&self) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        if !self.workspace_read_only {
            paths.push(self.workspace.clone());
        }
        paths.push(PathBuf::from("/tmp"));
        if let Ok(tmpdir) = env::var("TMPDIR") {
            let p = PathBuf::from(tmpdir);
            if p.exists() {
                paths.push(p);
            }
        }
        paths.extend(self.extra_write_paths.clone());

        // Deduplicate
        let mut seen = HashSet::new();
        paths.retain(|p| seen.insert(p.clone()));

        paths
    }

    /// Build a macOS Seatbelt (SBPL) profile that permits reads/execs while restricting
    /// file writes to `self.write_paths()` and standard character devices.
    pub fn seatbelt_profile(&self) -> String {
        let mut lines = vec![
            "(version 1)".to_string(),
            "(allow default)".to_string(),
            "(deny file-write*)".to_string(),
            "(allow file-write* (literal \"/dev/null\") (literal \"/dev/tty\") (literal \"/dev/zero\") (literal \"/dev/dtracehelper\"))".to_string(),
        ];
        let mut seen = HashSet::new();
        for path in self.write_paths() {
            let mut variants = vec![path.clone()];
            if let Ok(canon) = std::fs::canonicalize(&path) {
                if canon != path {
                    variants.push(canon);
                }
            }
            for variant in variants {
                let raw = variant.to_string_lossy().to_string();
                if seen.insert(raw.clone()) {
                    let escaped = raw.replace('\\', "\\\\").replace('"', "\\\"");
                    lines.push(format!("(allow file-write* (subpath \"{escaped}\"))"));
                }
            }
        }
        lines.join("\n")
    }

    /// Construct a shell command confined according to `self` on the current platform.
    /// Fails closed if `self.enabled` is true and no verified OS confinement exists.
    pub fn build_shell_command(&self, cmd_str: &str, root: &Path) -> Result<std::process::Command> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            // Build the whole ruleset here, in the parent. `pre_exec` runs in
            // the forked child of a multi-threaded process, where allocating
            // or taking any lock can deadlock forever (another thread may have
            // held the allocator lock at fork time). The child only makes the
            // two system calls inside `restrict_self`.
            let enabled = self.enabled;
            let mut prepared = self.prepared_ruleset()?;
            let mut cmd = std::process::Command::new("sh");
            cmd.arg("-c").arg(cmd_str).current_dir(root);
            if enabled {
                git_env_for_sandbox(&mut cmd);
            }
            unsafe {
                cmd.pre_exec(move || {
                    let Some(ruleset) = prepared.take() else {
                        // Fail closed: enabled but nothing to apply (e.g. a second spawn).
                        return if enabled {
                            Err(std::io::ErrorKind::PermissionDenied.into())
                        } else {
                            Ok(())
                        };
                    };
                    match ruleset.restrict_self() {
                        Ok(status) if !matches!(status.ruleset, RulesetStatus::NotEnforced) => {
                            Ok(())
                        }
                        // No allocation here: `From<ErrorKind>` builds the error in place.
                        _ => Err(std::io::ErrorKind::PermissionDenied.into()),
                    }
                });
            }
            Ok(cmd)
        }
        #[cfg(target_os = "macos")]
        {
            if !self.enabled {
                let mut cmd = std::process::Command::new("/bin/sh");
                cmd.arg("-c").arg(cmd_str).current_dir(root);
                return Ok(cmd);
            }
            let sandbox_exec = Path::new("/usr/bin/sandbox-exec");
            if !sandbox_exec.is_file() {
                anyhow::bail!(
                    "macOS sandbox-exec is unavailable; refusing unsandboxed shell command (use --no-sandbox only in an isolated environment)"
                );
            }
            let profile = self.seatbelt_profile();
            let mut cmd = std::process::Command::new(sandbox_exec);
            cmd.arg("-p")
                .arg(profile)
                .arg("--")
                .arg("/bin/sh")
                .arg("-c")
                .arg(cmd_str)
                .current_dir(root);
            Ok(cmd)
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            if self.enabled {
                anyhow::bail!(
                    "OS sandbox confinement is unavailable on this platform; refusing unsandboxed shell command"
                );
            }
            let mut cmd = std::process::Command::new("sh");
            cmd.arg("-c").arg(cmd_str).current_dir(root);
            Ok(cmd)
        }
    }

    /// Apply Landlock rules inside the child process before `exec`.
    /// Read/Execute is permitted across standard system paths (`/usr`, `/bin`, `/lib`, `/etc`, `/dev`, `/proc`),
    /// plus discovered toolchains and extra read paths.
    /// Read+Write is restricted strictly to `self.workspace`, `/tmp`, and configured extra write paths.
    #[cfg(target_os = "linux")]
    pub fn restrict_current_thread(&self) -> Result<()> {
        let Some(ruleset) = self.prepared_ruleset()? else {
            return Ok(());
        };
        let status = ruleset.restrict_self()?;
        if matches!(status.ruleset, RulesetStatus::NotEnforced) {
            anyhow::bail!("Landlock is not supported by the running kernel");
        }
        Ok(())
    }

    /// The complete Landlock ruleset for this policy, ready to apply (`None`
    /// when disabled). Allocates and opens files, so call it before `fork`.
    #[cfg(target_os = "linux")]
    fn prepared_ruleset(&self) -> Result<Option<landlock::RulesetCreated>> {
        if !self.enabled {
            return Ok(None);
        }
        let abi = ABI::V3;
        let read_only = AccessFs::Execute | AccessFs::ReadFile | AccessFs::ReadDir;
        let read_write = AccessFs::from_all(abi);

        let mut ruleset = Ruleset::default().handle_access(read_write)?.create()?;

        // Grant read-only access to system directories and discovered toolchains.
        for ro_path in self.read_only_paths() {
            if ro_path.exists() {
                if let Ok(fd) = PathFd::new(&ro_path) {
                    ruleset = ruleset.add_rule(PathBeneath::new(fd, read_only))?;
                }
            }
        }

        // `/dev` is read-only above, so `2>/dev/null` would fail with
        // "Permission denied". Device nodes are files, so they get file rights.
        // Only real character devices: `/dev/stdin` etc. can resolve to a pipe,
        // and Landlock rejects rules on pipes with EINVAL.
        let device = AccessFs::ReadFile | AccessFs::WriteFile;
        for node in DEFAULT_DEVICE_NODES {
            let is_char_device = std::fs::metadata(node)
                .map(|m| std::os::unix::fs::FileTypeExt::is_char_device(&m.file_type()))
                .unwrap_or(false);
            if !is_char_device {
                continue;
            }
            if let Ok(fd) = PathFd::new(node) {
                ruleset = ruleset.add_rule(PathBeneath::new(fd, device))?;
            }
        }

        // Grant read-write access to workspace, /tmp, and extra write paths.
        for rw_path in self.write_paths() {
            if rw_path.exists() {
                if let Ok(fd) = PathFd::new(&rw_path) {
                    ruleset = ruleset.add_rule(PathBeneath::new(fd, read_write))?;
                }
            }
        }

        Ok(Some(ruleset))
    }

    /// Non-Linux platforms must enforce confinement through `build_shell_command`.
    #[cfg(not(target_os = "linux"))]
    pub fn restrict_current_thread(&self) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        anyhow::bail!("In-process Landlock confinement is Linux-only; use build_shell_command")
    }
}

/// The main repository's git folder when `workspace` is a linked worktree;
/// without it every git command there fails with "not a git repository".
///
/// `.git` in a worktree is an ordinary file, so a downloaded project or the
/// agent itself could point it at any folder. It counts only when the main
/// repository, which the sandbox can't write, names this worktree back, and
/// never when it would open a folder around the workspace.
fn worktree_common_dir(workspace: &Path) -> Option<PathBuf> {
    let workspace = std::fs::canonicalize(workspace).ok()?;
    let dot_git = workspace.join(".git");
    let pointer = std::fs::read_to_string(&dot_git).ok()?;
    let gitdir = workspace.join(pointer.trim().strip_prefix("gitdir:")?.trim());
    let gitdir = std::fs::canonicalize(gitdir).ok()?;
    let worktrees = gitdir.parent()?;
    let common = worktrees.parent()?;
    let back = std::fs::read_to_string(gitdir.join("gitdir")).ok()?;
    let back = std::fs::canonicalize(gitdir.join(back.trim())).ok()?;
    let genuine = worktrees.file_name()? == "worktrees"
        && back == dot_git
        && !workspace.starts_with(common)
        && common.join("HEAD").is_file()
        && common.join("objects").is_dir();
    genuine.then(|| common.to_path_buf())
}

/// Inside the Landlock sandbox the home folder is unreadable, so git can't
/// read `~/.gitconfig` / `~/.config/git/config` and stops with exit 128 on
/// every command. Point git's global config at nothing instead of opening the
/// file to the sandbox (it can hold tokens in URL rewrites), and pass the
/// user's identity through the environment so commits still work.
#[cfg(target_os = "linux")]
fn git_env_for_sandbox(cmd: &mut std::process::Command) {
    use std::sync::OnceLock;
    if env::var_os("GIT_CONFIG_GLOBAL").is_none() {
        cmd.env("GIT_CONFIG_GLOBAL", "/dev/null");
    }
    static IDENTITY: OnceLock<(Option<String>, Option<String>)> = OnceLock::new();
    let (name, email) = IDENTITY.get_or_init(|| {
        (
            global_git_value("user.name"),
            global_git_value("user.email"),
        )
    });
    for (keys, value) in [
        (["GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"], name),
        (["GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"], email),
    ] {
        if let Some(value) = value {
            for key in keys {
                if env::var_os(key).is_none() {
                    cmd.env(key, value);
                }
            }
        }
    }
}

/// `git config --global <key>` read once, outside the sandbox.
#[cfg(target_os = "linux")]
fn global_git_value(key: &str) -> Option<String> {
    let out = std::process::Command::new("git")
        .args(["config", "--global", "--get", key])
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    let value = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (out.status.success() && !value.is_empty()).then_some(value)
}

/// Plugin that mounts [`SandboxPolicy`] into the kernel [`keel_kernel::Context`].
#[derive(Clone, Debug)]
pub struct LandlockPlugin {
    pub workspace: PathBuf,
    pub enabled: bool,
    pub extra_read_paths: Vec<PathBuf>,
    pub extra_write_paths: Vec<PathBuf>,
    pub discover_toolchains: bool,
}

impl Default for LandlockPlugin {
    fn default() -> Self {
        Self {
            workspace: PathBuf::from("."),
            enabled: true,
            extra_read_paths: Vec::new(),
            extra_write_paths: Vec::new(),
            discover_toolchains: true,
        }
    }
}

impl LandlockPlugin {
    pub fn new(workspace: impl Into<PathBuf>, enabled: bool) -> Self {
        Self {
            workspace: workspace.into(),
            enabled,
            ..Default::default()
        }
    }

    pub fn with_extra_read(mut self, path: impl Into<PathBuf>) -> Self {
        self.extra_read_paths.push(path.into());
        self
    }

    pub fn with_extra_write(mut self, path: impl Into<PathBuf>) -> Self {
        self.extra_write_paths.push(path.into());
        self
    }

    pub fn with_toolchains(mut self, enabled: bool) -> Self {
        self.discover_toolchains = enabled;
        self
    }
}

impl keel_kernel::Plugin for LandlockPlugin {
    fn name(&self) -> &str {
        "landlock-sandbox"
    }

    fn apply(&self, scope: &mut keel_kernel::Scope) {
        let shadow_vfs = scope
            .context()
            .service::<std::sync::Arc<crate::vfs::TransactionalVfs>>()
            .is_some_and(|v| v.mode() == crate::vfs::VfsMode::ShadowMemory);
        let mut policy = SandboxPolicy::new(self.workspace.clone(), self.enabled)
            .with_workspace_read_only(shadow_vfs)
            .with_toolchains(self.discover_toolchains);
        for r in &self.extra_read_paths {
            policy = policy.with_extra_read(r.clone());
        }
        for w in &self.extra_write_paths {
            policy = policy.with_extra_write(w.clone());
        }
        scope.provide(policy);
    }
}

/// Helper to register a list of tools into the [`ToolRegistry`] service on the kernel.
#[derive(Default, Clone)]
pub struct ToolRegistry {
    tools: std::sync::Arc<std::sync::Mutex<Vec<std::sync::Arc<dyn Tool>>>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&self, tool: std::sync::Arc<dyn Tool>) {
        self.tools.lock().unwrap().push(tool);
    }

    pub fn list(&self) -> Vec<std::sync::Arc<dyn Tool>> {
        self.tools.lock().unwrap().clone()
    }

    pub fn names(&self) -> Vec<String> {
        self.tools
            .lock()
            .unwrap()
            .iter()
            .map(|t| t.spec().name)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_policy_defaults() {
        let policy = SandboxPolicy::new("/tmp/workspace", true);
        assert_eq!(policy.workspace, PathBuf::from("/tmp/workspace"));
        assert!(policy.enabled);
        assert!(policy.discover_toolchains);
        assert!(policy.extra_read_paths.is_empty());
        assert!(policy.extra_write_paths.is_empty());
    }

    #[test]
    fn test_builder_api() {
        let tmp = env::temp_dir();
        let policy = SandboxPolicy::new(&tmp, true)
            .with_extra_read("/usr/local/bin")
            .with_extra_read("/opt/tools")
            .with_extra_write("/tmp/scratch")
            .with_toolchains(false);

        assert_eq!(
            policy.extra_read_paths,
            vec![PathBuf::from("/usr/local/bin"), PathBuf::from("/opt/tools")]
        );
        assert_eq!(
            policy.extra_write_paths,
            vec![PathBuf::from("/tmp/scratch")]
        );
        assert!(!policy.discover_toolchains);
    }

    #[test]
    fn test_discover_toolchain_paths_includes_path() {
        let policy = SandboxPolicy::new("/tmp/workspace", true).with_toolchains(true);

        let paths = policy.discover_toolchain_paths();
        // PATH should always contribute at least some directories on a normal system.
        assert!(
            !paths.is_empty(),
            "Expected at least some toolchain paths from PATH"
        );

        // Verify no duplicates
        let mut seen = HashSet::new();
        for p in &paths {
            assert!(seen.insert(p.clone()), "Duplicate path found: {:?}", p);
        }
    }

    #[test]
    fn test_discover_toolchain_paths_respects_flag() {
        let policy_disabled = SandboxPolicy::new("/tmp/workspace", true).with_toolchains(false);
        let paths_disabled = policy_disabled.discover_toolchain_paths();
        assert!(paths_disabled.is_empty());
    }

    #[test]
    fn test_read_only_paths_combines_all_sources() {
        let tmp = env::temp_dir();
        let extra = tmp.join("extra_read_test_dir");
        let _ = std::fs::create_dir_all(&extra);

        let policy = SandboxPolicy::new("/tmp/workspace", true)
            .with_extra_read(extra.clone())
            .with_toolchains(false);

        let paths = policy.read_only_paths();
        assert!(paths.contains(&PathBuf::from("/usr")));
        assert!(paths.contains(&extra));
    }

    #[test]
    fn test_write_paths_includes_workspace_and_tmp() {
        let policy = SandboxPolicy::new("/tmp/my_workspace", true).with_extra_write("/tmp/extra_w");

        let paths = policy.write_paths();
        assert!(paths.contains(&PathBuf::from("/tmp/my_workspace")));
        assert!(paths.contains(&PathBuf::from("/tmp")));
        assert!(paths.contains(&PathBuf::from("/tmp/extra_w")));
    }

    /// Sandboxed shells spawned while other threads work (as in a busy Keel:
    /// ACP, streaming, prewarm, env changes) must never hang. Before the
    /// ruleset was built in the parent, the forked child read the environment
    /// (toolchain discovery) and could block forever on std's env lock that
    /// another thread held at fork time.
    #[cfg(target_os = "linux")]
    #[test]
    fn sandboxed_spawns_do_not_hang_while_other_threads_work() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        let ws = std::env::temp_dir().join(format!("keel-forksafe-{}", std::process::id()));
        std::fs::create_dir_all(&ws).unwrap();
        let policy = SandboxPolicy::new(ws.clone(), true);
        let stop = Arc::new(AtomicBool::new(false));
        let churn: Vec<_> = (0..4)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut i = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        // Environment writes take std's env lock; a child forked
                        // while it is held must not try to read the environment.
                        unsafe { std::env::set_var("KEEL_FORKSAFE_CHURN", i.to_string()) };
                        let v: Vec<String> = (0..64).map(|i| format!("{i:08}")).collect();
                        std::hint::black_box(v);
                        i += 1;
                    }
                })
            })
            .collect();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for _ in 0..60 {
                let mut cmd = policy.build_shell_command("true", &ws).unwrap();
                let status = cmd.status().unwrap();
                assert!(status.success());
            }
            let _ = std::fs::remove_dir_all(&ws);
            let _ = done_tx.send(());
        });
        let finished = done_rx.recv_timeout(std::time::Duration::from_secs(60));
        stop.store(true, Ordering::Relaxed);
        for t in churn {
            let _ = t.join();
        }
        assert!(finished.is_ok(), "a sandboxed spawn hung after fork");
    }

    /// git must work inside the sandbox even when the user has a global git
    /// config in a home folder the sandbox can't read.
    #[cfg(target_os = "linux")]
    #[test]
    fn git_works_in_the_sandbox_with_an_unreadable_global_config() {
        let Some(home) = env::var_os("HOME").map(PathBuf::from) else {
            return;
        };
        let id = std::process::id();
        // Outside the workspace and outside /tmp, so Landlock denies reading it.
        let fake_home = home.join(format!(".keel-gitcfg-home-{id}"));
        let ws = std::env::temp_dir().join(format!("keel-gitsb-ws-{id}"));
        std::fs::create_dir_all(&fake_home).unwrap();
        std::fs::write(fake_home.join(".gitconfig"), "[user]\n\tname = T\n").unwrap();
        std::fs::create_dir_all(&ws).unwrap();
        let init = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(&ws)
            .status();
        if !init.is_ok_and(|s| s.success()) {
            return; // no git on this machine
        }
        let policy = SandboxPolicy::new(ws.clone(), true);
        let mut cmd = policy
            .build_shell_command("git status --short", &ws)
            .unwrap();
        cmd.env("HOME", &fake_home);
        let out = cmd.output().unwrap();
        let _ = std::fs::remove_dir_all(&fake_home);
        let _ = std::fs::remove_dir_all(&ws);
        assert!(
            out.status.success(),
            "git failed in the sandbox: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// Worktrees are how Keel Desktop makes a separate copy for a Code job.
    #[cfg(target_os = "linux")]
    #[test]
    fn git_works_in_a_worktree_and_a_forged_pointer_opens_nothing() {
        let Some(home) = env::var_os("HOME").map(PathBuf::from) else {
            return;
        };
        // Outside /tmp, which the sandbox can always read.
        let base = home.join(format!(".keel-worktree-test-{}", std::process::id()));
        let main = base.join("main");
        let copy = base.join("copy");
        std::fs::create_dir_all(&main).unwrap();
        let setup = "git init -q && git -c user.name=T -c user.email=t@t.invalid commit -q \
                     --allow-empty -m first && git worktree add -q --detach ../copy";
        let ready = std::process::Command::new("sh")
            .args(["-c", setup])
            .current_dir(&main)
            .status();
        if !ready.is_ok_and(|s| s.success()) {
            let _ = std::fs::remove_dir_all(&base);
            return; // no git on this machine
        }
        let log = SandboxPolicy::new(&copy, true)
            .build_shell_command("git log --oneline && git status --short", &copy)
            .unwrap()
            .output();
        let genuine = worktree_common_dir(&copy);

        // A project that claims to belong to someone else's repository.
        let forged = base.join("forged");
        std::fs::create_dir_all(&forged).unwrap();
        std::fs::copy(copy.join(".git"), forged.join(".git")).unwrap();
        let stolen = worktree_common_dir(&forged);

        // A project folder that poses as its own git folder to open its parent.
        let posing = base.join("worktrees/x");
        std::fs::create_dir_all(&posing).unwrap();
        std::fs::create_dir_all(base.join("objects")).unwrap();
        std::fs::write(base.join("HEAD"), "ref: x\n").unwrap();
        std::fs::write(posing.join(".git"), "gitdir: .\n").unwrap();
        std::fs::write(posing.join("gitdir"), ".git\n").unwrap();
        let parent = worktree_common_dir(&posing);

        let main_git = std::fs::canonicalize(main.join(".git")).unwrap();
        let _ = std::fs::remove_dir_all(&base);
        assert_eq!(genuine, Some(main_git));
        assert_eq!(stolen, None);
        assert_eq!(parent, None);
        match log {
            Ok(out) => assert!(
                out.status.success() && String::from_utf8_lossy(&out.stdout).contains("first"),
                "git failed in a worktree: {}",
                String::from_utf8_lossy(&out.stderr)
            ),
            Err(e) => assert!(!sandbox_active(), "confined spawn failed: {e}"),
        }
    }

    #[test]
    fn test_restrict_current_thread_disabled() {
        let policy = SandboxPolicy::new("/tmp/workspace", false);
        // Should return Ok without applying restrictions
        assert!(policy.restrict_current_thread().is_ok());
    }

    #[test]
    fn test_policy_clone() {
        let policy = SandboxPolicy::new("/tmp/workspace", true)
            .with_extra_read("/usr/local/bin")
            .with_extra_write("/tmp/scratch");

        let cloned = policy.clone();
        assert_eq!(policy.workspace, cloned.workspace);
        assert_eq!(policy.enabled, cloned.enabled);
        assert_eq!(policy.extra_read_paths, cloned.extra_read_paths);
        assert_eq!(policy.extra_write_paths, cloned.extra_write_paths);
        assert_eq!(policy.discover_toolchains, cloned.discover_toolchains);
    }

    /// Runs `script` under the real OS sandbox policy (Landlock on Linux, Seatbelt on macOS).
    /// `None` when the host kernel cannot enforce confinement.
    fn run_confined(name: &str, script: &str) -> Option<std::process::Output> {
        let ws = std::env::temp_dir().join(format!("keel-sandbox-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&ws).unwrap();
        let policy = SandboxPolicy::new(&ws, true);
        let mut cmd = match policy.build_shell_command(script, &ws) {
            Ok(cmd) => cmd,
            Err(e) if !sandbox_active() => {
                eprintln!("skipping, host has no OS sandbox: {e}");
                let _ = std::fs::remove_dir_all(&ws);
                return None;
            }
            Err(e) => panic!("failed to build confined command: {e}"),
        };
        // Piped stdin like the real agent run: `/dev/stdin` is then a pipe.
        cmd.stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        // Spawn fails only when the policy could not be applied.
        let out = cmd.spawn().and_then(|c| c.wait_with_output());
        let _ = std::fs::remove_dir_all(&ws);
        match out {
            Ok(out) => Some(out),
            Err(e) if !sandbox_active() => {
                eprintln!("skipping, host has no OS sandbox: {e}");
                None
            }
            Err(e) => panic!("confined spawn failed: {e}"),
        }
    }

    fn sandbox_active() -> bool {
        if cfg!(target_os = "linux") {
            std::fs::read_to_string("/sys/kernel/security/lsm")
                .map(|lsm| lsm.split(',').any(|m| m.trim() == "landlock"))
                .unwrap_or(false)
        } else if cfg!(target_os = "macos") {
            Path::new("/usr/bin/sandbox-exec").is_file()
        } else {
            false
        }
    }

    #[test]
    fn test_seatbelt_profile_denies_general_writes_and_allows_workspace() {
        let policy = SandboxPolicy::new("/Users/dev/project\"quote", true)
            .with_extra_write("/Users/dev/extra");
        let profile = policy.seatbelt_profile();
        assert!(profile.contains("(deny file-write*)"));
        assert!(profile.contains("(literal \"/dev/null\")"));
        assert!(profile.contains("(subpath \"/Users/dev/project\\\"quote\")"));
        assert!(profile.contains("(subpath \"/Users/dev/extra\")"));
    }

    #[test]
    fn test_confined_shell_can_redirect_to_dev_null() {
        let Some(out) = run_confined(
            "devnull",
            "echo hi 2>/dev/null; echo quiet >/dev/null && echo done",
        ) else {
            return;
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "stderr: {stderr}");
        assert_eq!(stdout, "hi\ndone\n", "stderr: {stderr}");
    }

    #[test]
    fn test_confined_shell_still_cannot_write_outside_workspace() {
        let target = "/var/tmp/keel-sandbox-escape-probe";
        if !std::path::Path::new("/var/tmp").is_dir() {
            return;
        }
        let Some(out) = run_confined("escape", &format!("touch {target}")) else {
            return;
        };
        let escaped = std::path::Path::new(target).exists();
        let _ = std::fs::remove_file(target);
        assert!(!out.status.success() && !escaped);
    }

    #[test]
    fn test_workspace_read_only_policy_and_seatbelt_profile() {
        let ws = PathBuf::from("/Users/dev/shadow-project");
        let policy = SandboxPolicy::new(&ws, true).with_workspace_read_only(true);
        assert!(policy.read_only_paths().contains(&ws));
        assert!(!policy.write_paths().contains(&ws));
        let profile = policy.seatbelt_profile();
        assert!(profile.contains("(deny file-write*)"));
        assert!(!profile.contains("shadow-project"));
    }

    #[test]
    fn test_confined_shell_cannot_write_workspace_when_read_only() {
        if !sandbox_active() {
            return;
        }
        // Place workspace outside /tmp so /tmp write access cannot mask workspace confinement.
        let ws = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("keel-sandbox-ro-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(&ws).unwrap();
        let seed = ws.join("src_main.rs");
        std::fs::write(&seed, "fn main() {}\n").unwrap();

        let policy = SandboxPolicy::new(&ws, true).with_workspace_read_only(true);
        let mut read_cmd = policy
            .build_shell_command("cat src_main.rs", &ws)
            .expect("build read command");
        let read_out = read_cmd.output().expect("run read command");
        assert!(
            read_out.status.success(),
            "read failed: {}",
            String::from_utf8_lossy(&read_out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&read_out.stdout), "fn main() {}\n");

        let mut write_cmd = policy
            .build_shell_command("echo hacked > src_main.rs", &ws)
            .expect("build write command");
        let write_out = write_cmd.output().expect("run write command");
        let content = std::fs::read_to_string(&seed).unwrap();
        let _ = std::fs::remove_dir_all(&ws);

        assert!(
            !write_out.status.success(),
            "shell write succeeded under read-only workspace"
        );
        assert_eq!(content, "fn main() {}\n");
    }
}
