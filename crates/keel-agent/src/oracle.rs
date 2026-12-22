//! Self-Healing Test Diagnostic Oracle & Pre-Edit Regression Sentinel (`keel oracle`).
//!
//! Provides surgical regression localization and diagnostic remediation context:
//! - Pre-flight `SentinelBaseline`: captures test failure baseline before agent edits
//! - Regression Delta: segregates quarantined pre-existing test failures from new regressions
//! - Failure Parser: extracts test names, panic locations, assertion failures, and stack traces
//! - Self-Healing Oracle: injects targeted failure remediation context into agent loop
//! - Reversible Sentinel: triggers automatic VFS rollback when a regression is introduced

use crate::sandbox::ToolRegistry;
use crate::{Tool, ToolSpec};
use anyhow::Result;
use keel_kernel::{Plugin, Scope};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SentinelMode {
    /// Report new regressions in agent context and continue turn.
    #[default]
    Warn,
    /// Automatically roll back mutating VFS transaction on regression.
    Rollback,
    /// Strictly fail turn if any regression is detected.
    Strict,
}

impl SentinelMode {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "rollback" | "revert" => Self::Rollback,
            "strict" | "deny" => Self::Strict,
            _ => Self::Warn,
        }
    }
}

/// A parsed test failure with panic details and assertion locations.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TestFailure {
    pub name: String,
    pub location: Option<String>,
    pub assertion: Option<String>,
    pub snippet: String,
}

/// A point-in-time snapshot of test outcomes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct TestSnapshot {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub ignored: usize,
    pub failures: Vec<TestFailure>,
    pub elapsed_ms: u64,
    pub raw_output: String,
    /// How the test command ended; `None` when a signal stopped it.
    #[serde(default)]
    pub exit_code: Option<i32>,
}

impl TestSnapshot {
    /// The counts say nothing failed, but they cannot be trusted: no result was
    /// read, or the command itself failed (it did not start or did not compile).
    pub fn counts_unreliable(&self) -> bool {
        self.failed == 0 && (self.total == 0 || self.exit_code != Some(0))
    }
}

/// `1 failed, 5 passed` / `ok. 5 passed; 0 failed`: the number before `word`.
fn count_before(line: &str, word: &str) -> usize {
    let words: Vec<&str> = line
        .split(|c: char| c.is_whitespace() || matches!(c, ';' | ',' | '='))
        .filter(|w| !w.is_empty())
        .collect();
    words
        .windows(2)
        .find(|pair| pair[1] == word)
        .and_then(|pair| pair[0].parse().ok())
        .unwrap_or(0)
}

/// Pytest's last line: `===== 1 failed, 5 passed in 0.12s =====`.
fn is_pytest_summary(line: &str) -> bool {
    let text = line.trim_matches(['=', ' ']);
    text.starts_with(|c: char| c.is_ascii_digit())
        && text.contains(" in ")
        && [" passed", " failed", " skipped", " error"]
            .iter()
            .any(|w| text.contains(w))
}

/// Delta comparison between baseline test run and post-edit test run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RegressionDelta {
    pub pre_existing_failures: Vec<String>,
    pub new_regressions: Vec<TestFailure>,
    pub resolved_tests: Vec<String>,
    pub is_clean: bool,
}

impl RegressionDelta {
    pub fn compute(baseline: &TestSnapshot, current: &TestSnapshot) -> Self {
        let baseline_set: HashSet<&str> =
            baseline.failures.iter().map(|f| f.name.as_str()).collect();
        let current_set: HashSet<&str> = current.failures.iter().map(|f| f.name.as_str()).collect();

        let mut pre_existing_failures = Vec::new();
        let mut new_regressions = Vec::new();

        for f in &current.failures {
            if baseline_set.contains(f.name.as_str()) {
                pre_existing_failures.push(f.name.clone());
            } else {
                new_regressions.push(f.clone());
            }
        }

        let mut resolved_tests = Vec::new();
        for name in &baseline_set {
            if !current_set.contains(name) {
                resolved_tests.push((*name).to_string());
            }
        }

        let is_clean = new_regressions.is_empty();

        Self {
            pre_existing_failures,
            new_regressions,
            resolved_tests,
            is_clean,
        }
    }

    /// Renders high-signal diagnostic remediation markdown for agent consumption.
    pub fn render_remediation(&self) -> Option<String> {
        if self.is_clean {
            return None;
        }

        let mut out = String::new();
        out.push_str("⚠️ **Regression Sentinel Alert**\n");
        out.push_str(&format!(
            "Your recent edits introduced {} new test regression(s):\n\n",
            self.new_regressions.len()
        ));

        for (i, f) in self.new_regressions.iter().enumerate() {
            out.push_str(&format!("{}. **`{}`**\n", i + 1, f.name));
            if let Some(loc) = &f.location {
                out.push_str(&format!("   - Location: `{loc}`\n"));
            }
            if let Some(assert) = &f.assertion {
                out.push_str(&format!("   - Assertion: `{assert}`\n"));
            }
            if !f.snippet.is_empty() {
                out.push_str("   - Failure Output:\n   ```text\n");
                for line in f.snippet.lines().take(8) {
                    out.push_str(&format!("     {line}\n"));
                }
                out.push_str("   ```\n");
            }
            out.push('\n');
        }

        if !self.pre_existing_failures.is_empty() {
            out.push_str(&format!(
                "ℹ️ *Note: {} pre-existing failure(s) ({}) were quarantined and ignored.*\n\n",
                self.pre_existing_failures.len(),
                self.pre_existing_failures.join(", ")
            ));
        }

        if !self.resolved_tests.is_empty() {
            out.push_str(&format!(
                "✅ *Fixed tests: {}*\n\n",
                self.resolved_tests.join(", ")
            ));
        }

        out.push_str("Please inspect the failure location and assertion before continuing.");
        Some(out)
    }
}

/// Parses stdout/stderr output from Cargo, Pytest, or generic test runners.
pub fn parse_test_output(raw: &str, elapsed_ms: u64) -> TestSnapshot {
    let mut failures = Vec::new();
    let mut passed = 0;
    let mut failed = 0;
    let mut ignored = 0;

    let lines: Vec<&str> = raw.lines().collect();

    // 1. Summary lines. Cargo prints one per test binary, so they add up.
    let mut summarized = false;
    for line in &lines {
        let tr = line.trim();
        if tr.starts_with("test result:") || is_pytest_summary(tr) {
            if !summarized {
                (passed, failed, ignored) = (0, 0, 0);
                summarized = true;
            }
            passed += count_before(tr, "passed");
            failed +=
                count_before(tr, "failed") + count_before(tr, "error") + count_before(tr, "errors");
            ignored += count_before(tr, "ignored") + count_before(tr, "skipped");
        } else if tr.starts_with("test ") && tr.ends_with(" ... ok") {
            if !summarized {
                passed += 1;
            }
        } else if tr.starts_with("test ") && tr.ends_with(" ... FAILED") {
            if !summarized {
                failed += 1;
            }
            let test_name = tr
                .strip_prefix("test ")
                .and_then(|s| s.strip_suffix(" ... FAILED"))
                .unwrap_or(tr)
                .trim()
                .to_string();
            if !failures.iter().any(|f: &TestFailure| f.name == test_name) {
                failures.push(TestFailure {
                    name: test_name,
                    location: None,
                    assertion: None,
                    snippet: String::new(),
                });
            }
        }
    }

    // 2. Extract failure stdout blocks: `---- <test_name> stdout ----`
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i].trim();
        if line.starts_with("---- ") && line.ends_with(" stdout ----") {
            let test_name = line
                .strip_prefix("---- ")
                .and_then(|s| s.strip_suffix(" stdout ----"))
                .unwrap_or("")
                .trim()
                .to_string();

            let mut block_lines = Vec::new();
            let mut location = None;
            let mut assertion = None;

            i += 1;
            while i < lines.len() {
                let bl = lines[i];
                if bl.starts_with("---- ")
                    || bl.starts_with("failures:")
                    || bl.starts_with("test result:")
                {
                    break;
                }
                block_lines.push(bl);

                let trimmed_bl = bl.trim();
                if trimmed_bl.contains("panicked at") {
                    if let Some(pos) = trimmed_bl.find("panicked at") {
                        let loc_str = trimmed_bl[pos + "panicked at".len()..]
                            .trim()
                            .trim_matches(['\'', ':']);
                        location = Some(loc_str.to_string());
                    }
                } else if trimmed_bl.starts_with("assertion ")
                    || trimmed_bl.starts_with("assertion `")
                {
                    assertion = Some(trimmed_bl.to_string());
                }
                i += 1;
            }

            let snippet = block_lines.join("\n").trim().to_string();

            if let Some(existing) = failures.iter_mut().find(|f| f.name == test_name) {
                existing.location = location;
                existing.assertion = assertion;
                existing.snippet = snippet;
            } else {
                failures.push(TestFailure {
                    name: test_name,
                    location,
                    assertion,
                    snippet,
                });
            }
            continue;
        }

        // 3. Pytest / generic fallback: `FAILED tests/test_foo.py::test_bar - AssertionError`
        if line.starts_with("FAILED ") {
            let rest = line.strip_prefix("FAILED ").unwrap_or(line).trim();
            let parts: Vec<&str> = rest.splitn(2, " - ").collect();
            let name = parts[0].to_string();
            let err = parts.get(1).map(|s| s.to_string());
            if !failures.iter().any(|f| f.name == name) {
                failures.push(TestFailure {
                    name,
                    location: None,
                    assertion: err,
                    snippet: line.to_string(),
                });
            }
        }

        i += 1;
    }

    let failed = failures.len().max(failed);
    TestSnapshot {
        total: passed + failed + ignored,
        passed,
        failed,
        ignored,
        failures,
        elapsed_ms,
        raw_output: raw.to_string(),
        exit_code: None,
    }
}

/// Default execution timeout for test runs (180 seconds).
pub const DEFAULT_ORACLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);

/// The diagnostic oracle service managing test execution, baselining, and regression sentinel checks.
pub struct DiagnosticOracle {
    pub root: PathBuf,
    pub test_command: Option<String>,
    pub baseline: Arc<Mutex<Option<TestSnapshot>>>,
    pub mode: SentinelMode,
    pub timeout: std::time::Duration,
}

impl DiagnosticOracle {
    pub fn new(root: PathBuf, test_command: Option<String>, mode: SentinelMode) -> Self {
        Self {
            root,
            test_command,
            baseline: Arc::new(Mutex::new(None)),
            mode,
            timeout: DEFAULT_ORACLE_TIMEOUT,
        }
    }

    pub fn with_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Run the test suite and capture a baseline snapshot.
    pub fn capture_baseline(&self) -> Result<TestSnapshot> {
        let snapshot = self.run_tests()?;
        if let Ok(mut g) = self.baseline.lock() {
            *g = Some(snapshot.clone());
        }
        Ok(snapshot)
    }

    /// Clear the active baseline snapshot.
    pub fn clear_baseline(&self) {
        if let Ok(mut g) = self.baseline.lock() {
            *g = None;
        }
    }

    /// Get a copy of the current baseline snapshot if one has been recorded.
    pub fn get_baseline(&self) -> Option<TestSnapshot> {
        self.baseline.lock().ok().and_then(|g| g.clone())
    }

    /// Execute the configured test command (or `cargo test` defaulting to 2 threads).
    pub fn run_tests(&self) -> Result<TestSnapshot> {
        self.run_tests_filtered(None)
    }

    /// Execute the configured test command with an optional test filter.
    pub fn run_tests_filtered(&self, filter: Option<&str>) -> Result<TestSnapshot> {
        let start = Instant::now();
        let mut cmd_str = self.resolve_test_command()?;
        if let Some(f) = filter {
            cmd_str.push_str(&quoted_filter(f)?);
        }

        let mut cmd = Command::new("sh");
        // Tests run the project's own code: keep API keys and tokens out of it.
        for (k, _) in std::env::vars() {
            if crate::tools::is_sensitive_env_var(&k) {
                cmd.env_remove(&k);
            }
        }
        cmd.arg("-c")
            .arg(&cmd_str)
            .current_dir(&self.root)
            .env("CARGO_BUILD_JOBS", "2")
            .env("RAYON_NUM_THREADS", "2")
            .env("GIT_TERMINAL_PROMPT", "0");

        let out = crate::tools::run_command_bounded(cmd, self.timeout)?;
        let elapsed_ms = start.elapsed().as_millis() as u64;
        let mut raw = String::from_utf8_lossy(&out.stdout).to_string();
        if !out.stderr.is_empty() {
            raw.push('\n');
            raw.push_str(&String::from_utf8_lossy(&out.stderr));
        }

        let mut snapshot = parse_test_output(&raw, elapsed_ms);
        snapshot.exit_code = out.status.code();
        Ok(snapshot)
    }

    /// Run tests and compute regression delta against the recorded baseline.
    pub fn check_delta(&self) -> Result<RegressionDelta> {
        let current = self.run_tests()?;
        let baseline = self.get_baseline().unwrap_or_default();
        Ok(RegressionDelta::compute(&baseline, &current))
    }

    fn resolve_test_command(&self) -> Result<String> {
        if let Some(ref c) = self.test_command {
            return Ok(c.clone());
        }
        let has = |file: &str| self.root.join(file).exists();
        if has("Cargo.toml") {
            Ok("cargo test -j 2 -- --test-threads=2".to_string())
        } else if has("package.json") {
            Ok("npm test".to_string())
        } else if ["pytest.ini", "setup.py", "pyproject.toml", "conftest.py"]
            .into_iter()
            .any(has)
        {
            Ok("pytest -q".to_string())
        } else {
            anyhow::bail!("no test setup found in this folder (looked for Cargo.toml, package.json, pytest.ini, setup.py, pyproject.toml, conftest.py). No tests ran. If you know how this project is tested, run that with `shell`.")
        }
    }
}

/// The filter as plain words for `sh -c`. It comes from the model, so it must
/// never be read as shell syntax, or as an option of the test program (some
/// options name another program to run).
fn quoted_filter(filter: &str) -> Result<String> {
    let mut out = String::new();
    for word in filter.split_whitespace() {
        if word.starts_with('-') {
            anyhow::bail!("test filter `{word}` is an option; give a test name or path");
        }
        out.push_str(&format!(" '{}'", word.replace('\'', r"'\''")));
    }
    Ok(out)
}

/// Tool enabling the agent to execute tests and receive diagnostic oracle output.
pub struct OracleTestTool {
    pub oracle: Arc<DiagnosticOracle>,
}

impl Tool for OracleTestTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "test_run".into(),
            description: "Run workspace tests using the diagnostic oracle. Returns test results (passed/failed counts, failure locations, assertion messages) and regression delta against pre-turn baseline.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "filter": {
                        "type": "string",
                        "description": "Optional test name or path filter to focus the test run"
                    }
                }
            }),
        }
    }

    /// Asks like `shell` does: tests execute whatever code the project holds.
    fn mutating(&self) -> bool {
        true
    }

    fn run(&self, input: &Value) -> Result<String> {
        let filter = input.get("filter").and_then(|v| v.as_str());
        match self.oracle.run_tests_filtered(filter) {
            Ok(snapshot) => {
                let baseline = self.oracle.get_baseline();
                let delta = baseline
                    .as_ref()
                    .map(|b| RegressionDelta::compute(b, &snapshot));
                // Same first lines as `shell`, so a reader of either can tell
                // that the command failed.
                let mut out = format!("exit: {}\nstdout:\n", snapshot.exit_code.unwrap_or(-1));
                if snapshot.total > 0 {
                    out.push_str(&format!(
                        "Test run completed in {}ms: {} total, {} passed, {} failed, {} ignored.\n",
                        snapshot.elapsed_ms,
                        snapshot.total,
                        snapshot.passed,
                        snapshot.failed,
                        snapshot.ignored
                    ));
                }
                if snapshot.counts_unreliable() {
                    out.push_str(if snapshot.exit_code == Some(0) {
                        "No test results were found in the output:\n"
                    } else {
                        "The test command failed, and not because of a failed test. Its output:\n"
                    });
                    out.push_str(&crate::tools::truncate_shell(snapshot.raw_output.clone()));
                }
                if let Some(d) = delta {
                    if !d.is_clean {
                        out.push_str("\n⚠️ REGRESSION DETECTED against baseline:\n");
                        for (i, f) in d.new_regressions.iter().enumerate() {
                            out.push_str(&format!("{}. {}\n", i + 1, f.name));
                            if let Some(loc) = &f.location {
                                out.push_str(&format!("   Location: {loc}\n"));
                            }
                            if let Some(assert_msg) = &f.assertion {
                                out.push_str(&format!("   Assertion: {assert_msg}\n"));
                            }
                            if !f.snippet.is_empty() {
                                out.push_str("   Snippet:\n");
                                for line in f.snippet.lines().take(6) {
                                    out.push_str(&format!("     {line}\n"));
                                }
                            }
                        }
                    }
                    if !d.resolved_tests.is_empty() {
                        out.push_str(&format!(
                            "\n✅ Fixed tests: {}\n",
                            d.resolved_tests.join(", ")
                        ));
                    }
                    if !d.pre_existing_failures.is_empty() {
                        out.push_str(&format!(
                            "\nℹ️ Quarantined pre-existing failures: {}\n",
                            d.pre_existing_failures.join(", ")
                        ));
                    }
                } else if !snapshot.failures.is_empty() {
                    out.push_str("\nFailures:\n");
                    for (i, f) in snapshot.failures.iter().enumerate() {
                        out.push_str(&format!("{}. {}\n", i + 1, f.name));
                        if let Some(loc) = &f.location {
                            out.push_str(&format!("   Location: {loc}\n"));
                        }
                        if let Some(assert_msg) = &f.assertion {
                            out.push_str(&format!("   Assertion: {assert_msg}\n"));
                        }
                        if !f.snippet.is_empty() {
                            out.push_str("   Snippet:\n");
                            for line in f.snippet.lines().take(6) {
                                out.push_str(&format!("     {line}\n"));
                            }
                        }
                    }
                }
                Ok(out)
            }
            Err(e) => Ok(format!("error: test execution failed: {e:#}")),
        }
    }
}

/// Plugin mounting [`DiagnosticOracle`] onto the kernel context.
pub struct OraclePlugin {
    pub root: PathBuf,
    pub test_command: Option<String>,
    pub mode: SentinelMode,
    pub auto_baseline: bool,
}

impl Plugin for OraclePlugin {
    fn name(&self) -> &str {
        "diagnostic-oracle"
    }

    fn apply(&self, scope: &mut Scope) {
        let oracle = Arc::new(DiagnosticOracle::new(
            self.root.clone(),
            self.test_command.clone(),
            self.mode,
        ));
        scope.provide(oracle.clone());

        let reg = scope
            .context()
            .service::<ToolRegistry>()
            .map(|r| (*r).clone())
            .unwrap_or_default();
        reg.register(Arc::new(OracleTestTool {
            oracle: oracle.clone(),
        }));
        scope.provide(reg);

        if self.auto_baseline {
            let o_clone = oracle.clone();
            scope.on::<crate::TurnStart, _>(move |_| {
                if o_clone.get_baseline().is_none() {
                    let _ = o_clone.capture_baseline();
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cargo_test_output_with_panics_and_assertions() {
        let sample_output = r#"
running 3 tests
test tests::test_passing ... ok
test tests::test_broken ... FAILED
test tests::test_ignored ... ignored

failures:

---- tests::test_broken stdout ----
thread 'tests::test_broken' panicked at crates/keel-agent/src/vfs.rs:312:9:
assertion `left == right` failed
  left: "corrupted"
 right: "clean"
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace

failures:
    tests::test_broken

test result: FAILED. 1 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.12s
"#;

        let snapshot = parse_test_output(sample_output, 120);
        assert_eq!(snapshot.passed, 1);
        assert_eq!(snapshot.failed, 1);
        assert_eq!(snapshot.ignored, 1);
        assert_eq!(snapshot.total, 3);
        assert_eq!(snapshot.failures.len(), 1);

        let f = &snapshot.failures[0];
        assert_eq!(f.name, "tests::test_broken");
        assert_eq!(
            f.location.as_deref(),
            Some("crates/keel-agent/src/vfs.rs:312:9")
        );
        assert!(f
            .assertion
            .as_deref()
            .unwrap()
            .contains("assertion `left == right` failed"));
        assert!(f.snippet.contains("left: \"corrupted\""));
    }

    #[test]
    fn counts_add_up_over_test_binaries_and_read_pytest() {
        let cargo = "test a ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured\n\
                     test b ... ok\ntest c ... ok\ntest result: ok. 2 passed; 0 failed; 1 ignored; 0 measured\n\
                     test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured\n";
        let s = parse_test_output(cargo, 1);
        assert_eq!((s.total, s.passed, s.failed, s.ignored), (4, 3, 0, 1));
        let pytest = "..F\nFAILED test_a.py::test_x - assert 1 == 2\n===== 1 failed, 2 passed, 3 skipped in 0.12s =====\n";
        let s = parse_test_output(pytest, 1);
        assert_eq!((s.total, s.passed, s.failed, s.ignored), (6, 2, 1, 3));
    }

    #[test]
    fn a_command_that_ran_no_tests_is_not_a_pass() {
        let tmp = std::env::temp_dir().join(format!("keel_oracle_honest_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let run = |command: Option<&str>| {
            let oracle =
                DiagnosticOracle::new(tmp.clone(), command.map(Into::into), SentinelMode::Warn);
            OracleTestTool {
                oracle: Arc::new(oracle),
            }
            .run(&json!({}))
            .unwrap()
        };
        let broken = run(Some("echo 'error: could not compile' >&2; exit 101"));
        assert!(broken.starts_with("exit: 101\nstdout:"), "{broken}");
        assert!(broken.contains("could not compile"), "{broken}");
        assert!(!broken.contains("0 failed"), "{broken}");
        let silent = run(Some("true"));
        assert!(silent.contains("No test results were found"), "{silent}");
        let nothing = run(None);
        assert!(nothing.contains("no test setup found"), "{nothing}");
        assert!(nothing.starts_with("error:"), "{nothing}");
        let good = run(Some("echo '2 passed in 0.01s'"));
        assert!(good.starts_with("exit: 0\n"), "{good}");
        assert!(good.contains("2 passed, 0 failed"), "{good}");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn regression_delta_quarantines_preexisting_and_detects_new_regression() {
        let baseline = TestSnapshot {
            total: 2,
            passed: 1,
            failed: 1,
            ignored: 0,
            failures: vec![TestFailure {
                name: "tests::pre_existing_flake".into(),
                location: None,
                assertion: None,
                snippet: "already broken".into(),
            }],
            elapsed_ms: 100,
            ..Default::default()
        };

        // Turn introduces a new failure while pre-existing failure persists
        let post_edit = TestSnapshot {
            total: 2,
            passed: 0,
            failed: 2,
            ignored: 0,
            failures: vec![
                TestFailure {
                    name: "tests::pre_existing_flake".into(),
                    location: None,
                    assertion: None,
                    snippet: "already broken".into(),
                },
                TestFailure {
                    name: "tests::new_regression".into(),
                    location: Some("src/lib.rs:50".into()),
                    assertion: Some("assertion failed".into()),
                    snippet: "panicked".into(),
                },
            ],
            elapsed_ms: 110,
            ..Default::default()
        };

        let delta = RegressionDelta::compute(&baseline, &post_edit);
        assert!(!delta.is_clean);
        assert_eq!(
            delta.pre_existing_failures,
            vec!["tests::pre_existing_flake"]
        );
        assert_eq!(delta.new_regressions.len(), 1);
        assert_eq!(delta.new_regressions[0].name, "tests::new_regression");

        let remediation = delta.render_remediation().unwrap();
        assert!(remediation.contains("Regression Sentinel Alert"));
        assert!(remediation.contains("`tests::new_regression`"));
        assert!(remediation
            .contains("pre-existing failure(s) (tests::pre_existing_flake) were quarantined"));
    }

    #[test]
    fn regression_delta_clean_when_only_preexisting_fails() {
        let baseline = TestSnapshot {
            total: 1,
            passed: 0,
            failed: 1,
            ignored: 0,
            failures: vec![TestFailure {
                name: "tests::flaky".into(),
                location: None,
                assertion: None,
                snippet: "flaky".into(),
            }],
            elapsed_ms: 50,
            ..Default::default()
        };

        let current = baseline.clone();
        let delta = RegressionDelta::compute(&baseline, &current);
        assert!(delta.is_clean);
        assert_eq!(delta.new_regressions.len(), 0);
        assert_eq!(delta.render_remediation(), None);
    }

    #[test]
    fn oracle_enforces_execution_timeout() {
        let tmp = std::env::temp_dir().join(format!("keel_oracle_timeout_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let oracle =
            DiagnosticOracle::new(tmp.clone(), Some("sleep 5".to_string()), SentinelMode::Warn)
                .with_timeout(std::time::Duration::from_millis(200));

        let res = oracle.run_tests();
        assert!(res.is_err());
        let err_msg = format!("{:#}", res.unwrap_err());
        assert!(err_msg.contains("timed out"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_filter_is_never_shell_syntax_or_an_option() {
        let tmp = std::env::temp_dir().join(format!("keel_oracle_filter_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let oracle = DiagnosticOracle::new(
            tmp.clone(),
            Some("printf '[%s]'".to_string()),
            SentinelMode::Warn,
        );
        for attack in [
            "; touch PWNED",
            "$(touch PWNED)",
            "`touch PWNED`",
            "a' ; touch PWNED ; '",
            "a && touch PWNED",
            "a\ntouch PWNED",
            "> PWNED",
        ] {
            oracle.run_tests_filtered(Some(attack)).unwrap();
            assert!(!tmp.join("PWNED").exists(), "{attack}");
        }
        let plain = oracle
            .run_tests_filtered(Some(" tests/a.py  it's "))
            .unwrap();
        assert_eq!(plain.raw_output, "[tests/a.py][it's]");
        assert!(oracle.run_tests_filtered(Some("--config=x")).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn oracle_test_tool_execution_and_delta() {
        let tmp = std::env::temp_dir().join(format!("keel_oracle_tool_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let oracle = Arc::new(DiagnosticOracle::new(
            tmp.clone(),
            Some("echo 'running 1 tests\ntest test_sample ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored;'".to_string()),
            SentinelMode::Warn,
        ));

        let tool = OracleTestTool {
            oracle: oracle.clone(),
        };
        assert_eq!(tool.spec().name, "test_run");
        assert!(tool.needs_approval(&json!({})));

        let out = tool.run(&json!({})).unwrap();
        assert!(out.contains("1 passed"));
        assert!(out.contains("0 failed"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
