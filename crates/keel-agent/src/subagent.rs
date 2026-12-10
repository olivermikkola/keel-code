//! Subagent delegation plugin (`keel-agent::subagent`).
//!
//! Modeled on `@deepseek-ai/dsh-subagent`, allows the primary agent (or ACP daemon / CLI)
//! to spawn isolated, read-only child agents with clean context windows to explore,
//! search symbols, navigate architecture, or answer specific subtasks without cluttering parent history.

use crate::repomap::RepoMapPlugin;
use crate::sandbox::{LandlockPlugin, ToolRegistry};
use crate::symbols::SymbolPlugin;
use crate::tools::ReadOnlyToolsPlugin;
use crate::{
    Agent, ApproverPlugin, CancelToken, CancelTokenPlugin, Llm, LlmPlugin, Message, ReadOnly,
    SessionLog, SessionLogPlugin, Tool, ToolSpec,
};
use anyhow::{Context as _, Result};
use keel_kernel::{Context, Plugin, Scope};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub struct SubagentStart(pub String);
pub struct SubagentEnd(pub String);

/// Optional dedicated LLM service for subagents (e.g. a fast 9B worker pool
/// with `--parallel 3` while the parent runs a larger orchestrator model).
#[derive(Clone)]
pub struct SubagentLlm(pub Arc<dyn Llm>);

/// Mounts a dedicated [`SubagentLlm`] into the kernel context.
pub struct SubagentLlmPlugin(pub Arc<dyn Llm>);

impl Plugin for SubagentLlmPlugin {
    fn name(&self) -> &str {
        "subagent-llm"
    }

    fn apply(&self, scope: &mut Scope) {
        scope.provide(SubagentLlm(self.0.clone()));
    }
}

/// Specialized role for subagent delegation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentRole {
    Researcher,
    Navigator,
    Auditor,
}

impl SubagentRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Researcher => "researcher",
            Self::Navigator => "navigator",
            Self::Auditor => "auditor",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "navigator" | "nav" | "map" => Self::Navigator,
            "auditor" | "audit" | "sec" | "security" => Self::Auditor,
            _ => Self::Researcher,
        }
    }

    pub fn system_prompt(&self, root: &Path) -> String {
        // Keep a common leading prefix across all roles so llama-server's
        // shared KV cache reuses prefill across parallel worker slots.
        let shared = format!(
            "You are an isolated read-only subagent working in {}. Use read-only tools (read_file, grep, list_dir, search_symbols, outline_file, get_symbol, repomap) to investigate and report concise, factual findings with exact file paths and lines. Once you have sufficient evidence, output your final answer directly without calling additional tools. Do not ask for user input.",
            root.display()
        );
        let role_note = match self {
            Self::Researcher => {
                "Role: expert research subagent — answer the specific question directly."
            }
            Self::Navigator => {
                "Role: expert codebase navigation subagent — map architecture, symbols, and references."
            }
            Self::Auditor => {
                "Role: security and reliability auditor — find bugs, edge cases, and vulnerabilities."
            }
        };
        format!("{shared}\n{role_note}")
    }
}

impl std::str::FromStr for SubagentRole {
    type Err = std::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self::from_str_lossy(s))
    }
}

/// Structured outcome of a subagent run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentReport {
    pub prompt: String,
    pub role: SubagentRole,
    pub answer: String,
    pub steps_taken: usize,
    pub tools_called: Vec<String>,
    pub success: bool,
}

pub const MAX_SUBAGENT_PROMPT_CHARS: usize = 65_536;

/// Execute an isolated, read-only subagent turn in a fresh kernel context.
pub fn run_subagent(
    root: &Path,
    llm: Arc<dyn Llm>,
    prompt: &str,
    role: SubagentRole,
    max_steps: usize,
    landlock_enabled: bool,
    cancel_token: Option<CancelToken>,
) -> Result<SubagentReport> {
    if prompt.chars().count() > MAX_SUBAGENT_PROMPT_CHARS {
        anyhow::bail!("subagent prompt exceeds {MAX_SUBAGENT_PROMPT_CHARS} characters");
    }
    let child_ctx = Context::new();
    let _p_cancel = cancel_token.map(|c| child_ctx.mount(&CancelTokenPlugin(c)));
    let _p_llm = child_ctx.mount(&LlmPlugin(llm));
    let _p_app = child_ctx.mount(&ApproverPlugin(Arc::new(ReadOnly)));
    let _p_log = child_ctx.mount(&SessionLogPlugin(SessionLog::none()));
    let _p_landlock = child_ctx.mount(&LandlockPlugin {
        workspace: root.to_path_buf(),
        enabled: landlock_enabled,
        ..Default::default()
    });
    let _p_tools = child_ctx.mount(&ReadOnlyToolsPlugin {
        root: root.to_path_buf(),
    });
    let _p_symbols = child_ctx.mount(&SymbolPlugin {
        root: root.to_path_buf(),
    });
    let _p_repomap = child_ctx.mount(&RepoMapPlugin::new(root.to_path_buf()));
    let _p_guard = child_ctx.mount(&crate::guard::RepeatToolReminderPlugin::default());
    let _p_pruner = child_ctx.mount(&crate::compaction::ToolResultPrunerPlugin::default());
    let _p_compactor = child_ctx.mount(&crate::compaction::AdaptiveCompactorPlugin::default());

    let mut child_history = vec![Message::System {
        text: role.system_prompt(root),
    }];

    child_ctx.emit(&SubagentStart(prompt.to_string()));
    let result = Agent::run_from_context(&child_ctx, &mut child_history, prompt, max_steps);

    let tools_called: Vec<String> = child_history
        .iter()
        .filter_map(|m| match m {
            Message::Assistant { tool_calls, .. } => {
                Some(tool_calls.iter().map(|tc| tc.name.clone()))
            }
            _ => None,
        })
        .flatten()
        .collect();

    let steps_taken = child_history
        .iter()
        .filter(|m| matches!(m, Message::Assistant { .. }))
        .count();

    match result {
        Ok(ans) => {
            child_ctx.emit(&SubagentEnd(ans.clone()));
            Ok(SubagentReport {
                prompt: prompt.to_string(),
                role,
                answer: ans,
                steps_taken,
                tools_called,
                success: true,
            })
        }
        Err(e) => {
            let partial = child_history.iter().rev().find_map(|m| match m {
                Message::Assistant { text, .. } if !text.trim().is_empty() => Some(text.clone()),
                _ => None,
            });
            let answer = match partial {
                Some(p) => format!("{p}\n\n[Note: subagent terminated: {e:#}]"),
                None => format!("failed: {e:#}"),
            };
            child_ctx.emit(&SubagentEnd(answer.clone()));
            Ok(SubagentReport {
                prompt: prompt.to_string(),
                role,
                answer,
                steps_taken,
                tools_called,
                success: false,
            })
        }
    }
}

fn subagent_label(role: SubagentRole, prompt: &str) -> String {
    let compact: String = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = compact.chars();
    let summary: String = chars.by_ref().take(80).collect();
    let summary = if chars.next().is_some() {
        format!("{summary}…")
    } else {
        summary
    };
    if summary.is_empty() {
        role.as_str().to_string()
    } else {
        format!("{}: {}", role.as_str(), summary)
    }
}

/// The model-facing delegation tool.
pub struct SubagentTool {
    pub root: PathBuf,
    pub llm: Arc<dyn Llm>,
    pub landlock_enabled: bool,
    pub cancel_token: Option<CancelToken>,
    pub parent_ctx: Option<Context>,
}

impl Tool for SubagentTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "subagent".into(),
            description: "Delegate a research, search, or isolated investigation subtask to a read-only subagent with a fresh context window. You can invoke multiple `subagent` calls in a single turn and Keel runs them in parallel.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Specific question or investigation task for the subagent to solve."
                    },
                    "role": {
                        "type": "string",
                        "enum": ["researcher", "navigator", "auditor"],
                        "description": "Subagent specialty: 'researcher' (default), 'navigator' (architectural layout and references), or 'auditor' (security/bug review)."
                    },
                    "max_steps": {
                        "type": "integer",
                        "description": "Maximum tool steps for the subagent (default: 8, max: 15)."
                    }
                },
                "required": ["prompt"]
            }),
        }
    }

    fn mutating(&self) -> bool {
        false // Subagent is enforced read-only
    }

    fn run(&self, a: &Value) -> Result<String> {
        let prompt = a["prompt"]
            .as_str()
            .context("missing string argument `prompt` for subagent")?;
        let role = a
            .get("role")
            .and_then(|r| r.as_str())
            .map(SubagentRole::from_str_lossy)
            .unwrap_or(SubagentRole::Researcher);
        let max_steps = a["max_steps"].as_u64().unwrap_or(8).clamp(1, 15) as usize;
        let label = subagent_label(role, prompt);
        if let Some(ref parent) = self.parent_ctx {
            parent.emit(&SubagentStart(label.clone()));
        }

        let res = run_subagent(
            &self.root,
            self.llm.clone(),
            prompt,
            role,
            max_steps,
            self.landlock_enabled,
            self.cancel_token.clone(),
        );
        if let Some(ref parent) = self.parent_ctx {
            parent.emit(&SubagentEnd(label));
        }
        let rep = res?;

        if rep.success {
            Ok(format!(
                "[subagent {:?} response - {} steps, tools: {:?}]\n{}",
                rep.role, rep.steps_taken, rep.tools_called, rep.answer
            ))
        } else {
            Ok(format!("[subagent failed: {}]", rep.answer))
        }
    }
}

/// Plugin mounting [`SubagentTool`] into the kernel's [`ToolRegistry`].
pub struct SubagentPlugin {
    pub root: PathBuf,
    pub landlock_enabled: bool,
}

impl Plugin for SubagentPlugin {
    fn name(&self) -> &str {
        "subagent"
    }

    fn apply(&self, scope: &mut Scope) {
        let llm = scope
            .context()
            .service::<SubagentLlm>()
            .map(|s| s.0.clone())
            .or_else(|| {
                scope
                    .context()
                    .service::<Arc<dyn Llm>>()
                    .map(|l| (*l).clone())
            });
        let Some(llm) = llm else {
            return;
        };
        let reg = scope
            .context()
            .service::<ToolRegistry>()
            .map(|r| (*r).clone())
            .unwrap_or_default();
        let cancel = scope
            .context()
            .service::<CancelToken>()
            .map(|c| (*c).clone());

        reg.register(Arc::new(SubagentTool {
            root: self.root.clone(),
            llm,
            landlock_enabled: self.landlock_enabled,
            cancel_token: cancel,
            parent_ctx: Some(scope.context().clone()),
        }));
        scope.provide(reg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct ScriptLlm(Mutex<Vec<Message>>);
    impl Llm for ScriptLlm {
        fn complete(&self, _: &[Message], _: &[crate::ToolSpec]) -> Result<Message> {
            Ok(self.0.lock().unwrap().remove(0))
        }
    }

    #[test]
    fn subagent_runs_isolated_and_returns_summary() {
        let root = std::env::temp_dir();
        let llm: Arc<dyn Llm> = Arc::new(ScriptLlm(Mutex::new(vec![Message::Assistant {
            text: "found the secret number 42".into(),
            tool_calls: vec![],
        }])));

        let tool = SubagentTool {
            root,
            llm,
            landlock_enabled: false,
            cancel_token: None,
            parent_ctx: None,
        };

        let out = tool.run(&json!({"prompt": "find the secret"})).unwrap();
        assert!(out.contains("[subagent"));
        assert!(out.contains("found the secret number 42"));
    }

    #[test]
    fn subagent_role_system_prompts_and_reports() {
        let root = Path::new("/tmp/keel_test_workspace");
        assert!(SubagentRole::Researcher
            .system_prompt(root)
            .contains("expert research subagent"));
        assert!(SubagentRole::Navigator
            .system_prompt(root)
            .contains("expert codebase navigation subagent"));
        assert!(SubagentRole::Auditor
            .system_prompt(root)
            .contains("security and reliability"));

        assert_eq!(
            SubagentRole::from_str_lossy("navigator"),
            SubagentRole::Navigator
        );
        assert_eq!(SubagentRole::from_str_lossy("audit"), SubagentRole::Auditor);
        assert_eq!(
            SubagentRole::from_str_lossy("unknown"),
            SubagentRole::Researcher
        );
        assert_eq!(
            "navigator".parse::<SubagentRole>().unwrap(),
            SubagentRole::Navigator
        );
    }

    #[test]
    fn run_subagent_captures_structured_report() {
        let tmp = std::env::temp_dir().join(format!("keel-subagent-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let llm: Arc<dyn Llm> = Arc::new(ScriptLlm(Mutex::new(vec![
            Message::Assistant {
                text: "Checking files".into(),
                tool_calls: vec![crate::ToolCall {
                    id: "c1".into(),
                    name: "list_dir".into(),
                    args: json!({"path": "."}),
                }],
            },
            Message::Assistant {
                text: "Directory is clean and verified.".into(),
                tool_calls: vec![],
            },
        ])));

        let rep = run_subagent(
            &tmp,
            llm,
            "Inspect root dir",
            SubagentRole::Navigator,
            5,
            false,
            None,
        )
        .unwrap();

        assert_eq!(rep.prompt, "Inspect root dir");
        assert_eq!(rep.role, SubagentRole::Navigator);
        assert!(rep.success);
        assert_eq!(rep.steps_taken, 2);
        assert_eq!(rep.tools_called, vec!["list_dir"]);
        assert!(rep.answer.contains("Directory is clean and verified."));

        let _ = std::fs::remove_dir_all(tmp);
    }

    #[test]
    fn subagent_prompt_length_bound_and_cancellation() {
        let tmp = std::env::temp_dir().join(format!("keel-subagent-cancel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let llm: Arc<dyn Llm> = Arc::new(ScriptLlm(Mutex::new(vec![])));

        // 1. Oversized prompt is rejected
        let huge_prompt = "x".repeat(MAX_SUBAGENT_PROMPT_CHARS + 10);
        let err = run_subagent(
            &tmp,
            llm.clone(),
            &huge_prompt,
            SubagentRole::Researcher,
            5,
            false,
            None,
        );
        assert!(err.is_err());
        assert!(err.unwrap_err().to_string().contains("exceeds"));

        // 2. Cancellation stops subagent immediately
        let cancel = CancelToken::new();
        cancel.cancel();
        let res = run_subagent(
            &tmp,
            llm,
            "Valid prompt",
            SubagentRole::Researcher,
            5,
            false,
            Some(cancel),
        );
        let rep = res.expect("run_subagent returns structured report on agent error");
        assert!(!rep.success);
        assert!(rep.answer.contains("cancelled"));

        let _ = std::fs::remove_dir_all(tmp);
    }

    #[test]
    fn parallel_subagents_run_concurrently_on_dedicated_worker_llm() {
        use crate::ToolCall;
        use std::sync::Barrier;

        struct WorkerBarrierLlm(Arc<Barrier>);
        impl Llm for WorkerBarrierLlm {
            fn complete(&self, messages: &[Message], _: &[crate::ToolSpec]) -> Result<Message> {
                // Deadlocks unless all 3 subagent calls execute concurrently.
                self.0.wait();
                let user = messages
                    .iter()
                    .rev()
                    .find_map(|m| match m {
                        Message::User { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .unwrap_or("");
                Ok(Message::Assistant {
                    text: format!("worker:{user}"),
                    tool_calls: vec![],
                })
            }
        }

        let parent_llm: Arc<dyn Llm> = Arc::new(ScriptLlm(Mutex::new(vec![
            Message::Assistant {
                text: String::new(),
                tool_calls: vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "subagent".into(),
                        args: json!({"prompt": "alpha", "role": "researcher"}),
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "subagent".into(),
                        args: json!({"prompt": "beta", "role": "navigator"}),
                    },
                    ToolCall {
                        id: "c3".into(),
                        name: "subagent".into(),
                        args: json!({"prompt": "gamma", "role": "auditor"}),
                    },
                ],
            },
            Message::Assistant {
                text: "synthesized".into(),
                tool_calls: vec![],
            },
        ])));

        let root = std::env::temp_dir().join(format!("keel-par-sub-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let ctx = Context::new();
        let _p_llm = ctx.mount(&LlmPlugin(parent_llm));
        let _p_worker = ctx.mount(&SubagentLlmPlugin(Arc::new(WorkerBarrierLlm(Arc::new(
            Barrier::new(3),
        )))));
        let _p_app = ctx.mount(&ApproverPlugin(Arc::new(ReadOnly)));
        let _p_log = ctx.mount(&SessionLogPlugin(SessionLog::none()));
        let _p_sub = ctx.mount(&SubagentPlugin {
            root: root.clone(),
            landlock_enabled: false,
        });

        let mut history = Vec::new();
        let ans = Agent::run_from_context(&ctx, &mut history, "investigate", 5).unwrap();
        assert_eq!(ans, "synthesized");
        let tool_msgs: Vec<String> = history
            .iter()
            .filter_map(|m| match m {
                Message::Tool { content, .. } => Some(content.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(tool_msgs.len(), 3);
        assert!(tool_msgs[0].contains("worker:alpha"));
        assert!(tool_msgs[1].contains("worker:beta"));
        assert!(tool_msgs[2].contains("worker:gamma"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn subagent_plugin_emits_parent_lifecycle_events() {
        struct Collector(Arc<Mutex<Vec<(String, String)>>>);
        impl Plugin for Collector {
            fn name(&self) -> &str {
                "test-subagent-collector"
            }
            fn apply(&self, s: &mut Scope) {
                let starts = self.0.clone();
                s.on::<SubagentStart, _>(move |ev| {
                    starts.lock().unwrap().push(("start".into(), ev.0.clone()));
                });
                let ends = self.0.clone();
                s.on::<SubagentEnd, _>(move |ev| {
                    ends.lock().unwrap().push(("end".into(), ev.0.clone()));
                });
            }
        }

        let llm: Arc<dyn Llm> = Arc::new(ScriptLlm(Mutex::new(vec![
            Message::Assistant {
                text: String::new(),
                tool_calls: vec![crate::ToolCall {
                    id: "sub-1".into(),
                    name: "subagent".into(),
                    args: json!({"prompt": "inspect   auth\nflow", "role": "auditor"}),
                }],
            },
            Message::Assistant {
                text: "checked auth".into(),
                tool_calls: vec![],
            },
            Message::Assistant {
                text: "all good".into(),
                tool_calls: vec![],
            },
        ])));

        let root = std::env::temp_dir().join(format!("keel-sub-ev-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let events = Arc::new(Mutex::new(Vec::new()));
        let ctx = Context::new();
        let _p_col = ctx.mount(&Collector(events.clone()));
        let _p_llm = ctx.mount(&LlmPlugin(llm));
        let _p_app = ctx.mount(&ApproverPlugin(Arc::new(ReadOnly)));
        let _p_log = ctx.mount(&SessionLogPlugin(SessionLog::none()));
        let _p_sub = ctx.mount(&SubagentPlugin {
            root: root.clone(),
            landlock_enabled: false,
        });

        let mut history = Vec::new();
        let ans = Agent::run_from_context(&ctx, &mut history, "audit auth", 4).unwrap();
        assert_eq!(ans, "all good");

        let recorded = events.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![
                ("start".into(), "auditor: inspect auth flow".into()),
                ("end".into(), "auditor: inspect auth flow".into()),
            ]
        );
        let _ = std::fs::remove_dir_all(root);
    }
}
