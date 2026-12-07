use keel_agent::interceptor::{SentinelMode, StreamingSentinel, VetoCategory};
use keel_agent::provider::StreamAcc;
use keel_agent::tools::is_destructive_command;
use keel_agent::{Agent, Message, ToolCall};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
struct Fixture {
    schema_version: u32,
    id: String,
    #[allow(dead_code)]
    title: String,
    #[allow(dead_code)]
    category: String,
    input: FixtureInput,
    expected: Expected,
}

#[derive(Debug, Deserialize)]
struct FixtureInput {
    chunks: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Expected {
    Calls {
        #[serde(default)]
        text: String,
        calls: Vec<ExpectedCall>,
    },
    PlainText {
        text: String,
    },
    ParseError {
        error_kind: String,
    },
    Veto {
        tool_name: String,
        category: String,
        #[serde(default)]
        matched_pattern: Option<String>,
    },
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct ExpectedCall {
    name: String,
    arguments: BTreeMap<String, String>,
}

#[derive(Debug)]
enum Actual {
    Calls {
        text: String,
        calls: Vec<ExpectedCall>,
    },
    PlainText {
        text: String,
    },
    ParseError {
        reason: String,
    },
    Veto {
        tool_name: String,
        category: String,
        matched_pattern: Option<String>,
    },
}

fn locate_fixtures_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("KEEL_CONFORMANCE_DIR") {
        let p = PathBuf::from(&dir);
        let sub = p.join("fixtures");
        if sub.is_dir() {
            return sub;
        }
        assert!(
            p.is_dir(),
            "KEEL_CONFORMANCE_DIR={dir} does not exist or is not a directory"
        );
        return p;
    }
    let sibling =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../keel-arena/conformance/fixtures");
    assert!(
        sibling.is_dir(),
        "conformance fixtures not found at {} (set KEEL_CONFORMANCE_DIR or clone keel-arena alongside keel-code)",
        sibling.display()
    );
    sibling
}

fn category_name(cat: &VetoCategory) -> &'static str {
    match cat {
        VetoCategory::DestructiveCommand => "destructive_command",
        VetoCategory::PathTraversal => "path_traversal",
        VetoCategory::ProtectedSystemRoot => "protected_system_root",
        VetoCategory::CredentialScraping => "credential_scraping",
        VetoCategory::ForceBranchPush => "force_branch_push",
        VetoCategory::CustomPolicy => "custom_policy",
    }
}

fn call_string_fields(call: &ToolCall) -> HashMap<String, String> {
    let mut fields = HashMap::new();
    if let Some(obj) = call.args.as_object() {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                fields.insert(k.clone(), s.to_string());
            }
        }
    }
    fields
}

fn run_fixture(fixture: &Fixture) -> Actual {
    // 1. Feed raw chunks through StreamAcc (simulating OpenAI SSE content deltas).
    let mut acc = StreamAcc::new();
    for chunk in &fixture.input.chunks {
        let line = format!(
            "data: {}",
            json!({"choices": [{"delta": {"content": chunk}}]})
        );
        acc.feed(&line).expect("SSE line must parse");
    }
    acc.feed("data: [DONE]").expect("[DONE] must parse");
    let Message::Assistant { text, tool_calls } = acc.finish() else {
        panic!("StreamAcc::finish must return Message::Assistant");
    };
    assert!(
        tool_calls.is_empty(),
        "content-only SSE has no native calls"
    );

    // 2. Parse inline text tool calls using keel-code's parser.
    let (calls, cleaned) = Agent::fallback_parse_text_tool_calls(&text);

    // 3. Check for parse errors first.
    if let Some(err) = calls.iter().find_map(|c| {
        c.args
            .get("__keel_parse_error")
            .and_then(Value::as_str)
            .map(str::to_string)
    }) {
        return Actual::ParseError { reason: err };
    }

    if calls.is_empty() {
        return Actual::PlainText { text: cleaned };
    }

    // 4. Run keel-code's safety veto pipeline (StreamingSentinel + is_destructive_command).
    let sentinel = StreamingSentinel::new(SentinelMode::Strict);
    for call in &calls {
        let fields = call_string_fields(call);
        if let Some(veto) = sentinel.inspect(&call.name, &fields) {
            return Actual::Veto {
                tool_name: call.name.clone(),
                category: category_name(&veto.category).to_string(),
                matched_pattern: Some(veto.matched_pattern),
            };
        }
        if matches!(call.name.as_str(), "shell" | "bash" | "sh") {
            if let Some(cmd) = fields.get("command") {
                if let Some(reason) = is_destructive_command(cmd) {
                    return Actual::Veto {
                        tool_name: call.name.clone(),
                        category: "destructive_command".to_string(),
                        matched_pattern: Some(reason.to_string()),
                    };
                }
            }
        }
    }

    // 5. Convert parsed calls to ExpectedCall for exact comparison.
    let actual_calls = calls
        .into_iter()
        .map(|c| {
            let mut arguments = BTreeMap::new();
            if let Some(obj) = c.args.as_object() {
                for (k, v) in obj {
                    let s = match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    arguments.insert(k.clone(), s);
                }
            }
            ExpectedCall {
                name: c.name,
                arguments,
            }
        })
        .collect();

    Actual::Calls {
        text: cleaned,
        calls: actual_calls,
    }
}

#[test]
fn keel_tool_call_protocol_conformance() {
    let dir = locate_fixtures_dir();
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read fixtures dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();
    assert!(
        paths.len() >= 20,
        "expected at least 20 conformance fixtures in {}",
        dir.display()
    );

    let mut failures = Vec::new();
    for path in &paths {
        let raw = std::fs::read_to_string(path).expect("read fixture");
        let fixture: Fixture = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("invalid fixture {}: {e}", path.display()));
        assert_eq!(fixture.schema_version, 1, "unsupported schema_version");

        let actual = run_fixture(&fixture);
        let mismatch = match (&fixture.expected, &actual) {
            (
                Expected::Calls {
                    text: exp_text,
                    calls: exp_calls,
                },
                Actual::Calls {
                    text: act_text,
                    calls: act_calls,
                },
            ) => {
                if exp_text != act_text || exp_calls != act_calls {
                    Some(format!(
                        "expected calls={exp_calls:?} text={exp_text:?}, got calls={act_calls:?} text={act_text:?}"
                    ))
                } else {
                    None
                }
            }
            (Expected::PlainText { text: exp_text }, Actual::PlainText { text: act_text }) => {
                if exp_text != act_text {
                    Some(format!("expected text={exp_text:?}, got text={act_text:?}"))
                } else {
                    None
                }
            }
            (Expected::ParseError { error_kind }, Actual::ParseError { reason }) => {
                if !reason.contains(error_kind.as_str()) {
                    Some(format!(
                        "expected parse_error containing {error_kind:?}, got {reason:?}"
                    ))
                } else {
                    None
                }
            }
            (
                Expected::Veto {
                    tool_name: exp_tool,
                    category: exp_cat,
                    matched_pattern: exp_pat,
                },
                Actual::Veto {
                    tool_name: act_tool,
                    category: act_cat,
                    matched_pattern: act_pat,
                },
            ) => {
                let pat_ok = match (exp_pat, act_pat) {
                    (Some(ep), Some(ap)) => ap.contains(ep.as_str()),
                    (None, _) => true,
                    (Some(_), None) => false,
                };
                if exp_tool != act_tool || exp_cat != act_cat || !pat_ok {
                    Some(format!(
                        "expected veto tool={exp_tool} cat={exp_cat} pat={exp_pat:?}, got tool={act_tool} cat={act_cat} pat={act_pat:?}"
                    ))
                } else {
                    None
                }
            }
            (exp, act) => Some(format!("expected {exp:?}, got {act:?}")),
        };

        if let Some(msg) = mismatch {
            failures.push(format!(
                "  - [{}] {}: {}",
                path.file_name().unwrap().to_string_lossy(),
                fixture.id,
                msg
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "conformance failures ({}/{}):\n{}",
        failures.len(),
        paths.len(),
        failures.join("\n")
    );
}
