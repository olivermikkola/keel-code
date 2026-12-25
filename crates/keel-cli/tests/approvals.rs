use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn check_decision(allow: bool) {
    let root =
        std::env::temp_dir().join(format!("keel-approval-wire-{}-{allow}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        for round in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse::<usize>().unwrap();
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let delta = if round == 0 {
                json!({"tool_calls":[{"index":0,"id":"call-proof","function":{"name":"shell","arguments":"{\"command\":\"printf approved > approval-marker.txt\"}"}}]})
            } else {
                json!({"content":"Finished."})
            };
            let body = format!(
                "data: {}\n\ndata: [DONE]\n\n",
                json!({"choices":[{"delta":delta}]})
            );
            write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
            stream.flush().unwrap();
        }
    });
    let child = Command::new(env!("CARGO_BIN_EXE_keel"))
        .args(["run", "--json", "--safety-mode", "standard", "--root"])
        .arg(&root)
        .arg("--log")
        .arg(root.join("session.jsonl"))
        .args([
            "--model",
            "approval-test",
            "--api-key",
            "test-only-placeholder",
            "--base-url",
            &format!("http://{address}/v1"),
            "Run the requested test tool",
        ])
        // The fake server scripts exactly two chat calls; skip the
        // context-window probe so it gets no extra GET requests.
        .env("KEEL_MAX_CONTEXT_TOKENS", "16384")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut child = ChildGuard(child);
    let stdout = child.0.stdout.take().unwrap();
    let stderr = child.0.stderr.take().unwrap();
    let stderr_reader = std::thread::spawn(move || {
        let mut text = String::new();
        BufReader::new(stderr).read_to_string(&mut text).unwrap();
        text
    });
    let (tx, rx) = mpsc::channel();
    let output_reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line.unwrap()).is_err() {
                break;
            }
        }
    });
    let mut events = Vec::<Value>::new();
    loop {
        let line = rx
            .recv_timeout(Duration::from_secs(15))
            .expect("native approval request was not emitted before waiting for input");
        let event: Value = serde_json::from_str(&line).unwrap();
        let requested = event["type"] == "approval_request";
        events.push(event);
        if requested {
            break;
        }
    }
    assert_eq!(events[0]["approval_protocol"], "stdio-line-v1");
    let request = events.last().unwrap();
    assert_eq!(request["tool"], "shell");
    assert_eq!(request["tool_call_id"], "call-proof");
    assert!(events
        .iter()
        .any(|e| e["type"] == "tool_call" && e["id"] == "call-proof"));
    assert!(
        !root.join("approval-marker.txt").exists(),
        "tool executed before parent approval"
    );
    let mut stdin = child.0.stdin.take().unwrap();
    writeln!(stdin, "{}", if allow { "allow" } else { "deny" }).unwrap();
    drop(stdin);
    loop {
        let line = rx
            .recv_timeout(Duration::from_secs(15))
            .expect("turn did not finish after approval response");
        let event: Value = serde_json::from_str(&line).unwrap();
        let done = event["type"] == "done";
        events.push(event);
        if done {
            break;
        }
    }
    let status = child.0.wait().unwrap();
    output_reader.join().unwrap();
    let stderr = stderr_reader.join().unwrap();
    assert!(status.success(), "{stderr}");
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "approval_request")
            .count(),
        1
    );
    assert_eq!(
        root.join("approval-marker.txt").exists(),
        allow,
        "decision was not enforced"
    );
    server.join().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}
#[test]
fn native_json_approval_blocks_execution_and_honors_allow_and_deny() {
    check_decision(false);
    check_decision(true);
}

#[test]
fn acp_stdio_session_streams_updates_and_honors_permissions() {
    let root = std::env::temp_dir().join(format!("keel-acp-stdio-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        for round in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse::<usize>().unwrap();
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let delta = if round == 0 {
                json!({"tool_calls":[{"index":0,"id":"call-acp-1","function":{"name":"shell","arguments":"{\"command\":\"printf acp-ok > acp-marker.txt\"}"}}]})
            } else {
                json!({"content":"ACP done."})
            };
            let body = format!(
                "data: {}\n\ndata: [DONE]\n\n",
                json!({"choices":[{"delta":delta}]})
            );
            write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
            stream.flush().unwrap();
        }
    });

    let log_path = root.join("acp-session.jsonl");
    let child = Command::new(env!("CARGO_BIN_EXE_keel"))
        .args(["--acp", "--safety-mode", "standard", "--root"])
        .arg(&root)
        .arg("--log")
        .arg(&log_path)
        .args([
            "--model",
            "acp-test",
            "--api-key",
            "test-only-placeholder",
            "--base-url",
            &format!("http://{address}/v1"),
        ])
        .env("KEEL_MAX_CONTEXT_TOKENS", "16384")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut child = ChildGuard(child);
    let mut stdin = child.0.stdin.take().unwrap();
    let stdout = child.0.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    let output_reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line.unwrap()).is_err() {
                break;
            }
        }
    });

    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}})
    )
    .unwrap();
    let init: Value =
        serde_json::from_str(&rx.recv_timeout(Duration::from_secs(10)).unwrap()).unwrap();
    assert_eq!(init["id"], 1);
    assert_eq!(init["result"]["agentInfo"]["name"], "keel");
    assert!(init["result"]["_meta"]["keel"]["sandbox"].is_string());

    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{}})
    )
    .unwrap();
    let new_sess: Value =
        serde_json::from_str(&rx.recv_timeout(Duration::from_secs(10)).unwrap()).unwrap();
    let sid = new_sess["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(sid.starts_with("acp_"));

    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":"Run the test command"}]}})
    )
    .unwrap();

    let mut updates = Vec::new();
    let mut perm_handled = false;
    loop {
        let msg: Value =
            serde_json::from_str(&rx.recv_timeout(Duration::from_secs(15)).unwrap()).unwrap();
        if msg["method"] == "session/request_permission" {
            assert!(!root.join("acp-marker.txt").exists());
            let perm_id = msg["id"].clone();
            writeln!(
                stdin,
                "{}",
                json!({"jsonrpc":"2.0","id":perm_id,"result":{"outcome":{"outcome":"selected","optionId":"allow_once"}}})
            )
            .unwrap();
            perm_handled = true;
        } else if msg["method"] == "session/update" {
            updates.push(msg);
        } else if msg["id"] == 3 {
            assert_eq!(msg["result"]["stopReason"], "end_turn");
            break;
        }
    }
    drop(stdin);
    let status = child.0.wait().unwrap();
    output_reader.join().unwrap();
    assert!(status.success());
    assert!(perm_handled, "ACP permission request was not sent");
    assert!(root.join("acp-marker.txt").exists());
    assert!(updates
        .iter()
        .any(|u| u["params"]["update"]["sessionUpdate"] == "agent_message_chunk"));
    assert!(
        updates
            .iter()
            .any(|u| u["params"]["update"]["sessionUpdate"] == "turn_summary"
                && u["params"]["update"]["summary"]["tool_calls"].is_u64()),
        "expected ACP turn_summary update with tool_calls count"
    );
    assert!(
        log_path.exists(),
        "fallback JSONL session log was not written"
    );
    server.join().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn json_and_acp_emit_subagent_lifecycle_events() {
    fn spawn_subagent_mock_server() -> (std::net::SocketAddr, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            for round in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut length = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse::<usize>().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let delta = match round {
                    0 => {
                        json!({"tool_calls":[{"index":0,"id":"call-sub-1","function":{"name":"subagent","arguments":"{\"prompt\":\"inspect auth\",\"role\":\"researcher\"}"}}]})
                    }
                    1 => json!({"content":"auth looks solid"}),
                    _ => json!({"content":"Parent done."}),
                };
                let sse = format!(
                    "data: {}\n\ndata: [DONE]\n\n",
                    json!({"choices":[{"delta":delta}]})
                );
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len()
                )
                .unwrap();
                stream.flush().unwrap();
            }
        });
        (address, handle)
    }

    // 1. Verify `keel run --json` emits subagent_start and subagent_end.
    let root = std::env::temp_dir().join(format!("keel-subagent-json-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let (addr, server) = spawn_subagent_mock_server();
    let out = Command::new(env!("CARGO_BIN_EXE_keel"))
        .args(["run", "--json", "--root"])
        .arg(&root)
        .args([
            "--model",
            "sub-test",
            "--api-key",
            "test-only-placeholder",
            "--base-url",
            &format!("http://{addr}/v1"),
            "check auth",
        ])
        .env("KEEL_MAX_CONTEXT_TOKENS", "16384")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let events: Vec<Value> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "subagent_start" && e["label"] == "researcher: inspect auth"),
        "expected subagent_start in NDJSON: {events:?}"
    );
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "subagent_end" && e["label"] == "researcher: inspect auth"),
        "expected subagent_end in NDJSON: {events:?}"
    );
    server.join().unwrap();
    std::fs::remove_dir_all(root).unwrap();

    // 2. Verify `keel --acp` emits subagent_start and subagent_end updates.
    let root = std::env::temp_dir().join(format!("keel-subagent-acp-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let (addr, server) = spawn_subagent_mock_server();
    let child = Command::new(env!("CARGO_BIN_EXE_keel"))
        .args(["--acp", "--root"])
        .arg(&root)
        .args([
            "--model",
            "sub-test",
            "--api-key",
            "test-only-placeholder",
            "--base-url",
            &format!("http://{addr}/v1"),
        ])
        .env("KEEL_MAX_CONTEXT_TOKENS", "16384")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut child = ChildGuard(child);
    let mut stdin = child.0.stdin.take().unwrap();
    let stdout = child.0.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line.unwrap()).is_err() {
                break;
            }
        }
    });
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}})
    )
    .unwrap();
    let _ = rx.recv_timeout(Duration::from_secs(10)).unwrap();
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{}})
    )
    .unwrap();
    let new_sess: Value =
        serde_json::from_str(&rx.recv_timeout(Duration::from_secs(10)).unwrap()).unwrap();
    let sid = new_sess["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_string();
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":"check auth"}]}})
    )
    .unwrap();
    let mut updates = Vec::new();
    loop {
        let msg: Value =
            serde_json::from_str(&rx.recv_timeout(Duration::from_secs(15)).unwrap()).unwrap();
        if msg["method"] == "session/update" {
            updates.push(msg);
        } else if msg["id"] == 3 {
            assert_eq!(msg["result"]["stopReason"], "end_turn");
            break;
        }
    }
    drop(stdin);
    let status = child.0.wait().unwrap();
    reader.join().unwrap();
    assert!(status.success());
    assert!(
        updates.iter().any(|u| {
            u["params"]["update"]["sessionUpdate"] == "subagent_start"
                && u["params"]["update"]["label"] == "researcher: inspect auth"
        }),
        "expected ACP subagent_start: {updates:?}"
    );
    assert!(
        updates.iter().any(|u| {
            u["params"]["update"]["sessionUpdate"] == "subagent_end"
                && u["params"]["update"]["label"] == "researcher: inspect auth"
        }),
        "expected ACP subagent_end: {updates:?}"
    );
    server.join().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn acp_home_probe_session_cwd_and_spec_diff_fields() {
    let base = std::env::temp_dir().join(format!("keel-acp-compat-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let (home, project, other) = (base.join("home"), base.join("project"), base.join("other"));
    for d in [&home, &project, &other] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(project.join("existing.txt"), "v1\n").unwrap();
    let spawn_acp = |args: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_keel"));
        c.arg("--acp")
            .args(args)
            .current_dir(&home)
            .env("HOME", &home)
            .env("KEEL_MAX_CONTEXT_TOKENS", "16384")
            .env_remove("KEEL_BASE_URL")
            .env_remove("KEEL_MODEL")
            .env_remove("KEEL_API_KEY")
            .env_remove("DEEPSEEK_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut guard = ChildGuard(c.spawn().unwrap());
        let stdin = guard.0.stdin.take().unwrap();
        let stdout = BufReader::new(guard.0.stdout.take().unwrap()).lines();
        (guard, stdin, stdout)
    };

    // 1. Bare `keel --acp` probe from $HOME without model config answers initialize + session/new,
    // writes no probe session logs, and still refuses to prompt inside $HOME.
    let (mut probe, mut p_in, mut p_out) = spawn_acp(&[]);
    let mut rpc = |msg: Value| -> Value {
        writeln!(p_in, "{msg}").unwrap();
        serde_json::from_str(&p_out.next().unwrap().unwrap()).unwrap()
    };
    let init =
        rpc(json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":2}}));
    assert_eq!(init["result"]["protocolVersion"], 1);
    let h_sid = rpc(json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":home}}))
        ["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(!home.join(".keel/sessions").exists());
    let refused = rpc(
        json!({"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":h_sid,"prompt":[{"type":"text","text":"hi"}]}}),
    );
    assert_eq!(refused["error"]["code"], -32000);
    assert!(refused["error"]["message"]
        .as_str()
        .unwrap_or("")
        .contains("refusing to use"));
    drop(p_in);
    assert!(probe.0.wait().unwrap().success());

    // 2. Starting from $HOME with params.cwd pointing at a project writes inside that project,
    // emits ACP-spec diff fields (oldText/newText) plus backward-compat diff, rejects cwd mismatch,
    // and accepts empty cwd (Keel Desktop).
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        for delta in [
            json!({"tool_calls":[{"index":0,"id":"c1","function":{"name":"write_file","arguments":"{\"path\":\"hello.txt\",\"content\":\"v1\\n\"}"}}]}),
            json!({"tool_calls":[{"index":0,"id":"c2","function":{"name":"edit_file","arguments":"{\"path\":\"existing.txt\",\"old\":\"v1\",\"new\":\"v2\"}"}}]}),
            json!({"content":"done"}),
        ] {
            let (mut stream, _) = listener.accept().unwrap();
            let mut r = BufReader::new(stream.try_clone().unwrap());
            let mut len = 0usize;
            let mut line = String::new();
            while r.read_line(&mut line).unwrap() > 0 && line != "\r\n" {
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap();
                }
                line.clear();
            }
            r.read_exact(&mut vec![0; len]).unwrap();
            let sse = format!(
                "data: {}\n\ndata: [DONE]\n\n",
                json!({"choices":[{"delta":delta}]})
            );
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}", sse.len()).unwrap();
        }
    });

    let url = format!("http://{address}/v1");
    let (mut child, mut c_in, mut c_out) = spawn_acp(&[
        "--model",
        "acp-diff",
        "--api-key",
        "test-only",
        "--base-url",
        &url,
    ]);
    let mut read_msg =
        || -> Value { serde_json::from_str(&c_out.next().unwrap().unwrap()).unwrap() };

    writeln!(
        c_in,
        "{}",
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}})
    )
    .unwrap();
    let _ = read_msg();
    writeln!(
        c_in,
        "{}",
        json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":project}})
    )
    .unwrap();
    let sid = read_msg()["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_string();
    writeln!(c_in, "{}", json!({"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":sid,"prompt":[{"type":"text","text":"edit"}]}})).unwrap();

    let mut diffs = Vec::new();
    loop {
        let msg = read_msg();
        if msg["method"] == "session/update" {
            if let Some(arr) = msg["params"]["update"]["content"].as_array() {
                diffs.extend(arr.iter().filter(|i| i["type"] == "diff").cloned());
            }
        } else if msg["id"] == 3 {
            assert_eq!(msg["result"]["stopReason"], "end_turn");
            break;
        }
    }
    assert_eq!(
        std::fs::read_to_string(project.join("hello.txt")).unwrap(),
        "v1\n"
    );
    assert_eq!(
        std::fs::read_to_string(project.join("existing.txt")).unwrap(),
        "v2\n"
    );
    assert_eq!(diffs.len(), 2, "expected 2 diff updates: {diffs:?}");
    assert!(diffs[0]["oldText"].is_null());
    assert_eq!(diffs[0]["newText"], "v1\n");
    assert!(diffs[0]["diff"].as_str().unwrap().contains("+v1"));
    assert_eq!(diffs[1]["oldText"], "v1\n");
    assert_eq!(diffs[1]["newText"], "v2\n");
    assert!(diffs[1]["diff"].as_str().unwrap().contains("+v2"));

    writeln!(
        c_in,
        "{}",
        json!({"jsonrpc":"2.0","id":4,"method":"session/new","params":{"cwd":other}})
    )
    .unwrap();
    assert_eq!(read_msg()["error"]["code"], -32000);
    writeln!(
        c_in,
        "{}",
        json!({"jsonrpc":"2.0","id":5,"method":"session/new","params":{"cwd":""}})
    )
    .unwrap();
    assert!(read_msg()["result"]["sessionId"].is_string());

    drop(c_in);
    assert!(child.0.wait().unwrap().success());
    server.join().unwrap();
    let _ = std::fs::remove_dir_all(base);
}
