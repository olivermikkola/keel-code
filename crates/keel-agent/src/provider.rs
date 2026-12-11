//! OpenAI-compatible chat-completions provider. Works with OpenAI, DeepSeek,
//! OmniRoute, llama.cpp server, OpenRouter and anything else speaking the same API.

use crate::{Chunk, Llm, Message, ToolCall, ToolSpec};
use anyhow::{Context as _, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};

/// Returned by [`Llm::complete_streaming`] when the streaming security sentinel
/// cuts a response stream early on a disallowed tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingSentinelVetoError {
    pub tool_name: String,
    pub reason: String,
}

impl std::fmt::Display for StreamingSentinelVetoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Streaming security sentinel vetoed `{}`: {}",
            self.tool_name, self.reason
        )
    }
}

impl std::error::Error for StreamingSentinelVetoError {}

pub struct OpenAiCompat {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    /// Qwen-style chat-template switch (`enable_thinking`). None = server default.
    pub enable_thinking: Option<bool>,
    /// Cap on hidden reasoning tokens per reply (llama.cpp
    /// `thinking_budget_tokens`). Local models can think for many minutes
    /// before acting; past the cap the server closes the thought and the
    /// model answers. `None` = no cap.
    pub thinking_budget: Option<u32>,
    pub sentinel: Option<std::sync::Arc<crate::interceptor::StreamingSentinel>>,
    pub prewarm: Option<std::sync::Arc<crate::interceptor::PrewarmEngine>>,
    /// The run's cancel token. Checked after every streamed line, so a cancel
    /// (ACP `session/cancel`, Ctrl-C) stops reading at once and dropping the
    /// response closes the connection, which stops the server generating.
    pub cancel: Option<crate::CancelToken>,
}

impl OpenAiCompat {
    pub fn deepseek(api_key: String) -> Self {
        Self {
            base_url: "https://api.deepseek.com".into(),
            api_key: Some(api_key),
            model: "deepseek-chat".into(),
            enable_thinking: None,
            thinking_budget: None,
            sentinel: None,
            prewarm: None,
            cancel: None,
        }
    }

    pub fn with_sentinel(
        mut self,
        sentinel: std::sync::Arc<crate::interceptor::StreamingSentinel>,
    ) -> Self {
        self.sentinel = Some(sentinel);
        self
    }

    pub fn with_prewarm(
        mut self,
        prewarm: std::sync::Arc<crate::interceptor::PrewarmEngine>,
    ) -> Self {
        self.prewarm = Some(prewarm);
        self
    }
}

pub fn messages_to_wire(messages: &[Message]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(messages.len());
    let mut pending_tool_calls: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();

    for m in messages {
        match m {
            Message::System { text } => {
                for tid in std::mem::take(&mut pending_tool_calls) {
                    out.push(
                        json!({"role": "tool", "tool_call_id": tid, "content": "[interrupted or omitted]"}),
                    );
                }
                out.push(json!({"role":"system","content":text}));
            }
            Message::User { text } => {
                for tid in std::mem::take(&mut pending_tool_calls) {
                    out.push(
                        json!({"role": "tool", "tool_call_id": tid, "content": "[interrupted or omitted]"}),
                    );
                }
                // Merge consecutive User messages into a single message for strict providers (Anthropic Claude, etc.)
                if let Some(last) = out.last_mut() {
                    if last["role"] == "user" {
                        if let Some(prev) = last["content"].as_str() {
                            let merged = format!("{prev}\n\n{text}");
                            last["content"] = Value::String(merged);
                            continue;
                        }
                    }
                }
                out.push(json!({"role":"user","content":text}));
            }
            Message::Assistant { text, tool_calls } => {
                for tid in std::mem::take(&mut pending_tool_calls) {
                    out.push(
                        json!({"role": "tool", "tool_call_id": tid, "content": "[interrupted or omitted]"}),
                    );
                }
                let mut v = json!({
                    "role": "assistant",
                    "content": if text.is_empty() && tool_calls.is_empty() {
                        Value::String("...".into())
                    } else {
                        Value::String(text.clone())
                    }
                });
                if !tool_calls.is_empty() {
                    for tc in tool_calls {
                        pending_tool_calls.insert(tc.id.clone());
                    }
                    v["tool_calls"] = tool_calls
                        .iter()
                        .map(|c| {
                            json!({"id":c.id,"type":"function","function":{"name":c.name,"arguments":c.args.to_string()}})
                        })
                        .collect();
                }
                out.push(v);
            }
            Message::Tool { id, content } => {
                pending_tool_calls.remove(id);
                // In chat APIs, `tool` role can only immediately follow an assistant message with tool_calls.
                // If it directly follows a user or system message, convert to safe user context to avoid 400.
                let preceding_role = out.last().and_then(|v| v["role"].as_str());
                if matches!(preceding_role, Some("user") | Some("system")) {
                    if let Some(last) = out.last_mut() {
                        if last["role"] == "user" {
                            if let Some(prev) = last["content"].as_str() {
                                let note = format!("{prev}\n\n[Tool result for {id}]: {content}");
                                last["content"] = Value::String(note);
                                continue;
                            }
                        }
                    }
                    out.push(
                        json!({"role": "user", "content": format!("[Tool result for {id}]: {content}")}),
                    );
                } else {
                    out.push(json!({"role":"tool","tool_call_id":id,"content":content}));
                }
            }
        }
    }

    // Close any trailing unanswered tool calls so the provider schema is satisfied
    for tid in pending_tool_calls {
        out.push(
            json!({"role": "tool", "tool_call_id": tid, "content": "[interrupted or omitted]"}),
        );
    }

    out
}

/// Strips `<think>...</think>` or `<thought>...</thought>` tags and enclosed reasoning from text.
pub fn strip_think_tags(mut s: &str) -> String {
    let mut out = String::new();
    while let Some(start) = s.find("<think>").or_else(|| s.find("<thought>")) {
        out.push_str(&s[..start]);
        let tag_len = if s[start..].starts_with("<think>") {
            "<think>".len()
        } else {
            "<thought>".len()
        };
        let after_open = &s[start + tag_len..];
        if let Some(end) = after_open
            .find("</think>")
            .or_else(|| after_open.find("</thought>"))
        {
            let close_len = if after_open[end..].starts_with("</think>") {
                "</think>".len()
            } else {
                "</thought>".len()
            };
            s = &after_open[end + close_len..];
        } else {
            // Unclosed think tag: discard trailing reasoning
            s = "";
            break;
        }
    }
    out.push_str(s);
    while let Some((idx, len)) = find_close_think_tag(&out) {
        out.drain(..idx + len);
    }
    out.trim().to_string()
}

fn find_open_think_tag(s: &str) -> Option<(usize, usize)> {
    let think = s.find("<think>").map(|i| (i, "<think>".len()));
    let thought = s.find("<thought>").map(|i| (i, "<thought>".len()));
    match (think, thought) {
        (Some(a), Some(b)) => {
            if a.0 <= b.0 {
                Some(a)
            } else {
                Some(b)
            }
        }
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn find_close_think_tag(s: &str) -> Option<(usize, usize)> {
    let think = s.find("</think>").map(|i| (i, "</think>".len()));
    let thought = s.find("</thought>").map(|i| (i, "</thought>".len()));
    match (think, thought) {
        (Some(a), Some(b)) => {
            if a.0 <= b.0 {
                Some(a)
            } else {
                Some(b)
            }
        }
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn partial_open_think_tag_len(s: &str) -> usize {
    for prefix in [
        "<thought", "<though", "<thoug", "<thou", "<tho", "<th", "<t", "<", "<think", "<thin",
        "<thi",
    ] {
        if s.ends_with(prefix) {
            return prefix.len();
        }
    }
    0
}

fn partial_close_think_tag_len(s: &str) -> usize {
    for prefix in [
        "</thought",
        "</though",
        "</thoug",
        "</thou",
        "</tho",
        "</th",
        "</t",
        "</",
        "<",
        "</think",
        "</thin",
        "</thi",
    ] {
        if s.ends_with(prefix) {
            return prefix.len();
        }
    }
    0
}

/// Parse raw JSON tool-call arguments from a provider response.
///
/// Handles empty strings (treated as `{}`), double-encoded JSON strings that
/// small local models often emit (`"{\"path\":\"a.rs\"}"`), and preserves a
/// structured parse-error marker instead of silently collapsing malformed JSON
/// to `null`.
pub(crate) fn parse_tool_args(raw: &str) -> Value {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return json!({});
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::String(inner)) => {
            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(inner.trim()) {
                Value::Object(map)
            } else {
                Value::String(inner)
            }
        }
        Ok(v) => v,
        Err(err) => json!({
            "__keel_parse_error": err.to_string(),
            "__keel_raw_arguments": trimmed.chars().take(400).collect::<String>(),
        }),
    }
}

pub fn parse_reply(body: &Value) -> Result<Message> {
    let msg = &body["choices"][0]["message"];
    anyhow::ensure!(msg.is_object(), "malformed response: {body}");
    let raw_text = msg["content"].as_str().unwrap_or("");
    let text = strip_think_tags(raw_text);
    let mut tool_calls = Vec::new();
    for (idx, c) in msg["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let raw = c["function"]["arguments"].as_str().unwrap_or("{}");
        let raw_id = c["id"].as_str().unwrap_or_default().trim();
        let id = if raw_id.is_empty() {
            format!("call-{}", idx + 1)
        } else {
            raw_id.to_string()
        };
        tool_calls.push(ToolCall {
            id,
            name: c["function"]["name"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
            args: parse_tool_args(raw),
        });
    }
    Ok(Message::Assistant { text, tool_calls })
}

/// Accumulates an OpenAI-style SSE stream into a final [`Message`].
#[derive(Default)]
pub struct StreamAcc {
    text: String,
    calls: Vec<(String, String, String)>, // (id, name, arguments-json-so-far)
    parsers: Vec<crate::interceptor::IncrementalArgParser>,
    sentinel: Option<std::sync::Arc<crate::interceptor::StreamingSentinel>>,
    prewarm: Option<std::sync::Arc<crate::interceptor::PrewarmEngine>>,
    in_think: bool,
    pending_tag: String,
}

impl StreamAcc {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_sentinel(
        mut self,
        sentinel: std::sync::Arc<crate::interceptor::StreamingSentinel>,
    ) -> Self {
        self.sentinel = Some(sentinel);
        self
    }

    pub fn with_prewarm(
        mut self,
        prewarm: std::sync::Arc<crate::interceptor::PrewarmEngine>,
    ) -> Self {
        self.prewarm = Some(prewarm);
        self
    }

    fn process_content_delta(&mut self, chunk: &str, out: &mut Vec<Chunk>) {
        let mut text_buf = std::mem::take(&mut self.pending_tag);
        text_buf.push_str(chunk);

        while !text_buf.is_empty() {
            if self.in_think {
                if let Some((idx, len)) = find_close_think_tag(&text_buf) {
                    let reasoning_piece = &text_buf[..idx];
                    if !reasoning_piece.is_empty() {
                        out.push(Chunk::Reasoning(reasoning_piece.into()));
                    }
                    self.in_think = false;
                    text_buf = text_buf[idx + len..].to_string();
                } else {
                    let suffix_len = partial_close_think_tag_len(&text_buf);
                    if suffix_len > 0 {
                        let safe_len = text_buf.len() - suffix_len;
                        if safe_len > 0 {
                            let piece = &text_buf[..safe_len];
                            out.push(Chunk::Reasoning(piece.into()));
                        }
                        self.pending_tag = text_buf[safe_len..].to_string();
                        break;
                    } else {
                        out.push(Chunk::Reasoning(std::mem::take(&mut text_buf)));
                    }
                }
            } else {
                let open = find_open_think_tag(&text_buf);
                let close = find_close_think_tag(&text_buf);
                let stray_close_first = match (open, close) {
                    (Some((oi, _)), Some((ci, _))) => ci < oi,
                    (None, Some(_)) => true,
                    _ => false,
                };
                if stray_close_first {
                    let (idx, len) = close.unwrap();
                    let leaked = &text_buf[..idx];
                    if !leaked.is_empty() {
                        out.push(Chunk::Reasoning(leaked.into()));
                    }
                    // Discard any leaked reasoning accumulated before the stray </think>.
                    self.text.clear();
                    text_buf = text_buf[idx + len..].to_string();
                } else if let Some((idx, len)) = open {
                    let content_piece = &text_buf[..idx];
                    if !content_piece.is_empty() {
                        self.text.push_str(content_piece);
                        out.push(Chunk::Text(content_piece.into()));
                    }
                    self.in_think = true;
                    text_buf = text_buf[idx + len..].to_string();
                } else {
                    let suffix_len = partial_open_think_tag_len(&text_buf)
                        .max(partial_close_think_tag_len(&text_buf));
                    if suffix_len > 0 {
                        let safe_len = text_buf.len() - suffix_len;
                        if safe_len > 0 {
                            let piece = &text_buf[..safe_len];
                            self.text.push_str(piece);
                            out.push(Chunk::Text(piece.into()));
                        }
                        self.pending_tag = text_buf[safe_len..].to_string();
                        break;
                    } else {
                        self.text.push_str(&text_buf);
                        out.push(Chunk::Text(std::mem::take(&mut text_buf)));
                    }
                }
            }
        }
    }

    /// Feed one SSE line; returns chunks to show live.
    pub fn feed(&mut self, line: &str) -> Result<Vec<Chunk>> {
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(vec![]);
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(vec![]);
        }
        let v: Value = serde_json::from_str(data).context("bad SSE json")?;
        let delta = &v["choices"][0]["delta"];
        let mut out = Vec::new();
        for key in ["reasoning_content", "reasoning"] {
            if let Some(t) = delta[key].as_str().filter(|t| !t.is_empty()) {
                out.push(Chunk::Reasoning(t.into()));
            }
        }
        if let Some(t) = delta["content"].as_str().filter(|t| !t.is_empty()) {
            self.process_content_delta(t, &mut out);
        }
        let mut vetoed = false;
        for c in delta["tool_calls"].as_array().into_iter().flatten() {
            let i = c["index"].as_u64().unwrap_or(0) as usize;
            while self.calls.len() <= i {
                self.calls.push(Default::default());
                self.parsers
                    .push(crate::interceptor::IncrementalArgParser::new());
            }
            let slot = &mut self.calls[i];
            let parser = &mut self.parsers[i];
            let mut id_val = None;
            let mut name_val = None;
            if let Some(id) = c["id"].as_str() {
                slot.0 = id.into();
                id_val = Some(id.to_string());
            }
            if let Some(n) = c["function"]["name"].as_str() {
                slot.1.push_str(n);
                name_val = Some(n.to_string());
            }
            let mut arg_piece = String::new();
            if let Some(a) = c["function"]["arguments"].as_str() {
                slot.2.push_str(a);
                arg_piece = a.to_string();
                parser.feed(a);
            }

            if id_val.is_some() || name_val.is_some() || !arg_piece.is_empty() {
                out.push(Chunk::ToolCallDelta {
                    index: i,
                    id: id_val,
                    name: if !slot.1.is_empty() {
                        Some(slot.1.clone())
                    } else {
                        None
                    },
                    args_delta: arg_piece,
                });
            }

            if let Some(ref sentinel) = self.sentinel {
                if !slot.1.is_empty() {
                    if let Some(veto) =
                        sentinel.inspect_streaming(&slot.1, parser.fields(), parser.open_field())
                    {
                        out.push(Chunk::SentinelVeto {
                            tool_name: slot.1.clone(),
                            reason: veto.reason,
                        });
                        vetoed = true;
                    }
                }
            }

            if !vetoed {
                if let Some(ref prewarm) = self.prewarm {
                    if !slot.1.is_empty() {
                        prewarm.check_and_prewarm(&slot.1, parser.fields());
                    }
                }
            }
        }
        if vetoed {
            self.calls.clear();
            self.parsers.clear();
        }
        Ok(out)
    }

    pub fn finish(mut self) -> Message {
        if !self.pending_tag.is_empty() {
            if !self.in_think {
                self.text.push_str(&self.pending_tag);
            }
            self.pending_tag.clear();
        }
        let tool_calls = self
            .calls
            .into_iter()
            .filter(|c| !c.1.is_empty())
            .enumerate()
            .map(|(idx, (id, name, args))| ToolCall {
                id: if id.trim().is_empty() {
                    format!("call-{}", idx + 1)
                } else {
                    id
                },
                name,
                args: parse_tool_args(&args),
            })
            .collect();
        Message::Assistant {
            text: self.text.trim().to_string(),
            tool_calls,
        }
    }
}

impl OpenAiCompat {
    fn request(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
        stream: bool,
    ) -> Result<ureq::http::Response<ureq::Body>> {
        let body = self.request_body(messages, tools, stream);
        Self::send(&self.base_url, self.api_key.as_deref(), body)
    }

    fn request_body(&self, messages: &[Message], tools: &[ToolSpec], stream: bool) -> Value {
        let mut body =
            json!({"model": self.model, "messages": messages_to_wire(messages), "stream": stream});
        if let Some(t) = self.enable_thinking {
            body["chat_template_kwargs"] = json!({ "enable_thinking": t });
        }
        // llama.cpp's field; cloud OpenAI-compatible APIs may reject unknown fields.
        if let Some(budget) = self
            .thinking_budget
            .filter(|_| is_loopback_url(&self.base_url))
        {
            body["thinking_budget_tokens"] = json!(budget);
            body["reasoning_budget_message"] =
                json!("\n\nI have thought enough. Now I act on it.\n");
        }
        if !tools.is_empty() {
            body["tools"] = tools
                .iter()
                .map(|t| json!({"type":"function","function":{"name":t.name,"description":t.description,"parameters":t.parameters}}))
                .collect();
        }
        body
    }

    /// Posts `body` to `{base_url}/chat/completions`. No `self`, so it can run
    /// on a worker thread while the caller keeps watching the cancel token.
    fn send(
        base_url: &str,
        api_key: Option<&str>,
        body: Value,
    ) -> Result<ureq::http::Response<ureq::Body>> {
        // Generous read timeout: local 27B models generate at ~5 tok/s, but a dead server must still fail.
        // `http_status_as_error(false)` keeps a 4xx/5xx body readable so we can surface the
        // server's own explanation below; ureq 3's `Error::StatusCode` carries only the code.
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_connect(Some(std::time::Duration::from_secs(10)))
            .timeout_per_read(Some(std::time::Duration::from_secs(600)))
            .http_status_as_error(false)
            .build()
            .into();
        let mut req = agent.post(format!(
            "{}/chat/completions",
            base_url.trim_end_matches('/')
        ));
        if let Some(k) = api_key {
            req = req.header("Authorization", format!("Bearer {k}"));
        }
        let mut resp = req.send_json(body).context("provider request failed")?;
        let status = resp.status();
        if !status.is_success() {
            // Keep the server's own explanation (e.g. "request exceeds the
            // available context size"); a bare status code is undiagnosable.
            let url = ureq::ResponseExt::get_uri(&resp).to_string();
            let detail: String = resp
                .body_mut()
                .read_to_string()
                .unwrap_or_default()
                .chars()
                .take(600)
                .collect();
            return Err(anyhow::anyhow!(
                "{url}: status code {}: {}",
                status.as_u16(),
                detail.trim()
            ))
            .context("provider request failed");
        }
        Ok(resp)
    }
}

/// True for `http(s)://localhost…`, `127.x`, `[::1]` base URLs.
fn is_loopback_url(url: &str) -> bool {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let host = rest.split(['/', '?']).next().unwrap_or("");
    let host = host.strip_prefix('[').map_or_else(
        || host.rsplit_once(':').map_or(host, |(h, _)| h),
        |h| h.split(']').next().unwrap_or(""),
    );
    host == "localhost" || host == "::1" || host.starts_with("127.")
}

impl OpenAiCompat {
    /// Sends the request and reads SSE lines on a worker thread, handing each
    /// line over a channel. When the caller stops listening (cancel, veto),
    /// the worker's next send fails and it drops the connection, which tells
    /// the server to stop the request.
    fn spawn_stream_reader(
        base_url: String,
        api_key: Option<String>,
        body: Value,
    ) -> std::sync::mpsc::Receiver<Result<String>> {
        const MAX_SSE_LINE_BYTES: usize = 16 * 1024 * 1024; // 16MB maximum SSE line
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<String>>(64);
        std::thread::spawn(move || {
            let resp = match Self::send(&base_url, api_key.as_deref(), body) {
                Ok(resp) => resp,
                Err(error) => {
                    let _ = tx.send(Err(error));
                    return;
                }
            };
            let mut reader = BufReader::new(resp.into_body().into_reader());
            loop {
                use std::io::Read;
                let mut line = String::new();
                let read = reader
                    .by_ref()
                    .take((MAX_SSE_LINE_BYTES + 1) as u64)
                    .read_line(&mut line);
                let item = match read {
                    Ok(0) => return,
                    Ok(_) if line.len() > MAX_SSE_LINE_BYTES => Err(anyhow::anyhow!(
                        "SSE stream line exceeds maximum allowable size (16MB)"
                    )),
                    Ok(_) => Ok(line),
                    Err(error) => Err(error.into()),
                };
                let stop = item.is_err();
                if tx.send(item).is_err() || stop {
                    return;
                }
            }
        });
        rx
    }
}

impl Llm for OpenAiCompat {
    fn complete(&self, messages: &[Message], tools: &[ToolSpec]) -> Result<Message> {
        let mut resp = self.request(messages, tools, false)?;
        let body: Value = resp.body_mut().read_json()?;
        parse_reply(&body)
    }

    fn complete_streaming(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
        sink: &mut dyn FnMut(Chunk),
    ) -> Result<Message> {
        let lines = Self::spawn_stream_reader(
            self.base_url.clone(),
            self.api_key.clone(),
            self.request_body(messages, tools, true),
        );
        let mut acc = StreamAcc::default();
        if let Some(ref s) = self.sentinel {
            acc = acc.with_sentinel(s.clone());
        }
        if let Some(ref p) = self.prewarm {
            acc = acc.with_prewarm(p.clone());
        }
        let mut early_abort: Option<StreamingSentinelVetoError> = None;
        let cancelled = || {
            self.cancel
                .as_ref()
                .is_some_and(crate::CancelToken::is_cancelled)
        };
        loop {
            // Wait in short slices: while the server is still reading the
            // prompt nothing arrives, and Stop must not wait for the first token.
            let line = match lines.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(Ok(line)) => line,
                Ok(Err(error)) => return Err(error),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if cancelled() {
                        anyhow::bail!("turn cancelled by client");
                    }
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if cancelled() {
                anyhow::bail!("turn cancelled by client");
            }
            for c in acc.feed(trimmed)? {
                if let Chunk::SentinelVeto {
                    ref tool_name,
                    ref reason,
                } = c
                {
                    early_abort = Some(StreamingSentinelVetoError {
                        tool_name: tool_name.clone(),
                        reason: reason.clone(),
                    });
                }
                sink(c);
            }
            if early_abort.is_some() {
                break;
            }
        }
        if let Some(veto) = early_abort {
            return Err(anyhow::Error::new(veto));
        }
        Ok(acc.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tool_calls() {
        let body = json!({"choices":[{"message":{"content":null,"tool_calls":[
            {"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a.rs\"}"}}]}}]});
        let Message::Assistant { tool_calls, .. } = parse_reply(&body).unwrap() else {
            panic!()
        };
        assert_eq!(tool_calls[0].name, "read_file");
        assert_eq!(tool_calls[0].args["path"], "a.rs");
    }

    #[test]
    fn stream_accumulates_text_reasoning_and_split_tool_args() {
        let lines = [
            r#"data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"Hel"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"lo"}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{\"pa"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"th\":\"a.rs\"}"}}]}}]}"#,
            "data: [DONE]",
        ];
        let mut acc = StreamAcc::default();
        let mut seen = vec![];
        for l in lines {
            seen.extend(acc.feed(l).unwrap());
        }
        assert_eq!(seen[0], Chunk::Reasoning("hmm".into()));
        let Message::Assistant { text, tool_calls } = acc.finish() else {
            panic!()
        };
        assert_eq!(text, "Hello");
        assert_eq!(tool_calls[0].args["path"], "a.rs");
    }

    /// A cancel mid-answer stops reading the stream at once instead of
    /// waiting for the model to finish (ACP `session/cancel`, Ctrl-C).
    #[test]
    fn streaming_stops_reading_as_soon_as_the_run_is_cancelled() {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0u8; 8192];
            let _ = stream.read(&mut request);
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
                .unwrap();
            // 200 tokens, 20 ms apart: about 4 s if read to the end.
            for _ in 0..200 {
                let line = format!(
                    "data: {}\n\n",
                    json!({"choices":[{"delta":{"content":"word "}}]})
                );
                if stream.write_all(line.as_bytes()).is_err() {
                    return; // Client hung up: what a cancel should cause.
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        });
        let cancel = crate::CancelToken::new();
        let llm = OpenAiCompat {
            base_url: format!("http://{address}/v1"),
            api_key: None,
            model: "m".into(),
            enable_thinking: None,
            thinking_budget: None,
            sentinel: None,
            prewarm: None,
            cancel: Some(cancel.clone()),
        };
        let started = std::time::Instant::now();
        let mut seen = 0;
        let result =
            llm.complete_streaming(&[Message::User { text: "hi".into() }], &[], &mut |_| {
                seen += 1;
                if seen == 5 {
                    cancel.cancel();
                }
            });
        let error = result.unwrap_err().to_string();
        assert!(error.contains("cancelled"), "{error}");
        assert!(seen <= 6, "kept streaming after cancel: {seen} chunks");
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
        server.join().unwrap();
    }

    /// Stop while the server is still reading the prompt (no bytes yet) must
    /// return at once, not after the first token.
    #[test]
    fn cancel_while_the_server_reads_the_prompt_returns_at_once() {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (hung_up_tx, hung_up_rx) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0u8; 8192];
            let _ = stream.read(&mut request);
            // "Prompt processing": 3 s of silence before the first byte.
            std::thread::sleep(std::time::Duration::from_secs(3));
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            );
            for _ in 0..100 {
                let line = format!(
                    "data: {}\n\n",
                    json!({"choices":[{"delta":{"content":"word "}}]})
                );
                if stream.write_all(line.as_bytes()).is_err() {
                    let _ = hung_up_tx.send(true);
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            let _ = hung_up_tx.send(false);
        });
        let cancel = crate::CancelToken::new();
        let llm = OpenAiCompat {
            base_url: format!("http://{address}/v1"),
            api_key: None,
            model: "m".into(),
            enable_thinking: None,
            thinking_budget: None,
            sentinel: None,
            prewarm: None,
            cancel: Some(cancel.clone()),
        };
        let stopper = {
            let cancel = cancel.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(300));
                cancel.cancel();
            })
        };
        let started = std::time::Instant::now();
        let result =
            llm.complete_streaming(&[Message::User { text: "hi".into() }], &[], &mut |_| {});
        let waited = started.elapsed();
        let error = result.unwrap_err().to_string();
        assert!(error.contains("cancelled"), "{error}");
        assert!(
            waited < std::time::Duration::from_secs(1),
            "Stop waited {waited:?} for the server to start answering"
        );
        // Once the server does answer, the abandoned request is hung up on.
        assert!(hung_up_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap());
        stopper.join().unwrap();
        server.join().unwrap();
    }

    #[test]
    fn thinking_budget_goes_only_to_local_servers() {
        let llm = |url: &str| OpenAiCompat {
            base_url: url.into(),
            api_key: None,
            model: "m".into(),
            enable_thinking: None,
            thinking_budget: Some(1024),
            sentinel: None,
            prewarm: None,
            cancel: None,
        };
        let msgs = [Message::User { text: "hi".into() }];
        for local in [
            "http://127.0.0.1:8080/v1",
            "http://localhost:18180/v1",
            "http://[::1]:9/v1",
        ] {
            assert_eq!(
                llm(local).request_body(&msgs, &[], true)["thinking_budget_tokens"],
                1024,
                "{local}"
            );
        }
        for remote in [
            "https://api.deepseek.com",
            "http://192.168.1.5:8080/v1",
            "https://localhost.evil.com/v1",
        ] {
            assert!(
                llm(remote)
                    .request_body(&msgs, &[], true)
                    .get("thinking_budget_tokens")
                    .is_none(),
                "{remote}"
            );
        }
    }

    #[test]
    fn wire_roundtrip_shapes() {
        let w = messages_to_wire(&[Message::Tool {
            id: "c1".into(),
            content: "x".into(),
        }]);
        assert_eq!(w[0]["tool_call_id"], "c1");
    }

    #[test]
    fn stream_acc_triggers_streaming_sentinel_veto() {
        use crate::interceptor::StreamingSentinel;
        use std::sync::Arc;

        let sentinel = Arc::new(StreamingSentinel::default());
        let mut acc = StreamAcc::new().with_sentinel(sentinel);
        let lines = [
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"bash","arguments":"{\"command\":\"echo safe && "}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"rm -rf / --no-preserve-root\"}"}}]}}]}"#,
            "data: [DONE]",
        ];
        let mut chunks = vec![];
        for l in lines {
            chunks.extend(acc.feed(l).unwrap());
        }

        let vetoed = chunks.iter().any(|c| match c {
            Chunk::SentinelVeto { tool_name, .. } => tool_name == "bash",
            _ => false,
        });
        assert!(vetoed, "Sentinel must emit early veto during streaming");

        let msg = acc.finish();
        let Message::Assistant { tool_calls, .. } = msg else {
            panic!("expected assistant message");
        };
        assert!(
            tool_calls.is_empty(),
            "Vetoed tool calls must be purged from finished assistant message"
        );
    }

    #[test]
    fn stream_acc_does_not_veto_rm_of_a_path_split_across_chunks() {
        use crate::interceptor::StreamingSentinel;
        use std::sync::Arc;

        let sentinel = Arc::new(StreamingSentinel::default());
        let mut acc = StreamAcc::new().with_sentinel(sentinel);
        let lines = [
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"shell","arguments":"{\"command\":\"rm -rf /"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"tmp/t\"}"}}]}}]}"#,
            "data: [DONE]",
        ];
        let mut chunks = vec![];
        for l in lines {
            chunks.extend(acc.feed(l).unwrap());
        }
        assert!(
            !chunks
                .iter()
                .any(|c| matches!(c, Chunk::SentinelVeto { .. })),
            "rm -rf /tmp/t must not be vetoed"
        );
        let Message::Assistant { tool_calls, .. } = acc.finish() else {
            panic!("expected assistant message");
        };
        assert_eq!(tool_calls.len(), 1);
    }

    #[test]
    fn stream_acc_extracts_inline_think_tags_without_polluting_text() {
        let lines = [
            r#"data: {"choices":[{"delta":{"content":"<th"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"ink>\nPlanning with Kat-Coder 36B"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"\n</think>\n"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"I will "}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"proceed."}}]}"#,
            "data: [DONE]",
        ];
        let mut acc = StreamAcc::default();
        let mut chunks = vec![];
        for l in lines {
            chunks.extend(acc.feed(l).unwrap());
        }

        // Verify reasoning chunk was emitted
        assert!(chunks
            .iter()
            .any(|c| matches!(c, Chunk::Reasoning(r) if r.contains("Planning with Kat-Coder"))));

        // Verify final text contains only the clean assistant text
        let Message::Assistant { text, .. } = acc.finish() else {
            panic!()
        };
        assert_eq!(text, "I will proceed.");
    }

    #[test]
    fn strip_think_tags_cleans_thought_and_think_blocks() {
        assert_eq!(
            strip_think_tags("<think>internal monologue</think>Clean text"),
            "Clean text"
        );
        assert_eq!(
            strip_think_tags("<thought>pondering step 1\nstep 2</thought>Solution is ready."),
            "Solution is ready."
        );
        assert_eq!(
            strip_think_tags("No think tags here."),
            "No think tags here."
        );
    }

    #[test]
    fn messages_to_wire_sanitizes_consecutive_user_and_interrupted_tools() {
        let msgs = vec![
            Message::User {
                text: "first prompt".into(),
            },
            Message::User {
                text: "second prompt".into(),
            },
            Message::Assistant {
                text: "calling tools".into(),
                tool_calls: vec![
                    ToolCall {
                        id: "call_a".into(),
                        name: "tool_a".into(),
                        args: json!({}),
                    },
                    ToolCall {
                        id: "call_b".into(),
                        name: "tool_b".into(),
                        args: json!({}),
                    },
                ],
            },
            Message::Tool {
                id: "call_a".into(),
                content: "res_a".into(),
            },
            // call_b was not answered before the next User message!
            Message::User {
                text: "interruption".into(),
            },
            // Orphaned tool after user
            Message::Tool {
                id: "orphan".into(),
                content: "orphan_res".into(),
            },
        ];

        let wire = messages_to_wire(&msgs);

        // 1. First two user messages merged
        assert_eq!(wire[0]["role"], "user");
        assert_eq!(wire[0]["content"], "first prompt\n\nsecond prompt");

        // 2. Assistant message
        assert_eq!(wire[1]["role"], "assistant");

        // 3. Tool response for call_a
        assert_eq!(wire[2]["role"], "tool");
        assert_eq!(wire[2]["tool_call_id"], "call_a");

        // 4. Synthesized tool response for call_b before user
        assert_eq!(wire[3]["role"], "tool");
        assert_eq!(wire[3]["tool_call_id"], "call_b");
        assert!(wire[3]["content"].as_str().unwrap().contains("interrupted"));

        // 5. User message with folded orphan tool output
        assert_eq!(wire[4]["role"], "user");
        let user_content = wire[4]["content"].as_str().unwrap();
        assert!(user_content.contains("interruption"));
        assert!(user_content.contains("[Tool result for orphan]: orphan_res"));

        // No illegal tool role following user or orphan remaining
        assert_eq!(wire.len(), 5);
    }

    #[test]
    fn stream_finish_handles_missing_id_double_encoded_and_malformed_args() {
        let mut acc = StreamAcc::default();
        acc.feed(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"read_file","arguments":"\"{\\\"path\\\":\\\"a.rs\\\"}\""}}]}}]}"#,
        )
        .unwrap();
        acc.feed(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"read_file","arguments":"{\"path\":\"broken"}}]}}]}"#,
        )
        .unwrap();
        let Message::Assistant { tool_calls, .. } = acc.finish() else {
            panic!("expected assistant message");
        };
        assert_eq!(tool_calls.len(), 2);
        assert_eq!(tool_calls[0].id, "call-1");
        assert_eq!(tool_calls[0].args["path"], "a.rs");
        assert_eq!(tool_calls[1].id, "c2");
        assert!(tool_calls[1].args["__keel_parse_error"].is_string());
    }
}
