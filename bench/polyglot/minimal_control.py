#!/usr/bin/env python3
"""Minimal control harness for the polyglot shoot-out (#66).

Single-file, zero-framework OpenAI-compatible tool loop with three bare tools
(read_file, write_file, shell). Exists strictly as a low-overhead control using
the exact same weights, server, prompt, and sandbox as Keel, Aider, OpenCode,
and Pi.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file relative to the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write full content to a file relative to the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Run a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def run_tool(root: Path, name: str, args: dict) -> str:
    if name == "read_file":
        p = (root / args["path"]).resolve()
        if not p.is_relative_to(root):
            return "error: path escapes workspace"
        return p.read_text(errors="replace")[:32000] if p.is_file() else "error: file not found"
    if name == "write_file":
        p = (root / args["path"]).resolve()
        if not p.is_relative_to(root):
            return "error: path escapes workspace"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(args["content"])
        return f"wrote {len(args['content'])} chars to {args['path']}"
    if name == "shell":
        r = subprocess.run(
            args["command"], shell=True, cwd=root, capture_output=True, text=True, timeout=60
        )
        return f"exit: {r.returncode}\nstdout:\n{r.stdout[-8000:]}\nstderr:\n{r.stderr[-4000:]}"
    return f"error: unknown tool {name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", action="store_true")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="bonsai-9b")
    ap.add_argument("--root", default=".")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("prompt", nargs="*")
    a = ap.parse_args()
    if a.version:
        print("minimal-control 0.1.0")
        return 0
    root = Path(a.root).resolve()
    messages = [
        {"role": "system", "content": "You are a concise coding agent. Use tools to inspect, edit, and test."},
        {"role": "user", "content": " ".join(a.prompt)},
    ]
    url = a.base_url.rstrip("/") + "/chat/completions"
    for _ in range(a.steps):
        body = json.dumps({"model": a.model, "messages": messages, "tools": TOOLS, "stream": False}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = data["choices"][0]["message"]
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            print(msg.get("content") or "")
            return 0
        for call in calls:
            fn = call["function"]
            try:
                raw = fn.get("arguments", "{}")
                parsed = json.loads(raw) if isinstance(raw, str) else raw
                out = run_tool(root, fn["name"], parsed)
            except Exception as err:
                out = f"error: {err}"
            messages.append({"role": "tool", "tool_call_id": call.get("id", "c"), "content": out})
    return 1


if __name__ == "__main__":
    sys.exit(main())
