#!/usr/bin/env python3
"""PR gate: a Keel pull request must show a real run.

Usage:
  scripts/pr_gate.py --body-file body.md

The PR body needs a filled `## Proof` section with a fenced code block showing a
real `keel` run (see AGENTS.md). Exits 1 and says what is missing if not.
"""

import argparse
import re
import sys


def proof_failures(body):
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    m = re.search(r"^##\s*Proof\s*$(.*?)(?=^##\s|\Z)", body, flags=re.M | re.S)
    if not m:
        return ["PR body has no `## Proof` section (use the PR template)."]
    blocks = re.findall(r"```[^\n]*\n(.*?)```", m.group(1), flags=re.S)
    real = [b for b in blocks if len([l for l in b.splitlines() if l.strip()]) >= 2]
    if not real:
        return ["`## Proof` needs a fenced code block with a real run (command + output)."]
    if not any(re.search(r"(^|[\s/])keel([ \t]|$)", b, flags=re.M) for b in real):
        return ["`## Proof` must show a run of the `keel` binary, not only tests."]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body-file", required=True)
    a = ap.parse_args()
    with open(a.body_file, encoding="utf-8") as f:
        failures = proof_failures(f.read())

    if failures:
        print("PR gate FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("PR gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
