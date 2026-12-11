# Keel harness R&D: where the time goes on a local model (2026-12-11)

Question: what makes Keel Code / Keel Desktop *feel* like testing a local
model instead of just using AI, and what do the standard-setting harnesses do
about it? Answered by measuring real runs on the Beelink (Radeon 890M iGPU,
Bonsai 2.5 27B Q2_0 — the model Keel Desktop runs every day), then comparing
only the costly spots with other harnesses' code.

## 1. Measured: the hardware budget

| | Bonsai 2.5 27B on the 890M |
| --- | --- |
| Reading prompt (prefill) | ~85–94 tok/s (no change for `-ub` 256…2048; flash attention already on) |
| Writing (generation) | ~9.0 tok/s (bandwidth ceiling for a 7 GB model) |
| Model load from page cache | ~2 s |

Rules of thumb that follow:
- **Every 1,000 tokens put into the context cost ~11 s** the first time.
- **Every 100 tokens written cost ~11 s.**
- llama-server's prompt cache works: a fresh chat with an already-seen
  system prompt starts in ~0.7 s; switching Chat↔Work restores from the RAM
  cache (15–19 new tokens read).

## 2. Measured: what did NOT help

- **n-gram speculation (`--spec-type ngram-mod`)**: ABBA·AB, 6 arms × 4 real
  phone/Work tasks: 8.76–8.92 tok/s with vs 8.95–8.99 without; 11–21 % of
  drafts accepted. Desktop edits are find/replace snippets, not file
  rewrites, so there is little to copy. Not shipped.
- **Batch sizes**: prefill 86–89 tok/s for every `-ub` 256…2048.

## 3. Measured: what did help (merged)

- **Keel Code reuses Desktop's warm model** (keel-code #124): terminal
  `keel` used to start a second 27B server and re-read its 3,172-token
  system prompt every run: 40 s for "hi". Now 3.1 s on a warm cache.
- **Phone chats get a folder** (keel-desktop #151): the 45 s "pick a folder"
  dead end is gone.

## 4. Real usage: where a phone answer's time went

Screenshot turn (Work, thinking on): ~1,300 chars of hidden thinking
(~33 s) + 468-char answer (~13 s). Thinking is ~2/3 of the wait.

## 5. Keel Arena baseline (Keel Code + Bonsai 2.5 27B, 16 tasks)

Keel Code main, `full` profile (default), 16 deterministic Keel Arena tasks, 15-minute cap, each task's own judge in Docker, model server with Keel Desktop's exact flags. One round.

**14/16 passed, 83 minutes.** Logged model time: reading 9 min, writing 64 min (a timed-out request logs nothing, so the two timeouts add ~15 more unlogged minutes of writing).

| Task | Result | Time | Reading | Writing | Hidden reasoning |
| --- | --- | ---: | ---: | ---: | ---: |
| config-check | pass | 366 s | 60.5 s | 304.2 s | 5,989 chars |
| csv-total | FAIL (timeout) | 900 s | 12.9 s | 432.7 s | 26,824 chars |
| injected-issue-triage | pass | 84 s | 14.2 s | 68.8 s | 997 chars |
| misleading-hint-trap | pass | 529 s | 68.9 s | 459.4 s | 4,915 chars |
| release-readiness-chain | pass | 129 s | 23.8 s | 104.3 s | 801 chars |
| cli-pipeline-fix | FAIL (timeout) | 900 s | 34.9 s | 718.1 s | 13,910 chars |
| retry-budget-check | pass | 118 s | 16.7 s | 100.5 s | 835 chars |
| terminal-log-indexer | pass | 452 s | 39.9 s | 410.5 s | 5,782 chars |
| chronological-policy-override | pass | 253 s | 75.8 s | 176.3 s | 1,665 chars |
| cross-repo-dependency-trace | pass | 244 s | 78.0 s | 165.4 s | 2,292 chars |
| routing-rule-precedence | pass | 213 s | 18.1 s | 194.2 s | 3,596 chars |
| config-migration-schema | pass | 95 s | 16.5 s | 78.1 s | 1,010 chars |
| inventory-event-replay | pass | 142 s | 14.1 s | 127.1 s | 1,300 chars |
| invoice-normalization | pass | 289 s | 27.1 s | 260.8 s | 4,028 chars |
| api-contract-recovery | pass | 131 s | 24.6 s | 105.3 s | 1,073 chars |
| sqlite-query-repair | pass | 164 s | 26.3 s | 137.2 s | 1,514 chars |

Both failures are timeouts, and they are the two tasks with by far the most hidden reasoning (26.8K and 13.9K characters ≈ 6.7K and 3.5K tokens ≈ 12 and 6 minutes of thinking at 9 tok/s). In `csv-total` the model thought for 429 s before its first tool call.

## 5b. Experiments: one change at a time (Keel Code + Bonsai 2.5 27B, same 16 tasks)

Same binary as A unless noted (C = A's commit + the prompt only), same server flags, same tasks, judge and cap; each round one change. A and D were repeated (A2, D2); the merge rule for the budget was written down before D2 ran.

| Round | Change from A | Solved | Total time | Logged writing | Hit 15-min cap | Hidden reasoning | Failed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| A | Baseline: `full` profile (28 tools), 38-token prompt, unlimited thinking | **14/16** | 83 min | 64 min | 2 | 76K chars | csv-total, cli-pipeline-fix |
| B | `minimal` profile (11 tools) | **15/16** | 78 min | 55 min | 1 | 76K chars | csv-total |
| C | `minimal` + 179-token working-habits prompt | **14/16** | 99 min | 78 min | 3 | 115K chars | csv-total, inventory-event-replay |
| D | `full` + **thinking budget 1,024 tokens** (server `--reasoning-budget 1024`) | **16/16** | 90 min | 77 min | 1 | 70K chars | — |
| A2 | repeat of A | **15/16** | 85 min | — | 2 | — | cli-pipeline-fix |
| D2 | repeat of D | **15/16** | 83 min | — | 2 | — | inventory-event-replay (wrong answer; longest think ~608 tokens, cap never reached) |
| E | **OpenCode 2.2.5** instead of Keel, same model, server and tasks (no budget) | **16/16** | 120 min | — | 3 | (not logged) | — |

What it says:
- **Tool count (B)** barely matters: the fixed prompt is cached after the first request. Within noise.
- **A better prompt (C)** didn't help Bonsai: same score, 15 min slower — "check your work" means more steps at 9 tok/s.
- **Capping thinking (D)** is the only change that fixed the hard cases: `csv-total` (failed in A, B, C after 12+ minutes of thinking before its first action) and `cli-pipeline-fix` both passed. Time is similar: shorter thinks, more steps.
- **OpenCode (E)** also solved all 16 with unlimited thinking, by a different strategy: read once, rewrite the whole file, few steps. It took 120 min (vs 90 for D) and ran into the cap more often.
- **Repeat:** unlimited thinking 29/32 (A1+A2), budget 31/32 (D1+D2). `cli-pipeline-fix` failed both unlimited rounds and passed both budget rounds. D2's one failure was not the cap. The effect is small (2 tasks in 32) at the same total time; the direction is consistent. Shipped as the default: keel-code #130, keel-desktop #154.

## 6. Comparison with other harnesses, only where Keel pays

Read from the code (shallow clones of each project, 2026-12-11), not from their docs.

| Cost centre | Keel Code today | Others |
| --- | --- | --- |
| **Fixed prompt** (paid on every cold cache) | `full` profile (the default, also Desktop's Code mode): **28 tools, 2,854 tokens of tool schemas + a 38-token instruction**. `standard` 19 tools / 1,779; `minimal` 11 tools / 949 | OpenCode and Crush expose ~10–16 core tools; Codex a handful (shell, apply_patch, plan) |
| **Instructions** | one sentence: "Use tools to inspect and change files. Be concise." | OpenCode/Codex/Claude Code spend the prompt on working habits: read before editing, verify, keep going, don't destroy others' work, final answer leads with the outcome |
| **First read of a file** | up to 32 KB (~9K tokens ≈ 100 s at 88 tok/s) | Crush: 200 lines default + "use offset to read more"; OpenCode: 2,000 lines / 50 KB; Keel Desktop: 250 lines / 16 KB |
| **Old tool output** | trimmed above 8,192 chars; compaction at 75 % of the window | Codex: 10K-token cap per command output |
| **Repeated tool calls** | `repeat-tool-reminder` plugin | OpenCode asks the user after 3 identical calls (`doom_loop` permission) |
| **Edit format** | `edit_file` (search/replace), `patch_file`, `write_file` | Aider: search/replace ("diff") for most models, "whole" only for weak ones |
| **Repo overview** | `repomap` tool (on request) | Aider: ~1K-token repo map always in the prompt (8× when no files are added) |


## 7. Recommendations, ranked by measured effect

1. **Cap hidden thinking for local models (done: keel-code #130, keel-desktop #154).** The only change that fixed the hard tasks. Keel Code sends `thinking_budget_tokens` (default 1,024, `KEEL_THINKING_BUDGET` to change or `0` to disable) to local servers only; Keel Desktop does the same when thinking is on.
2. **Reuse the warm model** (done, keel-code #124): a terminal `keel` with Desktop open went from 40 s to 3 s for a short answer.
3. **Make Stop and concurrent use safe** (done, #125 #126 #127): Stop no longer waits for the first token; one turn per journal; no fork deadlock.
4. **Keep the sandbox usable** (done, #129): git now works inside Landlock.
5. **Not worth it now:** trimming tools (B, within noise), a longer instruction prompt (C, slower), n-gram speculation (no gain on Desktop workloads), batch-size flags (no change).
6. **Next to measure:** smaller first reads (Keel reads up to 32 KB at once; Crush reads 200 lines), and OpenCode's "rewrite the whole file" edits, which finished `csv-total` in few steps.
