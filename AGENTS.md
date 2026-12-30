# Keel: rules for agents

Keel is a Rust coding-agent harness. The goal right now is **fewer, better
features**: make the basic agent loop, tools and sandbox reliable before
anything new. Many agents and models work here, including small local ones,
so this file is short on purpose.

## Before you open a PR

1. One topic per PR. If you find a second problem, write it down in the PR
   body under "Follow-ups" and stop.
2. Run `scripts/check.sh`. It must pass.
3. Prove the change with a **real run** of the `keel` binary (not only unit
   tests). Paste the command and its output into the PR's `## Proof` section.
   A test that only checks a constant or a list is not proof.

CI (`pr-gate` job) checks 3.

## Old experiments

Leave these alone unless Oliver asked for the work or you are fixing a bug:
`epistemic.rs`, `swarm.rs`, `tree.rs`, `speculate.rs`, `cascade.rs`,
`recorder.rs`, `daemon.rs`.

## House rules for pull requests

- If Oliver asked for the work, that is the approval. No labels or sign-off, and
  no size limit: judge a PR by its code, not its length.
- One topic per PR, on a branch off current `main`, never stacked. Open it ready
  for review, not draft.
- Put real-run output under `## Proof`. A test of a constant is not proof. Say
  plainly what was not tested.
- Then merge it yourself; don't leave it waiting for Oliver. Public repos: every
  check on the latest commit has run and passed. Private repos: hosted CI may be
  blocked by billing, so real local checks that ran and passed are enough, unless
  this repo has a CI mirror. A billing failure is not a code failure.
- If something can't be proved, leave the PR open and say what is missing.
- Still ask first: deleting data, changing access or keys, restarting services in
  use, or publishing anything outside GitHub PR work. Never print secrets.

## Where things are

- `crates/keel-kernel`: plugin kernel (small, keep it that way).
- `crates/keel-agent/src/lib.rs`: agent loop. `tools.rs`: tools.
  `sandbox.rs`: Landlock. `compaction.rs`: context handling.
- `crates/keel-cli/src/main.rs`: CLI entry; `tui.rs`: terminal cockpit;
  `bench.rs`: `keel bench` tasks.
- Local model for real runs: `--base-url http://localhost:8080/v1 --model bonsai-9b`
  (llama-server on the Beelink, if running).

## NDJSON events (`keel run --json`)

Stdout is one JSON object per line. Common types: `capabilities`, `text`,
`reasoning`, `tool_call`, `tool_result`, `file_edit`, `approval_request`,
`subagent_start`, `subagent_end`, `turn_summary`, `done`. `file_edit` is emitted
when `write_file` / `edit_file` / `patch_file` apply (including `--shadow`),
with `path` + unified `diff` for Desktop Diff projection.

## Safety

Never print API keys or tokens. Never run Keel with `~` as the workspace;
use a scratch directory such as `/tmp/keel-proof`.
