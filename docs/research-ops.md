## Research ops

How experiments run in this repository from 2026-10-18 (ADR 0011; `research-loop` and `gpu-job-pool` skills,
everything also works by hand). Two modes share the same records: **attended** (Erland present; a new experiment
starts with a short grill) and **away** (hands-off within `CONTRACT.md`). The gates in `docs/TODO.md` still apply:
🔒 items need Erland's explicit approval, and contract changes need Erland and Ryaas.

### Records

| File | Holds |
|---|---|
| `docs/pilots/<E#>-<slug>.md` | One experiment (pilot or canonical), named by its E item: registration (question, prior check, setup with the exact-bundle table, prediction, decision rule, cost) before any GPU time, then a log and results (observed / interpretation / decision). Template: `docs/pilots/README.md` |
| `STATE.md` | Read first: open items, what runs where, decisions waiting for Erland, transitions, and the hand-back after an away period |
| `LEDGER.md` | Every number used outside a run directory (proposal, paper, slides): value, note, runs, script, commit |
| `CONTRACT.md` | What away mode may do: level, budget, GPUs, until when, stop rules, must-ask list |
| `docs/OPEN_QUESTIONS.md`, `docs/adr/`, `docs/CONTEXT.md` | Questions and decisions, as before (grill-with-docs) |
| `docs/TODO.md` | Task split between Erland and Ryaas, as before |

`docs/WORKLOG.md` is history up to 2026-10-12; new sessions record in `STATE.md` (transitions, hand-back) and in
the notes' logs.

### Cluster and queue

- **Host:** `AMD_cluster` (shared account `qirong.ho`); work only in `~/erland/`, never touch jobs you did not
  start. Partition `faculty`, 8x MI210 nodes. NVIDIA reference runs (A100, H200) happen on other machines.
- **Allocation:** use the one Erland names for this project (ask if none is recorded in `STATE.md`).
- **Environment:** `.venv` in the repo (see `CLAUDE.md`); model weights under
  `/vast/users/qirong.ho/erland/deadline_runs/hf-home`, offline.
- **Queue:** `tools/pool.sh` (state in `.pool/`, untracked). One-time: `mkdir -p .pool && echo
  'SETUP="source .venv/bin/activate"' > .pool/config.sh`. Runners by ssh into the node, never under `srun`:
  `ssh NODE "cd ~/erland/crossmismatchbench && setsid -f bash tools/pool.sh run 0 main >> .pool/runners/main_NODE_g0.log 2>&1 < /dev/null"`.
- **Jobs:** the experiment scripts take the GPU as an argument; pass the runner's GPU, e.g.
  `bash tools/pool.sh submit e5_score_mmlu 'bash scripts/e5/mi210.sh score mmlu target $HIP_VISIBLE_DEVICES runs/e5/mi210/score-mmlu-target runs/e5/a100/gen-mmlu-target'`.
  The scripts refuse to overwrite a run directory, so a requeued job needs a new run directory or the old one
  moved aside (never deleted).
- **Memory:** a Llama-3.1-8B generate run peaks at about 16 GiB GPU memory; one job per GPU.
