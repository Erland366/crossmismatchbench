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
- **Queue:** `gpu-pool` (https://github.com/Erland366/gpu-pool, installed as a uv tool). One queue shared by
  several projects, in `$GPU_POOL_HOME` (default `~/.gpu-pool`); a job runs in the folder it was submitted from,
  so submit from the repo root. Prefix job names with `xmb_` and start each command with its own environment, e.g.
  `gpu-pool submit --name xmb_e5_score_mmlu --gpus 1 -- 'source .venv/bin/activate && bash scripts/e5/mi210.sh score mmlu target $HIP_VISIBLE_DEVICES runs/e5/mi210/score-mmlu-target runs/e5/a100/gen-mmlu-target'`.
  Status: `gpu-pool status`; dependencies: `--after ok:xmb_<job>`. (Until 2026-12 the project kept its own copy,
  `tools/pool.sh`, with its state in `.pool/`.)
- **Jobs:** the experiment scripts take the GPU as an argument; pass the job's GPU (`$HIP_VISIBLE_DEVICES`), as in
  the example above.
  The scripts refuse to overwrite a run directory, so a requeued job needs a new run directory or the old one
  moved aside (never deleted).
- **Memory:** a Llama-3.1-8B generate run peaks at about 16 GiB GPU memory; one job per GPU.
