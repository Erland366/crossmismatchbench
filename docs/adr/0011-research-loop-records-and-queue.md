# Research loop: one record set, two working modes, and a file-based job queue

Settled 2026-10-18. Experiments run through the same workflow as Erland's other projects (wm_vendor_mismatch, amd_nvidia_mismatch): attended mode, where a new experiment starts with a short grill and a registration, and away mode, where an agent continues within `CONTRACT.md` and leaves a hand-back in `STATE.md`. The records are `STATE.md` (read first), `CONTRACT.md`, `LEDGER.md`, and the experiment notes in `docs/pilots/`, which keep their E-item names and the exact-bundle table and gain a decision rule written before data. `docs/WORKLOG.md` becomes history; its "read first after an unattended session" role moves to `STATE.md`. GPU work is ordered by `tools/pool.sh`, whose runners take jobs inside an allocation and keep going unattended; the existing scripts and their no-overwrite rule are unchanged. `docs/TODO.md`, `docs/OPEN_QUESTIONS.md`, the ADRs and `docs/CONTEXT.md` keep their roles, and so do the gates: 🔒 items need explicit approval, contract changes need both Erland and Ryaas. Details: `docs/research-ops.md`.

## Considered Options

- Keeping WORKLOG as the running record: it works, but each project would then have a different "read first" file; one name across projects lets the same skill resume any of them.
- Renaming `docs/pilots/` to `docs/experiments/`: clearer for canonical runs, but it breaks links in TODO and the worklog for no gain; the folder keeps its name.
- Launching runs by hand in tmux, as for E5 and E9: fine while someone watches, but GPUs idle between steps and nothing records why a step ran.

## Update 2026-12-18

The project copy `tools/pool.sh` is replaced by the shared `gpu-pool` tool (one queue for several projects). The records (`STATE.md`, `CONTRACT.md`, `LEDGER.md`, `docs/pilots/`) are unchanged; how to submit is in `docs/research-ops.md`.
