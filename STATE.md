# State

Project CrossMismatchBench · Mode attended · Updated 2026-10-18 07:10 UTC

## Hand-back / plan for this period

(none; away mode with GPU work not set up: `CONTRACT.md` is revision 0)

## Now

- Contract v0 built (E1-E4, E6, tier 1, E7 builder, E8, E10/E11 code); **S1 sign-off pending**
  (`docs/S1_CONTRACT_V0.md`, P1-P7). Sign-off starts Ryaas's R2.
- E5 pilot (approved 2026-10-11): MI210 generate runs done, self-repeats bit-identical; waiting for the A100 side
  (step 0 inventory check, A100 generate runs) before the MI210 score runs.
- E9 workloads: MMLU, GSM8K, ARC, MATH-500, HumanEval built and scored on the MI210 (sanity only); MATH length
  check at 2,048 tokens done (Q70); XSTest blocked (gated dataset, 403).
- Running: nothing known · Queue: `tools/pool.sh` not started · Allocation: none recorded for this project.

## Waiting for Erland

- S1: agree P1-P7 with Ryaas.
- Q70: keep MATH at 1,024 tokens or move to 2,048 (results in `docs/WORKLOG.md`, 2026-10-12).
- A100 access for E5 (an A100 Slurm cluster exists since 2026-10-15, per wm_vendor_mismatch) and which allocation
  to use for MI210 runs here.
- XSTest access (dataset page, token owner); E13 citation blocked by the cluster proxy (arXiv).
- `CONTRACT.md` revision 1, if away mode with GPU work is wanted.

## Transitions

- 2026-10-18 Research loop adopted (ADR 0011): `STATE.md`, `CONTRACT.md`, `LEDGER.md`, `docs/research-ops.md`,
  `tools/pool.sh`; `docs/WORKLOG.md` kept as history.
