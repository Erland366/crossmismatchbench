# CrossMismatchBench

Next project after the ICLR 2027 submission "Same Model, Different Numbers" (Fuadi, Tian, Ma, Ho). A benchmark and tool that starts from a model's outputs and traces a cross-vendor (NVIDIA vs AMD) change down to the operators and matrix instructions that caused it.

## Where things are

| Path | What it is |
|---|---|
| `docs/proposal/main.tex` | The proposal, written as a story (current version, mirrors the Overleaf project) |
| `docs/proposal/proposal_detailed.tex` | Earlier, more detailed version with formulas, experiment table E1-E7 and controls |
| `docs/CONTEXT.md` | Glossary. Use these terms; the `_Avoid_` lines list words not to use |
| `docs/adr/` | Decision records 0001-0008, with the reasoning behind each decision |
| `docs/OPEN_QUESTIONS.md` | Full log of design questions Q1-Q31 with status, plus a novelty check of prior work |
| `docs/prior_work/iclr2027_submission.pdf`, `iclr2027_source/` | Our ICLR paper (submitted version) and its LaTeX source |
| `docs/prior_work/preprint_final.pdf` | Later preprint version of the same paper (2026-10-04) |
| `docs/prior_work/driftbench_mlsys2026.pdf` | DriftBench (Vitale, MLSys 2026), the closest benchmark |
| `docs/rebuttal_reserve.md` | Results and plans kept for the ICLR rebuttal (not for this project) |

## Decisions so far (details in `docs/adr/`)

- Benchmark and tool, not a predictor paper (ADR 0001).
- NVIDIA is the reference by definition; any deviation is mismatch, even if AMD scores higher (ADR 0007).
- Every comparison is cross-vendor between matched stacks; only the vendor and its counterpart components differ (ADR 0006).
- Top-down pipeline (ADR 0008): take a model, decompose it into its operator inventory, run the workload on NVIDIA and AMD, measure the five metric families on the outputs, drill down with local vs accumulated mismatch, then swap flagged components and re-measure.
- Swaps are made on the AMD side; settings that define the workload (batch size, number format, architecture) change on both sides. See the swaps table in the proposal.
- Two tracks: inference and training (ADR 0003).
- Hypothesis: an operator's local mismatch transfers across models; propagation and output effects do not.

## Open questions (story form in the proposal's "Open questions" section)

- Audience: vendors (strict identical stacks, closer to a benchmark) vs industry (different stacks allowed, closer to a tool).
- Abstraction: a model-agnostic decomposition vs breaking down several models manually.
- Which inputs: code, math, chat, long context, safety.
- FP8/FP4 handling, including MI300X FNUZ vs H200 OCP FP8.
- What to release beyond code (a reference pack for users without NVIDIA hardware).
- Same-source kernel bridge (same Triton kernel on both vendors).

## Next step

Turn the proposal into a concrete plan and code abstraction for the top-down pipeline: what a "model", "operator inventory", "workload", "swap" and "metric family" are as interfaces, and how one run is recorded. Settle the abstraction question above before writing experiment code.

## Cluster notes

- This is a shared account (`qirong.ho`). Other people's jobs run under it. Work only inside `~/erland/`; never cancel or modify jobs you did not start.
- Partition `faculty`, nodes with 8x MI210. Shared storage on `/vast`.
- NVIDIA reference runs (A100, H200) happen on other machines; the ICLR runs used a Slurm cluster with A100s.
- Earlier ICLR experiment code and results: `~/erland/deadline_runs/`, `~/erland/Python_project/`.
