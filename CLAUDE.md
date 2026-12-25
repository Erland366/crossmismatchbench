# CrossMismatchBench

Next project after the ICLR 2027 submission "Same Model, Different Numbers" (Fuadi, Tian, Ma, Ho). A benchmark and tool that starts from a model's outputs and traces a cross-vendor (NVIDIA vs AMD) change down to the operators and matrix instructions that caused it.

## Where things are

| Path | What it is |
|---|---|
| `docs/proposal/main.tex` | The proposal, written as a story (current version, mirrors the Overleaf project) |
| `docs/proposal/proposal_detailed.tex` | Earlier, more detailed version with formulas, experiment table E1-E7 and controls |
| `docs/ARCHITECTURE.md`, `src/crossmismatchbench/` | Code template: pipeline interfaces and the rules they enforce |
| `src/crossmismatchbench/cli.py`, `src/crossmismatchbench/vllm_tool/`, `override.py` | `cmb` CLI front end (`record`, `compare`, `verify`, `report`, `drilldown`, `eval-kernel`), five-family ICLR scoring with native vLLM logit capture, one-command PyTorch replay drill-down, and drop-in Tier-1/Tier-2 `linear_override` kernel plug-in |
| `docs/S1_CONTRACT_V0.md` | S1 review packet: the five contract items, what sign-off freezes, points P1-P7 to agree |
| `docs/TENSTORRENT_GUIDE.md` | How the Tenstorrent backend plugs into the contract (for Ryaas: R2, R2b, R2c, R3) |
| `docs/pilots/` | Experiment notes, one per E item (E5 approved 2026-10-11); template in `docs/pilots/README.md` |
| `docs/pilots/E14-selective-fp32-ablation.md`, `scripts/e14/` | Site-level FP32 ablation on Jais (ICLR follow-up); its reference and the paper's code are restored from backup to `~/erland/restored/2026-10-backup/tree/` (`scripts/e14/env.sh`) |
| `workloads/` | Built prompt files with manifests (`scripts/build_prompts.py`) |
| `docs/WORKLOADS.md` | Pinned dataset revisions, built prompt files and task rules (Q57-Q59, Q63-Q69) |
| `STATE.md` | **Read first.** Open items, what runs where, decisions waiting for Erland, the hand-back after an away period |
| `CONTRACT.md`, `LEDGER.md` | What an unattended (away) session may do; every number used outside a run directory |
| `docs/research-ops.md` | How experiments run: records, cluster, the job queue (`gpu-pool`) |
| `docs/WORKLOG.md` | History of work sessions up to 2026-10-12 (bugs found, observations); new sessions record in `STATE.md` |
| `docs/TODO.md` | Task list split between Erland (contract, NVIDIA/AMD) and Ryaas (Tenstorrent) |
| `docs/CONTEXT.md` | Glossary. Use these terms; the `_Avoid_` lines list words not to use |
| `docs/adr/` | Decision records 0001-0011, with the reasoning behind each decision |
| `docs/OPEN_QUESTIONS.md` | Full log of design questions Q1-Q69 with status, plus a novelty check of prior work |
| `docs/prior_work/iclr2027_submission.pdf`, `iclr2027_source/` | Our ICLR paper (submitted version) and its LaTeX source |
| `docs/prior_work/preprint_final.pdf` | Later preprint version of the same paper (2026-10-04) |
| `docs/prior_work/driftbench_mlsys2026.pdf` | DriftBench (Vitale, MLSys 2026), the closest benchmark |
| `docs/rebuttal_reserve.md` | Results and plans kept for the ICLR rebuttal (not for this project) |

Tests: `uv venv .venv && uv pip install -p .venv/bin/python -e '.[dev]'`, then `.venv/bin/python -m pytest` (fast suite) and `.venv/bin/python -m pytest -m slow` (end-to-end script tests, about 2 minutes).

## Decisions so far (details in `docs/adr/`)

- Benchmark and tool, not a predictor paper (ADR 0001).
- NVIDIA is the reference by definition; any deviation is mismatch, even if AMD scores higher (ADR 0007).
- Every comparison is cross-vendor between matched stacks; only the vendor and its counterpart components differ (ADR 0006).
- Top-down pipeline (ADR 0008): take a model, decompose it into its operator inventory, run the workload on NVIDIA and AMD, measure the five metric families on the outputs, drill down with local vs accumulated mismatch, then swap flagged components and re-measure.
- Swaps are made on the AMD side; settings that define the workload (batch size, number format, architecture) change on both sides. See the swaps table in the proposal.
- Two tracks: inference and training (ADR 0003).
- Hypothesis: an operator's local mismatch transfers across models; propagation and output effects do not.

- Decided 2026-10-10 (Q32-Q49): manual decomposition first; plain PyTorch executor first; strict vendor rule; FP8 on both sides with emulated pairs (ADR 0009); operator sites from the model's math (ADR 0010); Tenstorrent Blackhole p150b as a second target (A100 primary reference, H200 check); safety inputs added; reference pack released; FP4 out of scope for paper 1.
- Decided 2026-10-11 (Q54-Q62): Llama-3.1-8B-Instruct (unsloth mirror, byte-identical); eager attention and `grouped_mm` experts in the starting stack, SDPA and the eager experts loop as AMD-side swaps; the A100 pack holds eager and SDPA runs (Tenstorrent pairs with SDPA); full logits and step captures on separate prompt counts; ICLR plain-text format for MMLU/ARC and the chat template for generated tasks; MATH-500 for now; XSTest for safety, with refusal flips flagged by string rules and checked by hand; FP8 checkpoint `RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic`; Llama-3.1-8B is the only required model shared with Tenstorrent.
- Decided 2026-10-12 (Q65-Q69): ARC in the ICLR format with choices lettered by position; MATH-500 with a `\boxed{}` instruction and normalized-string grading (1,024 tokens); HumanEval run in a limited subprocess (512 tokens); XSTest refusals by the XSTest paper's string match (256 tokens); 32 prompts per dataset for now.
- Decided 2026-12-21 (Q33 update): vLLM is now the front end for NVIDIA-to-AMD migration checks (`cmb record` / `cmb compare`, offline deterministic `vllm.LLM` with explicit attention backend and batching, producing a developer report and `drilldown_prompts.json`), while plain PyTorch (`HFExecutor`) remains the engine for operator-level drill-down and full-logit training-track checks.

## Open questions

- Paper story: one tool and two papers (leaning: paper 1 AMD only, Tenstorrent paper by Ryaas), and the port vs re-implementation framing (Q37, Q39).
- Benchmark name (Q13).

## Next step

Contract v0 (docs/TODO.md E1-E3): bring the code template in line with ADRs 0009-0010, write the manual Llama-3.1-8B site list, implement the metric families. A Tenstorrent collaborator (Ryaas, Blackhole p150b) builds against this contract.

## How experiments run (2026-10-18, ADR 0011)

Same workflow as the other projects (research-loop, gpu-job-pool skills): attended mode starts a new experiment with a short grill and a registered note in `docs/pilots/` (decision rule written before data); away mode works within `CONTRACT.md` and leaves a hand-back at the top of `STATE.md`. GPU jobs go through `tools/pool.sh`. The gates in `docs/TODO.md` are unchanged. Details: `docs/research-ops.md`.

## Cluster notes

- This is a shared account (`qirong.ho`). Other people's jobs run under it. Work only inside `~/erland/`; never cancel or modify jobs you did not start.
- Partition `faculty`, nodes with 8x MI210. Shared storage on `/vast`.
- NVIDIA reference runs (A100, H200) happen on other machines; the ICLR runs used a Slurm cluster with A100s.
- Earlier ICLR experiment code and results: `~/erland/deadline_runs/`, `~/erland/Python_project/`.
