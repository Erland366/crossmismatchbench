# Open questions (grilling log)

Working list only; resolved answers move into CONTEXT.md (terms) or docs/adr/ (decisions).

| # | Question | Recommended | Status |
|---|---|---|---|
| Q1 | Core contribution: benchmark, propagation finding, or tool? | Propagation finding; benchmark as vehicle, tool as artifact | DECIDED: benchmark + reusable tool (e.g. for kernel developers) + propagation analysis. ADR 0001 |
| Q2 | Level ladder: L0 instruction, L1 kernel, L2 operator, L3 layer, L4 logits, then the five metric families, then L5 downstream training | All levels; L1-L4 per configuration, L0 once per hardware, L5 one case study | DECIDED: all levels (CONTEXT.md) |
| Q3 | Which changes vary: vendor only, or broader stack changes? | Broader but traceable to a low-level cause; BF16 anchor; FP8/FP4 separate or out | DECIDED: broader stack changes, BF16 anchor. FP8/FP4 handling -> Q12 |
| Q4 | Positioning vs DriftBench | Explain their systematic/idiosyncratic split with measured low-level features | DECIDED: different kind of paper; related work, not a target to explain |
| Q5 | Hardware and compute available | User to state (A100 + MI210 known) | ANSWERED: A100, MI210, H200; maybe MI300X credits; RunPod; Apple Metal considered -> Q11 |
| Q6 | Venue and timeline | NeurIPS D&B if benchmark-led; MLSys if systems/explanation-led | ANSWERED: MLSys preferred (2027 deadline 30 Oct 2026, likely too soon), ICML otherwise; plenty of time, quality first |
| Q7 | Canonical term and docs location | "mismatch"; docs in next_benchmark/ | DECIDED: keep "mismatch"; name idea "Cross-mismatchBench" -> Q13 |
| Q8 | Include a predictor? none / cheap-probe / per-prompt flip risk | Per-prompt flip risk (logit gap vs target noise), cheap-probe wrapper | DECIDED: report per-prompt fragility as a measurement, no predictor |
| Q9 | Unit under test: whole stack pairs, or swap one component (e.g. a new kernel) with everything else fixed? | Swap paths (round 3) | DECIDED: swap paths. ADR 0002 |
| Q10 | Which reference(s): production reference only, or also a high-precision oracle? | | DECIDED: NVIDIA stack is the reference (as in ICLR paper); FP64 later reduced to a tier-1 high-precision check (Q28). Which NVIDIA stack -> Q14 |
| Q11 | Include Apple Metal? | | DECIDED: yes, as a portability demonstration, not the main story |
| Q12 | FP8/FP4: separate axis or out of scope? | | PROVISIONAL: separate format axis, both same-format and BF16-vs-low-format comparisons. USER WANTS TO REVISIT. Leaning: FP8 mainly in inference track |
| Q13 | Benchmark name | | DEFERRED |
| Q14 | Which NVIDIA stack is the reference (GPU, software, format)? | | DECIDED: one reference per generation (A100<->MI210, H200<->MI300X), plain PyTorch + default libs, reference format matches target. A100 vs H200 calibration DROPPED (NVIDIA is the standard by definition, ADR 0007). Format by workflow -> Q15 |
| Q15 | Organize the benchmark by workflow (training vs inference), each with its own reference format and primary metric families? | | DECIDED: two tracks for now. ADR 0003 |
| Q16 | Models | Dense + MoE <=14B per generation pair (Llama-3.1-8B, OLMoE); larger MoE (e.g. Qwen3-30B-A3B) on H200<->MI300X only | DECIDED, plus Jais kept as a format-failure edge case |
| Q17 | Workloads | Inference: MMLU/ARC, GSM8K/MATH, HumanEval. Training: distillation corpus log-probs, math rollouts | DECIDED as base set; benchmark must accept more workloads |
| Q18 | Local vs accumulated mismatch | Measure both at every level; replay on a probe subset | DECIDED |
| Q19 | Downstream (L5): distillation only or RL too | Distillation fixed properly; RL stretch | DECIDED: (b) distillation linked to swap-step attribution and fragility; RL stretch. ADR 0004 |
| Q20 | Run-to-run noise floor | Self-repeat control per stack; swap step counts only above floor | DECIDED. User: focus is cross-vendor mismatch -> Q24 |
| Q21 | Kernel developer plug-in | Two tiers: operator harness (L0-L2) + model run via operator override | DECIDED. ADR 0005 |
| Q22 | What gets released | Reference artifacts (tokens, top-K, probe logits), per-prompt metrics, recorded operator inputs | PARTLY: code yes, raw logits no; rest not thought through -> Q25 |
| Q23 | Show usefulness | Tier-1 ranking vs tier-2 ranking, rank correlation with CIs | DECIDED |
| Q24 | Cross-vendor focus vs broad stack changes | Cross-vendor headline; other steps explain it | DECIDED: every comparison is cross-vendor between matched stacks; non-vendor settings changed on both sides together; kernels may differ if one is a counterpart (port) of the other. ADR 0006 |
| Q25 | Reference pack for users without NVIDIA hardware | Code + small reference pack (tokens, top-K, probe logits, tier-1 operator data) | LEANING YES, user wants to think more |
| Q26 | Which component counts as the counterpart, and what if none exists? | Declared port or default counterpart; exclude when none | DECIDED with change: still run cases with no port or format differences (approximate counterpart), explain the difference in the analysis |
| Q27 | Same-source bridge step (e.g. Triton) to split device effect from library effect | Standard bridge in every path | PARKED: Triton in scope; bridge kept as a possibility and listed as an open concern in the supervisor proposal |
| Q28 | Keep an FP64/FP32 high-precision comparison at all, now that NVIDIA is the standard by definition? | Diagnostic only, renamed | DECIDED: high-precision check, tier 1 only, never judges; "oracle" removed from vocabulary |
| Q29 | Role of synthesized models (as in Mind the Gap) | Skip synthesis; model families + structural variants; synthetic inputs in tier 1 | DECIDED (c) |
| Q30 | How experiments tie to the metric families | Every experiment reports at least one upper family (top-K, tokens, task); kernel characterization folded into swap-path attribution | DECIDED (c): seven experiments, table column "metric families reached" |
| Q31 | Top-down pipeline (model -> operator inventory -> run workload -> metric families -> drill down -> swap) as the main structure | Yes; L5 = workload; generalization stated as hypothesis | DECIDED. ADR 0008 |

## Notes from reading DriftBench
- PRI = XGBoost on 19 one-hot identity columns + 36 pairwise interactions + 1 undescribed derived feature; target = flip rate vs H100/FP16/vLLM over 420 (config, workload) rows.
- Held-out category's one-hot is all zeros in training, so PRI cannot learn anything about an unseen GPU/framework/model; high hardware R² reflects hardware's small effect at fixed precision.
- Physics features (bandwidth, TFLOPS, cache, mantissa bits) were rejected as memorization; none encodes accumulation order or the kernels that ran.

## Novelty check (2026-09-28)
- Closest: Mind the Gap (arXiv 2511.11601; H200 baseline vs MI300X/Intel/Ascend/Mac, general ML models, tolerance pass/fail, open pipeline) and HEAL/MCR-Bench (arXiv 2606.21023; layer-wise propagation vs flips, NVIDIA nondeterminism).
- Fragility overlaps MarginGate (arXiv 2605.30218; margin vs perturbation bound, NVIDIA only): position as its test applied to cross-vendor noise.
- L0 builds on FTTN (2403.00232) and MMA-Sim (2511.10909). Replay relates to Stage-replay (2607.28495).
- Still new: cross-vendor LLM mismatch across five metric families, swap-path attribution with ported kernels, kernel-developer tool, downstream attribution.
- ICLR paper does not appear to cite Mind the Gap; consider for rebuttal.
