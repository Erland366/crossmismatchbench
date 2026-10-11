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
| Q11 | Include Apple Metal? | | SUPERSEDED by Q36: Tenstorrent replaces Apple Metal; Metal not planned |
| Q12 | FP8/FP4: separate axis or out of scope? | | SUPERSEDED by Q35 / ADR 0009: FP8 on both sides; emulated pairs allowed |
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
| Q25 | Reference pack for users without NVIDIA hardware | Code + small reference pack (tokens, top-K, probe logits, tier-1 operator data) | DECIDED (2026-10-10, Q47): yes; per model and workload: reference tokens, top-K, probe logits, operator inputs at every site of the site list; format = record schema + artifacts |
| Q26 | Which component counts as the counterpart, and what if none exists? | Declared port or default counterpart; exclude when none | DECIDED with change: still run cases with no port or format differences (approximate counterpart), explain the difference in the analysis |
| Q27 | Same-source bridge step (e.g. Triton) to split device effect from library effect | Standard bridge in every path | DECIDED by Q49: AMD-only accumulation-path swap (Tenstorrent has no Triton) |
| Q28 | Keep an FP64/FP32 high-precision comparison at all, now that NVIDIA is the standard by definition? | Diagnostic only, renamed | DECIDED: high-precision check, tier 1 only, never judges; "oracle" removed from vocabulary |
| Q29 | Role of synthesized models (as in Mind the Gap) | Skip synthesis; model families + structural variants; synthetic inputs in tier 1 | DECIDED (c) |
| Q30 | How experiments tie to the metric families | Every experiment reports at least one upper family (top-K, tokens, task); kernel characterization folded into swap-path attribution | DECIDED (c): seven experiments, table column "metric families reached" |
| Q31 | Top-down pipeline (model -> operator inventory -> run workload -> metric families -> drill down -> swap) as the main structure | Yes; L5 = workload; generalization stated as hypothesis | DECIDED. ADR 0008 |
| Q32 | Abstraction: model-agnostic traced decomposition or manual breakdown of several models? | Manual for 2-3 models first (Llama-3.1-8B, OLMoE); traced decomposer only as a checker that must reproduce them | DECIDED (2026-10-10) |
| Q33 | First executor / framework for the reference | Plain PyTorch (HF) on both tracks; serving framework (vLLM) later as a both-sides serving swap | DECIDED (2026-10-10) |
| Q34 | Audience: vendors (strict identical stacks) or industry (different stacks allowed)? | Strict vendor rule first; looser industry mode later as a tool feature | DECIDED (2026-10-10) |
| Q35 | FP8: AMD-only quantization breaks the matched stack | FP8 on both sides; emulated pairs allowed across generations | DECIDED (2026-10-10): (c) H200<->MI300X when available plus H200-native vs MI210-emulated now; A100<->MI210 both emulated as strict control; H200 native vs emulated as calibration; same checkpoint, W8A8 dynamic per-token, scales after GEMM. ADR 0009 |
| Q36 | Tenstorrent's role | Second target in the main benchmark, replacing Apple Metal | DECIDED (a) (2026-10-10) for the benchmark and tool; which paper reports Tenstorrent -> Q39 |
| Q37 | Story covering AMD and Tenstorrent (port vs re-implementation); extend transfer hypothesis across vendors? | Accept framing; across-vendor transfer as secondary hypothesis | OPEN: user wants an abstraction that covers both even if the papers differ |
| Q38 | Work split and shared contract with the Tenstorrent collaborator | Site names, record schema, metric families shared; TT backend owned by collaborator | DECIDED (2026-10-10): contract = site lists, implementation adapter (op->site map, layout transform, capture/replay), L0 probe interface, record schema, metric-family code; Erland owns these + AMD adapters, Ryaas owns TT adapter + TT L0 probe; contract changes need both |
| Q39 | One tool, two papers? (paper 1 AMD, possible paper 2 Tenstorrent by collaborator) | (a) tool shared, paper 1 with a small TT result if agreed; else (b) | LEANING (b) (2026-10-10): paper 1 AMD only, abstraction must cover both; paper story decided later |
| Q40 | Which levels are shared vs vendor-specific (L0/L1 defined in NVIDIA/AMD terms) | L2-L5 + families shared; L0/L1 generalized, vendor-specific explanations | DECIDED (2026-10-10): L0 = matrix-engine primitive by numeric features; L1 = kernel reduction schedule; both explanatory; TT L0 probing belongs to the TT paper, probe interface defined once |
| Q41 | What an operator site is when implementations fuse differently (TT-NN fuses QKV, FF1/FF3) | Canonical sites from the model's math at the coarsest shared fusion | DECIDED (2026-10-10), sites part revised by Q50: reference layout canonical with value-preserving transforms only, drill-down captures in score mode on both vendors (decode-shape replay in tier 1 later). ADR 0010 |
| Q42 | Tenstorrent runs a re-implementation (tt_transformers), not HF code | Model implementation is a component role; tt_transformers an approximate counterpart; TT-XLA from HF code later as a target-side swap | DECIDED (2026-10-10) |
| Q43 | Tenstorrent counterpart of BF16 | Most faithful setting (BF16, HiFi4, FP32 dest, no approx); BFP8 as a both-sides format with NVIDIA emulating; fidelity/accumulator/approx as target-side swaps | DECIDED (2026-10-10); further TT configurations stay open as additional swaps |
| Q44 | Tenstorrent hardware and its NVIDIA pairing | | DECIDED (2026-10-10): Blackhole p150b; A100 primary reference, H200 second check; always labelled cross-generation |
| Q45 | Models shared across AMD and Tenstorrent | Llama-3.1-8B plus a second TT-supported dense model (Qwen2.5-7B); paper 1 list stays Q16; MoE on TT out until single-chip support | DECIDED (2026-10-10); **premise revisited 2026-10-11**: tt-metal main lists Qwen 2.5 7B only for n300 (Wormhole, TP=2), not for a single p150 -> Q62 |
| Q46 | Inputs beyond the Q17 base set | Add safety (refusal flips); long context with the FP8 KV-cache swap; chat not planned | DECIDED (2026-10-10) |
| Q47 | Reference pack | See Q25 | DECIDED (2026-10-10) |
| Q49 | FP4 and the same-source bridge | FP4/MXFP4 out of scope for paper 1 (emulation as future work); same-source Triton bridge kept as an AMD-only accumulation-path swap | DECIDED (2026-10-10); updates Q12 and Q27 |
| Q50 | What the manual decomposition produces | Site list per model (Erland) + operator inventory per implementation and stack (Erland for HF, Ryaas for Tenstorrent); compared sites derived per pair | DECIDED (2026-10-10); replaces hand-declared canonical/child/region sites. ADR 0010 revised |
| Q51 | Granularity of the site list | Operator level; attention one step; internals only for deliberately unfused runs later | DECIDED (a) (2026-10-10) |
| Q52 | Completeness check | Trace executed ops (PyTorch dispatch on HF; TT-NN op capture, to verify); unmapped ops must be value-preserving; implementation-introduced numeric ops listed | DECIDED (2026-10-10) |
| Q53 | File format | YAML site list and inventories in repo, versioned with model revision, part of the contract | DECIDED (2026-10-10) |
| Q54 | Which Llama-3.1-8B checkpoint: base (meta-llama/Llama-3.1-8B) or Instruct? | Not decided by agent. Site list and HF inventory are identical for both; the local copy is unsloth/Llama-3.1-8B-Instruct@4699cc7 | DECIDED (2026-10-11): Instruct, `unsloth/Llama-3.1-8B-Instruct@4699cc7` (as in ICLR; the user checked it is byte-identical to Meta's weights, so the paper names Llama-3.1-8B-Instruct without a mirror note) |
| Q55 | On which prompts are full-vocabulary logits saved (bitwise and value families need them; 128,256 values per position) | Not decided by agent. Executor saves them for the first `probe_prompts` prompts; families report their denominators | OPEN (raised 2026-10-11 during E4) |
| Q56 | Attention backend for the reference and the starting target (eager as in ICLR, or sdpa) | Not decided by agent. Since 2026-10-11 it is an `attention` component, not a shared setting, so an AMD-side attention kernel swap is possible (swap table); the executor requires it explicitly; the HF inventory is complete for both | OPEN (raised 2026-10-11 during E4) |
| Q57 | MATH variant (original hendrycks/competition_math is gone) | Candidates with pinned revisions in docs/WORKLOADS.md | DECIDED for now (2026-10-11): `HuggingFaceH4/MATH-500@6e4ed1a`. To be revisited before the full benchmark |
| Q58 | Safety set and refusal judge | Candidates with pinned revisions in docs/WORKLOADS.md | OPEN (raised 2026-10-11 during E9) |
| Q59 | Prompt format: chat template, answer extraction, questions per dataset, training-track corpus | See docs/WORKLOADS.md | OPEN (raised 2026-10-11 during E9) |
| Q60 | MoE experts implementation (HF `eager` loop, `batched_mm`, `grouped_mm`) | Not decided by agent. An `experts` component (since 2026-10-11), required for MoE models and refused for dense ones. Fact: transformers 5.13.0 defaults to `grouped_mm`, and the ICLR scripts never set it, so the ICLR OLMoE runs most likely used `grouped_mm` (not verified from their records) | DECIDED (2026-10-11): `grouped_mm` (transformers default, likely the ICLR setting) in the starting stack; the HF eager per-expert loop is an AMD-side swap |
| Q61 | Which pre-quantized FP8 checkpoint supplies the shared weights and weight scales (ADR 0009) | Not decided by agent. `fp8.py` takes FP8 weights plus per-channel or per-tensor scales; `from_linear` quantizes BF16 weights per channel for tests | OPEN (raised 2026-10-11 during E10) |
| Q62 | Second dense model shared with Tenstorrent, now that Qwen2.5-7B is not listed for a single p150 (tt-metal main, read 2026-10-11) | Not decided by agent. Options: run Qwen2.5-7B on the p150b anyway (unlisted, may not fit or work), pick another model tt_transformers lists for p150, or keep Llama-3.1-8B as the only shared model | DECIDED (2026-10-11): Llama-3.1-8B is the only required shared model (the only LLM tt-metal lists for a single p150, re-read 2026-10-11). Qwen2.5-7B on the p150b is a stretch goal Ryaas tries in R1; if it does not run, the Tenstorrent paper covers one model and says so |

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
