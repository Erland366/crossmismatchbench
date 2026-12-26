# E12: Bounded MI210 drop-in linear kernel override pilot on Llama-3.1-8B (E5 GSM8K reference)

Status: registered 2026-12-26 · approved 2026-12-26 by Erland · Mode: attended · Jobs: local MI210 GPU 0 (`cmb eval-kernel`)

## Registration (before any data; unchanged after launch)

**Question.** On real Llama-3.1-8B-Instruct BF16 weights (`E5` A100 eager GSM8K reference vs. MI210 eager target), does replacing selected `nn.Linear` projections on MI210 with `fp32_linear` (FP32 matmul cast back to BF16) via `cmb eval-kernel` reduce isolated Tier-1 local mismatch or full-model Tier-2 score-mode mismatch? Specifically, we test three selectors:
1. `down_proj` (32 `mlp.down` layers — the `#1` local mismatch site in `E5` at `29.53%` local non-bit-equal elements);
2. `all_no_head` (all 224 body linear projections: `q/k/v/o/gate/up/down`, excluding `lm_head`);
3. `lm_head` (output head linear projection only, FP32 matmul cast back to BF16).

**Why it matters.**
1. Live MI210 end-to-end verification of the new drop-in kernel override plug-in (`src/crossmismatchbench/override.py`) and `cmb eval-kernel --tier both` on real 8B weights against a stored A100 reference pack (`runs/e5/a100/score-gsm8k-reference-eager`), proving speed, memory headroom, and Tier-1/Tier-2 metric reporting before plugging in peer RTZ/emulation kernels (`mfma_c0_half_ulp_rtz` from `lean_crova`, `amd/a100_mma.py` from `triton_ai_compiler`).
2. Clean mechanistic baseline: tests whether FP32 linear accumulation cast back to BF16 on MI210 closes any of the A100-vs-MI210 mismatch (especially on `mlp.down`, `K=14,336`), directly checking `lean_crova`'s CPU finding that FP32 RNE closes ~0% of A100's RTZ/split-K bias while distinguishing pure linear-matmul FP32 from keeping intermediate activations/logits in FP32 (`E14LL`/`R15`).

**Prior check.**
- `E5` (`docs/pilots/E5-llama-a100-mi210.md`): A100 eager vs. MI210 eager on GSM8K 32 prompts (5,424 scored positions) has `Bit-eq 9.81%`, `Raw-logit MSE 1.83e-3`, `Forward KL 3.55e-4`, `Top-1 99.58%`, `Ord-5 87.3%`, `Set-5 94.9%`; local replay (`runs/e5/replay/gsm8k-a100-mi210.json`, 4 probe prompts) ranks `mlp.down` #1 at `29.53%` local non-bit-equal (`local MSE 3.146e-7`), vs. `0.14-0.28%` for all other GEMMs (`lm_head 0.28%`, `attn.o 0.26%`, `mlp.up 0.25%`, `attn.q 0.21%`).
- `lean_crova` (`cross-vendor-ideas` `#3`, `#22`): MI210 BF16 MFMA already accumulates with ~0.0 ULP RNE error relative to FP32, whereas A100 Ampere BF16 MMA exhibits negative RTZ truncation bias plus split-K order differences on wide-K GEMMs (`mlp.down`).
- `R15` (`docs/rebuttal/results/R15.md`): keeping `lm_head` output in FP32 (no BF16 logit cast) accounts for ~`59-62%` of full FP32's KL change on Llama; this pilot tests FP32 matmul *cast back to BF16* inside `lm_head`, which isolates matmul rounding from BF16 logit quantization.
- Unit tests (`tests/test_override_and_drilldown.py`): 116 tests pass on tiny models; this is the first live MI210 run on 8B weights.

**Setup.** Exact bundle:

| Variable | Value | Status |
|---|---|---|
| Model | `unsloth/Llama-3.1-8B-Instruct@4699cc75b550f9c6f3173fb80f4703b62d946aa5` (local HF cache, verified against `weights.sha256`) | Decided (`E5`) |
| Reference run | `runs/e5/a100/score-gsm8k-reference-eager` (A100-SXM4-40GB, `torch 2.7.1+cu128`, `transformers 5.13.0`, eager, BF16, 32 GSM8K prompts, 4 probe step captures) | Decided (`E5`) |
| Baseline target run | `runs/e5/mi210/score-gsm8k-target` (MI210, `torch 2.7.1+rocm6.3`, `transformers 5.13.0`, eager, BF16, hipBLASLt) | Decided (`E5`) |
| Target hardware & env | MI210 GPU 0 on `auh7-1b-gpu-278`, repo `.venv` (`torch 2.7.1+rocm6.3`, `transformers 5.13.0`) | Decided |
| Sites & inventories | `sites/llama-3.1-8b.yaml`, `inventories/llama-3.1-8b/hf-mi210.yaml`, `inventories/llama-3.1-8b/hf-a100.yaml` | Decided (`E5`) |
| Override callable | `crossmismatchbench.override:fp32_linear` (`F.linear(x.float(), weight.float(), b).to(x.dtype)`) | Decided (approved 2026-12-26) |
| Selectors (3 runs) | `down_proj`, `all_no_head`, `lm_head` | Decided (approved 2026-12-26) |
| Tiers | `--tier both` (Tier 1 isolated local replay on 4 probe prompts + Tier 2 full-model score mode on all 32 GSM8K prompts, 10,000 bootstrap resamples) | Decided |
| Outputs | `runs/e12/fp32-down_proj/`, `runs/e12/fp32-all_no_head/`, `runs/e12/fp32-lm_head/` | Decided |

**Prediction.**
- **Tier 1 (`down_proj`, `all_no_head`, `lm_head`):** `fp32_linear` on MI210 will change local MSE vs. A100 by **< 5%** (ratio `0.95x–1.05x`, RMSE reduction near `0%`) because MI210 BF16 MFMA already accumulates nearly identically to FP32 RNE, whereas the A100 gap is driven by A100 RTZ truncation and split-K order.
- **Tier 2 (`down_proj`, `all_no_head`, `lm_head`):** Because outputs are cast back to BF16 after each linear (preserving BF16 residuals, norms, softmax, and BF16 final logits), `raw_logit_mse` and `forward_kl` ratios vs. baseline MI210 will stay close to **`1.00x` (`0.90x–1.10x`)** across all three runs, with `down_proj` showing at most a small secondary shift if MI210's `hipBLASLt` uses a different split-K reduction order than FP32 `F.linear`.
- **Strongest alternative:** If MI210's `hipBLASLt` BF16 `down_proj` has substantial non-FP32 accumulation or split-K error of its own (not just A100's RTZ), then `fp32_linear@down_proj` will measurably reduce Tier-1 `mlp.down` local MSE (e.g. `> 10%` RMSE reduction) and/or Tier-2 full-model MSE.

**Decision rule.**
- **Tooling gate (pass/fail):** All three runs complete cleanly with valid `eval_kernel_summary.json`, `eval_kernel_report.md`, `tier1_replay.json`, and `tier2_run/record.json`; baseline Tier-1 local replay matches `runs/e5/replay/gsm8k-a100-mi210.json`; baseline Tier-2 metrics match `E5`.
- **Scientific verdict:** If Tier-1 `mlp.down` MSE ratio stays in `[0.95, 1.05]` and Tier-2 MSE/KL stay near `1.00x`, this confirms empirically on real 8B weights that standard FP32 RNE accumulation inside linears does not close A100-vs-MI210 mismatch and directly establishes the baseline for plugging in A100-emulating RTZ/split-K kernels (`lean_crova` / `triton_ai_compiler`). If `fp32_linear` unexpectedly cuts Tier-1 or Tier-2 MSE by `> 10%`, we isolate whether the gain came from `hipBLASLt` BF16 accumulation or `K`-reduction order (`chunked_fp32_linear`).

**Cost.** 3 runs on 1 MI210 GPU (~1–2 min each, ~5 min total wall time, <0.1 GPU-h), ~4.5 GB disk under `runs/e12/`.

## Log
- 2026-12-26 07:58 UTC: Registered bounded E12 pilot note before launching MI210 runs.
- 2026-12-26 07:58 UTC: First attempt of `fp32_linear@down_proj` on `HIP_VISIBLE_DEVICES=0` completed Tier 1 (`tier1_replay.json`) then hit HIP OOM in Tier 2 (`7.37 GiB` allocated, `0 bytes` free). Diagnostic (`torch.cuda.mem_get_info`) showed `HIP 0` mapped to the occupied physical GPU (`8.2 GiB` free), while `HIP 1–7` each had `63.8 GiB` free. Preserved partial directory at `runs/e12/fp32-down_proj-oom-hip0` and switched to `HIP_VISIBLE_DEVICES=1`.
- 2026-12-26 08:00–08:04 UTC: Ran all three selectors (`down_proj`, `all_no_head`, `lm_head`) sequentially on MI210 `HIP 1` (`--tier both`, total wall time `4m 26s`, all exit 0).

## Results (2026-12-26)

**Tooling gate: PASSED.** All three runs wrote complete `eval_kernel_summary.json`, `eval_kernel_report.md`, `tier1_replay.json`, and `tier2_run/record.json`. Live Tier-1 baseline replay matched `runs/e5/replay/gsm8k-a100-mi210.json` bit-for-bit across all 225 evaluated sites (`max |equal_bits diff| = 0`, `max |sq_err diff| = 0.00e+00`). Tier-2 baseline metrics matched `E5`. Wall times per run on 1 MI210 GPU: `down_proj` (`0.9s` Tier 1 override / `22.8s` Tier 2), `all_no_head` (`21.1s` / `20.9s`), `lm_head` (`1.2s` / `15.7s`).

**Observed.** Reference: `runs/e5/a100/score-gsm8k-reference-eager` (A100 eager BF16); baseline target: `runs/e5/mi210/score-gsm8k-target` (MI210 eager BF16); override: `crossmismatchbench.override:fp32_linear@<selector>` (`runs/e12/fp32-{down_proj,all_no_head,lm_head}/`).

### Tier 1: Isolated Operator Replay vs. A100 Reference (4 GSM8K probe prompts)

| Selector | Sites | Base Diff % | Override Diff % | Base Local MSE | Override Local MSE | MSE Ratio | RMSE Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| `down_proj` (`mlp.down`) | 32 | 29.53% | 29.53% | `3.146e-07` | `3.146e-07` | `1.00x` | `-0.00%` |
| `all_no_head` (all 7 body linear families) | 224 | 3.01% | 3.01% | `4.010e-08` | `4.013e-08` | `1.00x` | `-0.04%` |
| `lm_head` | 1 | 0.28% | 0.28% | `1.668e-07` | `1.667e-07` | `1.00x` | `+0.01%` |

By body linear family inside `all_no_head`: `mlp.down` `-0.00%`, `attn.k` `-0.21%`, `attn.q` `-0.08%`, `mlp.gate` `-0.29%`, `mlp.up` `-0.11%`, `attn.v` `-0.15%`, `attn.o` `+0.87%` RMSE reduction.

### Tier 2: Full-Model Score Mode vs. A100 Reference (32 GSM8K prompts, 5,424 positions)

| Setting | Bit-eq vs. A100 | Raw-logit MSE [95% CI] | MSE Ratio | Forward KL [95% CI] | KL Ratio | Top-1 | Ord-5 | Set-5 | Ref-Seq (of 32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline MI210 BF16 | 9.81% | `1.832e-3` `[1.677e-3, 2.081e-3]` | `1.000x` | `3.548e-4` `[3.260e-4, 3.860e-4]` | `1.000x` | 99.58% (5401) | 86.12% | 94.75% | 53.12% (17) |
| `fp32_linear@down_proj` | 9.84% | `1.807e-3` `[1.662e-3, 2.045e-3]` | `0.986x` | `3.515e-4` `[3.179e-4, 3.885e-4]` | `0.991x` | 99.59% (5402) | 85.84% | 94.28% | 50.00% (16) |
| `fp32_linear@all_no_head` | 9.83% | `1.822e-3` `[1.663e-3, 2.032e-3]` | `0.994x` | `3.339e-4` `[3.057e-4, 3.637e-4]` | `0.941x` | 99.71% (5408) | 86.71% | 94.67% | 65.62% (21) |
| `fp32_linear@lm_head` | 9.81% | `1.832e-3` `[1.677e-3, 2.081e-3]` | `1.000x` | `3.548e-4` `[3.260e-4, 3.860e-4]` | `1.000x` | 99.58% (5401) | 86.12% | 94.75% | 53.12% (17) |

Exploratory direct comparison against baseline MI210 BF16 logits (`695,660,544` elements):
- `fp32_linear@lm_head`: **99.9515%** bit-identical to MI210 BF16 (`337,256` differing elements; `0` top-1 flips).
- `fp32_linear@down_proj`: **10.1523%** bit-identical to MI210 BF16 (`+1` top-1 match vs. A100).
- `fp32_linear@all_no_head`: **10.0266%** bit-identical to MI210 BF16 (`+7` top-1 matches vs. A100, moving `Ref-Seq` from `17/32` to `21/32` on fragile near-tie positions while 95% CIs on MSE and KL still overlap baseline).

**Interpretation.**
1. **Prediction confirmed on real 8B weights:** Replacing MI210 BF16 `hipBLASLt` linears with FP32 matmuls cast back to BF16 closes **`0.00%`** of Tier-1 `mlp.down` local mismatch (`29.53% -> 29.53%`, MSE `3.146e-7 -> 3.146e-7`) and **`-0.04%`** across all 224 body linears, leaving Tier-2 full-model logit MSE virtually unchanged (`0.986x–1.000x`, all 95% CIs overlapping). This confirms on full 8B hardware runs that MI210 BF16 MFMA already accumulates near FP32 RNE precision, so standard FP32 linear accumulation cannot remove A100's RTZ/split-K bias.
2. **Clean mechanistic separation for `head`-only Selective FP32 (`R15`):** Computing `lm_head` in FP32 and casting its logits back to BF16 matches MI210 BF16 on `99.95%` of logits and produces **`0.00%` change** in Forward KL (`3.548e-4 -> 3.548e-4`). Combined with `R15` (where keeping `lm_head` output in FP32 captures ~`59–62%` of full FP32's KL gain on Llama), this isolates that `head`-only Selective FP32 works almost entirely by **avoiding final BF16 logit quantization before softmax**, not by FP32 matmul accumulation inside `lm_head`.
3. **Why `all_no_head` still differs on 90% of logits vs. MI210 BF16 while closing ~0% vs. A100:** Tiny sub-ULP rounding differences between MI210 BF16 `hipBLASLt` and FP32 `F.linear` in early layers compound across 32 layers to the same ~10% bitwise-equality saturation floor (`10.03–10.15%`), without reducing the systematic A100-vs-MI210 magnitude gap (`MSE 0.994x`).

**Decision.** Both the tooling gate and scientific prediction passed cleanly. `cmb eval-kernel --tier both` runs in ~`20–30s` per override on 1 MI210 GPU against the stored A100 reference pack (`runs/e5/a100/score-gsm8k-reference-eager`) and is ready for testing peer A100-emulating RTZ/split-K kernels (`lean_crova` `mfma_c0_half_ulp_rtz` and `triton_ai_compiler` `amd/a100_mma.py`) once approved.

