# Work log

## 2026-10-10/11: first overnight session (agent, unattended)

**Scope authorized:** "work on anything safe that moves towards the goal". The
agent ran no gated pilot, submitted no cluster jobs, and made no scientific
choices. All commits are on `master` (no remote).

### Built

- **Contract v0 (E1):** site lists, operator inventories, compared sites derived from exposure, the implementation adapter with its value-preserving check, the L0 probe interface, cross-generation pairs, calibration pairs, and reference packs.
- **Decomposition (E2, E2b, E8):**
  - Llama-3.1-8B, 452 steps;
  - OLMoE-1B-7B, 260 steps, router and experts included;
  - Qwen2.5-7B.
  - The HF inventories pass a completeness check that traces every ATen op of a real forward on the MI210 (Qwen2.5 only on a tiny config, because its weights are not local). GPU kernels are attributed to each step (`*.kernels.json`).
- **Metric families (E3):** ported from the ICLR appendix and `deadline_runs/compare.py`.
- **Executor (E4):** score and generate modes and step capture. It realizes stack components and rejects unknown ones: model_impl, the GEMM library (hipBLASLt or rocBLAS), and FP8.
- **Replay and drill-down (E6), scripts:** run, compare, replay, profile, check.
- **FP8 W8A8 (E10):** emulated and native linears, unit-tested, never run on a model.
- **Tier 1 operator harness (ADR 0005):** it replays recorded inputs into single operators without a forward, in about 8 s for all 450 Llama steps. It agrees bit for bit with the tier-2 replay.
- **L0 (E11):** the earlier MFMA probe is wrapped as an L0 probe. It reproduces the August MI210 capture bit for bit (20 of 20 cases).
- **Docs:**
  - `docs/TENSTORRENT_GUIDE.md`, the hand-off guide for Ryaas;
  - `docs/WORKLOADS.md`, with pinned dataset revisions;
  - `docs/pilots/E5-llama-a100-mi210.md`, the pilot card, which needs approval.

### Bugs found and fixed (all in code written this session)

1. **Eager attention lost its causal mask while the capture wrapper was installed.**
   - Cause: the wrapper was registered under a new backend name, and transformers keys mask construction on that name.
   - Effect: score-mode runs with captures under `attn=eager`, and eager kernel profiles, were non-causal.
   - Fix and checks: the wrapper is now registered under the backend's own name, with a regression test. The real-model inventory checks and profiles were re-run.
   - The invalid smoke outputs are kept in `runs/invalid-attention-wrapper-bug/`. They were never used as evidence.
2. **Generate-mode comparisons computed logit and top-K families along each side's own rollout** (found by an independent review agent). Generate runs now give token agreement only, and score runs must share token ids, which is checked.
3. **`replay_local.py` did not rebuild the target stack** (review). It now rebuilds the stack from the target run's record.
4. **Smaller review findings:**
   - recorded top-K now uses native argmax and top-5;
   - router agreement uses the actual selections and is wired into the comparison;
   - integer sites are compared by exact equality;
   - FP8 is tied to a shared `format` setting and refused for MoE;
   - unknown settings raise;
   - hidden shared steps raise instead of merging across layers;
   - `where` is value-preserving only at model scope;
   - the replay JSON merge and the dotted-filename bugs are fixed.

5. **Design fix:** the attention backend and the MoE experts implementation are now **components** (`attention`, `experts`), not shared settings. Kernel choices can then be AMD-side swaps, as the proposal's swap table says. Shared settings are now dtype, batch size, KV cache and number format.
6. **A second review** of the fixes and the newer code found no silent wrong-number bugs. Its smaller findings are fixed:
   - The grouping check works per layer instead of by adjacency. The adjacency version wrongly blocked hiding v until attention.
   - Comparison records carry every result: token agreement, recorded top-K and router agreement.
   - The eager attention wrapper accepts only model families checked to use their own eager function.
   - Tier 1 refuses FP8, because it would quantize on CPU.
   - The replay scripts check the target device and checkpoint.
   - A dense model refuses an experts component.
   - The L0 script names unvalidated cases.

### Observations (smoke tests only, not results)

- An MI210 self-repeat is bit-identical at every site for Llama and OLMoE, which agrees with the ICLR audit.
- **Score-mode and generate-mode logits differ on the same positions** (one prompt 91% bit-equal, the other 100%). This comes from shape-dependent GEMM kernels: one long forward against many growing forwards. Which mode a family is computed in therefore matters.
- **hipBLASLt picks different MFMA instructions per GEMM** within one Llama layer: `MI16x16x1` for q/k/v/o/down, `MI32x32x1` for gate/up/lm_head.
  - A new `tl.dot` probe (`scripts/l0_mfma_shapes.py`) first reproduced the inline-assembly capture on its 32x32 path (20/20).
  - On all 21 feature cases (one 32×32×16 tile: one 16x16x16 instruction per output block against two chained 32x32x8), `v_mfma_f32_16x16x16bf16_1k` gave the same output bits. This says nothing yet about hipBLASLt GEMMs with K=4096, where the tiling and the order of partial sums (L1) differ as well.
  - Output: `runs/l0-mfma-shapes-mi210.json`, which is not committed (runs/ is git-ignored).
- **On the OLMoE smoke prompts, the router's 8th and 9th expert probabilities are exactly tied** at some position (`router_gap_min` = 0).
- **transformers 5.13 defaults OLMoE to `grouped_mm` experts.** The ICLR OLMoE runs likely used it (Q60).

### Waiting on the user

- Approve or edit the E5 pilot card.
- Settle the open choices Q54 to Q61 (`docs/OPEN_QUESTIONS.md`).
- Sign off contract v0 (S1) with Ryaas.
- E13 citation and paper figures: arXiv is blocked by the cluster proxy, so they need checking from another machine.
