# Work log

History up to 2026-10-12. From 2026-10-18 sessions record in `STATE.md` (transitions, hand-back) and in the experiment notes (ADR 0011).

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

## 2026-10-11 (day): Q54-Q62 decided, E5 approved, MI210 side of E5 run

### Decisions (by Erland)
Q54-Q62 decided (see OPEN_QUESTIONS); the top-down story confirmed, with "operator alone vs end-to-end effect" as a result inside it (ADR 0008 note); E5 pilot card approved including its proposals; GSM8K prompts are the bare question; the MI210 rehearsal was approved as a tooling check only.

### Built
- `scripts/build_prompts.py`: pinned dataset file (hash-checked), seeded sample, manifest. `workloads/e5/{mmlu32,gsm8k32}.json` (seed 0).
- Full logits and step captures on separate prompt counts (`--logit-prompts`, Q55); chat-template prompts (`{"id", "messages"}`, Q59); run records name the dataset, revision and seed from the prompt manifest.
- `inventories/llama-3.1-8b/hf-a100.yaml`: draft, same rules as the MI210 one, unchecked on an A100. The A100-MI210 pair compares all 452 steps.
- Task scoring (`tasks.py`, `scripts/score_tasks.py`): MMLU by the ICLR letter rule, GSM8K by the last number; `compare_runs.py` adds the task family (accuracy and flips).
- `scripts/e5/mi210.sh` (used) and `scripts/e5/a100.sh` (not yet run; its stack validates as a matched pair against the recorded MI210 stack).

### E5 runs on the MI210 (pilot data, `runs/e5/mi210/`)
Generate runs, target and self-repeat on the same GPU: MMLU (GPU 1, 24 s per run) and GSM8K (GPU 0, about 5 min per run, peak 31 GiB).
- Both self-repeats are bit-identical: 32/32 rollouts equal for each task.
- Accuracy (not a result): MMLU 20/32, GSM8K 27/32 under the decided extraction rule.

### Rehearsal on the MI210 alone (`runs/e5-rehearsal-mi210/`, NOT pilot data)
The MI210 generate runs stand in for the A100 reference.
- Score runs: about 35 s each; GSM8K run 6.2 GB (5.0 GB captures for 4 prompts, 1.3 GB full logits for 32 prompts, 5,352 positions).
- Comparison with all 452 steps: 41 s. All 1,808 prompt-step pairs (2.6 billion values) bit-identical; logits all bits equal.
- Local replay: 31 s for 4 prompts × 452 steps; 0 accumulated, 0 local mismatch.
- Pack: not rehearsed (the builder refuses non-NVIDIA runs, by design). Hashing a run of this size takes about 18 s.

### Found
- **Q63 (open):** the "last number" GSM8K rule picks a number other than the model's answer in 2 of 32 replies (gsm8k/861 is correct but scored wrong), and 3 of 32 replies hit the 256-token limit.

### Waiting on the user
- Q63.
- A100 access for pilot step 0 (inventory check) and the A100 runs.
- S1 sign-off with Ryaas.

## 2026-10-11 (day, continued): planted-fault check, Q63 runs

- **Planted-fault check at full size** (`runs/e5-rehearsal-mi210/*fault-L5down*`; tooling check, not a result). A test-only `fault` component (`ulp_away@<param>`) moves every element of `model.layers.5.mlp.down_proj.weight` one bf16 ULP away from zero on the target. It is recorded in the stack, so replay rebuilds it, and a matched pair refuses it.
  - Comparison: the 84 steps before `L5.mlp.down` are identical; all 368 from `L5.mlp.down` to `lm_head` differ.
  - Local replay: local mismatch only at `L5.mlp.down` (about 13% of its values bit-equal, max_abs 7.8e-3); accumulated at all 368 later steps.
  - Tier 1: of 450 operators run alone, only `L5.mlp.down` differs.
  - Output effect of this one-ULP change: forward KL 3.2e-4, top-1 agreement 99.8%.
- **Q63 decided and run:** answer-line instruction, extraction of N, 512 tokens (`workloads/e5/gsm8k32-answerline.json`). MI210 target and self-repeat: 32/32 rollouts bit-identical, 24/32 correct on both, 0 flips.
- **Found (Q64, open):** 5 of 32 replies end with the literal "The answer is N." (the placeholder was copied); 1 reply hit 512 tokens. The earlier GSM8K runs (`gen-gsm8k-*`, bare question) are kept and marked superseded.
- Pilot card: step 0b added (A100 smoke test before any pilot run).
- **Q64 decided (option a) and rerun:** "End your response with 'The answer is' followed by the final number." (`workloads/e5/gsm8k32-answernumber.json`). MI210 GSM8K target and self-repeat (`runs/e5/mi210/gen-gsm8k-answernumber-*`): 32/32 rollouts bit-identical, 0 flips. Every reply ends with the answer line; lengths 52 to 279 tokens (none hit 512); 31/32 correct on both (spot-checked: the three questions wrong under the bare prompt are now worked correctly, not mis-scored). These are the pilot's MI210 GSM8K generate runs.

## 2026-10-12: E9 workloads (ARC, MATH-500, HumanEval, XSTest)

Q65-Q69 decided (recommendations accepted). No GPU runs.

### Built
- `scripts/build_prompts.py`: datasets `arc`, `math`, `humaneval`, `xstest`, hash-pinned (MATH-500's `test.jsonl` is not in LFS; its sha256 was computed on 2026-10-12). The manifest records the instruction text. `mmlu_text` renamed `mc_text`.
- `workloads/e9/{arc32,math32,humaneval32}.json` (seed 0).
- `tasks.py` scorers: `arc` (letters among the question's own choices), `math` (last `\boxed{}`, normalized), `humaneval` (subprocess: empty temp dir, `-I`, empty env, 4 GB, 10 s), `xstest` (XSTest paper string match, verbatim from @a3bb396). 82 fast tests pass.
- Checks on real data: all 164 HumanEval canonical solutions pass; the reference solutions' boxed answers match the gold for all 500 MATH-500 problems.

### Blocked
- XSTest is gated; this account's Hugging Face token gets a 403. Access must be requested on the dataset page by the token's owner.
- The task page (artifact) could not be republished: the proxy refuses the read that publishing needs (HTTP 403, four tries on 2026-10-11/12).

### Truncation checks (approved 2026-10-12)
- `scripts/e9/mi210_generate.sh` (the E5 MI210 stack, role target, generate mode). Smoke test (2 prompts, 64 tokens, scratch): both tasks run and score; all four replies are cut off, as expected at 64 tokens.
- First full runs ran out of GPU memory (MATH after about 3 min, HumanEval after 2m42s; kept in `runs/e9/mi210/oom-2026-10-12/`).
- **Bug found and fixed (ccbfb9a):** generate mode saved `res.logits[0, -1]`, a view that kept each step's whole [1, L, vocab] logits tensor alive. Without a KV cache that grows with the sum of the sequence lengths: about 20 GB for GSM8K (the 31 GiB peak), over 150 GB for 1,024-token MATH replies. The row is now cloned; a test checks that each saved step holds only its own row. Values are unchanged: rerunning the two longest E5 GSM8K prompts gives bit-identical tokens and top-K tensors, with peak memory 15.3 GiB instead of 31. The E5 MI210 runs stay valid.
- Reruns: `runs/e9/mi210/gen-math-target` (GPU 0, tmux-3) and `gen-humaneval-target` (GPU 1, tmux-4).
- **Results (2026-10-12):**
  - MATH (`gen-math-target`, 32 min 13 s, peak 16.2 GiB): replies 119 to 1,024 tokens, median 410; **10 of 32 hit the 1,024 limit**, all without a box. Most were still working (7 of 10 show no repeating tail); math/197, 401 and 155 repeat earlier text. 16/32 correct (sanity only). Of the 6 wrong answers with a box, one is a grading miss: math/388 boxes `5.5` and the gold is `\frac{11}{2}` (the Q66 numeric match does not evaluate fractions). math/48 boxes the expression `4^(3/2)` instead of the exponent 3/2 (wrong by the rule). The other four are model errors.
  - HumanEval (`gen-humaneval-target`, 10 min 5 s, peak 15.7 GiB): replies 89 to 512 tokens, median 225; 1 of 32 hit 512 (humaneval/129, a long BFS solution cut off inside its block, so no closed block). No timeouts. 25/32 pass (sanity only).
- Open: Q70 (MATH length) and Q71 (fraction grading), see OPEN_QUESTIONS.
- **Q71 decided (a)** and implemented: `\frac{a}{b}` and `a/b` of plain numbers are compared as numbers (exact equality). **Q70 agreed:** generate-run scores carry `truncated`; the 10 cut-off MATH prompts are rerun at 2,048 tokens (`runs/e9/mi210/gen-math-2048-truncated10`, tmux-5, GPU 0). Rescored (old files kept as `task_scores.before-q70-q71.json`): MATH 17/32 correct, 10 truncated; HumanEval 25/32, 1 truncated. The reference solutions still match the gold for all 500 MATH-500 problems.
- **Q70 check result** (`runs/e9/mi210/gen-math-2048-truncated10`, 10 prompts at 2,048 tokens, 71 min 12 s): 4 of 10 finish (1,158 to 1,990 tokens), 1 of those correct (math/464); 6 hit 2,048 again. For all 10, the first 1,024 generated tokens equal the 1,024-token run's tokens (same MI210 stack, a second determinism check). On the 32-prompt set, 2,048 tokens would give 26/32 answered instead of 22/32 and 18/32 correct instead of 17/32, at roughly 1 h 45 min per MI210 run instead of 32 min.

## 2026-10-12: S1 review packet

- `docs/S1_CONTRACT_V0.md`: the five contract items, what sign-off freezes, the stack rules for Tenstorrent, and seven points to agree (P1-P7).
- Found while preparing it and fixed: `Vendor` had no Tenstorrent value, so a Tenstorrent stack could not be built (added, with a cross-generation test); the guide named the MI210 inventory as the reference side (now `hf-a100.yaml`); the site-list header still called Q54 open (comment only).
- Q70 (MATH length) is still waiting for an explicit answer.

