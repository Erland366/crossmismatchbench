# E5 pilot card: Llama-3.1-8B BF16, A100 ↔ MI210

**Status: APPROVED 2026-10-11 by Erland, including every proposal in the table.** Nothing has run yet.
The prompt files are built: `workloads/e5/mmlu32.json` and `workloads/e5/gsm8k32.json`
(`scripts/build_prompts.py`, seed 0, manifests alongside). The A100 inventory is drafted;
next is checking it on the A100 (step 0), which needs access to the A100 cluster.

**Progress:** MI210 generate runs done 2026-10-11 (`runs/e5/mi210/`, `scripts/e5/mi210.sh`); both self-repeats
bit-identical. The A100 side uses `scripts/e5/a100.sh`; both sides use `--generation a100-mi210`. The MI210
score runs wait for the A100 continuations. A rehearsal of the later steps on the MI210 alone is in
`runs/e5-rehearsal-mi210/` (not pilot data; see WORKLOG). GSM8K prompt, extraction and length were settled by Q63/Q64; the MI210 GSM8K generate runs are
`gen-gsm8k-answernumber-*` (the earlier ones are kept, superseded; see `runs/e5/mi210/NOTE-gsm8k.md`).

## Purpose

This is a bounded pilot of the full pipeline on one matched pair:
1. generate, then score with step captures;
2. run the metric families;
3. drill down with local and accumulated mismatch.

It checks that the tooling produces a complete, auditable record end to end
on real hardware from both vendors. It is **not** a canonical result, and no
claim is made from it.

## Exact bundle (every variable)

| Variable | Value | Status |
|---|---|---|
| Model | Llama-3.1-8B-Instruct, `unsloth/Llama-3.1-8B-Instruct@4699cc7` (byte-identical to Meta's) | Decided, Q54 |
| Reference | A100 (Slurm cluster used for ICLR), CUDA 12.8 build of torch 2.7.1 | Decided (Q14) |
| Target | MI210 (`faculty` partition), ROCm 6.3 build of torch 2.7.1 | Decided |
| Framework | transformers 5.13.0, HF implementation (`model_impl=hf:5.13.0`) on both sides | Decided (Q33), matches ICLR |
| GEMM library | torch default on each side: cuBLASLt on A100, hipBLASLt on MI210 (declared counterpart; `--component gemm=hipBLASLt:<ver>:cuBLASLt`) | Proposal (rocBLAS / cuBLAS is a later E12 swap) |
| dtype | bf16 | Decided |
| Attention component | `attention=eager` on both sides (as in ICLR); an A100 `sdpa` reference run is also made for the pack (Q56b) | Decided, Q56 |
| Batch size | 1 | Decided |
| KV cache in generation | proposal: `false` (exact recompute, matching "no KV cache during evaluation" in ICLR) | Proposal |
| TF32 / deterministic modes | off / off (torch defaults; recorded in `environment`) | Matches ICLR |
| Prompts | Two workloads from the pinned revisions in `docs/WORKLOADS.md`. **MMLU:** 32 questions in the ICLR format (plain text ending in `Answer:`), one generated token, letter read from the full logits at that position. **GSM8K:** 32 questions with the chat template and the answer instruction (`workloads/e5/gsm8k32-answernumber.json`, Q63/Q64), generated. Proposal for selection: a seeded random sample (seed 0) of each test split | Format decided (Q59); counts and selection are a proposal |
| Generation | greedy; `max_new_tokens` 1 for MMLU, 512 for GSM8K | Decided (Q63) |
| Score mode | teacher-forced on the A100 continuations, on both sides | Decided (ADR 0010) |
| Full logits / step captures | score runs: full logits on every prompt (`--logit-prompts 32` per workload; bf16, about 66 MB per GSM8K prompt at 256 tokens, negligible for MMLU); step captures on the first 4 GSM8K prompts (`--probe-prompts 4 --capture-steps all`, about 1.5 GB each). Generate runs save no full logits (`--logit-prompts 0`), since generate-mode comparisons use token agreement only | Decided, Q55 |
| Self-repeats | one repeat of generate and score on each side | Decided (noise floor, Q20) |
| Replay | `scripts/replay_local.py` on the MI210, using the A100 captures | Decided |

## Runs

0. **Prerequisites.**
   - A100 inventory: drafted (`inventories/llama-3.1-8b/hf-a100.yaml`, same rules as the MI210 one; complete on a tiny CPU model, and the A100-MI210 pair compares all 452 steps, `tests/test_contract.py`). Still to do on the A100: `check_inventory.py --attn eager` and `--attn sdpa` with real weights, then `profile_kernels.py` for `hf-a100.kernels.json`.
   - **0b. Smoke test on the A100 first** (as was done on the MI210): `run_workload.py` on 2 prompts with 16 tokens in generate and score mode, plus the inventory check, before any pilot run. The code has only ever run on CPU and ROCm.
   - Build the two prompt files: done (`workloads/e5/`, built by `scripts/build_prompts.py --n 32 --seed 0`). GSM8K prompts are one user message holding the question alone, with no added instruction or few-shot examples (decided 2026-10-11; revisit before the full benchmark). Prompt lengths with the Llama tokenizer: MMLU 33 to 424 tokens, GSM8K 61 to 143.
1. **A100 eager, reference.** For each workload: `run_workload.py --role reference --mode generate --logit-prompts 0`, then `--mode score --continuations-from <that run> --logit-prompts 32`. The GSM8K score run also uses `--probe-prompts 4 --capture-steps all`.
2. **A100 eager, self-repeat.** Step 1 again with `--role self_repeat`.
3. **A100 SDPA, for the pack (Q56b).** Score runs only, with `--component attention=sdpa`, on the step 1 continuations and with the same captures.
4. **MI210 eager.**
   - Generate runs as `target` and `self_repeat`. Each side follows its own continuation; these runs give rollout and token agreement only.
   - Score runs as `target` and `self_repeat` on the A100 continuations from step 1.
5. **Pack.** Build the A100 reference pack (`pack.build_pack`) from steps 1 and 3, copy it to the MI210 side, and run `verify_pack`.
6. **Compare.** Run `compare_runs.py` for each workload and mode:
   - once as `--kind matched` (A100 eager vs MI210 eager);
   - as `self_repeat` for each side.
7. **Replay.** Run `replay_local.py` on the MI210 against the A100 GSM8K score run.

## Cost estimate

The MI210 smoke test (2 prompts, 16 tokens) took about 22 s per run, including
model loading.
- **Generation:** measured on the MI210 (2026-10-11): a GSM8K generate run (32 prompts, up to 512 tokens, replies 52 to 279 tokens, no KV cache) takes about 5 minutes; an MMLU run about 25 s. The A100 time is not known yet.
- **Runs:** each side makes two generate runs (reference or target, plus a self-repeat), so roughly 1 to 2 GPU-hours per side. Score runs take a few minutes each.
- **Storage per GSM8K score run:** about 2 GB of full logits plus about 6 GB of step captures. With five such runs (A100 eager ×2, A100 SDPA, MI210 ×2), that is about 40 GB in total.

## Attribution limit

A100 and MI210 differ in several things at once, and the pilot cannot
attribute a difference to any single one of them:
- the hardware;
- the vendor GEMM and attention libraries (cuBLAS/hipBLASLt, the kernels behind `eager` or `sdpa`);
- the torch build (CUDA 12.8 vs ROCm 6.3).

Splitting those apart is the job of swap paths (E12). The local-mismatch
replay localizes differences to steps, not to components.

## What would count as a failure of the pilot

- Any record is incomplete.
- A self-repeat is not bit-identical. That would contradict the ICLR audit, so we would stop and report.
- The inventory check fails on either side.
- Compared sites do not cover all 452 steps.

A failure is kept and reported, and we discuss it before changing anything.
