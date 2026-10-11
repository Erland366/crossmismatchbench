# E5 pilot card: Llama-3.1-8B BF16, A100 ↔ MI210

**Status: DRAFT, NOT APPROVED.** Nothing in this card has run. It needs explicit
approval. Its open choices (Q54-Q56, Q59) were settled on 2026-10-11.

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
| Prompts | 32 MMLU (ICLR format, plain text ending in `Answer:`, letter read from the logits at that position) + 32 GSM8K (chat template, generated) from the pinned revisions in `docs/WORKLOADS.md`. Counts are a proposal | Format decided, Q59 |
| Generation | greedy, `max_new_tokens` proposal 256 | Proposal |
| Score mode | teacher-forced on the A100 continuations, on both sides | Decided (ADR 0010) |
| Full logits / step captures | full logits on all 64 prompts (`--logit-prompts 64`, about 130 MB per GSM8K prompt at 256 tokens); step captures on the first 4 GSM8K prompts (about 1.5 GB each) | Decided, Q55 |
| Self-repeats | one repeat of generate and score on each side | Decided (noise floor, Q20) |
| Replay | `scripts/replay_local.py` on the MI210, using the A100 captures | Decided |

## Runs

1. A100: `run_workload.py --role reference --mode generate`, then `--mode score --continuations-from <that run> --capture-steps all`.
2. A100: the same again with `--role self_repeat`.
3. MI210: steps 1 and 2 with `--role target` / `self_repeat`, using the A100 generate run as the continuation source.
4. Build the A100 reference pack (`pack.build_pack`), copy it to the MI210 side, and run `verify_pack`.
5. `compare_runs.py`: once as `--kind matched` (A100 vs MI210), and as `self_repeat` for each side.
6. `replay_local.py` on the MI210 against the A100 score run.

## Cost estimate

The MI210 smoke test (2 prompts, 16 tokens) took about 22 s per run, including
model loading. The proposal (64 prompts × 256 tokens, no KV cache) is about
16K forward passes per generate run, so roughly 1 to 2 GPU-hours per side,
plus a few minutes per score run. Storage is dominated by the captures: about
6 GB for 4 probe prompts per score run.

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
