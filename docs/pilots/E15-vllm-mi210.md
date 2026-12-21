# E15: does vLLM run on the MI210 and repeat itself exactly?

Status: registered 2026-12-20 · approved 2026-12-20 by Erland ("yes, start with the MI210 vLLM test") · Mode: attended
· Jobs: `xmb_e15_*` · Pool: main (gpu-pool)

## Registration (before any data; unchanged after launch)

**Question.** (1) Does a vLLM version that also has an NVIDIA build for the A100 cluster's driver (570, CUDA 12.8) run
Llama-3.1-8B-Instruct in BF16 on the MI210? (2) With batching fixed, do two separate processes give identical tokens
and log-probabilities? (3) How much does batching alone change the outputs on one GPU?

**Why it matters.** The tool is for people moving a model from NVIDIA to AMD, and Erland proposes vLLM as its front end
(this would change Q33, PyTorch first and vLLM later). That needs a vLLM version common to both vendors and a known
noise floor: without one, a change caused by batching would be counted as cross-vendor mismatch.

**Prior check.** E5: plain PyTorch repeats bit for bit on both GPUs. vLLM 0.11.2 pins torch 2.9.0 on PyPI. The node's
ROCm is 7.0.0, the same as the image's. Not checked before launch: whether the image has gfx90a kernels.

**Setup.**

| Variable | Value | Status |
|---|---|---|
| GPU | MI210 (gfx90a), gpu-215, 1 GPU | given |
| Image | `rocm/vllm:rocm7.0.0_vllm_0.11.2_20251210`, digest `sha256:e7f02dd2...` (`containers/vllm-rocm.def`) | Proposal |
| Model | `unsloth/Llama-3.1-8B-Instruct@4699cc75`, BF16 | as E5 |
| Inputs | the E5 prompts as token ids: 32 MMLU (1 new token), 32 GSM8K (up to 512) | as E5 |
| Score mode | E5's A100 continuations, `prompt_logprobs=20` | as E5; vLLM returns top-20 log-probs, not full logits |
| Sampling | temperature 0, seed 0, top-20 log-probs | Proposal |
| Engine | eager mode (no graph capture), prefix caching off, engine in the same process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) | Proposal |
| Batching | `serial`: `max_num_seqs=1`; `batch`: `max_num_seqs=64`, all 64 submitted at once | the variable for (3) |

Runs: `serial` twice and `batch` twice, each in its own process; outputs `runs/e15/mi210/<batching>-<1|2>/`. Compared:
token ids, and the top-20 ids and log-probabilities as exact floats. These show top-20 log-probs only, so "identical"
here is weaker than E5's bit comparison of full logits.

**Prediction.** The image runs on the MI210. Both `serial` and `batch` repeat exactly. `batch` differs from `serial`
in at least a quarter of the GSM8K replies. Strongest alternative: the attention kernels are not deterministic and
even `serial` does not repeat.

**Decision rule.** Continue to the A100 half if the model runs and `serial` repeats exactly on all 64 prompts. Stop and
discuss if the model cannot run on gfx90a with this image. Unclear if it runs but `serial` does not repeat: then find
the source of the noise before any cross-vendor comparison.

**Cost.** Under 1 GPU-hour; image about 9 GB; outputs under 100 MB.

## Log
- 2026-12-20 10:30 UTC Apptainer's own download ran at 40 kB/s (the proxy limits each connection). Replaced by
  `containers/fetch_image.py`: the same image digest over 64 connections, every layer checked against its SHA-256.
- 2026-12-20 11:07 UTC Image built (SIF SHA-256 `5269b03f...`); torch lists gfx90a. The image's vLLM is
  `0.11.2.dev673+g839868462`, a development build, not the 0.11.2 release on PyPI: the A100 half must use matching source.
- 2026-12-20 Queued `xmb_e15_serial_1`; the other three runs start only if it succeeds.
- 2026-12-20 11:08 UTC `xmb_e15_serial_1` failed at engine start ("HIP error: invalid device function"), before any
  output. Cause: our launcher setting, not the image. HIP unpacks GPU code through `/tmp`, which `PRIVATE_TMP_AMD=1`
  places on the shared filesystem, where that write fails ("Invalid argument"); with `TMPDIR` in RAM a GPU operation works
  (`scripts/e15/probe_tmp.sh`). Fixed in `containers/run.conf`; same four runs requeued, registration unchanged.
- 2026-12-20 11:15 UTC Second attempt: the weights load, then the process crashes (exit 139) right after importing `aiter`'s
  RMSNorm. The image builds `aiter` for gfx942 and gfx950 only (`AITER_ROCM_ARCH`), but vLLM counts gfx90a as supported and
  enables it by default. **Deviation from the setup table:** `VLLM_ROCM_USE_AITER=0` (vLLM's own switch) in all four runs;
  each `record.json` now lists the `VLLM_*` variables. These runs say nothing about `aiter` kernels on newer AMD GPUs.
- 2026-12-20 11:16-11:30 UTC All four runs finished (exit 0, commit `2a0513f`, clean tree). vLLM chose its `ROCM_ATTN` backend.
- 2026-12-21 **Deviation (attention backend matching for A100 comparison, Erland approved):** built the `cmb` vLLM tool
  (`src/crossmismatchbench/vllm_tool/`, `cli.py`) and wired `scripts/e15/run_mi210_triton.sh` + `scripts/e15/a100_cmb.sbatch`.
  Repeating the four MI210 runs (`serial-1/2`, `batch-1/2`, with `batch` scoring on `serial-1`'s continuations) with
  explicit `--attention TRITON_ATTN` into `runs/e15/mi210-triton/` while keeping `runs/e15/mi210/` (`ROCM_ATTN`) untouched.
- 2026-12-21 09:09-09:21 UTC `xmb_e15_mi210_triton` finished (exit 0, commit `d99da27`, clean tree) on `gpu-215` GPU 0.
  `TRITON_ATTN` repeats identically on MI210: `serial` 1 vs 2 and `batch` 1 vs 2 are 64/64 identical replies, 5,043/5,043
  exact top-20 logprobs (max `|diff| = 0`), 0 task flips. `serial-1` vs `batch-1` (calibration): 47/64 identical replies
  (31/32 MMLU, 16/32 GSM8K; median first mismatch at token 32), 2 GSM8K task flips (1 lost `gsm8k/635`, 1 gained
  `gsm8k/724`; net accuracy unchanged at 70.31%), score-mode top-1 99.64% (5,025/5,043), exact top-20 0%, max
  `|log-prob diff|` 1.398; median reference top1-top2 gap is 0.0 on the 18 changed top-1 positions vs 6.5 on the 5,025
  unchanged positions. Live run caught two small tool bugs (fixed right after): empty `torch.cuda.get_device_name(0)` on
  ROCm 7.0 (added `rocm-smi`/`gcnArchName` fallback) and 1-token MMLU prompts marked `truncated=True`.

## Results (2026-12-20)

**Observed.** `runs/e15/mi210/`, compared with `scripts/e15/compare.py`. Log-probs are the top 20 per position, not full logits.

| Comparison | Same reply, MMLU | Same reply, GSM8K | Score mode, GSM8K top-1 | Exactly equal top-20 |
|---|---|---|---|---|
| `serial` 1 vs 2 | 32/32 | 32/32 | 5,424/5,424 | 100% |
| `batch` 1 vs 2 | 32/32 | 32/32 | 5,424/5,424 | 100% |
| `serial` vs `batch` | 32/32 | 22/32 | 5,403/5,424 (99.61%) | 0% |

The two output files of each repeat are byte-identical. Generation took 91-94 s for `serial` and 19 s for `batch`.

**Interpretation.** vLLM runs this model on the MI210 with `aiter` off, and repeats itself exactly when the same requests
arrive together in the same order. Batching alone changes 10 of 32 GSM8K replies on one GPU. For scale, E5's
A100-to-MI210 top-1 agreement in plain PyTorch was 99.58% on the same positions (a different stack, so not a controlled
comparison). Batching must therefore match on both sides. Not tested: live serving, where arrival times change the batches.

**Decision.** Passes the rule: continue to the A100 half. All three predictions were right. Before that half, Erland
chooses the attention backend: by default the MI210 uses `ROCM_ATTN` and an A100 `FLASH_ATTN`, two different algorithms.
The prepared A100 job (`scripts/e15/a100.sbatch`, never run) sets `TRITON_ATTN`, which both have; the MI210 runs would
then be repeated with it. The job uses vLLM's CUDA wheel for `aaddc9c8`, where AMD's branch left main, because no CUDA
wheel exists for the image's own commit `83986846`; torch (AMD fork) and Triton (3.4 against 3.5) still differ.
