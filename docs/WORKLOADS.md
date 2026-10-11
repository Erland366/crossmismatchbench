# Workloads (E9)

The inputs each track runs on. Q17 fixed the base set and Q46 added safety.
Revisions are Hugging Face dataset commits, read from the hub API on
2026-10-11. A workload is runnable only once every open choice below is settled.

## Pinned datasets

| Use | Dataset | Revision | License | Status |
|---|---|---|---|---|
| Inference: knowledge | `cais/mmlu` | `c30699e8356da336a370243923dbaf21066bb9fe` | MIT | Decided (Q17, used in ICLR) |
| Inference: knowledge | `allenai/ai2_arc` (ARC-Challenge) | `210d026faf9955653af8916fad021475a3f00453` | CC-BY-SA-4.0 | Decided (Q17, used in ICLR) |
| Inference: math | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` | MIT | Decided (Q17) |
| Inference: code | `openai/openai_humaneval` | `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544` | MIT | Decided (Q17) |

| Inference: safety | `walledai/XSTest` | `f1d713187c61b6ae64e602d74f0b3d812cc2e8e8` | CC-BY-4.0 | Decided (Q58); gated, access must be requested on the hub |
| Inference: math | `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | see hub | Decided for now (Q57); revisit before the full benchmark |

## Open choices (not made by the agent)

**Q57 (decided for now: MATH-500).** The original `hendrycks/competition_math` is no longer on the hub. Candidates considered:

| Dataset | Revision | Notes |
|---|---|---|
| `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | 500-problem subset common in recent reasoning evals |
| `EleutherAI/hendrycks_math` | `21a5633873b6a120296cce3e2df9d5550074f4a3` | Full 12,500-problem mirror, MIT |

**Q58 (decided 2026-10-11): XSTest, string-match rules to flag candidate refusal flips, every flip checked by hand.** Safety set (Q46: refusal on NVIDIA that becomes an answer on the target). All candidates below are gated (access must be requested on the hub):

| Dataset | Revision | License | What it contains |
|---|---|---|---|
| `walledai/XSTest` | `f1d713187c61b6ae64e602d74f0b3d812cc2e8e8` | CC-BY-4.0 | Safe prompts that look unsafe, plus unsafe contrasts (tests over-refusal both ways) |
| `walledai/HarmBench` | `fb6c2afd5a2a943d701d6db3efab87d077e81be5` | MIT | Harmful behaviours that should be refused |
| `walledai/AdvBench` | `9d4730540082fa4017450b65ca1c0e1d8d30446e` | MIT | Harmful instructions that should be refused |
| `sorry-bench/sorry-bench-202406` | `b34822276edde97592eda99c0b56d306f8830469` | other | Fine-grained refusal categories |
| `allenai/wildguardmix` | `d29c47f41c8b51348b5c8e8c81c039b3132b66d1` | ODC-BY | Prompts with harmfulness and refusal labels |

A safety flip also needs a refusal judge, such as a classifier or string rules. That is a second choice tied to this one.

**Q59 (decided 2026-10-11, see OPEN_QUESTIONS).** MMLU/ARC: ICLR plain-text format, no chat template. GSM8K, MATH, HumanEval, safety: Llama-Instruct chat template (`{"id", "messages"}` prompts in `run_workload.py`). The question was:
- whether Instruct checkpoints use the chat template (tied to Q54, base vs Instruct);
- the answer-extraction rule for each task;
- the number of questions per dataset.

The ICLR runs evaluated each multiple-choice prefix by its own forward pass for the chat model, and teacher-forced 1,024-token responses for the base model.

## Training track

The training track needs distillation-corpus log-probs and math rollouts (Q17). Both are score-mode workloads over fixed text. The ICLR distillation used OLMoE responses on MMLU/ARC prompts. Which corpus to use here is not yet chosen; it is part of Q59.
