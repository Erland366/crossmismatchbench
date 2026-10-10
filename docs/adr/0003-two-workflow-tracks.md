# The benchmark has an inference track and a training track

"NVIDIA as the standard" means different formats in different workflows: training mostly runs BF16 mixed precision and consumes probabilities, while serving often runs FP8 and consumes tokens and answers. We split the benchmark into an inference track (NVIDIA serving reference in BF16 and FP8; token, task and fragility first) and a training track (NVIDIA PyTorch BF16 forward; logit and top-K families first; downstream studies here), so each reference format is justified by what practitioners run rather than chosen arbitrarily.

## Consequences
- FP64/FP32 appears only as the high-precision check inside tier 1, never as a judge or a reference.
- A third track (e.g. evaluation/leaderboards, RL specifically) can be added later without changing the first two.
