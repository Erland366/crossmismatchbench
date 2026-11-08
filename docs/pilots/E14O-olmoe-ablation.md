# E14O: Which layers and operators change OLMoE's match to NVIDIA when moved to FP32?

Status: registered 2026-11-07 08:45 UTC · approved 2026-11-07 by Erland ("run as many ablations as possible", other models named, contract revision 2) · Mode: away (level 3) · Jobs: e14o_* · Pool: main · Tier: pilot, no canonical claim

## Registration (before any data; unchanged after launch)

**Question.** The E14 grid on OLMoE-1B-7B, a mixture-of-experts model where full FP32 moves it further from the reference on MSE: which operators cause that, and does Jais's best set transfer?

**Why it matters.** E14 maps one dense model. The paper says the effect of a precision fix depends on the model; a site-level map for an MoE model tests that at the operator level, and the router has no counterpart in Jais.

**Prior check.** Restored `deadline_runs/olmoe/final-bf16.json`, `final-fp32.json`: native MSE 0.02149, KL 1.94e-4; FP32 MSE 0.02379, KL 1.87e-4, 69.6% ordered top-5 native. `compare.py` unchanged. Llama and Qwen cannot join: only summaries survive, logit files are empty stubs, and their NVIDIA reference is not on this cluster.

**Setup.** As the paper's OLMoE runs:

| Variable | Value | Status |
|---|---|---|
| Model | `allenai/OLMoE-1B-7B-0924@6d84c48`, 16 layers, 8 of 64 experts | As in the paper; weights downloaded again, as the backup omits them |
| Reference | NVIDIA BF16 `nv-bf16/fwd`, 128 development responses, 131,072 positions | As in the paper |
| Stack, attention | `.venv`, eager, no cache | As in the paper; experts by the fallback path, as this torch has no `grouped_mm` |
| Executor | `scripts/e14/olmoe_cast.py`: 17 per-layer sites plus `final_norm`, `head`; same semantics as E14 | New; tests equal transformers at all-BF16 and all-FP32 |
| Metrics | Equal to `compare.case_stats` | Sums on GPU, checked by the gate; rollouts are not run, as they need the KV cache this executor bypasses |

Stages (`scripts/e14/olmoe_grid.py`): A gate (native, FP32); X transfer (`on:add1+add2+o+qk`, `on:add1+add2+qk`, `on:residual`, `off:experts`); B operator type and group forward; C reverse; D whole layers and depth slices; F single sites forward; R single sites reverse. Random order with seed 14 within F and R. Outputs `runs/e14/olmoe/`.

Because FP32 is worse than native on MSE, gain as a share of FP32's change has no clear meaning here. Effect is percent change from native, with paired bootstrap over the 128 responses, BH within stage.

**Prediction.** (1) A reproduces the paper's per-case MSE, KL, top-1, top-5 and router counts exactly. (2) `on:router` changes router agreement more than any other single type except `norm2`, because it computes the routing decision directly. (3) No operator type lowers both MSE and KL by at least 10%. (4) Jais's set does not transfer: it fails to lower both by 10%. Strongest alternative: one operator causes FP32's MSE rise, so `off:` of it lowers MSE below native.

**Decision rule.** Gate failure stops this line until explained; the same failure twice stops E14O and Jais work continues. A setting is *helpful* if MSE and KL both fall by at least 10% with both intervals excluding zero after correction. Any operator where `off:` puts FP32's MSE below native's with the interval excluding zero is reported as the cause of the rise. Otherwise report no such operator among those run. Anything else is exploratory.

**Cost.** Forward only, about 5 to 15 min per setting per GPU under this CPU limit.

## Log
- 2026-11-07 08:45 Registered. No GPU work on OLMoE yet.
- 2026-11-07 09:12 Gate failed with metrics moved to the GPU, a speed-up to spare the node's 2 CPU threads: top-5 92,078 against 91,187; KL differs by 4e-11 relative. Likely cause: GPU `topk` breaks the many BF16 ties differently. Speed-up dropped; runs kept in `runs/e14/olmoe/gpu-metric-rejected/`; gate rerun with CPU metrics.
- 2026-11-07 10:48 Gate passed with the hybrid metric (sums on GPU, top-k and argmax on CPU, reference top-k cached): 128 of 128 responses equal the paper's, native and FP32, counts exact, floats within 1e-9. `compare.case_stats` is therefore restated in `olmoe_worker.py`, not imported. Design under independent review.
- 2026-11-07 11:02 Independent review of the design: no executor bug; all 19 sites check out both ways on a tiny model. Finding: top-5 and router counts against a tying BF16 reference partly measure tie-breaking when the target is finer (sub-ULP noise on the reference alone drops router-set agreement to 98.2% and ordered to 93.3%, about the size of the native-to-FP32 change). So prediction 2 is confounded on raw counts. Added rounded counts (`*_r`); the registered reading uses them, and results without them are rerun. Corrected the registration's stated expert count (64) and metric and experts wording, which were factual slips. Also `softmax` and `rope_table` single sites are no-ops by construction and will be dropped from F if the type-level hash equals native's.
- 2026-11-07 23:06 Slurm job 367164 started (auh7-1b-gpu-230, 16 CPUs); its runners take queued work. Node control queued (`runs/e14/nodecheck/<host>/`): native on each host it lands on must hash equal to the main node's native before results from that host are mixed in.
- 2026-11-07 23:53 Node control: native on auh7-1b-gpu-230 hashes equal to auh7-1b-gpu-296 for OLMoE (77cf216d25) and Jais (c2403cd81d). Results from both hosts are mixed; each result records its host. gpu-230 runs an OLMoE setting in about 250 s against 750 to 1,200 s here, as it has 16 CPUs.
- 2026-11-08 00:16 Jobs 367165 (gpu-194) and 367166 (gpu-201) also started. The queued node controls landed on the hosts already checked, and an extra Slurm step on the new hosts is refused (no memory left in the job). So the check is done after the fact: settings first computed on gpu-194 and gpu-201 are recomputed by queued jobs (`runs/e14/dupcheck/`, `scripts/e14/dupcheck.py`); each must hash equal to its original. Results from a host count only once a pair including that host matches.
- 2026-11-08 01:14 Cross-host check passed: 15 recomputations over all host pairs that occurred (gpu-194 and gpu-201 against gpu-194, 230, 296) hash equal to their originals. All four hosts' results count. Stages F and R complete: 208 real sites and 64 proven no-ops each way.
