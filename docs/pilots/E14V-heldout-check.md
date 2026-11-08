# E14V: Does E14's best FP32 set hold on responses it was not chosen on?

Status: registered 2026-11-07 08:30 UTC · approved 2026-11-07 by Erland ("you can run the held-out check") · Mode: attended
· Jobs: e14v_* · Pool: main · Tier: pilot, no canonical claim

## Registration (before any data; unchanged after launch)

**Question.** On responses E14 never used, does FP32 in only the residual adds, `qk` and `o` keep the fidelity of all-except-MLP, and is `o` a real part of it?

**Why it matters.** E14 chose this set on the 200 development responses it was scored on. Its edge there rests on 2 responses, with selection bias of about +0.12 on KL, and other third operators win on other splits (E14 log, 2026-11-07 03:13). The claim "same fidelity, lower cost" is not usable until this is checked.

**Prior check.** E14 results `runs/e14/`. The `train-*` responses were used to train the paper's output-head adapters, which play no part here, and nothing in E14 read them. Their normalizer scales affect only the joint scalar, which is not used.

**Setup.** Exact bundle: everything as in E14 (model, reference capture, MI210, stack, eager, no cache, batch 1, metric code, executor), except:

| Variable | Value | Status |
|---|---|---|
| Responses | 400 of the 1,200 `train-*` responses, drawn with `random.Random(14).sample` from the sorted names, with all positions, before any length was used to choose | Proposal, chosen by Claude: enough for several long responses, as 2 of 200 dominated E14 |
| Settings | `native`, `fp32`, `off:mlp`, the set `on:add1+add2+o+qk`, and alternatives `on:add1+add2+qk`, `on:add1+add2+norm1+qk`, `on:add1+add2+norm2+qk` | The alternatives are the third picks that won split-half selection, and no third pick |
| Rollouts | `native`, `off:mlp` and the set | Same comparison as E14 |

Measured: paper metrics, paired bootstrap over the 400 responses (100,000 resamples, 95%). G as in E14, with this sample's native and FP32. Outputs `runs/e14/heldout/`. Controls: native's dev hash is unaffected; `native` here anchors G.

**Prediction.** Set G MSE 0.85 to 1.05, G KL 0.80 to 1.10, so KL shrinks from 1.20. All-except-MLP stays near 0.93 on both. The alternatives are within 0.10 of the set, so `o` is not special. Strongest alternative: the set was fit to development responses and falls below 0.75 on a metric, while all-except-MLP holds.

**Decision rule.** Thresholds chosen by Claude before data, for Erland to overrule.
- *Equal fidelity at lower cost holds* if the set has G >= 0.90 on both metrics, the lower bound of (set G - all-except-MLP G) is >= -0.10 on both, and its identical rollouts are at most 4 (1% of responses) below all-except-MLP.
- *Overfit* if the set has G < 0.75 on either metric. E14's claim is then withdrawn.
- *Otherwise unclear:* report the numbers, with no equal-fidelity claim.
- *`o`:* a real part only if the set beats `on:add1+add2+qk` on KL with the interval of the difference excluding zero; otherwise the claim drops to "the residual adds and `qk`, plus an unresolved third".
- If the native-FP32 gap's interval on a metric includes zero, that metric is uninformative here and is reported as such.
- If one response carries more than 50% of a gap, report results without it too, as sensitivity.

**Cost.** 7 GPUs, about 1 to 2 hours; about 3 to 5 GPU-h, more than the 1 GPU-h quoted to Erland, because of the larger sample and rollouts. Under 200 MB. Timing under load, not for ratios.

## Log
- 2026-11-07 08:30 Registered. No GPU work yet.
- 2026-11-07 08:26 Launched on 7 GPUs of auh7-1b-gpu-296.
- 2026-11-07 10:10 All 7 settings finished, no errors. CPU-limited: 45 to 70 min per setting.

## Results (2026-11-07)

Full output `runs/e14/heldout_report.txt` (`scripts/e14/heldout.py`). 400 responses, 9,342 positions, 8 responses of at least 512 tokens. The largest response carries 15% of the MSE gap and 27% of the KL gap, so no single response dominates here, unlike E14. The gap's interval excludes zero on both metrics.

**Observed.**

| Setting | MSE | G MSE | KL | G KL | Top-5 of 9,342 | Rollouts of 400 |
|---|---|---|---|---|---|---|
| Native | 0.2877 | 0 | 9.51e-3 | 0 | 5,870 | 366 |
| All-except-MLP | 0.1950 | 0.952 [0.915, 0.988] | 5.86e-3 | 0.932 [0.884, 0.974] | 6,298 | 372 |
| Residual, `qk`, `o` | 0.1847 | 1.058 [0.916, 1.210] | 5.55e-3 | 1.011 [0.863, 1.220] | 6,293 | 375 |
| Residual, `qk` | 0.1862 | 1.042 [0.917, 1.174] | 6.02e-3 | 0.891 [0.753, 1.033] | 6,336 | not run |
| Residual, `qk`, `norm1` | 0.1882 | 1.022 [0.916, 1.107] | 5.66e-3 | 0.983 [0.881, 1.111] | 6,387 | not run |
| Residual, `qk`, `norm2` | 0.1768 | 1.139 [0.959, 1.283] | 5.31e-3 | 1.075 [0.998, 1.184] | 6,403 | not run |
| FP32 | 0.1903 | 1 | 5.60e-3 | 1 | 6,292 | not run |

Set minus all-except-MLP in G: MSE +0.103 [-0.029, 0.237], KL +0.085 [-0.089, 0.319]. Rollouts: 8 only the set matches, 5 only all-except-MLP matches. Set minus no-third-operator: KL [0.008, 0.234].

**Interpretation.** The selection-biased E14 result does hold on new responses, including its low cost, measured there. The third operator is less clear: `o` adds KL over none, uncorrected, and `norm2` scores higher still, though not separably from `o`. Exploratory: the `norm2` variant beats all-except-MLP on both metrics with both intervals above zero (MSE [0.019, 0.307], KL [0.042, 0.286]); this comparison was not in the rule and has no rollouts or clean timing.

**Decision, against the rule as written.** *Equal fidelity at lower cost holds:* G 1.058 and 1.011, lower bounds -0.029 and -0.089, 375 against 372 rollouts. *Overfit:* no. *`o`:* a real part by the written test on KL, with an interval close to zero and no multiplicity correction. Prediction: MSE slightly above its stated range (1.058 against 1.05), the rest right; alternatives within 0.10 of the set was wrong for `norm2` on MSE. Next: E14C factorial and a second held-out sample.
