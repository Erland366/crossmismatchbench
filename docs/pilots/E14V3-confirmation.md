# E14V3: Confirmation on the last unused responses

Status: registered 2026-11-08 03:50 UTC · approved 2026-11-07 by Erland (contract revision 3) · Mode: away (level 3) · Jobs: e14v3_* · Tier: pilot

## Registration (before any data; unchanged after launch)

**Question.** On the 400 `train-*` responses no stage has used, does residual + `qk` + `norm2` beat all-except-MLP on both metrics, and does residual + `qk` + `o` match it?

**Why it matters.** The `norm2` claim so far is exploratory (pooled samples, not registered); this is its registered test.

**Setup.** As E14V, on the 400 remaining `train-*` responses (all 1,200 less E14V's and E14C's samples), all positions, no choice. Settings: native, FP32, all-except-MLP, `on:add1+add2+norm2+qk`, `on:add1+add2+o+qk`; rollouts on all but FP32. Outputs `runs/e14/heldout3/`.

**Prediction.** `norm2` set: G at least 1.0 on both and above all-except-MLP on both; `o` set G at least 0.95 on both.

**Decision rule.** *Better* (`norm2` set): lower bound of G difference from all-except-MLP above 0 on both metrics, and identical rollouts at most 4 below. *Equal fidelity* (each set): the E14V test. Otherwise unclear. If the native-FP32 gap's interval includes zero, that metric is uninformative. Report without the response carrying the largest share if it exceeds 50%.

**Cost.** 5 settings on 5 GPUs, about 1 hour.

## Log
- 2026-11-08 03:50 Registered.
- 2026-11-08 04:17 All 5 settings done, no errors.

## Results (2026-11-08)

`runs/e14/heldout3_report.txt`. 400 responses, 5,859 positions, 4 long. KL gap between native and FP32 is small here (interval 4.8e-4 to 3.0e-3; largest response 49% of it).

**Observed.** G MSE, G KL: all-except-MLP 0.916, 0.964; `norm2` set 1.010, 0.863; `o` set 0.972, 0.703. Difference from all-except-MLP: `norm2` MSE [0.014, 0.161], KL [-0.326, 0.165]; `o` MSE [-0.024, 0.111], KL [-1.085, -0.036]. Rollouts of 400: native 370, all-except-MLP 375, `norm2` 373, `o` 371. Rounded top-5: all-except-MLP 4,239, `norm2` 4,263, `o` 4,196.

**Decision, against the rule as written.** *Better* for the `norm2` set: not met (KL interval includes zero; MSE alone is above zero). *Equal fidelity:* not met by either set. The `o` set is worse than all-except-MLP on KL here. Prediction wrong on KL for both sets.

**Exploratory, all three held-out samples pooled** (`runs/e14/heldout_pooled3.txt`): every unused `train-*` response, 1,200 responses, 19,316 positions, 15 long; largest share 8% (MSE), 17% (KL). All-except-MLP 0.944, 0.921. `norm2` set 1.088, 1.060, difference [0.048, 0.223] and [0.016, 0.289]. `o` set 1.017, 0.947, difference [-0.007, 0.148] and [-0.119, 0.176].

**Interpretation.** On MSE, the `norm2` set beats all-except-MLP in every sample and pooled. On KL it does pooled but not in every sample, where few responses carry the gap. The `o` set's KL is unstable across samples. Claim for the `norm2` set: lower MSE than all-except-MLP and at least equal KL overall, at lower cost. Its single-sample KL advantage is not replicated.
