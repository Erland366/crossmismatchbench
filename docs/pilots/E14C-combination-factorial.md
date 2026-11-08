# E14C: Which combination of operator types is best, tested exhaustively?

Status: registered 2026-11-07 10:15 UTC · approved 2026-11-07 by Erland ("try almost all the combinations", "run as many ablations", contract revision 2) · Mode: away (level 3) · Jobs: e14c_* · Pool: main · Tier: pilot

## Registration (before any data; unchanged after launch)

**Question.** Over every subset of 7 operator types, which sets reach all-except-MLP's fidelity with the least FP32, and is the greedy path's result close to the factorial's best?

**Why it matters.** E14's combination search followed one greedy path, 56 of about 16,000 sets. An exhaustive sweep of the plausible types shows whether that path was lucky, and measures interactions directly.

**Prior check.** E14 stages B, C, greedy; E14V. Picks: `residual` and `qk` (greedy; essential or nearly), `o`, `norm1`, `norm2` (split-half third picks, E14V), `k` (second most frequent first pick in split-half), `q` (next largest forward KL gain among the rest). Chosen by Claude from those results, so the sweep is conditional on them.

**Setup.** As E14: same executor, 200 development responses, metrics. Settings: all 2^7 = 128 `on:` subsets of `residual, qk, o, norm1, norm2, k, q`, no rollouts. Results already on disk under the same name are reused. Then a second held-out sample: `random.Random(15).sample` of 400 from the 800 `train-*` responses E14V did not use, for the 4 best sets by the rule below, plus native, FP32, all-except-MLP, and greedy's set, with rollouts on all but FP32.

**Prediction.** Top sets all include `residual` and `qk`. The best set by mean gain beats greedy's by under 0.10. Strongest alternative: interactions are strong, so a set without `residual` or `qk` is in the top 4.

**Decision rule.** Rank sets with G >= 0.90 on both metrics by fewest FP32 site types, then mean G; take the top 4. A set then earns "equal fidelity at lower cost" on the second held-out sample by the same test as E14V. A main effect or two-way interaction is reported from the factorial with paired bootstrap and BH across all effects; only those with q < 0.05 are called real. Clean timing for sets that pass.

**Cost.** About 10 min per setting on this node: about 3 hours on 6 GPUs; then about 2 hours for the held-out sample.

## Log
- 2026-11-07 10:15 Registered.
- 2026-11-07 11:02 Independent review, before any factorial analysis was written. Settled now, without reading factorial results beyond the first 36 run logs: (1) ranking counts `residual` as one type, as the note's 7 types do, and caps G at 1 so a high KL gain cannot rank a set above real fidelity. (2) The second held-out sample also includes the best set by capped mean G, so greedy's set can be compared fairly on responses neither chose. (3) Main effects and two-way interactions are half-contrasts of pooled raw MSE and KL across the 128 cells, reported with and without response 8, whose share of the MSE gap is 73%. (4) The second sample lives in a new directory (`runs/e14/heldout2/`), drawn from the sorted remainder, with seed 15. (5) Before analysis, all 128 cells must exist, or the missing ones are named.
- 2026-11-07 13:30 All 128 cells done, no errors. Second held-out sample launched in `runs/e14/heldout2/` on the 4 sets the rule picked (best by capped mean is among them), plus native, all-except-MLP, FP32; 400 responses drawn with seed 15, no overlap with the first sample, 4,115 positions, 3 long responses.

## Results (2026-11-07), factorial only

From `runs/e14/factorial.txt`, on the 200 development responses, so selection bias applies. 20 of 128 sets pass 90% on both metrics. None has fewer than 3 types. By size: 3 types 4, 4 types 7, 5 types 5, the rest above. The 4 at size 3 are all `residual` + `qk` + one of `norm2` (1.035, 1.073), `o` (0.996, 1.197), `norm1` (0.984, 1.125), `k` (0.963, 0.959). Main effects with q < 0.05 on both metrics: `residual` and `qk`, with `qk` on KL at q = 0.0595 without response 8. `norm1`, `norm2` are small and on MSE only. Prediction right: top sets include both, and the factorial's best beats greedy's by under 0.10 on capped mean; strongest alternative not supported.

## Results (2026-11-07), second held-out sample

From `runs/e14/heldout2_report.txt`. 400 new responses, 4,115 positions, 3 long responses; largest response 35% of the MSE gap.

**Observed.** G MSE and G KL: all-except-MLP 0.958, 0.846. `norm2` set 1.065, 1.187. `o` set 0.976, 0.949. `norm1` set 1.028, 0.915. `k` set 0.994, 1.044. Rollouts of 400: native 376, all-except-MLP 382, `norm2` 382, `o` 381, `norm1` 381, `k` 380. Lower bound of G difference from all-except-MLP, MSE and KL: `norm2` -0.113, -0.120; `o` -0.166, -0.290; `norm1` -0.093, -0.213; `k` -0.089, -0.129.

**Decision, against the rule as written.** Equal fidelity at lower cost is *not met* by any set on this sample: every point estimate clears 0.90 and rollouts are within 4, but every lower bound misses -0.10. Reading: unclear, not overfit (no set below 0.75). This sample has less than half the first's positions, and intervals widen accordingly. The first sample's pass for the `o` set stands, as does this result, and neither replaces the other.

**Exploratory, not registered: both samples pooled** (`runs/e14/heldout_pooled.txt`): 800 disjoint responses, 13,457 positions, 11 long, largest share 11% and 21%. No set here was chosen on these responses by any rule, though the first sample was seen before the factorial ran.
- all-except-MLP G 0.954, 0.912.
- `o` set G 1.035, 0.997, difference from all-except-MLP [-0.029, 0.180] and [-0.067, 0.267]; rollouts 756 against 754 of 800. It would pass the E14V test.
- `norm2` set G 1.118 [0.975, 1.232], 1.101 [0.991, 1.238], difference [0.032, 0.262] and [0.059, 0.359]: better on both.
- Rollouts for `norm2` on the first sample are running, in `runs/e14/heldout/` under a new directory `runs/e14/heldout_n2/`.
- 2026-11-07 16:44 `norm2` set rollouts on the first held-out sample: 370 of 400 (all-except-MLP 372, `o` set 375); logits match its earlier run. Pooled with the second sample: 752 of 800 against 754, within the rule's 1%.

## E14C2 (registered 2026-11-07 21:00 UTC, before its data; level 3)

**Question.** With S = residual adds, `qk`, `norm2`: do the 5 types left out of the factorial (`v`, `av`, `rope`, `up`, `down`) add anything, and are both residual adds needed? **Setup.** All 31 non-empty subsets of the 5 added to S; `add1+qk`, `add2+qk`, each with and without `norm2`, in the combinations listed in `runs/e14/lists/CX.txt`. As E14, no rollouts. **Prediction.** No subset beats S by 0.10 on capped mean G. A single residual add loses at least 0.20 of KL gain. **Decision rule.** A subset is reported as better only if its capped mean exceeds S's by at least 0.05 and then passes on the pooled 800 held-out responses. Otherwise S stands as the set found. **Cost.** 39 settings, about 2 hours on 4 GPUs.
- 2026-11-07 22:01 Timing, 3 interleaved repeats on one GPU under the node's normal load (`runs/e14/timing3/`): time against native, `norm2` set 1.120, 1.091, 1.058; all-except-MLP 1.175, 1.134, 1.142; `o` set 1.146, 1.110, 1.106. Peak memory: native 16.7 GB, `norm2` set 16.8, `o` set 18.2, all-except-MLP 24.5. Logits in each repeat hash equal to the earlier runs of the same setting (main runs, or the 06:17 clean run for native and all-except-MLP, whose main runs predate hashing), checked 22:03. A clean run follows at the end of the session.
- 2026-11-07 22:52 E14C2 done, 39 of 39, no errors.

### Results, E14C2 (development responses)
**Observed.** S has G 1.035, 1.073 (capped mean 1.00). Best subsets add `av`+`down` (1.084, 1.022) or `down`+`up`+`v` (1.063, 1.044): capped mean 1.00, the same as S. Single residual add: `add1`+`qk` and `add2`+`qk` both equal `qk` alone (0.781, 0.079); `add2`+`norm2`+`qk` equals `norm2`+`qk` (0.752, 0.403); `add1`+`norm2`+`qk` gives 0.753, 0.826. Without `qk`: `add1`+`add2`+`norm2` 0.645, 0.538.
**Interpretation.** An FP32 residual add matters only when its reader keeps FP32: alone it rounds back at the next read and does nothing, as stage K showed per site. `add1` feeds `norm2` directly, so FP32 `norm2` reads its exact sum; `add2` feeds the next layer's `norm1`, which stays BF16 here, so `add2` adds only through `add1`'s accumulation. The cap at 1 makes the ranking unable to separate sets at or above FP32's level.
**Decision.** No subset beats S by 0.05 on capped mean, so S stands. Prediction right on both counts: no subset beats S by 0.10, and a single add loses at least 0.20 of KL gain (`add1`: 0.25; `add2`: 0.67).
