# E14: Which single layers and operators need FP32? Site-level ablation of selective FP32 on Jais

Status: registered 2026-11-06 19:38 UTC · approved 2026-11-06 by Erland (away period, "ablate as many as possible",
contract revision 1) · Mode: away (level 2) · Jobs: e14_* · Pool: main · Tier: pilot, no canonical claim

## Registration (before any data; unchanged after launch)

**Question.** On Jais-2-8B against the frozen NVIDIA BF16 reference, how much of full FP32 upcasting's gain does each
operator type, each layer and each layer x operator site give on its own, and how much is lost when only that one stays
in BF16?

**Why it matters.** The paper's selective FP32 (`sec:selective-fp32`) switches whole module types and concludes, by
inference, that "the residual stream carries most of the rounding". It never tested the residual stream alone, nor any
operator inside a module, nor any single layer. A finer map either gives a cheaper setting than all-except-MLP (1.30x)
or confirms it, and tests that inference directly.

**Prior check.** Paper table `tab:selective-fp32`, restored raw results `deadline_runs/jais_sel/*.json`, code
`deadline_runs/jais_selective.py` (backup shard 75). Native: MSE 0.2873, KL 7.08e-3. FP32: MSE 0.1644, KL 4.45e-3.
All-except-MLP: MSE 0.1717, KL 4.62e-3, at 1.30x. First 8 blocks raise KL (8.37e-3); MLP alone raises KL (7.52e-3).
Found while writing the executor: the paper's module upcast uses a BF16-rounded RoPE table even inside FP32 modules,
because transformers rounds it first; whole-model FP32 uses the exact table. So `rope_table` is its own site here.
Not checked: whether an effect transfers to other models (see stage H).

**Setup.** Exact bundle:

| Variable | Value | Status |
|---|---|---|
| Model | `inceptionai/Jais-2-8B-Chat@f7df1cb`, 32 layers | As in the paper |
| Reference | NVIDIA A100 BF16, `fresh-reference-full-response-v3` (backup shards 6, 7) | As in the paper |
| Target | MI210, allocation 354563, node auh7-1b-gpu-296 | Same GPU model; different node from the paper's gpu-191 |
| Stack | `.venv`: torch 2.7.1+rocm6.3, transformers 5.13.0 | Stage A checks it against the paper's numbers |
| Attention, cache, batch | eager, off, 1 | As in the paper |
| Workload | Paper's 200 development responses, 2,498 scored positions | As in the paper |
| Rollouts | Greedy, cap 1,024, same comparison | As in the paper; stages A, B and final sets only |
| Metrics | `paper_precision.case_metrics`, `aggregate` from the paper's checkout, unchanged | As in the paper |
| Executor | `scripts/e14/sitecast.py`, 514 sites: 16 per layer (`norm1 q k v rope_table rope qk softmax av o add1 norm2 up act down add2`), `final_norm`, `head` | New; `tests/test_e14_sitecast.py` |
| Site semantics | A site casts inputs and BF16 weights (lossless) to its format, computes, and leaves its output for the next site to cast | New; equals the paper's upcast in tests |
| Threads | 1 torch thread per worker; the hold has 1 CPU (2 threads) for 8 workers | Differs from the paper; timing is contaminated (see Cost) |

Stages (`scripts/e14/grid.py`), in order; `on:` is base BF16 with the named sites in FP32, `off:` is base FP32 with them in BF16:

- **A, reproduction (12, rollouts).** The paper's table on this executor.
- **B, operator type forward (24, rollouts).** Each of the 18 sites across all layers, then the groups.
- **C, operator type reverse (26).** The same, with only that type in BF16.
- **D, layer (72).** One whole layer in each direction, plus depth slices of 2, 4, 16 and 24 layers from each end.
- **G, greedy (named follow-up).** Start at native; each round tries adding each remaining operator type and keeps the
  one with the best mean gain over MSE and KL. Stop at gain >= 90% on both, or after 6 rounds. Rollouts on the final set.
- **F, layer x operator forward (512).** Fixed random order (seed 14), so a partial grid is unbiased.
- **H, OLMoE by operator type (named follow-up).** Only if stage F is on course to finish by the contract's end. Same
  logic on OLMoE, adding the router sites; its reference is in backup shards 75-77 and its weights in shard 15.
- **R, layer x operator reverse (512).** Whatever time remains, fixed random order.

Controls: `on:softmax` must be bit-identical to native, since softmax already computes in FP32 and rounds back to the
same values (machinery check). Native must equal the paper's JSON exactly. Measured: all paper metric families at every
position; forward time; peak memory. Outputs: `runs/e14/`.

Gain of a setting on metric m: G = (m_native - m_setting) / (m_native - m_fp32). Uncertainty: paired bootstrap over the
200 responses, 10,000 resamples, 95% interval; Benjamini-Hochberg at 5% within each stage.

**Prediction.**
1. Stage A reproduces every paper metric exactly.
2. `off:residual` loses at least 50% of G on both MSE and KL, and `on:residual` gains at least 30% on both.
3. `on:softmax` is bit-identical to native; `on:rope_table` and `on:head` each have |G| < 5%.
4. No single layer x operator site reaches |G| > 10% on KL, and in no operator type do more than 70% of sites share a
   sign. The sum of single-site effects misses the operator type's effect by more than a factor of 2 for most types.
5. Single-layer forward effects are not monotonic in depth; early layers raise KL more often than late ones.

Strongest alternative: flipping any site only re-rolls the rounding noise. Then effects look like symmetric noise around
zero at every grain, `on:residual` gains about nothing, and only the amount of FP32 predicts G.

**Decision rule.**
- *Gate:* a stage A mismatch, or `on:softmax` not bit-identical, stops the grid until explained. The same failure twice
  with no explanation stops E14.
- *Essential:* an operator type is essential if `off:` loses at least 25% of G on both MSE and KL with both intervals
  excluding zero after correction.
- *Sufficient:* an operator type is sufficient if `on:` gains at least 25% on both, on the same test.
- *Better than the paper:* a set beats all-except-MLP only if it reaches G >= 90% on both MSE and KL, has a lower forward
  time ratio than all-except-MLP measured on this node under the same load, and matches at least 186 of 200 rollouts
  (paper: 188). If none does, the paper's setting stands.
- *Residual inference:* the paper's sentence survives only if prediction 2 holds. If `off:residual` loses at least 50%
  but `on:residual` gains under 30%, it needs rewording: the stream matters only when modules can read its FP32 bits.
  If `off:residual` loses under 25%, the sentence is wrong.
- *Sites:* only if some site beats |G| > 10% on KL with its interval excluding zero after correction, run the 10 best
  sites together with rollouts; otherwise report no such site exists.
- Results stay pilot tier. Anything not named here is exploratory and labelled so. The rebuttal text is Erland's.

**Cost.** Up to 96 GPU-h over 8 GPUs, ending 2026-11-07 06:30 UTC. Rollout settings take about 17 min at native speed and
up to 55 min at FP32. Other settings take about 5 min forward, up to 15 min at FP32. Storage under 1 GB, no logits kept.
Timing has 8 workers sharing 2 CPU threads, so time ratios are comparable only under the same load, not with the paper's.

## Log
- 2026-11-06 19:38 Registered. No GPU work yet.
- 2026-11-06 19:55 Smoke on GPU 0: native equals the paper's JSON on every metric to the last digit; `on:softmax` equals native on every metric. Worker loads on CPU then moves to the GPU, since `.venv` has no `accelerate`; no package installed.
- 2026-11-06 20:03 Launch: stages A, B, C, D, G, F queued on 8 runners on auh7-1b-gpu-296 (started with `setsid` from this node, as ssh to itself fails host key verification). Greedy driver in tmux `tmux-1`. Code is uncommitted on top of 1cffac6; no commit was asked for.
- 2026-11-06 20:50 Gate failed on its first run (7 DIFF, of 12). Prediction 1 as written was wrong. Native, norm, attn, all-except-MLP and FP32 match on every metric and rollout count; head and MLP differ by 2e-16 relative in one float (not diagnosed; summation order or thread count is the likely cause). The other 5 differ because the paper's hooks round to BF16 on leaving each upcast module or block, and this executor carries FP32 between adjacent flipped sites.
- 2026-11-06 20:55 Deviations, with no change to the registration above. (1) Added explicit paper rounding points (`|rm`, `|rb`, stage A2); 10 CPU tests show they equal the paper's hook logic exactly. (2) Gate tolerance: counts exact, floats within 1e-12 relative. The 5 carry-FP32 runs are kept as exploratory data. The gate reruns on stage A2 before anything later starts.
- 2026-11-06 20:50 Exploratory, not registered: carrying FP32 between upcast blocks gives first-8 KL 6.31e-3 against the paper's 8.37e-3 with rounding at block exits, and last-8 MSE 0.2673 against 0.2726.
- 2026-11-06 20:52 Erland submitted Slurm jobs 367164-367166 (`xmb-e14`, 8 GPUs, 16 CPUs, 160G, 3 days); they start runners on this pool when they begin.
- 2026-11-06 21:27 Gate passed on the rerun: all 12 stage A settings reproduce (A2 for the 5 with rounding at boundaries). Stages B, C, D released. Queue order after D: G, final-set rollouts, F, R. Stage H (OLMoE) needs F on course, and has no executor yet.
- 2026-11-06 22:05 Independent review of code and rule, before any B, C or D result was read for a decision. Changes, none to the registration: (1) `off:` p values now test loss != 0, not G != 0. (2) BH by registered stage, with more resamples for large stages, since 10,000 cannot pass 512 tests. (3) Weight cache fixed: FP32 sites recast weights each forward, which inflated times in stages A and B and part of D; values unaffected. (4) Logit hashes stored; new stage K proves the suspected no-ops bit for bit, and only sites K proves identical are dropped from F. (5) Greedy gets `residual`, `rope+rope_table`, `softmax+av` as candidates, because each half is a no-op alone and could never win a round; it stops when any set in a round reaches 90% on both; a candidate with an error or a stale claim is dropped; driver restarted before any worker read its list. (6) Rollouts also on any C or D setting with G >= 90% on both. (7) Time ratios from a dedicated interleaved run (`scripts/e14/timing.sh`). (8) Layer range checked in setting names.
- 2026-11-06 22:05 Correction to the 20:50 log: `on:norm+final_norm+attn+block@24-31` in stage A flipped those ops only in layers 24-31, as `@` applies to the whole term, so it is not norm + attention + last 8 and is not used. Paper's setting is the A2 row. Its 20:50 explanation applied to the other 4 only.
- 2026-11-06 22:05 Rule gaps, settled here before reading `off:residual`: 25-50% loss on `off:residual` is reported as partial support, not as any of the three named outcomes; an operator type where MSE and KL disagree is neither essential nor sufficient, and is reported as such; if F is partial, "no such site exists" becomes "none among the sites run". Sensitivity, exploratory: gains are recomputed without the 5 responses that carry most of the gap, as a few responses dominate the MSE gap.
- 2026-11-06 23:10 Stage K: see `runs/e14/controls/`; `on:softmax`, `on:rope_table`, `on:add1`, `on:add2`, `on:act` hash identical to native across all layers. Only operators proven identical are dropped from stage F (`scripts/e14/prune_f.py`; full list kept as `lists/F.full.txt`). These sites are no-ops alone, so they count as "no effect by construction", not as evidence that the operator does not matter: `on:residual` (both adds) is not a no-op.
- 2026-11-07 02:15 Greedy stopped after 3 rounds at `on:add1+add2+o+qk` (G MSE 0.996, G KL 1.197; rounds in `runs/e14/greedy.json`). It was chosen on the same 200 responses it is scored on, so these gains carry selection bias; a held-out check is not registered and is left for Erland.
- 2026-11-07 02:15 Deviation: the 22:05 rule "rollouts on any C or D setting at G >= 90%" gave 47 settings, nearly every `off:` one. They keep most of the model in FP32, so they cannot pass the time clause, and rollouts on them would take most of the remaining budget. Claims placed so workers skip all but the greedy set and all-except-MLP. Timing job `e14_T` added: native, all-except-MLP, greedy set, FP32 in turn on one GPU, 3 repeats.
- 2026-11-07 03:13 Independent attempt to falsify the greedy set (scripts in `/tmp/e14review/`, not kept). Findings: (a) the paired difference from all-except-MLP includes zero (MSE -0.0068, CI -0.0131 to +0.0051; KL -0.00069, CI -0.0028 to +0.00037); response 8 gives 101% of the MSE difference, responses 15 and 8 give 67% and 39% of the KL difference; without 8 and 15 gains are (0.931, 0.952) against (0.931, 0.980); without the 4 longest responses and 15, the set misses 90% on MSE (0.894). (b) `o` is not identified: response 15 drives the pick; in split-half last-round selection `o` wins 53%, `norm2` 26%, `norm1` 19%; selection bias about +0.018 on MSE and +0.12 on KL; the first pick is also unstable. (c) Cost: peak memory 18.2 against 24.5 GB holds; time is about 3% lower in one repeat. (d) `trajectory_token_equal_fraction` (0.278 against 0.369) comes from 3 responses and does not track fidelity across settings (r = 0.12 with KL). Rollout counts tie at 188 but on different responses. (e) Top-1 is not comparable across head formats: a BF16 head adds 3 to 9 matches. MSE and KL are not flattered by the BF16 head, though no matching-head run exists. (f) Mechanism: FP32 residual is rounded to BF16 whenever it is read; this set is a high-precision accumulator plus FP32 `qk` and `o`, not an FP32 stream.
- 2026-11-07 05:46 Wind-down for the 06:30 end. Unstarted F sites held back (`lists/F.notrun.txt`, claims marked `winddown`, removed afterwards so the grid can resume). Stage R and stage H did not run: F was not on course to finish, which is the registered condition for H. Clean timing job `e14_T2` runs alone after the F workers finish.
- 2026-11-07 05:54 Exploratory: response 8 (1,024 of 2,498 positions) carries 73% of the native-to-FP32 MSE gap. Median single-site G MSE in layers 0-13 falls from 0.262 to 0.013 without it.
- 2026-11-07 06:17 Clean timing: only job on the node. Runners stopped at 06:18; stop file then removed, so runners from Slurm jobs 367164-367166 will idle rather than exit if those jobs start. 158 of 352 F sites ran; 194 are not run and can resume from `lists/F.txt`, as finished sites are skipped. No errors in any stage.

## Results (2026-11-07)

Pilot tier. Full table `runs/e14/table.tsv` (335 settings, 100,000 resamples), verdicts `runs/e14/report.txt` (`scripts/e14/report.py`).

**Observed.** G is the share of full FP32's gain; time and memory from the clean run, except rollouts, which come from runs with rollouts. Intervals are 95% paired bootstrap over 200 responses.

| Setting | G MSE | G KL | Top-5 of 2,498 | Rollouts of 200 | Time | Peak GB |
|---|---|---|---|---|---|---|
| Native | 0 | 0 | 1,662 | 187 | 1.00x | 16.7 |
| All-except-MLP (paper) | 0.941 [0.905, 0.959] | 0.935 [0.864, 1.064] | 1,783 | 188 | 1.30x | 24.5 |
| Residual, `qk`, `o` (greedy) | 0.996 [0.862, 1.022] | 1.197 [0.832, 1.653] | 1,794 | 188 | 1.10x | 18.2 |
| FP32 | 1 | 1 | 1,788 | 186 | 2.42x | 47.3 |
| `on:residual` | 0.524 [0.147, 0.575] | 0.352 [0.063, 0.681] | 1,679 | 188 | not measured clean | not read |
| `off:residual` | 0.673 [0.470, 0.706] | 0.713 [0.077, 1.168] | 1,714 | not run | not measured clean | not read |
| `on:qk` | 0.781 [0.489, 0.831] | 0.079 [-1.241, 0.691] | 1,771 | 187 | not measured clean | not read |
| `off:qk` | 0.648 [0.484, 0.677] | 0.602 [0.157, 0.899] | 1,671 | not run | not measured clean | not read |

Sites: 158 of the 352 non-no-op layer x operator sites ran; 160 are bit-identical to native (stage K). 85 of 158 have |G KL| > 0.10; none has q < 0.05 on KL or MSE. Whole layers: no single layer's G KL has q < 0.05; 2 have q < 0.05 on MSE. Paper's full-FP32 ratio was 3.02x with weights recast each forward (LayerCast); this executor caches them, so 2.42x is not the paper's implementation.

**Interpretation.**
- The paper's sentence that the residual stream carries most of the rounding needs softening. FP32 in the two residual adds alone gives about half the MSE gain and a third of the KL gain at no measurable arithmetic change elsewhere, and leaving them out costs about a third. That is an important part, not most.
- This is a high-precision accumulator, not an FP32 stream. The residual is rounded to BF16 every time a module reads it.
- The attention scores matter separately. `qk` is the only single operator whose absence costs at least 25% on both metrics with both tests surviving.
- MSE and KL respond to different things, and MSE is fragile. One response carries 73% of the full gap, so early single-site MSE gains mostly change that one response's outcome. That also applies to the paper's own MSE numbers for this table.
- At single-site grain the alternative in the registration is not rejected: effects look like re-rolled noise on KL (no depth trend, signs near even, none significant).
- `o` in the greedy set is not well identified: other third picks win on other splits. Read the finding as "accumulator plus attention scores plus a third operator". Selection bias, about +0.12 on KL, is in the table's 1.197.

**Decision, against the rule as written.**
- *Prediction 1:* wrong as written; held only after adding the paper's rounding points. *Prediction 2:* half right: `on:residual` passes 30% on both, `off:residual` loses 33% and 29%, not 50%. *Prediction 3:* `softmax`, `rope_table` right; `head` wrong by a little (G KL 0.078). *Prediction 4:* wrong on size (85 sites above 10%), right that none survives correction; `qk` KL signs 71%, MSE signs up to 100%; sums miss type effects by more than 2x for most types. *Prediction 5:* right on KL (depth correlation 0.05); early layers are not clearly worse (10 against 7 of 16). MSE does fall with depth (-0.85).
- *Gate:* passed on rerun. *Essential:* `qk`, `attn_matmul`, `attn`, and `block`, which is trivially so. `residual` and `add2` meet the size only, failing on KL. *Sufficient:* only `block`. `residual`, `q`, `k`, `norm` meet the size only.
- *Better than the paper:* the greedy set passes all three written clauses: G >= 90% on both, 1.10x against 1.30x, 188 rollouts. But the rule's clauses are thresholds, and the review shows the fidelity difference is unresolved and rests on responses 8 and 15. Claim equal fidelity at lower cost, not better fidelity.
- *Residual inference:* `off:residual` loses 25-50%, reported as partial support (log, 22:05). The paper's "most" is not supported.
- *Sites:* no site qualifies among those run, so the 10-site follow-up did not run.
- *Next, for Erland:* see `STATE.md`. Stages H and R did not run.

## Later note
- 2026-11-07 11:02 From review of E14O: raw top-5 against the BF16 reference partly measures ties when a setting's output is FP32. So raw top-5 and top-1 are not comparable between FP32-head settings (`off:`, FP32) and BF16-head settings (`on:`). MSE and KL are unaffected. Rounded top-5 is stored from now on.
- 2026-11-08 01:14 Stage F complete: 352 of 352 non-no-op sites, plus 160 no-ops by hash. Stage R under way on 32 GPUs.
- 2026-11-08 01:25 Full F (100,000 resamples, BH over 352): 193 of 352 sites have |G KL| > 0.10; one survives correction, `on:rope@16`, positive on KL. No site survives on MSE. KL sign share per operator 0.41 to 0.66. By the registered site rule, the 10 sites with the highest G KL run together with rollouts (`lists/S10.txt`).
- 2026-11-08 01:53 Registered site follow-up: the 10 sites with the highest single G KL (0.435 to 0.529) together give G MSE 0.314, G KL 0.078, 186 rollouts (native 187). Single-site KL gains do not add, as expected when the largest of 352 noisy estimates are chosen. Verdict on the site rule: one site qualified by the test; the 10-site set gives no useful gain. No cheaper route through single sites.
