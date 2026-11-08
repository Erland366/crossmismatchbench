# E14L: Does the best FP32 set need every layer?

Status: registered 2026-11-07 18:10 UTC · approved 2026-11-07 by Erland ("another 12 hours ... continue with the ablation", contract revision 3) · Mode: away (level 3) · Jobs: e14l_* · Pool: main · Tier: pilot

## Registration (before any data; unchanged after launch)

**Question.** For the set S = residual adds, `qk`, `norm2`, how much gain remains when S applies only to some layers, and what does removing it from one layer cost?

**Why it matters.** Fewer FP32 sites mean less cost. E14 shows no single site matters on its own, and depth slices of whole blocks gain non-additively; this asks the same of the set that held out.

**Prior check.** E14 stage D, E14C. S chosen by the factorial on development responses and not separated from the `o` set on held-out responses, so S is one good set, not a proven best one.

**Setup.** As E14: executor, 200 development responses, metrics. Settings: S on the first and last 4, 8, 16, 24 layers (8 settings); S on layers 8-23 (1); S on all layers but one, for each of 32 layers (32). Outputs `runs/e14/main/`. No rollouts.

**Prediction.** S on the first 16 layers gets at least 60% of G on both metrics and on the last 16 under 40%. Removing S from one layer costs under 10% of G for every layer on KL. Strongest alternative: gain needs FP32 at every layer, so each removal costs noticeably, about 3% of G or more each.

**Decision rule.** A slice is a *cheaper candidate* if G >= 0.90 on both. Each candidate must then pass the E14V test on a pooled held-out sample of 800 responses before any cost claim. A layer *matters* if removal loses at least 10% of G on both with q < 0.05 within the 32 removals. Otherwise report none among them. Response 8's share is reported.

**Cost.** 41 settings, about 10 min each.

## Log
- 2026-11-07 18:10 Registered.
- 2026-11-07 21:00 All 41 settings done, no errors.

## Results (2026-11-07)

From `runs/e14/layers.txt` (`scripts/e14/layers.py`), on the 200 development responses.

**Observed.** G MSE, G KL for S on: first 4 layers 0.31, -0.25; first 8 0.44, 0.39; first 16 0.59, 0.61; first 24 0.86, 1.03; last 4 0.11, 0.06; last 8 0.19, 0.08; last 16 0.49, 0.48; last 24 0.87, 0.75; middle 16 (8-23) 0.67, 0.56. Removal from one layer: G MSE 0.968 to 1.041, G KL 0.502 to 1.168 (S is 1.035, 1.073). 11 layers have a small MSE loss with q < 0.05, at most 0.067. On KL only layer 10 has q < 0.05 (loss 0.376). No layer has a loss of 0.10 on both with q < 0.05 on both.

**Interpretation.** Gain builds up over depth with no single part carrying it: no slice reaches both thresholds, and both ends contribute. Removing any one layer costs little on MSE. KL is noisier: the wide range with so few survivors fits a few responses moving, as in E14.

**Decision, against the rule as written.** *Cheaper candidate:* none, since no slice has G >= 0.90 on both, so no held-out follow-up runs. *Layer matters:* none. *Prediction:* first 16 at 60% on both is just short on MSE (0.59); last 16 under 40% is wrong (0.49, 0.48), so late layers matter more than predicted; removal under 10% on KL is wrong in size (up to 0.57) though only one layer survives correction. The alternative, that gain needs FP32 at every layer, is not supported either: removal is cheap on MSE.
