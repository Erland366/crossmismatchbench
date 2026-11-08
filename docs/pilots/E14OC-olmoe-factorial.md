# E14OC: OLMoE, every combination of 7 operator types

Status: registered 2026-11-08 03:50 UTC · approved 2026-11-07 by Erland (contract revision 3) · Mode: away (level 3) · Jobs: e14oc_* · Tier: pilot

## Registration (before any data; unchanged after launch)

**Question.** On OLMoE, does any combination of `head`, `o`, `k`, `v`, `q`, `experts`, `residual` lower both MSE and KL by at least 10%, and which interactions matter?

**Why it matters.** No single type does on OLMoE (E14O). The Jais core only appeared in combination.

**Setup.** As E14O, 128 subsets as `on:` settings; types picked by Claude as those that did not raise MSE alone in E14O (the head lowered KL most). Outputs `runs/e14/olmoe/`.

**Prediction.** No combination lowers both by 10%; the head's KL effect is additive to the rest.

**Decision rule.** *Helpful* as E14O: both fall at least 10% with both intervals excluding zero after BH over the 128. Effects as half-contrasts of pooled raw metrics, BH over all 28 effects, as E14C.

**Cost.** About 4 to 15 min per setting.

## Log
- 2026-11-08 03:50 Registered.
- 2026-11-08 04:17 All 127 subsets done, no errors.

## Results (2026-11-08)

`runs/e14/olmoe_factorial.txt`. **Observed.** No subset is helpful: none lowers both MSE and KL by 10%. Best by sum: `add1+add2+experts+head+k+q` MSE -2.0%, KL -11.2%. Effects with q < 0.05: `head` (MSE -0.24%, KL -10.2%) and `residual` (MSE +1.04%). **Interpretation.** On OLMoE the head's KL effect is the only real lever, and it adds on its own, as predicted. The residual adds, which are the core on Jais, move OLMoE slightly away from the reference. The best set depends on the model at the level of single operators. **Decision.** Prediction right on both counts; no helpful combination exists among those run.
