# State

Project CrossMismatchBench · Mode attended (away periods 2-3 ended 2026-11-08 04:47 UTC) · Updated 2026-11-08 04:47 UTC

## Hand-back / plan for this period

Hand-back (2026-11-08 04:47 UTC, away periods 2 and 3, level 3, contract revisions 2 and 3). Stopped 3.5 hours early: every registered line finished and no further run I could register was worth the GPU time. Table: https://claude.ai/artifact/LcMGZrTZz6wa853E8iNwM7 (private).

- **Main result, Jais:** FP32 in only the residual adds, `qk` and `norm2` (`on:add1+add2+norm2+qk`) runs at 1.05x native and 16.8 GB, against all-except-MLP's 1.33x and 24.5 GB (clean timing). On all 1,200 unused responses pooled it beats all-except-MLP on both metrics: G 1.09 and 1.06 against 0.94 and 0.92. But that pooling was exploratory, and its registered confirmation on the last 400 (E14V3) did not replicate the KL advantage: better on MSE only. Claim: lower MSE and at least equal KL at much lower cost; a KL advantage is not established.
- **Why it works:** an FP32 residual add only matters when its reader also stays in FP32 (E14C2), so `norm2` makes `add1` useful. Full factorial (E14C, 128 sets): nothing below 3 types passes; only `residual` and `qk` have main effects on both metrics. The set needs its full depth (E14L).
- **Residual + `qk` + `o`:** passed on the first held-out sample, failed on the other two; worse than all-except-MLP on KL in E14V3. Not a reliable set.
- **Single sites:** all 352 forward and 512 reverse ran. One forward site survives correction; the 10 best together give almost nothing. Single sites are noise.
- **OLMoE:** reproduced the paper exactly, then every operator type, layer, site both ways, and all 128 combinations of 7 types: nothing lowers both MSE and KL by 10%. Only real lever: an FP32 head, KL -10%. The residual adds hurt OLMoE slightly, the reverse of Jais.
- **Errors and fixes:** a GPU metric shortcut changed top-5 counts through ties and was dropped; top-5 and router counts against the BF16 reference need rounded targets, now stored. All four nodes hash identical. No errors in any final run.
- **Nothing committed or pushed.**

Waiting on you:
- Whether to rest the paper's selective-FP32 claim on this set; recommendation: report MSE and cost firmly, KL as "not worse", and add rollouts of the `norm2` set on the third sample if you want a full pooled rollout count (about 30 min).
- Llama and Qwen need their NVIDIA logits from the NVIDIA cluster; the AMD side is ready.
- Slurm jobs 367164-367166: runners have stopped; cancel them if they are still running and idle.
- `~/erland/restored/` holds about 53 GB; `dl/` shards can go.

Earlier hand-back, period 1:

Hand-back (2026-11-07 06:20 UTC, away period 1, level 2, contract revision 1). E14 note has the detail: `docs/pilots/E14-selective-fp32-ablation.md`.

- **Ran:** paper's table reproduced exactly (12 settings), operator types both ways, every layer both ways, greedy, timing, 158 of 352 layer x operator sites. Not run: 194 sites (resumable), reverse sites (R), OLMoE (H). No errors. About 80 GPU-h on allocation 354563.
- **Best set:** FP32 in only the two residual adds, the QK matmul and `o_proj` gives gains of 1.00 on MSE and 1.20 on KL at 1.10x time and 18.2 GB, against all-except-MLP's 0.94, 0.94, 1.30x and 24.5 GB, with 188 rollouts each. Passes the written rule. Claim equal fidelity at lower cost, not better: the difference rests on 2 responses, `o` is unstable and KL carries about 0.12 of selection bias.
- **Paper's residual sentence:** only partly supported. Residual adds alone give 0.52 and 0.35; leaving them out costs about a third. "Most" is too strong, and it is an accumulator rather than an FP32 stream.
- **For your review planning:** one response (8) carries 73% of the MSE gap between native and FP32 in the paper's table. Worth knowing before relying on those MSE numbers.
- **Single sites:** none survives correction; effects look like re-rolled noise on KL.
- **Wrong or fixed along the way:** prediction 1 failed at first (paper rounds at module exits; fixed and rerun). Two independent reviews changed the analysis and found the caveats above. I first told you the set "beats" the paper's setting; the review showed that was too strong.
- **Nothing committed; nothing pushed.** E14 code and notes are uncommitted on top of 1cffac6, as you did not ask for a commit.

Waiting on you:
- Held-out check of the best set on responses outside the 200, about 1 GPU-h. Recommended first: it removes the selection bias and needs no new data. Needs your OK; it is not registered.
- Slurm jobs 367164-367166 are still pending. If they start now they hold 24 GPUs idle, as the queue is empty. Keep them only if more runs are approved; otherwise `scancel 367164 367165 367166`.
- Resume the 194 sites, run OLMoE, or neither. Recommendation: OLMoE by operator type, since FP32 hurts it and this map is one model only.
- `~/erland/restored/` holds 53 GB of restored backup, including 48 GB of shards in `dl/` that are safe to delete once you are done; E14's reference depends on `tree/`.

## Now

- Contract v0 built (E1-E4, E6, tier 1, E7 builder, E8, E10/E11 code); **S1 sign-off pending**
  (`docs/S1_CONTRACT_V0.md`, P1-P7). Sign-off starts Ryaas's R2.
- E5 pilot (approved 2026-10-11): MI210 generate runs done, self-repeats bit-identical; waiting for the A100 side
  (step 0 inventory check, A100 generate runs) before the MI210 score runs.
- E9 workloads: MMLU, GSM8K, ARC, MATH-500, HumanEval built and scored on the MI210 (sanity only); MATH length
  check at 2,048 tokens done (Q70); XSTest blocked (gated dataset, 403).
- E14 selective FP32 ablation on Jais: done to the stop time; verdicts in its note.
- Running: nothing · Queue: `tools/pool.sh` empty, runners stopped · Allocation: 354563 (auh7-1b-gpu-296, 1 CPU, until 2026-11-14); 367164-367166 pending.

## Waiting for Erland

- S1: agree P1-P7 with Ryaas.
- Q70: keep MATH at 1,024 tokens or move to 2,048 (results in `docs/WORKLOG.md`, 2026-10-12).
- A100 access for E5 (an A100 Slurm cluster exists since 2026-10-15, per wm_vendor_mismatch) and which allocation
  to use for MI210 runs here.
- XSTest access (dataset page, token owner); E13 citation blocked by the cluster proxy (arXiv).

## Transitions

- 2026-11-08 04:47 Away periods 2 and 3 end early, all registered work done; runners stopped.
- 2026-11-08 04:17 E14V3 confirmation: `norm2` set better on MSE only.
- 2026-11-07 23:06 Slurm jobs 367164-367166 start; 32 GPUs; all hosts hash identical.
- 2026-11-07 13:30 E14C factorial complete.
- 2026-11-07 10:10 E14V held-out check passes for the `o` set.
- 2026-11-07 06:20 Away period 1 ends; E14 results and hand-back written.
- 2026-11-07 02:15 Greedy stopped at residual + `qk` + `o`; site grid started.
- 2026-11-06 21:27 E14 reproduction gate passed on rerun.
- 2026-11-06 19:20 Away period 1 starts (contract revision 1); backup shards 6, 7, 12, 75 restoring to `~/erland/restored/2026-10-backup/`.

- 2026-10-18 Research loop adopted (ADR 0011): `STATE.md`, `CONTRACT.md`, `LEDGER.md`, `docs/research-ops.md`,
  `tools/pool.sh`; `docs/WORKLOG.md` kept as history.
