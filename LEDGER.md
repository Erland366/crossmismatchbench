# Ledger

Every number used outside a run directory (proposal, paper, slides, notes) gets a row. Pilot numbers are marked
`pilot` and carry no claim (a pilot is not a canonical result). ICLR numbers kept for the rebuttal stay in
`docs/rebuttal_reserve.md`.

| Date | Quantity | Value | Evidence | Note | Runs / files | Analysis script | Commit |
|---|---|---|---|---|---|---|---|
| 2026-11-07 | All-except-MLP forward time | 1.297x native | pilot | reproduces paper's 1.30x | `runs/e14/timing/clean/` | `scripts/e14/analyze.py`, `report.py` | uncommitted on 1cffac6 |
| 2026-11-07 | Greedy set forward time | 1.104x native | pilot | one clean run; 1.10x in 3 loaded repeats | `runs/e14/timing/clean/` | `scripts/e14/analyze.py`, `report.py` | uncommitted on 1cffac6 |
| 2026-11-07 | Greedy set peak memory | 18.2 GB (all-except-MLP 24.5, FP32 47.3) | pilot |  | `runs/e14/timing/clean/` | `scripts/e14/analyze.py`, `report.py` | uncommitted on 1cffac6 |
| 2026-11-07 | Greedy set G MSE, G KL | 0.996, 1.197 (selection bias about +0.12 on KL) | pilot | chosen and scored on same 200 responses | `runs/e14/main/`, `runs/e14/final/` | `scripts/e14/analyze.py`, `report.py` | uncommitted on 1cffac6 |
| 2026-11-07 | `on:residual` G MSE, G KL | 0.524, 0.352 | pilot | direct test of paper's inference | `runs/e14/main/on_residual.json` | `scripts/e14/analyze.py`, `report.py` | uncommitted on 1cffac6 |
| 2026-11-07 | `off:residual` G MSE, G KL | 0.673, 0.713 | pilot | loss 33%, 29% | `runs/e14/main/off_residual.json` | `scripts/e14/analyze.py`, `report.py` | uncommitted on 1cffac6 |
| 2026-11-07 | Response 8 share of native-FP32 MSE gap | 73% | pilot | exploratory; 1,024 of 2,498 positions | `runs/e14/main/*-cases.jsonl` | `scripts/e14/analyze.py`, `report.py` | uncommitted on 1cffac6 |
| 2026-11-08 | `norm2` set forward time, clean | 1.053x native (all-except-MLP 1.333x, FP32 2.451x) | pilot | one clean run, gpu-296 | `runs/e14/timing/clean2/` | `scripts/e14/worker.py` | uncommitted on 1cffac6 |
| 2026-11-08 | `norm2` set peak memory | 16.8 GB (native 16.7, all-except-MLP 24.5, FP32 47.3) | pilot | clean run | `runs/e14/timing/clean2/` | `scripts/e14/worker.py` | uncommitted on 1cffac6 |
| 2026-11-08 | `norm2` set G on 1,200 held-out, pooled | MSE 1.088 [0.984, 1.179], KL 1.060 [0.955, 1.182] | pilot | exploratory pooling | `runs/e14/heldout*/` | `scripts/e14/heldout_pooled3.py` | uncommitted on 1cffac6 |
| 2026-11-08 | All-except-MLP G on 1,200 held-out, pooled | MSE 0.944, KL 0.921 | pilot | exploratory pooling | `runs/e14/heldout*/` | `scripts/e14/heldout_pooled3.py` | uncommitted on 1cffac6 |
| 2026-11-08 | `norm2` set G, confirmation sample | MSE 1.010, KL 0.863 (all-except-MLP 0.916, 0.964) | pilot | registered; KL not better | `runs/e14/heldout3/` | `scripts/e14/heldout3.py` | uncommitted on 1cffac6 |
| 2026-11-08 | Jais factorial passing sets by size | 0 below 3 types; 4 at 3 | pilot | 128 cells, development | `runs/e14/factorial.txt` | `scripts/e14/factorial.py` | uncommitted on 1cffac6 |
| 2026-11-08 | OLMoE FP32 head effect | KL -10.2%, MSE -0.24% | pilot | factorial main effect, q < .05 | `runs/e14/olmoe_factorial.txt` | `scripts/e14/olmoe_factorial.py` | uncommitted on 1cffac6 |
