#!/bin/bash
# E14 time ratios: one GPU, sets in turn, repeated, with the fixed weight cache, so each ratio shares its load. Note: docs/pilots/E14-selective-fp32-ablation.md
set -euo pipefail
for rep in 1 2 3; do
  $PY scripts/e14/worker.py runs/e14/timing/rep$rep runs/e14/lists/Gf_timing.txt
done
