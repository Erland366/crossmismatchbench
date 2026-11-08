#!/bin/bash
# E14 final sets: rollouts on the greedy set, on every stage C or D setting at gain >= 90% on both metrics, and on all-except-MLP.
# Note: docs/pilots/E14-selective-fp32-ablation.md
set -euo pipefail
test -s runs/e14/greedy.done && [ -n "$(tr -d '[:space:]' < runs/e14/greedy.done)" ] || { echo "no greedy set"; exit 1; }
$PY - <<'P'
import json, sys
from pathlib import Path
sys.path.insert(0, 'scripts/e14')
import grid
run = Path('runs/e14/main'); safe = lambda n: n.replace(':', '_').replace('@', '_at_').replace('|', '--')
J = lambda n: json.load(open(run/f'{safe(n)}.json'))
nat, fp = J('native'), J('fp32')
g = lambda r, k: (nat[k]-r[k])/(nat[k]-fp[k])
out = [Path('runs/e14/greedy.done').read_text().strip(), 'off:mlp']
for n in grid.stage('C') + grid.stage('D'):
    if (run/f'{safe(n)}.json').exists():
        r = J(n)
        if min(g(r, 'raw_logit_mse'), g(r, 'forward_kl')) >= .9 and n not in out: out.append(n)
Path('runs/e14/lists/Gf.txt').write_text('\n'.join(out) + '\n'); print(out)
P
exec $PY scripts/e14/worker.py runs/e14/final runs/e14/lists/Gf.txt --rollouts
