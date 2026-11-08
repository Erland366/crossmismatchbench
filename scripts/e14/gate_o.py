"""E14O gate: native and FP32 must equal the paper's per-case results. Counts exact; floats within 1e-9 relative, as sums run on the GPU (4e-11 seen). usage: gate_o.py RUN_DIR"""
import json, os, sys
from pathlib import Path
W = Path(os.environ['E14_RESTORE'])/'deadline_runs/olmoe'; run = Path(sys.argv[1]); bad = 0
K = ('sq_err', 'prob_sq_err', 'kl', 'top1', 'ord5', 'set5', 'router_set_equal', 'router_ord_equal', 'router_positions_all_layers_equal', 'equal_bits', 'router_logit_sq_err')
for s, p in (('native', 'final-bf16.json'), ('fp32', 'final-fp32.json')):
    a = json.load(open(W/p))['per_case']; b = json.load(open(run/f'{s}.json'))['per_case']
    assert set(a) == set(b), (len(a), len(b))
    diffs = 0; first = None
    for n in a:
        for k in K:
            x, y = a[n].get(k), b[n].get(k)
            if x != y and not (isinstance(x, float) and isinstance(y, float) and abs(x-y) <= 1e-9*abs(x)):
                diffs += 1; first = first or (n, k, x, y)
    print(s, 'cases', len(a), 'diffs', diffs, first or ''); bad += diffs
print('GATE', 'PASS' if not bad else 'FAIL'); sys.exit(1 if bad else 0)
