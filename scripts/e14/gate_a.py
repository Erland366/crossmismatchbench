"""E14 gate: stage A must reproduce the paper's restored results exactly, or later stages stay blocked. Exit 0 only on a full match.
usage: gate_a.py RUN_DIR"""
import json, os, sys
from pathlib import Path
R = Path(os.environ['E14_RESTORE']); J = R/'deadline_runs/jais_sel'
LC = R/'Python_project/amd_nvidia_mismatch_root/amd_nvidia_mismatch_main/artifacts/paper-precision-baselines-20260920-v1/layercast-main/pass-0/metrics.json'
M = {'native': J/'native-v2.json', 'on_head': J/'head.json', 'on_norm+final_norm': J/'norm.json', 'on_attn': J/'attn.json', 'on_mlp': J/'mlp.json',
     'on_block_at_0-7--rb_at_0-7': J/'first8.json', 'on_block_at_24-31--rb_at_24-31': J/'last8.json', 'on_norm+final_norm+attn--rm': J/'norm+attn-v2.json',
     'on_norm+final_norm+attn+head--rm': J/'norm+attn+head.json', 'on_norm+final_norm+attn_at_0-23,block_at_24-31--rm_at_0-23--rb_at_24-31': J/'norm+attn+last8.json',
     'off_mlp': J/'nomlp.json', 'fp32': LC}
K = ('raw_logit_mse', 'forward_kl', 'probability_mse', 'top1_equal_count', 'top5_ordered_equal_count', 'top5_set_equal_count', 'bounded_sequence_equal_count')
run = Path(sys.argv[1]); bad = 0
for s, p in M.items():
    f = run/f'{s}.json'
    if not f.exists(): print('MISSING', s); bad += 1; continue
    a, b = json.load(open(p)), json.load(open(f))
    # Counts must be exact. Floats may differ by summation order only (seen: 2e-16 relative); anything larger fails.
    d = {k: (a.get(k), b.get(k)) for k in K if a.get(k) != b.get(k)
         and not (isinstance(a.get(k), float) and isinstance(b.get(k), float) and abs(a[k]-b[k]) <= 1e-12*abs(a[k]))}
    print('MATCH' if not d else 'DIFF', s, d or '')
    bad += bool(d)
print('GATE', 'PASS' if not bad else f'FAIL {bad}')
sys.exit(1 if bad else 0)
