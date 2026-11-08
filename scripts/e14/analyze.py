"""E14 analysis: gain of every setting against the registered rule, with a paired bootstrap over the 200 responses.
usage: analyze.py RUN_DIR OUT_TSV  (Note: docs/pilots/E14-selective-fp32-ablation.md)
G = (m_native - m_setting) / (m_native - m_fp32), pooled over positions as in the paper. For on: settings p tests G != 0. For off: settings
it tests loss = 1 - G != 0, since the rule asks what leaving the site in BF16 costs. BH q is within each registered stage (B, C, D, F, R).
Settings in no stage (A, A2, G) get q = nan. usage: analyze.py RUN_DIR OUT_TSV [RESAMPLES]; the floor on q is stage size / RESAMPLES."""
import json, sys, numpy as np
from pathlib import Path
run, out = Path(sys.argv[1]), sys.argv[2]
KEYS = ('raw_logit_mse', 'forward_kl')
def load(p):
    rows = [json.loads(l)['metrics'] for l in open(p)]
    w = np.array([r['position_count'] for r in rows], float)
    return w, {k: np.array([r['four_loss_means'][k] for r in rows]) for k in KEYS}
names = {}
for f in run.glob('*-cases.jsonl'):
    names[f.name[:-len('-cases.jsonl')]] = f
w, nat = load(names['native']); _, fp = load(names['fp32'])
B = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
rng = np.random.default_rng(14)
# Multinomial counts over responses: the same resamples for every setting, so comparisons stay paired.
counts = rng.multinomial(len(w), np.full(len(w), 1/len(w)), size=B).astype(np.float32)
cw = counts*w.astype(np.float32); tot = cw.sum(1)
def pooled(a): return (cw @ a.astype(np.float64))/tot
nb = {k: pooled(nat[k]) for k in KEYS}; fb = {k: pooled(fp[k]) for k in KEYS}
pt = lambda a: (a*w).sum()/w.sum()
rows = []
for s, f in sorted(names.items()):
    r = json.load(open(run/f'{s}.json')); _, m = load(f)
    d = {'setting': r['setting'], 'forward_seconds': r['forward_seconds'], 'peak_gb': r['peak_alloc_gb'], 'top5': r['top5_ordered_equal_count'],
         'top1': r['top1_equal_count'], 'rollouts': r.get('bounded_sequence_equal_count', '')}
    for k in KEYS:
        short = 'mse' if k == 'raw_logit_mse' else 'kl'
        g = (pt(nat[k])-pt(m[k]))/(pt(nat[k])-pt(fp[k]))
        gb = (nb[k]-pooled(m[k]))/(nb[k]-fb[k])
        null = 1 - gb if r['setting'].startswith('off:') else gb
        d.update({short: pt(m[k]), f'G_{short}': g, f'lo_{short}': np.percentile(gb, 2.5), f'hi_{short}': np.percentile(gb, 97.5),
                  f'p_{short}': min(1, 2*min((null <= 0).mean(), (null >= 0).mean()) + 1/B)})
    rows.append(d)
sys.path.insert(0, str(Path(__file__).parent))
import grid
stage_of = {n: st for st in 'BCDFR' for n in grid.stage(st)}
def family(n): return stage_of.get(n)
for short in ('mse', 'kl'):
    fams = {}
    for i, d in enumerate(rows):
        rows[i][f'q_{short}'] = float('nan')
        if family(d['setting']): fams.setdefault(family(d['setting']), []).append(i)
    for ids in fams.values():
        ps = np.array([rows[i][f'p_{short}'] for i in ids]); order = np.argsort(ps); q = np.empty(len(ps)); prev = 1.0
        for rank in range(len(ps)-1, -1, -1):
            prev = min(prev, ps[order[rank]]*len(ps)/(rank+1)); q[order[rank]] = prev
        for i, v in zip(ids, q): rows[i][f'q_{short}'] = float(v)
cols = ['setting', 'mse', 'G_mse', 'lo_mse', 'hi_mse', 'q_mse', 'kl', 'G_kl', 'lo_kl', 'hi_kl', 'q_kl', 'top5', 'top1', 'rollouts', 'forward_seconds', 'peak_gb']
with open(out, 'w') as o:
    o.write('\t'.join(cols)+'\n')
    for d in sorted(rows, key=lambda d: d['setting']):
        o.write('\t'.join(f'{d[c]:.6g}' if isinstance(d[c], float) else str(d[c]) for c in cols)+'\n')
print('wrote', out, len(rows))
