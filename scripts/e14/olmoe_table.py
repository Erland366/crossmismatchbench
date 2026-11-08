"""OLMoE operator effects as percent change from native, with paired bootstrap over the 128 responses. usage: olmoe_table.py OUT_JSON. Note: docs/pilots/E14O-olmoe-ablation.md"""
import json, sys, numpy as np
from pathlib import Path
R = Path('runs/e14/olmoe'); names = None
def load(f):
    global names
    d = json.load(open(f))['per_case']; names = names or sorted(d); n = names
    return dict(sq=np.array([d[x]['sq_err'] for x in n]), kl=np.array([d[x]['kl'] for x in n]), p=np.array([d[x]['positions'] for x in n], float), v=d[n[0]]['vocab'],
                top5=sum(d[x].get('ord5_r', d[x]['ord5']) for x in n), router=sum(d[x].get('router_set_equal_r', d[x]['router_set_equal']) for x in n), slots=sum(d[x]['router_slots'] for x in n), hash=None)
N = load(R/'native.json'); B = 20000; idx = np.random.default_rng(14).integers(0, len(names), (B, len(names)))
stat = lambda a, den: a[idx].sum(1)/den[idx].sum(1)
out = {}
for f in sorted(R.glob('*.json')):
    s = json.load(open(f))['setting']; x = load(f); row = {'top5': x['top5']/x['p'].sum(), 'router': x['router']/x['slots'], 'hash': json.load(open(f))['logit_sha256']}
    for key in ('sq', 'kl'):
        den = N['p']*N['v'] if key == 'sq' else N['p']
        b = 100*(stat(x[key], den)/stat(N[key], den)-1); p_ = 100*(x[key].sum()/N[key].sum()-1)
        row[key] = [float(p_), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), float(min(1, 2*min((b <= 0).mean(), (b >= 0).mean())+1/B))]
    out[s] = row
json.dump(out, open(sys.argv[1], 'w')); print('wrote', len(out))
