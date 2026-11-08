"""E14OC analysis: percent change from native per subset, helpful sets by the rule, and half-contrast effects with BH. Note: docs/pilots/E14OC-olmoe-factorial.md"""
import itertools, json, numpy as np
from pathlib import Path
R = Path('runs/e14/olmoe'); A = {'head': ['head'], 'o': ['o'], 'k': ['k'], 'v': ['v'], 'q': ['q'], 'experts': ['experts'], 'residual': ['add1', 'add2']}; K = list(A)
def load(s):
    d = json.load(open(R/(s.replace(':', '_')+'.json')))['per_case']; n = sorted(d)
    return np.array([d[x]['positions'] for x in n], float), np.array([d[x]['sq_err'] for x in n]), np.array([d[x]['kl'] for x in n]), d[n[0]]['vocab']
P, sn, kn, V = load('native'); cells = {}
for bits in itertools.product((0, 1), repeat=7):
    on = [a for a, b in zip(K, bits) if b]; name = 'on:'+'+'.join(sorted(x for a in on for x in A[a])) if on else 'native'
    cells[bits] = (name,) + load(name)[1:3]
B = 20000; idx = np.random.default_rng(14).integers(0, len(P), (B, len(P)))
pct = lambda a, b: 100*(a.sum()/b.sum()-1)
rows = []
for bits, (name, s, k) in cells.items():
    if name == 'native': continue
    bs = 100*(s[idx].sum(1)/sn[idx].sum(1)-1); bk = 100*(k[idx].sum(1)/kn[idx].sum(1)-1)
    rows.append(dict(setting=name, mse=pct(s, sn), kl=pct(k, kn), mse_hi=float(np.percentile(bs, 97.5)), kl_hi=float(np.percentile(bk, 97.5)),
                     p=float(max(2*min((bs >= 0).mean(), 1), 2*min((bk >= 0).mean(), 1))+1/B)))
o = sorted(range(len(rows)), key=lambda i: rows[i]['p']); prev = 1.0
for r in range(len(o)-1, -1, -1): prev = min(prev, rows[o[r]]['p']*len(o)/(r+1)); rows[o[r]]['q'] = prev
print('helpful (both down >= 10%, both upper bounds < 0, q < .05):', [r['setting'] for r in rows if r['mse'] <= -10 and r['kl'] <= -10 and r['mse_hi'] < 0 and r['kl_hi'] < 0 and r['q'] < .05])
for r in sorted(rows, key=lambda r: r['mse']+r['kl'])[:8]: print(f"  {r['setting']:32s} mse {r['mse']:+.1f}% kl {r['kl']:+.1f}%")
M = np.stack([c[1] for c in cells.values()]); Kk = np.stack([c[2] for c in cells.values()])
con = {a: np.array([1 if b[i] else -1 for b in cells]) for i, a in enumerate(K)}
for x, y in itertools.combinations(range(7), 2): con[K[x]+' x '+K[y]] = np.array([(1 if b[x] else -1)*(1 if b[y] else -1) for b in cells])
for lab, X, base in (('mse', M, sn), ('kl', Kk, kn)):
    res = {}
    for n, c in con.items():
        v = (c[:, None]*X).sum(0)/(len(c)/2); e = 100*v.sum()/base.sum(); b = 100*v[idx].sum(1)/base[idx].sum(1)
        res[n] = (e, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), float(min(1, 2*min((b <= 0).mean(), (b >= 0).mean())+1/B)))
    ordr = sorted(res, key=lambda n: res[n][3]); prev = 1.0; q = {}
    for r in range(len(ordr)-1, -1, -1): prev = min(prev, res[ordr[r]][3]*len(ordr)/(r+1)); q[ordr[r]] = prev
    print(lab, 'effects with q < .05 (percent of native):', [(n, round(res[n][0], 2)) for n in ordr if q[n] < .05])
json.dump(rows, open('runs/e14/olmoe_factorial.json', 'w'))
