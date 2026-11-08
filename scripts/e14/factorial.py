"""E14C analysis, written before the factorial finished. Cells: all 128 subsets of 7 types. Ranking: sets with G >= 0.90 on both, by fewest types
(residual = one), then capped mean G (G capped at 1). Effects: half-contrasts of pooled raw MSE and KL over all 128 cells, with paired bootstrap over
responses and BH across all effects, with and without response 8. usage: factorial.py RUN_DIR OUT_JSON. Note: docs/pilots/E14C-combination-factorial.md"""
import itertools, json, sys, numpy as np
from pathlib import Path
run, out = Path(sys.argv[1]), sys.argv[2]
ATOMS = {'residual': ['add1', 'add2'], 'qk': ['qk'], 'o': ['o'], 'norm1': ['norm1'], 'norm2': ['norm2'], 'k': ['k'], 'q': ['q']}
A = list(ATOMS); safe = lambda n: n.replace(':', '_').replace('@', '_at_')
def load(n):
    R = [json.loads(l)['metrics'] for l in open(run/f'{safe(n)}-cases.jsonl')]
    return np.array([r['position_count'] for r in R], float), np.array([r['four_loss_means']['raw_logit_mse'] for r in R]), np.array([r['four_loss_means']['forward_kl'] for r in R])
w, mn, kn = load('native'); _, mf, kf = load('fp32'); pt = lambda a: (a*w).sum()/w.sum()
cells, missing = {}, []
for bits in itertools.product((0, 1), repeat=7):
    on = [a for a, b in zip(A, bits) if b]
    name = 'on:' + '+'.join(sorted(x for a in on for x in ATOMS[a])) if on else 'native'
    if (run/f'{safe(name)}-cases.jsonl').exists(): cells[bits] = (name, on, *load(name)[1:])
    else: missing.append(name)
print('cells', len(cells), 'missing', missing)
assert not missing, 'factorial incomplete'
gm = lambda m: (pt(mn)-pt(m))/(pt(mn)-pt(mf)); gk = lambda k: (pt(kn)-pt(k))/(pt(kn)-pt(kf))
rows = []
for bits, (name, on, m, k) in cells.items():
    g = (gm(m), gk(k)); rows.append({'setting': name, 'types': on, 'n': len(on), 'G_mse': g[0], 'G_kl': g[1], 'capped_mean': (min(g[0], 1)+min(g[1], 1))/2, 'pass': bool(min(g) >= .9)})
rows.sort(key=lambda r: (not r['pass'], r['n'], -r['capped_mean']))
best = max(rows, key=lambda r: r['capped_mean'])
print('passing', sum(r['pass'] for r in rows)); [print(f"  {r['n']} {r['G_mse']:.3f} {r['G_kl']:.3f} {r['setting']}") for r in rows[:12]]
print('best by capped mean', best['setting'], round(best['G_mse'], 3), round(best['G_kl'], 3))
print('without residual and qk, best:', max((r for r in rows if 'residual' not in r['types'] and 'qk' not in r['types']), key=lambda r: r['capped_mean'])['setting'])
print('passing sets by size', {n: int(sum(r["pass"] and r["n"] == n for r in rows)) for n in range(8)})
contrasts = {a: [1 if b[i] else -1 for b in cells] for i, a in enumerate(A)}
for x, y in itertools.combinations(range(7), 2): contrasts[A[x]+' x '+A[y]] = [(1 if b[x] else -1)*(1 if b[y] else -1) for b in cells]
M = np.stack([c[2] for c in cells.values()]); K = np.stack([c[3] for c in cells.values()])
B = 20000; rng = np.random.default_rng(14)
def effects(metric, keep):
    cnt = rng.multinomial(len(w[keep]), np.full(len(w[keep]), 1/len(w[keep])), size=B)*w[keep]; tot = cnt.sum(1)
    res = {}
    for name, c in contrasts.items():
        v = (np.array(c)[:, None]*metric[:, keep]).sum(0)/(len(c)/2)
        p_ = (v*w[keep]).sum()/w[keep].sum(); b = (cnt @ v)/tot
        res[name] = dict(effect=float(p_), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), p=float(min(1, 2*min((b <= 0).mean(), (b >= 0).mean())+1/B)))
    ps = sorted(res, key=lambda n: res[n]['p']); prev = 1.0
    for i in range(len(ps)-1, -1, -1):
        prev = min(prev, res[ps[i]]['p']*len(ps)/(i+1)); res[ps[i]]['q'] = prev
    return res
allr = np.ones(len(w), bool); no8 = allr.copy(); no8[8] = False
E = {'mse': effects(M, allr), 'kl': effects(K, allr), 'mse_no8': effects(M, no8), 'kl_no8': effects(K, no8)}
for k, r in E.items():
    print('--', k); [print(f"  {n:22s} {v['effect']:+.5f} [{v['lo']:+.5f},{v['hi']:+.5f}] q={v['q']:.4f}") for n, v in sorted(r.items(), key=lambda kv: kv[1]['p'])[:9]]
json.dump({'rows': rows, 'effects': E}, open(out, 'w'), indent=1)
