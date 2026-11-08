"""E14L: by-layer verdicts. Loss from removal = G(set) - G(set without layer i), paired bootstrap, BH within the 32. usage: layers.py. Note: docs/pilots/E14L-best-set-by-layer.md"""
import json, numpy as np
safe = lambda n: n.replace(':', '_').replace('@', '_at_')
def load(n):
    R = [json.loads(l)['metrics'] for l in open(f'runs/e14/main/{safe(n)}-cases.jsonl')]
    return np.array([r['position_count'] for r in R], float), {k: np.array([r['four_loss_means'][k] for r in R]) for k in ('raw_logit_mse', 'forward_kl')}
L = [l.strip() for l in open('runs/e14/lists/L.txt')]; S = 'on:add1+add2+norm2+qk'
w, nat = load('native'); _, fp = load('fp32'); _, st = load(S)
c = np.random.default_rng(14).multinomial(200, np.full(200, 1/200), size=20000).astype(np.float32)*w.astype(np.float32); tot = c.sum(1)
boot = lambda a: (c @ a)/tot; pt = lambda a: (a*w).sum()/w.sum()
G = lambda m, k: (pt(nat[k])-pt(m[k]))/(pt(nat[k])-pt(fp[k]))
keep = np.arange(200) != 8
print('slices: G MSE, G KL, and without response 8')
pk = lambda a, kk: (a*w)[kk].sum()/w[kk].sum()
G8 = lambda m, k: (pk(nat[k], keep)-pk(m[k], keep))/(pk(nat[k], keep)-pk(fp[k], keep))
for n in L[:9]:
    _, m = load(n); print(' ', n.split('@')[1], round(G(m, 'raw_logit_mse'), 3), round(G(m, 'forward_kl'), 3), '|', round(G8(m, 'raw_logit_mse'), 3), round(G8(m, 'forward_kl'), 3), 'CANDIDATE' if min(G(m, 'raw_logit_mse'), G(m, 'forward_kl')) >= .9 else '')
res = {k: [] for k in ('raw_logit_mse', 'forward_kl')}
for k in res:
    bn, bf = boot(nat[k]), boot(fp[k]); gs = (bn-boot(st[k]))/(bn-bf)
    for i, n in enumerate(L[9:]):
        _, m = load(n); g = (bn-boot(m[k]))/(bn-bf); d = gs-g
        res[k].append(dict(layer=i, loss=float(G(st, k)-G(m, k)), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), p=float(min(1, 2*min((d <= 0).mean(), (d >= 0).mean())+1/20000))))
    o = sorted(range(32), key=lambda i: res[k][i]['p']); prev = 1.0
    for r in range(31, -1, -1):
        prev = min(prev, res[k][o[r]]['p']*32/(r+1)); res[k][o[r]]['q'] = prev
print('layers that matter (loss >= 0.10 on both, q < .05 on both):', [i for i in range(32) if all(res[k][i]['loss'] >= .1 and res[k][i]['q'] < .05 for k in res)])
for k in res:
    print(k, 'q<.05:', [(r['layer'], round(r['loss'], 3)) for r in res[k] if r['q'] < .05])
    print('  biggest loss', sorted(((round(r['loss'], 3), r['layer'], round(r['lo'], 3), round(r['hi'], 3), round(r['q'], 3)) for r in res[k]), reverse=True)[:5])
json.dump(res, open('runs/e14/layers.json', 'w'))
