"""Exploratory, not registered: the two disjoint held-out samples pooled, 800 responses. No set here was chosen on either sample's rule: the factorial's picks came from development responses. Note: E14C log."""
import json, numpy as np
from pathlib import Path
safe = lambda n: n.replace(':', '_').replace('@', '_at_')
def load(s):
    W, M, K, roll = [], [], [], []
    for d in ('heldout', 'heldout2'):
        for l in open(f'runs/e14/{d}/{safe(s)}-cases.jsonl'):
            r = json.loads(l); W.append(r['metrics']['position_count']); M.append(r['metrics']['four_loss_means']['raw_logit_mse']); K.append(r['metrics']['four_loss_means']['forward_kl'])
            if r.get('rollout'): roll.append(r['rollout']['bounded_sequence_equal'])
    return np.array(W, float), np.array(M), np.array(K), roll
S = ['native', 'fp32', 'off:mlp', 'on:add1+add2+o+qk', 'on:add1+add2+norm2+qk', 'on:add1+add2+norm1+qk']
D = {s: load(s) for s in S}; w = D['native'][0]
c = np.random.default_rng(16).multinomial(len(w), np.full(len(w), 1/len(w)), size=100000).astype(np.float32)*w.astype(np.float32); tot = c.sum(1)
boot = lambda a: (c @ a)/tot; pt = lambda a: (a*w).sum()/w.sum()
print('responses', len(w), 'positions', int(w.sum()), 'long', int((w >= 512).sum()))
G = {}
for name, i in (('MSE', 1), ('KL', 2)):
    n, f = D['native'][i], D['fp32'][i]; bn, bf = boot(n), boot(f); G[name] = {}
    print(name, 'native', round(pt(n), 6), 'fp32', round(pt(f), 6), 'largest share', round(((n-f)*w).max()/((n-f)*w).sum(), 3))
    for s in S[2:]:
        g = (bn-boot(D[s][i]))/(bn-bf); G[name][s] = g; print(f'  {s:26s} G {(pt(n)-pt(D[s][i]))/(pt(n)-pt(f)):.3f} [{np.percentile(g,2.5):.3f},{np.percentile(g,97.5):.3f}]')
    for s in S[3:]:
        d = G[name][s]-G[name]['off:mlp']; print(f'  {s:26s} minus all-except-MLP [{np.percentile(d,2.5):.3f},{np.percentile(d,97.5):.3f}]')
print({s: sum(D[s][3]) for s in ('native', 'off:mlp', 'on:add1+add2+o+qk')}, 'of', len(D['native'][3]))
