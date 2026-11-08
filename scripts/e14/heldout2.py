"""E14C second held-out sample: each candidate against all-except-MLP, by the E14V test. usage: heldout2.py. Note: docs/pilots/E14C-combination-factorial.md"""
import json, numpy as np
from pathlib import Path
run = Path('runs/e14/heldout2'); safe = lambda n: n.replace(':', '_').replace('@', '_at_')
def load(s):
    R = [json.loads(l) for l in open(run/f'{safe(s)}-cases.jsonl')]
    return np.array([r['metrics']['position_count'] for r in R], float), {k: np.array([r['metrics']['four_loss_means'][k] for r in R]) for k in ('raw_logit_mse', 'forward_kl')}, R
C = ['on:add1+add2+norm2+qk', 'on:add1+add2+o+qk', 'on:add1+add2+norm1+qk', 'on:add1+add2+k+qk']; S = ['native', 'fp32', 'off:mlp'] + C
D = {s: load(s) for s in S}; w = D['native'][0]
rng = np.random.default_rng(15); B = 100000
c = rng.multinomial(len(w), np.full(len(w), 1/len(w)), size=B).astype(np.float32)*w.astype(np.float32); tot = c.sum(1)
boot = lambda a: (c @ a)/tot; pt = lambda a: (a*w).sum()/w.sum()
G = {}; print('positions', int(w.sum()), 'long', int((w >= 512).sum()))
for k in ('raw_logit_mse', 'forward_kl'):
    n, f = D['native'][1][k], D['fp32'][1][k]; gap = (n-f)*w; ci = np.percentile(boot(n)-boot(f), [2.5, 97.5])
    print(f'{k}: native {pt(n):.5g} fp32 {pt(f):.5g} gap CI [{ci[0]:.4g},{ci[1]:.4g}] largest response share {gap.max()/gap.sum():.2f}')
    bn, bf = boot(n), boot(f); G[k] = {}
    for s in S[2:]:
        g = (bn-boot(D[s][1][k]))/(bn-bf); G[k][s] = (float((pt(n)-pt(D[s][1][k]))/(pt(n)-pt(f))), g)
        print(f'  {s:26s} {pt(D[s][1][k]):.5g} G {G[k][s][0]:.3f} [{np.percentile(g,2.5):.3f},{np.percentile(g,97.5):.3f}]')
ro = {s: json.load(open(run/f'{safe(s)}.json')) for s in S}
print({s: (ro[s].get('bounded_sequence_equal_count'), ro[s]['top5_ordered_equal_count'], ro[s].get('top5_ordered_equal_rounded')) for s in S})
for s in C:
    lows = [float(np.percentile(G[k][s][1]-G[k]['off:mlp'][1], 2.5)) for k in G]; highs = [float(np.percentile(G[k][s][1]-G[k]['off:mlp'][1], 97.5)) for k in G]
    gs = [G[k][s][0] for k in G]; dr = ro[s]['bounded_sequence_equal_count']-ro['off:mlp']['bounded_sequence_equal_count']
    ok = min(gs) >= .9 and min(lows) >= -.10 and dr >= -4
    print(f'{s}: G {gs[0]:.3f},{gs[1]:.3f}; diff from all-except-MLP MSE [{lows[0]:.3f},{highs[0]:.3f}] KL [{lows[1]:.3f},{highs[1]:.3f}]; rollouts {dr:+d}; EQUAL-FIDELITY {"HOLDS" if ok else "NOT MET"}; better on both: {min(lows) > 0}')
