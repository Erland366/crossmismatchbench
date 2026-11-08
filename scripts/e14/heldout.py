"""E14V: gains and paired comparisons on the held-out responses, against the registered rule. Note: docs/pilots/E14V-heldout-check.md"""
import json, numpy as np
from pathlib import Path
run = Path('runs/e14/heldout'); safe = lambda n: n.replace(':', '_').replace('@', '_at_')
def load(s):
    R = [json.loads(l) for l in open(run/f'{safe(s)}-cases.jsonl')]
    w = np.array([r['metrics']['position_count'] for r in R], float)
    return w, {k: np.array([r['metrics']['four_loss_means'][k] for r in R]) for k in ('raw_logit_mse', 'forward_kl')}, R
S = ['native', 'fp32', 'off:mlp', 'on:add1+add2+o+qk', 'on:add1+add2+qk', 'on:add1+add2+norm1+qk', 'on:add1+add2+norm2+qk']
D = {s: load(s) for s in S}; w = D['native'][0]
rng = np.random.default_rng(14); B = 100000
c = rng.multinomial(len(w), np.full(len(w), 1/len(w)), size=B).astype(np.float32)*w.astype(np.float32); tot = c.sum(1)
boot = lambda a: (c @ a)/tot; pt = lambda a, keep=None: (a*w)[keep].sum()/w[keep].sum() if keep is not None else (a*w).sum()/w.sum()
out = {}
print('positions', int(w.sum()), 'responses>=512', int((w >= 512).sum()))
for k in ('raw_logit_mse', 'forward_kl'):
    n, f = D['native'][1][k], D['fp32'][1][k]; gap = (n-f)*w
    ci = np.percentile(boot(n)-boot(f), [2.5, 97.5])
    top = np.argsort(-np.abs(gap))[:5]
    print(f'{k}: native {pt(n):.5g} fp32 {pt(f):.5g} gap CI [{ci[0]:.4g}, {ci[1]:.4g}]; largest response share {gap.max()/gap.sum():.2f}; top5 by |contribution| {[(int(i), int(w[i]), round(gap[i]/gap.sum(),2)) for i in top]}')
    bn, bf = boot(n), boot(f); out[k] = {}
    for s in S[2:]:
        g = (bn-boot(D[s][1][k]))/(bn-bf); out[k][s] = g
        print(f'  {s:28s} value {pt(D[s][1][k]):.5g}  G {(pt(n)-pt(D[s][1][k]))/(pt(n)-pt(f)):.3f} [{np.percentile(g,2.5):.3f}, {np.percentile(g,97.5):.3f}]')
    d = out[k]['on:add1+add2+o+qk']-out[k]['off:mlp']; print(f'  set - all-except-MLP G: {np.mean(d):.3f} [{np.percentile(d,2.5):.3f}, {np.percentile(d,97.5):.3f}]')
    d = out[k]['on:add1+add2+o+qk']-out[k]['on:add1+add2+qk']; print(f'  set - no third op G: [{np.percentile(d,2.5):.3f}, {np.percentile(d,97.5):.3f}]')
    d = out[k]['on:add1+add2+norm2+qk']-out[k]['on:add1+add2+o+qk']; print(f'  norm2 variant - set G: [{np.percentile(d,2.5):.3f}, {np.percentile(d,97.5):.3f}]')
    d = out[k]['on:add1+add2+norm2+qk']-out[k]['off:mlp']; print(f'  norm2 variant - all-except-MLP G: [{np.percentile(d,2.5):.3f}, {np.percentile(d,97.5):.3f}]')
    keep = np.argsort(-np.abs(gap))[1:]; keep.sort()
    print('  without the largest-contribution response:', {s: round((pt(n,keep)-pt(D[s][1][k],keep))/(pt(n,keep)-pt(f,keep)),3) for s in S[2:]})
for s in ('native', 'off:mlp', 'on:add1+add2+o+qk'):
    r = json.load(open(run/f'{safe(s)}.json')); print(s, 'rollouts', r['bounded_sequence_equal_count'], 'of', r['rollout_cases'], 'top5', r['top5_ordered_equal_count'], 'top1', r['top1_equal_count'])
a = np.array([x['rollout']['bounded_sequence_equal'] for x in D['off:mlp'][2]]); b = np.array([x['rollout']['bounded_sequence_equal'] for x in D['on:add1+add2+o+qk'][2]])
print('rollouts: set only', int((b & ~a).sum()), 'all-except-MLP only', int((a & ~b).sum()))
for s in S: print(s, 'top5', json.load(open(run/f'{safe(s)}.json'))['top5_ordered_equal_count'])
