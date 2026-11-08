"""E14 verdicts against the registered rule, from runs/e14/table.tsv. usage: report.py"""
import csv, json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, 'scripts/e14')
import grid
T = {r['setting']: r for r in csv.DictReader(open('runs/e14/table.tsv'), delimiter='\t')}
f = lambda s, k: float(T[s][k])
def row(s):
    return f"{s}: G_mse {f(s,'G_mse'):.3f} [{f(s,'lo_mse'):.3f},{f(s,'hi_mse'):.3f}] q={T[s]['q_mse']}  G_kl {f(s,'G_kl'):.3f} [{f(s,'lo_kl'):.3f},{f(s,'hi_kl'):.3f}] q={T[s]['q_kl']}  top5 {T[s]['top5']} roll {T[s]['rollouts'] or '-'}"
print('--- prediction 2'); [print(row(s)) for s in ('on:residual', 'off:residual')]
print('--- prediction 3'); [print(row(s)) for s in ('on:softmax', 'on:rope_table', 'on:head')]
print('--- essential (off: loss >= 25% both, q<.05 both)')
for s in grid.stage('C'):
    if 1-f(s,'G_mse') >= .25 and 1-f(s,'G_kl') >= .25:
        print(('ESSENTIAL ' if float(T[s]['q_mse'])<.05 and float(T[s]['q_kl'])<.05 else 'size only ') + row(s))
print('--- sufficient (on: gain >= 25% both, q<.05 both)')
for s in grid.stage('B'):
    if f(s,'G_mse') >= .25 and f(s,'G_kl') >= .25:
        print(('SUFFICIENT ' if float(T[s]['q_mse'])<.05 and float(T[s]['q_kl'])<.05 else 'size only ') + row(s))
print('--- layers, forward'); L = [f'on:block@{i}' for i in range(32)]
gk = np.array([f(s,'G_kl') for s in L]); gm = np.array([f(s,'G_mse') for s in L]); d = np.arange(32)
print('G_kl', np.round(gk,2).tolist()); print('G_mse', np.round(gm,2).tolist())
print('corr depth G_kl %.3f G_mse %.3f; KL worse than native: first 16 layers %d, last 16 %d; q<.05 kl %d mse %d' % (np.corrcoef(d,gk)[0,1], np.corrcoef(d,gm)[0,1], (gk[:16]<0).sum(), (gk[16:]<0).sum(), sum(float(T[s]['q_kl'])<.05 for s in L), sum(float(T[s]['q_mse'])<.05 for s in L)))
print('layers, reverse: min G_mse %.3f G_kl %.3f; max %.3f %.3f' % (min(f(f'off:block@{i}','G_mse') for i in range(32)), min(f(f'off:block@{i}','G_kl') for i in range(32)), max(f(f'off:block@{i}','G_mse') for i in range(32)), max(f(f'off:block@{i}','G_kl') for i in range(32))))
print('depth slices:'); [print(' ', row(s)) for s in grid.stage('D')[64:]]
print('--- sites'); F = [s for s in (l.strip() for l in open('runs/e14/lists/F.full.txt')) if s in T]
print('sites run', len(F)); byop = {}
for s in F: byop.setdefault(s.split(':')[1].split('@')[0], []).append(s)
big = [s for s in F if abs(f(s,'G_kl')) > .10]
sig = [s for s in big if float(T[s]['q_kl']) < .05 and f(s,'lo_kl') > 0]
print('|G_kl|>.10:', len(big), 'of', len(F), '; those positive with q_kl<.05:', len(sig), sig[:15])
print('q_kl<.05 any sign:', sum(float(T[s]['q_kl'])<.05 for s in F), ' q_mse<.05:', sum(float(T[s]['q_mse'])<.05 for s in F))
for s in sorted(F, key=lambda s: -f(s,'G_kl'))[:8]: print('  top kl ', row(s))
for s in sorted(F, key=lambda s: f(s,'G_kl'))[:4]: print('  worst kl', row(s))
print('op: n, share positive kl, share positive mse, sum G_kl scaled to 32 sites vs type effect; same for mse')
for op, ss in sorted(byop.items()):
    a = np.array([f(s,'G_kl') for s in ss]); b = np.array([f(s,'G_mse') for s in ss])
    print(f"  {op:6s} n={len(ss):2d} kl+ {np.mean(a>0):.2f} mse+ {np.mean(b>0):.2f}  sumKL32 {a.mean()*32:7.2f} type {f('on:'+op,'G_kl'):6.2f}  sumMSE32 {b.mean()*32:7.2f} type {f('on:'+op,'G_mse'):6.2f}")
print('--- greedy'); [print(' ', r['round'], r['added'], round(r['gain_mse'],3), round(r['gain_kl'],3)) for r in json.load(open('runs/e14/greedy.json'))]
