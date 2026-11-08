"""Drop from stage F's list only the operators stage K proved identical to native, bit for bit, both across all layers and at a spot-check
layer. softmax and rope_table have no spot check: a flip across all layers with identical logits is the proof. usage: prune_f.py"""
import json
from pathlib import Path
K = Path('runs/e14/controls'); safe = lambda n: n.replace(':', '_').replace('@', '_at_')
h = lambda n: json.load(open(K/f'{safe(n)}.json'))['logit_sha256']
nat = h('native'); assert nat
checks = {'softmax': ['on:softmax'], 'rope_table': ['on:rope_table'], 'add1': ['on:add1', 'on:add1@7'], 'add2': ['on:add2', 'on:add2@31'], 'act': ['on:act', 'on:act@20']}
same = {op: [h(n) == nat for n in ns] for op, ns in checks.items()}
print(same)
drop = {op for op, v in same.items() if all(v)}
assert 'softmax' in drop, 'the registered control failed: stop E14 and explain'
F = Path('runs/e14/lists/F.txt'); names = [l.strip() for l in open(F) if l.strip()]
Path('runs/e14/lists/F.full.txt').write_text('\n'.join(names) + '\n')
keep = [n for n in names if n.split(':')[1].split('@')[0] not in drop]
F.write_text('\n'.join(keep) + '\n'); print('dropped', sorted(drop), len(names), '->', len(keep))
