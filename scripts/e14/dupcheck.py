"""Cross-host check: every recomputed setting must hash equal to its original, whatever the two hosts. usage: dupcheck.py"""
import json, glob
from pathlib import Path
ok = {}
for f in glob.glob('runs/e14/dupcheck/*/*/*.json'):
    x = json.load(open(f)); m = 'olmoe' if '/olmoe/' in f else 'jais'
    o = json.load(open(Path('runs/e14/main' if m == 'jais' else 'runs/e14/olmoe')/Path(f).name))
    same = x['logit_sha256'] == o['logit_sha256']; pair = tuple(sorted((x['host'], o['host'])))
    ok.setdefault(pair, []).append(same); print(m, x['setting'], o['host'], '->', x['host'], 'EQUAL' if same else 'DIFFERENT')
print({k: (sum(v), len(v)) for k, v in ok.items()})
