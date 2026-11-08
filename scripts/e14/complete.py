"""E14 completeness: settings in a list with no result, and why. Removes a claim only with --reclaim, and only when no worker on this
pool could still hold it (error file present, or the claim is older than LIMIT seconds). usage: complete.py RUN_DIR LIST [--reclaim] [LIMIT]"""
import sys, time
from pathlib import Path
run, lst = Path(sys.argv[1]), Path(sys.argv[2]); reclaim = '--reclaim' in sys.argv
nums = [a for a in sys.argv[3:] if a.isdigit()]; limit = int(nums[0]) if nums else 3*3600
safe = lambda n: n.replace(':', '_').replace('@', '_at_').replace('|', '--')
names = [l.strip() for l in open(lst) if l.strip()]; out = {'done': 0, 'running': 0, 'unclaimed': 0, 'stale': 0, 'error': 0}
for n in names:
    s = safe(n)
    if (run/f'{s}.json').exists(): out['done'] += 1; continue
    c, e = run/f'{s}.claim', run/f'{s}.error'
    if e.exists(): state = 'error'
    elif not c.exists(): state = 'unclaimed'
    elif time.time() - c.stat().st_mtime > limit: state = 'stale'
    else: state = 'running'
    out[state] += 1
    if state in ('error', 'stale'):
        print(state, n)
        if reclaim:
            c.unlink(missing_ok=True); e.unlink(missing_ok=True)
print(len(names), out)
