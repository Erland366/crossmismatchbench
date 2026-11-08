"""E14 stage G, the registered greedy follow-up. Each round adds to the list every candidate that extends the current set by one
operator type, waits for the results, and keeps the best mean gain over MSE and KL. Stops when any set in the round has gain >= 90%
on both, or after 6 rounds. Candidates also include pairs that are no-ops alone (log, 2026-11-06 22:05). Results from earlier stages
count, so nothing is computed twice. A candidate with an error, or a claim older than CLAIM_LIMIT with no result, is dropped.
usage: greedy.py RUN_DIR LIST_FILE DONE_FILE LOG_JSON"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import grid
CLAIM_LIMIT = 3*3600
run, lst, done, log = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
safe = lambda n: n.replace(':', '_').replace('@', '_at_').replace('|', '--')
def result(n):
    f = run/f'{safe(n)}.json'
    return json.load(open(f)) if f.exists() else None
def dead(n):
    if (run/f'{safe(n)}.error').exists(): return True
    c = run/f'{safe(n)}.claim'
    return c.exists() and time.time() - c.stat().st_mtime > CLAIM_LIMIT
while not (result('native') and result('fp32')): time.sleep(30)
nat, fp = result('native'), result('fp32')
def gains(r): return tuple((nat[k]-r[k])/(nat[k]-fp[k]) for k in ('raw_logit_mse', 'forward_kl'))
PAIRS = {'residual': ('add1', 'add2'), 'rope+rope_table': ('rope', 'rope_table'), 'softmax+av': ('softmax', 'av')}
cands = list(grid.SINGLE_OPS) + list(PAIRS)
atoms = lambda c: PAIRS.get(c, (c,))
current, rounds = [], []
for rnd in range(6):
    have = {a for c in current for a in atoms(c)}
    names = {}
    for o in cands:
        if set(atoms(o)) <= have: continue
        members = sorted(have | set(atoms(o)))
        names[o] = 'on:' + '+'.join(members)
    if not names: break
    with open(lst, 'a') as f:
        for n in names.values(): f.write(n + '\n')
    while True:
        waiting = [n for n in names.values() if not result(n) and not dead(n)]
        if not waiting: break
        time.sleep(30)
    scored = {o: gains(result(n)) for o, n in names.items() if result(n)}
    dropped = [n for n in names.values() if not result(n)]
    if dropped: print('DROPPED', dropped, flush=True)
    if not scored:
        rounds.append({'round': rnd, 'error': 'no candidate finished', 'dropped': dropped}); json.dump(rounds, open(log, 'w'), indent=1); break
    meeting = {o: g for o, g in scored.items() if min(g) >= .9}
    pool = meeting or scored
    best = max(pool, key=lambda o: sum(pool[o])/2)
    current.append(best)
    rounds.append({'round': rnd, 'added': best, 'set': names[best], 'gain_mse': scored[best][0], 'gain_kl': scored[best][1],
                   'all': {o: list(v) for o, v in scored.items()}, 'dropped': dropped})
    print(rounds[-1]['set'], scored[best], flush=True)
    json.dump(rounds, open(log, 'w'), indent=1)
    if meeting: break
final = [r['set'] for r in rounds if 'set' in r]
done.write_text((final[-1] if final else '') + '\n')
