"""E14 worker: one model on one GPU, taking settings from a stage list until none are left.
Note: docs/pilots/E14-selective-fp32-ablation.md. Prediction and decision rule are in the note.
usage: worker.py RUN_DIR LIST_FILE [--rollouts] [--until FILE]
With --until the worker keeps rereading LIST_FILE, which another process extends, until FILE exists.
A claim is an exclusive <setting>.claim file; a result is <setting>.json, written last and atomically. An error in one setting
is written to <setting>.error and the worker moves on; the worker itself exits nonzero at the end if any setting failed."""
import json, os, sys, time, hashlib, traceback, socket, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import sitecast as sc, grid
from amd_nvidia_mismatch import capped_head as c, paper_precision as precision
from transformers import AutoModelForCausalLM

run_dir, list_file = Path(sys.argv[1]), Path(sys.argv[2]); rollouts = '--rollouts' in sys.argv
until = Path(sys.argv[sys.argv.index('--until') + 1]) if '--until' in sys.argv else None
run_dir.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
ref = torch.load(os.environ['E14_REF'], weights_only=False)
model = AutoModelForCausalLM.from_pretrained(ref['model'], revision=ref['revision'], dtype=torch.bfloat16,
                                             attn_implementation='eager', local_files_only=True).to('cuda:0')
model.eval(); [p.requires_grad_(False) for p in model.parameters()]
cast = sc.SiteCast(model)


def safe(name): return name.replace(':', '_').replace('@', '_at_').replace('|', '--')


def evaluate(name):
    plan = grid.plan_of(name)
    cast.set_plan(plan); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    times = []

    def forward(prefix, timing=False):
        ids = torch.tensor([prefix], device='cuda:0'); torch.cuda.synchronize(); t = time.perf_counter()
        with torch.no_grad(): v = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        torch.cuda.synchronize()
        if timing: times.append(time.perf_counter() - t)
        return v.detach().cpu().reshape(-1)
    for _ in range(5): forward(ref['cases'][0]['prefixes'][0])
    rows, ro, rounded_equal, total, rounded_top5 = [], [], 0, 0, 0
    digest = hashlib.sha256()
    t_metric = 0.0
    for k, case in enumerate(ref['cases']):
        vals = torch.stack([forward(p, timing=True) for p in case['prefixes']])
        t = time.perf_counter()
        digest.update(vals.float().numpy().tobytes())  # BF16 to FP32 is lossless, so formats compare by value
        rows.append(precision.case_metrics(vals, case['logits']))
        if vals.dtype != torch.bfloat16:  # top-5 with the target rounded, as a finer target has no ties where the reference has many
            rt = vals.to(torch.bfloat16).float().topk(5, dim=-1).indices; rf = case['logits'].float().topk(5, dim=-1).indices
            rounded_top5 += int((rt == rf).all(-1).sum())
        else: rounded_top5 += rows[-1]['top5_ordered_equal_count']
        rounded_equal += int((vals.to(torch.bfloat16) == case['logits']).sum()); total += vals.numel()
        t_metric += time.perf_counter() - t
        if rollouts:
            toks = c.greedy(forward, case['prompt_ids'], ref['eos'])
            ro.append(c.compare_tokens(toks, case['response_tokens'], ref['eos']))
    res = precision.aggregate(rows, ref['scales'])
    res.update(setting=name, base=str(plan.base), flipped_sites=len(plan.flipped), nonfinite=0, forward_seconds=sum(times), metric_seconds=t_metric,
               rounded_bf16_equal_count=rounded_equal, top5_ordered_equal_rounded=rounded_top5, rounded_bf16_equal_fraction=rounded_equal/total, element_count=total,
               peak_alloc_gb=torch.cuda.max_memory_allocated()/1e9, host=socket.gethostname(), gpu=os.environ.get('HIP_VISIBLE_DEVICES'),
               logit_sha256=digest.hexdigest())
    if rollouts:
        res['bounded_sequence_equal_count'] = sum(r['bounded_sequence_equal'] for r in ro); res['rollout_cases'] = len(ro)
        res['trajectory_token_equal_fraction'] = sum(r['trajectory_token_equal_count'] for r in ro)/sum(r['trajectory_position_count'] for r in ro)
    return res, rows, ro


failed = 0


def take(name):
    """Run one setting if nobody has; return whether it was ours."""
    global failed
    s = safe(name); out, claim = run_dir/f'{s}.json', run_dir/f'{s}.claim'
    if out.exists(): return False
    try: os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError: return False
    t0 = time.time(); print(f'START {name} gpu={os.environ.get("HIP_VISIBLE_DEVICES")}', flush=True)
    try:
        res, rows, ro = evaluate(name)
        res['wall_seconds'] = time.time() - t0
        with open(run_dir/f'{s}-cases.jsonl', 'w') as f:
            for i, (case, r) in enumerate(zip(ref['cases'], rows)):
                f.write(json.dumps({'name': case['name'], 'metrics': r, 'rollout': ro[i] if ro else None}, default=str) + '\n')
        tmp = run_dir/f'.{s}.tmp'; json.dump(res, open(tmp, 'w'), indent=1, default=str); os.replace(tmp, out)
        print(f"DONE {name} mse={res['raw_logit_mse']:.5f} kl={res['forward_kl']:.6f} top5={res['top5_ordered_equal_count']} roll={res.get('bounded_sequence_equal_count')} fwd={res['forward_seconds']:.0f}s metric={res['metric_seconds']:.0f}s wall={res['wall_seconds']:.0f}s", flush=True)
    except Exception:
        failed += 1
        (run_dir/f'{s}.error').write_text(traceback.format_exc()); print(f'ERROR {name}\n{traceback.format_exc()}', flush=True)
        torch.cuda.empty_cache()
    return True


while True:
    # Only a --until list may be absent or empty for now, since its driver extends it. Otherwise a missing list would pass silently.
    if until is None and (not list_file.exists() or not list_file.read_text().strip()): sys.exit(f'empty or missing list {list_file}')
    names = [l.strip() for l in open(list_file) if l.strip()] if list_file.exists() else []
    worked = any([take(n) for n in names])
    if until is None: break
    if until.exists() and not worked: break
    if not worked: time.sleep(20)
sys.exit(3 if failed else 0)
