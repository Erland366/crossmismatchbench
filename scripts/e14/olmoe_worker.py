"""E14O worker: one model, one GPU, settings from a list; metrics equal to the paper's compare.py (gate_o.py), with sums on the GPU. Forward only.
usage: olmoe_worker.py RUN_DIR LIST_FILE [--until FILE]. Note: docs/pilots/E14O-olmoe-ablation.md"""
import hashlib, json, os, socket, sys, time, traceback, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, os.environ['E14_RESTORE'] + '/deadline_runs')
import olmoe_cast as oc, olmoe_grid as grid
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
run_dir, list_file = Path(sys.argv[1]), Path(sys.argv[2]); run_dir.mkdir(parents=True, exist_ok=True)
until = Path(sys.argv[sys.argv.index('--until') + 1]) if '--until' in sys.argv else None
torch.set_num_threads(1)
W = Path(os.environ['E14_RESTORE']) / 'deadline_runs/olmoe'
man = json.load(open(W/'workload/manifest.json')); toks = json.load(open(W/'workload/token-ids.json'))
names = sorted(set(man['selection']['development']))
model = AutoModelForCausalLM.from_pretrained('allenai/OLMoE-1B-7B-0924', revision='6d84c48581ece794365f2b8e9cfb043c68ade9c5', dtype=torch.bfloat16,
                                             attn_implementation='eager', local_files_only=True).to('cuda:0')
model.eval(); [p.requires_grad_(False) for p in model.parameters()]
cast = oc.OlmoeCast(model)
safe = lambda n: n.replace(':', '_').replace('@', '_at_').replace('|', '--')
failed = 0
_ref_top = {}


def case_stats(n, r, t, topk_experts=8):
    """The paper's compare.case_stats with its double-precision sums on the GPU and its top-k and argmax on the CPU, as GPU top-k breaks ties
    differently. Reference top-k is cached between settings. This takes 1/20 of the CPU; gate_o.py checks it against the paper's per-case numbers."""
    zr, zt = r['logits'], t['logits']
    assert zr.shape == zt.shape and torch.equal(r['response'], t['response'])
    m, V = zr.shape
    if n not in _ref_top:
        fr = zr.float(); er = torch.topk(r['router_logits'].float(), topk_experts, dim=-1).indices
        _ref_top[n] = (fr.argmax(-1), torch.topk(fr, 5, dim=-1).indices, er)
    r1, ir, er = _ref_top[n]
    ft = zt.float(); it = torch.topk(ft, 5, dim=-1).indices
    s = {'positions': m, 'vocab': V, 'nonfinite_target': int((~torch.isfinite(ft)).sum())}
    s['equal_bits'] = int((zr.view(torch.int16) == zt.view(torch.int16)).sum()) if zr.dtype == zt.dtype == torch.bfloat16 else None
    s['top1'] = int((r1 == ft.argmax(-1)).sum()); s['ord5'] = int((ir == it).all(-1).sum()); s['set5'] = int((ir.sort(-1).values == it.sort(-1).values).all(-1).sum())
    et = torch.topk(t['router_logits'].float(), topk_experts, dim=-1).indices
    same = (er.sort(-1).values == et.sort(-1).values).all(-1)
    s.update(router_slots=int(same.numel()), router_set_equal=int(same.sum()), router_ord_equal=int((er == et).all(-1).sum()), router_positions_all_layers_equal=int(same.all(0).sum()),
             router_set_equal_by_layer=same.sum(1).tolist(), router_ord_equal_by_layer=(er == et).all(-1).sum(1).tolist(), router_top1_equal_by_layer=(er[..., 0] == et[..., 0]).sum(1).tolist(),
             router_logit_sq_err=float(((r['router_logits'].double() - t['router_logits'].double()) ** 2).sum()), router_logit_count=int(r['router_logits'].numel()))
    # Same counts with the target rounded to BF16, since a finer target has no ties where the BF16 reference has many, so raw counts partly measure tie-breaking.
    if zt.dtype == torch.bfloat16: s.update(ord5_r=s['ord5'], set5_r=s['set5'], top1_r=s['top1'], router_set_equal_r=s['router_set_equal'], router_positions_all_layers_equal_r=s['router_positions_all_layers_equal'])
    else:
        fr_ = zt.to(torch.bfloat16).float(); itr = torch.topk(fr_, 5, dim=-1).indices
        etr = torch.topk(t['router_logits'].to(torch.bfloat16).float(), topk_experts, dim=-1).indices; sr = (er.sort(-1).values == etr.sort(-1).values).all(-1)
        s.update(ord5_r=int((ir == itr).all(-1).sum()), set5_r=int((ir.sort(-1).values == itr.sort(-1).values).all(-1).sum()), top1_r=int((r1 == fr_.argmax(-1)).sum()),
                 router_set_equal_r=int(sr.sum()), router_positions_all_layers_equal_r=int(sr.all(0).sum()))
    a, b = zr.to('cuda:0').double(), t['logits_gpu'].double()
    s['sq_err'] = float(((b - a) ** 2).sum())
    lr, lt = torch.log_softmax(a, -1), torch.log_softmax(b, -1); pr, pt = lr.exp(), lt.exp()
    s['prob_sq_err'] = float(((pt - pr) ** 2).sum()); s['kl'] = float((pr * (lr - lt)).sum())
    return s


def evaluate(name):
    cast.set_plan(grid.plan_of(name)); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    per, digest, tf = {}, hashlib.sha256(), 0.0
    for n in names:
        ref = load_file(str(W/'nv-bf16/fwd'/(n.replace('/', '__') + '.safetensors')))
        resp = ref['response'].tolist(); ids = torch.tensor([toks[n] + resp[:-1]], device='cuda:0'); m = len(resp)
        cast.router_logits.clear(); torch.cuda.synchronize(); t = time.perf_counter()
        with torch.no_grad(): o = model(input_ids=ids, use_cache=False)
        torch.cuda.synchronize(); tf += time.perf_counter() - t
        gpu = o.logits[0, -m:].detach()
        tgt = {'logits': gpu.cpu(), 'logits_gpu': gpu, 'response': ref['response'],
               'router_logits': torch.stack([r.view(-1, r.shape[-1])[-m:] for r in cast.router_logits]).cpu()}
        digest.update(tgt['logits'].float().numpy().tobytes())
        per[n] = case_stats(n, ref, tgt)
    return per, tf, digest.hexdigest()


def take(name):
    global failed
    s = safe(name); out, claim = run_dir/f'{s}.json', run_dir/f'{s}.claim'
    if out.exists(): return False
    try: os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError: return False
    t0 = time.time(); print('START', name, flush=True)
    try:
        per, tf, h = evaluate(name)
        res = {'setting': name, 'per_case': per, 'forward_seconds': tf, 'logit_sha256': h, 'peak_alloc_gb': torch.cuda.max_memory_allocated()/1e9,
               'host': socket.gethostname(), 'wall_seconds': time.time()-t0}
        tmp = run_dir/f'.{s}.tmp'; json.dump(res, open(tmp, 'w')); os.replace(tmp, out)
        P = sum(c['positions'] for c in per.values()); V = next(iter(per.values()))['vocab']
        print(f"DONE {name} mse={sum(c['sq_err'] for c in per.values())/(P*V):.6f} kl={sum(c['kl'] for c in per.values())/P:.3e} ord5={sum(c['ord5'] for c in per.values())} router={sum(c['router_set_equal'] for c in per.values())/sum(c['router_slots'] for c in per.values()):.4f} fwd={tf:.0f}s wall={res['wall_seconds']:.0f}s", flush=True)
    except Exception:
        failed += 1; (run_dir/f'{s}.error').write_text(traceback.format_exc()); print('ERROR', name, traceback.format_exc(), flush=True); torch.cuda.empty_cache()
    return True


while True:
    if until is None and (not list_file.exists() or not list_file.read_text().strip()): sys.exit(f'empty or missing list {list_file}')
    worked = any([take(n.strip()) for n in open(list_file) if n.strip()]) if list_file.exists() else False
    if until is None: break
    if until.exists() and not worked: break
    if not worked: time.sleep(20)
sys.exit(3 if failed else 0)
