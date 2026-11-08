"""The E14 executor must equal transformers bit for bit with all sites at BF16, and equal a whole-model FP32 forward with
all sites at FP32. A flipped softmax rounds to the same BF16 values, so it must change nothing either."""
import importlib.util, pathlib, torch
from transformers import Jais2Config, Jais2ForCausalLM

spec = importlib.util.spec_from_file_location('sitecast', pathlib.Path(__file__).parents[1] / 'scripts/e14/sitecast.py')
sc = importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)


def tiny():
    torch.manual_seed(0)
    cfg = Jais2Config(vocab_size=97, hidden_size=48, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=4, head_dim=12, attention_bias=True, mlp_bias=True, hidden_act='relu2',
                      tie_word_embeddings=False, max_position_embeddings=64, attn_implementation='eager')
    m = Jais2ForCausalLM(cfg).eval()
    return m


IDS = torch.tensor([[3, 14, 15, 9, 26, 5, 35, 8, 9, 79, 32]])


def run(m):
    with torch.no_grad():
        return m(input_ids=IDS, use_cache=False).logits


def test_all_bf16_matches_transformers():
    a = tiny().to(torch.bfloat16); ref = run(a)
    c = sc.SiteCast(tiny().to(torch.bfloat16))
    out = run(c.model)
    assert out.dtype == torch.bfloat16 and torch.equal(out, ref)


def test_all_fp32_matches_whole_model_fp32():
    ref = run(tiny().float())
    c = sc.SiteCast(tiny().to(torch.bfloat16)).set_plan(sc.Plan(sc.S))
    out = run(c.model)
    # BF16 stored weights: compare against a model cast BF16 -> FP32, the paper's lossless upcast.
    ref = run(tiny().to(torch.bfloat16).float())
    assert out.dtype == torch.float32 and torch.equal(out, ref)


def test_flip_changes_only_flipped_site_and_softmax_is_a_control():
    c = sc.SiteCast(tiny().to(torch.bfloat16)); ref = run(c.model)
    c.set_plan(sc.Plan(sc.B, {(i, 'softmax') for i in range(3)}))
    assert torch.equal(run(c.model), ref)
    c.set_plan(sc.Plan(sc.B, {(1, 'qk')}))
    assert not torch.equal(run(c.model), ref)
    c.set_plan(sc.Plan())
    assert torch.equal(run(c.model), ref)


def test_every_site_runs_in_both_directions():
    c = sc.SiteCast(tiny().to(torch.bfloat16))
    for base in (sc.B, sc.S):
        for op in sc.LAYER_OPS:
            c.set_plan(sc.Plan(base, {(0, op)})); assert torch.isfinite(run(c.model).float()).all(), op
        for op in sc.MODEL_OPS:
            c.set_plan(sc.Plan(base, {(None, op)})); assert torch.isfinite(run(c.model).float()).all(), op


def test_paper_module_upcast_equivalents():
    """A paper-style upcast of a whole module (hooks, FP32 inside, BF16 out) equals flipping that module's sites."""
    def to32(a): return a.float() if torch.is_tensor(a) and a.is_floating_point() else a
    def to16(o):
        if torch.is_tensor(o): return o.to(torch.bfloat16) if o.dtype == torch.float32 else o
        return tuple(to16(v) for v in o) if isinstance(o, tuple) else o
    def upcast(mod):
        mod.float()
        mod.register_forward_pre_hook(lambda m, a, k: (tuple(to32(v) if not isinstance(v, tuple) else tuple(map(to32, v)) for v in a),
                                                       {n: (tuple(map(to32, v)) if isinstance(v, tuple) else to32(v)) for n, v in k.items()}), with_kwargs=True)
        mod.register_forward_hook(lambda m, a, o: to16(o))
    cases = {'attn': lambda n: n.endswith('.self_attn'), 'mlp': lambda n: n.endswith('.mlp')}
    ops = {'attn': sc.OP_GROUPS['attn'], 'mlp': sc.OP_GROUPS['mlp']}
    for name, pick in cases.items():
        m = tiny().to(torch.bfloat16)
        for n, mod in m.named_modules():
            if pick(n): upcast(mod)
        ref = run(m)
        c = sc.SiteCast(tiny().to(torch.bfloat16)).set_plan(sc.Plan(sc.B, {(i, o) for i in range(3) for o in ops[name]}))
        assert torch.equal(run(c.model), ref), name


def test_except_mlp_equals_paper_setting():
    m = tiny().to(torch.bfloat16); m.float()
    for n, mod in m.named_modules():
        if n.endswith('.mlp'):
            mod.to(torch.bfloat16)
            mod.register_forward_pre_hook(lambda mm, a: tuple(x.to(torch.bfloat16) for x in a))
            mod.register_forward_hook(lambda mm, a, o: o.float())
    ref = run(m)
    c = sc.SiteCast(tiny().to(torch.bfloat16)).set_plan(sc.Plan(sc.S, {(i, o) for i in range(3) for o in sc.OP_GROUPS['mlp']}))
    assert torch.equal(run(c.model), ref)


def _paper_hooks(m, names):
    """The paper's jais_selective.py upcast, unchanged in logic: FP32 inside the module, BF16 on the way out."""
    def to32(a):
        if torch.is_tensor(a) and a.is_floating_point(): return a.float()
        return tuple(to32(v) for v in a) if isinstance(a, tuple) else a
    def to16(o):
        if torch.is_tensor(o) and o.dtype == torch.float32: return o.to(torch.bfloat16)
        return tuple(to16(v) for v in o) if isinstance(o, tuple) else o
    for n in names:
        mod = m.get_submodule(n); mod.float()
        keep = n == 'lm_head'
        mod.register_forward_pre_hook(lambda mm, a, k: (to32(a), {kk: to32(v) for kk, v in k.items()}), with_kwargs=True)
        if not keep: mod.register_forward_hook(lambda mm, a, o: to16(o))
    return m


def _check(names, plan):
    ref = run(_paper_hooks(tiny().to(torch.bfloat16), names))
    out = run(sc.SiteCast(tiny().to(torch.bfloat16)).set_plan(plan).model)
    assert torch.equal(out, ref)


NORMS = [f'model.layers.{i}.{n}' for i in range(3) for n in ('input_layernorm', 'post_attention_layernorm')] + ['model.norm']
ATTN = [f'model.layers.{i}.self_attn' for i in range(3)]
BLOCK_OPS = sc.OP_GROUPS['block']


def test_paper_blocks_round_on_exit():
    _check(['model.layers.0', 'model.layers.1'], sc.Plan(sc.B, {(i, o) for i in (0, 1) for o in BLOCK_OPS}, round_blocks={0, 1}))


def test_paper_blocks_without_rounding_differ():
    a = run(_paper_hooks(tiny().to(torch.bfloat16), ['model.layers.0', 'model.layers.1']))
    b = run(sc.SiteCast(tiny().to(torch.bfloat16)).set_plan(sc.Plan(sc.B, {(i, o) for i in (0, 1) for o in BLOCK_OPS})).model)
    assert not torch.equal(a, b)


def test_paper_norm_attn_round_between_modules():
    fl = {(i, o) for i in range(3) for o in sc.OP_GROUPS['norm'] + sc.OP_GROUPS['attn']} | {(None, 'final_norm')}
    _check(NORMS + ATTN, sc.Plan(sc.B, fl, round_modules=range(3)))
    _check(NORMS + ATTN + ['lm_head'], sc.Plan(sc.B, fl | {(None, 'head')}, round_modules=range(3)))


def test_paper_norm_attn_last_block():
    names = [n for n in NORMS + ATTN if not n.startswith('model.layers.2.')] + ['model.layers.2']
    fl = {(i, o) for i in (0, 1) for o in sc.OP_GROUPS['norm'] + sc.OP_GROUPS['attn']} | {(2, o) for o in BLOCK_OPS} | {(None, 'final_norm')}
    _check(names, sc.Plan(sc.B, fl, round_modules={0, 1}, round_blocks={2}))
