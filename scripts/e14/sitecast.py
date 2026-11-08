"""E14: per-site number format for Jais2, on top of an unmodified transformers model loaded in BF16.

A site with format s casts its inputs (and weights, losslessly upward) to s and computes in s; its output stays in s until
the next site casts it. So one flipped site changes only its own arithmetic, and adjacent flipped sites keep the finer
format between them, as the paper's module upcast does inside a module. With every site at the base format the forward is
bit-identical to transformers' own (tests/test_e14_sitecast.py).
Note: docs/pilots/E14-selective-fp32-ablation.md
"""
import torch
import torch.nn.functional as F
from transformers.models.jais2 import modeling_jais2 as mj

B, S = torch.bfloat16, torch.float32
LAYER_OPS = ('norm1', 'q', 'k', 'v', 'rope_table', 'rope', 'qk', 'softmax', 'av', 'o', 'add1', 'norm2', 'up', 'act', 'down', 'add2')
MODEL_OPS = ('final_norm', 'head')
OP_GROUPS = {
    'norm': ('norm1', 'norm2'), 'proj_qkv': ('q', 'k', 'v'), 'attn_matmul': ('qk', 'av'),
    'attn_core': ('rope', 'qk', 'softmax', 'av'), 'attn': ('q', 'k', 'v', 'rope', 'qk', 'softmax', 'av', 'o'),
    'mlp': ('up', 'act', 'down'), 'mlp_linear': ('up', 'down'), 'residual': ('add1', 'add2'),
    # one layer's arithmetic with the RoPE table as stored for that base, which is what the paper's module upcast does
    'block': tuple(o for o in LAYER_OPS if o != 'rope_table'),
}


class Plan:
    """base: format of every site unless flipped. flipped: set of (layer, op), layer None for model-level, in the other format."""

    def __init__(self, base=B, flipped=(), round_modules=(), round_blocks=()):
        self.base, self.other, self.flipped = base, (S if base == B else B), set(flipped)
        # Layers where a value is rounded to BF16 on leaving a module, or on leaving the block. This is what the paper's
        # hooks do when adjacent modules or blocks are upcast; without it, adjacent flipped sites carry FP32 between them.
        self.round_modules, self.round_blocks = set(round_modules), set(round_blocks)
        for layer, op in self.flipped:
            assert (op in MODEL_OPS) if layer is None else (op in LAYER_OPS), (layer, op)

    def fmt(self, layer, op):
        return self.other if (layer, op) in self.flipped else self.base


class SiteCast:
    def __init__(self, model):
        assert isinstance(model, mj.Jais2ForCausalLM), type(model)
        assert all(p.dtype == B for p in model.parameters()), 'load the model in BF16'
        self.model, self.layers, self.plan, self._w = model, model.model.layers, Plan(), {}
        self.n_layers = len(self.layers)
        rot, orig_rot = model.model.rotary_emb, model.model.rotary_emb.forward
        # Keep cos and sin in FP32, as computed; each rope site casts them to its own format, which for BF16 is what
        # transformers does at the end of this forward.
        rot.forward = lambda x, position_ids=None, **k: orig_rot(x.float(), position_ids, **k)
        model.model.embed_tokens.register_forward_hook(lambda m, a, o: o.to(self.plan.base))
        for i, layer in enumerate(self.layers):
            layer.forward = self._layer_forward(i, layer)
        model.model.norm.forward = self._final_norm(model.model.norm)
        model.lm_head.forward = self._head(model.lm_head)

    def set_plan(self, plan):
        self.plan, self._w = plan, {}
        return self

    def _weight(self, param, fmt):
        if fmt == B: return param
        w = self._w.get(id(param))
        if w is None: w = self._w[id(param)] = param.float()
        return w

    def _linear(self, mod, x, fmt):
        w = self._weight(mod.weight, fmt)
        b = None if mod.bias is None else self._weight(mod.bias, fmt)
        return F.linear(x.to(fmt), w, b)

    def _ln(self, mod, x, fmt):
        return F.layer_norm(x.to(fmt), mod.normalized_shape, self._weight(mod.weight, fmt), self._weight(mod.bias, fmt), mod.eps)

    def _layer_forward(self, i, layer):
        attn, mlp = layer.self_attn, layer.mlp

        def forward(hidden_states, attention_mask=None, position_embeddings=None, **_):
            f = lambda op: self.plan.fmt(i, op)
            rm = (lambda t: t.to(B)) if i in self.plan.round_modules else (lambda t: t)
            res = hidden_states
            h = rm(self._ln(layer.input_layernorm, hidden_states, f('norm1')))
            input_shape = h.shape[:-1]
            shape = (*input_shape, -1, attn.head_dim)
            q = self._linear(attn.q_proj, h, f('q')).view(shape).transpose(1, 2)
            k = self._linear(attn.k_proj, h, f('k')).view(shape).transpose(1, 2)
            v = self._linear(attn.v_proj, h, f('v')).view(shape).transpose(1, 2)
            s = f('rope')
            # rope_table: what the FP32 cos and sin are rounded to. rope: the format of the rotation's arithmetic. The paper's
            # module upcast has a BF16 table with FP32 arithmetic, since transformers rounds the table before the module.
            cos, sin = (t.to(f('rope_table')).to(s).unsqueeze(1) for t in position_embeddings)
            qs, ks = q.to(s), k.to(s)
            q = (qs * cos) + (mj.rotate_half(qs) * sin)
            k = (ks * cos) + (mj.rotate_half(ks) * sin)
            assert attn.num_key_value_groups == 1
            s = f('qk')
            w = torch.matmul(q.to(s), k.to(s).transpose(2, 3)) * attn.scaling
            if attention_mask is not None: w = w + attention_mask.to(s)
            # softmax always computes in FP32 in transformers; the site's format is what its output is rounded to.
            w = F.softmax(w, dim=-1, dtype=S).to(f('softmax'))
            s = f('av')
            a = torch.matmul(w.to(s), v.to(s)).transpose(1, 2).contiguous().reshape(*input_shape, -1)
            a = rm(self._linear(attn.o_proj, a, f('o')))
            s = f('add1')
            h = res.to(s) + a.to(s)
            res = h
            h = rm(self._ln(layer.post_attention_layernorm, h, f('norm2')))
            h = self._linear(mlp.up_proj, h, f('up'))
            h = mlp.act_fn(h.to(f('act')))
            h = rm(self._linear(mlp.down_proj, h, f('down')))
            s = f('add2')
            out = res.to(s) + h.to(s)
            return out.to(B) if i in self.plan.round_blocks else out
        return forward

    def _final_norm(self, mod):
        def forward(x):
            out = self._ln(mod, x, self.plan.fmt(None, 'final_norm'))
            return out.to(B) if self.plan.round_modules else out  # the paper's upcast of this norm rounds on exit too
        return forward

    def _head(self, mod):
        # Logits stay in the head's format: an FP32 head reports FP32 logits, as in the paper's selective runs.
        return lambda x: self._linear(mod, x, self.plan.fmt(None, 'head'))
