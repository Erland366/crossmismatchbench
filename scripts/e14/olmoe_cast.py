"""E14O: per-site number format for OLMoE, same semantics as sitecast.py: a site casts its inputs and weights to its format, computes,
and leaves its output for the next site. All sites at BF16 must equal transformers bit for bit. Note: docs/pilots/E14O-olmoe-ablation.md"""
import copy
import torch
import torch.nn.functional as F
from transformers.models.olmoe import modeling_olmoe as mo

B, S = torch.bfloat16, torch.float32
LAYER_OPS = ('norm1', 'q', 'qn', 'k', 'kn', 'v', 'rope_table', 'rope', 'qk', 'softmax', 'av', 'o', 'add1', 'norm2', 'router', 'experts', 'add2')
MODEL_OPS = ('final_norm', 'head')
OP_GROUPS = {'norm': ('norm1', 'norm2'), 'qk_norm': ('qn', 'kn'), 'proj_qkv': ('q', 'k', 'v'), 'attn_matmul': ('qk', 'av'),
             'attn_core': ('rope', 'qk', 'softmax', 'av'), 'attn': ('q', 'qn', 'k', 'kn', 'v', 'rope', 'qk', 'softmax', 'av', 'o'),
             'moe': ('router', 'experts'), 'residual': ('add1', 'add2'), 'block': tuple(o for o in LAYER_OPS if o != 'rope_table')}


class Plan:
    def __init__(self, base=B, flipped=()):
        self.base, self.other, self.flipped = base, (S if base == B else B), set(flipped)
        for layer, op in self.flipped:
            assert (op in MODEL_OPS) if layer is None else (op in LAYER_OPS), (layer, op)

    def fmt(self, layer, op):
        return self.other if (layer, op) in self.flipped else self.base


class OlmoeCast:
    def __init__(self, model):
        assert isinstance(model, mo.OlmoeForCausalLM), type(model)
        assert model.config.clip_qkv is None and model.config.sliding_window is None if hasattr(model.config, 'sliding_window') else model.config.clip_qkv is None
        assert all(p.dtype == B for p in model.parameters()), 'load the model in BF16'
        self.model, self.layers, self.plan, self._w, self._e = model, model.model.layers, Plan(), {}, {}
        self.router_logits = []
        rot, orig_rot = model.model.rotary_emb, model.model.rotary_emb.forward
        rot.forward = lambda x, position_ids=None, **k: orig_rot(x.float(), position_ids, **k)
        model.model.embed_tokens.register_forward_hook(lambda m, a, o: o.to(self.plan.base))
        for i, layer in enumerate(self.layers):
            layer.forward = self._layer_forward(i, layer)
        model.model.norm.forward = lambda x: self._rms(model.model.norm, x, self.plan.fmt(None, 'final_norm'))
        model.lm_head.forward = lambda x: self._linear(model.lm_head, x, self.plan.fmt(None, 'head'))

    def set_plan(self, plan):
        self.plan, self._w, self._e = plan, {}, {}
        return self

    def _weight(self, param, fmt):
        if fmt == B: return param
        w = self._w.get(id(param))
        if w is None: w = self._w[id(param)] = param.float()
        return w

    def _linear(self, mod, x, fmt):
        return F.linear(x.to(fmt), self._weight(mod.weight, fmt), None if mod.bias is None else self._weight(mod.bias, fmt))

    def _rms(self, mod, x, fmt):
        # As transformers: the variance and scaling always compute in FP32; the site's format is what they round to before the weight.
        x = x.to(fmt).to(S)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + mod.variance_epsilon)
        return self._weight(mod.weight, fmt) * x.to(fmt)

    def _experts(self, i, exp, fmt):
        if fmt == B: return exp
        e = self._e.get(i)
        if e is None: e = self._e[i] = copy.deepcopy(exp).float()
        return e

    def _layer_forward(self, i, layer):
        attn, moe = layer.self_attn, layer.mlp

        def forward(hidden_states, attention_mask=None, position_embeddings=None, **_):
            f = lambda op: self.plan.fmt(i, op)
            res = hidden_states
            h = self._rms(layer.input_layernorm, hidden_states, f('norm1'))
            input_shape = h.shape[:-1]
            shape = (*input_shape, -1, attn.head_dim)
            q = self._rms(attn.q_norm, self._linear(attn.q_proj, h, f('q')), f('qn')).view(shape).transpose(1, 2)
            k = self._rms(attn.k_norm, self._linear(attn.k_proj, h, f('k')), f('kn')).view(shape).transpose(1, 2)
            v = self._linear(attn.v_proj, h, f('v')).view(shape).transpose(1, 2)
            s = f('rope')
            cos, sin = (t.to(f('rope_table')).to(s).unsqueeze(1) for t in position_embeddings)
            qs, ks = q.to(s), k.to(s)
            q = (qs * cos) + (mo.rotate_half(qs) * sin)
            k = (ks * cos) + (mo.rotate_half(ks) * sin)
            assert attn.num_key_value_groups == 1
            s = f('qk')
            w = torch.matmul(q.to(s), k.to(s).transpose(2, 3)) * attn.scaling
            if attention_mask is not None: w = w + attention_mask.to(s)
            w = F.softmax(w, dim=-1, dtype=S).to(f('softmax'))
            s = f('av')
            a = torch.matmul(w.to(s), v.to(s)).transpose(1, 2).contiguous().reshape(*input_shape, -1)
            a = self._linear(attn.o_proj, a, f('o'))
            s = f('add1')
            h = res.to(s) + a.to(s)
            res = h
            h = self._rms(layer.post_attention_layernorm, h, f('norm2'))
            bsz, seq, dim = h.shape
            h = h.view(-1, dim)
            s = f('router')
            logits = F.linear(h.to(s), self._weight(moe.gate.weight, s))
            self.router_logits.append(logits.detach())
            probs = F.softmax(logits, dtype=torch.float, dim=-1)
            top_value, top_index = torch.topk(probs, moe.gate.top_k, dim=-1)
            if moe.gate.norm_topk_prob: top_value = top_value / top_value.sum(dim=-1, keepdim=True)
            top_value = top_value.to(s)
            s = f('experts')
            out = self._experts(i, moe.experts, s)(h.to(s), top_index, top_value.to(s)).reshape(bsz, seq, dim)
            s = f('add2')
            return res.to(s) + out.to(s)
        return forward
