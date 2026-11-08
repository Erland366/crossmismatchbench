"""E14 settings, by stage. A setting name fully determines its plan. Note: docs/pilots/E14-selective-fp32-ablation.md

  native                        every site BF16
  fp32                          every site FP32
  on:<ops>[@<layers>]           base BF16, <ops> in FP32
  off:<ops>[@<layers>]          base FP32, <ops> in BF16
A suffix adds rounding to BF16 at the paper's boundaries: |rm[@<layers>] on leaving each module, |rb[@<layers>] on leaving the block.
@<layers> applies to every op in its comma-separated term, so on:a+b@0-3 flips a and b only in layers 0-3, and on:a,b@0-3 flips a everywhere.
Note off:rope also rounds its table, since BF16 arithmetic needs a BF16 table; off:rope_table alone keeps FP32 arithmetic.
<ops>: '+'-joined LAYER_OPS, MODEL_OPS or OP_GROUPS names. all = every layer op; block = all but rope_table. <layers>: 'i', 'i-j', or none for all.
"""
import random
import sitecast as sc

N_LAYERS = 32


def expand_ops(text):
    out = []
    for part in text.split('+'):
        if part == 'all': out += sc.LAYER_OPS
        elif part in sc.OP_GROUPS: out += sc.OP_GROUPS[part]
        elif part in sc.LAYER_OPS or part in sc.MODEL_OPS: out.append(part)
        else: raise ValueError(f'unknown op {part!r}')
    return out


def layers_of(text):
    if text is None: return range(N_LAYERS)
    a, _, b = text.partition('-')
    out = range(int(a), int(b or a) + 1)
    if not out or out[0] < 0 or out[-1] >= N_LAYERS: raise ValueError(f'bad layers {text!r}')
    return out


def plan_of(name):
    name, *suffixes = name.split('|')
    rounding = {'rm': set(), 'rb': set()}
    for suf in suffixes:
        kind, _, lay = suf.partition('@')
        rounding[kind] |= set(layers_of(lay or None))
    round_args = {'round_modules': rounding['rm'], 'round_blocks': rounding['rb']}
    if name == 'native': return sc.Plan(sc.B, **round_args)
    if name == 'fp32': return sc.Plan(sc.S, **round_args)
    kind, _, rest = name.partition(':')
    if kind not in ('on', 'off'): raise ValueError(name)
    flipped = set()
    for term in rest.split(','):
        ops, _, lay = term.partition('@')
        for op in expand_ops(ops):
            if op in sc.MODEL_OPS: flipped.add((None, op))
            else: flipped |= {(i, op) for i in layers_of(lay or None)}
    return sc.Plan(sc.B if kind == 'on' else sc.S, flipped, **round_args)


SINGLE_OPS = list(sc.LAYER_OPS) + list(sc.MODEL_OPS)
GROUPS = list(sc.OP_GROUPS)


def stage(name):
    if name == 'A':  # the paper's table, on this executor; each must equal its restored paper JSON
        return ['native', 'on:head', 'on:norm+final_norm', 'on:attn', 'on:mlp', 'on:block@0-7', 'on:block@24-31',
                'on:norm+final_norm+attn', 'on:norm+final_norm+attn+head', 'on:norm+final_norm+attn+block@24-31',
                'off:mlp', 'fp32']
    if name == 'A2':  # the paper's table where it rounds between adjacent upcast modules or blocks
        return ['on:block@0-7|rb@0-7', 'on:block@24-31|rb@24-31', 'on:norm+final_norm+attn|rm', 'on:norm+final_norm+attn+head|rm',
                'on:norm+final_norm+attn@0-23,block@24-31|rm@0-23|rb@24-31']
    if name == 'K':  # hashed no-op controls: each must give the same logits as native, bit for bit
        return ['native', 'on:softmax', 'on:rope_table', 'on:add1', 'on:add2', 'on:act', 'on:add1@7', 'on:add2@31', 'on:act@20']
    if name == 'B':  # one operator type, all layers, forward
        return [f'on:{o}' for o in SINGLE_OPS + GROUPS if f'on:{o}' not in stage('A')]
    if name == 'C':  # one operator type in BF16, the rest FP32
        return [f'off:{o}' for o in SINGLE_OPS + GROUPS if f'off:{o}' not in stage('A')]
    if name == 'D':  # one whole layer, both directions, and growing depth slices
        return ([f'on:block@{i}' for i in range(N_LAYERS)] + [f'off:block@{i}' for i in range(N_LAYERS)]
                + [f'on:block@0-{k-1}' for k in (2, 4, 16, 24)] + [f'on:block@{N_LAYERS-k}-{N_LAYERS-1}' for k in (2, 4, 16, 24)])
    if name in ('F', 'R'):  # layer x operator, forward (F) and reverse (R); fixed random order so a partial grid is unbiased
        pre = 'on' if name == 'F' else 'off'
        out = [f'{pre}:{o}@{i}' for i in range(N_LAYERS) for o in sc.LAYER_OPS]
        random.Random(14).shuffle(out)
        return out
    raise ValueError(name)
