"""E14O settings; names as in grid.py. Note: docs/pilots/E14O-olmoe-ablation.md"""
import random
import olmoe_cast as oc
N_LAYERS = 16


def expand_ops(text):
    out = []
    for part in text.split('+'):
        if part == 'all': out += oc.LAYER_OPS
        elif part in oc.OP_GROUPS: out += oc.OP_GROUPS[part]
        elif part in oc.LAYER_OPS or part in oc.MODEL_OPS: out.append(part)
        else: raise ValueError(part)
    return out


def layers_of(text):
    if text is None: return range(N_LAYERS)
    a, _, b = text.partition('-'); r = range(int(a), int(b or a) + 1)
    if not r or r[0] < 0 or r[-1] >= N_LAYERS: raise ValueError(text)
    return r


def plan_of(name):
    if name == 'native': return oc.Plan(oc.B)
    if name == 'fp32': return oc.Plan(oc.S)
    kind, _, rest = name.partition(':')
    flipped = set()
    for term in rest.split(','):
        ops, _, lay = term.partition('@')
        for op in expand_ops(ops):
            if op in oc.MODEL_OPS: flipped.add((None, op))
            else: flipped |= {(i, op) for i in layers_of(lay or None)}
    return oc.Plan({'on': oc.B, 'off': oc.S}[kind], flipped)


SINGLE = list(oc.LAYER_OPS) + list(oc.MODEL_OPS); GROUPS = list(oc.OP_GROUPS)


def stage(name):
    if name == 'A': return ['native', 'fp32']
    if name == 'B': return [f'on:{o}' for o in SINGLE + GROUPS]
    if name == 'C': return [f'off:{o}' for o in SINGLE + GROUPS]
    if name == 'D':
        return ([f'on:block@{i}' for i in range(N_LAYERS)] + [f'off:block@{i}' for i in range(N_LAYERS)]
                + [f'on:block@0-{k-1}' for k in (2, 4, 8, 12)] + [f'on:block@{N_LAYERS-k}-{N_LAYERS-1}' for k in (2, 4, 8, 12)])
    if name in 'FR':
        pre = 'on' if name == 'F' else 'off'
        out = [f'{pre}:{o}@{i}' for i in range(N_LAYERS) for o in oc.LAYER_OPS]
        random.Random(14).shuffle(out); return out
    raise ValueError(name)
