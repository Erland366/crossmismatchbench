"""HF Transformers implementation: scope tracking, ATen completeness check, site capture.

Matching rules in an HF inventory entry (`match`, one rule or a list):
    {scope: <module path>, ops: "*" | [aten op names], occurrence: <int, optional>}
`scope` is the innermost module running when an ATen op executes. The
attention function runs inside the virtual scope "<attention module>.attention"
(see `ATTENTION_SCOPE`), so rotary and attention ops are told apart.
`occurrence` counts, from 0, the times that op runs in one call of the scope
(the two residual adds of a decoder layer). An op with "*" matches anything in
the scope; an explicit op list wins over "*".

Capture rules (`capture`), used by the executor in score mode:
    {hook: output | input, module: <module path>}    a module's output or first input
    {hook: attention_qk, module: <attention module>}  q and k after rotary, cat on the head dim
    {hook: attention_out, module: <attention module>} attention output, heads merged

An inventory's `value_preserving` list names ops that may run unmapped, either
by op name anywhere ("view") or for one scope only ("model:where").

The completeness check traces with use_cache=False (score mode, ADR 0010).
"""

from __future__ import annotations

import collections
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .inventory import CheckReport, InventoryEntry, OperatorInventory

if TYPE_CHECKING:
    from .sites import SiteList

ATTENTION_SCOPE = "attention"


@dataclass
class _Frame:
    name: str
    counts: collections.Counter = field(default_factory=collections.Counter)


class ScopeTracker:
    """Keeps the stack of running module names via forward hooks."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.stack: list[_Frame] = []
        self._handles: list[Any] = []
        self.names = {mod: name for name, mod in model.named_modules()}
        for mod, name in self.names.items():
            self._handles.append(mod.register_forward_pre_hook(self._enter(name)))
            self._handles.append(mod.register_forward_hook(self._exit))

    def _enter(self, name: str) -> Callable:
        def hook(mod, args):
            self.stack.append(_Frame(name))

        return hook

    def _exit(self, mod, args, out) -> None:
        self.stack.pop()

    def push(self, name: str) -> None:
        self.stack.append(_Frame(name))

    def pop(self) -> None:
        self.stack.pop()

    @property
    def frame(self) -> _Frame:
        return self.stack[-1] if self.stack else _Frame("")

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


@dataclass
class AttentionCall:
    """How one attention module last called its attention function, kept so replay can
    call the same function with the same mask and arguments on reference inputs."""

    fn: Callable
    attention_mask: Any
    kwargs: dict[str, Any]


# attention calls seen by capture_steps, keyed by id() of the yielded capture dict
captured_calls: dict[int, dict[str, AttentionCall]] = {}

# The active tracker and capture callbacks, read by the wrapped attention function.
_ACTIVE: dict[str, Any] = {"tracker": None, "on_attention": None}


_WRAPPED_BACKENDS: set[str] = set()

# models whose attention calls get_interface(..., eager_attention_forward) with their own module's function;
# the eager wrapper resolves that function by module, so other models must be checked before being added
EAGER_MODULES = frozenset({
    "transformers.models.llama.modeling_llama",
    "transformers.models.olmoe.modeling_olmoe",
    "transformers.models.qwen2.modeling_qwen2",
})


def install_attention_wrapper(model: torch.nn.Module) -> str:
    """Route the model's attention through a wrapper that opens the attention scope
    and reports q/k (after rotary) and the output.

    The wrapper is registered under the backend's own name ("eager", "sdpa", ...),
    so everything keyed on that name, the causal-mask construction in particular,
    is unchanged; with no tracker or callback active it only calls the original
    function. (Registering it under a new name made transformers skip the causal
    mask for eager attention.) Returns the backend name."""
    import sys

    from transformers import AttentionInterface
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    backend = model.config._attn_implementation
    if backend in _WRAPPED_BACKENDS:
        return backend
    original = None if backend == "eager" else ALL_ATTENTION_FUNCTIONS[backend]

    def wrapped(module, query, key, value, attention_mask, **kwargs):
        mod_name = type(module).__module__
        if original is None and mod_name not in EAGER_MODULES:
            raise RuntimeError(f"attention wrapper: {mod_name} is not known to use its own eager_attention_forward; "
                               "add it to hf.EAGER_MODULES after checking its attention code")
        inner = original or sys.modules[mod_name].eager_attention_forward
        tracker: ScopeTracker | None = _ACTIVE["tracker"]
        if tracker is not None:
            tracker.push(f"{tracker.names[module]}.{ATTENTION_SCOPE}")
        try:
            out, weights = inner(module, query, key, value, attention_mask, **kwargs)
        finally:
            if tracker is not None:
                tracker.pop()
        cb = _ACTIVE["on_attention"]
        if cb is not None:
            cb(module, query, key, out, AttentionCall(inner, attention_mask, kwargs))
        return out, weights

    AttentionInterface.register(backend, wrapped)
    _WRAPPED_BACKENDS.add(backend)
    return backend


@dataclass(frozen=True)
class TracedOp:
    scope: str
    op: str
    occurrence: int
    floating_output: bool


class _Recorder(TorchDispatchMode):
    def __init__(self, tracker: ScopeTracker) -> None:
        super().__init__()
        self.tracker = tracker
        self.ops: list[TracedOp] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        outs = out if isinstance(out, (tuple, list)) else (out,)
        floating = any(isinstance(o, torch.Tensor) and o.dtype.is_floating_point for o in outs)
        frame = self.tracker.frame
        name = func.overloadpacket.__name__
        self.ops.append(TracedOp(frame.name, name, frame.counts[name], floating))
        frame.counts[name] += 1
        return out


def trace_aten(model: torch.nn.Module, input_ids: torch.Tensor) -> list[TracedOp]:
    """Run one score-mode forward and record every ATen op with its module scope."""
    install_attention_wrapper(model)
    tracker = ScopeTracker(model)
    _ACTIVE["tracker"] = tracker
    try:
        with torch.no_grad(), _Recorder(tracker) as rec:
            model(input_ids=input_ids, use_cache=False)
    finally:
        _ACTIVE["tracker"] = None
        tracker.remove()
    return rec.ops


def _rules(entry: InventoryEntry) -> list[dict[str, Any]]:
    m = entry.match
    if not m:
        return []
    return list(m) if isinstance(m, (list, tuple)) else [dict(m)]


def check_inventory(inventory: OperatorInventory, ops: list[TracedOp]) -> CheckReport:
    """Every traced op with a floating-point output must match exactly one entry or be
    value-preserving; every entry must match at least one op (Q52)."""
    by_scope: dict[str, list[tuple[InventoryEntry, dict[str, Any]]]] = collections.defaultdict(list)
    for e in inventory.entries:
        for r in _rules(e):
            by_scope[r["scope"]].append((e, r))
    preserving = set(inventory.value_preserving)
    used: set[str] = set()
    unmapped: list[str] = []
    for t in ops:
        cands = [
            (e, r) for e, r in by_scope.get(t.scope, ())
            if (r["ops"] == "*" or t.op in r["ops"]) and r.get("occurrence", t.occurrence) == t.occurrence
        ]
        explicit = [(e, r) for e, r in cands if r["ops"] != "*"]
        cands = explicit or cands
        owners = {e.impl_op for e, _ in cands}
        if len(owners) == 1:
            used.add(owners.pop())
        elif len(owners) > 1:
            unmapped.append(f"{t.scope}:{t.op}#{t.occurrence} (ambiguous: {sorted(owners)})")
        elif t.floating_output and t.op not in preserving and f"{t.scope}:{t.op}" not in preserving:
            unmapped.append(f"{t.scope}:{t.op}#{t.occurrence}")
    unused = [e.impl_op for e in inventory.entries if _rules(e) and e.impl_op not in used]
    return CheckReport(inventory.implementation, len(ops), tuple(dict.fromkeys(unmapped)), tuple(unused))


class HFInventoryChecker:
    """InventoryChecker for HF models: one traced score-mode forward on given tokens."""

    def __init__(self, model: torch.nn.Module, input_ids: torch.Tensor) -> None:
        self.model = model
        self.input_ids = input_ids

    def check(self, inventory: OperatorInventory) -> CheckReport:
        return check_inventory(inventory, trace_aten(self.model, self.input_ids))


@contextmanager
def capture_steps(
    model: torch.nn.Module, inventory: OperatorInventory, steps: set[str] | None = None
) -> Iterator[dict[str, torch.Tensor]]:
    """Capture the output tensor of every requested step during forwards inside the
    block (score mode). Yields a dict step id -> tensor, filled as the model runs.
    A requested step without a capture rule raises before anything runs."""
    install_attention_wrapper(model)
    modules = dict(model.named_modules())
    captured: dict[str, torch.Tensor] = {}
    attention_calls: dict[str, AttentionCall] = {}
    captured_calls[id(captured)] = attention_calls
    handles: list[Any] = []
    qk: dict[str, str] = {}
    att_out: dict[str, str] = {}
    for step, rule, e in step_capture_rules(inventory):
        if steps is not None and step not in steps:
            continue
        mod_name, hook = rule["module"], rule["hook"]
        if mod_name not in modules:
            raise ValueError(f"{e.impl_op}: module {mod_name!r} not in model")
        mod = modules[mod_name]
        if hook == "output":
            handles.append(mod.register_forward_hook(_store_output(captured, step, rule.get("index"))))
        elif hook == "input":
            handles.append(mod.register_forward_pre_hook(_store_input(captured, step)))
        elif hook == "attention_qk":
            qk[mod_name] = step
        elif hook == "attention_out":
            att_out[mod_name] = step
        else:
            raise ValueError(f"{e.impl_op}: unknown capture hook {hook!r}")
    if steps is not None:
        known = {st for st, _, _ in step_capture_rules(inventory)}
        if steps - known:
            raise ValueError(f"no capture rule for steps {sorted(steps - known)[:8]}")
    names = {mod: name for name, mod in modules.items()}

    def on_attention(module, query, key, out, call):
        name = names[module]
        attention_calls[name] = call
        if name in qk:
            captured[qk[name]] = torch.cat([query, key], dim=1).detach().clone()
        if name in att_out:
            captured[att_out[name]] = out.reshape(*out.shape[:2], -1).detach().clone()

    _ACTIVE["on_attention"] = on_attention
    try:
        yield captured
    finally:
        _ACTIVE["on_attention"] = None
        captured_calls.pop(id(captured), None)
        for h in handles:
            h.remove()


def _as_tensor(out: Any, step: str) -> torch.Tensor:
    """A module output as one tensor: tuples of equal-shape tensors (rotary cos, sin) are
    stacked on a new first dim; anything else ambiguous raises."""
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, tuple) and out and all(isinstance(t, torch.Tensor) for t in out):
        if len({t.shape for t in out}) == 1:
            return torch.stack(out)
    raise TypeError(f"{step}: cannot capture module output of type {type(out).__name__}")


def _store_output(captured: dict[str, torch.Tensor], step: str, index: int | None = None) -> Callable:
    def hook(mod, args, out):
        t = out[index] if index is not None else out
        captured[step] = _as_tensor(t, step).detach().clone()

    return hook


def step_capture_rules(inventory: OperatorInventory) -> list[tuple[str, dict[str, Any], InventoryEntry]]:
    """(step, capture rule, entry) for every exposed step of every compute entry. A
    one-step entry has one rule; a multi-step entry maps each exposed step to its rule."""
    out = []
    for e in inventory.compute_entries():
        if not e.capture:
            raise ValueError(f"{inventory.implementation}: no capture rule for {e.impl_op}")
        if len(e.covers) == 1 and "hook" in e.capture:
            out.append((e.covers[0], dict(e.capture), e))
            continue
        for step, rule in e.capture.items():
            if step not in e.covers:
                raise ValueError(f"{e.impl_op}: capture rule for {step!r}, which it does not cover")
            out.append((step, dict(rule), e))
    return out


def _store_input(captured: dict[str, torch.Tensor], step: str) -> Callable:
    def hook(mod, args):
        captured[step] = args[0].detach().clone()

    return hook


def replay_local(
    model: torch.nn.Module,
    inventory: OperatorInventory,
    sites: "SiteList",
    reference: dict[str, torch.Tensor],
    captured: dict[str, torch.Tensor],
    steps: list[str],
    device: torch.device | str | None = None,
    attention_calls: dict[str, "AttentionCall"] | None = None,
) -> dict[str, torch.Tensor]:
    """Local outputs: each step recomputed on this model from the reference's tensors
    for its inputs (CONTEXT.md "Replay").

    Tier 2: call inside the `capture_steps` block that produced `captured`, after the
    forward, so attention calls are repeated with the same mask. Tier 1 (`tier1.py`)
    passes `attention_calls` built without a forward and the device its modules sit
    on. Steps whose inputs are external (tokens, positions) get the same inputs on
    both sides, so their local output is the captured one; without a capture they
    raise."""
    import sys

    from .sites import EXTERNAL_INPUTS, OperatorKind

    modules = dict(model.named_modules())
    calls = attention_calls if attention_calls is not None else captured_calls.get(id(captured), {})
    rules = {st: rule for st, rule, _ in step_capture_rules(inventory)}
    device = torch.device(device) if device is not None else next(model.parameters()).device
    out: dict[str, torch.Tensor] = {}

    def ref(step_id: str) -> torch.Tensor:
        if step_id not in reference:
            raise KeyError(f"replay needs the reference output of {step_id!r}, which was not captured")
        return reference[step_id].to(device)

    with torch.no_grad():
        for s in steps:
            step = sites.step(s)
            if s not in rules:
                raise ValueError(f"no capture rule for {s!r}")
            rule = rules[s]
            mod = modules[rule["module"]]
            if set(step.inputs) & EXTERNAL_INPUTS:
                if s not in captured:
                    raise ValueError(f"{s} is fed by {sorted(set(step.inputs) & EXTERNAL_INPUTS)}; "
                                     "it can only be compared from a full forward (tier 2)")
                out[s] = captured[s]
            elif step.op is OperatorKind.RESIDUAL:
                a, b = step.inputs
                out[s] = ref(a) + ref(b)
            elif step.op is OperatorKind.ACTIVATION:
                parent = modules[rule["module"].rsplit(".", 1)[0]]
                g, u = step.inputs
                out[s] = parent.act_fn(ref(g)) * ref(u)
            elif rule["hook"] == "attention_qk":
                q_id, k_id, table_id = step.inputs
                rope_fn = sys.modules[type(mod).__module__].apply_rotary_pos_emb
                q, k, table = ref(q_id), ref(k_id), ref(table_id)
                qh = q.view(*q.shape[:2], -1, mod.head_dim).transpose(1, 2)
                kh = k.view(*k.shape[:2], -1, mod.head_dim).transpose(1, 2)
                q2, k2 = rope_fn(qh, kh, table[0], table[1])
                out[s] = torch.cat([q2, k2], dim=1)
            elif rule["hook"] == "attention_out":
                if rule["module"] not in calls:
                    raise ValueError(f"{s}: attention of {rule['module']} was not called in this capture block")
                call = calls[rule["module"]]
                rope_id, v_id = step.inputs
                qk, v = ref(rope_id), ref(v_id)
                n_heads = mod.config.num_attention_heads
                vh = v.view(*v.shape[:2], -1, mod.head_dim).transpose(1, 2)
                o, _ = call.fn(mod, qk[:, :n_heads], qk[:, n_heads:], vh, call.attention_mask, **call.kwargs)
                out[s] = o.reshape(*o.shape[:2], -1)
            elif step.op is OperatorKind.TOP_K:
                # mirrors the router's selection (e.g. OlmoeTopKRouter.forward) on the reference logits
                (logits_id,) = step.inputs
                logits = ref(logits_id)
                probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
                values, indices = torch.topk(probs, mod.top_k, dim=-1)
                if getattr(mod, "norm_topk_prob", False):
                    values = values / values.sum(dim=-1, keepdim=True)
                out[s] = {1: values.to(logits.dtype), 2: indices}[rule["index"]]
            elif step.op is OperatorKind.GROUPED_GEMM:
                x_id, experts_id, weights_id = step.inputs
                x = ref(x_id)
                y = mod.experts.forward(x.reshape(-1, x.shape[-1]), ref(experts_id), ref(weights_id))
                out[s] = y.reshape(x.shape)
            elif len(step.inputs) == 1:
                res = mod.forward(ref(step.inputs[0]))
                out[s] = _as_tensor(res[rule["index"]] if "index" in rule else res, s)
            else:
                raise ValueError(f"{s}: no replay rule for a {step.op.value} step with inputs {step.inputs}")
    return out


def profile_kernels(model: torch.nn.Module, inventory: OperatorInventory, input_ids: torch.Tensor) -> dict[str, list[str]]:
    """GPU kernel names launched by each inventory entry in one score-mode forward.

    Module scopes are marked with profiler ranges; each ATen op that launched
    kernels is attributed to its innermost scope and then to the inventory entry
    whose match rule covers it. Kernels from ops no entry owns are reported under
    "<unattributed:scope:op>" rather than dropped."""
    from torch.autograd.profiler import record_function
    from torch.profiler import ProfilerActivity, profile

    install_attention_wrapper(model)
    tracker = ScopeTracker(model)
    ranges: list[Any] = []
    names = set(tracker.names.values()) | {f"{n}.{ATTENTION_SCOPE}" for n in tracker.names.values()}
    orig_push, orig_pop = tracker.push, tracker.pop

    def enter(name: str) -> None:
        r = record_function(f"cmb::{name}")
        r.__enter__()
        ranges.append(r)

    def leave() -> None:
        ranges.pop().__exit__(None, None, None)

    # profiler ranges follow the tracker's own stack
    tracker._handles.extend(
        h for mod, name in tracker.names.items()
        for h in (mod.register_forward_pre_hook(lambda m, a, n=name: enter(n)),
                  mod.register_forward_hook(lambda m, a, o: leave()))
    )
    tracker.push = lambda name: (orig_push(name), enter(name))[0]  # type: ignore[method-assign]
    tracker.pop = lambda: (leave(), orig_pop())[1]  # type: ignore[method-assign]
    _ACTIVE["tracker"] = tracker
    try:
        with torch.no_grad(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            model(input_ids=input_ids, use_cache=False)
            torch.cuda.synchronize()
    finally:
        _ACTIVE["tracker"] = None
        tracker.remove()

    by_scope: dict[str, list[tuple[InventoryEntry, dict[str, Any]]]] = collections.defaultdict(list)
    for e in inventory.entries:
        for r in _rules(e):
            by_scope[r["scope"]].append((e, r))
    out: dict[str, set[str]] = collections.defaultdict(set)
    seen: collections.Counter = collections.Counter()
    for ev in sorted(prof.events(), key=lambda e: e.time_range.start):
        if not ev.name.startswith("aten::"):
            continue
        p, scope = ev.cpu_parent, ""
        while p is not None:
            if p.name.startswith("cmb::") and p.name[5:] in names:
                scope = p.name[5:]
                break
            p = p.cpu_parent
        # count only ops called directly from the scope, as the dispatch-mode trace does
        if ev.cpu_parent is not p:
            if not ev.kernels:
                continue
        op = ev.name.removeprefix("aten::")
        occ = seen[(id(p), op)] if ev.cpu_parent is p else None
        if ev.cpu_parent is p:
            seen[(id(p), op)] += 1
        if not ev.kernels:
            continue
        cands = [e for e, r in by_scope.get(scope, ())
                 if (r["ops"] == "*" or op in r["ops"]) and (occ is None or r.get("occurrence", occ) == occ)]
        explicit = [e for e, r in by_scope.get(scope, ()) if e in cands and r["ops"] != "*"]
        cands = explicit or cands
        owner = cands[0].impl_op if len({c.impl_op for c in cands}) == 1 else f"<unattributed:{scope}:{op}>"
        out[owner].update(k.name for k in ev.kernels)
    return {k: sorted(v) for k, v in sorted(out.items())}
