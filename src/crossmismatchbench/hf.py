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

The completeness check traces with use_cache=False (score mode, ADR 0010).
"""

from __future__ import annotations

import collections
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .inventory import CheckReport, InventoryEntry, OperatorInventory

ATTENTION_SCOPE = "attention"
_WRAPPED_PREFIX = "cmb_"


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


# The active tracker and capture callbacks, read by the wrapped attention function.
_ACTIVE: dict[str, Any] = {"tracker": None, "on_attention": None}


def install_attention_wrapper(model: torch.nn.Module) -> str:
    """Route the model's attention through a wrapper that opens the attention scope
    and reports q/k (after rotary) and the output. The wrapped backend is the one
    the model was configured with; returns its name."""
    from transformers import AttentionInterface
    from transformers.models.llama.modeling_llama import eager_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    backend = model.config._attn_implementation
    if backend.startswith(_WRAPPED_PREFIX):
        return backend[len(_WRAPPED_PREFIX):]
    inner = eager_attention_forward if backend == "eager" else ALL_ATTENTION_FUNCTIONS[backend]

    def wrapped(module, query, key, value, attention_mask, **kwargs):
        tracker: ScopeTracker | None = _ACTIVE["tracker"]
        name = None
        if tracker is not None:
            name = f"{tracker.names[module]}.{ATTENTION_SCOPE}"
            tracker.push(name)
        try:
            out, weights = inner(module, query, key, value, attention_mask, **kwargs)
        finally:
            if tracker is not None:
                tracker.pop()
        cb = _ACTIVE["on_attention"]
        if cb is not None:
            cb(module, query, key, out)
        return out, weights

    AttentionInterface.register(_WRAPPED_PREFIX + backend, wrapped)
    model.set_attn_implementation(_WRAPPED_PREFIX + backend)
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
        elif t.floating_output and t.op not in preserving:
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
    handles: list[Any] = []
    qk: dict[str, str] = {}
    att_out: dict[str, str] = {}
    wanted = [e for e in inventory.compute_entries() if steps is None or set(e.covers) & steps]
    for e in wanted:
        rule = e.capture
        if not rule:
            raise ValueError(f"{inventory.implementation}: no capture rule for {e.impl_op}")
        if len(e.covers) != 1:
            raise ValueError(f"{e.impl_op}: HF entries cover one step each, got {e.covers}")
        step, mod_name, hook = e.covers[0], rule["module"], rule["hook"]
        if mod_name not in modules:
            raise ValueError(f"{e.impl_op}: module {mod_name!r} not in model")
        mod = modules[mod_name]
        if hook == "output":
            handles.append(mod.register_forward_hook(_store_output(captured, step)))
        elif hook == "input":
            handles.append(mod.register_forward_pre_hook(_store_input(captured, step)))
        elif hook == "attention_qk":
            qk[mod_name] = step
        elif hook == "attention_out":
            att_out[mod_name] = step
        else:
            raise ValueError(f"{e.impl_op}: unknown capture hook {hook!r}")
    names = {mod: name for name, mod in modules.items()}

    def on_attention(module, query, key, out):
        name = names[module]
        if name in qk:
            captured[qk[name]] = torch.cat([query, key], dim=1).detach().clone()
        if name in att_out:
            captured[att_out[name]] = out.reshape(*out.shape[:2], -1).detach().clone()

    _ACTIVE["on_attention"] = on_attention
    try:
        yield captured
    finally:
        _ACTIVE["on_attention"] = None
        for h in handles:
            h.remove()


def _store_output(captured: dict[str, torch.Tensor], step: str) -> Callable:
    def hook(mod, args, out):
        t = out[0] if isinstance(out, tuple) else out
        captured[step] = t.detach().clone()

    return hook


def _store_input(captured: dict[str, torch.Tensor], step: str) -> Callable:
    def hook(mod, args):
        captured[step] = args[0].detach().clone()

    return hook
