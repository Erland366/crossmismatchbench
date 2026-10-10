"""Site lists: the named math steps of one model (ADR 0010, CONTEXT.md "Site list").

A site list is written once per model from the pinned reference (HF) code and
shared by every vendor. It is stored as YAML with three parts: `steps` before
the layers, `layer_steps` repeated for every layer, and `final_steps`. Inside
`layer_steps`, "{i}" is the layer index and "{layer_input}" is the previous
layer's last step, or `first_layer_input` for layer 0. Inside `final_steps`,
"{last_layer}" is the last layer's last step.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

import yaml

EXTERNAL_INPUTS = frozenset({"tokens", "positions"})


class OperatorKind(str, Enum):
    GEMM = "gemm"
    GROUPED_GEMM = "grouped_gemm"
    ATTENTION = "attention"
    NORM = "norm"
    SOFTMAX = "softmax"
    ROTARY = "rotary"
    ACTIVATION = "activation"
    RESIDUAL = "residual"
    ROUTER = "router"
    TOP_K = "top_k"
    EMBEDDING = "embedding"
    LM_HEAD = "lm_head"
    SAMPLING = "sampling"
    OTHER = "other"


@dataclass(frozen=True)
class Step:
    """One operator site: a math step with its inputs (other step ids or "tokens")."""

    id: str
    op: OperatorKind
    math: str
    inputs: tuple[str, ...]
    shape: tuple[str, ...]


@dataclass(frozen=True)
class SiteList:
    model: str
    revision: str
    reference_impl: str
    n_layers: int
    dims: dict[str, int]
    steps: tuple[Step, ...]

    def __post_init__(self) -> None:
        seen: set[str] = set()
        problems: list[str] = []
        for s in self.steps:
            if s.id in seen:
                problems.append(f"duplicate step id {s.id!r}")
            for inp in s.inputs:
                if inp not in seen and inp not in EXTERNAL_INPUTS:
                    problems.append(f"step {s.id!r} uses {inp!r}, which is not an earlier step or external input")
            seen.add(s.id)
        if problems:
            raise ValueError(f"invalid site list for {self.model}:\n  - " + "\n  - ".join(problems))

    def ids(self) -> tuple[str, ...]:
        return tuple(s.id for s in self.steps)

    def step(self, step_id: str) -> Step:
        for s in self.steps:
            if s.id == step_id:
                return s
        raise KeyError(f"{self.model}: no step {step_id!r}")

    def consumers(self) -> dict[str, tuple[str, ...]]:
        out: dict[str, list[str]] = {s.id: [] for s in self.steps}
        for s in self.steps:
            for inp in s.inputs:
                if inp in out:
                    out[inp].append(s.id)
        return {k: tuple(v) for k, v in out.items()}


def expand_layers(items: Iterable[dict[str, Any]], n_layers: int, first_input: str) -> list[dict[str, Any]]:
    """Repeat layer templates, substituting {i} and {layer_input}. The last item of a
    layer is the next layer's input."""
    items = list(items)
    if not items:
        return []
    out: list[dict[str, Any]] = []
    layer_input = first_input
    for i in range(n_layers):
        subst = {"{i}": str(i), "{layer_input}": layer_input}
        expanded = [_substitute(item, subst) for item in items]
        out.extend(expanded)
        layer_input = expanded[-1].get("id", layer_input)
    return out


def _substitute(obj: Any, subst: dict[str, str]) -> Any:
    if isinstance(obj, str):
        for k, v in subst.items():
            obj = obj.replace(k, v)
        return obj
    if isinstance(obj, list):
        return [_substitute(x, subst) for x in obj]
    if isinstance(obj, dict):
        return {_substitute(k, subst): _substitute(v, subst) for k, v in obj.items()}
    return obj


def _step(d: dict[str, Any]) -> Step:
    unknown = set(d) - {"id", "op", "math", "inputs", "shape"}
    if unknown:
        raise ValueError(f"step {d.get('id')!r} has unknown fields {sorted(unknown)}")
    return Step(d["id"], OperatorKind(d["op"]), d["math"], tuple(d["inputs"]), tuple(d["shape"]))


def load_site_list(path: Path) -> SiteList:
    raw = yaml.safe_load(Path(path).read_text())
    pre = [_step(d) for d in raw["steps"]]
    first = raw["first_layer_input"]
    if first not in {p.id for p in pre}:
        raise ValueError(f"{path}: first_layer_input {first!r} is not a pre-layer step")
    layers = [_step(d) for d in expand_layers(raw["layer_steps"], raw["n_layers"], first)]
    last = layers[-1].id if layers else first
    final = [_step(_substitute(d, {"{last_layer}": last})) for d in raw["final_steps"]]
    return SiteList(
        model=raw["model"],
        revision=str(raw["revision"]),
        reference_impl=raw["reference_impl"],
        n_layers=raw["n_layers"],
        dims=dict(raw["dims"]),
        steps=tuple(pre + layers + final),
    )
