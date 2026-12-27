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


class ComputeClass(str, Enum):
    """Hardware execution class separating cheap bit-exact non-MMA ops from MMA boundaries."""

    NON_MMA = "non_mma"
    MMA = "mma"
    MMA_HYBRID = "mma_hybrid"


DEFAULT_COMPUTE_CLASS: dict[OperatorKind, ComputeClass] = {
    OperatorKind.EMBEDDING: ComputeClass.NON_MMA,
    OperatorKind.NORM: ComputeClass.NON_MMA,
    OperatorKind.SOFTMAX: ComputeClass.NON_MMA,
    OperatorKind.ROTARY: ComputeClass.NON_MMA,
    OperatorKind.ACTIVATION: ComputeClass.NON_MMA,
    OperatorKind.RESIDUAL: ComputeClass.NON_MMA,
    OperatorKind.TOP_K: ComputeClass.NON_MMA,
    OperatorKind.SAMPLING: ComputeClass.NON_MMA,
    OperatorKind.OTHER: ComputeClass.NON_MMA,
    OperatorKind.GEMM: ComputeClass.MMA,
    OperatorKind.GROUPED_GEMM: ComputeClass.MMA,
    OperatorKind.LM_HEAD: ComputeClass.MMA,
    OperatorKind.ROUTER: ComputeClass.MMA,
    OperatorKind.ATTENTION: ComputeClass.MMA_HYBRID,
}

_SITE_TYPE_COMPUTE_CLASS: dict[str, ComputeClass] = {
    # Non-MMA (vector / scalar / reduction / indexing)
    "embed": ComputeClass.NON_MMA,
    "rope_table": ComputeClass.NON_MMA,
    "attn_norm": ComputeClass.NON_MMA,
    "mlp_norm": ComputeClass.NON_MMA,
    "attn.q_norm": ComputeClass.NON_MMA,
    "attn.k_norm": ComputeClass.NON_MMA,
    "final_norm": ComputeClass.NON_MMA,
    "attn.rope": ComputeClass.NON_MMA,
    "attn.softmax": ComputeClass.NON_MMA,
    "mlp.act": ComputeClass.NON_MMA,
    "attn_residual": ComputeClass.NON_MMA,
    "mlp_residual": ComputeClass.NON_MMA,
    "moe.route_weights": ComputeClass.NON_MMA,
    "moe.route_experts": ComputeClass.NON_MMA,
    # MMA (matrix-core / tensor-core GEMMs)
    "attn.q": ComputeClass.MMA,
    "attn.k": ComputeClass.MMA,
    "attn.v": ComputeClass.MMA,
    "attn.o": ComputeClass.MMA,
    "mlp.gate": ComputeClass.MMA,
    "mlp.up": ComputeClass.MMA,
    "mlp.down": ComputeClass.MMA,
    "lm_head": ComputeClass.MMA,
    "moe.router_logits": ComputeClass.MMA,
    "moe.experts": ComputeClass.MMA,
    # Hybrid MMA + non-MMA (fused QK^T/PV + softmax/exp2)
    "attn.sdpa": ComputeClass.MMA_HYBRID,
}


def default_compute_class(op: OperatorKind) -> ComputeClass:
    """Default 3-way hardware compute class for an operator kind."""
    return DEFAULT_COMPUTE_CLASS[op]


def compute_class_for_site_type(
    site_type: str,
    sites: "SiteList | None" = None,
) -> ComputeClass:
    """Resolve `ComputeClass` for a layer-stripped site type (retroactively or via `SiteList`)."""
    if sites is not None:
        for s in sites.steps:
            st = s.id.split(".", 1)[1] if s.id.startswith("L") and "." in s.id and s.id[1 : s.id.index(".")].isdigit() else s.id
            if st == site_type:
                assert s.compute_class is not None
                return s.compute_class
    if site_type in _SITE_TYPE_COMPUTE_CLASS:
        return _SITE_TYPE_COMPUTE_CLASS[site_type]
    low = site_type.lower()
    if any(tok in low for tok in ("sdpa", "attention", "flash")):
        return ComputeClass.MMA_HYBRID
    if any(tok in low for tok in ("gemm", "proj", "lm_head", "router_logits", "experts", "mlp.down", "mlp.up", "mlp.gate")):
        return ComputeClass.MMA
    return ComputeClass.NON_MMA


@dataclass(frozen=True)
class Step:
    """One operator site: a math step with its inputs (other step ids or "tokens")."""

    id: str
    op: OperatorKind
    math: str
    inputs: tuple[str, ...]
    shape: tuple[str, ...]
    compute_class: ComputeClass | None = None

    def __post_init__(self) -> None:
        cc = default_compute_class(self.op) if self.compute_class is None else ComputeClass(self.compute_class)
        object.__setattr__(self, "compute_class", cc)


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

    def steps_in_class(self, compute_class: ComputeClass | str) -> tuple[Step, ...]:
        cc = ComputeClass(compute_class)
        return tuple(s for s in self.steps if s.compute_class is cc)

    def step_ids_in_class(self, compute_class: ComputeClass | str) -> tuple[str, ...]:
        return tuple(s.id for s in self.steps_in_class(compute_class))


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
    unknown = set(d) - {"id", "op", "math", "inputs", "shape", "compute_class"}
    if unknown:
        raise ValueError(f"step {d.get('id')!r} has unknown fields {sorted(unknown)}")
    op = OperatorKind(d["op"])
    cc = ComputeClass(d["compute_class"]) if "compute_class" in d else default_compute_class(op)
    return Step(d["id"], op, d["math"], tuple(d["inputs"]), tuple(d["shape"]), cc)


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
