"""Operator inventory: the operations a model actually runs in one step.

Open question (proposal, "Open questions"): whether decomposition is
model-agnostic (traced automatically) or done by hand for several models.
Both produce the same OperatorInventory through the Decomposer protocol, and
the inventory records which way it was made, so the choice stays open.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .model import ModelSpec
    from .stack import Stack
    from .workload import Workload


class OperatorKind(str, Enum):
    GEMM = "gemm"
    GROUPED_GEMM = "grouped_gemm"
    ATTENTION = "attention"
    NORM = "norm"
    SOFTMAX = "softmax"
    ROTARY = "rotary"
    ACTIVATION = "activation"
    ROUTER = "router"
    EMBEDDING = "embedding"
    LM_HEAD = "lm_head"
    SAMPLING = "sampling"
    OTHER = "other"


class InventorySource(str, Enum):
    MANUAL = "manual"
    TRACED = "traced"


@dataclass(frozen=True)
class OperatorCall:
    """One operator call site.

    `site` is a stable name used everywhere else (replay, drill-down, swaps),
    e.g. "model.layers.3.self_attn.q_proj". `kernel` is the kernel that ran
    on the stack the inventory was recorded on, when known.
    """

    site: str
    kind: OperatorKind
    layer: int | None
    input_shapes: tuple[tuple[int, ...], ...]
    dtype: str
    calls_per_step: int = 1
    kernel: str | None = None


@dataclass(frozen=True)
class OperatorInventory:
    model: "ModelSpec"
    stack_device: str
    source: InventorySource
    ops: tuple[OperatorCall, ...]

    def __post_init__(self) -> None:
        sites = [o.site for o in self.ops]
        if len(sites) != len(set(sites)):
            raise ValueError("operator inventory has duplicate sites")

    def by_kind(self, kind: OperatorKind) -> tuple[OperatorCall, ...]:
        return tuple(o for o in self.ops if o.kind is kind)


class Decomposer(Protocol):
    """Breaks a model into its operator inventory on one stack for one workload."""

    def decompose(self, model: "ModelSpec", stack: "Stack", workload: "Workload") -> OperatorInventory: ...
