"""The five metric families and the noise floor (CONTEXT.md, "Measuring agreement")."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Protocol

from .levels import Level

if TYPE_CHECKING:
    from .workload import Outputs


class MetricFamily(str, Enum):
    BITWISE = "bitwise"
    VALUES = "values"
    TOP_K = "top_k"
    TOKENS = "tokens"
    TASK = "task"

    @property
    def every_level(self) -> bool:
        """Bitwise and value differences apply at every level; the rest only at the output."""
        return self in (MetricFamily.BITWISE, MetricFamily.VALUES)


@dataclass(frozen=True)
class FamilyResult:
    """Aggregate values for one family at one level, plus per-prompt rows on disk."""

    family: MetricFamily
    level: Level
    values: Mapping[str, float]
    per_prompt: Path | None = None


class FamilyMetric(Protocol):
    """Computes one family from a reference and a target run (target never judged by FP64)."""

    family: MetricFamily

    def compute(self, reference: "Outputs", target: "Outputs") -> FamilyResult: ...


@dataclass(frozen=True)
class NoiseFloor:
    """Self-repeat mismatch of one stack: a swap step counts only above the floors on both sides."""

    stack_device: str
    results: tuple[FamilyResult, ...]
