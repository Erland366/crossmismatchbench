"""Swaps and swap paths (ADR 0002, amended by ADR 0008; proposal Table "swaps").

A swap is a change we make; its effect is always measured on the metric
families. Target-side swaps replace or add components on the AMD side only.
Both-side swaps change workload-defining settings on reference and target
together, so the pair stays matched.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Iterator, Mapping

from .levels import Level, Side
from .stack import Component, MatchedPair, Stack


class SwapKind(str, Enum):
    KERNEL = "kernel"
    LIBRARY = "library"
    DETERMINISTIC = "deterministic"
    ACCUMULATION_PATH = "accumulation_path"
    PRECISION_PART = "precision_part"
    PRECISION_ALL = "precision_all"
    QUANTIZATION = "quantization"
    ARCHITECTURE = "architecture"
    CORRECTION = "correction"
    SERVING = "serving"


@dataclass(frozen=True)
class Swap:
    """One swap step: change exactly one thing, hold everything else fixed.

    Target side: `components` replace (same role) or add (new role) target
    components. Both sides: `settings` are applied to both stacks.
    """

    name: str
    kind: SwapKind
    side: Side
    levels: tuple[Level, ...]
    components: tuple[Component, ...] = ()
    settings: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.side is Side.TARGET and (self.settings or not self.components):
            raise ValueError(f"swap {self.name!r}: a target-side swap changes components only")
        if self.side is Side.BOTH and (self.components or not self.settings):
            raise ValueError(f"swap {self.name!r}: a both-side swap changes shared settings only")


def _with_components(stack: Stack, new: tuple[Component, ...]) -> Stack:
    by_role = {c.role: c for c in stack.components}
    by_role.update({c.role: c for c in new})
    return replace(stack, components=tuple(by_role.values()))


def _with_settings(stack: Stack, new: Mapping[str, str]) -> Stack:
    return replace(stack, settings={**stack.settings, **new})


def apply(pair: MatchedPair, swap: Swap) -> MatchedPair:
    """Return the pair after one swap step; raises if the result is not matched."""
    if swap.side is Side.TARGET:
        added = {c.role for c in swap.components} - pair.reference.roles()
        return MatchedPair(
            pair.reference, _with_components(pair.target, swap.components), pair.swap_roles | added, pair.cross_generation
        )
    return MatchedPair(
        _with_settings(pair.reference, swap.settings),
        _with_settings(pair.target, swap.settings),
        pair.swap_roles,
        pair.cross_generation,
    )


@dataclass(frozen=True)
class SwapPath:
    """Ordered swap steps from a starting pair. Attribution can depend on order,
    so case studies report at least two orders (ADR 0002)."""

    start: MatchedPair
    steps: tuple[Swap, ...]

    def pairs(self) -> Iterator[tuple[Swap | None, MatchedPair]]:
        """Yield (step, pair) for the start (step None) and after every step."""
        pair = self.start
        yield None, pair
        for step in self.steps:
            pair = apply(pair, step)
            yield step, pair
