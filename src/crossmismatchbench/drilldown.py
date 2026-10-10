"""Drill-down: local vs accumulated mismatch per site, via replay (Q18)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Protocol

from .levels import Level

if TYPE_CHECKING:
    import torch

    from .inventory import ComparedSite
    from .sites import SiteList
    from .stack import Stack


class MismatchKind(str, Enum):
    LOCAL = "local"  # target component fed exactly the reference's inputs
    ACCUMULATED = "accumulated"  # target run end to end, inherits everything below


@dataclass(frozen=True)
class SiteMismatch:
    """Bitwise/value mismatch at one inventory site (or layer) on the probe subset."""

    site: str
    level: Level
    kind: MismatchKind
    values: Mapping[str, float]


class Replayer(Protocol):
    """Feeds reference-recorded inputs at a site into the target's component.

    `reference_captures` is the Outputs.captures directory of the reference run.
    """

    def replay(self, site: str, reference_captures: Path, target: "Stack") -> SiteMismatch: ...


def step_level(step_id: str, op: str) -> Level:
    """Where a step's tensor sits on the ladder: block outputs are L3, logits L4, the rest L2."""
    if op == "lm_head":
        return Level.L4_LOGITS
    if step_id.endswith("mlp_residual"):
        return Level.L3_LAYER
    return Level.L2_OPERATOR


def site_report(
    sites: "SiteList",
    compared: "tuple[ComparedSite, ...]",
    reference: Mapping[str, "torch.Tensor"],
    target: Mapping[str, "torch.Tensor"],
    local: Mapping[str, "torch.Tensor"] | None = None,
) -> list[SiteMismatch]:
    """Accumulated (and, when replayed, local) mismatch at the outputs of every compared
    site. A compared output missing from either capture raises."""
    from .metrics import site_value_stats

    out: list[SiteMismatch] = []
    for cs in compared:
        for s in cs.outputs:
            if s not in reference or s not in target:
                raise KeyError(f"compared output {s!r} of site {cs.id} was not captured on both sides")
            level = step_level(s, sites.step(s).op.value)
            vals = site_value_stats(reference[s], target[s].to(reference[s].device))
            out.append(SiteMismatch(s, level, MismatchKind.ACCUMULATED, vals))
            if local is not None and s in local:
                lv = site_value_stats(reference[s], local[s].to(reference[s].device))
                out.append(SiteMismatch(s, level, MismatchKind.LOCAL, lv))
    return out
