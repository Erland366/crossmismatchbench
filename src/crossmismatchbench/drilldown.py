"""Drill-down: local vs accumulated mismatch per site, via replay (Q18)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Protocol

from .levels import Level

if TYPE_CHECKING:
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
