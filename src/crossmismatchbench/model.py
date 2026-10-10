"""Model under test: real trained weights only, no synthesized models (Q29)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StructuralVariant:
    """A trained model changed in one structural factor, keeping its real weights.

    Examples: truncated depth with logits read from layer `n`, a different
    router top-k. `factor` names what changed; `value` is its new setting.
    """

    factor: str
    value: str


@dataclass(frozen=True)
class ModelSpec:
    """A checkpoint pinned to an exact revision, optionally in a model family."""

    hf_id: str
    revision: str
    family: str | None = None  # e.g. "pythia" (size), "olmo" (training progress)
    variant: StructuralVariant | None = None

    def __post_init__(self) -> None:
        if not self.revision or self.revision == "main":
            raise ValueError(f"{self.hf_id}: pin an exact revision (commit hash), not {self.revision!r}")
