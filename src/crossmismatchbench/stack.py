"""Execution stacks and matched reference/target pairs (ADR 0006, ADR 0007)."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from .levels import Vendor


class MismatchedStackError(ValueError):
    """A reference/target pair violates the matched-stack rule."""


@dataclass(frozen=True)
class Component:
    """One replaceable part of a stack, keyed by its role (e.g. "gemm", "attention").

    A target component whose name differs from the reference must say which
    reference component it is a counterpart of. `approximate` marks an
    approximate counterpart (no declared port, or a different format such as
    FP8 FNUZ vs OCP FP8); `note` must then state the difference.
    """

    role: str
    name: str
    version: str
    counterpart_of: str | None = None
    approximate: bool = False
    note: str = ""

    def __post_init__(self) -> None:
        if self.approximate and not self.note:
            raise ValueError(f"approximate counterpart {self.name!r} needs a note stating the difference")


@dataclass(frozen=True)
class Stack:
    """Everything that defines one execution, except model weights and inputs.

    `generation` pairs each target with the NVIDIA reference of its own
    hardware generation by default (A100<->MI210, H200<->MI300X); other
    pairings must be declared cross-generation (ADR 0009). The model
    implementation is a component with role "model_impl" (e.g. "hf" or
    "tt_transformers"; CONTEXT.md). `settings` are the
    workload-defining settings that must be identical on both sides: batch
    size, number format, framework version, TP degree, and so on.
    """

    vendor: Vendor
    device: str
    generation: str
    components: tuple[Component, ...]
    settings: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        roles = [c.role for c in self.components]
        dupes = {r for r in roles if roles.count(r) > 1}
        if dupes:
            raise ValueError(f"stack on {self.device} has duplicate component roles: {sorted(dupes)}")
        object.__setattr__(self, "settings", MappingProxyType(dict(self.settings)))

    def component(self, role: str) -> Component | None:
        return next((c for c in self.components if c.role == role), None)

    def roles(self) -> set[str]:
        return {c.role for c in self.components}


@dataclass(frozen=True)
class MatchedPair:
    """A reference and target that differ only in vendor and counterpart components.

    `swap_roles` lists target roles that a recorded swap introduced (e.g. an
    FP32 router) and that therefore have no reference counterpart.
    `cross_generation` must be set when the two stacks come from different
    hardware generations (ADR 0009, e.g. H200 native FP8 vs MI210 emulated);
    it is then reported with every result. Construction validates the pair
    and raises MismatchedStackError otherwise.
    """

    reference: Stack
    target: Stack
    swap_roles: frozenset[str] = frozenset()
    cross_generation: bool = False

    def __post_init__(self) -> None:
        problems = _vendor_problems(self.reference, self.target)
        problems += _generation_problems(self.reference, self.target, self.cross_generation)
        problems += _component_problems(self.reference, self.target, self.swap_roles)
        if problems:
            raise MismatchedStackError("not a matched stack:\n  - " + "\n  - ".join(problems))

    def approximations(self) -> list[Component]:
        """Approximate counterparts, to be reported next to every result."""
        return [c for c in self.target.components if c.approximate]

    def labels(self) -> list[str]:
        """Everything a reader must see next to a result from this pair."""
        out = [f"approximate counterpart {c.role}: {c.note}" for c in self.approximations()]
        if self.cross_generation:
            out.append(f"cross-generation: {self.reference.device} vs {self.target.device}")
        return out


@dataclass(frozen=True)
class CalibrationPair:
    """A same-vendor comparison run only to explain a cross-vendor result (CONTEXT.md).

    Example: H200 native FP8 against H200 emulated FP8. It is never reported
    as benchmark mismatch, so it is a separate type from MatchedPair.
    """

    reference: Stack
    target: Stack
    purpose: str

    def __post_init__(self) -> None:
        problems: list[str] = []
        if self.reference.vendor is not self.target.vendor:
            problems.append("a calibration compares two stacks of the same vendor")
        if not self.purpose:
            problems.append("a calibration must state which cross-vendor result it explains")
        if dict(self.reference.settings) != dict(self.target.settings):
            problems.append("workload-defining settings differ")
        if problems:
            raise MismatchedStackError("not a calibration pair:\n  - " + "\n  - ".join(problems))


def _vendor_problems(ref: Stack, tgt: Stack) -> list[str]:
    problems: list[str] = []
    if ref.vendor is not Vendor.NVIDIA:
        problems.append(f"reference must be NVIDIA (ADR 0007), got {ref.vendor.value}")
    if tgt.vendor is Vendor.NVIDIA:
        problems.append("target must be a non-NVIDIA vendor (ADR 0006); use CalibrationPair for NVIDIA vs NVIDIA")
    return problems


def _generation_problems(ref: Stack, tgt: Stack, cross_generation: bool) -> list[str]:
    same = ref.generation == tgt.generation
    if same and cross_generation:
        return [f"cross_generation is set but both stacks are generation {ref.generation!r}"]
    if not same and not cross_generation:
        return [
            f"generation differs (reference {ref.generation!r}, target {tgt.generation!r}); "
            "set cross_generation=True to compare across generations (ADR 0009)"
        ]
    return []


def _component_problems(ref: Stack, tgt: Stack, swap_roles: frozenset[str]) -> list[str]:
    problems: list[str] = []
    if dict(ref.settings) != dict(tgt.settings):
        keys = sorted(set(ref.settings) | set(tgt.settings))
        diff = [k for k in keys if ref.settings.get(k) != tgt.settings.get(k)]
        problems.append(f"workload-defining settings differ: {diff}")
    missing = ref.roles() - tgt.roles()
    if missing:
        problems.append(f"target lacks components for roles {sorted(missing)}")
    extra = tgt.roles() - ref.roles() - swap_roles
    if extra:
        problems.append(f"target has roles {sorted(extra)} not in reference and not introduced by a swap")
    for rc in ref.components:
        tc = tgt.component(rc.role)
        if tc is None or (tc.name, tc.version) == (rc.name, rc.version):
            continue
        if tc.counterpart_of != rc.name:
            problems.append(
                f"role {rc.role!r}: target {tc.name} {tc.version} is not declared a counterpart of {rc.name}"
            )
    return problems


def stack_from_dict(d: Mapping[str, object]) -> Stack:
    """Rebuild a Stack from its recorded JSON form (record.write_record)."""
    comps = tuple(
        Component(c["role"], c["name"], c["version"], c.get("counterpart_of"), bool(c.get("approximate", False)),
                  c.get("note", ""))
        for c in d["components"]  # type: ignore[union-attr]
    )
    return Stack(Vendor(d["vendor"]), str(d["device"]), str(d["generation"]), comps, dict(d["settings"]))  # type: ignore[arg-type]
