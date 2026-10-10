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

    `generation` pairs each AMD target with the NVIDIA reference of its own
    hardware generation (A100<->MI210, H200<->MI300X). `settings` are the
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
    Construction validates the pair and raises MismatchedStackError otherwise.
    """

    reference: Stack
    target: Stack
    swap_roles: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        problems = _matched_stack_problems(self.reference, self.target, self.swap_roles)
        if problems:
            raise MismatchedStackError("not a matched stack:\n  - " + "\n  - ".join(problems))

    def approximations(self) -> list[Component]:
        """Approximate counterparts, to be reported next to every result."""
        return [c for c in self.target.components if c.approximate]


def _matched_stack_problems(ref: Stack, tgt: Stack, swap_roles: frozenset[str]) -> list[str]:
    problems: list[str] = []
    if ref.vendor is not Vendor.NVIDIA:
        problems.append(f"reference must be NVIDIA (ADR 0007), got {ref.vendor.value}")
    if tgt.vendor is Vendor.NVIDIA:
        problems.append("target must be a non-NVIDIA vendor (ADR 0006)")
    if ref.generation != tgt.generation:
        problems.append(f"generation differs: reference {ref.generation!r}, target {tgt.generation!r}")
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
