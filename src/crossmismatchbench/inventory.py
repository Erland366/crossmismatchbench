"""Operator inventories and the compared sites derived from two of them (ADR 0010).

An operator inventory lists what one model implementation actually runs on one
stack, and which site-list steps each operation covers. Inventories are YAML
files written by hand and checked complete by tracing a real run
(`InventoryChecker`). Where a pair can be compared is computed by
`compared_sites`, never chosen by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Protocol

import yaml

from .sites import SiteList, expand_layers


class EntryKind(str, Enum):
    COMPUTE = "compute"  # computes the steps it covers
    INTRODUCED = "introduced"  # implementation-introduced numeric operation, attached to one step


@dataclass(frozen=True)
class InventoryEntry:
    """One operation the implementation runs.

    `match` and `capture` are implementation-specific: the rule the
    completeness check uses to recognise this operation in a trace (module
    scope and ATen ops for HF, TT-NN op names for Tenstorrent), and how the
    executor captures its output. For an entry covering several steps,
    `capture` maps each exposed step to its rule.

    `exposes` lists the covered steps whose outputs the operation returns. By
    default these are the covered steps not consumed inside the operation (a
    fused QKV returns q, k and v; a fused rotary+attention returns only the
    attention output). An operation that also returns an intermediate, such as
    a router returning its logits next to its choices, lists it explicitly.
    """

    impl_op: str
    covers: tuple[str, ...]
    capturable: bool
    kind: EntryKind = EntryKind.COMPUTE
    kernel: str | None = None
    shapes: tuple[tuple[int, ...], ...] = ()
    format: str = ""
    match: Any = field(default_factory=dict)
    capture: Mapping[str, Any] = field(default_factory=dict)
    exposes: tuple[str, ...] | None = None  # covered steps whose outputs it returns; None = not consumed inside


@dataclass(frozen=True)
class OperatorInventory:
    model: str
    implementation: str
    stack_device: str
    entries: tuple[InventoryEntry, ...]
    value_preserving: tuple[str, ...] = ()

    def compute_entries(self) -> tuple[InventoryEntry, ...]:
        return tuple(e for e in self.entries if e.kind is EntryKind.COMPUTE)

    def validate_against(self, sites: SiteList) -> None:
        """Every step is covered by exactly one compute entry; fails loudly otherwise."""
        ids = set(sites.ids())
        problems: list[str] = []
        if self.model != sites.model:
            problems.append(f"inventory is for {self.model}, site list for {sites.model}")
        owner: dict[str, str] = {}
        for e in self.entries:
            unknown = [c for c in e.covers if c not in ids]
            if unknown:
                problems.append(f"{e.impl_op}: covers unknown steps {unknown}")
            if e.exposes is not None and not set(e.exposes) <= set(e.covers):
                problems.append(f"{e.impl_op}: exposes steps it does not cover")
            if e.kind is EntryKind.INTRODUCED:
                if len(e.covers) != 1:
                    problems.append(f"{e.impl_op}: an introduced op attaches to exactly one step")
                continue
            for c in e.covers:
                if c in owner:
                    problems.append(f"step {c!r} covered by both {owner[c]} and {e.impl_op}")
                owner[c] = e.impl_op
        missing = [s for s in sites.ids() if s not in owner]
        if missing:
            problems.append(f"steps not covered by any operation: {missing[:8]}{' ...' if len(missing) > 8 else ''}")
        if problems:
            raise ValueError(
                f"inventory {self.implementation} on {self.stack_device} does not fit the site list:\n  - "
                + "\n  - ".join(problems)
            )

    def exposed(self, sites: SiteList) -> frozenset[str]:
        """Steps whose output this implementation can capture: outputs of capturable
        entries that are not consumed inside the same entry."""
        consumers = sites.consumers()
        out: set[str] = set()
        for e in self.compute_entries():
            if not e.capturable:
                continue
            if e.exposes is not None:
                out.update(e.exposes)
                continue
            inside = set(e.covers)
            out.update(c for c in e.covers if not inside.issuperset(consumers[c]) or not consumers[c])
        return frozenset(out)


def _entry(d: dict[str, Any]) -> InventoryEntry:
    unknown = set(d) - {"impl_op", "covers", "capturable", "kind", "kernel", "shapes", "format", "match", "capture",
                        "exposes"}
    if unknown:
        raise ValueError(f"inventory entry {d.get('impl_op')!r} has unknown fields {sorted(unknown)}")
    return InventoryEntry(
        impl_op=d["impl_op"],
        covers=tuple(d["covers"]),
        capturable=bool(d["capturable"]),
        kind=EntryKind(d.get("kind", "compute")),
        kernel=d.get("kernel"),
        shapes=tuple(tuple(s) for s in d.get("shapes", ())),
        format=d.get("format", ""),
        match=d.get("match", {}),
        capture=d.get("capture", {}),
        exposes=tuple(d["exposes"]) if "exposes" in d else None,
    )


def load_inventory(path: Path, n_layers: int) -> OperatorInventory:
    raw = yaml.safe_load(Path(path).read_text())
    items = list(raw.get("entries", []))
    items += expand_layers(raw.get("layer_entries", []), n_layers, first_input="")
    items += list(raw.get("final_entries", []))
    return OperatorInventory(
        model=raw["model"],
        implementation=raw["implementation"],
        stack_device=raw["stack_device"],
        entries=tuple(_entry(d) for d in items),
        value_preserving=tuple(raw.get("value_preserving", ())),
    )


@dataclass(frozen=True)
class ComparedSite:
    """A step or group of consecutive steps compared for one pair.

    `outputs` are the steps whose tensors are compared (the group's outputs
    used outside it); `introduced` names implementation-introduced numeric
    operations, from either side, that act inside the group.
    """

    steps: tuple[str, ...]
    outputs: tuple[str, ...]
    introduced: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return self.steps[0] if len(self.steps) == 1 else f"{self.steps[0]}..{self.steps[-1]}"


def compared_sites(sites: SiteList, reference: OperatorInventory, target: OperatorInventory) -> tuple[ComparedSite, ...]:
    """Derive where a pair can be compared (ADR 0010).

    Every step starts as its own group. A group may not span layers. A group whose outputs are not exposed
    (capturable) on both sides is merged with the groups that consume those
    outputs, until every group ends where both sides expose a tensor. Fusion
    therefore only groups steps when the fused operation hides an
    intermediate: a fused QKV still exposes q, k and v, while a fused
    rotary+attention hides the rotary output. The model's last step must be
    exposed on both sides.
    """
    reference.validate_against(sites)
    target.validate_against(sites)
    order = {s: n for n, s in enumerate(sites.ids())}
    consumers = sites.consumers()
    exposed = reference.exposed(sites) & target.exposed(sites)

    parent = {s: s for s in order}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[max(ra, rb, key=order.__getitem__)] = min(ra, rb, key=order.__getitem__)
        return True

    changed = True
    while changed:
        changed = False
        for block in _blocks(order, find).values():
            members = set(block)
            for s in block:
                outside = [c for c in consumers[s] if c not in members]
                is_output = bool(outside) or not consumers[s]
                if not is_output or s in exposed:
                    continue
                if not consumers[s]:
                    raise ValueError(f"final step {s!r} is not capturable on both sides; nothing can be compared")
                for c in outside:
                    changed |= union(s, c)

    for block in _blocks(order, find).values():
        layers = {_layer_of(s) for s in block}
        if len(layers) > 1:
            raise ValueError(
                f"steps {block[:4]}{'...' if len(block) > 4 else ''} would form one compared site spanning "
                f"{len(layers)} layers or global steps: an uncapturable step feeds several layers (for example a "
                "rotary table used by every layer). Make that step capturable on both sides."
            )

    introduced: dict[str, list[str]] = {}
    for inv in (reference, target):
        for e in inv.entries:
            if e.kind is EntryKind.INTRODUCED:
                introduced.setdefault(find(e.covers[0]), []).append(f"{inv.implementation}:{e.impl_op}")

    out: list[ComparedSite] = []
    for root, block in sorted(_blocks(order, find).items(), key=lambda kv: order[kv[0]]):
        members = set(block)
        outputs = tuple(s for s in block if any(c not in members for c in consumers[s]) or not consumers[s])
        out.append(ComparedSite(tuple(block), outputs, tuple(introduced.get(root, ()))))
    return tuple(out)


def _layer_of(step_id: str) -> str:
    """"L3" for layer steps ("L3.attn.q"), "global" for steps outside the layers."""
    head = step_id.split(".", 1)[0]
    return head if head[:1] == "L" and head[1:].isdigit() else "global"


def _blocks(order: dict[str, int], find) -> dict[str, list[str]]:
    blocks: dict[str, list[str]] = {}
    for s in sorted(order, key=order.__getitem__):
        blocks.setdefault(find(s), []).append(s)
    return blocks


@dataclass(frozen=True)
class CheckReport:
    """Result of tracing a real run against an inventory (Q52)."""

    implementation: str
    traced_ops: int
    unmapped: tuple[str, ...]  # executed ops that match no entry and are not value-preserving
    unused_entries: tuple[str, ...]  # entries no executed op matched

    @property
    def complete(self) -> bool:
        return not self.unmapped and not self.unused_entries

    def raise_if_incomplete(self) -> None:
        if not self.complete:
            raise ValueError(
                f"inventory {self.implementation} is incomplete ({self.traced_ops} traced ops):\n"
                f"  unmapped executed ops: {list(self.unmapped)[:20]}\n"
                f"  entries never executed: {list(self.unused_entries)[:20]}"
            )


class InventoryChecker(Protocol):
    """Traces a real run of one implementation and checks its inventory is complete."""

    def check(self, inventory: OperatorInventory) -> CheckReport: ...
