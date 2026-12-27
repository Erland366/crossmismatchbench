"""How one run and one comparison are recorded: write-once JSON receipts.

Layout: runs/<run_id>/record.json next to the run's Outputs artifacts.
A comparison (reference run vs target run) is recorded separately, so one
reference run serves many targets and swap steps.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from .drilldown import SiteMismatch
from .metrics import FamilyResult
from .model import ModelSpec
from .stack import Stack
from .swap import Swap
from .workload import Capture, Outputs, Workload

SCHEMA_VERSION = 1


class RunRole(str, Enum):
    REFERENCE = "reference"
    TARGET = "target"
    SELF_REPEAT = "self_repeat"


@dataclass(frozen=True)
class RunRecord:
    """One execution of one workload on one stack.

    `swaps` are the steps already applied to `stack` (provenance only; the
    stack is authoritative). `environment` is captured, never typed by hand:
    driver, ROCm/CUDA, library versions, GPU name, hostname, git commit.
    """

    run_id: str
    role: RunRole
    created_at: str
    model: ModelSpec
    stack: Stack
    workload: Workload
    capture: Capture
    swaps: tuple[Swap, ...]
    environment: Mapping[str, str]
    outputs: Outputs


@dataclass(frozen=True)
class ComparisonRecord:
    """Metric families and drill-down for one target run against its reference run."""

    comparison_id: str
    reference_run: str
    target_run: str
    approximations: tuple[str, ...]  # notes of approximate counterparts, reported with results
    families: tuple[FamilyResult, ...]
    drilldown: tuple[SiteMismatch, ...] = ()
    router: Mapping[str, float] = field(default_factory=dict)  # router agreement (MoE), not a metric family


@dataclass(frozen=True)
class ReferencePack:
    """Released NVIDIA reference outputs for one model and workload (Q47, CONTEXT.md).

    `files` maps an artifact role ("tokens", "top_k", "probe_logits",
    "step_inputs") to a path relative to the pack directory; `sha256` holds
    each file's hash. The site list and inventory it was captured with are
    named so a target can check it uses the same steps.
    """

    pack_id: str
    reference_run: str
    model: ModelSpec
    workload: Workload
    reference_stack: Stack
    site_list: str
    inventory: str
    files: Mapping[str, str]
    sha256: Mapping[str, str]


def _to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (dict, MappingProxyType)):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list, frozenset, set)):
        items = [_to_jsonable(v) for v in obj]
        return sorted(items) if isinstance(obj, (frozenset, set)) else items
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    raise TypeError(f"cannot record value of type {type(obj).__name__}: {obj!r}")


def write_record(record: RunRecord | ComparisonRecord | ReferencePack, path: Path) -> None:
    """Write a record once. Refuses to overwrite: records are immutable receipts."""
    if path.exists():
        raise FileExistsError(f"record already exists, refusing to overwrite: {path}")
    payload = {"schema_version": SCHEMA_VERSION, "kind": type(record).__name__, **_to_jsonable(record)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def read_record(path: Path) -> dict[str, Any]:
    """Load a record as plain JSON; fails on an unknown schema version."""
    payload = json.loads(path.read_text())
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {payload.get('schema_version')} != {SCHEMA_VERSION}")
    return payload


def check_target_environment(target: Mapping[str, Any], model_path: Path, device: str,
                             checkpoint_verified: bool = False) -> None:
    """Refuse to replay a target run on a different device type or checkpoint than it recorded."""
    import torch

    want = str(target["stack"]["device"]).lower()
    have = "cpu" if device == "cpu" else torch.cuda.get_device_name(torch.device(device)).lower()
    if want not in have:
        raise ValueError(f"target run is on {target['stack']['device']!r}, this device is {have!r}")
    rev = str(target["model"]["revision"])
    if not checkpoint_verified and rev not in str(Path(model_path).resolve()):
        raise ValueError(f"checkpoint path does not contain the recorded revision {rev}; pass "
                         "--checkpoint-verified after checking it is the same checkpoint")


def validate_pair(reference: Mapping[str, Any], target: Mapping[str, Any], kind: str,
                  cross_generation: bool = False, purpose: str = "") -> list[str]:
    """Check that two recorded runs may be compared as `kind` and return the labels to
    report with every result. kind: "matched" (ADR 0006/0007/0009), "self_repeat"
    (identical stacks: a noise floor) or "calibration" (same vendor)."""
    from .stack import CalibrationPair, MatchedPair, stack_from_dict

    if reference["run_id"] == target["run_id"] and reference["created_at"] == target["created_at"]:
        raise ValueError("a run cannot be compared with itself")
    rs, ts = stack_from_dict(reference["stack"]), stack_from_dict(target["stack"])
    swap_roles = frozenset(c["role"] for s in target.get("swaps", ()) for c in s.get("components", ())) - rs.roles()
    if kind == "matched":
        labels = MatchedPair(rs, ts, swap_roles, cross_generation=cross_generation).labels()
    elif kind == "calibration":
        CalibrationPair(rs, ts, purpose)
        labels = [f"calibration: {purpose}"]
    elif kind == "self_repeat":
        if reference["stack"] != target["stack"]:
            raise ValueError("self_repeat needs identical stacks")
        labels = ["self-repeat (noise floor)"]
    else:
        raise ValueError(f"unknown comparison kind {kind!r}")
    if reference["model"] != target["model"] or reference["workload"] != target["workload"]:
        raise ValueError("reference and target ran different models or workloads")
    for side_name, rec in (("reference", reference), ("target", target)):
        env = rec.get("environment") or {}
        for key, flag in (
            ("diagnostic_bf16_reduced_precision_reduction_override", "allow_bf16_reduced_precision_reduction"),
            ("diagnostic_fp16_reduced_precision_reduction_override", "allow_fp16_reduced_precision_reduction"),
        ):
            val = env.get(key)
            if val not in (None, ""):
                labels.append(
                    f"diagnostic override on {side_name}: {flag}={val} (not a deployment default)"
                )
    return labels
