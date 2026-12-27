"""L0 probes: one matrix-engine primitive described by its numeric features (Q40).

Vendors are compared on these features, not on instruction names. A probe runs
bit-exact test cases through one primitive (an MMA, an MFMA, a Tensix matrix
operation) and records raw output bits; analysis turns the cases into
features. A feature that a probe could not determine stays None.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class RoundingMode(str, Enum):
    NEAREST_EVEN = "nearest_even"
    TOWARD_ZERO = "toward_zero"  # truncation
    DOWN = "down"
    NEAREST_AWAY = "nearest_away"


@dataclass(frozen=True)
class L0Features:
    group_width: int | None = None  # products combined before one rounding
    alignment_bits: int | None = None  # bits kept after aligning products to the largest exponent
    alignment_rounding: RoundingMode | None = None
    multiplier_bits: tuple[int, int] | None = None  # (a, b) mantissa bits used; covers Tenstorrent fidelity
    accumulator_bits: int | None = None  # mantissa bits of the accumulator
    final_rounding: RoundingMode | None = None
    subnormal_inputs_flushed: bool | None = None
    subnormal_outputs_flushed: bool | None = None


@dataclass(frozen=True)
class L0Case:
    """One bit-exact test: operands as bit patterns of the primitive's input format."""

    name: str
    a_bits: tuple[int, ...]
    b_bits: tuple[int, ...]
    c_bits: tuple[int, ...]  # initial accumulator
    purpose: str  # which feature this case discriminates


@dataclass(frozen=True)
class L0Result:
    case: L0Case
    out_bits: tuple[int, ...]


@dataclass(frozen=True)
class PrimitiveSpec:
    vendor: str
    device: str
    instruction: str  # e.g. "mma.sync.m16n8k16.f32.bf16", "v_mfma_f32_32x32x8bf16_1k", "matmul_tiles HiFi4 fp32_dest"
    input_format: str
    accumulator_format: str
    config: str = ""  # e.g. Tenstorrent math fidelity and dest accumulation


class L0Probe(Protocol):
    """Runs test cases through one primitive on real hardware (contract item 3, Q38)."""

    spec: PrimitiveSpec

    def run(self, cases: tuple[L0Case, ...]) -> tuple[L0Result, ...]: ...


class L0SuiteKind(str, Enum):
    """Separates strict bit-exact non-MMA parity probes from graded MMA boundary probes."""

    NON_MMA = "non_mma"
    MMA = "mma"


@dataclass(frozen=True)
class L0OpVerdict:
    """Comparison verdict for one L0 probe op.

    For `L0SuiteKind.NON_MMA`, `status` is strictly `"PASS"` iff `diff_elements == 0`
    (and all outputs are finite), else `"FAIL"`. For `L0SuiteKind.MMA`, `status` is
    `"GRADED"` (never failing on non-zero bit diff).
    """

    op_name: str
    suite: L0SuiteKind
    status: str  # "PASS" | "FAIL" | "GRADED"
    dtype: str
    shape: tuple[int, ...]
    elements: int
    diff_elements: int
    diff_frac: float
    bit_exact: bool
    mse: float | None
    rmse: float | None
    max_abs: float | None
    ref_sha256: str
    tgt_sha256: str
    ref_all_finite: bool = True
    tgt_all_finite: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_name": self.op_name,
            "suite": self.suite.value,
            "status": self.status,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "elements": self.elements,
            "diff_elements": self.diff_elements,
            "diff_frac": self.diff_frac,
            "bit_exact": self.bit_exact,
            "mse": self.mse,
            "rmse": self.rmse,
            "max_abs": self.max_abs,
            "ref_sha256": self.ref_sha256,
            "tgt_sha256": self.tgt_sha256,
            "ref_all_finite": self.ref_all_finite,
            "tgt_all_finite": self.tgt_all_finite,
        }


@dataclass(frozen=True)
class L0SuiteReport:
    """Two-gate L0 comparison report: strict non-MMA parity gate + graded MMA boundary."""

    non_mma_status: str  # "PASS" | "FAIL" | "SKIPPED"
    mma_status: str  # "GRADED" | "SKIPPED"
    non_mma_verdicts: tuple[L0OpVerdict, ...]
    mma_verdicts: tuple[L0OpVerdict, ...]
    failing_ops: tuple[str, ...]
    reference_dir: str = ""
    target_dir: str = ""
    reference_meta: dict[str, Any] = field(default_factory=dict)
    target_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def all_non_mma_bit_exact(self) -> bool:
        return self.non_mma_status == "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_dir": self.reference_dir,
            "target_dir": self.target_dir,
            "reference_meta": dict(self.reference_meta),
            "target_meta": dict(self.target_meta),
            "non_mma": {
                "status": self.non_mma_status,
                "failing_ops": list(self.failing_ops),
                "ops": [v.to_dict() for v in self.non_mma_verdicts],
            },
            "mma": {
                "status": self.mma_status,
                "ops": [v.to_dict() for v in self.mma_verdicts],
            },
            "non_mma_status": self.non_mma_status,
            "mma_status": self.mma_status,
            "failing_ops": list(self.failing_ops),
        }
