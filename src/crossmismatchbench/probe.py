"""L0 probes: one matrix-engine primitive described by its numeric features (Q40).

Vendors are compared on these features, not on instruction names. A probe runs
bit-exact test cases through one primitive (an MMA, an MFMA, a Tensix matrix
operation) and records raw output bits; analysis turns the cases into
features. A feature that a probe could not determine stays None.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol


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
