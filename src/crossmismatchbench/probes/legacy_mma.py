"""L0 probe backed by the earlier inline-assembly MMA/MFMA probes (E11).

The bit-exact kernels, fragment packing and case sets live in the earlier
project `amd_nvidia_mismatch_mma_ptx` (Triton inline PTX `mma.sync` on NVIDIA,
inline `v_mfma_f32_32x32x8bf16_1k` on AMD). This adapter calls them through the
L0Probe interface instead of copying them; the earlier project's `src`
directory must be passed explicitly. One case is a logical 32x16 BF16 A, a
16x32 BF16 B and a 32x32 FP32 accumulator; the output is the 32x32 FP32 result.
A full port into this repository is a follow-up.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..probe import L0Case, L0Result, PrimitiveSpec

PROVIDERS = {
    "amd": "triton-inline-amdgcn-mfma",
    "nvidia": "triton-inline-ptx-mma",
}


def _legacy(src: Path) -> Any:
    src = Path(src).resolve()
    if not (src / "amd_nvidia_mismatch" / "mma_inline_asm.py").exists():
        raise FileNotFoundError(f"{src} does not contain amd_nvidia_mismatch/mma_inline_asm.py")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return importlib.import_module("amd_nvidia_mismatch.mma_inline_asm")


class LegacyMMAProbe:
    """Runs cases through one vendor's matrix instruction via the earlier kernels."""

    def __init__(self, legacy_src: Path, vendor: str, repetitions: int = 3) -> None:
        if vendor not in PROVIDERS:
            raise ValueError(f"vendor must be one of {sorted(PROVIDERS)}")
        self.mod = _legacy(legacy_src)
        self.tspec = self.mod.target_spec(PROVIDERS[vendor])
        self.repetitions = repetitions
        import torch

        name = torch.cuda.get_device_name(0)
        instr = "v_mfma_f32_32x32x8bf16_1k x2" if vendor == "amd" else "mma.sync.m16n8k16.f32.bf16.bf16.f32"
        self.spec = PrimitiveSpec(vendor, name, instr, "bf16", "fp32", config="logical 32x32x16")
        triton, tl = self.mod._load_triton()
        self._torch = torch
        self._kernel = (self.mod._make_amd_matrix_kernel(triton, tl) if vendor == "amd"
                        else self.mod._make_nvidia_matrix_kernel(triton, tl, self.tspec))

    def run_legacy_case(self, case: dict[str, Any]) -> np.ndarray:
        """Run one case in the earlier project's dict form; returns FP32 output bits [32, 32].
        Raises if repetitions disagree."""
        _, logical, _, _, hashes = self.mod._run_matrix_case(self._torch, self._kernel, self.tspec, case, self.repetitions)
        if len(set(hashes)) != 1:
            raise RuntimeError(f"{case.get('case_id')}: repetitions disagree")
        return self.mod.float32_to_bits(logical).reshape(32, 32)

    def run(self, cases: tuple[L0Case, ...]) -> tuple[L0Result, ...]:
        out = []
        for c in cases:
            legacy = {
                "case_id": c.name,
                "a_bf16_bits": np.asarray(c.a_bits, np.uint16).reshape(32, 16),
                "b_bf16_bits": np.asarray(c.b_bits, np.uint16).reshape(16, 32),
                "accumulator_f32_bits": np.asarray(c.c_bits, np.uint32).reshape(32, 32),
            }
            out.append(L0Result(c, tuple(int(x) for x in self.run_legacy_case(legacy).reshape(-1))))
        return tuple(out)


def legacy_cases(legacy_src: Path, case_set: Path, phase: str = "features") -> list[dict[str, Any]]:
    """The earlier project's expanded case dicts for one case-set file and phase."""
    return list(_legacy(legacy_src).load_case_set(case_set, phase=phase)["cases"])


def output_sha256(legacy_src: Path, bits: np.ndarray) -> str:
    """The earlier project's hash of an output, to compare with its recorded captures."""
    return _legacy(legacy_src)._array_sha256(np.asarray(bits, np.uint32))
