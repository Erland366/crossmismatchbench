"""L0 probe through Triton `tl.dot` with a chosen AMD matrix-instruction shape (E11).

hipBLASLt runs most Llama GEMMs on MI210 with 16x16 MFMA instructions
(inventories/llama-3.1-8b/hf-mi210.kernels.json), while the inline-assembly probe
covers v_mfma_f32_32x32x8bf16_1k only. This probe computes one logical case
(A 32x16 BF16, B 16x32 BF16, C 32x32 FP32, D = A·B + C) in a single `tl.dot`,
with `matrix_instr_nonkdim` selecting 16x16 or 32x32 instructions, and reports
the matrix instructions found in the compiled assembly so every result names
the instruction that produced it. The 32x32 path is validated against the
inline-assembly capture (scripts/reproduce_l0_capture.py style) before the
16x16 path is trusted.
"""

from __future__ import annotations

import re

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _dot_case(a_ptr, b_ptr, c_ptr, d_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    rm = tl.arange(0, M)
    rn = tl.arange(0, N)
    rk = tl.arange(0, K)
    a = tl.load(a_ptr + rm[:, None] * K + rk[None, :])
    b = tl.load(b_ptr + rk[:, None] * N + rn[None, :])
    c = tl.load(c_ptr + rm[:, None] * N + rn[None, :])
    d = tl.dot(a, b, acc=c, out_dtype=tl.float32)
    tl.store(d_ptr + rm[:, None] * N + rn[None, :], d)


class TritonDotProbe:
    def __init__(self, nonkdim: int, device: str = "cuda:0") -> None:
        if not torch.version.hip:
            raise RuntimeError("matrix_instr_nonkdim selects AMD MFMA shapes; this probe needs a ROCm build")
        if nonkdim not in (16, 32):
            raise ValueError("nonkdim must be 16 or 32")
        self.nonkdim, self.device = nonkdim, device
        self.instructions: list[str] = []

    def run_bits(self, a_bits: np.ndarray, b_bits: np.ndarray, c_bits: np.ndarray, repetitions: int = 3) -> np.ndarray:
        """FP32 output bits [32, 32] for BF16 bit patterns A [32, 16], B [16, 32] and FP32 bits C [32, 32]."""
        if a_bits.shape != (32, 16) or b_bits.shape != (16, 32) or c_bits.shape != (32, 32):
            raise ValueError(f"case shapes must be A [32,16], B [16,32], C [32,32]; got "
                             f"{a_bits.shape}, {b_bits.shape}, {c_bits.shape}")
        a = torch.from_numpy(np.ascontiguousarray(a_bits.astype(np.uint16)).view(np.int16)).view(torch.bfloat16)
        b = torch.from_numpy(np.ascontiguousarray(b_bits.astype(np.uint16)).view(np.int16)).view(torch.bfloat16)
        c = torch.from_numpy(np.ascontiguousarray(c_bits.astype(np.uint32)).view(np.float32))
        a, b, c = a.to(self.device), b.to(self.device), c.to(self.device)
        outs = []
        for _ in range(repetitions):
            d = torch.empty(32, 32, dtype=torch.float32, device=self.device)
            k = _dot_case[(1,)](a, b, c, d, M=32, N=32, K=16, num_warps=1, matrix_instr_nonkdim=self.nonkdim)
            torch.cuda.synchronize()
            outs.append(d.cpu().numpy().view(np.uint32).copy())
        if any(not np.array_equal(outs[0], o) for o in outs[1:]):
            raise RuntimeError("repetitions disagree")
        self.instructions = sorted(set(re.findall(r"v_mfma_\w+", k.asm["amdgcn"])))
        return outs[0]
