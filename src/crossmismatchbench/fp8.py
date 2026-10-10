"""FP8 linear layers for ADR 0009: W8A8 with dynamic per-token activation scales.

Both paths compute y = (q_x · q_w^T) * s_x * s_w, with scales applied after the
GEMM, from the same FP8 (OCP E4M3) weights and weight scales:

- `EmulatedFP8Linear` (A100, MI210, or any GPU without FP8 matrix instructions):
  the FP8 values are widened to FP32 exactly, multiplied in an FP32 GEMM
  (products of two E4M3 values are exact in FP32), scaled, then cast to the
  output dtype. The remaining difference from exact arithmetic is accumulation.
- `NativeFP8Linear` (H200): torch._scaled_mm on FP8 tensor cores, scales applied
  in the epilogue. Raises where FP8 matrix instructions are unavailable.

Activations are quantized identically on both paths by `quantize_per_token`, so
the two sides see the same FP8 activations whenever their BF16 inputs match.
Which pre-quantized checkpoint supplies the weights is an open choice (Q61);
`quantize_weight_per_channel` exists for tests and for checkpoints that ship
BF16 weights only.
"""

from __future__ import annotations

import torch
from torch import nn

FP8 = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8).max)  # 448
_MIN_SCALE = 1e-12


def quantize_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token (per-row) quantization: scale = amax / 448 in FP32, q = x / scale
    rounded to E4M3. Returns q [..., K] and scale [..., 1] (FP32)."""
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) / FP8_MAX).clamp(min=_MIN_SCALE)
    q = (xf / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return q, scale


def quantize_weight_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel weight quantization, the same rule as per-token on rows of W."""
    return quantize_per_token(w)


class _FP8LinearBase(nn.Module):
    def __init__(self, weight_fp8: torch.Tensor, weight_scale: torch.Tensor, bias: torch.Tensor | None,
                 out_dtype: torch.dtype) -> None:
        super().__init__()
        if weight_fp8.dtype != FP8:
            raise TypeError(f"weights must be {FP8}, got {weight_fp8.dtype}")
        if weight_scale.shape not in ((weight_fp8.shape[0], 1), (1,), ()):
            raise ValueError(f"weight scale must be per-channel [{weight_fp8.shape[0]}, 1] or per-tensor, "
                             f"got {tuple(weight_scale.shape)}")
        self.register_buffer("weight_fp8", weight_fp8)
        self.register_buffer("weight_scale", weight_scale.float().reshape(-1, 1) if weight_scale.dim() else
                             weight_scale.float().reshape(1, 1))
        self.register_buffer("bias", bias)
        self.out_dtype = out_dtype
        self.in_features, self.out_features = weight_fp8.shape[1], weight_fp8.shape[0]

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "_FP8LinearBase":
        """Quantize an nn.Linear's weights per channel (tests, BF16-only checkpoints)."""
        q, s = quantize_weight_per_channel(linear.weight.detach())
        b = linear.bias.detach() if linear.bias is not None else None
        return cls(q, s, b, linear.weight.dtype)


class EmulatedFP8Linear(_FP8LinearBase):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, sx = quantize_per_token(x)
        acc = q.float().reshape(-1, self.in_features) @ self.weight_fp8.float().t()
        y = acc * sx.reshape(-1, 1) * self.weight_scale.t()
        y = y.reshape(*x.shape[:-1], self.out_features).to(self.out_dtype)
        return y + self.bias if self.bias is not None else y


class NativeFP8Linear(_FP8LinearBase):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, sx = quantize_per_token(x)
        q2 = q.reshape(-1, self.in_features)
        try:
            y = torch._scaled_mm(q2, self.weight_fp8.t(), scale_a=sx.reshape(-1, 1), scale_b=self.weight_scale.t(),
                                 out_dtype=self.out_dtype)
        except RuntimeError as e:
            raise RuntimeError(f"native FP8 GEMM unavailable on this device ({e}); use EmulatedFP8Linear") from e
        y = y.reshape(*x.shape[:-1], self.out_features)
        return y + self.bias if self.bias is not None else y


def swap_linears(model: nn.Module, kind: str, names: list[str] | None = None) -> list[str]:
    """Replace nn.Linear modules (all but lm_head by default) with FP8 linears quantized from
    their own weights. Returns the swapped module names. `kind` is "emulated" or "native"."""
    cls = {"emulated": EmulatedFP8Linear, "native": NativeFP8Linear}[kind]
    targets = names if names is not None else [
        n for n, m in model.named_modules() if isinstance(m, nn.Linear) and not n.endswith("lm_head")
    ]
    modules = dict(model.named_modules())
    for n in targets:
        parent_name, _, child = n.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        lin = modules[n]
        if not isinstance(lin, nn.Linear):
            raise TypeError(f"{n} is not an nn.Linear")
        setattr(parent, child, cls.from_linear(lin))
    return targets
