---
status: proposed
---
# FP8 runs on both sides; emulated FP8 may be paired across generations

A matched stack needs the same format on both sides, so FP8 is never AMD-only. MI210 and A100 have no FP8 matrix instructions, while H200 does. We therefore run FP8 in three ways:
- **H200↔MI300X (native vs native).** This is used when MI300X is available. FNUZ against OCP FP8 is an approximate counterpart.
- **A100↔MI210 (both emulated).** This is strictly matched and isolates the vendor effect under FP8 storage.
- **H200↔MI210 (native tensor cores vs emulated).** This pair crosses generations. It is labelled an approximate counterpart.

H200 native vs H200 emulated is run as a **calibration**, to show what the FP8 tensor-core path alone contributes on NVIDIA.

Emulation uses the same pre-quantized checkpoint (weights and scales) and the same activation scaling rule, starting with W8A8 dynamic per-token. Scales are applied after the GEMM, so the emulated products of two E4M3 values are exact. The remaining difference is accumulation, plus the epilogue: the order and rounding of the scale multiplications and the cast may differ between the emulated path and the native `_scaled_mm` path.

## Consequences
- The rule from Q14 that each target is compared with the reference of its own generation becomes the default rather than a hard rule. Every cross-generation pair is labelled with its result.
- FP8 KV cache comes later, as a separate both-sides swap.
