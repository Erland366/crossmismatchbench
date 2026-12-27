"""Deterministic L0 probe suites separating strict non-MMA parity from graded MMA boundaries.

Top-level imports are CPU-only; PyTorch is imported lazily inside the runner
functions so capture comparison and report rendering run anywhere without GPU
or torch dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from safetensors.numpy import load_file as np_load_file
from safetensors.numpy import save_file as np_save_file

from ..probe import L0OpVerdict, L0SuiteKind, L0SuiteReport

L0_CAPTURE_JSON = "l0_capture.json"
L0_OUTPUTS_SAFETENSORS = "l0_outputs.safetensors"
L0_COMPARISON_JSON = "l0_comparison.json"
L0_REPORT_MD = "l0_report.md"

NON_MMA_OPS: tuple[str, ...] = (
    "rmsnorm",
    "silu",
    "rope_sincos",
    "softmax",
    "residual_add",
)

MMA_SHAPES: dict[str, tuple[int, int, int]] = {
    "k16_small": (32, 16, 32),
    "k4096_proj": (16, 4096, 128),
    "k14336_down": (16, 14336, 128),
}
MMA_OPS: tuple[str, ...] = tuple(MMA_SHAPES.keys())

VALID_SUITES: tuple[str, ...] = ("non_mma", "mma", "both")

_DTYPE_ALIASES: dict[str, str] = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
}

_SEED_NON_MMA = 20260401
_SEED_MMA = 20260402


def _canonical_dtype(dtype: str) -> str:
    key = dtype.strip().lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(f"unsupported dtype {dtype!r}; expected one of {sorted(set(_DTYPE_ALIASES.values()))}")
    return _DTYPE_ALIASES[key]


def _bit_dtype_name(canon_dtype: str) -> str:
    return "uint32" if canon_dtype == "fp32" else "uint16"


def _sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _bits_to_float64(bits: np.ndarray, canon_dtype: str) -> np.ndarray:
    if canon_dtype == "bf16":
        u32 = np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).astype(np.float64)
    if canon_dtype == "fp16":
        return np.ascontiguousarray(bits, dtype=np.uint16).view(np.float16).astype(np.float64)
    if canon_dtype == "fp32":
        return np.ascontiguousarray(bits, dtype=np.uint32).view(np.float32).astype(np.float64)
    raise ValueError(f"unsupported canonical dtype: {canon_dtype!r}")


def _float32_to_bits(arr_f32: np.ndarray, canon_dtype: str) -> np.ndarray:
    f32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if canon_dtype == "fp32":
        return f32.view(np.uint32).copy()
    if canon_dtype == "fp16":
        return f32.astype(np.float16).view(np.uint16).copy()
    if canon_dtype == "bf16":
        # Round-to-nearest-even from float32 to bfloat16 in pure NumPy.
        u32 = f32.view(np.uint32)
        lsb = (u32 >> np.uint32(16)) & np.uint32(1)
        rounding_bias = np.uint32(0x7FFF) + lsb
        is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
        rounded = np.where(is_nan, (u32 >> np.uint32(16)) | np.uint32(0x0040), (u32 + rounding_bias) >> np.uint32(16))
        return rounded.astype(np.uint16).copy()
    raise ValueError(f"unsupported canonical dtype: {canon_dtype!r}")


def _subnormal_patterns(canon_dtype: str, count: int) -> np.ndarray:
    """Deterministic positive & negative subnormal bit patterns for the given format."""
    if canon_dtype == "bf16":
        base = np.array([0x0001, 0x0002, 0x0010, 0x0040, 0x007F, 0x8001, 0x8010, 0x807F], dtype=np.uint16)
    elif canon_dtype == "fp16":
        base = np.array([0x0001, 0x0002, 0x0010, 0x0100, 0x03FF, 0x8001, 0x8100, 0x83FF], dtype=np.uint16)
    elif canon_dtype == "fp32":
        base = np.array(
            [0x00000001, 0x00000010, 0x00010000, 0x00400000, 0x007FFFFF, 0x80000001, 0x80010000, 0x807FFFFF],
            dtype=np.uint32,
        )
    else:
        raise ValueError(f"unsupported canonical dtype: {canon_dtype!r}")
    return np.resize(base, count).copy()


def _signed_zero_patterns(canon_dtype: str, count: int) -> np.ndarray:
    if canon_dtype == "fp32":
        base = np.array([0x00000000, 0x80000000], dtype=np.uint32)
    else:
        base = np.array([0x0000, 0x8000], dtype=np.uint16)
    return np.resize(base, count).copy()


def _half_ulp_tie_values(canon_dtype: str, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (base, delta) that land on exact half-ULP ties for round-to-nearest-even."""
    if canon_dtype == "bf16":
        # BF16 ULP at [1.0, 2.0) is 2^-7 = 1/128; half-ULP is 2^-8 = 1/256.
        a_base = np.array([1.0, 1.0078125, -1.0, -1.0078125, 2.0, 2.015625, 0.5, 0.50390625], dtype=np.float32)
        b_base = np.array(
            [2.0**-8, 2.0**-8, -(2.0**-8), -(2.0**-8), 2.0**-7, 2.0**-7, 2.0**-9, 2.0**-9],
            dtype=np.float32,
        )
    elif canon_dtype == "fp16":
        # FP16 ULP at [1.0, 2.0) is 2^-10; half-ULP is 2^-11.
        a_base = np.array([1.0, 1.0 + 2.0**-10, -1.0, -(1.0 + 2.0**-10), 2.0, 2.0 + 2.0**-9, 0.5, 0.5 + 2.0**-11], dtype=np.float32)
        b_base = np.array(
            [2.0**-11, 2.0**-11, -(2.0**-11), -(2.0**-11), 2.0**-10, 2.0**-10, 2.0**-12, 2.0**-12],
            dtype=np.float32,
        )
    else:
        # FP32 ULP at [1.0, 2.0) is 2^-23; half-ULP is 2^-24.
        a_base = np.array([1.0, 1.0 + 2.0**-23, -1.0, -(1.0 + 2.0**-23), 2.0, 2.0 + 2.0**-22, 0.5, 0.5 + 2.0**-24], dtype=np.float32)
        b_base = np.array(
            [2.0**-24, 2.0**-24, -(2.0**-24), -(2.0**-24), 2.0**-23, 2.0**-23, 2.0**-25, 2.0**-25],
            dtype=np.float32,
        )
    return np.resize(a_base, count).copy(), np.resize(b_base, count).copy()


def _torch_dtype(torch_mod: Any, canon_dtype: str) -> Any:
    return {
        "bf16": torch_mod.bfloat16,
        "fp16": torch_mod.float16,
        "fp32": torch_mod.float32,
    }[canon_dtype]


def _bits_to_torch(bits: np.ndarray, torch_mod: Any, canon_dtype: str, device: str) -> Any:
    arr = np.ascontiguousarray(bits)
    if canon_dtype == "bf16":
        t = torch_mod.from_numpy(arr.view(np.int16)).view(torch_mod.bfloat16)
    elif canon_dtype == "fp16":
        t = torch_mod.from_numpy(arr.view(np.int16)).view(torch_mod.float16)
    elif canon_dtype == "fp32":
        t = torch_mod.from_numpy(arr.view(np.int32)).view(torch_mod.float32)
    else:
        raise ValueError(f"unsupported canonical dtype: {canon_dtype!r}")
    return t.to(device=device)


def _tensor_to_bits(tensor: Any, torch_mod: Any, canon_dtype: str) -> np.ndarray:
    t_cpu = tensor.detach().to("cpu").contiguous()
    if canon_dtype in ("bf16", "fp16"):
        return t_cpu.view(torch_mod.int16).numpy().view(np.uint16).copy()
    if canon_dtype == "fp32":
        return t_cpu.view(torch_mod.int32).numpy().view(np.uint32).copy()
    raise ValueError(f"unsupported canonical dtype: {canon_dtype!r}")


def _sync_if_cuda(torch_mod: Any, device: str) -> None:
    dev = torch_mod.device(device)
    if dev.type == "cuda":
        torch_mod.cuda.synchronize(dev)


def _collect_env(torch_mod: Any, device: str) -> dict[str, Any]:
    dev = torch_mod.device(device)
    device_name = "cpu"
    if dev.type == "cuda":
        idx = 0 if dev.index is None else dev.index
        device_name = torch_mod.cuda.get_device_name(idx)
    return {
        "device": str(dev),
        "device_name": device_name,
        "torch": str(torch_mod.__version__),
        "cuda": str(torch_mod.version.cuda or ""),
        "hip": str(getattr(torch_mod.version, "hip", None) or ""),
        "python": platform.python_version(),
        "hostname": platform.node(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _record_op_output(
    suite: L0SuiteKind,
    op_name: str,
    tensor: Any,
    torch_mod: Any,
    canon_dtype: str,
) -> dict[str, Any]:
    bits = _tensor_to_bits(tensor, torch_mod, canon_dtype)
    f64 = _bits_to_float64(bits, canon_dtype)
    all_finite = bool(np.isfinite(f64).all())
    return {
        "suite": suite.value,
        "op_name": op_name,
        "tensor_key": f"{suite.value}/{op_name}",
        "dtype": canon_dtype,
        "bit_dtype": _bit_dtype_name(canon_dtype),
        "shape": [int(d) for d in bits.shape],
        "elements": int(bits.size),
        "sha256": _sha256_bytes(bits),
        "all_finite": all_finite,
        "bits": bits,
    }


def _ensure_empty_out_dir(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"output path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"refusing to overwrite non-empty directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _write_capture_bundle(
    out_dir: Path,
    *,
    suite: str,
    suites_run: list[str],
    device: str,
    canon_dtype: str,
    environment: Mapping[str, Any],
    ops_with_bits: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    out_dir = _ensure_empty_out_dir(out_dir)
    tensors: dict[str, np.ndarray] = {}
    ops_meta: dict[str, dict[str, Any]] = {}
    for key, rec in ops_with_bits.items():
        tensor_key = str(rec["tensor_key"])
        tensors[tensor_key] = np.ascontiguousarray(rec["bits"])
        ops_meta[tensor_key] = {k: v for k, v in rec.items() if k != "bits"}

    np_save_file(tensors, str(out_dir / L0_OUTPUTS_SAFETENSORS))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "suite": suite,
        "suites_run": list(suites_run),
        "device": str(device),
        "dtype": canon_dtype,
        "environment": dict(environment),
        "ops": ops_meta,
    }
    (out_dir / L0_CAPTURE_JSON).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _build_edge_matrix_bits(
    rng: np.random.Generator,
    rows: int,
    cols: int,
    canon_dtype: str,
    *,
    large_scale: float = 128.0,
    small_scale: float = 1e-4,
) -> np.ndarray:
    """Build a `[rows, cols]` bit array mixing normal inputs and numeric edge cases.

    Last 4 rows exercise signed zeros, subnormals, wide dynamic range, and exact
    half-ULP tie values; earlier rows cover normal + negative + varied-scale values.
    """
    assert rows >= 8
    mat = np.zeros((rows, cols), dtype=np.float32)
    mat[0:4] = rng.standard_normal((4, cols)).astype(np.float32)
    mat[4:6] = (rng.standard_normal((2, cols)) * 0.05).astype(np.float32)
    mat[6 : rows - 4] = (rng.standard_normal((rows - 10, cols)) * 4.0 - 1.5).astype(np.float32)

    # Dynamic range row: alternating large and small magnitudes with both signs.
    dyn = np.resize(
        np.array([large_scale, -large_scale, small_scale, -small_scale, 1.0, -1.0, 16.0, -0.01], dtype=np.float32),
        cols,
    )
    mat[rows - 2] = dyn

    # Tie row: exact half-ULP tie base values.
    tie_a, tie_b = _half_ulp_tie_values(canon_dtype, cols)
    mat[rows - 1] = tie_a + tie_b

    bits = _float32_to_bits(mat, canon_dtype)
    bits[rows - 4] = _signed_zero_patterns(canon_dtype, cols)
    bits[rows - 3] = _subnormal_patterns(canon_dtype, cols)
    return bits


def _rotate_half(x: Any, torch_mod: Any) -> Any:
    half = x.shape[-1] // 2
    return torch_mod.cat((-x[..., half:], x[..., :half]), dim=-1)


def run_l0_non_mma_suite(
    device: str = "cuda:0",
    dtype: str = "bf16",
    *,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the 5 deterministic non-MMA L0 primitives on `device` in `dtype`.

    Primitives:
      1. `rmsnorm`: BF16/target input & weight, FP32 variance + rsqrt, cast to target dtype
      2. `silu`: SwiGLU `F.silu(g) * u`
      3. `rope_sincos`: FP32 cos/sin rotary table cast to target dtype + `rotate_half` application
      4. `softmax`: FP32 softmax cast to target dtype across narrow & wide logit spreads
      5. `residual_add`: target-dtype residual addition `a + b`
    """
    import torch
    import torch.nn.functional as F

    canon_dtype = _canonical_dtype(dtype)
    tdtype = _torch_dtype(torch, canon_dtype)
    rng = np.random.Generator(np.random.PCG64(_SEED_NON_MMA))
    env = _collect_env(torch, device)

    ops: dict[str, dict[str, Any]] = {}

    with torch.no_grad():
        # 1. rmsnorm: [16, 128], FP32 variance + rsqrt, cast to target dtype * weight
        x_bits = _build_edge_matrix_bits(rng, 16, 128, canon_dtype, large_scale=64.0, small_scale=1e-4)
        w_f32 = (1.0 + 0.25 * rng.standard_normal(128)).astype(np.float32)
        w_f32[:4] = np.array([0.0, -1.0, 0.5, 1.5], dtype=np.float32)
        w_bits = _float32_to_bits(w_f32, canon_dtype)
        x_t = _bits_to_torch(x_bits, torch, canon_dtype, device)
        w_t = _bits_to_torch(w_bits, torch, canon_dtype, device)
        x_f32 = x_t.to(torch.float32)
        var = x_f32.pow(2).mean(dim=-1, keepdim=True)
        rms_out = (x_f32 * torch.rsqrt(var + 1e-5)).to(tdtype) * w_t
        _sync_if_cuda(torch, device)
        ops["rmsnorm"] = _record_op_output(L0SuiteKind.NON_MMA, "rmsnorm", rms_out, torch, canon_dtype)

        # 2. silu: SwiGLU F.silu(g) * u on [16, 128]
        silu_large = 24.0 if canon_dtype == "fp16" else 64.0
        g_bits = _build_edge_matrix_bits(rng, 16, 128, canon_dtype, large_scale=silu_large, small_scale=1e-4)
        u_bits = _build_edge_matrix_bits(rng, 16, 128, canon_dtype, large_scale=8.0, small_scale=1e-4)
        g_t = _bits_to_torch(g_bits, torch, canon_dtype, device)
        u_t = _bits_to_torch(u_bits, torch, canon_dtype, device)
        silu_out = F.silu(g_t) * u_t
        _sync_if_cuda(torch, device)
        ops["silu"] = _record_op_output(L0SuiteKind.NON_MMA, "silu", silu_out, torch, canon_dtype)

        # 3. rope_sincos: cos/sin table (theta=500000.0) + rotate_half on [2, 4, 16, 64]
        head_dim = 64
        seq_len = 16
        q_mat = _build_edge_matrix_bits(rng, 2 * 4 * seq_len, head_dim, canon_dtype, large_scale=32.0, small_scale=1e-4)
        q_bits = q_mat.reshape(2, 4, seq_len, head_dim)
        # Put unit probes in head 0 so raw cos and sin table bits are directly exposed in the output.
        unit_half = np.zeros((seq_len, head_dim), dtype=np.float32)
        unit_half[:, : head_dim // 2] = 1.0
        q_bits[0, 0] = _float32_to_bits(unit_half, canon_dtype)
        q_t = _bits_to_torch(q_bits, torch, canon_dtype, device)

        pos_np = np.array(
            [0, 1, 2, 3, 7, 15, 31, 64, 127, 256, 512, 1024, 4096, 16384, 32768, 131071],
            dtype=np.float32,
        )
        positions = torch.from_numpy(pos_np).to(device=device, dtype=torch.float32)
        inv_freq = 1.0 / (500000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(tdtype).unsqueeze(0).unsqueeze(0)
        sin = emb.sin().to(tdtype).unsqueeze(0).unsqueeze(0)
        rope_out = (q_t * cos) + (_rotate_half(q_t, torch) * sin)
        _sync_if_cuda(torch, device)
        ops["rope_sincos"] = _record_op_output(L0SuiteKind.NON_MMA, "rope_sincos", rope_out, torch, canon_dtype)

        # 4. softmax: FP32 softmax cast to target dtype across narrow & wide spreads [16, 128]
        sm_f32 = np.zeros((16, 128), dtype=np.float32)
        sm_f32[0:2] = (rng.standard_normal((2, 128)) * 0.01).astype(np.float32)
        sm_f32[2:4] = (rng.standard_normal((2, 128)) * 0.25).astype(np.float32)
        sm_f32[4:6] = rng.standard_normal((2, 128)).astype(np.float32)
        sm_f32[6:8] = (rng.standard_normal((2, 128)) * 10.0).astype(np.float32)
        sm_f32[8:10] = (rng.standard_normal((2, 128)) * 40.0).astype(np.float32)
        sm_f32[10] = -5.0  # exact uniform tie
        sm_f32[11] = -20.0
        sm_f32[11, [0, 17, 63, 127]] = 12.0  # exact multi-way top tie
        sm_f32[14] = np.resize(np.array([80.0, -80.0, 0.5, -0.5, 1e-4, -1e-4, 12.0, -12.0], dtype=np.float32), 128)
        tie_a, tie_b = _half_ulp_tie_values(canon_dtype, 128)
        sm_f32[15] = tie_a + tie_b
        sm_bits = _float32_to_bits(sm_f32, canon_dtype)
        sm_bits[12] = _signed_zero_patterns(canon_dtype, 128)
        sm_bits[13] = _subnormal_patterns(canon_dtype, 128)
        sm_t = _bits_to_torch(sm_bits, torch, canon_dtype, device)
        sm_out = torch.softmax(sm_t.to(torch.float32), dim=-1).to(tdtype)
        _sync_if_cuda(torch, device)
        ops["softmax"] = _record_op_output(L0SuiteKind.NON_MMA, "softmax", sm_out, torch, canon_dtype)

        # 5. residual_add: target-dtype addition a + b on [16, 128]
        a_bits = _build_edge_matrix_bits(rng, 16, 128, canon_dtype, large_scale=256.0, small_scale=1e-4)
        b_bits = _build_edge_matrix_bits(rng, 16, 128, canon_dtype, large_scale=1e-2, small_scale=1e-4)
        # Row 15 specifically tests exact half-ULP tie addition (base + half_ulp).
        ra_tie, rb_tie = _half_ulp_tie_values(canon_dtype, 128)
        a_bits[15] = _float32_to_bits(ra_tie, canon_dtype)
        b_bits[15] = _float32_to_bits(rb_tie, canon_dtype)
        a_t = _bits_to_torch(a_bits, torch, canon_dtype, device)
        b_t = _bits_to_torch(b_bits, torch, canon_dtype, device)
        res_out = a_t + b_t
        _sync_if_cuda(torch, device)
        ops["residual_add"] = _record_op_output(L0SuiteKind.NON_MMA, "residual_add", res_out, torch, canon_dtype)

    result: dict[str, Any] = {
        "suite": L0SuiteKind.NON_MMA.value,
        "device": str(device),
        "dtype": canon_dtype,
        "seed": _SEED_NON_MMA,
        "environment": env,
        "ops": ops,
    }
    if out_dir is not None:
        _write_capture_bundle(
            out_dir,
            suite=L0SuiteKind.NON_MMA.value,
            suites_run=[L0SuiteKind.NON_MMA.value],
            device=device,
            canon_dtype=canon_dtype,
            environment=env,
            ops_with_bits=ops,
        )
    return result


def run_l0_mma_suite(
    device: str = "cuda:0",
    dtype: str = "bf16",
    *,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the 3 deterministic MMA GEMM L0 shapes representing Llama-3.1-8B regimes."""
    import torch

    canon_dtype = _canonical_dtype(dtype)
    rng = np.random.Generator(np.random.PCG64(_SEED_MMA))
    env = _collect_env(torch, device)

    ops: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for name, (m, k, n) in MMA_SHAPES.items():
            scale = 1.0 / math.sqrt(float(k))
            a_f32 = (rng.standard_normal((m, k)) * scale).astype(np.float32)
            b_f32 = (rng.standard_normal((k, n)) * scale).astype(np.float32)
            # Row 0 mixes wider-magnitude cancellation terms to exercise MMA accumulator alignment.
            pattern = np.resize(np.array([4.0, -4.0, 0.25, -0.25, 0.0625, -0.0625, 1.0, -1.0], dtype=np.float32), k)
            a_f32[0] = pattern * scale
            a_bits = _float32_to_bits(a_f32, canon_dtype)
            b_bits = _float32_to_bits(b_f32, canon_dtype)
            a_t = _bits_to_torch(a_bits, torch, canon_dtype, device)
            b_t = _bits_to_torch(b_bits, torch, canon_dtype, device)
            out_t = torch.matmul(a_t, b_t)
            _sync_if_cuda(torch, device)
            ops[name] = _record_op_output(L0SuiteKind.MMA, name, out_t, torch, canon_dtype)

    result: dict[str, Any] = {
        "suite": L0SuiteKind.MMA.value,
        "device": str(device),
        "dtype": canon_dtype,
        "seed": _SEED_MMA,
        "environment": env,
        "ops": ops,
    }
    if out_dir is not None:
        _write_capture_bundle(
            out_dir,
            suite=L0SuiteKind.MMA.value,
            suites_run=[L0SuiteKind.MMA.value],
            device=device,
            canon_dtype=canon_dtype,
            environment=env,
            ops_with_bits=ops,
        )
    return result


def run_l0_suite(
    out_dir: Path,
    *,
    suite: str = "both",
    device: str = "cuda:0",
    dtype: str = "bf16",
) -> dict[str, Any]:
    """Run `"non_mma"`, `"mma"`, or `"both"`, saving `l0_capture.json` and `l0_outputs.safetensors`."""
    if suite not in VALID_SUITES:
        raise ValueError(f"invalid suite {suite!r}; expected one of {VALID_SUITES}")
    canon_dtype = _canonical_dtype(dtype)
    out_path = _ensure_empty_out_dir(Path(out_dir))

    suites_run: list[str] = []
    combined_ops: dict[str, dict[str, Any]] = {}
    env: dict[str, Any] = {}

    if suite in ("non_mma", "both"):
        res_non_mma = run_l0_non_mma_suite(device=device, dtype=canon_dtype)
        suites_run.append(L0SuiteKind.NON_MMA.value)
        env = res_non_mma["environment"]
        for op_name, rec in res_non_mma["ops"].items():
            combined_ops[f"{L0SuiteKind.NON_MMA.value}/{op_name}"] = rec

    if suite in ("mma", "both"):
        res_mma = run_l0_mma_suite(device=device, dtype=canon_dtype)
        suites_run.append(L0SuiteKind.MMA.value)
        if not env:
            env = res_mma["environment"]
        for op_name, rec in res_mma["ops"].items():
            combined_ops[f"{L0SuiteKind.MMA.value}/{op_name}"] = rec

    return _write_capture_bundle(
        out_path,
        suite=suite,
        suites_run=suites_run,
        device=device,
        canon_dtype=canon_dtype,
        environment=env,
        ops_with_bits=combined_ops,
    )


def _load_capture_dir(cap_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    cap_dir = Path(cap_dir)
    manifest_path = cap_dir / L0_CAPTURE_JSON
    tensors_path = cap_dir / L0_OUTPUTS_SAFETENSORS
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing {L0_CAPTURE_JSON} in {cap_dir}")
    if not tensors_path.is_file():
        raise FileNotFoundError(f"missing {L0_OUTPUTS_SAFETENSORS} in {cap_dir}")

    manifest = json.loads(manifest_path.read_text())
    tensors = np_load_file(str(tensors_path))

    ops_meta = manifest.get("ops") or {}
    if set(ops_meta.keys()) != set(tensors.keys()):
        raise ValueError(
            f"manifest ops and safetensors keys differ in {cap_dir}: "
            f"manifest={sorted(ops_meta.keys())}, tensors={sorted(tensors.keys())}"
        )

    for key, meta in ops_meta.items():
        actual_sha = _sha256_bytes(tensors[key])
        expected_sha = str(meta.get("sha256", ""))
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 checksum mismatch for {key!r} in {cap_dir}: "
                f"expected {expected_sha}, got {actual_sha}"
            )
    return manifest, tensors


def _compare_one_op(
    suite_kind: L0SuiteKind,
    op_name: str,
    ref_meta: Mapping[str, Any],
    tgt_meta: Mapping[str, Any],
    ref_bits: np.ndarray,
    tgt_bits: np.ndarray,
) -> L0OpVerdict:
    ref_dtype = _canonical_dtype(str(ref_meta["dtype"]))
    tgt_dtype = _canonical_dtype(str(tgt_meta["dtype"]))
    if ref_dtype != tgt_dtype:
        raise ValueError(f"dtype mismatch for {op_name!r}: reference={ref_dtype} vs target={tgt_dtype}")
    if ref_bits.shape != tgt_bits.shape:
        raise ValueError(f"shape mismatch for {op_name!r}: reference={ref_bits.shape} vs target={tgt_bits.shape}")
    if ref_bits.dtype != tgt_bits.dtype:
        raise ValueError(f"bit dtype mismatch for {op_name!r}: reference={ref_bits.dtype} vs target={tgt_bits.dtype}")

    elements = int(ref_bits.size)
    diff_elements = int(np.count_nonzero(ref_bits != tgt_bits))
    diff_frac = float(diff_elements / elements) if elements else 0.0
    bit_exact = diff_elements == 0

    ref_f64 = _bits_to_float64(ref_bits, ref_dtype)
    tgt_f64 = _bits_to_float64(tgt_bits, tgt_dtype)
    ref_finite = bool(np.isfinite(ref_f64).all())
    tgt_finite = bool(np.isfinite(tgt_f64).all())

    if ref_finite and tgt_finite:
        delta = tgt_f64 - ref_f64
        mse: float | None = float(np.mean(delta * delta)) if elements else 0.0
        rmse: float | None = float(math.sqrt(mse))
        max_abs: float | None = float(np.max(np.abs(delta))) if elements else 0.0
    else:
        mse = None
        rmse = None
        max_abs = None

    if suite_kind is L0SuiteKind.NON_MMA:
        status = "PASS" if (bit_exact and ref_finite and tgt_finite) else "FAIL"
    else:
        status = "GRADED"

    return L0OpVerdict(
        op_name=op_name,
        suite=suite_kind,
        status=status,
        dtype=ref_dtype,
        shape=tuple(int(d) for d in ref_bits.shape),
        elements=elements,
        diff_elements=diff_elements,
        diff_frac=diff_frac,
        bit_exact=bit_exact,
        mse=mse,
        rmse=rmse,
        max_abs=max_abs,
        ref_sha256=str(ref_meta["sha256"]),
        tgt_sha256=str(tgt_meta["sha256"]),
        ref_all_finite=ref_finite,
        tgt_all_finite=tgt_finite,
    )


def compare_l0_captures(
    ref_dir: Path,
    tgt_dir: Path,
    *,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """CPU-only comparison of two L0 capture directories.

    - `non_mma` ops use a strict zero-tolerance bit-exact PASS/FAIL gate.
    - `mma` ops produce a graded numerical boundary report (`status="GRADED"`).
    """
    ref_path = Path(ref_dir)
    tgt_path = Path(tgt_dir)
    ref_manifest, ref_tensors = _load_capture_dir(ref_path)
    tgt_manifest, tgt_tensors = _load_capture_dir(tgt_path)

    ref_ops = ref_manifest.get("ops") or {}
    tgt_ops = tgt_manifest.get("ops") or {}
    if set(ref_ops.keys()) != set(tgt_ops.keys()):
        raise ValueError(
            "L0 capture op sets differ between reference and target: "
            f"only_in_ref={sorted(set(ref_ops) - set(tgt_ops))}, "
            f"only_in_tgt={sorted(set(tgt_ops) - set(ref_ops))}"
        )

    non_mma_verdicts: list[L0OpVerdict] = []
    mma_verdicts: list[L0OpVerdict] = []

    ordered_non_mma = [f"{L0SuiteKind.NON_MMA.value}/{op}" for op in NON_MMA_OPS if f"{L0SuiteKind.NON_MMA.value}/{op}" in ref_ops]
    extra_non_mma = sorted(k for k in ref_ops if ref_ops[k].get("suite") == L0SuiteKind.NON_MMA.value and k not in ordered_non_mma)
    for key in ordered_non_mma + extra_non_mma:
        meta = ref_ops[key]
        verdict = _compare_one_op(
            L0SuiteKind.NON_MMA,
            str(meta["op_name"]),
            meta,
            tgt_ops[key],
            ref_tensors[key],
            tgt_tensors[key],
        )
        non_mma_verdicts.append(verdict)

    ordered_mma = [f"{L0SuiteKind.MMA.value}/{op}" for op in MMA_OPS if f"{L0SuiteKind.MMA.value}/{op}" in ref_ops]
    extra_mma = sorted(k for k in ref_ops if ref_ops[k].get("suite") == L0SuiteKind.MMA.value and k not in ordered_mma)
    for key in ordered_mma + extra_mma:
        meta = ref_ops[key]
        verdict = _compare_one_op(
            L0SuiteKind.MMA,
            str(meta["op_name"]),
            meta,
            tgt_ops[key],
            ref_tensors[key],
            tgt_tensors[key],
        )
        mma_verdicts.append(verdict)

    failing_ops = tuple(v.op_name for v in non_mma_verdicts if v.status != "PASS")
    if not non_mma_verdicts:
        non_mma_status = "SKIPPED"
    elif not failing_ops:
        non_mma_status = "PASS"
    else:
        non_mma_status = "FAIL"

    mma_status = "GRADED" if mma_verdicts else "SKIPPED"

    report = L0SuiteReport(
        non_mma_status=non_mma_status,
        mma_status=mma_status,
        non_mma_verdicts=tuple(non_mma_verdicts),
        mma_verdicts=tuple(mma_verdicts),
        failing_ops=failing_ops,
        reference_dir=str(ref_path),
        target_dir=str(tgt_path),
        reference_meta={
            "device": ref_manifest.get("device", ""),
            "dtype": ref_manifest.get("dtype", ""),
            "environment": ref_manifest.get("environment", {}),
        },
        target_meta={
            "device": tgt_manifest.get("device", ""),
            "dtype": tgt_manifest.get("dtype", ""),
            "environment": tgt_manifest.get("environment", {}),
        },
    )
    comparison = report.to_dict()

    if out_dir is not None:
        out_path = _ensure_empty_out_dir(Path(out_dir))
        (out_path / L0_COMPARISON_JSON).write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
        (out_path / L0_REPORT_MD).write_text(render_l0_markdown(comparison) + "\n")

    return comparison


def _as_comparison_dict(comparison: L0SuiteReport | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(comparison, L0SuiteReport):
        return comparison.to_dict()
    return comparison


def _fmt_num(val: float | None) -> str:
    if val is None:
        return "nonfinite"
    if val == 0.0:
        return "0"
    return f"{val:.4g}"


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.4f}%"


def _env_label(meta: Mapping[str, Any]) -> str:
    env = meta.get("environment") or {}
    dev_name = str(env.get("device_name") or meta.get("device") or "unknown")
    dtype = str(meta.get("dtype") or "unknown")
    return f"{dev_name} ({dtype})"


def render_l0_markdown(comparison: L0SuiteReport | Mapping[str, Any]) -> str:
    """Render a concise two-gate Markdown report for an L0 capture comparison."""
    data = _as_comparison_dict(comparison)
    non_mma = data.get("non_mma") or {}
    mma = data.get("mma") or {}
    non_mma_status = str(non_mma.get("status", data.get("non_mma_status", "SKIPPED")))
    mma_status = str(mma.get("status", data.get("mma_status", "SKIPPED")))
    failing_ops = list(non_mma.get("failing_ops", data.get("failing_ops", [])))
    non_mma_ops = list(non_mma.get("ops") or [])
    mma_ops = list(mma.get("ops") or [])

    fail_note = f" (failing: {', '.join(f'`{op}`' for op in failing_ops)})" if failing_ops else ""
    lines = [
        "# CrossMismatchBench L0 Probe Comparison Report",
        "",
        f"> - **Non-MMA Parity Gate:** **{non_mma_status}**{fail_note}",
        f"> - **MMA Boundary (Graded):** **{mma_status}** ({len(mma_ops)} shape(s))",
        f"> - **Reference:** `{data.get('reference_dir', '')}` — {_env_label(data.get('reference_meta') or {})}",
        f"> - **Target:** `{data.get('target_dir', '')}` — {_env_label(data.get('target_meta') or {})}",
        "",
        "## Gate 1: Non-MMA Parity Gate (Zero-Tolerance Bit-Exact)",
        "",
    ]

    if not non_mma_ops:
        lines.extend(["_No non-MMA L0 ops were recorded in this capture pair._", ""])
    else:
        lines.extend(
            [
                "| Op | Status | Shape | Dtype | Diff Elements | Diff (%) | MSE | Max Abs | Ref SHA-256 | Tgt SHA-256 |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for op in non_mma_ops:
            shape_s = "x".join(str(d) for d in op["shape"])
            diff_s = f"{op['diff_elements']}/{op['elements']}"
            lines.append(
                f"| `{op['op_name']}` | **{op['status']}** | `{shape_s}` | `{op['dtype']}` | "
                f"{diff_s} | {_fmt_pct(float(op['diff_frac']))} | {_fmt_num(op.get('mse'))} | "
                f"{_fmt_num(op.get('max_abs'))} | `{str(op['ref_sha256'])[:12]}` | `{str(op['tgt_sha256'])[:12]}` |"
            )
        lines.append("")

    lines.extend(["## Gate 2: MMA Boundary (Graded)", ""])
    if not mma_ops:
        lines.extend(["_No MMA L0 shapes were recorded in this capture pair._", ""])
    else:
        lines.extend(
            [
                "_MMA differences reflect hardware matrix-engine rounding boundaries and are graded rather than pass/fail._",
                "",
                "| Shape ID | Status | Shape | Dtype | Diff Elements | Diff (%) | MSE | RMSE | Max Abs | Ref SHA-256 | Tgt SHA-256 |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for op in mma_ops:
            shape_s = "x".join(str(d) for d in op["shape"])
            diff_s = f"{op['diff_elements']}/{op['elements']}"
            lines.append(
                f"| `{op['op_name']}` | {op['status']} | `{shape_s}` | `{op['dtype']}` | "
                f"{diff_s} | {_fmt_pct(float(op['diff_frac']))} | {_fmt_num(op.get('mse'))} | "
                f"{_fmt_num(op.get('rmse'))} | {_fmt_num(op.get('max_abs'))} | "
                f"`{str(op['ref_sha256'])[:12]}` | `{str(op['tgt_sha256'])[:12]}` |"
            )
        lines.append("")

    return "\n".join(lines)


def render_l0_terminal(comparison: L0SuiteReport | Mapping[str, Any]) -> str:
    """Render a concise plain-text two-gate summary for stdout."""
    data = _as_comparison_dict(comparison)
    non_mma = data.get("non_mma") or {}
    mma = data.get("mma") or {}
    non_mma_status = str(non_mma.get("status", data.get("non_mma_status", "SKIPPED")))
    mma_status = str(mma.get("status", data.get("mma_status", "SKIPPED")))
    failing_ops = list(non_mma.get("failing_ops", data.get("failing_ops", [])))
    non_mma_ops = list(non_mma.get("ops") or [])
    mma_ops = list(mma.get("ops") or [])

    lines = [
        "CrossMismatchBench L0 Probe Comparison",
        f"Reference: {_env_label(data.get('reference_meta') or {})} [{data.get('reference_dir', '')}]",
        f"Target:    {_env_label(data.get('target_meta') or {})} [{data.get('target_dir', '')}]",
    ]

    if not non_mma_ops:
        lines.append("Non-MMA Parity Gate: SKIPPED")
    else:
        passed = sum(1 for op in non_mma_ops if op.get("status") == "PASS")
        suffix = f" ({passed}/{len(non_mma_ops)} bit-exact)"
        if failing_ops:
            suffix += f" failing={','.join(failing_ops)}"
        lines.append(f"Non-MMA Parity Gate: {non_mma_status}{suffix}")
        for op in non_mma_ops:
            lines.append(
                f"  - {op['op_name']:14s} {op['status']:4s} "
                f"diff={op['diff_elements']}/{op['elements']} ({_fmt_pct(float(op['diff_frac']))}) "
                f"mse={_fmt_num(op.get('mse'))} max_abs={_fmt_num(op.get('max_abs'))}"
            )

    if not mma_ops:
        lines.append("MMA Boundary (Graded): SKIPPED")
    else:
        lines.append(f"MMA Boundary (Graded): {mma_status} ({len(mma_ops)} shape(s))")
        for op in mma_ops:
            lines.append(
                f"  - {op['op_name']:14s} {op['status']:6s} "
                f"diff={op['diff_elements']}/{op['elements']} ({_fmt_pct(float(op['diff_frac']))}) "
                f"mse={_fmt_num(op.get('mse'))} rmse={_fmt_num(op.get('rmse'))} max_abs={_fmt_num(op.get('max_abs'))}"
            )

    return "\n".join(lines)
