"""The five metric families, router agreement, fragility and the noise floor.

Definitions follow the ICLR paper's appendix "Metric definitions"
(docs/prior_work/iclr2027_source/sections/metric_definitions.tex) and its
comparison code (~/erland/deadline_runs/compare.py): differences, softmax and
KL in float64, top-K from the saved logits with torch.topk on CPU for both
sides, K = 5. Where full logits are not saved, `topk_case_stats` uses each
execution's own argmax and native top-5 call, as the ICLR text specifies.
Router agreement uses the router's actual selections (ICLR text), not a
re-ranking of its logits. Per-case sums are kept so pooled values and case-level paired
bootstrap intervals can be computed afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Protocol, Sequence

import numpy as np
import torch

from .levels import Level

if TYPE_CHECKING:
    from .workload import Outputs

TOP_K = 5


class MetricFamily(str, Enum):
    BITWISE = "bitwise"
    VALUES = "values"
    TOP_K = "top_k"
    TOKENS = "tokens"
    TASK = "task"

    @property
    def every_level(self) -> bool:
        """Bitwise and value differences apply at every level; the rest only at the output."""
        return self in (MetricFamily.BITWISE, MetricFamily.VALUES)


@dataclass(frozen=True)
class FamilyResult:
    """Aggregate values for one family at one level, plus per-prompt rows on disk."""

    family: MetricFamily
    level: Level
    values: Mapping[str, float]
    per_prompt: Path | None = None


class FamilyMetric(Protocol):
    """Computes one family from a reference and a target run (target never judged by FP64)."""

    family: MetricFamily

    def compute(self, reference: "Outputs", target: "Outputs") -> FamilyResult: ...


@dataclass(frozen=True)
class NoiseFloor:
    """Self-repeat mismatch of one stack: a swap step counts only above the floors on both sides."""

    stack_device: str
    results: tuple[FamilyResult, ...]


# ---------------------------------------------------------------- per-case sums


def logit_case_stats(zr: torch.Tensor, zt: torch.Tensor, k: int = TOP_K) -> dict[str, float | int | None]:
    """Sums for one case (one response): reference and target logits of shape
    [positions, vocab] on the same input tokens."""
    if zr.shape != zt.shape or zr.dim() != 2:
        raise ValueError(f"logit shapes differ or are not [positions, vocab]: {tuple(zr.shape)} vs {tuple(zt.shape)}")
    m, v = zr.shape
    s: dict[str, float | int | None] = {"positions": m, "vocab": v}
    s["equal_bits"] = (
        int((zr.view(torch.int16) == zt.view(torch.int16)).sum())
        if zr.dtype == zt.dtype == torch.bfloat16 else None
    )
    a, b = zr.double(), zt.double()
    s["nonfinite_target"] = int((~torch.isfinite(zt)).sum())
    s["sq_err"] = float(((b - a) ** 2).sum())
    lr, lt = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    pr, pt = lr.exp(), lt.exp()
    s["prob_sq_err"] = float(((pt - pr) ** 2).sum())
    s["kl"] = float((pr * (lr - lt)).sum())
    s["top1"] = int((zr.float().argmax(-1) == zt.float().argmax(-1)).sum())
    ir = torch.topk(zr.float().cpu(), k, dim=-1).indices
    it = torch.topk(zt.float().cpu(), k, dim=-1).indices
    s[f"ord{k}"] = int((ir == it).all(-1).sum())
    s[f"set{k}"] = int((ir.sort(-1).values == it.sort(-1).values).all(-1).sum())
    return s


def topk_case_stats(r_argmax: torch.Tensor, t_argmax: torch.Tensor, r_topk: torch.Tensor, t_topk: torch.Tensor,
                    k: int = TOP_K) -> dict[str, int]:
    """Top-K counts from each execution's own recorded argmax [positions] and top-K call
    [positions, k] (the ICLR text: argmax for the leading token, the native top-K
    operation for the ordered and set comparisons). Used where full logits were not saved."""
    if r_argmax.shape != t_argmax.shape or r_topk.shape != t_topk.shape or r_topk.shape[-1] != k:
        raise ValueError(f"recorded shapes differ or are not [positions, {k}]: "
                         f"{tuple(r_topk.shape)} vs {tuple(t_topk.shape)}")
    return {
        "positions": int(r_argmax.shape[0]),
        "top1": int((r_argmax == t_argmax).sum()),
        f"ord{k}": int((r_topk == t_topk).all(-1).sum()),
        f"set{k}": int((r_topk.sort(-1).values == t_topk.sort(-1).values).all(-1).sum()),
    }


def router_case_stats(rr: torch.Tensor, rt: torch.Tensor, er: torch.Tensor, et: torch.Tensor) -> dict[str, object]:
    """Router agreement for one case (ICLR appendix "Expert routing"): router logits
    [layers, positions, experts] and the experts each router actually selected
    [layers, positions, k], in its own order."""
    if rr.shape != rt.shape or rr.dim() != 3 or er.shape != et.shape or er.shape[:2] != rr.shape[:2]:
        raise ValueError(f"router shapes do not line up: logits {tuple(rr.shape)}/{tuple(rt.shape)}, "
                         f"selections {tuple(er.shape)}/{tuple(et.shape)}")
    k_experts = er.shape[-1]
    same_set = (er.sort(-1).values == et.sort(-1).values).all(-1)
    same_ord = (er == et).all(-1)
    a, b = rr.double(), rt.double()
    sr, st = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    probs = sr.exp().sort(-1, descending=True).values
    gap = probs[..., k_experts - 1] - probs[..., k_experts]
    return {
        "router_layers": int(rr.shape[0]),
        "router_positions": int(rr.shape[1]),
        "router_slots": int(same_set.numel()),
        "router_set_equal": int(same_set.sum()),
        "router_ord_equal": int(same_ord.sum()),
        "router_positions_all_layers_equal": int(same_ord.all(0).sum()),
        "router_set_equal_by_layer": same_set.sum(1).tolist(),
        "router_ord_equal_by_layer": same_ord.sum(1).tolist(),
        "router_logit_sq_err": float(((b - a) ** 2).sum()),
        "router_logit_count": int(rr.numel()),
        "router_kl": float((sr.exp() * (sr - st)).sum()),
        "router_gap_sum": float(gap.sum()),
        "router_gap_min": float(gap.min()),
    }


def rollout_stats(ref: Sequence[int], tgt: Sequence[int]) -> dict[str, object]:
    """Complete-sequence equality for one prompt; each side followed its own continuation."""
    ref, tgt = list(ref), list(tgt)
    k = next((i for i, (x, y) in enumerate(zip(ref, tgt)) if x != y), min(len(ref), len(tgt)))
    return {"equal": ref == tgt, "first_divergence": k, "ref_len": len(ref), "tgt_len": len(tgt)}


def site_value_stats(ref: torch.Tensor, tgt: torch.Tensor) -> dict[str, float | int | None]:
    """Bitwise and value families for one tensor at an internal level (L2/L3). Integer
    tensors (selected experts) are compared by exact equality only."""
    if ref.shape != tgt.shape:
        raise ValueError(f"site tensors differ in shape: {tuple(ref.shape)} vs {tuple(tgt.shape)}")
    n = ref.numel()
    if not ref.dtype.is_floating_point:
        if ref.dtype != tgt.dtype:
            raise ValueError(f"integer site dtypes differ: {ref.dtype} vs {tgt.dtype}")
        return {"elements": n, "equal_bits": int((ref == tgt).sum()), "sq_err": None, "max_abs": None}
    eq = None
    if ref.dtype == tgt.dtype and ref.dtype.is_floating_point:
        bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[ref.element_size()]
        eq = int((ref.contiguous().view(bits) == tgt.contiguous().view(bits)).sum())
    d = tgt.double() - ref.double()
    return {"elements": n, "equal_bits": eq, "sq_err": float((d ** 2).sum()), "max_abs": float(d.abs().max()) if n else 0.0}


def fragility(zr: torch.Tensor, noise_scale: float) -> torch.Tensor:
    """Per position: the reference's top-1 minus top-2 logit, in units of the target's
    measured logit noise. How the noise scale is measured is an open choice, so it is
    a required argument rather than computed here."""
    if not noise_scale > 0:
        raise ValueError(f"noise_scale must be positive, got {noise_scale}")
    top2 = torch.topk(zr.double(), 2, dim=-1).values
    return (top2[..., 0] - top2[..., 1]) / noise_scale


@dataclass(frozen=True)
class TaskStats:
    """Task accuracy for both sides plus DriftBench-style flips (CONTEXT.md "Flip")."""

    n: int
    reference_correct: int
    target_correct: int
    flips_lost: int  # correct on reference, wrong on target
    flips_gained: int  # wrong on reference, correct on target


def task_stats(ref_correct: Sequence[bool], tgt_correct: Sequence[bool]) -> TaskStats:
    if len(ref_correct) != len(tgt_correct):
        raise ValueError("task results cover different numbers of questions")
    r, t = np.asarray(ref_correct, bool), np.asarray(tgt_correct, bool)
    return TaskStats(len(r), int(r.sum()), int(t.sum()), int((r & ~t).sum()), int((~r & t).sum()))


# ---------------------------------------------------------------- pooling


def summarize(
    per_case: Mapping[str, Mapping[str, object]],
    rollouts: Mapping[str, Mapping[str, object]] | None = None,
    boot: int = 10000,
    seed: int = 20260820,
    k: int = TOP_K,
) -> dict[str, object]:
    """Pool per-case sums; ratio metrics get case-level paired bootstrap 95% intervals."""
    names = sorted(per_case)
    if not names:
        raise ValueError("no cases to summarize")

    def S(key: str) -> np.ndarray:
        return np.array([per_case[n][key] for n in names], dtype=float)

    P = S("positions") if "positions" in per_case[names[0]] else S("router_positions")
    res: dict[str, object] = {"cases": len(names), "positions": int(P.sum())}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(names), size=(boot, len(names)))
    if "sq_err" in per_case[names[0]]:
        V = per_case[names[0]]["vocab"]
        res["elements"] = int(P.sum() * V)
        for key, (num, den) in {"raw_logit_mse": ("sq_err", P * V), "prob_mse": ("prob_sq_err", P * V),
                                "forward_kl": ("kl", P)}.items():
            x = S(num)
            res[key] = float(x.sum() / den.sum())
            bs = x[idx].sum(1) / den[idx].sum(1)
            res[key + "_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        res["nonfinite_target"] = int(S("nonfinite_target").sum())
        if per_case[names[0]]["equal_bits"] is not None:
            res["equal_bits"] = int(S("equal_bits").sum())
            res["equal_bits_frac"] = float(S("equal_bits").sum() / (P.sum() * V))
            res["all_bits_equal"] = bool(S("equal_bits").sum() == P.sum() * V)
    for key in ("top1", f"ord{k}", f"set{k}"):
        if key in per_case[names[0]]:
            res[key] = int(S(key).sum())
            res[key + "_frac"] = float(S(key).sum() / P.sum())
    if "router_slots" in per_case[names[0]]:
        slots = S("router_slots").sum()
        res["router_set_equal_frac"] = float(S("router_set_equal").sum() / slots)
        res["router_ord_equal_frac"] = float(S("router_ord_equal").sum() / slots)
        res["router_positions_all_layers_equal_frac"] = float(
            S("router_positions_all_layers_equal").sum() / S("router_positions").sum())
        res["router_logit_mse"] = float(S("router_logit_sq_err").sum() / S("router_logit_count").sum())
        res["router_kl"] = float(S("router_kl").sum() / slots)
        res["router_gap_mean"] = float(S("router_gap_sum").sum() / slots)
        res["router_gap_min"] = float(S("router_gap_min").min())
    if rollouts:
        eq = [bool(rollouts[n]["equal"]) for n in rollouts]
        res["rollout_equal"] = int(sum(eq))
        res["rollout_cases"] = len(eq)
        res["rollout_equal_frac"] = sum(eq) / len(eq)
        res["rollout_median_first_divergence"] = float(np.median([rollouts[n]["first_divergence"] for n in rollouts]))
    return res


def family_results(summary: Mapping[str, object], k: int = TOP_K) -> tuple[FamilyResult, ...]:
    """Split a pooled summary into the L4 families it covers."""
    groups = {
        MetricFamily.BITWISE: ("equal_bits", "equal_bits_frac", "all_bits_equal"),
        MetricFamily.VALUES: ("raw_logit_mse", "prob_mse", "forward_kl", "nonfinite_target"),
        MetricFamily.TOP_K: ("top1", "top1_frac", f"ord{k}", f"ord{k}_frac", f"set{k}", f"set{k}_frac"),
        MetricFamily.TOKENS: ("rollout_equal", "rollout_cases", "rollout_equal_frac", "rollout_median_first_divergence"),
    }
    out = []
    for fam, keys in groups.items():
        vals = {key: float(summary[key]) for key in keys if key in summary}
        if vals:
            vals["positions"] = float(summary["positions"])
            out.append(FamilyResult(fam, Level.L4_LOGITS, vals))
    return tuple(out)
