"""One-command drill-down bridge and Tier-1/Tier-2 kernel override evaluation.

Top-level imports are strictly CPU-only (Python standard library only) so that
`summarize_replay` and all `render_*` helpers run anywhere without `torch` or
`vllm`. GPU, safetensors, PyTorch, and HuggingFace modules are imported lazily
inside the live replay and kernel-evaluation entry points.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

_LAYER_PREFIX_RE = re.compile(r"^L\d+\.")

VALID_COMPUTE_CLASSES: tuple[str, ...] = ("all", "non_mma", "mma", "mma_hybrid")
_COMPUTE_CLASS_ORDER: tuple[str, ...] = ("non_mma", "mma", "mma_hybrid")

_SITE_TYPE_TO_SELECTOR: dict[str, str] = {
    "mlp.down": "down_proj",
    "mlp.up": "up_proj",
    "mlp.gate": "gate_proj",
    "attn.q": "q_proj",
    "attn.k": "k_proj",
    "attn.v": "v_proj",
    "attn.o": "o_proj",
    "lm_head": "lm_head",
}

_SITE_TYPE_TO_NON_MMA_SELECTOR: dict[str, str] = {
    "attn_norm": "input_layernorm",
    "mlp_norm": "post_attention_layernorm",
    "final_norm": "norm",
    "attn.q_norm": "q_norm",
    "attn.k_norm": "k_norm",
    "mlp.act": "act_fn",
    "rope_table": "rotary_emb",
}


def _validate_compute_class(compute_class: str) -> str:
    if compute_class not in VALID_COMPUTE_CLASSES:
        raise ValueError(
            f"compute_class must be one of {VALID_COMPUTE_CLASSES}, got {compute_class!r}"
        )
    return compute_class


def _safe_key(prompt_id: str) -> str:
    """Safetensors-safe key matching `crossmismatchbench.executor.safe_key`."""
    return prompt_id.replace("/", "__")


def _ensure_writable_out_dir(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty, refusing to overwrite: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


# --------------------------------------------------------- CPU-only grouping


def site_type_of(site_id: str) -> str:
    """Strip a leading `L<digits>.` prefix from a site identifier.

    Examples: `L0.mlp.down` -> `mlp.down`, `L12.attn.o` -> `attn.o`,
    `embed` -> `embed`.
    """
    return _LAYER_PREFIX_RE.sub("", site_id)


def suggest_selector_for_site_type(site_type: str) -> str | None:
    """Map common transformer site types to `linear_override` module selectors."""
    return _SITE_TYPE_TO_SELECTOR.get(site_type)


def suggest_non_mma_selector_for_site_type(site_type: str) -> str | None:
    """Map common transformer non-MMA site types to `non_mma_override` module selectors."""
    return _SITE_TYPE_TO_NON_MMA_SELECTOR.get(site_type)


class _StatAccumulator:
    """Pools element counts, bitwise differences, squared error, and max abs."""

    __slots__ = ("elements", "bit_elements", "diff_elements", "float_elements", "sq_err", "max_abs")

    def __init__(self) -> None:
        self.elements: int = 0
        self.bit_elements: int = 0
        self.diff_elements: int = 0
        self.float_elements: int = 0
        self.sq_err: float = 0.0
        self.max_abs: float | None = None

    def add(self, stats: Mapping[str, Any]) -> None:
        n = int(stats["elements"])
        self.elements += n
        eq = stats.get("equal_bits")
        if eq is not None:
            self.bit_elements += n
            self.diff_elements += n - int(eq)
        sq = stats.get("sq_err")
        if sq is not None:
            self.float_elements += n
            self.sq_err += float(sq)
        ma = stats.get("max_abs")
        if ma is not None:
            val = float(ma)
            if self.max_abs is None or val > self.max_abs:
                self.max_abs = val

    def diff_frac(self) -> float:
        return (self.diff_elements / self.bit_elements) if self.bit_elements > 0 else 0.0

    def mse(self) -> float | None:
        if self.float_elements <= 0:
            return None
        return self.sq_err / self.float_elements

    def rmse(self) -> float | None:
        m = self.mse()
        if m is None:
            return None
        return math.sqrt(m) if m >= 0.0 else float("nan")


def summarize_replay(
    replay_source: Path | Mapping[str, Any],
    *,
    top_n: int = 15,
    sites_path: Path | str | None = None,
    compute_class: str = "all",
) -> dict[str, Any]:
    """Summarize a `replay.json` payload (CPU-only) by site type, compute class, and site.

    Accepts either a `Path` to a JSON file matching `scripts/replay_local.py`'s
    schema or an already-loaded mapping. Integer sites (such as MoE selected
    experts where `sq_err` and `max_abs` are `None`) are handled cleanly.

    Always computes full-replay `by_compute_class`, `non_mma_parity_gate`
    (zero-tolerance bit-exact gate across all `non_mma` sites), and
    `mma_boundary` (`mma` and `mma_hybrid` graded summary) before applying any
    `compute_class` filter to `by_site_type`, `top_local_sites`,
    `first_local_mismatch`, and `top_offender`.
    """
    from ..sites import compute_class_for_site_type, load_site_list

    if top_n < 0:
        raise ValueError(f"top_n must be >= 0, got {top_n}")
    _validate_compute_class(compute_class)
    if isinstance(replay_source, (str, Path)):
        path = Path(replay_source)
        data: Mapping[str, Any] = json.loads(path.read_text())
    else:
        data = replay_source

    prompts = data.get("prompts")
    if not isinstance(prompts, Mapping) or not prompts:
        raise ValueError("replay payload has no prompts to summarize")

    sites = load_site_list(Path(sites_path)) if sites_path is not None else None
    prompt_ids = list(prompts.keys())

    type_class: dict[str, str] = {}
    type_local: dict[str, _StatAccumulator] = {}
    type_accum: dict[str, _StatAccumulator] = {}
    type_sites: dict[str, set[str]] = {}

    class_local: dict[str, _StatAccumulator] = {c: _StatAccumulator() for c in _COMPUTE_CLASS_ORDER}
    class_accum: dict[str, _StatAccumulator] = {c: _StatAccumulator() for c in _COMPUTE_CLASS_ORDER}
    class_sites: dict[str, set[str]] = {c: set() for c in _COMPUTE_CLASS_ORDER}

    site_local: dict[str, _StatAccumulator] = {}
    site_accum: dict[str, _StatAccumulator] = {}

    first_local_mismatch: list[dict[str, Any]] = []

    def _class_for(stype: str) -> str:
        cc = type_class.get(stype)
        if cc is None:
            cc = compute_class_for_site_type(stype, sites).value
            type_class[stype] = cc
        return cc

    for stem in prompt_ids:
        site_map = prompts[stem]
        if not isinstance(site_map, Mapping):
            raise ValueError(f"prompt {stem!r}: expected mapping of site -> stats")
        found_first = False
        for site_id, entry in site_map.items():
            stype = site_type_of(site_id)
            cc = _class_for(stype)
            type_sites.setdefault(stype, set()).add(site_id)
            class_sites[cc].add(site_id)

            tl = type_local.setdefault(stype, _StatAccumulator())
            ta = type_accum.setdefault(stype, _StatAccumulator())
            cl = class_local[cc]
            ca = class_accum[cc]
            sl = site_local.setdefault(site_id, _StatAccumulator())
            sa = site_accum.setdefault(site_id, _StatAccumulator())

            loc = entry.get("local")
            acc = entry.get("accumulated")
            if loc is not None:
                tl.add(loc)
                cl.add(loc)
                sl.add(loc)
                if not found_first and (compute_class == "all" or cc == compute_class):
                    eq = loc.get("equal_bits")
                    n = int(loc["elements"])
                    if eq is not None and int(eq) < n:
                        found_first = True
                        first_local_mismatch.append(
                            {
                                "prompt": stem,
                                "site": site_id,
                                "site_type": stype,
                                "compute_class": cc,
                                "diff_elements": n - int(eq),
                                "elements": n,
                                "max_abs": float(loc["max_abs"]) if loc.get("max_abs") is not None else None,
                            }
                        )
            if acc is not None:
                ta.add(acc)
                ca.add(acc)
                sa.add(acc)

    by_compute_class: dict[str, dict[str, Any]] = {}
    for cls_name in _COMPUTE_CLASS_ORDER:
        cl = class_local[cls_name]
        ca = class_accum[cls_name]
        by_compute_class[cls_name] = {
            "site_count": len(class_sites[cls_name]),
            "elements": cl.elements if cl.elements > 0 else ca.elements,
            "local_diff_elements": cl.diff_elements,
            "local_diff_frac": cl.diff_frac(),
            "local_mse": cl.mse(),
            "local_rmse": cl.rmse(),
            "local_max_abs": cl.max_abs,
            "accumulated_diff_elements": ca.diff_elements,
            "accumulated_diff_frac": ca.diff_frac(),
            "accumulated_mse": ca.mse(),
        }

    all_by_site_type: list[dict[str, Any]] = []
    for stype in type_sites:
        tl = type_local[stype]
        ta = type_accum[stype]
        all_by_site_type.append(
            {
                "site_type": stype,
                "compute_class": _class_for(stype),
                "site_count": len(type_sites[stype]),
                "elements": tl.elements if tl.elements > 0 else ta.elements,
                "local_diff_elements": tl.diff_elements,
                "local_diff_frac": tl.diff_frac(),
                "local_mse": tl.mse(),
                "local_rmse": tl.rmse(),
                "local_max_abs": tl.max_abs,
                "accumulated_diff_elements": ta.diff_elements,
                "accumulated_diff_frac": ta.diff_frac(),
                "accumulated_mse": ta.mse(),
                "accumulated_rmse": ta.rmse(),
                "accumulated_max_abs": ta.max_abs,
            }
        )

    all_by_site_type.sort(
        key=lambda r: (
            -r["local_diff_frac"],
            -(r["local_mse"] if r["local_mse"] is not None else -1.0),
            r["site_type"],
        )
    )

    all_sites: list[dict[str, Any]] = []
    for site_id in site_local:
        sl = site_local[site_id]
        sa = site_accum[site_id]
        stype = site_type_of(site_id)
        all_sites.append(
            {
                "site": site_id,
                "site_type": stype,
                "compute_class": _class_for(stype),
                "elements": sl.elements if sl.elements > 0 else sa.elements,
                "local_diff_elements": sl.diff_elements,
                "local_diff_frac": sl.diff_frac(),
                "local_mse": sl.mse(),
                "local_rmse": sl.rmse(),
                "local_max_abs": sl.max_abs,
                "accumulated_diff_frac": sa.diff_frac(),
                "accumulated_mse": sa.mse(),
            }
        )

    all_sites.sort(
        key=lambda r: (
            -(r["local_mse"] or -1.0),
            -r["local_diff_frac"],
            r["site"],
        )
    )

    # Gate 1: strict zero-tolerance bit-exact parity gate across ALL non_mma sites.
    non_mma_cls = by_compute_class["non_mma"]
    failing_non_mma_site_types = [
        {
            "site_type": row["site_type"],
            "site_count": row["site_count"],
            "elements": row["elements"],
            "diff_elements": row["local_diff_elements"],
            "diff_frac": row["local_diff_frac"],
            "local_mse": row["local_mse"],
            "local_max_abs": row["local_max_abs"],
            "suggested_non_mma_selector": suggest_non_mma_selector_for_site_type(row["site_type"]),
        }
        for row in all_by_site_type
        if row["compute_class"] == "non_mma" and row["local_diff_elements"] > 0
    ]
    failing_non_mma_sites = sorted(
        (
            {
                "site": row["site"],
                "site_type": row["site_type"],
                "elements": row["elements"],
                "diff_elements": row["local_diff_elements"],
                "diff_frac": row["local_diff_frac"],
                "local_mse": row["local_mse"],
                "local_max_abs": row["local_max_abs"],
            }
            for row in all_sites
            if row["compute_class"] == "non_mma" and row["local_diff_elements"] > 0
        ),
        key=lambda r: (-r["diff_elements"], -(r["local_max_abs"] if r["local_max_abs"] is not None else -1.0), r["site"]),
    )
    non_mma_parity_gate: dict[str, Any] = {
        "status": "PASS" if non_mma_cls["local_diff_elements"] == 0 else "FAIL",
        "site_count": non_mma_cls["site_count"],
        "elements": non_mma_cls["elements"],
        "diff_elements": non_mma_cls["local_diff_elements"],
        "diff_frac": non_mma_cls["local_diff_frac"],
        "local_mse": non_mma_cls["local_mse"],
        "local_max_abs": non_mma_cls["local_max_abs"],
        "failing_site_types": failing_non_mma_site_types,
        "failing_sites": failing_non_mma_sites,
    }

    # Gate 2: graded summary across ALL mma and mma_hybrid sites.
    mma_boundary: dict[str, Any] = {
        "mma": by_compute_class["mma"],
        "mma_hybrid": by_compute_class["mma_hybrid"],
        "top_mma_site_types": [
            row for row in all_by_site_type if row["compute_class"] in ("mma", "mma_hybrid")
        ],
    }

    if compute_class == "all":
        by_site_type = all_by_site_type
        filtered_sites = all_sites
    else:
        by_site_type = [row for row in all_by_site_type if row["compute_class"] == compute_class]
        filtered_sites = [row for row in all_sites if row["compute_class"] == compute_class]

    top_local_sites = filtered_sites[:top_n] if top_n > 0 else []

    top_offender: dict[str, Any] | None = None
    for row in by_site_type:
        if row["local_diff_frac"] > 0.0:
            top_offender = {
                "site_type": row["site_type"],
                "compute_class": row["compute_class"],
                "local_diff_frac": row["local_diff_frac"],
                "local_mse": row["local_mse"],
                "suggested_selector": suggest_selector_for_site_type(row["site_type"]),
                "suggested_non_mma_selector": suggest_non_mma_selector_for_site_type(row["site_type"]),
            }
            break

    return {
        "n_prompts": len(prompt_ids),
        "prompt_ids": prompt_ids,
        "total_sites": len(site_local),
        "compute_class": compute_class,
        "environment": dict(data.get("environment") or {}),
        "labels": list(data.get("labels") or []),
        "target_stack": dict(data.get("target_stack") or {}),
        "by_compute_class": by_compute_class,
        "non_mma_parity_gate": non_mma_parity_gate,
        "mma_boundary": mma_boundary,
        "by_site_type": by_site_type,
        "top_local_sites": top_local_sites,
        "first_local_mismatch": first_local_mismatch,
        "top_offender": top_offender,
    }


# ----------------------------------------------------------- formatting helpers


def _fmt_pct(val: float | None, missing: str = "--") -> str:
    if val is None:
        return missing
    if not math.isfinite(val):
        return str(val)
    return f"{val * 100.0:.2f}%"


def _fmt_signed_pct(val: float | None, missing: str = "--") -> str:
    if val is None:
        return missing
    if not math.isfinite(val):
        return str(val)
    sign = "+" if val > 0 else ""
    return f"{sign}{val * 100.0:.2f} pp"


def _fmt_float(val: float | None, fmt: str = ".4g", missing: str = "--") -> str:
    if val is None:
        return missing
    if not math.isfinite(val):
        return str(val)
    return format(val, fmt)


def _fmt_ratio(val: float | None, missing: str = "--") -> str:
    if val is None:
        return missing
    if not math.isfinite(val):
        return str(val)
    return f"{val:.3g}x"


def _fmt_val_ci(val: float | None, ci: Sequence[float] | None, missing: str = "--") -> str:
    if val is None:
        return missing
    base = _fmt_float(val, ".4g", missing=missing)
    if ci is not None and len(ci) == 2 and ci[0] is not None and ci[1] is not None:
        return f"{base} [{_fmt_float(float(ci[0]), '.4g')}, {_fmt_float(float(ci[1]), '.4g')}]"
    return base


def _stack_summary_line(stack: Mapping[str, Any]) -> str:
    if not stack:
        return "unknown"
    vendor = stack.get("vendor", "?")
    device = stack.get("device", "?")
    gen = stack.get("generation", "")
    comps = {c.get("role"): c.get("name") for c in stack.get("components", ()) if isinstance(c, Mapping)}
    parts = [f"{vendor}/{device}"]
    if gen:
        parts.append(f"({gen})")
    extras = [
        f"{role}={comps[role]}"
        for role in ("gemm", "attention", "experts", "linear_override", "non_mma_override")
        if role in comps
    ]
    if extras:
        parts.append("[" + ", ".join(extras) + "]")
    return " ".join(parts)


# --------------------------------------------------------- drill-down rendering


def _non_mma_hint_selector(failing_site_types: Sequence[Mapping[str, Any]]) -> str:
    selectors: list[str] = []
    for row in failing_site_types:
        sel = row.get("suggested_non_mma_selector") or suggest_non_mma_selector_for_site_type(
            str(row.get("site_type", ""))
        )
        if sel and sel not in selectors:
            selectors.append(sel)
    return ",".join(selectors) if selectors else "<selector>"


def render_drilldown_markdown(summary: Mapping[str, Any]) -> str:
    """Render a developer-oriented Markdown report for a drill-down replay summary."""
    lines: list[str] = ["# Drill-Down Replay Report", ""]

    offender = summary.get("top_offender")
    if offender is None:
        lines.append("**Verdict:** All compared sites matched bit-for-bit under local replay.")
    else:
        st = offender["site_type"]
        diff_s = _fmt_pct(offender["local_diff_frac"])
        mse_s = _fmt_float(offender["local_mse"])
        sel = offender.get("suggested_selector") or offender.get("suggested_non_mma_selector")
        sel_txt = f"; suggested override selector: `{sel}`" if sel else ""
        lines.append(
            f"**Verdict:** Top local mismatch source is `{st}` "
            f"({diff_s} of elements differ locally, local MSE {mse_s}{sel_txt})."
        )
    lines.append("")

    lines.append(f"- **Prompts replayed:** {summary.get('n_prompts', 0)}")
    lines.append(f"- **Compared sites:** {summary.get('total_sites', 0)}")
    cc_filter = summary.get("compute_class", "all")
    if cc_filter and cc_filter != "all":
        lines.append(f"- **Compute class filter:** `{cc_filter}`")
    lines.append(f"- **Target stack:** {_stack_summary_line(summary.get('target_stack', {}))}")
    labels = summary.get("labels") or []
    if labels:
        lines.append(f"- **Labels:** {'; '.join(str(x) for x in labels)}")
    lines.append("")

    # Gate 1: strict zero-tolerance Non-MMA Parity Gate
    gate1 = summary.get("non_mma_parity_gate")
    if isinstance(gate1, Mapping):
        status = str(gate1.get("status", "PASS"))
        lines.append(f"## Gate 1 — Non-MMA Parity Gate (`{status}`)")
        lines.append("")
        if status == "PASS":
            lines.append(
                f"**PASS:** All **{gate1.get('site_count', 0)}** `non_mma` site(s) "
                f"({gate1.get('elements', 0)} elements) matched bit-for-bit locally (`0` differing elements)."
            )
            lines.append("")
        else:
            lines.append(
                f"**FAIL:** **{gate1.get('diff_elements', 0)}** / {gate1.get('elements', 0)} elements "
                f"({_fmt_pct(gate1.get('diff_frac'))}) differ locally across "
                f"**{gate1.get('site_count', 0)}** `non_mma` site(s) "
                f"(local MSE {_fmt_float(gate1.get('local_mse'))}, "
                f"max |diff| {_fmt_float(gate1.get('local_max_abs'))})."
            )
            lines.append("")
            failing_types = gate1.get("failing_site_types") or []
            if failing_types:
                lines.append(
                    "| Failing Non-MMA Site Type | Sites | Diff Elements | Total Elements "
                    "| Local Diff % | Local MSE | Local Max |diff| | Non-MMA Selector |"
                )
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
                for row in failing_types:
                    nsel = row.get("suggested_non_mma_selector") or suggest_non_mma_selector_for_site_type(
                        row["site_type"]
                    )
                    nsel_cell = f"`{nsel}`" if nsel else "--"
                    lines.append(
                        f"| `{row['site_type']}` | {row['site_count']} | {row['diff_elements']} | "
                        f"{row['elements']} | {_fmt_pct(row['diff_frac'])} | "
                        f"{_fmt_float(row['local_mse'])} | {_fmt_float(row['local_max_abs'])} | "
                        f"{nsel_cell} |"
                    )
                lines.append("")
            hint_sel = _non_mma_hint_selector(failing_types)
            lines.append("Fix non-MMA parity first with a drop-in non-MMA kernel override:")
            lines.append("")
            lines.append("```bash")
            lines.append(f"cmb eval-kernel --non-mma-override <module:fn>@{hint_sel} \\")
            lines.append("  --reference <reference-score-run> \\")
            lines.append("  --model-path <model-dir> \\")
            lines.append("  --sites <sites.yaml> \\")
            lines.append("  --inventory <target-inventory.yaml> \\")
            lines.append("  --compute-class non_mma \\")
            lines.append("  --tier 1 \\")
            lines.append("  --out <eval-out-dir>")
            lines.append("```")
            lines.append("")

    # Gate 2: graded MMA Boundary Summary
    gate2 = summary.get("mma_boundary")
    if isinstance(gate2, Mapping):
        lines.append("## Gate 2 — MMA Boundary Summary (`mma` + `mma_hybrid`)")
        lines.append("")
        lines.append(
            "| Compute Class | Sites | Elements | Local Diff % | Local MSE | Local RMSE "
            "| Local Max |diff| | Accum Diff % | Accum MSE |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for cls_name in ("mma", "mma_hybrid"):
            row = gate2.get(cls_name)
            if not isinstance(row, Mapping):
                continue
            lines.append(
                f"| `{cls_name}` | {row.get('site_count', 0)} | {row.get('elements', 0)} | "
                f"{_fmt_pct(row.get('local_diff_frac'))} | {_fmt_float(row.get('local_mse'))} | "
                f"{_fmt_float(row.get('local_rmse'))} | {_fmt_float(row.get('local_max_abs'))} | "
                f"{_fmt_pct(row.get('accumulated_diff_frac'))} | {_fmt_float(row.get('accumulated_mse'))} |"
            )
        lines.append("")

    # Table 1: by site type
    lines.append("## Local vs Accumulated Mismatch by Site Type")
    lines.append("")
    lines.append(
        "| Site Type | Class | Sites | Local Diff % | Local MSE | Local RMSE | Local Max |diff| "
        "| Accum Diff % | Accum MSE | Selector |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in summary.get("by_site_type", ()):
        sel = suggest_selector_for_site_type(row["site_type"]) or suggest_non_mma_selector_for_site_type(
            row["site_type"]
        )
        sel_cell = f"`{sel}`" if sel else "--"
        cls_cell = f"`{row['compute_class']}`" if row.get("compute_class") else "--"
        lines.append(
            f"| `{row['site_type']}` | {cls_cell} | {row['site_count']} | {_fmt_pct(row['local_diff_frac'])} | "
            f"{_fmt_float(row['local_mse'])} | {_fmt_float(row['local_rmse'])} | "
            f"{_fmt_float(row['local_max_abs'])} | {_fmt_pct(row['accumulated_diff_frac'])} | "
            f"{_fmt_float(row['accumulated_mse'])} | {sel_cell} |"
        )
    lines.append("")

    # Table 2: top individual sites
    lines.append("## Top Individual Sites by Local Mismatch")
    lines.append("")
    top_sites = summary.get("top_local_sites") or []
    if not top_sites:
        lines.append("No individual sites recorded.")
    else:
        lines.append(
            "| Site | Type | Class | Local Diff % | Local MSE | Local RMSE | Local Max |diff| "
            "| Accum Diff % | Accum MSE |"
        )
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in top_sites:
            cls_cell = f"`{row['compute_class']}`" if row.get("compute_class") else "--"
            lines.append(
                f"| `{row['site']}` | `{row['site_type']}` | {cls_cell} | {_fmt_pct(row['local_diff_frac'])} | "
                f"{_fmt_float(row['local_mse'])} | {_fmt_float(row['local_rmse'])} | "
                f"{_fmt_float(row['local_max_abs'])} | {_fmt_pct(row['accumulated_diff_frac'])} | "
                f"{_fmt_float(row['accumulated_mse'])} |"
            )
    lines.append("")

    # Table 3: first locally mismatching site per prompt
    lines.append("## First Locally Mismatching Site per Prompt")
    lines.append("")
    firsts = summary.get("first_local_mismatch") or []
    if not firsts:
        lines.append("Every replayed prompt matched bit-for-bit across all sites locally.")
    else:
        lines.append("| Prompt | First Local Site | Type | Diff Elements | Total Elements | Max |diff| |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: |")
        for row in firsts:
            lines.append(
                f"| `{row['prompt']}` | `{row['site']}` | `{row['site_type']}` | "
                f"{row['diff_elements']} | {row['elements']} | {_fmt_float(row['max_abs'])} |"
            )
    lines.append("")

    # Next step: kernel override command
    lines.append("## Next Step: Test a Drop-In Kernel Override")
    lines.append("")
    if offender is None:
        lines.append("No local mismatch was detected; no kernel override is needed.")
    else:
        selector = offender.get("suggested_selector")
        non_mma_selector = offender.get("suggested_non_mma_selector") or suggest_non_mma_selector_for_site_type(
            offender["site_type"]
        )
        if selector:
            lines.append(
                f"To evaluate a replacement linear kernel targeting `{offender['site_type']}` "
                f"(module selector `{selector}`) in isolated Tier-1 replay first, run:"
            )
            lines.append("")
            lines.append("```bash")
            lines.append(
                f"cmb eval-kernel --override <module:fn>@{selector} \\"
            )
            lines.append("  --reference <reference-score-run> \\")
            lines.append("  --model-path <model-dir> \\")
            lines.append("  --sites <sites.yaml> \\")
            lines.append("  --inventory <target-inventory.yaml> \\")
            lines.append("  --tier 1 \\")
            lines.append("  --out <eval-out-dir>")
            lines.append("```")
            lines.append("")
            lines.append(
                "Pass `--tier both` (and `--target-run <baseline-target-run>`) to follow Tier-1 "
                "operator verification with full-model Tier-2 score-mode logit evaluation."
            )
        elif non_mma_selector:
            lines.append(
                f"To evaluate a replacement non-MMA kernel targeting `{offender['site_type']}` "
                f"(module selector `{non_mma_selector}`) in isolated Tier-1 replay first, run:"
            )
            lines.append("")
            lines.append("```bash")
            lines.append(
                f"cmb eval-kernel --non-mma-override <module:fn>@{non_mma_selector} \\"
            )
            lines.append("  --reference <reference-score-run> \\")
            lines.append("  --model-path <model-dir> \\")
            lines.append("  --sites <sites.yaml> \\")
            lines.append("  --inventory <target-inventory.yaml> \\")
            lines.append("  --compute-class non_mma \\")
            lines.append("  --tier 1 \\")
            lines.append("  --out <eval-out-dir>")
            lines.append("```")
            lines.append("")
            lines.append(
                "Pass `--tier both` (and `--target-run <baseline-target-run>`) to follow Tier-1 "
                "operator verification with full-model Tier-2 score-mode logit evaluation."
            )
        else:
            lines.append(
                f"Top local mismatch site type `{offender['site_type']}` does not map directly to a "
                "standard linear or non-MMA module selector. Inspect the top individual sites above "
                "or pass an explicit selector to `cmb eval-kernel --override <module:fn>@<selector>` "
                "or `--non-mma-override <module:fn>@<selector>`."
            )
    lines.append("")
    return "\n".join(lines)


def render_drilldown_terminal(summary: Mapping[str, Any]) -> str:
    """Render a concise terminal summary of a drill-down replay."""
    cc_filter = summary.get("compute_class", "all")
    cc_part = f" | class={cc_filter}" if cc_filter and cc_filter != "all" else ""
    lines: list[str] = [
        f"Drill-Down Summary | prompts={summary.get('n_prompts', 0)} | "
        f"sites={summary.get('total_sites', 0)}{cc_part} | "
        f"target={_stack_summary_line(summary.get('target_stack', {}))}",
    ]

    gate1 = summary.get("non_mma_parity_gate")
    if isinstance(gate1, Mapping):
        status = str(gate1.get("status", "PASS"))
        if status == "PASS":
            lines.append(
                f"Gate 1 — Non-MMA Parity Gate: PASS "
                f"(0/{gate1.get('elements', 0)} elems differ across {gate1.get('site_count', 0)} sites)"
            )
        else:
            lines.append(
                f"Gate 1 — Non-MMA Parity Gate: FAIL "
                f"({gate1.get('diff_elements', 0)}/{gate1.get('elements', 0)} elems, "
                f"{_fmt_pct(gate1.get('diff_frac'))}, max|diff|={_fmt_float(gate1.get('local_max_abs'))})"
            )
            failing_types = gate1.get("failing_site_types") or []
            if failing_types:
                top_fail = ", ".join(
                    f"{r['site_type']} ({r['diff_elements']} elems)" for r in failing_types[:4]
                )
                lines.append(f"  Failing non-MMA: {top_fail}")
            hint_sel = _non_mma_hint_selector(failing_types)
            lines.append(
                f"  Fix hint:  cmb eval-kernel --non-mma-override <module:fn>@{hint_sel} "
                "--reference <ref-run> --model-path <model> --sites <sites.yaml> --inventory <inv.yaml> --out <dir>"
            )

    gate2 = summary.get("mma_boundary")
    if isinstance(gate2, Mapping):
        lines.append("Gate 2 — MMA Boundary Summary:")
        for cls_name in ("mma", "mma_hybrid"):
            row = gate2.get(cls_name)
            if not isinstance(row, Mapping):
                continue
            lines.append(
                f"  {cls_name:<10s} sites={row.get('site_count', 0):<4d} "
                f"local={_fmt_pct(row.get('local_diff_frac')):>7s}  "
                f"mse={_fmt_float(row.get('local_mse')):>10s}  "
                f"rmse={_fmt_float(row.get('local_rmse')):>10s}  "
                f"max|diff|={_fmt_float(row.get('local_max_abs'))}"
            )

    offender = summary.get("top_offender")
    if offender is None:
        lines.append("Verdict:   EXACT MATCH (0 local mismatches across all compared sites)")
    else:
        sel = offender.get("suggested_selector") or offender.get("suggested_non_mma_selector") or "n/a"
        lines.append(
            f"Verdict:   #1 local mismatch = {offender['site_type']} "
            f"(local diff {_fmt_pct(offender['local_diff_frac'])}, "
            f"MSE {_fmt_float(offender['local_mse'])}, selector={sel})"
        )
    lines.append("Top site types (class | local diff % | local MSE | accum diff % | selector):")
    for row in list(summary.get("by_site_type", ()))[:5]:
        sel = (
            suggest_selector_for_site_type(row["site_type"])
            or suggest_non_mma_selector_for_site_type(row["site_type"])
            or "--"
        )
        cls_tag = str(row.get("compute_class") or "--")
        lines.append(
            f"  {row['site_type']:<18s} [{cls_tag:<10s}] "
            f"local={_fmt_pct(row['local_diff_frac']):>7s}  "
            f"mse={_fmt_float(row['local_mse']):>10s}  "
            f"accum={_fmt_pct(row['accumulated_diff_frac']):>7s}  "
            f"selector={sel}"
        )
    if offender is not None:
        if offender.get("suggested_selector"):
            lines.append(
                f"Next step: cmb eval-kernel --override <module:fn>@{offender['suggested_selector']} "
                "--reference <ref-run> --model-path <model> --sites <sites.yaml> --inventory <inv.yaml> --out <dir>"
            )
        elif offender.get("suggested_non_mma_selector"):
            lines.append(
                f"Next step: cmb eval-kernel --non-mma-override <module:fn>@{offender['suggested_non_mma_selector']} "
                "--reference <ref-run> --model-path <model> --sites <sites.yaml> --inventory <inv.yaml> --out <dir>"
            )
    return "\n".join(lines)


# ----------------------------------------------------------- capture filtering


def _select_capture_files(
    reference_dir: Path,
    *,
    prompts_json: Path | None = None,
    max_prompts: int | None = None,
) -> list[Path]:
    cap_dir = Path(reference_dir) / "captures"
    cap_files = sorted(cap_dir.glob("*.safetensors"))
    if not cap_files:
        raise FileNotFoundError(f"no step capture .safetensors files found in {cap_dir}")

    if prompts_json is not None:
        entries = json.loads(Path(prompts_json).read_text())
        if not isinstance(entries, list):
            raise ValueError(f"{prompts_json}: expected a JSON list of prompt dicts with 'id'")
        by_stem = {f.name[: -len(".safetensors")]: f for f in cap_files}
        selected: list[Path] = []
        seen: set[str] = set()
        for item in entries:
            if not isinstance(item, Mapping) or "id" not in item:
                raise ValueError(f"{prompts_json}: every entry must be a dict with an 'id' field")
            stem = _safe_key(str(item["id"]))
            if stem in by_stem and stem not in seen:
                selected.append(by_stem[stem])
                seen.add(stem)
        if not selected:
            avail = sorted(by_stem)[:10]
            wanted = [_safe_key(str(item["id"])) for item in entries[:10]]
            raise ValueError(
                f"no captured prompts in {cap_dir} matched {prompts_json} "
                f"(wanted e.g. {wanted}, available e.g. {avail})"
            )
        cap_files = selected

    if max_prompts is not None:
        if max_prompts <= 0:
            raise ValueError(f"max_prompts must be positive, got {max_prompts}")
        cap_files = cap_files[:max_prompts]

    return cap_files


# --------------------------------------------------------------- run_drilldown


def run_drilldown(
    *,
    out_dir: Path,
    from_replay: Path | None = None,
    reference_dir: Path | None = None,
    target_run_dir: Path | None = None,
    kind: str = "matched",
    model_path: Path | None = None,
    sites_path: Path | None = None,
    ref_inventory_path: Path | None = None,
    tgt_inventory_path: Path | None = None,
    prompts_json: Path | None = None,
    max_prompts: int | None = None,
    device: str = "cuda:0",
    cross_generation: bool = False,
    purpose: str = "",
    checkpoint_verified: bool = False,
    top_n: int = 15,
    compute_class: str = "all",
) -> dict[str, Any]:
    """Run drill-down analysis either from an existing `replay.json` (Mode A, CPU)
    or by executing live GPU local-vs-accumulated replay (Mode B).

    Refuses to overwrite a non-empty `out_dir`.
    """
    _validate_compute_class(compute_class)
    out_dir = _ensure_writable_out_dir(out_dir)

    if from_replay is not None:
        replay_path = Path(from_replay)
        if not replay_path.is_file():
            raise FileNotFoundError(f"replay file does not exist: {replay_path}")
        summary = summarize_replay(
            replay_path,
            top_n=top_n,
            sites_path=sites_path,
            compute_class=compute_class,
        )
        (out_dir / "drilldown_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out_dir / "drilldown_report.md").write_text(render_drilldown_markdown(summary))
        return summary

    # Mode B: live GPU replay matching scripts/replay_local.py
    missing = [
        name
        for name, val in (
            ("reference_dir", reference_dir),
            ("target_run_dir", target_run_dir),
            ("model_path", model_path),
            ("sites_path", sites_path),
            ("ref_inventory_path", ref_inventory_path),
            ("tgt_inventory_path", tgt_inventory_path),
        )
        if val is None
    ]
    if missing:
        raise ValueError(f"live drill-down requires {missing} when from_replay is not provided")

    assert reference_dir is not None and target_run_dir is not None
    assert model_path is not None and sites_path is not None
    assert ref_inventory_path is not None and tgt_inventory_path is not None

    import torch
    from safetensors.torch import load_file

    from ..drilldown import site_report
    from ..executor import environment, load_model, realize_components
    from ..hf import capture_steps, replay_local
    from ..inventory import compared_sites, load_inventory
    from ..record import check_target_environment, read_record, validate_pair
    from ..sites import load_site_list
    from ..stack import stack_from_dict

    rrec = read_record(Path(reference_dir) / "record.json")
    trec = read_record(Path(target_run_dir) / "record.json")
    labels = validate_pair(rrec, trec, kind, cross_generation, purpose)
    check_target_environment(trec, Path(model_path), device, checkpoint_verified)

    stack = stack_from_dict(trec["stack"])
    settings = dict(stack.settings)
    sites = load_site_list(Path(sites_path))
    ref_inv = load_inventory(Path(ref_inventory_path), sites.n_layers)
    tgt_inv = load_inventory(Path(tgt_inventory_path), sites.n_layers)
    cs = compared_sites(sites, ref_inv, tgt_inv)
    if any(len(c.steps) != 1 for c in cs):
        raise ValueError("HF replay handles single-step compared sites only; grouped sites need the target adapter")
    if compute_class != "all":
        cs = tuple(c for c in cs if sites.step(c.steps[0]).compute_class.value == compute_class)
        if not cs:
            raise ValueError(
                f"no compared single-step sites match compute_class={compute_class!r} in {sites_path}"
            )

    cap_files = _select_capture_files(
        Path(reference_dir),
        prompts_json=prompts_json,
        max_prompts=max_prompts,
    )

    model = load_model(Path(model_path), settings, device, stack.components)
    realize_components(model, stack.components, settings)

    result: dict[str, Any] = {
        "environment": environment(),
        "labels": labels,
        "target_stack": trec["stack"],
        "prompts": {},
    }
    step_list = [c.steps[0] for c in cs]
    for f in cap_files:
        stem = f.name[: -len(".safetensors")]
        ref = load_file(str(f))
        ids_path = f.parent / f"{stem}.ids.json"
        ids = torch.tensor([json.loads(ids_path.read_text())], device=device)
        with torch.no_grad(), capture_steps(model, tgt_inv) as got:
            model(input_ids=ids, use_cache=False)
            local = replay_local(model, tgt_inv, sites, ref, got, step_list)
        rows = site_report(
            sites,
            cs,
            ref,
            {k: v.cpu() for k, v in got.items()},
            {k: v.cpu() for k, v in local.items()},
        )
        per_site: dict[str, dict[str, Any]] = {}
        for r in rows:
            per_site.setdefault(r.site, {})[r.kind.value] = r.values
        result["prompts"][stem] = per_site

    (out_dir / "replay.json").write_text(json.dumps(result, indent=1) + "\n")
    summary = summarize_replay(
        result,
        top_n=top_n,
        sites_path=sites_path,
        compute_class=compute_class,
    )
    (out_dir / "drilldown_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "drilldown_report.md").write_text(render_drilldown_markdown(summary))
    return summary


# ---------------------------------------------- kernel evaluation helpers


def _derive_target_stack(
    rrec: Mapping[str, Any],
    *,
    device: str,
    cross_generation: bool,
) -> tuple[Any, list[str]]:
    """Derive a target AMD/CPU/local stack from a reference run record when no
    `target_run_dir` is supplied."""
    import torch
    import transformers

    from ..levels import Vendor
    from ..stack import Component, Stack, stack_from_dict
    from .schema import infer_vendor_and_generation

    ref_stack = stack_from_dict(rrec["stack"])
    is_hip = bool(torch.version.hip)

    if device == "cpu":
        vendor = Vendor.AMD if is_hip else ref_stack.vendor
        dev_short = "CPU"
        generation = ref_stack.generation
    else:
        dev_name = torch.cuda.get_device_name(torch.device(device))
        vendor, dev_short, inferred_gen = infer_vendor_and_generation(
            dev_name,
            cuda_version=torch.version.cuda,
            hip_version=torch.version.hip,
        )
        generation = inferred_gen if cross_generation else ref_stack.generation

    components: list[Any] = []
    for c in ref_stack.components:
        if c.role in ("linear_override", "non_mma_override"):
            continue
        if c.role == "model_impl":
            components.append(Component("model_impl", "hf", transformers.__version__))
        elif c.role == "gemm":
            if is_hip:
                hip_name = "rocBLAS" if c.name == "cuBLAS" else "hipBLASLt"
                components.append(
                    Component("gemm", hip_name, f"torch{torch.__version__}", counterpart_of=c.name)
                )
            elif torch.version.cuda:
                components.append(Component("gemm", c.name, f"torch{torch.__version__}"))
            # On CPU-only PyTorch builds (neither HIP nor CUDA), omit gemm so realize_components succeeds.
        else:
            components.append(c)

    derived = Stack(vendor, dev_short, generation, tuple(components), dict(ref_stack.settings))
    labels = [f"derived target stack on {dev_short} ({vendor.value})"]
    if cross_generation:
        labels.append(f"cross-generation: {ref_stack.device} vs {dev_short}")
    return derived, labels


def _infer_eval_steps(
    model: Any,
    inv: Any,
    sites: Any,
    override_mod: Any,
    *,
    override_spec: str | None = None,
    linear_selector: str | None = None,
    non_mma_override_spec: str | None = None,
    non_mma_selector: str | None = None,
    compute_class: str = "all",
) -> list[str]:
    from ..hf import step_capture_rules
    from ..sites import EXTERNAL_INPUTS, OperatorKind

    _validate_compute_class(compute_class)
    matched_linear_mods: set[str] = set()
    if linear_selector is not None:
        matched_linear_mods = set(override_mod.select_linear_modules(model, linear_selector))

    matched_non_mma_mods: set[str] = set()
    if non_mma_selector is not None:
        matched_non_mma_mods = set(override_mod.select_non_mma_modules(model, non_mma_selector))

    by_step = {st: rule for st, rule, _ in step_capture_rules(inv)}
    eval_steps: list[str] = []
    for step in sites.steps:
        if set(step.inputs) & EXTERNAL_INPUTS:
            continue
        if compute_class != "all" and step.compute_class.value != compute_class:
            continue
        rule = by_step.get(step.id)
        if rule is None:
            continue
        matched = False
        # Require hook == "output" so steps hooking a linear's input (e.g. mlp.act on down_proj) are excluded.
        if matched_linear_mods and rule.get("hook") == "output" and rule.get("module") in matched_linear_mods:
            matched = True
        if not matched and matched_non_mma_mods:
            if rule.get("hook") == "output" and rule.get("module") in matched_non_mma_mods:
                matched = True
            elif step.op is OperatorKind.ACTIVATION:
                # HF inventories capture mlp.act on down_proj's input, while replay_local calls
                # parent.act_fn on the MLP parent module (rule["module"].rsplit(".", 1)[0]).
                mod_path = str(rule.get("module", ""))
                parent_name = mod_path.rsplit(".", 1)[0] if "." in mod_path else ""
                act_mod = f"{parent_name}.act_fn" if parent_name else "act_fn"
                if act_mod in matched_non_mma_mods or (parent_name and parent_name in matched_non_mma_mods):
                    matched = True
        if matched:
            eval_steps.append(step.id)
    if not eval_steps:
        details: list[str] = []
        if override_spec is not None:
            details.append(
                f"linear_override={override_spec!r} ({len(matched_linear_mods)} linear module(s), "
                f"e.g. {sorted(matched_linear_mods)[:5]})"
            )
        if non_mma_override_spec is not None:
            details.append(
                f"non_mma_override={non_mma_override_spec!r} ({len(matched_non_mma_mods)} non-MMA module(s), "
                f"e.g. {sorted(matched_non_mma_mods)[:5]})"
            )
        cc_note = f" under compute_class={compute_class!r}" if compute_class != "all" else ""
        raise ValueError(
            f"override(s) [{'; '.join(details)}] matched no Tier-1 replayable steps in the inventory{cc_note} "
            "(steps fed by external tokens/positions are excluded from Tier 1)"
        )
    return eval_steps


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den == 0.0:
        return None
    return num / den


def _safe_reduction(override_val: float | None, base_val: float | None) -> float | None:
    r = _safe_ratio(override_val, base_val)
    return (1.0 - r) if r is not None else None


def _compare_pair_stats(base: _StatAccumulator, over: _StatAccumulator) -> dict[str, Any]:
    bmse, omse = base.mse(), over.mse()
    brmse, ormse = base.rmse(), over.rmse()
    bdiff, odiff = base.diff_frac(), over.diff_frac()
    return {
        "elements": over.elements if over.elements > 0 else base.elements,
        "baseline_diff_elements": base.diff_elements,
        "baseline_diff_frac": bdiff,
        "baseline_mse": bmse,
        "baseline_rmse": brmse,
        "baseline_max_abs": base.max_abs,
        "override_diff_elements": over.diff_elements,
        "override_diff_frac": odiff,
        "override_mse": omse,
        "override_rmse": ormse,
        "override_max_abs": over.max_abs,
        "diff_frac_delta": odiff - bdiff,
        "mse_ratio": _safe_ratio(omse, bmse),
        "rmse_reduction": _safe_reduction(ormse, brmse),
    }


def _summarize_tier1(
    eval_steps: Sequence[str],
    baseline_by_prompt: Mapping[str, Mapping[str, Mapping[str, Any]]],
    override_by_prompt: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    baseline_source: str,
    load_seconds: float,
    baseline_seconds: float,
    override_seconds: float,
    sites: Any = None,
) -> dict[str, Any]:
    from ..sites import compute_class_for_site_type

    overall_base = _StatAccumulator()
    overall_over = _StatAccumulator()
    non_mma_base = _StatAccumulator()
    non_mma_over = _StatAccumulator()
    non_mma_sites: set[str] = set()
    type_class: dict[str, str] = {}
    type_base: dict[str, _StatAccumulator] = {}
    type_over: dict[str, _StatAccumulator] = {}
    type_sites: dict[str, set[str]] = {}
    site_base: dict[str, _StatAccumulator] = {}
    site_over: dict[str, _StatAccumulator] = {}

    def _class_for(stype: str) -> str:
        cc = type_class.get(stype)
        if cc is None:
            cc = compute_class_for_site_type(stype, sites).value
            type_class[stype] = cc
        return cc

    prompt_ids = list(override_by_prompt.keys())
    for stem in prompt_ids:
        for s in eval_steps:
            b = baseline_by_prompt[stem][s]
            o = override_by_prompt[stem][s]
            stype = site_type_of(s)
            cc = _class_for(stype)
            type_sites.setdefault(stype, set()).add(s)

            overall_base.add(b)
            overall_over.add(o)
            if cc == "non_mma":
                non_mma_sites.add(s)
                non_mma_base.add(b)
                non_mma_over.add(o)
            type_base.setdefault(stype, _StatAccumulator()).add(b)
            type_over.setdefault(stype, _StatAccumulator()).add(o)
            site_base.setdefault(s, _StatAccumulator()).add(b)
            site_over.setdefault(s, _StatAccumulator()).add(o)

    by_site_type: list[dict[str, Any]] = []
    for stype in type_sites:
        row = {
            "site_type": stype,
            "compute_class": _class_for(stype),
            "site_count": len(type_sites[stype]),
            **_compare_pair_stats(type_base[stype], type_over[stype]),
        }
        by_site_type.append(row)
    by_site_type.sort(
        key=lambda r: (
            -(r["baseline_mse"] if r["baseline_mse"] is not None else -1.0),
            -r["baseline_diff_frac"],
            r["site_type"],
        )
    )

    by_site: list[dict[str, Any]] = []
    for s in eval_steps:
        stype = site_type_of(s)
        row = {
            "site": s,
            "site_type": stype,
            "compute_class": _class_for(stype),
            **_compare_pair_stats(site_base[s], site_over[s]),
        }
        by_site.append(row)
    by_site.sort(
        key=lambda r: (
            -(r["baseline_mse"] if r["baseline_mse"] is not None else -1.0),
            -r["baseline_diff_frac"],
            r["site"],
        )
    )

    non_mma_parity_gate: dict[str, Any] | None = None
    if non_mma_sites:
        non_mma_failing_site_types = [
            {
                "site_type": row["site_type"],
                "site_count": row["site_count"],
                "elements": row["elements"],
                "baseline_diff_elements": row["baseline_diff_elements"],
                "override_diff_elements": row["override_diff_elements"],
                "override_diff_frac": row["override_diff_frac"],
                "override_mse": row["override_mse"],
                "override_max_abs": row["override_max_abs"],
            }
            for row in by_site_type
            if row["compute_class"] == "non_mma" and row["override_diff_elements"] > 0
        ]
        non_mma_failing_sites = sorted(
            (
                {
                    "site": row["site"],
                    "site_type": row["site_type"],
                    "elements": row["elements"],
                    "baseline_diff_elements": row["baseline_diff_elements"],
                    "override_diff_elements": row["override_diff_elements"],
                    "override_diff_frac": row["override_diff_frac"],
                    "override_mse": row["override_mse"],
                    "override_max_abs": row["override_max_abs"],
                }
                for row in by_site
                if row["compute_class"] == "non_mma" and row["override_diff_elements"] > 0
            ),
            key=lambda r: (
                -r["override_diff_elements"],
                -(r["override_max_abs"] if r["override_max_abs"] is not None else -1.0),
                r["site"],
            ),
        )
        non_mma_parity_gate = {
            "status": "PASS" if non_mma_over.diff_elements == 0 else "FAIL",
            "baseline_status": "PASS" if non_mma_base.diff_elements == 0 else "FAIL",
            "site_count": len(non_mma_sites),
            "elements": non_mma_over.elements if non_mma_over.elements > 0 else non_mma_base.elements,
            "baseline_diff_elements": non_mma_base.diff_elements,
            "baseline_diff_frac": non_mma_base.diff_frac(),
            "baseline_mse": non_mma_base.mse(),
            "baseline_max_abs": non_mma_base.max_abs,
            "override_diff_elements": non_mma_over.diff_elements,
            "override_diff_frac": non_mma_over.diff_frac(),
            "override_mse": non_mma_over.mse(),
            "override_max_abs": non_mma_over.max_abs,
            "diff_elements": non_mma_over.diff_elements,
            "diff_frac": non_mma_over.diff_frac(),
            "failing_site_types": non_mma_failing_site_types,
            "failing_sites": non_mma_failing_sites,
        }

    return {
        "n_prompts": len(prompt_ids),
        "prompt_ids": prompt_ids,
        "eval_steps": list(eval_steps),
        "n_steps": len(eval_steps),
        "baseline_source": baseline_source,
        "load_seconds": load_seconds,
        "baseline_seconds": baseline_seconds,
        "override_seconds": override_seconds,
        "overall": _compare_pair_stats(overall_base, overall_over),
        "non_mma_parity_gate": non_mma_parity_gate,
        "by_site_type": by_site_type,
        "by_site": by_site,
    }


def _load_reference_prompts_with_fallback(
    reference_dir: Path,
    *,
    continuations_from: Path | None = None,
) -> tuple[list[Any], str]:
    """Load `PromptInput` list for Tier-2 score mode, using `swappath.reference_prompts`."""
    from ..executor import PromptInput
    from ..record import read_record
    from ..swappath import reference_prompts

    rrec = read_record(reference_dir / "record.json")
    rec_cont = str(rrec["environment"]["continuations_from"])

    if continuations_from is None:
        try:
            return reference_prompts(reference_dir), rec_cont
        except FileNotFoundError:
            sibling = reference_dir.parent / Path(rec_cont).name
            if not (sibling / "tokens.json").is_file():
                raise FileNotFoundError(
                    f"recorded continuations_from directory not found: {rec_cont!r} "
                    f"(also checked sibling {sibling}); pass continuations_from explicitly"
                )
            cont_dir = sibling
    else:
        cont_dir = Path(continuations_from)

    if rrec["workload"]["mode"] != "score":
        raise ValueError("Tier-2 evaluation is measured in score mode; the reference must be a score run")
    inputs = json.loads((reference_dir / "inputs.json").read_text())["inputs"]
    conts = json.loads((cont_dir / "tokens.json").read_text())
    prompts: list[Any] = []
    for pid, ids in inputs.items():
        c = conts[pid]
        if ids[len(ids) - len(c) :] != c:
            raise ValueError(f"{pid}: reference inputs do not end with the recorded continuation")
        prompts.append(PromptInput(pid, tuple(ids[: len(ids) - len(c)]), tuple(c)))
    return prompts, str(cont_dir)


def _summarize_probe_logits(
    ref_logits: Mapping[str, Any],
    tgt_logits: Mapping[str, Any],
    *,
    boot: int,
) -> dict[str, Any]:
    from ..metrics import logit_case_stats, summarize

    if sorted(ref_logits) != sorted(tgt_logits):
        raise ValueError(
            f"probe logit prompt keys differ ({len(ref_logits)} vs {len(tgt_logits)})"
        )
    per_case = {k: logit_case_stats(ref_logits[k], tgt_logits[k]) for k in sorted(ref_logits)}
    pooled = dict(summarize(per_case, boot=boot))

    scored_with_pos = [k for k, st in per_case.items() if int(st["positions"]) > 0]
    ref_seq_cases = len(scored_with_pos)
    ref_seq_equal = sum(
        1 for k in scored_with_pos if int(per_case[k]["top1"]) == int(per_case[k]["positions"])
    )
    pooled["ref_input_seq_equal"] = ref_seq_equal
    pooled["ref_input_seq_cases"] = ref_seq_cases
    pooled["ref_input_seq_equal_frac"] = (ref_seq_equal / ref_seq_cases) if ref_seq_cases > 0 else 0.0
    return pooled


def _tier2_delta(over: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "raw_logit_mse_ratio": _safe_ratio(over.get("raw_logit_mse"), base.get("raw_logit_mse")),
        "prob_mse_ratio": _safe_ratio(over.get("prob_mse"), base.get("prob_mse")),
        "forward_kl_ratio": _safe_ratio(over.get("forward_kl"), base.get("forward_kl")),
        "equal_bits_frac_delta": (
            (over["equal_bits_frac"] - base["equal_bits_frac"])
            if over.get("equal_bits_frac") is not None and base.get("equal_bits_frac") is not None
            else None
        ),
        "top1_frac_delta": over["top1_frac"] - base["top1_frac"],
        "ord5_frac_delta": over["ord5_frac"] - base["ord5_frac"],
        "set5_frac_delta": over["set5_frac"] - base["set5_frac"],
        "ref_input_seq_equal_frac_delta": (
            over["ref_input_seq_equal_frac"] - base["ref_input_seq_equal_frac"]
        ),
    }


# ------------------------------------------------------- eval-kernel rendering


def render_eval_kernel_markdown(summary: Mapping[str, Any]) -> str:
    """Render a Markdown report for Tier-1 and/or Tier-2 kernel override evaluation."""
    lines: list[str] = ["# Kernel Override Evaluation Report", ""]

    verdict_parts: list[str] = []
    t1 = summary.get("tier1")
    t2 = summary.get("tier2")
    if t1 is not None:
        ov = t1["overall"]
        t1_msg = (
            f"Tier-1 ({t1['n_steps']} sites, {t1['n_prompts']} prompt(s)): "
            f"local MSE {_fmt_float(ov['baseline_mse'])} -> {_fmt_float(ov['override_mse'])} "
            f"({_fmt_ratio(ov['mse_ratio'])}, RMSE reduction {_fmt_pct(ov['rmse_reduction'])})"
        )
        gate = t1.get("non_mma_parity_gate")
        if isinstance(gate, Mapping):
            t1_msg += (
                f"; Non-MMA Parity Gate={gate['status']} "
                f"({gate['baseline_diff_elements']} -> {gate['override_diff_elements']} diff elems)"
            )
        verdict_parts.append(t1_msg)
    if t2 is not None:
        o2 = t2["override_vs_reference"]
        b2 = t2.get("baseline_vs_reference")
        if b2 is not None:
            d2 = t2["delta"]
            verdict_parts.append(
                f"Tier-2 ({o2['cases']} prompts): "
                f"Logit MSE {_fmt_float(b2['raw_logit_mse'])} -> {_fmt_float(o2['raw_logit_mse'])} "
                f"({_fmt_ratio(d2['raw_logit_mse_ratio'])}), "
                f"Top-1 {_fmt_pct(b2['top1_frac'])} -> {_fmt_pct(o2['top1_frac'])}, "
                f"Ref-Seq {_fmt_pct(b2['ref_input_seq_equal_frac'])} -> {_fmt_pct(o2['ref_input_seq_equal_frac'])}"
            )
        else:
            verdict_parts.append(
                f"Tier-2 ({o2['cases']} prompts): "
                f"Bit-eq {_fmt_pct(o2.get('equal_bits_frac'))}, "
                f"Logit MSE {_fmt_float(o2['raw_logit_mse'])}, "
                f"Forward KL {_fmt_float(o2['forward_kl'])}, "
                f"Top-1 {_fmt_pct(o2['top1_frac'])}, "
                f"Ref-Seq {_fmt_pct(o2['ref_input_seq_equal_frac'])}"
            )

    lines.append(f"**Verdict:** {'; '.join(verdict_parts) if verdict_parts else 'No tiers evaluated.'}")
    lines.append("")
    if summary.get("override_spec"):
        lines.append(f"- **Override spec:** `{summary['override_spec']}`")
    if summary.get("non_mma_override_spec"):
        lines.append(f"- **Non-MMA override spec:** `{summary['non_mma_override_spec']}`")
    cc_filter = summary.get("compute_class")
    if cc_filter and cc_filter != "all":
        lines.append(f"- **Compute class filter:** `{cc_filter}`")
    lines.append(f"- **Tier:** `{summary.get('tier', '')}`")
    lines.append(f"- **Device:** `{summary.get('device', '')}`")
    lines.append(f"- **Reference run:** `{summary.get('reference_dir', '')}`")
    if summary.get("target_run_dir"):
        lines.append(f"- **Baseline target run:** `{summary['target_run_dir']}`")
    lines.append(f"- **Override stack:** {_stack_summary_line(summary.get('override_stack', {}))}")
    labels = summary.get("labels") or []
    if labels:
        lines.append(f"- **Labels:** {'; '.join(str(x) for x in labels)}")
    lines.append("")

    if t1 is not None:
        lines.append("## Tier 1: Isolated Operator Replay (Baseline vs Override)")
        lines.append("")
        ov = t1["overall"]
        lines.append(
            f"Evaluated **{t1['n_steps']}** site(s) across **{t1['n_prompts']}** prompt(s) "
            f"(baseline source: `{t1['baseline_source']}`; load {t1['load_seconds']:.1f}s, "
            f"baseline {t1['baseline_seconds']:.1f}s, override {t1['override_seconds']:.1f}s)."
        )
        lines.append("")
        gate = t1.get("non_mma_parity_gate")
        if isinstance(gate, Mapping):
            lines.append(f"### Gate 1 — Non-MMA Parity Gate (`{gate['status']}`)")
            lines.append("")
            lines.append(
                f"- **Status:** `{gate['status']}` (baseline: `{gate.get('baseline_status', '--')}`) across "
                f"**{gate['site_count']}** `non_mma` site(s) ({gate['elements']} elements)"
            )
            lines.append(
                f"- **Differing elements:** `{gate['baseline_diff_elements']}` -> "
                f"`{gate['override_diff_elements']}` "
                f"({_fmt_pct(gate['baseline_diff_frac'])} -> {_fmt_pct(gate['override_diff_frac'])}; "
                f"max |diff| {_fmt_float(gate['baseline_max_abs'])} -> {_fmt_float(gate['override_max_abs'])})"
            )
            failing_types = gate.get("failing_site_types") or []
            if failing_types:
                still_bad = ", ".join(
                    f"`{r['site_type']}` ({r['baseline_diff_elements']} -> {r['override_diff_elements']} elems)"
                    for r in failing_types
                )
                lines.append(f"- **Still failing non-MMA site types:** {still_bad}")
            lines.append("")
        lines.append(
            "| Scope | Class | Sites | Base Diff % | Over Diff % | Base MSE | Over MSE | MSE Ratio "
            "| RMSE Reduction | Base Max |diff| | Over Max |diff| |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        overall_cls = f"`{cc_filter}`" if cc_filter and cc_filter != "all" else "--"
        lines.append(
            f"| **overall** | {overall_cls} | {t1['n_steps']} | {_fmt_pct(ov['baseline_diff_frac'])} | "
            f"{_fmt_pct(ov['override_diff_frac'])} | {_fmt_float(ov['baseline_mse'])} | "
            f"{_fmt_float(ov['override_mse'])} | {_fmt_ratio(ov['mse_ratio'])} | "
            f"{_fmt_pct(ov['rmse_reduction'])} | {_fmt_float(ov['baseline_max_abs'])} | "
            f"{_fmt_float(ov['override_max_abs'])} |"
        )
        for row in t1.get("by_site_type", ()):
            cls_cell = f"`{row['compute_class']}`" if row.get("compute_class") else "--"
            lines.append(
                f"| `{row['site_type']}` | {cls_cell} | {row['site_count']} | {_fmt_pct(row['baseline_diff_frac'])} | "
                f"{_fmt_pct(row['override_diff_frac'])} | {_fmt_float(row['baseline_mse'])} | "
                f"{_fmt_float(row['override_mse'])} | {_fmt_ratio(row['mse_ratio'])} | "
                f"{_fmt_pct(row['rmse_reduction'])} | {_fmt_float(row['baseline_max_abs'])} | "
                f"{_fmt_float(row['override_max_abs'])} |"
            )
        lines.append("")

        top_sites = list(t1.get("by_site", ()))[:15]
        if top_sites:
            lines.append("### Top Evaluated Sites (Ranked by Baseline Local MSE)")
            lines.append("")
            lines.append(
                "| Site | Base Diff % | Over Diff % | Base MSE | Over MSE | MSE Ratio | RMSE Reduction |"
            )
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for row in top_sites:
                lines.append(
                    f"| `{row['site']}` | {_fmt_pct(row['baseline_diff_frac'])} | "
                    f"{_fmt_pct(row['override_diff_frac'])} | {_fmt_float(row['baseline_mse'])} | "
                    f"{_fmt_float(row['override_mse'])} | {_fmt_ratio(row['mse_ratio'])} | "
                    f"{_fmt_pct(row['rmse_reduction'])} |"
                )
            lines.append("")

    if t2 is not None:
        lines.append("## Tier 2: Full-Model Score-Mode Logits")
        lines.append("")
        o2 = t2["override_vs_reference"]
        b2 = t2.get("baseline_vs_reference")
        d2 = t2.get("delta")
        lines.append(
            f"Scored **{o2['cases']}** prompt(s) ({o2['positions']} continuation positions) "
            f"into `{t2['run_dir']}` in {t2['run_seconds']:.1f}s."
        )
        lines.append("")
        if b2 is not None and d2 is not None:
            lines.append("| Metric | Baseline vs Ref | Override vs Ref | Change |")
            lines.append("| --- | ---: | ---: | ---: |")
            lines.append(
                f"| Bit-eq (%) | {_fmt_pct(b2.get('equal_bits_frac'))} | "
                f"{_fmt_pct(o2.get('equal_bits_frac'))} | {_fmt_signed_pct(d2.get('equal_bits_frac_delta'))} |"
            )
            lines.append(
                f"| Raw-logit MSE [95% CI] | {_fmt_val_ci(b2.get('raw_logit_mse'), b2.get('raw_logit_mse_ci95'))} | "
                f"{_fmt_val_ci(o2.get('raw_logit_mse'), o2.get('raw_logit_mse_ci95'))} | "
                f"{_fmt_ratio(d2.get('raw_logit_mse_ratio'))} |"
            )
            lines.append(
                f"| Prob MSE [95% CI] | {_fmt_val_ci(b2.get('prob_mse'), b2.get('prob_mse_ci95'))} | "
                f"{_fmt_val_ci(o2.get('prob_mse'), o2.get('prob_mse_ci95'))} | "
                f"{_fmt_ratio(d2.get('prob_mse_ratio'))} |"
            )
            lines.append(
                f"| Forward KL [95% CI] | {_fmt_val_ci(b2.get('forward_kl'), b2.get('forward_kl_ci95'))} | "
                f"{_fmt_val_ci(o2.get('forward_kl'), o2.get('forward_kl_ci95'))} | "
                f"{_fmt_ratio(d2.get('forward_kl_ratio'))} |"
            )
            lines.append(
                f"| Top-1 (%) | {_fmt_pct(b2.get('top1_frac'))} | {_fmt_pct(o2.get('top1_frac'))} | "
                f"{_fmt_signed_pct(d2.get('top1_frac_delta'))} |"
            )
            lines.append(
                f"| Ord-5 (%) | {_fmt_pct(b2.get('ord5_frac'))} | {_fmt_pct(o2.get('ord5_frac'))} | "
                f"{_fmt_signed_pct(d2.get('ord5_frac_delta'))} |"
            )
            lines.append(
                f"| Set-5 (%) | {_fmt_pct(b2.get('set5_frac'))} | {_fmt_pct(o2.get('set5_frac'))} | "
                f"{_fmt_signed_pct(d2.get('set5_frac_delta'))} |"
            )
            lines.append(
                f"| Ref-Seq (%) | {_fmt_pct(b2.get('ref_input_seq_equal_frac'))} | "
                f"{_fmt_pct(o2.get('ref_input_seq_equal_frac'))} | "
                f"{_fmt_signed_pct(d2.get('ref_input_seq_equal_frac_delta'))} |"
            )
        else:
            lines.append("| Metric | Override vs Ref |")
            lines.append("| --- | ---: |")
            lines.append(f"| Bit-eq (%) | {_fmt_pct(o2.get('equal_bits_frac'))} |")
            lines.append(
                f"| Raw-logit MSE [95% CI] | {_fmt_val_ci(o2.get('raw_logit_mse'), o2.get('raw_logit_mse_ci95'))} |"
            )
            lines.append(
                f"| Prob MSE [95% CI] | {_fmt_val_ci(o2.get('prob_mse'), o2.get('prob_mse_ci95'))} |"
            )
            lines.append(
                f"| Forward KL [95% CI] | {_fmt_val_ci(o2.get('forward_kl'), o2.get('forward_kl_ci95'))} |"
            )
            lines.append(f"| Top-1 (%) | {_fmt_pct(o2.get('top1_frac'))} |")
            lines.append(f"| Ord-5 (%) | {_fmt_pct(o2.get('ord5_frac'))} |")
            lines.append(f"| Set-5 (%) | {_fmt_pct(o2.get('set5_frac'))} |")
            lines.append(f"| Ref-Seq (%) | {_fmt_pct(o2.get('ref_input_seq_equal_frac'))} |")
        lines.append("")

    return "\n".join(lines)


def render_eval_kernel_terminal(summary: Mapping[str, Any]) -> str:
    """Render a concise terminal summary of a kernel override evaluation."""
    header_parts: list[str] = ["Kernel Eval"]
    if summary.get("override_spec"):
        header_parts.append(f"override={summary['override_spec']}")
    if summary.get("non_mma_override_spec"):
        header_parts.append(f"non_mma_override={summary['non_mma_override_spec']}")
    cc_filter = summary.get("compute_class")
    if cc_filter and cc_filter != "all":
        header_parts.append(f"class={cc_filter}")
    header_parts.append(f"tier={summary.get('tier', '')}")
    header_parts.append(f"device={summary.get('device', '')}")
    lines: list[str] = [" | ".join(header_parts)]
    t1 = summary.get("tier1")
    if t1 is not None:
        ov = t1["overall"]
        lines.append(
            f"Tier 1 ({t1['n_steps']} sites, {t1['n_prompts']} prompts): "
            f"diff {_fmt_pct(ov['baseline_diff_frac'])} -> {_fmt_pct(ov['override_diff_frac'])} | "
            f"MSE {_fmt_float(ov['baseline_mse'])} -> {_fmt_float(ov['override_mse'])} "
            f"({_fmt_ratio(ov['mse_ratio'])}, RMSE red {_fmt_pct(ov['rmse_reduction'])})"
        )
        gate = t1.get("non_mma_parity_gate")
        if isinstance(gate, Mapping):
            lines.append(
                f"Gate 1 — Non-MMA Parity Gate: {gate['status']} "
                f"(baseline {gate['baseline_diff_elements']} -> override {gate['override_diff_elements']} "
                f"/ {gate['elements']} elems across {gate['site_count']} sites, "
                f"max|diff|={_fmt_float(gate['override_max_abs'])})"
            )
        for row in list(t1.get("by_site_type", ()))[:4]:
            lines.append(
                f"  {row['site_type']:<16s} "
                f"mse={_fmt_float(row['baseline_mse']):>9s} -> {_fmt_float(row['override_mse']):<9s} "
                f"({_fmt_ratio(row['mse_ratio']):>6s}, red={_fmt_pct(row['rmse_reduction'])})"
            )
    t2 = summary.get("tier2")
    if t2 is not None:
        o2 = t2["override_vs_reference"]
        b2 = t2.get("baseline_vs_reference")
        if b2 is not None:
            d2 = t2["delta"]
            lines.append(
                f"Tier 2 ({o2['cases']} prompts): "
                f"Bit-eq {_fmt_pct(b2.get('equal_bits_frac'))} -> {_fmt_pct(o2.get('equal_bits_frac'))} | "
                f"MSE {_fmt_float(b2['raw_logit_mse'])} -> {_fmt_float(o2['raw_logit_mse'])} "
                f"({_fmt_ratio(d2['raw_logit_mse_ratio'])}) | "
                f"KL {_fmt_float(b2['forward_kl'])} -> {_fmt_float(o2['forward_kl'])}"
            )
            lines.append(
                f"  Top-1 {_fmt_pct(b2['top1_frac'])} -> {_fmt_pct(o2['top1_frac'])} | "
                f"Ord-5 {_fmt_pct(b2['ord5_frac'])} -> {_fmt_pct(o2['ord5_frac'])} | "
                f"Set-5 {_fmt_pct(b2['set5_frac'])} -> {_fmt_pct(o2['set5_frac'])} | "
                f"Ref-Seq {_fmt_pct(b2['ref_input_seq_equal_frac'])} -> {_fmt_pct(o2['ref_input_seq_equal_frac'])}"
            )
        else:
            lines.append(
                f"Tier 2 ({o2['cases']} prompts): "
                f"Bit-eq {_fmt_pct(o2.get('equal_bits_frac'))} | "
                f"MSE {_fmt_float(o2['raw_logit_mse'])} | KL {_fmt_float(o2['forward_kl'])} | "
                f"Top-1 {_fmt_pct(o2['top1_frac'])} | Ord-5 {_fmt_pct(o2['ord5_frac'])} | "
                f"Set-5 {_fmt_pct(o2['set5_frac'])} | Ref-Seq {_fmt_pct(o2['ref_input_seq_equal_frac'])}"
            )
    return "\n".join(lines)


# --------------------------------------------------------------- run_eval_kernel


def run_eval_kernel(
    reference_dir: Path,
    model_path: Path,
    sites_path: Path,
    inventory_path: Path,
    override_spec: str | None = None,
    out_dir: Path | None = None,
    *,
    non_mma_override_spec: str | None = None,
    compute_class: str = "all",
    tier: str = "1",
    target_run_dir: Path | None = None,
    ref_inventory_path: Path | None = None,
    device: str = "cuda:0",
    steps: tuple[str, ...] | None = None,
    boot: int = 10000,
    checkpoint_verified: bool = False,
    kind: str = "matched",
    cross_generation: bool = False,
    purpose: str = "",
    baseline_replay: Path | None = None,
    prompts_json: Path | None = None,
    max_prompts: int | None = None,
    continuations_from: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a drop-in `linear_override` and/or `non_mma_override` kernel via
    Tier-1 isolated operator replay, Tier-2 full-model score mode, or both.

    Refuses to overwrite a non-empty `out_dir`.
    """
    if tier not in ("1", "2", "both"):
        raise ValueError(f"tier must be '1', '2', or 'both', got {tier!r}")
    _validate_compute_class(compute_class)
    if out_dir is None:
        raise ValueError("out_dir is required")
    if override_spec is not None and not str(override_spec).strip():
        override_spec = None
    if non_mma_override_spec is not None and not str(non_mma_override_spec).strip():
        non_mma_override_spec = None
    if override_spec is None and non_mma_override_spec is None:
        raise ValueError(
            "run_eval_kernel requires at least one of override_spec or non_mma_override_spec"
        )

    out_dir = _ensure_writable_out_dir(out_dir)
    reference_dir = Path(reference_dir)
    model_path = Path(model_path)
    sites_path = Path(sites_path)
    inventory_path = Path(inventory_path)
    if target_run_dir is not None:
        target_run_dir = Path(target_run_dir)
    if ref_inventory_path is not None:
        ref_inventory_path = Path(ref_inventory_path)

    import torch
    from safetensors.torch import load_file

    from .. import override
    from ..executor import HFExecutor, environment, load_model, realize_components
    from ..inventory import load_inventory
    from ..levels import Level, Side, Track
    from ..metrics import site_value_stats
    from ..model import ModelSpec
    from ..record import RunRecord, RunRole, _to_jsonable, check_target_environment, read_record, validate_pair, write_record
    from ..sites import EXTERNAL_INPUTS, load_site_list
    from ..stack import Component, stack_from_dict
    from ..swap import Swap, SwapKind
    from ..tier1 import Tier1Harness
    from ..workload import Capture, InputSet, Mode, Workload

    linear_selector: str | None = None
    if override_spec is not None:
        _, _, linear_selector = override.parse_override_spec(override_spec)
    non_mma_selector: str | None = None
    if non_mma_override_spec is not None:
        _, _, non_mma_selector = override.parse_non_mma_override_spec(non_mma_override_spec)

    rrec = read_record(reference_dir / "record.json")

    if target_run_dir is not None:
        trec = read_record(target_run_dir / "record.json")
        labels = validate_pair(rrec, trec, kind, cross_generation, purpose)
        check_target_environment(trec, model_path, device, checkpoint_verified)
        base_stack = stack_from_dict(trec["stack"])
    else:
        rev = str(rrec["model"]["revision"])
        if not checkpoint_verified and rev not in str(model_path.resolve()):
            raise ValueError(
                f"checkpoint path does not contain the recorded revision {rev}; pass "
                "--checkpoint-verified after checking it is the same checkpoint"
            )
        base_stack, labels = _derive_target_stack(
            rrec,
            device=device,
            cross_generation=cross_generation,
        )

    base_components = tuple(
        c for c in base_stack.components if c.role not in ("linear_override", "non_mma_override")
    )
    added_components: list[Any] = []
    if override_spec is not None:
        added_components.append(Component("linear_override", override_spec, "override"))
    if non_mma_override_spec is not None:
        added_components.append(Component("non_mma_override", non_mma_override_spec, "override"))
    override_components = base_components + tuple(added_components)
    override_stack = dataclasses.replace(base_stack, components=override_components)

    sites = load_site_list(sites_path)
    inv = load_inventory(inventory_path, sites.n_layers)
    if ref_inventory_path is not None:
        # Validate inventory compatibility if reference inventory was also provided.
        from ..inventory import compared_sites

        compared_sites(sites, load_inventory(ref_inventory_path, sites.n_layers), inv)

    tier1_summary: dict[str, Any] | None = None
    tier2_summary: dict[str, Any] | None = None

    # ------------------------------------------------------------------ Tier 1
    if tier in ("1", "both"):
        if any(c.role == "fp8_linear" for c in base_components):
            raise ValueError(
                "tier 1 with FP8 linears is not supported: weights would be quantized on CPU, "
                "while full runs quantize on the device"
            )
        cap_files = _select_capture_files(
            reference_dir,
            prompts_json=prompts_json,
            max_prompts=max_prompts,
        )

        t_load0 = time.perf_counter()
        model = load_model(model_path, dict(base_stack.settings), "cpu", base_components)
        realize_components(model, base_components, dict(base_stack.settings))
        load_seconds = time.perf_counter() - t_load0

        harness = Tier1Harness(model, inv, sites, device)

        if steps is not None:
            eval_steps: list[str] = []
            for s in steps:
                st = sites.step(s)
                if set(st.inputs) & EXTERNAL_INPUTS:
                    raise ValueError(
                        f"{s} is fed by tokens or positions; tier 1 replays operators on recorded tensors"
                    )
                if compute_class != "all" and st.compute_class.value != compute_class:
                    continue
                eval_steps.append(s)
            if not eval_steps:
                raise ValueError(
                    f"none of the requested steps {list(steps)} match compute_class={compute_class!r}"
                )
        else:
            eval_steps = _infer_eval_steps(
                model,
                inv,
                sites,
                override,
                override_spec=override_spec,
                linear_selector=linear_selector,
                non_mma_override_spec=non_mma_override_spec,
                non_mma_selector=non_mma_selector,
                compute_class=compute_class,
            )

        baseline_by_prompt: dict[str, dict[str, dict[str, Any]]] = {}
        if baseline_replay is not None:
            replay_data = json.loads(Path(baseline_replay).read_text())
            replay_prompts = replay_data.get("prompts") or {}
            for f in cap_files:
                stem = f.name[: -len(".safetensors")]
                if stem not in replay_prompts:
                    raise KeyError(f"baseline_replay {baseline_replay} lacks prompt {stem!r}")
                pmap = replay_prompts[stem]
                baseline_by_prompt[stem] = {}
                for s in eval_steps:
                    if s not in pmap or "local" not in pmap[s]:
                        raise KeyError(f"baseline_replay {baseline_replay} lacks local stats for {stem}/{s}")
                    baseline_by_prompt[stem][s] = dict(pmap[s]["local"])
            baseline_seconds = 0.0
            baseline_source = str(baseline_replay)
        else:
            t_base0 = time.perf_counter()
            for f in cap_files:
                stem = f.name[: -len(".safetensors")]
                ref = load_file(str(f))
                with torch.no_grad():
                    base_out = harness.replay(eval_steps, ref)
                baseline_by_prompt[stem] = {
                    s: site_value_stats(ref[s], base_out[s].cpu()) for s in eval_steps
                }
                del ref, base_out
            baseline_seconds = time.perf_counter() - t_base0
            baseline_source = "tier1_replay"

        # Apply linear and/or non-MMA overrides in place on the CPU-loaded model and refresh harness maps.
        if override_spec is not None:
            override.apply_linear_override(model, override_spec)
        if non_mma_override_spec is not None:
            override.apply_non_mma_override(model, non_mma_override_spec)
        harness.modules = dict(model.named_modules())
        harness._on_device.clear()

        override_by_prompt: dict[str, dict[str, dict[str, Any]]] = {}
        t_over0 = time.perf_counter()
        for f in cap_files:
            stem = f.name[: -len(".safetensors")]
            ref = load_file(str(f))
            with torch.no_grad():
                over_out = harness.replay(eval_steps, ref)
            override_by_prompt[stem] = {
                s: site_value_stats(ref[s], over_out[s].cpu()) for s in eval_steps
            }
            del ref, over_out
        override_seconds = time.perf_counter() - t_over0

        del harness, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tier1_summary = _summarize_tier1(
            eval_steps,
            baseline_by_prompt,
            override_by_prompt,
            baseline_source=baseline_source,
            load_seconds=load_seconds,
            baseline_seconds=baseline_seconds,
            override_seconds=override_seconds,
            sites=sites,
        )
        tier1_raw = {
            "override_spec": override_spec,
            "non_mma_override_spec": non_mma_override_spec,
            "compute_class": compute_class,
            "eval_steps": eval_steps,
            "baseline_source": baseline_source,
            "prompts": {
                stem: {
                    s: {"baseline": baseline_by_prompt[stem][s], "override": override_by_prompt[stem][s]}
                    for s in eval_steps
                }
                for stem in override_by_prompt
            },
        }
        (out_dir / "tier1_replay.json").write_text(json.dumps(tier1_raw, indent=1) + "\n")

    # ------------------------------------------------------------------ Tier 2
    if tier in ("2", "both"):
        ref_probe_path = reference_dir / "probe_logits.safetensors"
        if not ref_probe_path.is_file():
            raise FileNotFoundError(
                f"Tier-2 evaluation requires full probe logits at {ref_probe_path}"
            )
        prompts, resolved_cont = _load_reference_prompts_with_fallback(
            reference_dir,
            continuations_from=continuations_from,
        )
        w = rrec["workload"]
        workload = Workload(
            w["name"],
            Track(w["track"]),
            Mode(w["mode"]),
            InputSet(**w["inputs"]),
            max_new_tokens=w["max_new_tokens"],
            top_k_saved=w["top_k_saved"],
        )
        m = rrec["model"]
        model_spec = ModelSpec(m["hf_id"], m["revision"], m.get("family"), m.get("variant"))

        ref_logit_prompts = int((rrec.get("capture") or {}).get("logit_prompts", len(prompts)))
        capture = Capture(probe_prompts=0, steps=(), logit_prompts=ref_logit_prompts)

        tier2_run_dir = out_dir / "tier2_run"
        t_run0 = time.perf_counter()
        # HFExecutor.__init__ calls realize_components(model, components, settings), which applies overrides.
        model = load_model(model_path, dict(override_stack.settings), device, override_stack.components)
        started = datetime.now(timezone.utc).isoformat()
        outputs = HFExecutor(
            model,
            dict(override_stack.settings),
            inv,
            override_stack.components,
        ).run(workload, prompts, capture, tier2_run_dir)
        run_seconds = time.perf_counter() - t_run0

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        env = environment()
        env.update(
            {
                "continuations_from": resolved_cont,
                "reference_run": str(reference_dir),
            }
        )
        if override_spec is not None:
            env["linear_override"] = override_spec
        if non_mma_override_spec is not None:
            env["non_mma_override"] = non_mma_override_spec
        swap_parts: list[str] = []
        if override_spec is not None:
            swap_parts.append(f"linear_override:{override_spec}")
        if non_mma_override_spec is not None:
            swap_parts.append(f"non_mma_override:{non_mma_override_spec}")
        override_swap = Swap(
            name="+".join(swap_parts),
            kind=SwapKind.KERNEL,
            side=Side.TARGET,
            levels=(Level.L1_KERNEL, Level.L2_OPERATOR),
            components=tuple(added_components),
        )
        record = RunRecord(
            run_id=tier2_run_dir.name,
            role=RunRole.TARGET,
            created_at=started,
            model=model_spec,
            stack=override_stack,
            workload=workload,
            capture=capture,
            swaps=(override_swap,),
            environment=env,
            outputs=outputs,
        )
        write_record(record, tier2_run_dir / "record.json")

        ref_logits = load_file(str(ref_probe_path))
        over_logits = load_file(str(tier2_run_dir / "probe_logits.safetensors"))
        override_vs_ref = _summarize_probe_logits(ref_logits, over_logits, boot=boot)

        baseline_vs_ref: dict[str, Any] | None = None
        delta: dict[str, Any] | None = None
        if target_run_dir is not None:
            tgt_probe_path = target_run_dir / "probe_logits.safetensors"
            if tgt_probe_path.is_file():
                tgt_logits = load_file(str(tgt_probe_path))
                baseline_vs_ref = _summarize_probe_logits(ref_logits, tgt_logits, boot=boot)
                delta = _tier2_delta(override_vs_ref, baseline_vs_ref)

        tier2_summary = {
            "run_dir": str(tier2_run_dir),
            "run_seconds": run_seconds,
            "boot": boot,
            "override_vs_reference": override_vs_ref,
            "baseline_vs_reference": baseline_vs_ref,
            "delta": delta,
        }

    summary: dict[str, Any] = {
        "override_spec": override_spec,
        "non_mma_override_spec": non_mma_override_spec,
        "compute_class": compute_class,
        "tier": tier,
        "device": device,
        "reference_dir": str(reference_dir),
        "target_run_dir": str(target_run_dir) if target_run_dir is not None else None,
        "labels": labels,
        "environment": environment(),
        "base_stack": _to_jsonable(base_stack),
        "override_stack": _to_jsonable(override_stack),
        "tier1": tier1_summary,
        "tier2": tier2_summary,
    }

    (out_dir / "eval_kernel_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "eval_kernel_report.md").write_text(render_eval_kernel_markdown(summary))
    return summary


__all__ = [
    "VALID_COMPUTE_CLASSES",
    "render_drilldown_markdown",
    "render_drilldown_terminal",
    "render_eval_kernel_markdown",
    "render_eval_kernel_terminal",
    "run_drilldown",
    "run_eval_kernel",
    "site_type_of",
    "suggest_non_mma_selector_for_site_type",
    "suggest_selector_for_site_type",
    "summarize_replay",
]
