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
) -> dict[str, Any]:
    """Summarize a `replay.json` payload (CPU-only) by site type and individual site.

    Accepts either a `Path` to a JSON file matching `scripts/replay_local.py`'s
    schema or an already-loaded mapping. Integer sites (such as MoE selected
    experts where `sq_err` and `max_abs` are `None`) are handled cleanly.
    """
    if top_n < 0:
        raise ValueError(f"top_n must be >= 0, got {top_n}")
    if isinstance(replay_source, (str, Path)):
        path = Path(replay_source)
        data: Mapping[str, Any] = json.loads(path.read_text())
    else:
        data = replay_source

    prompts = data.get("prompts")
    if not isinstance(prompts, Mapping) or not prompts:
        raise ValueError("replay payload has no prompts to summarize")

    prompt_ids = list(prompts.keys())

    type_local: dict[str, _StatAccumulator] = {}
    type_accum: dict[str, _StatAccumulator] = {}
    type_sites: dict[str, set[str]] = {}

    site_local: dict[str, _StatAccumulator] = {}
    site_accum: dict[str, _StatAccumulator] = {}

    first_local_mismatch: list[dict[str, Any]] = []

    for stem in prompt_ids:
        site_map = prompts[stem]
        if not isinstance(site_map, Mapping):
            raise ValueError(f"prompt {stem!r}: expected mapping of site -> stats")
        found_first = False
        for site_id, entry in site_map.items():
            stype = site_type_of(site_id)
            type_sites.setdefault(stype, set()).add(site_id)

            tl = type_local.setdefault(stype, _StatAccumulator())
            ta = type_accum.setdefault(stype, _StatAccumulator())
            sl = site_local.setdefault(site_id, _StatAccumulator())
            sa = site_accum.setdefault(site_id, _StatAccumulator())

            loc = entry.get("local")
            acc = entry.get("accumulated")
            if loc is not None:
                tl.add(loc)
                sl.add(loc)
                if not found_first:
                    eq = loc.get("equal_bits")
                    n = int(loc["elements"])
                    if eq is not None and int(eq) < n:
                        found_first = True
                        first_local_mismatch.append(
                            {
                                "prompt": stem,
                                "site": site_id,
                                "site_type": stype,
                                "diff_elements": n - int(eq),
                                "elements": n,
                                "max_abs": float(loc["max_abs"]) if loc.get("max_abs") is not None else None,
                            }
                        )
            if acc is not None:
                ta.add(acc)
                sa.add(acc)

    by_site_type: list[dict[str, Any]] = []
    for stype in type_sites:
        tl = type_local[stype]
        ta = type_accum[stype]
        by_site_type.append(
            {
                "site_type": stype,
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

    by_site_type.sort(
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
        all_sites.append(
            {
                "site": site_id,
                "site_type": site_type_of(site_id),
                "elements": sl.elements if sl.elements > 0 else sa.elements,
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
    top_local_sites = all_sites[:top_n] if top_n > 0 else []

    top_offender: dict[str, Any] | None = None
    for row in by_site_type:
        if row["local_diff_frac"] > 0.0:
            top_offender = {
                "site_type": row["site_type"],
                "local_diff_frac": row["local_diff_frac"],
                "local_mse": row["local_mse"],
                "suggested_selector": suggest_selector_for_site_type(row["site_type"]),
            }
            break

    return {
        "n_prompts": len(prompt_ids),
        "prompt_ids": prompt_ids,
        "total_sites": len(site_local),
        "environment": dict(data.get("environment") or {}),
        "labels": list(data.get("labels") or []),
        "target_stack": dict(data.get("target_stack") or {}),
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
    extras = [f"{role}={comps[role]}" for role in ("gemm", "attention", "experts", "linear_override") if role in comps]
    if extras:
        parts.append("[" + ", ".join(extras) + "]")
    return " ".join(parts)


# --------------------------------------------------------- drill-down rendering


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
        sel = offender.get("suggested_selector")
        sel_txt = f"; suggested override selector: `{sel}`" if sel else ""
        lines.append(
            f"**Verdict:** Top local mismatch source is `{st}` "
            f"({diff_s} of elements differ locally, local MSE {mse_s}{sel_txt})."
        )
    lines.append("")

    lines.append(f"- **Prompts replayed:** {summary.get('n_prompts', 0)}")
    lines.append(f"- **Compared sites:** {summary.get('total_sites', 0)}")
    lines.append(f"- **Target stack:** {_stack_summary_line(summary.get('target_stack', {}))}")
    labels = summary.get("labels") or []
    if labels:
        lines.append(f"- **Labels:** {'; '.join(str(x) for x in labels)}")
    lines.append("")

    # Table 1: by site type
    lines.append("## Local vs Accumulated Mismatch by Site Type")
    lines.append("")
    lines.append(
        "| Site Type | Sites | Local Diff % | Local MSE | Local RMSE | Local Max |diff| "
        "| Accum Diff % | Accum MSE | Selector |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in summary.get("by_site_type", ()):
        sel = suggest_selector_for_site_type(row["site_type"])
        sel_cell = f"`{sel}`" if sel else "--"
        lines.append(
            f"| `{row['site_type']}` | {row['site_count']} | {_fmt_pct(row['local_diff_frac'])} | "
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
            "| Site | Type | Local Diff % | Local MSE | Local RMSE | Local Max |diff| "
            "| Accum Diff % | Accum MSE |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in top_sites:
            lines.append(
                f"| `{row['site']}` | `{row['site_type']}` | {_fmt_pct(row['local_diff_frac'])} | "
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
        else:
            lines.append(
                f"Top local mismatch site type `{offender['site_type']}` does not map directly to a "
                "standard `nn.Linear` module selector. Inspect the top individual sites above or pass "
                "an explicit selector to `cmb eval-kernel --override <module:fn>@<selector>`."
            )
    lines.append("")
    return "\n".join(lines)


def render_drilldown_terminal(summary: Mapping[str, Any]) -> str:
    """Render a concise 10-15 line terminal summary of a drill-down replay."""
    lines: list[str] = [
        f"Drill-Down Summary | prompts={summary.get('n_prompts', 0)} | "
        f"sites={summary.get('total_sites', 0)} | target={_stack_summary_line(summary.get('target_stack', {}))}",
    ]
    offender = summary.get("top_offender")
    if offender is None:
        lines.append("Verdict:   EXACT MATCH (0 local mismatches across all compared sites)")
    else:
        sel = offender.get("suggested_selector") or "n/a"
        lines.append(
            f"Verdict:   #1 local mismatch = {offender['site_type']} "
            f"(local diff {_fmt_pct(offender['local_diff_frac'])}, "
            f"MSE {_fmt_float(offender['local_mse'])}, selector={sel})"
        )
    lines.append("Top site types (local diff % | local MSE | accum diff % | selector):")
    for row in list(summary.get("by_site_type", ()))[:5]:
        sel = suggest_selector_for_site_type(row["site_type"]) or "--"
        lines.append(
            f"  {row['site_type']:<18s} "
            f"local={_fmt_pct(row['local_diff_frac']):>7s}  "
            f"mse={_fmt_float(row['local_mse']):>10s}  "
            f"accum={_fmt_pct(row['accumulated_diff_frac']):>7s}  "
            f"selector={sel}"
        )
    if offender is not None and offender.get("suggested_selector"):
        lines.append(
            f"Next step: cmb eval-kernel --override <module:fn>@{offender['suggested_selector']} "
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
) -> dict[str, Any]:
    """Run drill-down analysis either from an existing `replay.json` (Mode A, CPU)
    or by executing live GPU local-vs-accumulated replay (Mode B).

    Refuses to overwrite a non-empty `out_dir`.
    """
    out_dir = _ensure_writable_out_dir(out_dir)

    if from_replay is not None:
        replay_path = Path(from_replay)
        if not replay_path.is_file():
            raise FileNotFoundError(f"replay file does not exist: {replay_path}")
        summary = summarize_replay(replay_path, top_n=top_n)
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
    summary = summarize_replay(result, top_n=top_n)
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
        if c.role == "linear_override":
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
    override_spec: str,
    selector: str,
    override_mod: Any,
) -> list[str]:
    from ..hf import step_capture_rules
    from ..sites import EXTERNAL_INPUTS

    matched_mods = set(override_mod.select_linear_modules(model, selector))
    by_step = {st: rule for st, rule, _ in step_capture_rules(inv)}
    eval_steps: list[str] = []
    for step in sites.steps:
        if set(step.inputs) & EXTERNAL_INPUTS:
            continue
        rule = by_step.get(step.id)
        if rule is None:
            continue
        # Require hook == "output" so steps hooking a linear's input (e.g. mlp.act on down_proj) are excluded.
        if rule.get("hook") == "output" and rule.get("module") in matched_mods:
            eval_steps.append(step.id)
    if not eval_steps:
        raise ValueError(
            f"override {override_spec!r} matched {len(matched_mods)} linear module(s) "
            f"(e.g. {sorted(matched_mods)[:5]}), but none mapped to capturable output steps in the inventory"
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
) -> dict[str, Any]:
    overall_base = _StatAccumulator()
    overall_over = _StatAccumulator()
    type_base: dict[str, _StatAccumulator] = {}
    type_over: dict[str, _StatAccumulator] = {}
    type_sites: dict[str, set[str]] = {}
    site_base: dict[str, _StatAccumulator] = {}
    site_over: dict[str, _StatAccumulator] = {}

    prompt_ids = list(override_by_prompt.keys())
    for stem in prompt_ids:
        for s in eval_steps:
            b = baseline_by_prompt[stem][s]
            o = override_by_prompt[stem][s]
            stype = site_type_of(s)
            type_sites.setdefault(stype, set()).add(s)

            overall_base.add(b)
            overall_over.add(o)
            type_base.setdefault(stype, _StatAccumulator()).add(b)
            type_over.setdefault(stype, _StatAccumulator()).add(o)
            site_base.setdefault(s, _StatAccumulator()).add(b)
            site_over.setdefault(s, _StatAccumulator()).add(o)

    by_site_type: list[dict[str, Any]] = []
    for stype in type_sites:
        row = {
            "site_type": stype,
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
        row = {
            "site": s,
            "site_type": site_type_of(s),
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
        verdict_parts.append(
            f"Tier-1 ({t1['n_steps']} sites, {t1['n_prompts']} prompt(s)): "
            f"local MSE {_fmt_float(ov['baseline_mse'])} -> {_fmt_float(ov['override_mse'])} "
            f"({_fmt_ratio(ov['mse_ratio'])}, RMSE reduction {_fmt_pct(ov['rmse_reduction'])})"
        )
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
    lines.append(f"- **Override spec:** `{summary.get('override_spec', '')}`")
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
        lines.append(
            "| Scope | Sites | Base Diff % | Over Diff % | Base MSE | Over MSE | MSE Ratio "
            "| RMSE Reduction | Base Max |diff| | Over Max |diff| |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        lines.append(
            f"| **overall** | {t1['n_steps']} | {_fmt_pct(ov['baseline_diff_frac'])} | "
            f"{_fmt_pct(ov['override_diff_frac'])} | {_fmt_float(ov['baseline_mse'])} | "
            f"{_fmt_float(ov['override_mse'])} | {_fmt_ratio(ov['mse_ratio'])} | "
            f"{_fmt_pct(ov['rmse_reduction'])} | {_fmt_float(ov['baseline_max_abs'])} | "
            f"{_fmt_float(ov['override_max_abs'])} |"
        )
        for row in t1.get("by_site_type", ()):
            lines.append(
                f"| `{row['site_type']}` | {row['site_count']} | {_fmt_pct(row['baseline_diff_frac'])} | "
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
    lines: list[str] = [
        f"Kernel Eval | override={summary.get('override_spec', '')} | "
        f"tier={summary.get('tier', '')} | device={summary.get('device', '')}",
    ]
    t1 = summary.get("tier1")
    if t1 is not None:
        ov = t1["overall"]
        lines.append(
            f"Tier 1 ({t1['n_steps']} sites, {t1['n_prompts']} prompts): "
            f"diff {_fmt_pct(ov['baseline_diff_frac'])} -> {_fmt_pct(ov['override_diff_frac'])} | "
            f"MSE {_fmt_float(ov['baseline_mse'])} -> {_fmt_float(ov['override_mse'])} "
            f"({_fmt_ratio(ov['mse_ratio'])}, RMSE red {_fmt_pct(ov['rmse_reduction'])})"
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
    override_spec: str,
    out_dir: Path,
    *,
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
    """Evaluate a drop-in `linear_override` kernel via Tier-1 isolated operator
    replay, Tier-2 full-model score mode, or both.

    Refuses to overwrite a non-empty `out_dir`.
    """
    if tier not in ("1", "2", "both"):
        raise ValueError(f"tier must be '1', '2', or 'both', got {tier!r}")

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

    _, _, override_selector = override.parse_override_spec(override_spec)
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

    override_component = Component("linear_override", override_spec, "override")
    base_components = tuple(c for c in base_stack.components if c.role != "linear_override")
    override_components = base_components + (override_component,)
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
            eval_steps = list(steps)
            for s in eval_steps:
                st = sites.step(s)
                if set(st.inputs) & EXTERNAL_INPUTS:
                    raise ValueError(
                        f"{s} is fed by tokens or positions; tier 1 replays operators on recorded tensors"
                    )
        else:
            eval_steps = _infer_eval_steps(model, inv, sites, override_spec, override_selector, override)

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

        # Apply the linear override in place on the same CPU-loaded model and refresh harness module maps.
        override.apply_linear_override(model, override_spec)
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
        )
        tier1_raw = {
            "override_spec": override_spec,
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
        # HFExecutor.__init__ calls realize_components(model, components, settings), which applies linear_override.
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
                "linear_override": override_spec,
            }
        )
        override_swap = Swap(
            name=f"linear_override:{override_spec}",
            kind=SwapKind.KERNEL,
            side=Side.TARGET,
            levels=(Level.L1_KERNEL, Level.L2_OPERATOR),
            components=(override_component,),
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
    "render_drilldown_markdown",
    "render_drilldown_terminal",
    "render_eval_kernel_markdown",
    "render_eval_kernel_terminal",
    "run_drilldown",
    "run_eval_kernel",
    "site_type_of",
    "suggest_selector_for_site_type",
    "summarize_replay",
]
