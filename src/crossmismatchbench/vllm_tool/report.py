"""Markdown and plain-text report rendering for CrossMismatchBench vLLM comparisons.

Pure Python with no GPU, torch, or vLLM dependencies.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def _fmt_pct(val: float | None, missing: str = "-") -> str:
    if val is None:
        return missing
    return f"{val * 100:.2f}%"


def _fmt_float(val: float | None, fmt: str = ".4g", missing: str = "-") -> str:
    if val is None:
        return missing
    return format(val, fmt)


def _fmt_scaled(val: float | None, scale: float, *, nonfinite: bool = False) -> str:
    if val is None:
        return "nonfinite" if nonfinite else "--"
    return _fmt_float(val * scale, ".4g")


def _fmt_val_ci(val: float | None, ci: Sequence[float] | None, *, nonfinite: bool = False) -> str:
    if val is None:
        return "nonfinite" if nonfinite else "--"
    base = _fmt_float(val, ".4g")
    if ci is not None and len(ci) == 2 and ci[0] is not None and ci[1] is not None:
        return f"{base} [{_fmt_float(float(ci[0]), '.4g')}, {_fmt_float(float(ci[1]), '.4g')}]"
    return base


def _fmt_signed_pct(val: float | None) -> str:
    if val is None:
        return "-"
    sign = "+" if val > 0 else ""
    return f"{sign}{val * 100:.2f} pp"


def _md_cell(text: Any) -> str:
    s = "-" if text is None or text == "" else str(text)
    s = s.replace("\r", "\\r").replace("\n", "\\n").replace("|", "\\|")
    return s


def _inline_code(text: str) -> str:
    cleaned = text.replace("\r", "\\r").replace("\n", "\\n")
    # Pick a backtick fence longer than any run of backticks inside the text.
    longest = 0
    cur = 0
    for ch in cleaned:
        if ch == "`":
            cur += 1
            if cur > longest:
                longest = cur
        else:
            cur = 0
    fence = "`" * (longest + 1)
    if cleaned.startswith("`") or cleaned.endswith("`") or cleaned.startswith(" ") or cleaned.endswith(" "):
        return f"{fence} {cleaned} {fence}"
    return f"{fence}{cleaned}{fence}"


def _stack_value(stack_diff: Sequence[Mapping[str, Any]], field: str, side: str) -> str:
    for row in stack_diff:
        if row.get("field") == field:
            return str(row.get(side, "") or "")
    return ""


def _headline_verdict(summary: Mapping[str, Any]) -> str:
    overall = summary.get("overall", {})
    logits = overall.get("logits")
    gen = overall.get("generate")
    task = overall.get("task")
    score = overall.get("score")

    parts: list[str] = []
    if logits is not None:
        nf = int(logits.get("nonfinite_target") or 0)
        if logits.get("equal_bits_frac") is not None:
            bit_s = f"Bit-eq {_fmt_pct(logits['equal_bits_frac'])}"
        elif logits.get("bf16_rounded_equal_bits_frac") is not None:
            bit_s = f"Bit-eq -- (BF16-rounded {_fmt_pct(logits['bf16_rounded_equal_bits_frac'])})"
        else:
            bit_s = "Bit-eq --"
        if nf > 0 and logits.get("raw_logit_mse") is None:
            parts.append(f"{bit_s}, nonfinite target logits ({nf})")
        else:
            parts.append(
                f"{bit_s}, Logit MSE {_fmt_float(logits.get('raw_logit_mse'), missing='--')}, "
                f"Forward KL {_fmt_float(logits.get('forward_kl'), missing='--')}"
            )
    if gen is not None:
        eq = gen["rollout_equal"]
        cases = gen["rollout_cases"]
        frac = gen["rollout_equal_frac"]
        if eq == cases:
            parts.append(f"all {cases} greedy replies match exactly")
        else:
            med = gen.get("diverged_median_first_divergence")
            med_txt = f", median first mismatch at token {med:g}" if med is not None else ""
            parts.append(f"{eq}/{cases} ({_fmt_pct(frac)}) greedy replies match{med_txt}")
    if task is not None:
        total = task["total_flips"]
        lost = task["flips_lost"]
        gained = task["flips_gained"]
        parts.append(
            f"{total} task flip(s) ({lost} lost, {gained} gained; "
            f"reference {_fmt_pct(task['reference_acc'])} vs target {_fmt_pct(task['target_acc'])})"
        )
    if score is not None:
        parts.append(
            f"score-mode top-1 {_fmt_pct(score['top1_frac'])} "
            f"({score['top1']}/{score['positions']}), "
            f"max |log-prob diff| {_fmt_float(score['max_abs_logprob_diff'])}"
        )
    return "; ".join(parts) if parts else "no comparable metrics recorded"


def _render_top5_table(div_top5: Mapping[str, Any]) -> list[str]:
    ref_rows = div_top5.get("reference") or []
    tgt_rows = div_top5.get("target") or []
    n = max(len(ref_rows), len(tgt_rows))
    if n == 0:
        return []
    lines = [
        "| Rank | Reference Token (ID) | Ref Log-Prob | Target Token (ID) | Tgt Log-Prob |",
        "| ---: | --- | ---: | --- | ---: |",
    ]
    for i in range(n):
        if i < len(ref_rows):
            r_id, r_str, r_lp = ref_rows[i]
            r_tok_cell = f"{_inline_code(str(r_str))} (`{r_id}`)"
            r_lp_cell = f"{float(r_lp):.6f}"
        else:
            r_tok_cell, r_lp_cell = "-", "-"
        if i < len(tgt_rows):
            t_id, t_str, t_lp = tgt_rows[i]
            t_tok_cell = f"{_inline_code(str(t_str))} (`{t_id}`)"
            t_lp_cell = f"{float(t_lp):.6f}"
        else:
            t_tok_cell, t_lp_cell = "-", "-"
        lines.append(f"| {i + 1} | {r_tok_cell} | {r_lp_cell} | {t_tok_cell} | {t_lp_cell} |")
    return lines


def _model_id(model: Mapping[str, Any] | None, default: str = "unknown") -> str:
    if not model:
        return default
    return str(model.get("hf_id") or model.get("model_id") or default)


def _render_drilldown_section(summary: Mapping[str, Any]) -> list[str]:
    count = int(summary.get("drilldown_count", 0))
    model = summary.get("model") or {}
    model_id = _model_id(model, default="<model-id>")
    revision = str(model.get("revision", "<revision>"))
    stack_diff = summary.get("stack_diff") or []
    ref_dev = _stack_value(stack_diff, "device", "reference") or "A100"
    tgt_dev = _stack_value(stack_diff, "device", "target") or "MI210"
    tgt_vendor = _stack_value(stack_diff, "vendor", "target") or "amd"
    ref_gen = _stack_value(stack_diff, "generation", "reference") or "gen-a"
    tgt_gen = _stack_value(stack_diff, "generation", "target") or ref_gen
    dtype_raw = _stack_value(stack_diff, "dtype", "reference") or "bfloat16"
    hf_dtype = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(dtype_raw.lower(), dtype_raw)
    ref_dir = str(summary.get("reference_dir", "runs/<ref-vllm>"))
    kind = str(summary.get("kind", "matched"))

    lines = [
        "## Two-Stage Drill-Down Handoff (Non-MMA Parity First, MMA Boundary Second)",
        "",
    ]
    if count == 0:
        lines.append(
            "`drilldown_prompts.json` contains **0** prompts (no task flips or reply mismatches). "
            "No PyTorch operator drill-down is needed for this pair."
        )
        return lines

    lines.extend(
        [
            f"`drilldown_prompts.json` lists **{count}** prompt(s) ordered for investigation "
            "(task flips lost first, then task flips gained, then remaining reply mismatches). "
            "Each entry carries `id`, `input_ids`, and `continuation` so it can be passed directly "
            "to the PyTorch score-mode capture scripts, followed by a two-stage replay and verification handoff:",
            "",
            "### Capture Reference & Target Score Runs",
            "",
            "1. **Capture reference operator inputs on the NVIDIA reference GPU** (`scripts/run_workload.py`, score mode):",
            "```bash",
            "python scripts/run_workload.py \\",
            "  --run-dir runs/drilldown-ref --role reference \\",
            f"  --model-path <hf-snapshot-dir> --model-id {model_id} --revision {revision} \\",
            f"  --vendor nvidia --device-name {ref_dev} --generation {ref_gen} \\",
            "  --component gemm=cuBLASLt:<ver> --component model_impl=hf:<ver> --component attention=eager:<ver> \\",
            f"  --setting dtype={hf_dtype} --setting batch_size=1 --setting kv_cache=false \\",
            "  --workload-name vllm-drilldown --track training --mode score \\",
            f"  --prompts <comparison-dir>/drilldown_prompts.json --continuations-from {ref_dir} \\",
            "  --probe-prompts 4 --logit-prompts 4 --capture-steps all \\",
            "  --sites sites/<model>.yaml --inventory inventories/<model>/hf-nvidia.yaml",
            "```",
            "",
            "2. **Run matching target score capture on the target GPU** (`scripts/run_workload.py`, score mode):",
            "```bash",
            "python scripts/run_workload.py \\",
            "  --run-dir runs/drilldown-tgt --role target \\",
            f"  --model-path <hf-snapshot-dir> --model-id {model_id} --revision {revision} \\",
            f"  --vendor {tgt_vendor} --device-name {tgt_dev} --generation {tgt_gen} \\",
            "  --component gemm=hipBLASLt:<ver>:cuBLASLt --component model_impl=hf:<ver> --component attention=eager:<ver> \\",
            f"  --setting dtype={hf_dtype} --setting batch_size=1 --setting kv_cache=false \\",
            "  --workload-name vllm-drilldown --track training --mode score \\",
            f"  --prompts <comparison-dir>/drilldown_prompts.json --continuations-from {ref_dir} \\",
            "  --probe-prompts 4 --logit-prompts 4 --capture-steps all \\",
            f"  --sites sites/<model>.yaml --inventory inventories/<model>/hf-{tgt_vendor}.yaml",
            "```",
            "",
            "### Stage 1 — Non-MMA Parity Gate (zero-tolerance, fix ~1x bugs first)",
            "",
            "Verify that all non-MMA sites (norms, RoPE, SiLU, softmax, residual adds) are bit-exact before budgeting matrix-engine differences:",
            "```bash",
            "cmb drilldown --class non_mma \\",
            "  --reference runs/drilldown-ref --target-run runs/drilldown-tgt \\",
            f"  --kind {kind} --model-path <hf-snapshot-dir> \\",
            "  --sites sites/<model>.yaml \\",
            "  --reference-inventory inventories/<model>/hf-nvidia.yaml \\",
            f"  --target-inventory inventories/<model>/hf-{tgt_vendor}.yaml \\",
            "  --prompts-json <comparison-dir>/drilldown_prompts.json \\",
            "  --out runs/drilldown-non-mma",
            "```",
            "",
            "If any non-MMA site fails bit-exactness, test a drop-in non-MMA fix before moving to Stage 2:",
            "```bash",
            "cmb eval-kernel \\",
            "  --reference runs/drilldown-ref --target-run runs/drilldown-tgt \\",
            "  --model-path <hf-snapshot-dir> --sites sites/<model>.yaml \\",
            f"  --inventory inventories/<model>/hf-{tgt_vendor}.yaml \\",
            "  --non-mma-override <module:fn>@all_norms --tier both \\",
            "  --out runs/eval-non-mma",
            "```",
            "",
            "### Stage 2 — MMA Boundary Budget (graded)",
            "",
            "Once Stage 1 passes bit-exactness, isolate and budget graded MMA (GEMM / attention) site differences:",
            "```bash",
            "cmb drilldown --class mma \\",
            "  --reference runs/drilldown-ref --target-run runs/drilldown-tgt \\",
            f"  --kind {kind} --model-path <hf-snapshot-dir> \\",
            "  --sites sites/<model>.yaml \\",
            "  --reference-inventory inventories/<model>/hf-nvidia.yaml \\",
            f"  --target-inventory inventories/<model>/hf-{tgt_vendor}.yaml \\",
            "  --prompts-json <comparison-dir>/drilldown_prompts.json \\",
            "  --out runs/drilldown-mma",
            "```",
            "",
            "Evaluate a candidate drop-in MMA kernel override on Tier 1 and Tier 2:",
            "```bash",
            "cmb eval-kernel \\",
            "  --reference runs/drilldown-ref --target-run runs/drilldown-tgt \\",
            "  --model-path <hf-snapshot-dir> --sites sites/<model>.yaml \\",
            f"  --inventory inventories/<model>/hf-{tgt_vendor}.yaml \\",
            "  --override <module:fn>@down_proj --tier both \\",
            "  --out runs/eval-mma",
            "```",
        ]
    )
    return lines


def render_markdown(summary: Mapping[str, Any], max_examples: int = 10) -> str:
    """Render a scannable developer Markdown report from a comparison summary."""
    kind = str(summary.get("kind", "unknown"))
    labels = list(summary.get("labels") or ())
    model = summary.get("model") or {}
    model_id = _model_id(model)
    revision = str(model.get("revision", "unknown"))
    ref_run = str(summary.get("reference_run", ""))
    tgt_run = str(summary.get("target_run", ""))
    stack_diff = list(summary.get("stack_diff") or ())
    overall = summary.get("overall") or {}
    by_task = summary.get("by_task") or {}
    examples = list(summary.get("examples") or ())

    ref_dev = _stack_value(stack_diff, "device", "reference") or "unknown"
    tgt_dev = _stack_value(stack_diff, "device", "target") or "unknown"
    ref_vendor = _stack_value(stack_diff, "vendor", "reference") or "unknown"
    tgt_vendor = _stack_value(stack_diff, "vendor", "target") or "unknown"

    lines: list[str] = [
        "# CrossMismatchBench vLLM Comparison Report",
        "",
        f"> **Verdict ({kind}):** {_headline_verdict(summary)}.",
        ">",
        f"> - **Model:** `{model_id}` (revision `{revision}`)",
        f"> - **Reference:** `{ref_run}` ({ref_vendor} / {ref_dev})",
        f"> - **Target:** `{tgt_run}` ({tgt_vendor} / {tgt_dev})",
        f"> - **Labels:** {'; '.join(labels) if labels else 'none'}",
        "",
    ]

    # Stack comparison table.
    lines.extend(
        [
            "## Stack Comparison",
            "",
            "| Field | Reference | Target | Status |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in stack_diff:
        field = _md_cell(row.get("field"))
        r_val = _md_cell(row.get("reference"))
        t_val = _md_cell(row.get("target"))
        same = bool(row.get("same"))
        if same:
            lines.append(f"| `{field}` | {r_val} | {t_val} | same |")
        else:
            lines.append(f"| **`{field}`** | **{r_val}** | **{t_val}** | **DIFFERS** |")
    lines.append("")

    # Overall and per-task metrics tables.
    lines.extend(["## Metrics Summary", ""])

    row_entries: list[tuple[str, Mapping[str, Any]]] = [("overall", overall)]
    for grp, grp_data in by_task.items():
        row_entries.append((str(grp), grp_data))

    has_logits = overall.get("logits") is not None
    has_gen = overall.get("generate") is not None
    has_task = overall.get("task") is not None
    has_score = overall.get("score") is not None

    # Paper-style five metric families summary table (matches tables/main_results_full.tex).
    lines.extend(
        [
            "### Five Metric Families (ICLR Paper Definitions)",
            "",
            "| Group | Bit-eq (%) | Logit MSE | Prob MSE (1e-7) | Forward KL (1e-3) | Top-1 (%) | Ord Top-5 (%) | Set Top-5 (%) | Ref-Seq (%) | Rollout (%) | Task Acc (Flips) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, data in row_entries:
        name_cell = f"**{label}**" if label == "overall" else _md_cell(label)
        lg = data.get("logits")
        sc = data.get("score")
        gn = data.get("generate")
        tk = data.get("task")
        tok_view = data.get("tokens") or {}

        if lg is None:
            bit_cell = "--"
            mse_cell = "--"
            pmse_cell = "--"
            kl_cell = "--"
        else:
            nf = int(lg.get("nonfinite_target") or 0) > 0
            bit_cell = _fmt_pct(lg.get("equal_bits_frac"), missing="--")
            mse_cell = _fmt_scaled(lg.get("raw_logit_mse"), 1.0, nonfinite=nf)
            pmse_cell = _fmt_scaled(lg.get("prob_mse"), 1e7, nonfinite=nf)
            kl_cell = _fmt_scaled(lg.get("forward_kl"), 1e3, nonfinite=nf)

        topk_src = sc if sc is not None else lg
        if topk_src is not None:
            top1_cell = _fmt_pct(topk_src.get("top1_frac"), missing="--")
            ord5_cell = _fmt_pct(topk_src.get("ord5_frac"), missing="--")
            set5_cell = _fmt_pct(topk_src.get("set5_frac"), missing="--")
        else:
            top1_cell = ord5_cell = set5_cell = "--"

        ref_seq_frac = (
            sc.get("ref_input_seq_equal_frac")
            if sc is not None and "ref_input_seq_equal_frac" in sc
            else tok_view.get("ref_input_seq_equal_frac")
        )
        ref_seq_cell = _fmt_pct(ref_seq_frac, missing="--")

        rollout_frac = gn.get("rollout_equal_frac") if gn is not None else tok_view.get("rollout_equal_frac")
        rollout_cell = _fmt_pct(rollout_frac, missing="--")

        if tk is not None:
            task_cell = (
                f"{_fmt_pct(tk['reference_acc'])} -> {_fmt_pct(tk['target_acc'])} "
                f"({tk['total_flips']}: {tk['flips_lost']}L/{tk['flips_gained']}G)"
            )
        else:
            task_cell = "--"

        lines.append(
            f"| {name_cell} | {bit_cell} | {mse_cell} | {pmse_cell} | {kl_cell} | "
            f"{top1_cell} | {ord5_cell} | {set5_cell} | {ref_seq_cell} | {rollout_cell} | {task_cell} |"
        )

    five_family_notes: list[str] = [
        "Same Greedy Token on fixed reference inputs equals `Top-1 (%)`."
    ]
    if not has_logits:
        five_family_notes.append(
            "Full-vocabulary logits (`probe_logits.safetensors`) were not captured on this pair, "
            "so Families 1 and 2 show `--`; pass `--logit-prompts all` (or `N`) to `cmb record` to enable them."
        )
    else:
        overall_lg = overall["logits"]
        if overall_lg.get("equal_bits_frac") is None:
            r_dt = overall_lg.get("native_dtype_ref", "unknown")
            t_dt = overall_lg.get("native_dtype_tgt", "unknown")
            bf16_frac = overall_lg.get("bf16_rounded_equal_bits_frac")
            bf16_note = (
                f" BF16-rounded Bit-eq (overall): {_fmt_pct(bf16_frac)}."
                if bf16_frac is not None
                else ""
            )
            five_family_notes.append(
                f"`Bit-eq (%)` shows `--` because native logit dtypes differ (`{r_dt}` vs `{t_dt}`).{bf16_note}"
            )
        if overall_lg.get("cases", 0) < overall.get("prompts", 0):
            five_family_notes.append(
                f"Families 1 and 2 are pooled over the {overall_lg['cases']}/{overall['prompts']} probe prompt(s) "
                f"saved in `probe_logits.safetensors` ({overall_lg['positions']:,} positions, V={overall_lg['vocab']:,})."
            )
    lines.extend(["", "_" + " ".join(five_family_notes) + "_", ""])

    if has_logits:
        lines.extend(
            [
                "### Full-Vocabulary Logit Statistics & 95% Paired Bootstrap CIs",
                "",
                "| Group | Cases | Positions | Elements (N*V) | All Bits Equal | Nonfinite Target | Raw Logit MSE [95% CI] | Prob MSE [95% CI] | Forward KL [95% CI] |",
                "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, data in row_entries:
            name_cell = f"**{label}**" if label == "overall" else _md_cell(label)
            lg = data.get("logits")
            if lg is None:
                lines.append(f"| {name_cell} | -- | -- | -- | -- | -- | -- | -- | -- |")
                continue
            nf_cnt = int(lg.get("nonfinite_target") or 0)
            nf_flag = nf_cnt > 0
            all_eq = lg.get("all_bits_equal")
            all_eq_cell = "--" if all_eq is None else ("yes" if all_eq else "no")
            mse_ci = _fmt_val_ci(lg.get("raw_logit_mse"), lg.get("raw_logit_mse_ci95"), nonfinite=nf_flag)
            pmse_ci = _fmt_val_ci(lg.get("prob_mse"), lg.get("prob_mse_ci95"), nonfinite=nf_flag)
            kl_ci = _fmt_val_ci(lg.get("forward_kl"), lg.get("forward_kl_ci95"), nonfinite=nf_flag)
            lines.append(
                f"| {name_cell} | {lg['cases']} | {lg['positions']:,} | {lg['elements']:,} | "
                f"{all_eq_cell} | {nf_cnt} | {mse_ci} | {pmse_ci} | {kl_ci} |"
            )
        overall_lg = overall["logits"]
        dt_note = (
            f"Native dtypes: `{overall_lg.get('native_dtype_ref', 'unknown')}` (reference) vs "
            f"`{overall_lg.get('native_dtype_tgt', 'unknown')}` (target). "
            "Intervals are 95% case-level paired bootstrap CIs computed in float64."
        )
        if overall_lg.get("bf16_rounded_equal_bits_frac") is not None:
            bf16_parts = [f"overall {_fmt_pct(overall_lg['bf16_rounded_equal_bits_frac'])}"]
            for grp, grp_data in by_task.items():
                glg = grp_data.get("logits")
                if glg is not None and glg.get("bf16_rounded_equal_bits_frac") is not None:
                    bf16_parts.append(f"{grp} {_fmt_pct(glg['bf16_rounded_equal_bits_frac'])}")
            dt_note += " BF16-rounded Bit-eq: " + ", ".join(bf16_parts) + "."
        lines.extend(["", f"_{dt_note}_", ""])

    if has_gen or has_task:
        lines.append("### Generate Mode & Task Outcomes (L5 — Supplementary Diagnostics)")
        lines.append("")
        headers = ["Group", "Prompts"]
        align = ["---", "---:"]
        if has_gen:
            headers.extend(["Reply Match", "Mismatched (Med First Pos)", "Ref / Tgt Truncated"])
            align.extend(["---:", "---:", "---:"])
        if has_task:
            headers.extend(["Ref Acc", "Tgt Acc", "Acc Delta", "Task Flips (Lost / Gained)"])
            align.extend(["---:", "---:", "---:", "---:"])
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(align) + " |")

        for label, data in row_entries:
            name_cell = f"**{label}**" if label == "overall" else _md_cell(label)
            cells = [name_cell, str(data.get("prompts", 0))]
            if has_gen:
                g = data.get("generate")
                if g is None:
                    cells.extend(["-", "-", "-"])
                else:
                    match_s = f"{g['rollout_equal']}/{g['rollout_cases']} ({_fmt_pct(g['rollout_equal_frac'])})"
                    div_n = g.get("diverged_cases", g["rollout_cases"] - g["rollout_equal"])
                    med = g.get("diverged_median_first_divergence")
                    div_s = f"{div_n} (pos {med:g})" if div_n and med is not None else str(div_n)
                    trunc_s = f"{g.get('ref_truncated', 0)} / {g.get('tgt_truncated', 0)}"
                    cells.extend([match_s, div_s, trunc_s])
            if has_task:
                t = data.get("task")
                if t is None:
                    cells.extend(["-", "-", "-", "-"])
                else:
                    r_acc = f"{t['reference_correct']}/{t['n']} ({_fmt_pct(t['reference_acc'])})"
                    t_acc = f"{t['target_correct']}/{t['n']} ({_fmt_pct(t['target_acc'])})"
                    delta = _fmt_signed_pct(t["acc_delta"])
                    flips = f"{t['total_flips']} ({t['flips_lost']} / {t['flips_gained']})"
                    cells.extend([r_acc, t_acc, delta, flips])
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    if has_score:
        k_val = overall["score"].get("k", 20)
        lines.extend(
            [
                f"### Score Mode Top-{k_val} & Fragility Diagnostics (L4 — Supplementary Diagnostics)",
                "",
                "| Group | Positions | Top-1 Match | Ord-5 / Set-5 | Exact Top-K | Max Abs LP Diff | Mean / P95 Abs LP Diff | Top-K Approx KL | Fragility Gap (Top-1 Changed vs Equal) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, data in row_entries:
            name_cell = f"**{label}**" if label == "overall" else _md_cell(label)
            s = data.get("score")
            if s is None:
                lines.append(f"| {name_cell} | - | - | - | - | - | - | - | - |")
                continue
            top1_s = f"{s['top1']}/{s['positions']} ({_fmt_pct(s['top1_frac'])})"
            os5_s = f"{_fmt_pct(s['ord5_frac'])} / {_fmt_pct(s['set5_frac'])}"
            exact_s = f"{s['exact_topk_positions']}/{s['positions']} ({_fmt_pct(s['exact_topk_frac'])})"
            max_d = _fmt_float(s.get("max_abs_logprob_diff"))
            mp_d = f"{_fmt_float(s.get('mean_abs_logprob_diff'))} / {_fmt_float(s.get('p95_abs_logprob_diff'))}"
            kl_s = _fmt_float(s.get("topk_kl_approx_mean"))
            g_chg = _fmt_float(s.get("fragility_median_gap_flipped"))
            g_eq = _fmt_float(s.get("fragility_median_gap_equal"))
            n_chg = s.get("top1_flipped_positions", 0)
            n_eq = s.get("top1_equal_positions", 0)
            frag_s = f"{g_chg} (n={n_chg}) vs {g_eq} (n={n_eq})"
            lines.append(
                f"| {name_cell} | {s['positions']} | {top1_s} | {os5_s} | {exact_s} | "
                f"{max_d} | {mp_d} | {kl_s} | {frag_s} |"
            )
        lines.extend(
            [
                "",
                "_Note: `Top-K Approx KL` is computed on the truncated support of token IDs shared by both top-K lists "
                "at each scored position, not the full vocabulary. `Fragility Gap` is the median reference `top1 - top2` "
                "log-probability gap on positions where top-1 changed vs stayed equal._",
                "",
            ]
        )

    # Top changed / flipped prompts section.
    lines.extend(["## Top Changed & Flipped Prompts", ""])
    if not examples:
        lines.extend(["All prompts matched identically; there are no changed or flipped prompts to inspect.", ""])
    else:
        shown = examples[: max(0, max_examples)]
        lines.append(
            f"Showing **{len(shown)}** of **{len(examples)}** changed prompt(s) "
            "(ordered by task flips lost, task flips gained, then remaining reply mismatches)."
        )
        lines.append("")
        for idx, ex in enumerate(shown, 1):
            pid = str(ex["id"])
            grp = str(ex.get("task_group", ""))
            flip_kind = str(ex.get("flip_kind", "none"))
            t_info = ex.get("task")
            if flip_kind == "lost":
                outcome = "TASK FLIP: LOST (reference right, target wrong)"
            elif flip_kind == "gained":
                outcome = "TASK FLIP: GAINED (reference wrong, target right)"
            elif t_info is not None:
                outcome = (
                    "task outcome unchanged (both right)"
                    if t_info.get("ref_correct")
                    else "task outcome unchanged (both wrong)"
                )
            else:
                outcome = "reply mismatch"

            lines.append(f"### {idx}. `{pid}` ({grp}) — {outcome}")
            lines.append("")

            meta_bullets: list[str] = []
            if t_info is not None:
                meta_bullets.append(
                    f"- **Task:** gold={_inline_code(str(t_info.get('gold')))}, "
                    f"reference={_inline_code(str(t_info.get('ref_pred')))}, "
                    f"target={_inline_code(str(t_info.get('tgt_pred')))}"
                )
            if "first_divergence" in ex:
                k = ex["first_divergence"]
                meta_bullets.append(
                    f"- **First mismatch token index:** `{k}` "
                    f"(reference len `{ex.get('ref_len')}`, finish=`{ex.get('ref_finish')}`, truncated=`{ex.get('ref_truncated')}`; "
                    f"target len `{ex.get('tgt_len')}`, finish=`{ex.get('tgt_finish')}`, truncated=`{ex.get('tgt_truncated')}`)"
                )
                meta_bullets.append(f"- **Prefix context:** {_inline_code(str(ex.get('prefix_text', '')))}")
                meta_bullets.append(
                    f"- **Token at mismatch:** reference {_inline_code(str(ex.get('ref_token', '')))} "
                    f"vs target {_inline_code(str(ex.get('tgt_token', '')))}"
                )
                meta_bullets.append(f"- **Reference continuation:** {_inline_code(str(ex.get('ref_snippet', '')))}")
                meta_bullets.append(f"- **Target continuation:** {_inline_code(str(ex.get('tgt_snippet', '')))}")
            lines.extend(meta_bullets)
            lines.append("")

            div_top5 = ex.get("divergence_top5")
            if isinstance(div_top5, Mapping):
                top5_lines = _render_top5_table(div_top5)
                if top5_lines:
                    lines.append("**Top-5 candidates at first mismatch position:**")
                    lines.append("")
                    lines.extend(top5_lines)
                    lines.append("")

    # Drill-down handoff section.
    lines.extend(_render_drilldown_section(summary))
    lines.append("")
    return "\n".join(lines)


def render_terminal_summary(summary: Mapping[str, Any]) -> str:
    """Render a concise plain-text five-family summary for stdout after `cmb compare`."""
    kind = str(summary.get("kind", "unknown"))
    labels = list(summary.get("labels") or ())
    model = summary.get("model") or {}
    model_id = _model_id(model)
    rev = str(model.get("revision", "unknown"))
    rev_short = rev[:12] if len(rev) > 12 else rev
    stack_diff = list(summary.get("stack_diff") or ())
    ref_dev = _stack_value(stack_diff, "device", "reference") or "?"
    tgt_dev = _stack_value(stack_diff, "device", "target") or "?"
    ref_run = str(summary.get("reference_run", ""))
    tgt_run = str(summary.get("target_run", ""))
    overall = summary.get("overall") or {}
    by_task = summary.get("by_task") or {}

    lines = [
        f"CrossMismatchBench vLLM Compare [{kind}]",
        f"Model:        {model_id} ({rev_short})",
        f"Runs:         {ref_run} ({ref_dev}) -> {tgt_run} ({tgt_dev})",
        f"Labels:       {'; '.join(labels) if labels else 'none'}",
    ]

    logits = overall.get("logits")
    score = overall.get("score")
    gen = overall.get("generate")
    task = overall.get("task")

    # Family 1: Bitwise equality
    if logits is None:
        lines.append("Bitwise (F1): not captured (pass --logit-prompts)")
    elif logits.get("equal_bits_frac") is not None:
        lines.append(
            f"Bitwise (F1): {_fmt_pct(logits['equal_bits_frac'])} equal bits "
            f"({logits['equal_bits']:,}/{logits['elements']:,}), "
            f"all_bits_equal={logits['all_bits_equal']}"
        )
    else:
        bf16_frac = logits.get("bf16_rounded_equal_bits_frac")
        bf16_txt = f", BF16-rounded {_fmt_pct(bf16_frac)}" if bf16_frac is not None else ""
        lines.append(
            f"Bitwise (F1): -- (dtype {logits.get('native_dtype_ref')} vs "
            f"{logits.get('native_dtype_tgt')}{bf16_txt})"
        )

    # Family 2: Full-vocabulary logit differences
    if logits is not None:
        nf = int(logits.get("nonfinite_target") or 0)
        nf_flag = nf > 0
        lines.append(
            f"Logits (F2):  Logit MSE {_fmt_val_ci(logits.get('raw_logit_mse'), logits.get('raw_logit_mse_ci95'), nonfinite=nf_flag)}, "
            f"Prob MSE {_fmt_val_ci(logits.get('prob_mse'), logits.get('prob_mse_ci95'), nonfinite=nf_flag)}, "
            f"Forward KL {_fmt_val_ci(logits.get('forward_kl'), logits.get('forward_kl_ci95'), nonfinite=nf_flag)}, "
            f"nonfinite={nf}"
        )

    # Family 3: Top-K consistency
    if score is not None:
        k_val = score.get("k", 20)
        lines.append(
            f"Top-K (F3):   top-1 {_fmt_pct(score['top1_frac'])} ({score['top1']}/{score['positions']}), "
            f"ord-5 {_fmt_pct(score['ord5_frac'])}, set-5 {_fmt_pct(score['set5_frac'])}, "
            f"exact top-{k_val} {_fmt_pct(score['exact_topk_frac'])}"
        )
    elif logits is not None:
        lines.append(
            f"Top-K (F3):   top-1 {_fmt_pct(logits['top1_frac'])} ({logits['top1']}/{logits['positions']}), "
            f"ord-5 {_fmt_pct(logits['ord5_frac'])}, set-5 {_fmt_pct(logits['set5_frac'])} (probe subset)"
        )

    # Family 4: Token agreement
    tok_parts: list[str] = []
    if score is not None:
        same_tok = score.get("same_greedy_token", score["top1"])
        same_frac = score.get("same_greedy_token_frac", score["top1_frac"])
        tok_parts.append(f"same greedy {_fmt_pct(same_frac)} ({same_tok}/{score['positions']})")
        if "ref_input_seq_equal_frac" in score:
            tok_parts.append(
                f"ref-seq {_fmt_pct(score['ref_input_seq_equal_frac'])} "
                f"({score['ref_input_seq_equal']}/{score['ref_input_seq_cases']})"
            )
    if gen is not None:
        div_n = gen.get("diverged_cases", gen["rollout_cases"] - gen["rollout_equal"])
        med = gen.get("diverged_median_first_divergence")
        med_s = f", med first pos {med:g}" if div_n and med is not None else ""
        tok_parts.append(
            f"rollout {_fmt_pct(gen['rollout_equal_frac'])} "
            f"({gen['rollout_equal']}/{gen['rollout_cases']}{med_s})"
        )
    if tok_parts:
        lines.append(f"Tokens (F4):  {', '.join(tok_parts)}")

    # Family 5: Task accuracy & flips
    if task is not None:
        lines.append(
            f"Task (F5):    ref {_fmt_pct(task['reference_acc'])} vs tgt {_fmt_pct(task['target_acc'])} "
            f"({_fmt_signed_pct(task['acc_delta'])}), flips: {task['total_flips']} "
            f"({task['flips_lost']} lost, {task['flips_gained']} gained)"
        )

    # Supplementary score-mode diagnostics
    if score is not None:
        lines.append(
            f"Log-probs (top-K): max |diff| {_fmt_float(score.get('max_abs_logprob_diff'))}, "
            f"mean {_fmt_float(score.get('mean_abs_logprob_diff'))}, "
            f"p95 {_fmt_float(score.get('p95_abs_logprob_diff'))}, "
            f"top-K approx KL {_fmt_float(score.get('topk_kl_approx_mean'))}"
        )
        lines.append(
            f"Fragility:    median ref top1-top2 gap {_fmt_float(score.get('fragility_median_gap_flipped'))} "
            f"(top-1 changed, n={score.get('top1_flipped_positions', 0)}) vs "
            f"{_fmt_float(score.get('fragility_median_gap_equal'))} "
            f"(equal, n={score.get('top1_equal_positions', 0)})"
        )

    if len(by_task) > 1:
        items = list(by_task.items())
        for grp, data in items[:4]:
            segs: list[str] = []
            if data.get("logits") is not None:
                lg = data["logits"]
                segs.append(
                    f"bit-eq {_fmt_pct(lg.get('equal_bits_frac'), missing='--')} "
                    f"mse {_fmt_float(lg.get('raw_logit_mse'), missing='--')}"
                )
            if data.get("generate") is not None:
                g = data["generate"]
                segs.append(f"replies {g['rollout_equal']}/{g['rollout_cases']}")
            if data.get("task") is not None:
                t = data["task"]
                segs.append(f"flips {t['total_flips']} ({t['flips_lost']}L/{t['flips_gained']}G)")
            if data.get("score") is not None:
                s = data["score"]
                segs.append(f"top1 {_fmt_pct(s['top1_frac'])} max|d| {_fmt_float(s.get('max_abs_logprob_diff'))}")
            lines.append(f"  - {grp}: {', '.join(segs)}")
        if len(items) > 4:
            lines.append(f"  - ... ({len(items) - 4} more task group(s) in report.md)")

    dd_count = int(summary.get("drilldown_count", 0))
    lines.append(
        f"Drill-down:   {dd_count} prompt(s) -> drilldown_prompts.json "
        "(stage 1: cmb drilldown --class non_mma; stage 2: --class mma; full report: report.md)"
    )
    return "\n".join(lines)
