"""Command-line interface (`cmb`) for CrossMismatchBench's vLLM migration front end.

Subcommands:
    cmb record       Record a deterministic offline vLLM run (fresh or --from-reference)
    cmb compare      Compare two recorded vLLM runs and write comparison.json, summary.json,
                     report.md, and drilldown_prompts.json
    cmb verify       Verify SHA256SUMS and print a concise summary of a recorded run bundle
    cmb report       Print the terminal summary or Markdown report from a comparison dir
    cmb drilldown    Summarize an existing replay.json or run PyTorch site-level local replay
    cmb eval-kernel  Evaluate a drop-in linear_override and/or non_mma_override kernel on Tier 1 and/or Tier 2
    cmb probe-l0     Record or compare L0 non-MMA (bit-exact PASS/FAIL) and MMA (graded) probe suites
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .levels import Vendor
from .probes.non_mma import (
    VALID_SUITES as VALID_L0_SUITES,
    compare_l0_captures,
    render_l0_markdown,
    render_l0_terminal,
    run_l0_suite,
)
from .record import RunRole
from .vllm_tool.compare import VALID_KINDS, compare_vllm_runs
from .vllm_tool.drilldown_bridge import (
    VALID_COMPUTE_CLASSES,
    render_drilldown_terminal,
    render_eval_kernel_terminal,
    run_drilldown,
    run_eval_kernel,
)
from .vllm_tool.report import render_markdown, render_terminal_summary
from .vllm_tool.runner import VALID_BATCHING, VLLMConfig, record_vllm
from .vllm_tool.schema import (
    VALID_DTYPES,
    VALID_GRADERS,
    VALID_MODES,
    load_run_bundle,
    parse_logit_prompts_spec,
    parse_task_spec,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cmb",
        description="CrossMismatchBench: NVIDIA-to-AMD vLLM migration checker and drill-down handoff.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------------ record
    rec = sub.add_parser(
        "record",
        help="Record a deterministic offline vLLM run (fresh or replaying from a reference bundle).",
    )
    rec.add_argument("--model", required=True, type=Path, help="Local model snapshot directory.")
    rec.add_argument("--out", required=True, type=Path, help="Output run directory (must not exist or be non-empty).")
    rec.add_argument(
        "--prompts",
        action="append",
        default=[],
        help="Prompt file path, or name:path:max_new_tokens[:grader]. Repeatable for multi-task suites.",
    )
    rec.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Default max_new_tokens for plain --prompts <path> entries.",
    )
    rec.add_argument(
        "--task",
        choices=VALID_GRADERS,
        default=None,
        help="Default task grader for plain --prompts <path> entries.",
    )
    rec.add_argument(
        "--from-reference",
        type=Path,
        default=None,
        help="Reference run directory whose exact prompt tokens, continuations, and settings are replayed.",
    )
    rec.add_argument(
        "--continuations-from",
        type=Path,
        default=None,
        help="Run directory whose tokens.json supplies fixed score-mode continuations (e.g. serial vs batch).",
    )
    rec.add_argument("--role", choices=[r.value for r in RunRole], default=None)
    rec.add_argument("--model-id", default=None, help="HuggingFace model ID (inferred from cache path if omitted).")
    rec.add_argument("--revision", default=None, help="Pinned model revision hash (inferred from cache path if omitted).")
    rec.add_argument("--mode", choices=VALID_MODES, default=None, help="Execution mode (default: both).")
    rec.add_argument("--dtype", choices=VALID_DTYPES, default=None, help="Model dtype (default: bfloat16).")
    rec.add_argument("--batching", choices=VALID_BATCHING, default=None, help="serial (1), batch (64), or custom.")
    rec.add_argument("--max-num-seqs", type=int, default=None, help="Explicit max_num_seqs (required for custom).")
    rec.add_argument(
        "--attention",
        default=None,
        help="vLLM attention backend (e.g. TRITON_ATTN, FLASH_ATTN, ROCM_ATTN, auto). "
        "With --from-reference, defaults to the reference's resolved backend.",
    )
    rec.add_argument("--top-k", type=int, default=None, help="Top-K logprobs to save per position (default: 20).")
    rec.add_argument(
        "--logit-prompts",
        default=None,
        help="Prompts per task to capture full-vocabulary native logits in score mode: "
        "'all' (default), '0' (disabled), or integer N. With --from-reference, inherits the reference set.",
    )
    rec.add_argument("--max-model-len", type=int, default=None, help="vLLM max_model_len (default: 4096).")
    rec.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="vLLM gpu_memory_utilization (default: 0.8).",
    )
    rec.add_argument(
        "--enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run vLLM in eager mode without CUDA/HIP graph capture (default: enabled).",
    )
    rec.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable vLLM automatic prefix caching (default: disabled).",
    )
    rec.add_argument("--seed", type=int, default=None, help="Random seed (default: 0).")
    rec.add_argument("--vendor", choices=[v.value for v in Vendor], default=None)
    rec.add_argument("--device-name", default=None)
    rec.add_argument("--generation", default=None)
    rec.add_argument("--workload-name", default=None)
    rec.add_argument(
        "--check-kv-headroom",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail loudly if vLLM KV cache capacity is below required headroom (default: enabled).",
    )
    rec.add_argument(
        "--verify-reference",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify SHA256SUMS on --from-reference / --continuations-from (default: enabled).",
    )
    rec.add_argument(
        "--bf16-reduced-precision-reduction",
        choices=["default", "true", "false"],
        default="default",
        help="Diagnostic-only override for torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction "
        "(default: untouched out-of-the-box behavior).",
    )
    rec.add_argument(
        "--fp16-reduced-precision-reduction",
        choices=["default", "true", "false"],
        default="default",
        help="Diagnostic-only override for torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction "
        "(default: untouched out-of-the-box behavior).",
    )

    # ----------------------------------------------------------------- compare
    cmp_p = sub.add_parser(
        "compare",
        help="Compare two recorded vLLM runs and write comparison.json, summary.json, report.md, drilldown_prompts.json.",
    )
    cmp_p.add_argument("reference", type=Path, help="Reference run directory (NVIDIA for cross-vendor runs).")
    cmp_p.add_argument("target", type=Path, help="Target run directory (e.g. AMD, or repeat/calibration run).")
    cmp_p.add_argument("--out", required=True, type=Path, help="Output comparison directory (must not exist or be non-empty).")
    cmp_p.add_argument("--kind", choices=VALID_KINDS, default="auto", help="Comparison kind (default: auto).")
    cmp_p.add_argument("--boot", type=int, default=10000, help="Paired bootstrap resamples for 95%% CIs (default: 10000).")
    cmp_p.add_argument("--max-examples", type=int, default=10, help="Max changed/flipped prompt examples in report.md.")
    cmp_p.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify SHA256SUMS on both input run bundles before comparing (default: enabled).",
    )

    # ------------------------------------------------------------------ verify
    ver_p = sub.add_parser("verify", help="Verify SHA256SUMS and print a concise summary of a run bundle.")
    ver_p.add_argument("run_dir", type=Path, help="Recorded run directory.")

    # ------------------------------------------------------------------ report
    rep_p = sub.add_parser("report", help="Render terminal summary or Markdown report from a comparison directory.")
    rep_p.add_argument("comparison_dir", type=Path, help="Comparison output directory containing summary.json.")
    rep_p.add_argument("--markdown", action="store_true", help="Print full Markdown report instead of terminal summary.")
    rep_p.add_argument("--max-examples", type=int, default=10, help="Max examples when rendering Markdown.")

    # --------------------------------------------------------------- drilldown
    dd_p = sub.add_parser(
        "drilldown",
        help="Summarize an existing replay.json or run PyTorch site-level local vs accumulated replay.",
    )
    dd_p.add_argument("--out", required=True, type=Path, help="Output directory (must not exist or be non-empty).")
    dd_p.add_argument(
        "--from-replay",
        type=Path,
        default=None,
        help="CPU-only mode: analyze an existing replay.json (e.g. from scripts/replay_local.py).",
    )
    dd_p.add_argument("--reference", type=Path, default=None, help="Reference score run directory (with captures/).")
    dd_p.add_argument("--target-run", type=Path, default=None, help="Target score run directory.")
    dd_p.add_argument("--kind", choices=["matched", "self_repeat", "calibration"], default="matched")
    dd_p.add_argument("--model-path", type=Path, default=None, help="Local HF model snapshot directory.")
    dd_p.add_argument("--sites", type=Path, default=None, help="Model site list YAML (e.g. sites/llama-3.1-8b.yaml).")
    dd_p.add_argument("--reference-inventory", type=Path, default=None, help="Reference operator inventory YAML.")
    dd_p.add_argument("--target-inventory", type=Path, default=None, help="Target operator inventory YAML.")
    dd_p.add_argument(
        "--prompts-json",
        type=Path,
        default=None,
        help="Optional drilldown_prompts.json exported by `cmb compare` to filter which captured prompts are replayed.",
    )
    dd_p.add_argument("--max-prompts", type=int, default=None, help="Optional cap on number of captured prompts to replay.")
    dd_p.add_argument("--device", default="cuda:0", help="Target torch device (default: cuda:0).")
    dd_p.add_argument("--cross-generation", action="store_true")
    dd_p.add_argument("--purpose", default="", help="Calibration purpose (when --kind calibration).")
    dd_p.add_argument("--checkpoint-verified", action="store_true")
    dd_p.add_argument("--top-n", type=int, default=15, help="Top individual local-mismatch sites to list (default: 15).")
    dd_p.add_argument(
        "--class",
        dest="compute_class",
        choices=VALID_COMPUTE_CLASSES,
        default="all",
        help="Filter sites by hardware compute class: all, non_mma, mma, or mma_hybrid (default: all).",
    )

    # ------------------------------------------------------------- eval-kernel
    ek_p = sub.add_parser(
        "eval-kernel",
        help="Evaluate a drop-in linear_override and/or non_mma_override kernel on Tier 1 and/or Tier 2.",
    )
    ek_p.add_argument("--reference", required=True, type=Path, help="Reference score run directory.")
    ek_p.add_argument("--model-path", required=True, type=Path, help="Local HF model snapshot directory.")
    ek_p.add_argument("--sites", required=True, type=Path, help="Model site list YAML.")
    ek_p.add_argument("--inventory", required=True, type=Path, help="Target operator inventory YAML.")
    ek_p.add_argument(
        "--override",
        default=None,
        help="Drop-in linear override spec: '<module>:<callable>[@<selector>]' (e.g. crossmismatchbench.override:fp32_linear@down_proj).",
    )
    ek_p.add_argument(
        "--non-mma-override",
        default=None,
        help="Drop-in non-MMA override spec: '<module>:<callable>[@<selector>]' (e.g. crossmismatchbench.override:fp32_rmsnorm@all_norms).",
    )
    ek_p.add_argument(
        "--class",
        dest="compute_class",
        choices=VALID_COMPUTE_CLASSES,
        default="all",
        help="Optional compute class filter for Tier-1 steps: all, non_mma, mma, or mma_hybrid (default: all).",
    )
    ek_p.add_argument("--out", required=True, type=Path, help="Output directory (must not exist or be non-empty).")
    ek_p.add_argument("--tier", choices=["1", "2", "both"], default="1", help="Evaluation tier: 1, 2, or both (default: 1).")
    ek_p.add_argument("--target-run", type=Path, default=None, help="Optional baseline target score run for stack and Tier-2 delta.")
    ek_p.add_argument("--reference-inventory", type=Path, default=None, help="Optional reference inventory YAML.")
    ek_p.add_argument("--baseline-replay", type=Path, default=None, help="Optional existing replay.json for Tier-1 baseline stats.")
    ek_p.add_argument("--steps", default=None, help="Optional comma-separated step IDs for Tier-1 replay.")
    ek_p.add_argument("--device", default="cuda:0", help="Target torch device (default: cuda:0).")
    ek_p.add_argument("--boot", type=int, default=10000, help="Bootstrap resamples for Tier-2 95%% CIs (default: 10000).")
    ek_p.add_argument("--kind", choices=["matched", "self_repeat", "calibration"], default="matched")
    ek_p.add_argument("--cross-generation", action="store_true")
    ek_p.add_argument("--purpose", default="")
    ek_p.add_argument("--checkpoint-verified", action="store_true")

    # ---------------------------------------------------------------- probe-l0
    l0_p = sub.add_parser(
        "probe-l0",
        help="Record or compare L0 non-MMA (strict bit-exact PASS/FAIL) and MMA (graded) probe suites.",
    )
    l0_sub = l0_p.add_subparsers(dest="l0_action", required=True)
    l0_rec = l0_sub.add_parser("record", help="Record an L0 probe suite capture on CPU or GPU.")
    l0_rec.add_argument("--out", required=True, type=Path, help="Output directory (must not exist or be non-empty).")
    l0_rec.add_argument(
        "--suite",
        choices=VALID_L0_SUITES,
        default="both",
        help="Which suite to run: non_mma, mma, or both (default: both).",
    )
    l0_rec.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0).")
    l0_rec.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="Probe dtype (default: bf16).")

    l0_cmp = l0_sub.add_parser("compare", help="Compare two recorded L0 probe captures (CPU-only).")
    l0_cmp.add_argument("reference", type=Path, help="Reference L0 capture directory.")
    l0_cmp.add_argument("target", type=Path, help="Target L0 capture directory.")
    l0_cmp.add_argument("--out", type=Path, default=None, help="Optional output directory for l0_comparison.json and l0_report.md.")
    l0_cmp.add_argument("--markdown", action="store_true", help="Print Markdown report instead of terminal summary.")

    return parser


def _cmd_record(args: argparse.Namespace) -> int:
    tasks = tuple(
        parse_task_spec(raw, default_max_new_tokens=args.max_new_tokens, default_grader=args.task)
        for raw in args.prompts
    )
    explicit: set[str] = set()
    field_defaults = {
        "mode": "both",
        "dtype": "bfloat16",
        "batching": "serial",
        "max_num_seqs": None,
        "top_k": 20,
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.8,
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "seed": 0,
    }
    resolved_kwargs: dict[str, object] = {}
    for fname, default in field_defaults.items():
        val = getattr(args, fname)
        if val is not None:
            explicit.add(fname)
            resolved_kwargs[fname] = val
        else:
            resolved_kwargs[fname] = default

    if args.logit_prompts is not None:
        explicit.add("logit_prompts")
        logit_prompts_val = parse_logit_prompts_spec(args.logit_prompts)
    else:
        logit_prompts_val = None

    bf16_rpr = (
        None
        if args.bf16_reduced_precision_reduction == "default"
        else args.bf16_reduced_precision_reduction == "true"
    )
    fp16_rpr = (
        None
        if args.fp16_reduced_precision_reduction == "default"
        else args.fp16_reduced_precision_reduction == "true"
    )

    config = VLLMConfig(
        model_path=args.model,
        out_dir=args.out,
        tasks=tasks,
        from_reference=args.from_reference,
        continuations_from=args.continuations_from,
        role=RunRole(args.role) if args.role else None,
        model_id=args.model_id,
        revision=args.revision,
        attention=args.attention,
        logit_prompts=logit_prompts_val,
        vendor=Vendor(args.vendor) if args.vendor else None,
        device_name=args.device_name,
        generation=args.generation,
        workload_name=args.workload_name,
        check_kv_headroom=args.check_kv_headroom,
        verify_reference=args.verify_reference,
        bf16_reduced_precision_reduction=bf16_rpr,
        fp16_reduced_precision_reduction=fp16_rpr,
        explicit_fields=frozenset(explicit),
        **resolved_kwargs,  # type: ignore[arg-type]
    )
    out_dir = record_vllm(config)
    bundle = load_run_bundle(out_dir, verify=False)
    rec = bundle["record"]
    env = rec["environment"]
    n_prompts = len(bundle["inputs"].get("inputs") or bundle["inputs"].get("prompts") or {})
    n_logits = rec.get("capture", {}).get("logit_prompts", 0)
    print(
        f"RECORD OK {out_dir} | {rec['stack']['vendor']}/{rec['stack']['device']} "
        f"| attention={env.get('attention_backend', 'unknown')} "
        f"| batching={rec['stack']['settings'].get('batching')} (max_num_seqs={rec['stack']['settings'].get('max_num_seqs')}) "
        f"| prompts={n_prompts} | full_logits={n_logits}"
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    summary = compare_vllm_runs(
        args.reference,
        args.target,
        args.out,
        kind=args.kind,
        verify=args.verify,
        max_examples=args.max_examples,
        boot=args.boot,
    )
    print(render_terminal_summary(summary))
    print(f"Report written to: {args.out / 'report.md'}")
    if summary.get("drilldown_count", 0) > 0:
        print(f"Drill-down prompts ({summary['drilldown_count']}): {args.out / 'drilldown_prompts.json'}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    bundle = load_run_bundle(args.run_dir, verify=True)
    rec = bundle["record"]
    stack = rec["stack"]
    env = rec["environment"]
    inputs_map = bundle["inputs"].get("inputs") or bundle["inputs"].get("prompts") or {}
    n_files = len(bundle["verified_files"]) if bundle["verified_files"] is not None else 0
    n_logits = rec.get("capture", {}).get("logit_prompts", 0)
    print(
        f"VERIFY OK {args.run_dir} ({n_files} files) | run_id={rec['run_id']} "
        f"| model={rec['model']['hf_id']}@{rec['model']['revision'][:12]} "
        f"| {stack['vendor']}/{stack['device']} ({stack['generation']}) "
        f"| attention={env.get('attention_backend', 'unknown')} "
        f"| prompts={len(inputs_map)} | full_logits={n_logits}"
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    summary_path = args.comparison_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"no summary.json found in {args.comparison_dir}")
    summary = json.loads(summary_path.read_text())
    if args.markdown:
        print(render_markdown(summary, max_examples=args.max_examples))
    else:
        print(render_terminal_summary(summary))
    return 0


def _cmd_drilldown(args: argparse.Namespace) -> int:
    summary = run_drilldown(
        out_dir=args.out,
        from_replay=args.from_replay,
        reference_dir=args.reference,
        target_run_dir=args.target_run,
        kind=args.kind,
        model_path=args.model_path,
        sites_path=args.sites,
        ref_inventory_path=args.reference_inventory,
        tgt_inventory_path=args.target_inventory,
        prompts_json=args.prompts_json,
        max_prompts=args.max_prompts,
        device=args.device,
        cross_generation=args.cross_generation,
        purpose=args.purpose,
        checkpoint_verified=args.checkpoint_verified,
        top_n=args.top_n,
        compute_class=args.compute_class,
    )
    print(render_drilldown_terminal(summary))
    print(f"Report written to: {args.out / 'drilldown_report.md'}")
    return 0


def _cmd_eval_kernel(args: argparse.Namespace) -> int:
    steps = tuple(s.strip() for s in args.steps.split(",") if s.strip()) if args.steps else None
    summary = run_eval_kernel(
        reference_dir=args.reference,
        model_path=args.model_path,
        sites_path=args.sites,
        inventory_path=args.inventory,
        override_spec=args.override,
        out_dir=args.out,
        non_mma_override_spec=args.non_mma_override,
        compute_class=args.compute_class,
        tier=args.tier,
        target_run_dir=args.target_run,
        ref_inventory_path=args.reference_inventory,
        device=args.device,
        steps=steps,
        boot=args.boot,
        checkpoint_verified=args.checkpoint_verified,
        kind=args.kind,
        cross_generation=args.cross_generation,
        purpose=args.purpose,
        baseline_replay=args.baseline_replay,
    )
    print(render_eval_kernel_terminal(summary))
    print(f"Report written to: {args.out / 'eval_kernel_report.md'}")
    return 0


def _cmd_probe_l0(args: argparse.Namespace) -> int:
    if args.l0_action == "record":
        meta = run_l0_suite(
            out_dir=args.out,
            suite=args.suite,
            device=args.device,
            dtype=args.dtype,
        )
        n_ops = len(meta.get("ops") or {})
        print(
            f"L0 RECORD OK {args.out} | suite={meta.get('suite')} | dtype={meta.get('dtype')} "
            f"| device={meta.get('device')} | ops={n_ops}"
        )
        return 0
    if args.l0_action == "compare":
        cmp = compare_l0_captures(args.reference, args.target, out_dir=args.out)
        if args.markdown:
            print(render_l0_markdown(cmp))
        else:
            print(render_l0_terminal(cmp))
        if args.out is not None:
            print(f"Report written to: {args.out / 'l0_report.md'}")
        return 0
    raise ValueError(f"unknown probe-l0 action {args.l0_action!r}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "record":
            return _cmd_record(args)
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "verify":
            return _cmd_verify(args)
        if args.command == "report":
            return _cmd_report(args)
        if args.command == "drilldown":
            return _cmd_drilldown(args)
        if args.command == "eval-kernel":
            return _cmd_eval_kernel(args)
        if args.command == "probe-l0":
            return _cmd_probe_l0(args)
    except (ValueError, FileExistsError, FileNotFoundError, KeyError, RuntimeError) as exc:
        print(f"cmb error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
