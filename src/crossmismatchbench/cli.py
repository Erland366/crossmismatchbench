"""Command-line interface (`cmb`) for CrossMismatchBench's vLLM migration front end.

Subcommands:
    cmb record   Record a deterministic offline vLLM run (fresh or --from-reference)
    cmb compare  Compare two recorded vLLM runs and write comparison.json, summary.json,
                 report.md, and drilldown_prompts.json
    cmb verify   Verify SHA256SUMS and print a concise summary of a recorded run bundle
    cmb report   Print the terminal summary or Markdown report from a comparison dir
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .levels import Vendor
from .record import RunRole
from .vllm_tool.compare import VALID_KINDS, compare_vllm_runs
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
    except (ValueError, FileExistsError, FileNotFoundError, KeyError, RuntimeError) as exc:
        print(f"cmb error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
