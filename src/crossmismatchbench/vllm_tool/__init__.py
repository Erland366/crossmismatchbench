"""Standalone vLLM cross-vendor mismatch recording, comparison, and reporting tool."""

from __future__ import annotations

from typing import Any

from .runner import (
    LiveVLLMBackend,
    VLLMConfig,
    VLLMRunBackend,
    compute_required_kv_tokens,
    infer_model_id_from_path,
    infer_revision_from_path,
    record_vllm,
    score_mc_from_topk,
    score_vllm_run,
)
from .schema import (
    TOP_K_PAD_ID,
    TaskSpec,
    VLLMPrompt,
    infer_vendor_and_generation,
    load_run_bundle,
    parse_logit_prompts_spec,
    parse_task_spec,
    select_logit_prompt_ids,
    verify_sha256sums,
    write_sha256sums,
)

__all__ = [
    "LiveVLLMBackend",
    "TOP_K_PAD_ID",
    "TaskSpec",
    "VLLMConfig",
    "VLLMPrompt",
    "VLLMRunBackend",
    "compute_required_kv_tokens",
    "infer_model_id_from_path",
    "infer_revision_from_path",
    "infer_vendor_and_generation",
    "load_run_bundle",
    "parse_logit_prompts_spec",
    "parse_task_spec",
    "record_vllm",
    "score_mc_from_topk",
    "score_vllm_run",
    "select_logit_prompt_ids",
    "verify_sha256sums",
    "write_sha256sums",
]


def __getattr__(name: str) -> Any:
    if name == "compare_vllm_runs":
        from .compare import compare_vllm_runs

        return compare_vllm_runs
    if name == "render_markdown":
        from .report import render_markdown

        return render_markdown
    if name in ("run_drilldown", "run_eval_kernel", "summarize_replay"):
        from . import drilldown_bridge

        return getattr(drilldown_bridge, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
