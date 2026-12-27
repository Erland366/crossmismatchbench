"""Tests for BF16/FP16 reduced-precision reduction logging and diagnostic overrides."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest
import torch

from crossmismatchbench.executor import apply_reduced_precision_reduction_flags, environment
from crossmismatchbench.levels import Vendor
from crossmismatchbench.record import RunRole, validate_pair
from crossmismatchbench.vllm_tool.compare import classify_pair
from crossmismatchbench.vllm_tool.runner import VLLMConfig, record_vllm
from crossmismatchbench.vllm_tool.schema import TaskSpec, VLLMPrompt, load_run_bundle


class _StubTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {"input_ids": [1, 2, 3]}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return "A" if list(ids) == [10] else "tok"


class _StubBackend:
    def __init__(
        self,
        *,
        vendor: str = "nvidia",
        device_name: str = "NVIDIA A100-SXM4-40GB",
        bf16_rpr: bool = True,
        fp16_rpr: bool = True,
    ) -> None:
        self._vendor = vendor
        self._device_name = device_name
        self._bf16_rpr = bf16_rpr
        self._fp16_rpr = fp16_rpr
        self.kv_cache_tokens = 32768

    def generate(self, prompts: Sequence[VLLMPrompt], top_k: int, seed: int) -> dict[str, dict[str, Any]]:
        return {
            p.id: {
                "tokens": [10],
                "finish_reason": "length",
                "logprobs": [[(10, -0.1), (11, -2.0)]],
            }
            for p in prompts
        }

    def score(self, prompts: Sequence[VLLMPrompt], top_k: int, seed: int) -> dict[str, list[list[tuple[int, float]] | None]]:
        return {p.id: [[(10, -0.1), (11, -2.0)]] * len(p.score_continuation) for p in prompts}

    def score_with_logits(
        self,
        prompts: Sequence[VLLMPrompt],
        top_k: int,
        seed: int,
        logit_prompt_ids: frozenset[str],
    ) -> tuple[dict[str, list[list[tuple[int, float]] | None]], dict[str, Any]]:
        scores = self.score(prompts, top_k=top_k, seed=seed)
        logits = {}
        for p in prompts:
            if p.id in logit_prompt_ids:
                t = torch.zeros((len(p.score_continuation), 32), dtype=torch.bfloat16)
                t[:, 10] = 5.0
                logits[p.id] = t
        return scores, logits

    def environment(self) -> dict[str, str]:
        return {
            "device_name": self._device_name,
            "gcn_arch": "gfx90a" if self._vendor == "amd" else "",
            "gpus": "1",
            "torch": "2.9.0",
            "cuda": "12.8" if self._vendor == "nvidia" else "",
            "hip": "7.0" if self._vendor == "amd" else "",
            "vllm": "0.11.2",
            "vllm_commit": "abc1234",
            "triton": "3.5.0",
            "transformers": "4.57.0",
            "python": "3.12.11",
            "hostname": "test-host",
            "driver": "570.195.03",
            "attention_backend": "TRITON_ATTN",
            "kv_cache_tokens": "32768",
            "vllm_env_json": "{}",
            "tf32_matmul": "False",
            "bf16_reduced_precision_reduction": str(self._bf16_rpr),
            "fp16_reduced_precision_reduction": str(self._fp16_rpr),
            "git_commit": "deadbeef",
            "git_dirty": "False",
        }


def test_executor_environment_logs_and_preserves_reduced_precision_flags() -> None:
    orig_bf16 = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    orig_fp16 = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    try:
        # Calling with None must leave PyTorch flags strictly untouched.
        apply_reduced_precision_reduction_flags(None, None)
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction == orig_bf16
        assert torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction == orig_fp16

        env = environment()
        assert env["bf16_reduced_precision_reduction"] == str(orig_bf16)
        assert env["fp16_reduced_precision_reduction"] == str(orig_fp16)

        apply_reduced_precision_reduction_flags(bf16=False, fp16=False)
        env_off = environment()
        assert env_off["bf16_reduced_precision_reduction"] == "False"
        assert env_off["fp16_reduced_precision_reduction"] == "False"
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = orig_bf16
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = orig_fp16


def test_record_validate_pair_labels_diagnostic_override() -> None:
    base_stack = {
        "vendor": "nvidia",
        "device": "A100",
        "generation": "a100-mi210",
        "components": [{"role": "model_impl", "name": "hf", "version": "5.13.0"}],
        "settings": {"dtype": "bf16", "batch_size": "1", "kv_cache": "false"},
    }
    base = {
        "run_id": "a100-default",
        "created_at": "2026-12-27T00:00:00Z",
        "model": {"hf_id": "m", "revision": "r"},
        "workload": {"name": "w"},
        "stack": base_stack,
        "environment": {"bf16_reduced_precision_reduction": "True"},
        "swaps": [],
    }
    diag = {
        **base,
        "run_id": "a100-diag-off",
        "created_at": "2026-12-27T00:01:00Z",
        "environment": {
            "bf16_reduced_precision_reduction": "False",
            "diagnostic_bf16_reduced_precision_reduction_override": "false",
        },
    }
    labels = validate_pair(base, diag, kind="calibration", purpose="diagnostic bf16 rpr")
    assert any("diagnostic override on target: allow_bf16_reduced_precision_reduction=false" in lbl for lbl in labels)


def test_vllm_record_and_classify_diagnostic_override(tmp_path: Path) -> None:
    prompts_file = tmp_path / "prompts.json"
    prompts_file.write_text(json.dumps([{"id": "p0", "text": "hello"}]))
    task = TaskSpec(name="t", prompts_path=prompts_file, max_new_tokens=1)
    model_dir = tmp_path / "models--org--m" / "snapshots" / "12345678"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps({"eos_token_id": 2}))

    # 1. Clean out-of-the-box A100 reference (untouched defaults)
    ref_dir = tmp_path / "a100-default"
    record_vllm(
        VLLMConfig(
            model_path=model_dir,
            out_dir=ref_dir,
            tasks=(task,),
            attention="TRITON_ATTN",
            logit_prompts=1,
        ),
        backend_factory=lambda cfg: _StubBackend(vendor="nvidia", bf16_rpr=True),
        tokenizer=_StubTokenizer(),
    )
    ref_rec = load_run_bundle(ref_dir)["record"]
    assert "bf16_reduced_precision_reduction" not in ref_rec["stack"]["settings"]
    assert "diagnostic_bf16_reduced_precision_reduction_override" not in ref_rec["environment"]
    assert ref_rec["environment"]["bf16_reduced_precision_reduction"] == "True"

    # 2. Diagnostic A100 run with bf16_reduced_precision_reduction=False
    diag_dir = tmp_path / "a100-diag-off"
    record_vllm(
        VLLMConfig(
            model_path=model_dir,
            out_dir=diag_dir,
            from_reference=ref_dir,
            attention="TRITON_ATTN",
            bf16_reduced_precision_reduction=False,
        ),
        backend_factory=lambda cfg: _StubBackend(
            vendor="nvidia",
            bf16_rpr=False if cfg.bf16_reduced_precision_reduction is False else True,
        ),
        tokenizer=_StubTokenizer(),
    )
    diag_rec = load_run_bundle(diag_dir)["record"]
    assert diag_rec["stack"]["settings"]["bf16_reduced_precision_reduction"] == "false"
    assert diag_rec["environment"]["diagnostic_bf16_reduced_precision_reduction_override"] == "false"

    # 3. Clean MI210 replay (untouched defaults, does not inherit diagnostic override)
    mi210_dir = tmp_path / "mi210-default"
    record_vllm(
        VLLMConfig(
            model_path=model_dir,
            out_dir=mi210_dir,
            from_reference=ref_dir,
            attention="TRITON_ATTN",
        ),
        backend_factory=lambda cfg: _StubBackend(
            vendor="amd",
            device_name="AMD Instinct MI210",
            bf16_rpr=True,
        ),
        tokenizer=_StubTokenizer(),
    )
    mi210_rec = load_run_bundle(mi210_dir)["record"]
    assert "bf16_reduced_precision_reduction" not in mi210_rec["stack"]["settings"]

    # Compare 1: A100-default vs A100-diag-off -> auto-classifies as calibration with diagnostic label
    cls_cal = classify_pair(ref_rec, diag_rec, kind="auto")
    assert cls_cal["kind"] == "calibration"
    assert any("diagnostic override on target" in lbl for lbl in cls_cal["labels"])
    rpr_row = next(r for r in cls_cal["stack_diff"] if r["field"] == "bf16_reduced_precision_reduction")
    assert rpr_row["reference"] == "True"
    assert rpr_row["target"] == "false"
    assert rpr_row["same"] is False

    # Compare 2: A100-diag-off vs MI210-default -> matched with explicit diagnostic override label on reference
    cls_diag_vs_amd = classify_pair(diag_rec, mi210_rec, kind="auto")
    assert cls_diag_vs_amd["kind"] == "matched"
    assert any("diagnostic override on reference" in lbl for lbl in cls_diag_vs_amd["labels"])

    # Compare 3: A100-default vs MI210-default -> clean matched without diagnostic label
    cls_clean = classify_pair(ref_rec, mi210_rec, kind="auto")
    assert cls_clean["kind"] == "matched"
    assert not any("diagnostic override" in lbl for lbl in cls_clean["labels"])
