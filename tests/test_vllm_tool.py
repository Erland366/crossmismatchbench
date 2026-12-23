"""Unit and end-to-end tests for the vLLM migration tool (`cmb`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pytest
import torch

from crossmismatchbench.cli import main as cli_main
from crossmismatchbench.levels import Vendor
from crossmismatchbench.record import read_record
from crossmismatchbench.vllm_tool.compare import classify_pair, compare_vllm_runs
from crossmismatchbench.vllm_tool.report import render_markdown, render_terminal_summary
from crossmismatchbench.vllm_tool.runner import (
    VLLMConfig,
    compute_required_kv_tokens,
    infer_model_id_from_path,
    infer_revision_from_path,
    record_vllm,
    score_mc_from_topk,
)
from crossmismatchbench.vllm_tool.schema import (
    TOP_K_PAD_ID,
    TaskSpec,
    VLLMPrompt,
    infer_vendor_and_generation,
    load_run_bundle,
    parse_task_spec,
    verify_sha256sums,
)


class FakeTokenizer:
    """Small deterministic word/letter tokenizer for CPU-only tests."""

    def __init__(self) -> None:
        self._vocab = {
            0: "<bos>",
            1: "<eos>",
            2: " A",
            3: " B",
            4: " C",
            5: " D",
            6: " E",
            7: "The answer is ",
            8: "42",
            9: "43",
            10: "Question: ",
            11: "2+2?",
            12: "step ",
            13: "1 ",
            14: "done",
        }
        self._inv = {v: k for k, v in self._vocab.items()}
        self.eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._inv:
            return [self._inv[text]]
        ids = [0] if add_special_tokens else []
        for tok in text.split():
            if tok in self._inv:
                ids.append(self._inv[tok])
            elif (" " + tok) in self._inv:
                ids.append(self._inv[" " + tok])
            else:
                ids.append(10)
        return ids

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        return_dict: bool = True,
    ) -> dict[str, list[int]]:
        content = " ".join(m.get("content", "") for m in messages)
        return {"input_ids": self.encode(content, add_special_tokens=True)}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        parts = []
        for i in ids:
            if skip_special_tokens and i in (0, 1):
                continue
            parts.append(self._vocab.get(int(i), f"<t{i}>"))
        return "".join(parts)


class FakeVLLMBackend:
    """Deterministic fake vLLM backend with configurable outputs and logprob shift."""

    def __init__(
        self,
        *,
        device_name: str,
        cuda: str = "",
        hip: str = "",
        attention_backend: str = "TRITON_ATTN",
        vllm_version: str = "0.11.2",
        vllm_commit: str = "gaaddc9c82",
        kv_cache_tokens: int = 32768,
        flip_gsm8k: bool = False,
        lp_delta: float = 0.0,
    ) -> None:
        self._env = {
            "device_name": device_name,
            "gpus": "1",
            "torch": "2.9.0",
            "cuda": cuda,
            "hip": hip,
            "vllm": vllm_version,
            "vllm_commit": vllm_commit,
            "triton": "3.5.0" if cuda else "3.4.0",
            "transformers": "4.57.3",
            "python": "3.12.11",
            "hostname": "test-host",
            "driver": "570.0" if cuda else "7.0.0",
            "attention_backend": attention_backend,
            "kv_cache_tokens": str(kv_cache_tokens),
            "vllm_env_json": json.dumps({"VLLM_ATTENTION_BACKEND": attention_backend}),
            "git_commit": "deadbeef",
            "git_dirty": "False",
        }
        self.kv_cache_tokens = kv_cache_tokens
        self._flip_gsm8k = flip_gsm8k
        self._lp_delta = lp_delta

    def generate(self, prompts: Sequence[VLLMPrompt], top_k: int, seed: int) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for p in prompts:
            if p.task_group == "mmlu":
                # Choice B (id=3) wins on both sides
                out[p.id] = {
                    "tokens": [3],
                    "finish_reason": "length",
                    "logprobs": [[(3, -0.10 + self._lp_delta), (2, -1.20), (4, -2.00), (5, -2.50)]],
                }
            else:
                # GSM8K: ref produces [7, 8, 1] ("The answer is 42"); target can flip token 1 from 8 -> 9 ("43")
                ans_tok = 9 if (self._flip_gsm8k and p.id.endswith("/0")) else 8
                lp_pos1 = (
                    [(9, -0.45), (8, -0.50), (14, -3.0)]
                    if ans_tok == 9
                    else [(8, -0.48 + self._lp_delta), (9, -0.52), (14, -3.0)]
                )
                out[p.id] = {
                    "tokens": [7, ans_tok, 1],
                    "finish_reason": "stop",
                    "logprobs": [
                        [(7, -0.05 + self._lp_delta), (12, -2.5), (13, -3.5)],
                        lp_pos1,
                        [(1, -0.02 + self._lp_delta), (14, -4.0), (13, -5.0)],
                    ],
                }
        return out

    def score(self, prompts: Sequence[VLLMPrompt], top_k: int, seed: int) -> dict[str, list[list[tuple[int, float]] | None]]:
        out: dict[str, list[list[tuple[int, float]] | None]] = {}
        for p in prompts:
            rows: list[list[tuple[int, float]] | None] = []
            for pos, tok in enumerate(p.score_continuation):
                if p.task_group == "mmlu":
                    rows.append([(3, -0.10 + self._lp_delta), (2, -1.20), (4, -2.00), (5, -2.50)])
                elif pos == 1 and self._flip_gsm8k and p.id.endswith("/0"):
                    # Top-1 flips on a low-gap position (gap 0.04 on reference)
                    rows.append([(9, -0.45), (8, -0.50), (14, -3.0)])
                elif pos == 1:
                    rows.append([(8, -0.48 + self._lp_delta), (9, -0.52), (14, -3.0)])
                else:
                    rows.append([(int(tok), -0.05 + self._lp_delta), (12, -2.50), (13, -3.50)])
            out[p.id] = rows
        return out

    def score_with_logits(
        self,
        prompts: Sequence[VLLMPrompt],
        top_k: int,
        seed: int,
        logit_prompt_ids: frozenset[str],
    ) -> tuple[dict[str, list[list[tuple[int, float]] | None]], dict[str, torch.Tensor]]:
        score_out = self.score(prompts, top_k=top_k, seed=seed)
        vocab = 16
        full_logits: dict[str, torch.Tensor] = {}
        for p in prompts:
            if p.id not in logit_prompt_ids:
                continue
            rows = score_out[p.id]
            mat = torch.full((len(rows), vocab), -8.0, dtype=torch.bfloat16)
            for pos, entries in enumerate(rows):
                if not entries:
                    continue
                for tid, lp in entries:
                    mat[pos, int(tid)] = torch.tensor(lp + 5.0, dtype=torch.bfloat16)
            if self._lp_delta != 0.0:
                mat[:, 0] = torch.tensor(-8.0 + self._lp_delta * 10.0, dtype=torch.bfloat16)
            full_logits[p.id] = mat
        return score_out, full_logits

    def environment(self) -> dict[str, str]:
        return dict(self._env)


def _write_sample_workloads(tmp_path: Path) -> tuple[Path, Path, Path]:
    model_dir = tmp_path / "models--unsloth--Llama-3.1-8B-Instruct" / "snapshots" / "4699cc75b550f9c6f3173fb80f4703b62d946aa5"
    model_dir.mkdir(parents=True)
    (model_dir / "generation_config.json").write_text(json.dumps({"eos_token_id": 1}))

    mmlu = tmp_path / "mmlu.json"
    mmlu.write_text(json.dumps([
        {"id": "mmlu/0", "text": "Question: 2+2?", "answer": "B"},
        {"id": "mmlu/1", "text": "Question: 2+2?", "answer": "B"},
    ]))
    gsm8k = tmp_path / "gsm8k.json"
    gsm8k.write_text(json.dumps([
        {"id": "gsm8k/0", "messages": [{"role": "user", "content": "2+2?"}], "answer": "42"},
        {"id": "gsm8k/1", "messages": [{"role": "user", "content": "2+2?"}], "answer": "42"},
    ]))
    return model_dir, mmlu, gsm8k


def test_schema_helpers_and_path_inference(tmp_path: Path) -> None:
    p = tmp_path / "prompts.json"
    p.write_text("[]")
    spec = parse_task_spec(f"gsm8k:{p}:512:gsm8k")
    assert spec == TaskSpec("gsm8k", p, 512, "gsm8k")
    plain = parse_task_spec(str(p), default_max_new_tokens=64, default_grader="math")
    assert plain == TaskSpec("prompts", p, 64, "math")
    with pytest.raises(ValueError, match="max-new-tokens"):
        parse_task_spec(str(p))

    assert infer_vendor_and_generation("NVIDIA A100-SXM4-40GB", cuda_version="12.8") == (Vendor.NVIDIA, "A100", "gen-a")
    assert infer_vendor_and_generation("AMD Instinct MI210", hip_version="7.0.0") == (Vendor.AMD, "MI210", "gen-a")
    assert infer_vendor_and_generation("gfx90a", hip_version="7.0.0") == (Vendor.AMD, "MI210", "gen-a")
    assert infer_vendor_and_generation("NVIDIA H100 80GB", cuda_version="12.8") == (Vendor.NVIDIA, "H100", "gen-h")

    snap = tmp_path / "models--org--my-model" / "snapshots" / "abcdef123456"
    assert infer_model_id_from_path(snap) == "org/my-model"
    assert infer_revision_from_path(snap) == "abcdef123456"


def test_score_mc_from_topk_and_missing_choice_fails() -> None:
    ids = np.array([3, 2, 4, 5, TOP_K_PAD_ID], dtype=np.int32)
    lps = np.array([-0.1, -1.2, -2.0, -2.5, np.nan], dtype=np.float64)
    assert score_mc_from_topk(ids, lps, [2, 3, 4, 5]) == "B"
    with pytest.raises(ValueError, match="missing from saved top-K"):
        score_mc_from_topk(ids[:3], lps[:3], [2, 3, 4, 5])


def test_kv_headroom_check_enforced(tmp_path: Path) -> None:
    model_dir, mmlu, gsm8k = _write_sample_workloads(tmp_path)
    prompts = [VLLMPrompt("p0", "gsm8k", (0, 10, 11), max_new_tokens=512)]
    assert compute_required_kv_tokens(prompts, max_num_seqs=1) == 528

    cfg = VLLMConfig(
        model_path=model_dir,
        out_dir=tmp_path / "too_small_kv",
        tasks=(TaskSpec("mmlu", mmlu, 1, "mmlu"), TaskSpec("gsm8k", gsm8k, 512, "gsm8k")),
        batching="batch",
        attention="TRITON_ATTN",
        check_kv_headroom=True,
    )
    with pytest.raises(RuntimeError, match="KV cache capacity"):
        record_vllm(
            cfg,
            backend_factory=lambda _: FakeVLLMBackend(
                device_name="NVIDIA A100-SXM4-40GB", cuda="12.8", kv_cache_tokens=128
            ),
            tokenizer=FakeTokenizer(),
        )


def test_end_to_end_record_replay_compare_and_drilldown(tmp_path: Path) -> None:
    model_dir, mmlu, gsm8k = _write_sample_workloads(tmp_path)
    tok = FakeTokenizer()

    # 1. Record NVIDIA reference (A100, TRITON_ATTN, serial)
    ref_dir = tmp_path / "a100-serial-1"
    ref_cfg = VLLMConfig(
        model_path=model_dir,
        out_dir=ref_dir,
        tasks=(TaskSpec("mmlu", mmlu, 1, "mmlu"), TaskSpec("gsm8k", gsm8k, 512, "gsm8k")),
        dtype="bfloat16",
        batching="serial",
        attention="TRITON_ATTN",
        mode="both",
        top_k=4,
    )
    record_vllm(
        ref_cfg,
        backend_factory=lambda _: FakeVLLMBackend(
            device_name="NVIDIA A100-SXM4-40GB", cuda="12.8", attention_backend="TRITON_ATTN"
        ),
        tokenizer=tok,
    )
    assert verify_sha256sums(ref_dir)

    # Overwrite refusal
    with pytest.raises(FileExistsError):
        record_vllm(
            ref_cfg,
            backend_factory=lambda _: FakeVLLMBackend(device_name="NVIDIA A100-SXM4-40GB", cuda="12.8"),
            tokenizer=tok,
        )

    # 2. Replay on AMD MI210 via --from-reference (inherits exact prompts, continuations, settings, TRITON_ATTN)
    tgt_dir = tmp_path / "mi210-serial-1"
    tgt_cfg = VLLMConfig(
        model_path=model_dir,
        out_dir=tgt_dir,
        from_reference=ref_dir,
    )
    record_vllm(
        tgt_cfg,
        backend_factory=lambda _: FakeVLLMBackend(
            device_name="AMD Instinct MI210",
            hip="7.0.0",
            attention_backend="TRITON_ATTN",
            vllm_commit="g839868462",
            flip_gsm8k=True,
            lp_delta=-0.01,
        ),
        tokenizer=tok,
    )

    # Conflict check on --from-reference
    with pytest.raises(ValueError, match="conflict"):
        record_vllm(
            VLLMConfig(
                model_path=model_dir,
                out_dir=tmp_path / "conflict",
                from_reference=ref_dir,
                dtype="float16",
                explicit_fields=frozenset({"dtype"}),
            ),
            backend_factory=lambda _: FakeVLLMBackend(device_name="AMD Instinct MI210", hip="7.0.0"),
            tokenizer=tok,
        )

    # 3. Compare A100 vs MI210 (all five ICLR paper metric families)
    cmp_dir = tmp_path / "cmp-a100-vs-mi210"
    summary = compare_vllm_runs(ref_dir, tgt_dir, cmp_dir, boot=200)

    assert summary["kind"] == "matched"
    assert any("matched attention: TRITON_ATTN" in lbl for lbl in summary["labels"])
    assert any("vllm commit differs" in lbl for lbl in summary["labels"])
    # Family 1 (Bitwise) & Family 2 (Logit differences) on full-vocab BF16 logits
    logits_ov = summary["overall"]["logits"]
    assert logits_ov is not None
    assert logits_ov["cases"] == 4
    assert logits_ov["positions"] == 8
    assert logits_ov["vocab"] == 16
    assert 0.0 < logits_ov["equal_bits_frac"] < 1.0
    assert logits_ov["all_bits_equal"] is False
    assert logits_ov["raw_logit_mse"] > 0.0
    assert logits_ov["prob_mse"] > 0.0
    assert logits_ov["forward_kl"] > 0.0
    assert len(logits_ov["raw_logit_mse_ci95"]) == 2
    assert len(logits_ov["forward_kl_ci95"]) == 2
    assert logits_ov["nonfinite_target"] == 0
    # Family 4 (Token agreement): fixed-input sequence match + rollout match
    assert summary["overall"]["generate"]["rollout_equal"] == 3
    assert summary["overall"]["generate"]["rollout_cases"] == 4
    assert summary["overall"]["score"]["same_greedy_token"] == 7
    assert summary["overall"]["score"]["ref_input_seq_equal"] == 3
    assert summary["overall"]["score"]["ref_input_seq_cases"] == 4
    # Family 5 (Task accuracy & flips)
    assert summary["overall"]["task"]["flips_lost"] == 1
    assert summary["overall"]["task"]["flips_gained"] == 0
    assert summary["overall"]["task"]["flipped_ids"] == ["gsm8k/0"]
    assert summary["by_task"]["mmlu"]["generate"]["rollout_equal"] == 2
    assert summary["by_task"]["gsm8k"]["task"]["flips_lost"] == 1
    assert summary["by_task"]["gsm8k"]["logits"]["cases"] == 2
    assert summary["overall"]["score"]["top1_flipped_positions"] == 1
    # Fragility: the flipped position had ref gap 0.04, smaller than equal positions
    assert summary["overall"]["score"]["fragility_median_gap_flipped"] == pytest.approx(0.04, abs=1e-6)
    assert summary["overall"]["score"]["fragility_median_gap_equal"] > 0.5

    # Verify all 4 output files and all 5 MetricFamily entries in ComparisonRecord
    comp_rec = read_record(cmp_dir / "comparison.json")
    assert comp_rec["kind"] == "ComparisonRecord"
    fam_names = {f["family"] for f in comp_rec["families"]}
    assert fam_names == {"bitwise", "values", "top_k", "tokens", "task"}
    report_md = (cmp_dir / "report.md").read_text()
    assert "Five Metric Families" in report_md
    assert "TRITON_ATTN" in report_md
    assert "gsm8k/0" in report_md
    assert "drilldown_prompts.json" in report_md
    drill = json.loads((cmp_dir / "drilldown_prompts.json").read_text())
    assert len(drill) == 1
    assert drill[0]["id"] == "gsm8k/0"
    assert drill[0]["flip_kind"] == "lost"
    assert drill[0]["continuation"] == [7, 8, 1]

    # Verify terminal summary & CLI commands (`verify`, `report`, `compare`)
    term = render_terminal_summary(summary)
    assert "Bitwise (F1):" in term
    assert "Logits (F2):" in term
    assert "Top-K (F3):" in term
    assert "Tokens (F4):" in term
    assert "Task (F5):" in term
    assert cli_main(["verify", str(ref_dir)]) == 0
    assert cli_main(["report", str(cmp_dir)]) == 0
    assert cli_main(["report", str(cmp_dir), "--markdown"]) == 0


def test_classification_modes_and_continuations_from(tmp_path: Path) -> None:
    model_dir, mmlu, gsm8k = _write_sample_workloads(tmp_path)
    tok = FakeTokenizer()

    # Serial 1 & Serial 2 on A100 -> self_repeat
    s1 = tmp_path / "a100-s1"
    s2 = tmp_path / "a100-s2"
    b1 = tmp_path / "a100-b1"
    amd_rocm = tmp_path / "mi300-rocm"

    for out in (s1, s2):
        record_vllm(
            VLLMConfig(
                model_path=model_dir,
                out_dir=out,
                tasks=(TaskSpec("mmlu", mmlu, 1, "mmlu"), TaskSpec("gsm8k", gsm8k, 512, "gsm8k")),
                batching="serial",
                attention="FLASH_ATTN",
                top_k=4,
            ),
            backend_factory=lambda _: FakeVLLMBackend(
                device_name="NVIDIA A100-SXM4-40GB", cuda="12.8", attention_backend="FLASH_ATTN"
            ),
            tokenizer=tok,
        )

    # Batch 1 scoring on serial-1's continuations -> calibration
    record_vllm(
        VLLMConfig(
            model_path=model_dir,
            out_dir=b1,
            tasks=(TaskSpec("mmlu", mmlu, 1, "mmlu"), TaskSpec("gsm8k", gsm8k, 512, "gsm8k")),
            continuations_from=s1,
            batching="batch",
            attention="FLASH_ATTN",
            top_k=4,
        ),
        backend_factory=lambda _: FakeVLLMBackend(
            device_name="NVIDIA A100-SXM4-40GB",
            cuda="12.8",
            attention_backend="FLASH_ATTN",
            flip_gsm8k=True,
        ),
        tokenizer=tok,
    )

    # Cross-generation + approximate counterpart attention (A100 FLASH_ATTN vs MI300X ROCM_ATTN)
    record_vllm(
        VLLMConfig(
            model_path=model_dir,
            out_dir=amd_rocm,
            from_reference=s1,
            attention="ROCM_ATTN",
        ),
        backend_factory=lambda _: FakeVLLMBackend(
            device_name="AMD Instinct MI300X", hip="7.0.0", attention_backend="ROCM_ATTN"
        ),
        tokenizer=tok,
    )

    rep_cmp = compare_vllm_runs(s1, s2, tmp_path / "cmp-repeat", boot=100)
    assert rep_cmp["kind"] == "self_repeat"
    assert rep_cmp["overall"]["score"]["exact_topk_frac"] == 1.0
    assert rep_cmp["overall"]["logits"]["all_bits_equal"] is True
    assert rep_cmp["overall"]["logits"]["raw_logit_mse"] == 0.0
    assert rep_cmp["overall"]["logits"]["forward_kl"] == 0.0

    # Also test --logit-prompts 0 (top-K only mode)
    no_lp_1 = tmp_path / "a100-nolp-1"
    no_lp_2 = tmp_path / "a100-nolp-2"
    for out in (no_lp_1, no_lp_2):
        record_vllm(
            VLLMConfig(
                model_path=model_dir,
                out_dir=out,
                tasks=(TaskSpec("mmlu", mmlu, 1, "mmlu"),),
                batching="serial",
                attention="FLASH_ATTN",
                top_k=4,
                logit_prompts=0,
            ),
            backend_factory=lambda _: FakeVLLMBackend(
                device_name="NVIDIA A100-SXM4-40GB", cuda="12.8", attention_backend="FLASH_ATTN"
            ),
            tokenizer=tok,
        )
    nolp_cmp = compare_vllm_runs(no_lp_1, no_lp_2, tmp_path / "cmp-nolp", boot=100)
    assert nolp_cmp["overall"]["logits"] is None
    assert "not captured" in render_terminal_summary(nolp_cmp)

    cal_cmp = compare_vllm_runs(s1, b1, tmp_path / "cmp-cal", boot=100)
    assert cal_cmp["kind"] == "calibration"
    assert any("calibration:" in lbl for lbl in cal_cmp["labels"])
    assert cal_cmp["overall"]["score"]["positions"] == 8

    xgen_cmp = compare_vllm_runs(s1, amd_rocm, tmp_path / "cmp-xgen")
    assert xgen_cmp["kind"] == "matched"
    assert any("approximate counterpart attention: FLASH_ATTN vs ROCM_ATTN" in lbl for lbl in xgen_cmp["labels"])
    assert any("cross-generation:" in lbl for lbl in xgen_cmp["labels"])

    # Non-NVIDIA as reference in cross-vendor pair must fail (ADR 0007)
    with pytest.raises(ValueError, match="NVIDIA"):
        classify_pair(load_run_bundle(amd_rocm)["record"], load_run_bundle(s1)["record"])

    # Tampering with a file triggers SHA256SUMS verification failure
    (s2 / "tokens.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        compare_vllm_runs(s1, s2, tmp_path / "cmp-tampered")


def test_cli_module_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "crossmismatchbench.cli", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "record" in proc.stdout
    assert "compare" in proc.stdout
    assert "verify" in proc.stdout
    assert "report" in proc.stdout
