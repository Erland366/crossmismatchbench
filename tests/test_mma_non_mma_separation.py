"""End-to-end tests for MMA vs Non-MMA testing separation (Parts 1-4)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file as np_load_file
from safetensors.numpy import save_file as np_save_file

from crossmismatchbench.cli import main as cmb_main
from crossmismatchbench.executor import HFExecutor, PromptInput, realize_components
from crossmismatchbench.inventory import load_inventory
from crossmismatchbench.levels import Track, Vendor
from crossmismatchbench.model import ModelSpec
from crossmismatchbench.override import (
    OverrideModule,
    apply_non_mma_override,
    fp32_activation,
    fp32_module,
    fp32_rmsnorm,
    parse_non_mma_override_spec,
    select_non_mma_modules,
)
from crossmismatchbench.probes.non_mma import (
    L0_CAPTURE_JSON,
    L0_OUTPUTS_SAFETENSORS,
    compare_l0_captures,
    render_l0_markdown,
    render_l0_terminal,
    run_l0_suite,
)
from crossmismatchbench.record import RunRecord, RunRole, write_record
from crossmismatchbench.sites import (
    ComputeClass,
    OperatorKind,
    compute_class_for_site_type,
    default_compute_class,
    load_site_list,
)
from crossmismatchbench.stack import Component, Stack
from crossmismatchbench.vllm_tool.drilldown_bridge import (
    render_drilldown_markdown,
    render_drilldown_terminal,
    summarize_replay,
)
from crossmismatchbench.vllm_tool.report import render_markdown, render_terminal_summary
from crossmismatchbench.workload import Capture, InputSet, Mode, Workload

ROOT = Path(__file__).resolve().parents[1]


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).to(dtype=torch.bfloat16)
    model.eval()
    return model


def test_part1_compute_class_across_all_site_lists() -> None:
    llama = load_site_list(ROOT / "sites/llama-3.1-8b.yaml")
    assert len(llama.steps_in_class(ComputeClass.NON_MMA)) == 195
    assert len(llama.steps_in_class(ComputeClass.MMA)) == 225
    assert len(llama.steps_in_class(ComputeClass.MMA_HYBRID)) == 32
    assert llama.step("L0.mlp.down").compute_class is ComputeClass.MMA
    assert llama.step("L0.attn_norm").compute_class is ComputeClass.NON_MMA
    assert llama.step("L0.attn.sdpa").compute_class is ComputeClass.MMA_HYBRID

    olmoe = load_site_list(ROOT / "sites/olmoe-1b-7b.yaml")
    assert olmoe.step("L0.moe.router_logits").compute_class is ComputeClass.MMA
    assert olmoe.step("L0.moe.experts").compute_class is ComputeClass.MMA
    assert olmoe.step("L0.moe.route_weights").compute_class is ComputeClass.NON_MMA
    assert olmoe.step("L0.moe.route_experts").compute_class is ComputeClass.NON_MMA
    assert olmoe.step("L0.attn.sdpa").compute_class is ComputeClass.MMA_HYBRID

    qwen = load_site_list(ROOT / "sites/qwen2.5-7b.yaml")
    assert qwen.step("lm_head").compute_class is ComputeClass.MMA
    assert qwen.step("final_norm").compute_class is ComputeClass.NON_MMA

    # Retroactive lookup without SiteList
    assert compute_class_for_site_type("mlp.down") is ComputeClass.MMA
    assert compute_class_for_site_type("attn_norm") is ComputeClass.NON_MMA
    assert compute_class_for_site_type("attn.sdpa") is ComputeClass.MMA_HYBRID
    assert default_compute_class(OperatorKind.SOFTMAX) is ComputeClass.NON_MMA


def test_part2_two_gate_drilldown_pass_fail_and_real_e5_replay(tmp_path: Path) -> None:
    # Synthetic PASS case: 0 diffs in non_mma, non-zero in mma
    pass_payload = {
        "prompts": {
            "p0": {
                "L0.attn_norm": {
                    "local": {"elements": 100, "equal_bits": 100, "sq_err": 0.0, "max_abs": 0.0},
                    "accumulated": {"elements": 100, "equal_bits": 100, "sq_err": 0.0, "max_abs": 0.0},
                },
                "L0.mlp.down": {
                    "local": {"elements": 100, "equal_bits": 70, "sq_err": 1e-4, "max_abs": 0.05},
                    "accumulated": {"elements": 100, "equal_bits": 60, "sq_err": 2e-4, "max_abs": 0.05},
                },
            }
        }
    }
    s_pass = summarize_replay(pass_payload)
    assert s_pass["non_mma_parity_gate"]["status"] == "PASS"
    assert s_pass["non_mma_parity_gate"]["diff_elements"] == 0
    assert s_pass["mma_boundary"]["mma"]["local_diff_elements"] == 30

    # Synthetic FAIL case: even 1 differing bit in non_mma fails the gate
    fail_payload = {
        "prompts": {
            "p0": {
                "L0.attn_norm": {
                    "local": {"elements": 100, "equal_bits": 99, "sq_err": 1e-8, "max_abs": 1e-4},
                    "accumulated": {"elements": 100, "equal_bits": 99, "sq_err": 1e-8, "max_abs": 1e-4},
                },
                "L0.mlp.down": {
                    "local": {"elements": 100, "equal_bits": 70, "sq_err": 1e-4, "max_abs": 0.05},
                    "accumulated": {"elements": 100, "equal_bits": 60, "sq_err": 2e-4, "max_abs": 0.05},
                },
            }
        }
    }
    s_fail = summarize_replay(fail_payload, compute_class="non_mma")
    assert s_fail["compute_class"] == "non_mma"
    assert s_fail["non_mma_parity_gate"]["status"] == "FAIL"
    assert [r["site_type"] for r in s_fail["non_mma_parity_gate"]["failing_site_types"]] == ["attn_norm"]
    assert all(r["compute_class"] == "non_mma" for r in s_fail["by_site_type"])
    md = render_drilldown_markdown(s_fail)
    term = render_drilldown_terminal(s_fail)
    assert "Non-MMA Parity Gate" in md and "FAIL" in md
    assert "--non-mma-override" in md
    assert "Non-MMA Parity Gate" in term

    # Real E5 Llama-3.1-8B replay verification via CLI if present
    e5_replay = ROOT / "runs/e5/replay/gsm8k-a100-mi210.json"
    if e5_replay.is_file():
        out_dir = tmp_path / "e5_non_mma_dd"
        rc = cmb_main([
            "drilldown",
            "--from-replay",
            str(e5_replay),
            "--sites",
            str(ROOT / "sites/llama-3.1-8b.yaml"),
            "--class",
            "non_mma",
            "--out",
            str(out_dir),
        ])
        assert rc == 0
        summary = json.loads((out_dir / "drilldown_summary.json").read_text())
        gate = summary["non_mma_parity_gate"]
        assert gate["status"] == "FAIL"
        assert gate["site_count"] == 195
        assert gate["diff_elements"] == 1437
        assert {r["site_type"] for r in gate["failing_site_types"]} == {"attn_norm", "mlp_norm", "rope_table"}
        assert summary["by_compute_class"]["mma"]["site_count"] == 225
        assert summary["by_compute_class"]["mma_hybrid"]["site_count"] == 32


def test_part3_non_mma_override_and_cli_eval_kernel(tmp_path: Path) -> None:
    model = _tiny_llama()
    mod_path, attr, sel = parse_non_mma_override_spec("crossmismatchbench.override:fp32_rmsnorm")
    assert (mod_path, attr, sel) == ("crossmismatchbench.override", "fp32_rmsnorm", "all_norms")

    norms = select_non_mma_modules(model, "all_norms")
    assert len(norms) == 5  # 2 layers * 2 norms + final norm
    acts = select_non_mma_modules(model, "all_activations")
    assert len(acts) == 2

    # Refuses nn.Linear loudly
    with pytest.raises(ValueError, match="linear_override"):
        select_non_mma_modules(model, "down_proj")

    # Apply non_mma_override via realize_components and verify OverrideModule wraps cleanly
    realize_components(
        model,
        (Component("non_mma_override", "crossmismatchbench.override:fp32_rmsnorm@all_norms", "override"),),
        {},
    )
    assert isinstance(model.model.layers[0].input_layernorm, OverrideModule)
    # Double override refused loudly
    with pytest.raises(ValueError, match="already"):
        apply_non_mma_override(model, "crossmismatchbench.override:fp32_rmsnorm@all_norms")

    # End-to-end CLI eval-kernel --non-mma-override --tier both on tiny Llama
    model_dir = tmp_path / "models--org--tiny" / "snapshots" / "rev0001"
    model_dir.mkdir(parents=True)
    base_model = _tiny_llama()
    base_model.save_pretrained(model_dir)
    # Build minimal 2-layer site list & inventory
    sites_raw = (ROOT / "sites/llama-3.1-8b.yaml").read_text().replace("n_layers: 32", "n_layers: 2")
    sites_path = tmp_path / "tiny_sites.yaml"
    sites_path.write_text(sites_raw)
    inv_path = ROOT / "inventories/llama-3.1-8b/hf-mi210.yaml"

    sites = load_site_list(sites_path)
    inv = load_inventory(inv_path, sites.n_layers)
    settings = {"dtype": "bf16", "batch_size": "1", "kv_cache": "false"}
    comps = (
        Component("model_impl", "hf", __import__("transformers").__version__),
        Component("attention", "eager", "2.7.1"),
    )
    ref_dir = tmp_path / "ref_score"
    cont_dir = tmp_path / "ref_gen"
    cont_dir.mkdir()
    (cont_dir / "tokens.json").write_text(json.dumps({"p0": [5, 6]}))
    prompts = [PromptInput("p0", (1, 2, 3, 4), (5, 6))]
    wl = Workload("tiny", Track.INFERENCE, Mode.SCORE, InputSet("tiny", "r", "s", 1, "d", 0), top_k_saved=5)
    cap = Capture(probe_prompts=1, steps=None, logit_prompts=1)
    base_model.config._attn_implementation = "eager"
    outputs = HFExecutor(base_model, settings, inv, comps).run(wl, prompts, cap, ref_dir)
    rec = RunRecord(
        run_id="ref_score",
        role=RunRole.REFERENCE,
        created_at="2026-12-27T00:00:00Z",
        model=ModelSpec("org/tiny", "rev0001"),
        stack=Stack(Vendor.NVIDIA, "CPU", "gen-a", comps, settings),
        workload=wl,
        capture=cap,
        swaps=(),
        environment={"continuations_from": str(cont_dir)},
        outputs=outputs,
    )
    write_record(rec, ref_dir / "record.json")

    ek_out = tmp_path / "ek_non_mma"
    rc = cmb_main([
        "eval-kernel",
        "--reference", str(ref_dir),
        "--model-path", str(model_dir),
        "--sites", str(sites_path),
        "--inventory", str(inv_path),
        "--non-mma-override", "crossmismatchbench.override:fp32_rmsnorm@all_norms",
        "--class", "non_mma",
        "--tier", "both",
        "--device", "cpu",
        "--boot", "100",
        "--out", str(ek_out),
    ])
    assert rc == 0
    ek_sum = json.loads((ek_out / "eval_kernel_summary.json").read_text())
    assert ek_sum["tier1"]["n_steps"] == 5
    assert ek_sum["tier1"]["non_mma_parity_gate"]["status"] == "PASS"
    assert ek_sum["tier2"]["override_vs_reference"]["cases"] == 1


def test_part4_l0_suites_and_two_stage_report(tmp_path: Path) -> None:
    ref_l0 = tmp_path / "l0_ref"
    tgt_l0 = tmp_path / "l0_tgt"
    assert cmb_main(["probe-l0", "record", "--out", str(ref_l0), "--suite", "both", "--device", "cpu", "--dtype", "bf16"]) == 0
    assert cmb_main(["probe-l0", "record", "--out", str(tgt_l0), "--suite", "both", "--device", "cpu", "--dtype", "bf16"]) == 0

    cmp_ok = tmp_path / "l0_cmp_ok"
    assert cmb_main(["probe-l0", "compare", str(ref_l0), str(tgt_l0), "--out", str(cmp_ok)]) == 0
    res_ok = json.loads((cmp_ok / "l0_comparison.json").read_text())
    assert res_ok["non_mma_status"] == "PASS"
    assert res_ok["failing_ops"] == []
    assert res_ok["mma_status"] == "GRADED"

    # Flip 1 bit in one MMA op -> non_mma gate STILL PASSES, MMA stays GRADED with diff=1
    tgt_mma = tmp_path / "l0_tgt_mma_diff"
    tgt_mma.mkdir()
    arrs = dict(np_load_file(str(tgt_l0 / L0_OUTPUTS_SAFETENSORS)))
    meta = json.loads((tgt_l0 / L0_CAPTURE_JSON).read_text())
    k16 = arrs["mma/k16_small"].copy()
    k16.flat[0] ^= np.uint16(1)
    arrs["mma/k16_small"] = k16
    meta["ops"]["mma/k16_small"]["sha256"] = hashlib.sha256(k16.tobytes()).hexdigest()
    np_save_file(arrs, str(tgt_mma / L0_OUTPUTS_SAFETENSORS))
    (tgt_mma / L0_CAPTURE_JSON).write_text(json.dumps(meta, indent=2))
    res_mma = compare_l0_captures(ref_l0, tgt_mma)
    assert res_mma["non_mma_status"] == "PASS"
    assert res_mma["mma_status"] == "GRADED"
    k16_v = next(v for v in res_mma["mma"]["ops"] if v["op_name"] == "k16_small")
    assert k16_v["diff_elements"] == 1

    # Flip 1 bit in one non_mma op -> non_mma gate FAILS loudly
    tgt_nm = tmp_path / "l0_tgt_nm_diff"
    tgt_nm.mkdir()
    arrs2 = dict(np_load_file(str(tgt_l0 / L0_OUTPUTS_SAFETENSORS)))
    meta2 = json.loads((tgt_l0 / L0_CAPTURE_JSON).read_text())
    rn = arrs2["non_mma/rmsnorm"].copy()
    rn.flat[0] ^= np.uint16(1)
    arrs2["non_mma/rmsnorm"] = rn
    meta2["ops"]["non_mma/rmsnorm"]["sha256"] = hashlib.sha256(rn.tobytes()).hexdigest()
    np_save_file(arrs2, str(tgt_nm / L0_OUTPUTS_SAFETENSORS))
    (tgt_nm / L0_CAPTURE_JSON).write_text(json.dumps(meta2, indent=2))
    res_nm = compare_l0_captures(ref_l0, tgt_nm)
    assert res_nm["non_mma_status"] == "FAIL"
    assert "rmsnorm" in res_nm["failing_ops"]
    assert "FAIL" in render_l0_markdown(res_nm)
    assert "FAIL" in render_l0_terminal(res_nm)

    # Two-stage drilldown handoff in vllm_tool/report.py
    fake_summary = {
        "kind": "matched",
        "labels": ["matched attention: TRITON_ATTN"],
        "model": {"hf_id": "m", "revision": "r123456789012"},
        "reference_run": "a100",
        "target_run": "mi210",
        "reference_dir": "runs/ref",
        "stack_diff": [],
        "overall": {"prompts": 1},
        "by_task": {},
        "examples": [],
        "drilldown_count": 2,
    }
    md_rep = render_markdown(fake_summary)
    term_rep = render_terminal_summary(fake_summary)
    assert "--class non_mma" in md_rep
    assert "--class mma" in md_rep
    assert "--non-mma-override" in md_rep
    assert "--class non_mma" in term_rep
