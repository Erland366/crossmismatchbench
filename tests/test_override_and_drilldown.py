"""Tests for drop-in linear kernel overrides (ADR 0005), `cmb drilldown`, and `cmb eval-kernel`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from crossmismatchbench.cli import main as cli_main
from crossmismatchbench.executor import HFExecutor, PromptInput, environment, realize_components
from crossmismatchbench.inventory import load_inventory
from crossmismatchbench.levels import Track, Vendor
from crossmismatchbench.model import ModelSpec
from crossmismatchbench.override import (
    OverrideLinear,
    adapt_2d_matmul,
    apply_linear_override,
    chunked_fp32_linear,
    fp32_linear,
    load_override_callable,
    parse_override_spec,
    select_linear_modules,
)
from crossmismatchbench.record import RunRecord, RunRole, write_record
from crossmismatchbench.sites import load_site_list
from crossmismatchbench.stack import Component, Stack
from crossmismatchbench.tier1 import Tier1Harness
from crossmismatchbench.vllm_tool.drilldown_bridge import (
    render_drilldown_markdown,
    render_drilldown_terminal,
    run_drilldown,
    run_eval_kernel,
    summarize_replay,
)
from crossmismatchbench.workload import Capture, InputSet, Mode, Workload

from test_hf import HF_INV, tiny_llama

SITES_YAML = Path("sites/llama-3.1-8b.yaml")
SETTINGS = {"dtype": "bf16", "batch_size": "1", "kv_cache": "false"}
INPUTS = InputSet("synthetic", "none", "test", 2, "test")
PROMPTS = [PromptInput("gsm8k/0", (1, 5, 9, 2), (7, 7, 3)), PromptInput("gsm8k/1", (4, 4), (8, 1, 2, 6))]


def _save_tiny_checkpoint(tmp_path: Path, model: nn.Module) -> Path:
    ckpt = tmp_path / "tiny-llama-rev123456"
    ckpt.mkdir(parents=True)
    model.save_pretrained(ckpt)
    return ckpt


def _write_score_run(
    model: nn.Module,
    run_dir: Path,
    cont_dir: Path,
    *,
    role: RunRole,
    vendor: Vendor,
    device_name: str,
    components: tuple[Component, ...],
    inv,
) -> Path:
    cont_dir.mkdir(parents=True, exist_ok=True)
    if not (cont_dir / "tokens.json").exists():
        (cont_dir / "tokens.json").write_text(json.dumps({p.id: list(p.continuation) for p in PROMPTS}))
    wl = Workload("tiny", Track.TRAINING, Mode.SCORE, INPUTS, top_k_saved=5)
    cap = Capture(probe_prompts=2, logit_prompts=2, steps=None)
    outputs = HFExecutor(model, SETTINGS, inv, components).run(wl, PROMPTS, cap, run_dir)
    env = environment()
    env["continuations_from"] = str(cont_dir)
    stack = Stack(vendor, device_name, "gen-test", components, SETTINGS)
    rec = RunRecord(
        run_id=run_dir.name,
        role=role,
        created_at=f"2026-12-25T00:00:0{0 if role is RunRole.REFERENCE else 1}+00:00",
        model=ModelSpec("tiny/llama", "rev123456"),
        stack=stack,
        workload=wl,
        capture=cap,
        swaps=(),
        environment=env,
        outputs=outputs,
    )
    write_record(rec, run_dir / "record.json")
    return run_dir


def _build_two_layer_sites(tmp_path: Path) -> Path:
    # Copy the real Llama site list with n_layers=2 for tiny_llama.
    text = SITES_YAML.read_text().replace("n_layers: 32", "n_layers: 2")
    out = tmp_path / "tiny_llama_sites.yaml"
    out.write_text(text)
    return out


def test_override_spec_selectors_and_validation() -> None:
    assert parse_override_spec("crossmismatchbench.override:fp32_linear") == (
        "crossmismatchbench.override",
        "fp32_linear",
        "all_no_head",
    )
    assert parse_override_spec("crossmismatchbench.override:fp32_linear@down_proj") == (
        "crossmismatchbench.override",
        "fp32_linear",
        "down_proj",
    )
    with pytest.raises(ValueError):
        parse_override_spec("missing_colon")
    with pytest.raises(ValueError):
        parse_override_spec("crossmismatchbench.override:fp32_linear@")

    fn = load_override_callable("crossmismatchbench.override", "fp32_linear")
    assert fn is fp32_linear
    with pytest.raises(ValueError, match="no attribute"):
        load_override_callable("crossmismatchbench.override", "does_not_exist")

    model = tiny_llama()
    all_mods = select_linear_modules(model, "all")
    no_head = select_linear_modules(model, "all_no_head")
    assert "lm_head" in all_mods and "lm_head" not in no_head
    assert len(all_mods) == len(no_head) + 1

    down_only = select_linear_modules(model, "down_proj")
    assert len(down_only) == 2 and all(m.endswith(".down_proj") for m in down_only)

    wide_only = select_linear_modules(model, f"min_k={model.config.hidden_size + 1}")
    # Only down_proj has in_features == intermediate_size > hidden_size
    assert wide_only == down_only

    with pytest.raises(ValueError, match="matched 0"):
        select_linear_modules(model, "nonexistent_proj")

    # Apply override and confirm double-override raises loudly
    spec = "crossmismatchbench.override:fp32_linear@down_proj"
    replaced = apply_linear_override(model, spec)
    assert replaced == down_only
    with pytest.raises(ValueError, match="double-overriding"):
        apply_linear_override(model, spec)


def test_adapt_2d_matmul_and_override_linear_contract() -> None:
    lin = nn.Linear(8, 6, bias=True, dtype=torch.bfloat16)
    x = torch.randn(2, 3, 8, dtype=torch.bfloat16)

    f_nt = adapt_2d_matmul(lambda a, w: (a.float() @ w.float().t()).to(a.dtype), weight_transposed=False)
    f_tt = adapt_2d_matmul(lambda a, b: (a.float() @ b.float()).to(a.dtype), weight_transposed=True)
    y_nt = OverrideLinear(lin, f_nt, spec="test:nt")(x)
    y_tt = OverrideLinear(lin, f_tt, spec="test:tt")(x)
    y_expected = (x.float() @ lin.weight.float().t()).to(x.dtype) + lin.bias
    assert torch.equal(y_nt, y_expected)
    assert torch.equal(y_tt, y_expected)
    y_ref = fp32_linear(x, lin.weight, lin.bias)
    assert torch.allclose(y_nt.float(), y_ref.float(), atol=2e-2)

    y_chunk = chunked_fp32_linear(x, lin.weight, lin.bias, chunk_k=3)
    assert y_chunk.shape == y_ref.shape and y_chunk.dtype == x.dtype

    bad_dtype = OverrideLinear(lin, lambda a, w, b: a.float() @ w.float().t(), spec="test:bad_dtype")
    with pytest.raises(ValueError, match="expected output dtype"):
        bad_dtype(x)

    bad_shape = OverrideLinear(lin, lambda a, w, b: torch.zeros(1, dtype=a.dtype), spec="test:bad_shape")
    with pytest.raises(ValueError, match="expected output shape"):
        bad_shape(x)

    # Rich peer signature (out_dtype, site_name, split_k=1) works with zero boilerplate
    seen_meta: list[tuple[torch.dtype | None, str | None, int]] = []

    def peer_kernel(
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        out_dtype: torch.dtype | None = None,
        site_name: str | None = None,
        split_k: int = 1,
    ) -> torch.Tensor:
        seen_meta.append((out_dtype, site_name, split_k))
        return fp32_linear(inp, weight, bias).to(out_dtype or inp.dtype)

    y_peer = OverrideLinear(lin, peer_kernel, spec="peer:k", module_name="model.layers.0.mlp.down_proj")(x)
    assert y_peer.shape == y_ref.shape and y_peer.dtype == x.dtype
    assert seen_meta == [(torch.bfloat16, "model.layers.0.mlp.down_proj", 1)]


def test_tier1_and_tier2_bit_identical_with_linear_override(tmp_path: Path) -> None:
    inv = load_inventory(HF_INV, 2)
    sites_path = _build_two_layer_sites(tmp_path)
    sites = load_site_list(sites_path)

    base = tiny_llama()
    ckpt = _save_tiny_checkpoint(tmp_path, base)
    spec = "crossmismatchbench.override:chunked_fp32_linear@down_proj"
    comps = (Component("attention", "sdpa", "x"), Component("linear_override", spec, "test"))

    # Tier 2 full forward via HFExecutor
    m_t2 = tiny_llama()
    m_t2.load_state_dict(base.state_dict())
    out = HFExecutor(m_t2, SETTINGS, inv, comps).run(
        Workload("t", Track.TRAINING, Mode.SCORE, INPUTS, top_k_saved=5),
        PROMPTS[:1],
        Capture(probe_prompts=1, logit_prompts=1, steps=None),
        tmp_path / "t2",
    )
    caps = load_file(str(out.captures / "gsm8k__0.safetensors"))

    # Tier 1 operator harness via Tier1Harness.load
    harness = Tier1Harness.load(ckpt, SETTINGS, comps, inv, sites, "cpu")
    replayed = harness.replay(["L0.mlp.down", "L1.mlp.down"], caps)
    assert torch.equal(replayed["L0.mlp.down"], caps["L0.mlp.down"])
    assert torch.equal(replayed["L1.mlp.down"], caps["L1.mlp.down"])


def test_drilldown_from_replay_and_moe_integer_sites(tmp_path: Path) -> None:
    replay_payload = {
        "environment": {"device_name": "MI210"},
        "labels": ["matched"],
        "target_stack": {"vendor": "amd", "device": "MI210", "generation": "gen-a", "components": [], "settings": {}},
        "prompts": {
            "p0": {
                "embed": {
                    "accumulated": {"elements": 100, "equal_bits": 100, "sq_err": 0.0, "max_abs": 0.0},
                    "local": {"elements": 100, "equal_bits": 100, "sq_err": 0.0, "max_abs": 0.0},
                },
                "L0.mlp.down": {
                    "accumulated": {"elements": 100, "equal_bits": 20, "sq_err": 0.5, "max_abs": 0.2},
                    "local": {"elements": 100, "equal_bits": 70, "sq_err": 0.1, "max_abs": 0.05},
                },
                "L0.moe.route_experts": {
                    "accumulated": {"elements": 16, "equal_bits": 14, "sq_err": None, "max_abs": None},
                    "local": {"elements": 16, "equal_bits": 15, "sq_err": None, "max_abs": None},
                },
            }
        },
    }
    rpath = tmp_path / "replay.json"
    rpath.write_text(json.dumps(replay_payload))

    out_dir = tmp_path / "dd_out"
    assert cli_main(["drilldown", "--from-replay", str(rpath), "--out", str(out_dir)]) == 0
    summary = json.loads((out_dir / "drilldown_summary.json").read_text())
    assert summary["top_offender"]["site_type"] == "mlp.down"
    assert summary["top_offender"]["suggested_selector"] == "down_proj"
    assert summary["first_local_mismatch"][0]["site"] == "L0.mlp.down"
    md = (out_dir / "drilldown_report.md").read_text()
    assert "mlp.down" in md and "down_proj" in md
    assert "mlp.down" in render_drilldown_terminal(summary)

    # Also verify against the real E5 Llama-3.1-8B replay if present in workspace
    e5_replay = Path("runs/e5/replay/gsm8k-a100-mi210.json")
    if e5_replay.is_file():
        e5_sum = summarize_replay(e5_replay)
        assert e5_sum["n_prompts"] == 4
        assert e5_sum["top_offender"]["site_type"] == "mlp.down"
        assert e5_sum["top_offender"]["suggested_selector"] == "down_proj"
        assert "mlp.down" in render_drilldown_markdown(e5_sum)


def test_eval_kernel_tier1_and_tier2_end_to_end(tmp_path: Path) -> None:
    inv = load_inventory(HF_INV, 2)
    sites_path = _build_two_layer_sites(tmp_path)

    base = tiny_llama()
    ckpt = _save_tiny_checkpoint(tmp_path, base)
    cont_dir = tmp_path / "cont"

    # Reference run (NVIDIA label, clean weights)
    m_ref = tiny_llama()
    m_ref.load_state_dict(base.state_dict())
    ref_comps = (Component("attention", "sdpa", "x"),)
    ref_dir = _write_score_run(
        m_ref, tmp_path / "ref", cont_dir, role=RunRole.REFERENCE, vendor=Vendor.NVIDIA,
        device_name="cpu", components=ref_comps, inv=inv,
    )

    # Baseline target run (AMD label, clean weights on CPU)
    m_tgt = tiny_llama()
    m_tgt.load_state_dict(base.state_dict())
    tgt_dir = _write_score_run(
        m_tgt, tmp_path / "tgt", cont_dir, role=RunRole.TARGET, vendor=Vendor.AMD,
        device_name="cpu", components=ref_comps, inv=inv,
    )

    # Live drilldown via run_drilldown (Mode B) with prompts_json filter
    dd_prompts = tmp_path / "drilldown_prompts.json"
    dd_prompts.write_text(json.dumps([{"id": "gsm8k/0"}]))
    dd_sum = run_drilldown(
        out_dir=tmp_path / "dd_live",
        reference_dir=ref_dir,
        target_run_dir=tgt_dir,
        kind="matched",
        model_path=ckpt,
        sites_path=sites_path,
        ref_inventory_path=HF_INV,
        tgt_inventory_path=HF_INV,
        prompts_json=dd_prompts,
        device="cpu",
    )
    assert dd_sum["n_prompts"] == 1
    assert (tmp_path / "dd_live" / "replay.json").is_file()
    assert (tmp_path / "dd_live" / "drilldown_report.md").is_file()

    # Eval-kernel Tier 1 + Tier 2 via CLI
    ek_out = tmp_path / "ek_out"
    rc = cli_main([
        "eval-kernel",
        "--reference", str(ref_dir),
        "--target-run", str(tgt_dir),
        "--model-path", str(ckpt),
        "--sites", str(sites_path),
        "--inventory", str(HF_INV),
        "--override", "crossmismatchbench.override:fp32_linear@down_proj",
        "--tier", "both",
        "--device", "cpu",
        "--boot", "50",
        "--out", str(ek_out),
    ])
    assert rc == 0
    ek_sum = json.loads((ek_out / "eval_kernel_summary.json").read_text())
    assert ek_sum["tier"] == "both"
    assert ek_sum["tier1"]["n_steps"] == 2
    assert ek_sum["tier2"]["override_vs_reference"]["positions"] == 7
    assert (ek_out / "eval_kernel_report.md").is_file()
    assert (ek_out / "tier2_run" / "record.json").is_file()
