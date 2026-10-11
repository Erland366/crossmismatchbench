from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from crossmismatchbench.adapter import ValueChangedError, check_value_preserving
from crossmismatchbench.inventory import (
    EntryKind,
    InventoryEntry,
    OperatorInventory,
    compared_sites,
    load_inventory,
)
from crossmismatchbench.levels import Vendor
from crossmismatchbench.sites import load_site_list
from crossmismatchbench.stack import CalibrationPair, Component, MatchedPair, MismatchedStackError, Stack

ROOT = Path(__file__).resolve().parents[1]
SITES = ROOT / "sites" / "llama-3.1-8b.yaml"
HF_INV = ROOT / "inventories" / "llama-3.1-8b" / "hf-mi210.yaml"


def small_site_list(tmp_path: Path, n_layers: int = 2):
    raw = yaml.safe_load(SITES.read_text())
    raw["n_layers"] = n_layers
    p = tmp_path / "sites.yaml"
    p.write_text(yaml.safe_dump(raw))
    return load_site_list(p)


def test_llama_site_list_shape():
    sites = load_site_list(SITES)
    assert len(sites.steps) == 2 + 14 * 32 + 2
    assert sites.step("L0.attn_norm").inputs == ("embed",)
    assert sites.step("L5.attn_norm").inputs == ("L4.mlp_residual",)
    assert sites.step("final_norm").inputs == ("L31.mlp_residual",)
    assert "L3.attn.rope" in sites.consumers()["rope_table"]


def test_hf_inventory_fits_site_list():
    sites = load_site_list(SITES)
    inv = load_inventory(HF_INV, sites.n_layers)
    inv.validate_against(sites)
    assert inv.exposed(sites) == frozenset(sites.ids())


def test_inventory_rejects_gaps_and_double_coverage(tmp_path):
    sites = small_site_list(tmp_path)
    inv = load_inventory(HF_INV, 2)
    gap = replace(inv, entries=tuple(e for e in inv.entries if e.covers != ("L1.mlp.act",)))
    with pytest.raises(ValueError, match="not covered"):
        gap.validate_against(sites)
    dup = replace(inv, entries=inv.entries + (InventoryEntry("extra", ("L0.attn.q",), True),))
    with pytest.raises(ValueError, match="covered by both"):
        dup.validate_against(sites)


def tenstorrent_like(sites, n_layers: int) -> OperatorInventory:
    """A made-up inventory shaped like tt_transformers: fused QKV, fused gate/up,
    rotary fused into attention, and a BFP8 KV-cache write."""
    entries = [
        InventoryEntry("embedding", ("embed",), True),
        InventoryEntry("rot_mats", ("rope_table",), True),
    ]
    for i in range(n_layers):
        L = f"L{i}"
        entries += [
            InventoryEntry(f"{L}.rmsnorm_attn", (f"{L}.attn_norm",), True),
            InventoryEntry(f"{L}.wqkv", (f"{L}.attn.q", f"{L}.attn.k", f"{L}.attn.v"), True),
            InventoryEntry(f"{L}.rope_sdpa", (f"{L}.attn.rope", f"{L}.attn.sdpa"), True),
            InventoryEntry(f"{L}.kv_cache_bfp8", (f"{L}.attn.sdpa",), True, kind=EntryKind.INTRODUCED),
            InventoryEntry(f"{L}.wo", (f"{L}.attn.o",), True),
            InventoryEntry(f"{L}.add_attn", (f"{L}.attn_residual",), True),
            InventoryEntry(f"{L}.rmsnorm_mlp", (f"{L}.mlp_norm",), True),
            InventoryEntry(f"{L}.w1_w3", (f"{L}.mlp.gate", f"{L}.mlp.up"), True),
            InventoryEntry(f"{L}.silu_mul", (f"{L}.mlp.act",), False),
            InventoryEntry(f"{L}.w2", (f"{L}.mlp.down",), True),
            InventoryEntry(f"{L}.add_mlp", (f"{L}.mlp_residual",), True),
        ]
    entries += [InventoryEntry("rmsnorm_final", ("final_norm",), True), InventoryEntry("lm_head", ("lm_head",), True)]
    return OperatorInventory(sites.model, "tt-like", "p150b", tuple(entries))


def test_compared_sites_hf_vs_hf_is_every_step(tmp_path):
    sites = small_site_list(tmp_path)
    inv = load_inventory(HF_INV, 2)
    cs = compared_sites(sites, inv, inv)
    assert [c.steps for c in cs] == [(s,) for s in sites.ids()]


def test_compared_sites_hf_vs_tenstorrent_like(tmp_path):
    sites = small_site_list(tmp_path)
    cs = {c.id: c for c in compared_sites(sites, load_inventory(HF_INV, 2), tenstorrent_like(sites, 2))}
    # a fused QKV still returns q, k and v, so each is compared on its own
    assert {"L0.attn.q", "L0.attn.k", "L0.attn.v"} <= set(cs)
    rope_sdpa = cs["L0.attn.rope..L0.attn.sdpa"]
    assert rope_sdpa.outputs == ("L0.attn.sdpa",)
    assert rope_sdpa.introduced == ("tt-like:L0.kv_cache_bfp8",)
    assert {"L0.mlp.gate", "L0.mlp.up"} <= set(cs)
    # silu_mul is not capturable on the target, so it merges into the down projection
    down = cs["L0.mlp.act..L0.mlp.down"]
    assert down.steps == ("L0.mlp.act", "L0.mlp.down")
    assert down.outputs == ("L0.mlp.down",)
    assert "L0.attn.o" in cs and "lm_head" in cs


def test_value_preserving_check():
    x = torch.randn(4, 6, dtype=torch.bfloat16)
    check_value_preserving(x, x.t().contiguous(), "permute")
    check_value_preserving(x, x[:3, :5], "unpad")
    with pytest.raises(ValueChangedError):
        check_value_preserving(x, x.float(), "cast")
    one_ulp = (x.view(torch.int16) + 1).view(torch.bfloat16)
    with pytest.raises(ValueChangedError):
        check_value_preserving(x, one_ulp, "one ulp")
    with pytest.raises(ValueChangedError):
        check_value_preserving(x[:1, :1], x[:1, :1].repeat(2, 1), "duplicated")


def _stack(vendor, device, gen):
    return Stack(vendor, device, gen, (Component("gemm", "cuBLAS" if vendor is Vendor.NVIDIA else "hipBLASLt",
                                                 "1", None if vendor is Vendor.NVIDIA else "cuBLAS"),), {"dtype": "bf16"})


def test_cross_generation_must_be_declared():
    h200, mi210 = _stack(Vendor.NVIDIA, "H200", "gen-b"), _stack(Vendor.AMD, "MI210", "gen-a")
    with pytest.raises(MismatchedStackError, match="cross_generation"):
        MatchedPair(h200, mi210)
    pair = MatchedPair(h200, mi210, cross_generation=True)
    assert pair.labels() == ["cross-generation: H200 vs MI210"]


def test_calibration_pair_is_same_vendor_only():
    h200 = _stack(Vendor.NVIDIA, "H200", "gen-b")
    CalibrationPair(h200, h200, purpose="FP8 tensor-core path, ADR 0009")
    with pytest.raises(MismatchedStackError):
        CalibrationPair(h200, _stack(Vendor.AMD, "MI210", "gen-a"), purpose="x")
    with pytest.raises(MismatchedStackError, match="use CalibrationPair"):
        MatchedPair(h200, h200)


def test_hidden_shared_step_is_rejected_not_merged_across_layers(tmp_path):
    sites = small_site_list(tmp_path)
    inv = load_inventory(HF_INV, 2)
    hidden = replace(inv, entries=tuple(replace(e, capturable=False) if e.covers == ("rope_table",) else e
                                        for e in inv.entries))
    with pytest.raises(ValueError, match="spanning"):
        compared_sites(sites, inv, hidden)


def test_hidden_step_inside_a_layer_merges_with_its_consumer(tmp_path):
    """A group may skip over steps exposed in between (v hidden until attention)."""
    sites = small_site_list(tmp_path)
    inv = load_inventory(HF_INV, 2)
    hidden_v = replace(inv, entries=tuple(replace(e, capturable=False) if e.covers == ("L0.attn.v",) else e
                                          for e in inv.entries))
    cs = {c.id: c for c in compared_sites(sites, inv, hidden_v)}
    assert cs["L0.attn.v..L0.attn.sdpa"].outputs == ("L0.attn.sdpa",)


def test_e5_pair_compares_every_llama_step():
    # E5 pilot failure condition: compared sites must cover all 452 steps, one site per step.
    sites = load_site_list(ROOT / "sites" / "llama-3.1-8b.yaml")
    a100 = load_inventory(HF_INV.with_name("hf-a100.yaml"), sites.n_layers)
    mi210 = load_inventory(HF_INV, sites.n_layers)
    got = compared_sites(sites, a100, mi210)
    assert len(got) == len(sites.steps) == 452
