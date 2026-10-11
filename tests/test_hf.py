from dataclasses import replace
from pathlib import Path

import pytest
import torch

from crossmismatchbench.hf import HFInventoryChecker, capture_steps
from crossmismatchbench.inventory import load_inventory

ROOT = Path(__file__).resolve().parents[1]
HF_INV = ROOT / "inventories" / "llama-3.1-8b" / "hf-mi210.yaml"


def tiny_llama(attn: str = "sdpa"):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, vocab_size=97, max_position_embeddings=512, rope_theta=500000.0,
        rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                      "original_max_position_embeddings": 64},
        attn_implementation=attn,
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg).to(torch.bfloat16).eval()


@pytest.mark.parametrize("inventory", [HF_INV, HF_INV.with_name("hf-a100.yaml")])
@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_hf_inventory_complete_on_tiny_llama(attn, inventory):
    inv = load_inventory(inventory, 2)
    rep = HFInventoryChecker(tiny_llama(attn), torch.randint(0, 97, (1, 7))).check(inv)
    assert rep.complete, (rep.unmapped, rep.unused_entries)


def test_checker_flags_a_missing_entry():
    inv = load_inventory(HF_INV, 2)
    without_act = replace(inv, entries=tuple(e for e in inv.entries if e.impl_op != "model.layers.1.mlp:silu_mul"))
    rep = HFInventoryChecker(tiny_llama(), torch.randint(0, 97, (1, 7))).check(without_act)
    assert not rep.complete
    assert any("model.layers.1.mlp.act_fn:silu" in u for u in rep.unmapped)


def test_capture_matches_model_output():
    model = tiny_llama()
    inv = load_inventory(HF_INV, 2)
    ids = torch.randint(0, 97, (1, 7))
    with torch.no_grad(), capture_steps(model, inv) as got:
        logits = model(input_ids=ids, use_cache=False).logits
    assert len(got) == 2 + 14 * 2 + 2
    assert torch.equal(got["lm_head"], logits)
    assert got["L0.attn.rope"].shape == (1, 4 + 2, 7, 16)
    assert got["L1.attn.sdpa"].shape == (1, 7, 64)
    # the residual stream is consistent: attn_residual = layer input + o_proj output
    assert torch.equal(got["L1.attn_residual"], got["L0.mlp_residual"] + got["L1.attn.o"])


def _replay_case(model, ref_caps, ids, sites, inv):
    from crossmismatchbench.hf import replay_local

    with torch.no_grad(), capture_steps(model, inv) as got:
        model(input_ids=ids, use_cache=False)
        local = replay_local(model, inv, sites, ref_caps, got, list(sites.ids()))
    return got, local


def test_replay_reproduces_the_forward_exactly(tmp_path):
    """Same model, same device: local and accumulated outputs equal the reference bit for bit."""
    from test_contract import small_site_list

    sites, inv = small_site_list(tmp_path), load_inventory(HF_INV, 2)
    model, ids = tiny_llama(), torch.randint(0, 97, (1, 7))
    with torch.no_grad(), capture_steps(model, inv) as ref_caps:
        model(input_ids=ids, use_cache=False)
    got, local = _replay_case(model, dict(ref_caps), ids, sites, inv)
    for s in sites.ids():
        assert torch.equal(got[s], ref_caps[s]), s
        assert torch.equal(local[s], ref_caps[s]), s


def test_replay_localizes_a_perturbed_weight(tmp_path):
    """Changing one weight row makes local mismatch appear at that step only, while
    accumulated mismatch spreads downstream. (A one-ulp change on a single weight can
    be absorbed by rounding at the next step, so the row is shifted by 0.5.)"""
    from test_contract import small_site_list

    sites, inv = small_site_list(tmp_path), load_inventory(HF_INV, 2)
    model, ids = tiny_llama(), torch.randint(0, 97, (1, 7))
    with torch.no_grad(), capture_steps(model, inv) as ref_caps:
        model(input_ids=ids, use_cache=False)
    ref_caps = dict(ref_caps)
    w = model.model.layers[1].self_attn.k_proj.weight
    with torch.no_grad():
        w[0] += 0.5
    got, local = _replay_case(model, ref_caps, ids, sites, inv)
    local_diff = {s for s in sites.ids() if not torch.equal(local[s], ref_caps[s])}
    acc_diff = {s for s in sites.ids() if not torch.equal(got[s], ref_caps[s])}
    assert local_diff == {"L1.attn.k"}
    assert {"L1.attn.k", "L1.attn.rope", "lm_head"} <= acc_diff
    assert "L1.attn.q" not in acc_diff and "L0.mlp_residual" not in acc_diff


def tiny_olmoe(experts: str = "eager"):
    from transformers import OlmoeConfig, OlmoeForCausalLM

    cfg = OlmoeConfig(hidden_size=64, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=4, vocab_size=97, num_experts=8, num_experts_per_tok=2,
                      max_position_embeddings=128, attn_implementation="eager", experts_implementation=experts,
                      eos_token_id=96, pad_token_id=1)
    torch.manual_seed(0)
    return OlmoeForCausalLM(cfg).to(torch.bfloat16).eval()


OLMOE_INV = ROOT / "inventories" / "olmoe-1b-7b" / "hf-mi210.yaml"
OLMOE_SITES = ROOT / "sites" / "olmoe-1b-7b.yaml"


@pytest.mark.parametrize("experts", ["eager", "batched_mm", "grouped_mm"])
def test_olmoe_inventory_complete_and_replay_exact(tmp_path, experts):
    import yaml

    from crossmismatchbench.hf import replay_local
    from crossmismatchbench.sites import load_site_list

    raw = yaml.safe_load(OLMOE_SITES.read_text())
    raw["n_layers"] = 2
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(raw))
    sites, inv = load_site_list(tmp_path / "s.yaml"), load_inventory(OLMOE_INV, 2)
    model, ids = tiny_olmoe(experts), torch.randint(0, 97, (1, 7))
    rep = HFInventoryChecker(model, ids).check(inv)
    assert rep.complete, (rep.unmapped, rep.unused_entries)
    with torch.no_grad(), capture_steps(model, inv) as ref_caps:
        logits = model(input_ids=ids, use_cache=False).logits
    ref_caps = dict(ref_caps)
    assert torch.equal(ref_caps["lm_head"], logits)
    assert ref_caps["L1.moe.route_experts"].shape == (7, 2)
    _, local = _replay_case(model, ref_caps, ids, sites, inv)
    for s in sites.ids():
        assert torch.equal(local[s], ref_caps[s]), s


def test_qwen2_inventory_complete_and_replay_exact(tmp_path):
    import yaml
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from crossmismatchbench.sites import load_site_list

    raw = yaml.safe_load((ROOT / "sites" / "qwen2.5-7b.yaml").read_text())
    raw["n_layers"] = 2
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(raw))
    sites = load_site_list(tmp_path / "s.yaml")
    inv = load_inventory(ROOT / "inventories" / "qwen2.5-7b" / "hf-mi210.yaml", 2)
    cfg = Qwen2Config(hidden_size=56, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=97, max_position_embeddings=128, rope_theta=1e6,
                      attn_implementation="sdpa", use_sliding_window=False)
    torch.manual_seed(0)
    model, ids = Qwen2ForCausalLM(cfg).to(torch.bfloat16).eval(), torch.randint(0, 97, (1, 7))
    rep = HFInventoryChecker(model, ids).check(inv)
    assert rep.complete, (rep.unmapped, rep.unused_entries)
    with torch.no_grad(), capture_steps(model, inv) as ref_caps:
        model(input_ids=ids, use_cache=False)
    _, local = _replay_case(model, dict(ref_caps), ids, sites, inv)
    for s in sites.ids():
        assert torch.equal(local[s], ref_caps[s]), s


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_profile_kernels_attributes_every_entry():
    from crossmismatchbench.hf import profile_kernels

    inv = load_inventory(HF_INV, 2)
    model = tiny_llama("eager").to("cuda:0")
    kernels = profile_kernels(model, inv, torch.randint(0, 97, (1, 7), device="cuda:0"))
    assert {e.impl_op for e in inv.entries} <= set(kernels)


@pytest.mark.parametrize("make", ["llama-eager", "llama-sdpa", "olmoe"])
def test_attention_wrapper_never_changes_outputs(make):
    """Regression: registering the wrapper under a new backend name made transformers
    drop the causal mask for eager attention."""
    from crossmismatchbench.hf import install_attention_wrapper

    model = {"llama-eager": lambda: tiny_llama("eager"), "llama-sdpa": lambda: tiny_llama("sdpa"),
             "olmoe": tiny_olmoe}[make]()
    ids = torch.randint(0, 97, (1, 9))
    with torch.no_grad():
        plain = model(input_ids=ids, use_cache=False).logits
        install_attention_wrapper(model)
        wrapped = model(input_ids=ids, use_cache=False).logits
        inv = load_inventory(OLMOE_INV if make == "olmoe" else HF_INV, 2)
        with capture_steps(model, inv):
            captured = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(plain, wrapped) and torch.equal(plain, captured)


@pytest.mark.parametrize("make", ["llama-eager", "llama-sdpa", "olmoe"])
def test_tier1_agrees_with_full_model_replay(tmp_path, make):
    """ADR 0005: the operator harness gives the same local outputs as the full-model replay."""
    import yaml

    from crossmismatchbench.sites import EXTERNAL_INPUTS, load_site_list
    from crossmismatchbench.tier1 import Tier1Harness

    sites_file, inv_file, model = {
        "llama-eager": (ROOT / "sites" / "llama-3.1-8b.yaml", HF_INV, tiny_llama("eager")),
        "llama-sdpa": (ROOT / "sites" / "llama-3.1-8b.yaml", HF_INV, tiny_llama("sdpa")),
        "olmoe": (OLMOE_SITES, OLMOE_INV, tiny_olmoe()),
    }[make]
    raw = yaml.safe_load(sites_file.read_text())
    raw["n_layers"] = 2
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(raw))
    sites, inv = load_site_list(tmp_path / "s.yaml"), load_inventory(inv_file, 2)
    ids = torch.randint(0, 97, (1, 7))
    with torch.no_grad(), capture_steps(model, inv) as ref_caps:
        model(input_ids=ids, use_cache=False)
    ref_caps = dict(ref_caps)
    steps = [s.id for s in sites.steps if not set(s.inputs) & EXTERNAL_INPUTS]
    with torch.no_grad():
        local = Tier1Harness(model, inv, sites, "cpu").replay(steps, ref_caps)
    for s in steps:
        assert torch.equal(local[s], ref_caps[s]), s
