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


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_hf_inventory_complete_on_tiny_llama(attn):
    inv = load_inventory(HF_INV, 2)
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
