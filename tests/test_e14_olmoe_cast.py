"""The OLMoE executor must equal transformers bit for bit with all sites at BF16 and with all sites at FP32 on BF16-stored weights."""
import importlib.util, pathlib, sys, torch
from transformers import OlmoeConfig, OlmoeForCausalLM
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / 'scripts/e14'))
import olmoe_cast as oc
IDS = torch.tensor([[3, 14, 15, 9, 26, 5, 35, 8, 9, 79, 32]])


def tiny():
    torch.manual_seed(0)
    cfg = OlmoeConfig(vocab_size=97, hidden_size=48, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
                      num_experts=6, num_experts_per_tok=2, tie_word_embeddings=False, max_position_embeddings=64, attn_implementation='eager')
    return OlmoeForCausalLM(cfg).eval()


def run(m):
    with torch.no_grad(): return m(input_ids=IDS, use_cache=False).logits


def test_all_bf16():
    ref = run(tiny().to(torch.bfloat16)); c = oc.OlmoeCast(tiny().to(torch.bfloat16)); out = run(c.model)
    assert out.dtype == torch.bfloat16 and torch.equal(out, ref)


def test_all_fp32():
    ref = run(tiny().to(torch.bfloat16).float()); c = oc.OlmoeCast(tiny().to(torch.bfloat16)).set_plan(oc.Plan(oc.S)); out = run(c.model)
    assert out.dtype == torch.float32 and torch.equal(out, ref)


def test_plans_do_not_leave_state():
    c = oc.OlmoeCast(tiny().to(torch.bfloat16)); ref = run(c.model)
    for base in (oc.B, oc.S):
        for op in oc.LAYER_OPS:
            c.set_plan(oc.Plan(base, {(0, op)})); assert torch.isfinite(run(c.model).float()).all(), op
    c.set_plan(oc.Plan()); assert torch.equal(run(c.model), ref)
