import pytest
import torch
from torch import nn

from crossmismatchbench.fp8 import FP8, FP8_MAX, EmulatedFP8Linear, NativeFP8Linear, quantize_per_token, swap_linears


def test_per_token_quantization_maps_amax_to_448():
    x = torch.randn(5, 64, dtype=torch.bfloat16)
    q, s = quantize_per_token(x)
    assert q.dtype == FP8 and s.shape == (5, 1)
    assert torch.allclose(q.float().abs().amax(-1), torch.full((5,), FP8_MAX))
    rel = ((q.float() * s - x.float()).abs() / x.float().abs().clamp(min=1e-3)).median()
    assert rel < 2 ** -4  # E4M3 keeps 3 mantissa bits


def test_emulated_gemm_is_exact_when_sums_are_representable():
    # integer FP8 values with small K: every product and partial sum is exact in FP32,
    # so the emulated result must equal the float64 result times the scales exactly
    torch.manual_seed(0)
    w_int = torch.randint(-8, 9, (6, 16)).float()
    lin = EmulatedFP8Linear(w_int.to(FP8), torch.ones(6, 1), None, torch.float32)
    x = torch.randint(-8, 9, (3, 16)).float()
    x[:, 0] = 448.0  # amax 448 makes the activation scale exactly 1
    y = lin(x)
    assert torch.equal(y.double(), x.double() @ w_int.double().t())


def test_scales_are_applied_after_the_gemm():
    lin = nn.Linear(32, 8, bias=False)
    em = EmulatedFP8Linear.from_linear(lin)
    x = torch.randn(4, 32)
    q, sx = quantize_per_token(x)
    expected = (q.double() @ em.weight_fp8.double().t()) * sx.double() * em.weight_scale.double().t()
    assert torch.allclose(em(x).double(), expected, rtol=1e-6, atol=1e-7)


def test_swap_linears_on_a_tiny_model_is_deterministic():
    from test_hf import tiny_llama

    model = tiny_llama()
    swapped = swap_linears(model, "emulated")
    assert len(swapped) == 2 * 7 and not any(n.endswith("lm_head") for n in swapped)
    ids = torch.randint(0, 97, (1, 9))
    with torch.no_grad():
        a, b = model(input_ids=ids).logits, model(input_ids=ids).logits
    assert torch.isfinite(a).all() and torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_native_fp8_raises_clearly_without_fp8_matrix_instructions():
    if "MI210" not in torch.cuda.get_device_name(0) and "A100" not in torch.cuda.get_device_name(0):
        pytest.skip("only meaningful on GPUs without FP8 matrix instructions")
    lin = NativeFP8Linear.from_linear(nn.Linear(32, 16, bias=False).cuda())
    with pytest.raises(RuntimeError, match="use EmulatedFP8Linear"):
        lin(torch.randn(4, 32, device="cuda"))


def test_inventory_stays_complete_after_the_fp8_swap():
    from crossmismatchbench.hf import HFInventoryChecker
    from crossmismatchbench.inventory import load_inventory
    from test_hf import HF_INV, tiny_llama

    model = tiny_llama()
    swap_linears(model, "emulated")
    rep = HFInventoryChecker(model, torch.randint(0, 97, (1, 7))).check(load_inventory(HF_INV, 2))
    assert rep.complete, (rep.unmapped, rep.unused_entries)
