import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from crossmismatchbench.executor import HFExecutor, PromptInput
from crossmismatchbench.inventory import load_inventory
from crossmismatchbench.levels import Track
from crossmismatchbench.metrics import logit_case_stats
from crossmismatchbench.stack import Component
from crossmismatchbench.workload import Capture, InputSet, Mode, Workload

from test_hf import HF_INV, tiny_llama

SETTINGS = {"dtype": "bf16", "batch_size": "1", "kv_cache": "false"}
ATTN = (Component("attention", "sdpa", "x"),)
INPUTS = InputSet("synthetic", "none", "test", 2, "test")
PROMPTS = [PromptInput("a/1", (1, 5, 9, 2), (7, 7, 3)), PromptInput("b/2", (4, 4), (8, 1, 2, 6))]


def executor(device="cpu", attention="sdpa", **over):
    model = tiny_llama().to(device)
    model.generation_config.eos_token_id = 96
    return HFExecutor(model, {**SETTINGS, **over}, load_inventory(HF_INV, 2), (Component("attention", attention, "x"),))


def test_settings_are_required():
    with pytest.raises(ValueError, match="never defaults"):
        HFExecutor(tiny_llama(), {"dtype": "bf16"})
    with pytest.raises(ValueError, match="model attention"):
        executor(attention="eager")
    with pytest.raises(ValueError, match="lacks an 'attention' component"):
        HFExecutor(tiny_llama(), SETTINGS)


def test_score_mode_writes_topk_probe_and_captures(tmp_path):
    wl = Workload("t", Track.TRAINING, Mode.SCORE, INPUTS, top_k_saved=5)
    out = executor().run(wl, PROMPTS, Capture(probe_prompts=1, logit_prompts=1, steps=None), tmp_path / "run")
    top = load_file(str(out.top_k))
    assert top["a__1/indices"].shape == (3, 5) and top["b__2/indices"].shape == (4, 5)
    probe = load_file(str(out.probe_logits))
    assert list(probe) == ["a__1"] and probe["a__1"].shape == (3, 97)
    caps = load_file(str(out.captures / "a__1.safetensors"))
    assert len(caps) == 32
    # the logits row that predicts continuation token j comes from position len(input)-1+j
    assert torch.equal(caps["lm_head"][0, 3:6], probe["a__1"])


def test_generate_modes_agree_with_and_without_cache(tmp_path):
    wl = Workload("g", Track.INFERENCE, Mode.GENERATE, INPUTS, max_new_tokens=6, top_k_saved=5)
    a = executor(kv_cache="false").run(wl, PROMPTS, Capture(probe_prompts=2, logit_prompts=2), tmp_path / "nocache")
    toks = json.loads(a.tokens.read_text())
    assert all(1 <= len(v) <= 6 for v in toks.values())
    b = executor(kv_cache="true").run(wl, PROMPTS, Capture(probe_prompts=2, logit_prompts=2), tmp_path / "cache")
    assert json.loads(b.tokens.read_text()) == toks


def test_generate_keeps_only_the_last_logits_row(monkeypatch):
    # A view of res.logits[0, -1] keeps the whole [1, L, vocab] tensor of every step alive: without a KV
    # cache that grows with the sum of sequence lengths and ran a 1,024-token MATH run out of memory.
    seen = []
    real_stack = torch.stack

    def spy(tensors, *a, **k):
        seen.extend(tensors)
        return real_stack(tensors, *a, **k)

    monkeypatch.setattr(torch, "stack", spy)
    executor()._generate(PROMPTS[0], 4)
    assert seen and all(t.untyped_storage().nbytes() == t.numel() * t.element_size() for t in seen)


def test_self_repeat_is_bit_identical(tmp_path):
    wl = Workload("t", Track.TRAINING, Mode.SCORE, INPUTS, top_k_saved=5)
    ex = executor()
    r1 = load_file(str(ex.run(wl, PROMPTS, Capture(probe_prompts=2, logit_prompts=2), tmp_path / "r1").probe_logits))
    r2 = load_file(str(ex.run(wl, PROMPTS, Capture(probe_prompts=2, logit_prompts=2), tmp_path / "r2").probe_logits))
    for key in r1:
        s = logit_case_stats(r1[key], r2[key])
        assert s["equal_bits"] == r1[key].numel()


def test_refuses_to_overwrite_a_run(tmp_path):
    wl = Workload("t", Track.TRAINING, Mode.SCORE, INPUTS, top_k_saved=5)
    ex = executor()
    ex.run(wl, PROMPTS, Capture(), tmp_path / "r")
    with pytest.raises(FileExistsError):
        ex.run(wl, PROMPTS, Capture(), tmp_path / "r")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_score_mode_on_gpu(tmp_path):
    wl = Workload("t", Track.TRAINING, Mode.SCORE, INPUTS, top_k_saved=5)
    out = executor("cuda:0").run(wl, PROMPTS, Capture(probe_prompts=1, logit_prompts=1, steps=("L1.attn.sdpa",)), tmp_path / "gpu")
    caps = load_file(str(out.captures / "a__1.safetensors"))
    assert list(caps) == ["L1.attn.sdpa"]


def test_components_are_realized_or_rejected():
    import transformers

    from crossmismatchbench.executor import realize_components
    from crossmismatchbench.fp8 import EmulatedFP8Linear
    from crossmismatchbench.stack import Component

    model = tiny_llama()
    with pytest.raises(ValueError, match="cannot realize"):
        realize_components(model, [Component("attention_kernel", "flash", "2")])
    with pytest.raises(ValueError, match="transformers"):
        realize_components(model, [Component("model_impl", "hf", "0.0.1")])
    with pytest.raises(ValueError, match="go together"):
        realize_components(model, [Component("fp8_linear", "emulated", "1")])
    with pytest.raises(ValueError, match="go together"):
        realize_components(model, [], {"format": "fp8_w8a8"})
    realize_components(model, [Component("model_impl", "hf", transformers.__version__),
                               Component("fp8_linear", "emulated", "1")], {"format": "fp8_w8a8"})
    assert isinstance(model.model.layers[0].self_attn.q_proj, EmulatedFP8Linear)


def test_unknown_settings_and_moe_fp8_are_rejected():
    from crossmismatchbench.executor import check_settings, realize_components
    from crossmismatchbench.stack import Component
    from test_hf import tiny_olmoe

    with pytest.raises(ValueError, match="no effect"):
        check_settings({**SETTINGS, "kv_cache_dtype": "fp8"})
    with pytest.raises(ValueError, match="MoE"):
        realize_components(tiny_olmoe(), [Component("fp8_linear", "emulated", "1")], {"format": "fp8_w8a8"})


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="needs a ROCm GPU")
def test_gemm_library_selection_on_rocm():
    from crossmismatchbench.executor import realize_components
    from crossmismatchbench.stack import Component

    model = tiny_llama()
    try:
        realize_components(model, [Component("gemm", "rocBLAS", "x")])
        assert str(torch.backends.cuda.preferred_blas_library()).endswith("Cublas")
        with pytest.raises(ValueError, match="cannot be selected"):
            realize_components(model, [Component("gemm", "cuBLAS", "x")])
    finally:
        torch.backends.cuda.preferred_blas_library("cublaslt")


def test_experts_component_is_required_for_moe_and_refused_for_dense():
    from crossmismatchbench.executor import load_kwargs
    from test_hf import tiny_olmoe

    with pytest.raises(ValueError, match="lacks an 'experts'"):
        load_kwargs(tiny_olmoe().config, ATTN)
    assert load_kwargs(tiny_olmoe().config, ATTN + (Component("experts", "grouped_mm", "x"),))[
        "experts_implementation"] == "grouped_mm"
    with pytest.raises(ValueError, match="no effect on a dense"):
        load_kwargs(tiny_llama().config, ATTN + (Component("experts", "eager", "x"),))


def test_planted_fault_moves_every_element_one_ulp_and_only_once():
    from crossmismatchbench.executor import realize_components
    from crossmismatchbench.stack import Component
    from test_hf import tiny_llama

    model = tiny_llama("eager")
    name = "model.layers.1.mlp.down_proj.weight"
    before = dict(model.named_parameters())[name].detach().clone()
    fault = Component("fault", f"ulp_away@{name}", "1")
    realize_components(model, [fault])
    after = dict(model.named_parameters())[name].detach()
    assert ((after.view(torch.int16) - before.view(torch.int16)) == 1).all()
    assert (after.abs() > before.abs()).all() and (torch.sign(after) == torch.sign(before)).all()
    with pytest.raises(ValueError, match="already"):
        realize_components(model, [fault])
    with pytest.raises(ValueError, match="no parameter"):
        realize_components(model, [Component("fault", "ulp_away@nope", "1")])
