import json

import pytest
import torch

from crossmismatchbench.executor import HFExecutor, PromptInput, environment
from crossmismatchbench.levels import Level, Side, Track, Vendor
from crossmismatchbench.model import ModelSpec
from crossmismatchbench.record import RunRecord, RunRole, read_record, write_record
from crossmismatchbench.stack import Component, Stack
from crossmismatchbench.swap import Swap, SwapKind
from crossmismatchbench.swappath import apply_target_swap, reference_prompts, run_swap_path
from crossmismatchbench.workload import Capture, InputSet, Mode, Workload

from test_executor import ATTN, SETTINGS
from test_hf import tiny_llama

INPUTS = InputSet("synthetic", "none", "test", 2, "test")
PROMPTS = [PromptInput("a/1", (1, 5, 9, 2)), PromptInput("b/2", (4, 4))]


def _model():
    m = tiny_llama()
    m.generation_config.eos_token_id = 96
    return m


@pytest.fixture
def reference_run(tmp_path):
    stack = Stack(Vendor.AMD, "cpu", "gen-a", (Component("gemm", "hipBLASLt", "x"),) + ATTN, SETTINGS)
    gen = Workload("g", Track.INFERENCE, Mode.GENERATE, INPUTS, max_new_tokens=4, top_k_saved=5)
    g_out = HFExecutor(_model(), SETTINGS, None, ATTN).run(gen, PROMPTS, Capture(), tmp_path / "gen")
    conts = json.loads(g_out.tokens.read_text())
    score = Workload("s", Track.TRAINING, Mode.SCORE, INPUTS, top_k_saved=5)
    sp = [PromptInput(p.id, p.input_ids, tuple(conts[p.id])) for p in PROMPTS]
    s_out = HFExecutor(_model(), SETTINGS, None, ATTN).run(score, sp, Capture(probe_prompts=1, logit_prompts=1), tmp_path / "ref")
    env = environment()
    env["continuations_from"] = str(tmp_path / "gen")
    write_record(RunRecord("ref", RunRole.REFERENCE, "t", ModelSpec("tiny/llama", "abc"), stack, score,
                           Capture(probe_prompts=1, logit_prompts=1), (), env, s_out), tmp_path / "ref" / "record.json")
    return tmp_path / "ref", stack, sp


def test_reference_prompts_recover_prompt_and_continuation(reference_run):
    ref, _, sp = reference_run
    assert reference_prompts(ref) == sp


def test_swap_path_runs_every_step_on_the_reference_tokens(reference_run, tmp_path):
    ref, stack, _ = reference_run
    swap = Swap("rocblas", SwapKind.LIBRARY, Side.TARGET, (Level.L1_KERNEL,),
                components=(Component("gemm", "rocBLAS", "x"),))
    try:
        runs = run_swap_path(ref, stack, [swap], lambda st: _model(), None, Capture(probe_prompts=1, logit_prompts=1), tmp_path / "path")
    finally:
        if torch.version.hip:
            torch.backends.cuda.preferred_blas_library("cublaslt")
    assert [r.name for r in runs] == ["step00", "step01"]
    last = read_record(runs[1] / "record.json")
    assert [c["name"] for c in last["stack"]["components"]] == ["rocBLAS", "sdpa"]
    assert last["swaps"][0]["name"] == "rocblas"
    ri = json.loads((ref / "inputs.json").read_text())
    assert json.loads((runs[1] / "inputs.json").read_text()) == ri


def test_both_side_swaps_are_refused():
    stack = Stack(Vendor.AMD, "cpu", "gen-a", (), SETTINGS)
    with pytest.raises(ValueError, match="new reference run"):
        apply_target_swap(stack, Swap("b8", SwapKind.SERVING, Side.BOTH, (Level.L1_KERNEL,), settings={"batch_size": "8"}))
