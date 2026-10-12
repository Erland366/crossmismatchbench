from pathlib import Path

import pytest

from crossmismatchbench.levels import Level, Side, Track, Vendor
from crossmismatchbench.model import ModelSpec
from crossmismatchbench.record import RunRecord, RunRole, read_record, write_record
from crossmismatchbench.stack import Component, MatchedPair, MismatchedStackError, Stack
from crossmismatchbench.swap import Swap, SwapKind, SwapPath
from crossmismatchbench.workload import Capture, InputSet, Mode, Outputs, Workload

SETTINGS = {"dtype": "bf16", "batch_size": "1", "torch": "2.5.1"}


def a100() -> Stack:
    return Stack(Vendor.NVIDIA, "A100-80GB", "gen-a", (Component("gemm", "cuBLAS", "12.4"),), SETTINGS)


def mi210(gemm: Component | None = None) -> Stack:
    gemm = gemm or Component("gemm", "hipBLASLt", "0.10", counterpart_of="cuBLAS")
    return Stack(Vendor.AMD, "MI210", "gen-a", (gemm,), SETTINGS)


def test_matched_pair_accepts_declared_counterpart():
    MatchedPair(a100(), mi210())


def test_matched_pair_rejects_undeclared_counterpart_and_settings_drift():
    with pytest.raises(MismatchedStackError, match="not declared a counterpart"):
        MatchedPair(a100(), mi210(Component("gemm", "rocBLAS", "4.0")))
    drift = Stack(Vendor.AMD, "MI210", "gen-a", mi210().components, {**SETTINGS, "batch_size": "8"})
    with pytest.raises(MismatchedStackError, match="batch_size"):
        MatchedPair(a100(), drift)


def test_matched_pair_rejects_amd_reference():
    with pytest.raises(MismatchedStackError, match="reference must be NVIDIA"):
        MatchedPair(mi210(), a100())


def test_tenstorrent_target_pairs_with_a100_across_generations():
    p150b = Stack(Vendor.TENSTORRENT, "p150b", "blackhole",
                  (Component("gemm", "ttnn.matmul", "HiFi4 fp32_dest", counterpart_of="cuBLAS"),), SETTINGS)
    with pytest.raises(MismatchedStackError, match="generation differs"):
        MatchedPair(a100(), p150b)
    assert MatchedPair(a100(), p150b, cross_generation=True).labels() == ["cross-generation: A100-80GB vs p150b"]


def test_swap_path_target_and_both_sides():
    fp32_router = Swap(
        "fp32-router", SwapKind.PRECISION_PART, Side.TARGET, (Level.L2_OPERATOR,),
        components=(Component("router_precision", "fp32", "-"),),
    )
    batch8 = Swap("batch-8", SwapKind.SERVING, Side.BOTH, (Level.L1_KERNEL,), settings={"batch_size": "8"})
    pairs = list(SwapPath(MatchedPair(a100(), mi210()), (fp32_router, batch8)).pairs())
    assert len(pairs) == 3
    _, last = pairs[-1]
    assert last.reference.settings["batch_size"] == last.target.settings["batch_size"] == "8"
    assert last.target.component("router_precision") is not None
    assert last.reference.component("router_precision") is None


def test_swap_side_rules():
    with pytest.raises(ValueError, match="target-side"):
        Swap("bad", SwapKind.SERVING, Side.TARGET, (), settings={"batch_size": "8"})


def test_model_requires_pinned_revision():
    with pytest.raises(ValueError, match="pin an exact revision"):
        ModelSpec("meta-llama/Llama-3.1-8B", "main")


def test_run_record_is_write_once(tmp_path: Path):
    wl = Workload("gsm8k", Track.INFERENCE, Mode.GENERATE, InputSet("gsm8k", "abc123", "test", 8, "math"), 256)
    rec = RunRecord(
        run_id="r1", role=RunRole.REFERENCE, created_at="2026-10-10T00:00:00Z",
        model=ModelSpec("meta-llama/Llama-3.1-8B", "0e9e39f"), stack=a100(), workload=wl,
        capture=Capture(), swaps=(), environment={"gpu": "A100"},
        outputs=Outputs(tmp_path, None, tmp_path / "topk.npz", None, None, None),
    )
    path = tmp_path / "r1" / "record.json"
    write_record(rec, path)
    loaded = read_record(path)
    assert loaded["stack"]["settings"]["dtype"] == "bf16"
    assert loaded["kind"] == "RunRecord"
    with pytest.raises(FileExistsError):
        write_record(rec, path)
