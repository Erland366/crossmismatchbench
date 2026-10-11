import json

import pytest

from crossmismatchbench.executor import PromptInput, environment
from crossmismatchbench.levels import Track, Vendor
from crossmismatchbench.model import ModelSpec
from crossmismatchbench.pack import build_pack, verify_pack
from crossmismatchbench.record import RunRecord, RunRole, write_record
from crossmismatchbench.stack import Component, Stack
from crossmismatchbench.workload import Capture, InputSet, Mode, Workload

from test_contract import SITES
from test_executor import SETTINGS, executor
from test_hf import HF_INV


def _run(tmp_path, vendor):
    wl = Workload("g", Track.INFERENCE, Mode.GENERATE, InputSet("synthetic", "none", "test", 1, "test"),
                  max_new_tokens=4, top_k_saved=5)
    out = executor().run(wl, [PromptInput("p/1", (1, 2, 3))], Capture(probe_prompts=1, logit_prompts=1), tmp_path / "run")
    stack = Stack(vendor, "A100" if vendor is Vendor.NVIDIA else "MI210", "gen-a",
                  (Component("model_impl", "hf", "5.13.0"), Component("attention", "sdpa", "x")), SETTINGS)
    rec = RunRecord("run", RunRole.REFERENCE, "t", ModelSpec("tiny/llama", "abc123"), stack, wl, Capture(probe_prompts=1, logit_prompts=1),
                    (), environment(), out)
    write_record(rec, out.run_dir / "record.json")
    return out.run_dir


def test_pack_roundtrip_and_tamper_detection(tmp_path):
    run = _run(tmp_path, Vendor.NVIDIA)
    pack = build_pack(run, tmp_path / "pack", SITES, HF_INV, "tiny-pack")
    assert {"top_k", "tokens", "probe_logits", "record", "site_list", "inventory"} <= set(pack.files)
    verify_pack(tmp_path / "pack")
    (tmp_path / "pack" / "tokens.json").write_text(json.dumps({"p/1": [0]}))
    with pytest.raises(ValueError, match="hash differs"):
        verify_pack(tmp_path / "pack")


def test_pack_refuses_non_nvidia_runs(tmp_path):
    with pytest.raises(ValueError, match="NVIDIA reference run"):
        build_pack(_run(tmp_path, Vendor.AMD), tmp_path / "pack", SITES, HF_INV, "x")
