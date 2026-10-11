"""End-to-end tests of the command-line scripts on a tiny saved model, on CPU.
Marked slow (each script is a fresh process): run with `pytest -m slow`."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from test_hf import HF_INV, tiny_llama

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
pytestmark = pytest.mark.slow


def run(*args):
    res = subprocess.run([PY, *map(str, args)], capture_output=True, text=True, cwd=ROOT)
    if res.returncode != 0:
        raise AssertionError(f"{args[0]} failed:\n{res.stdout[-2000:]}\n{res.stderr[-4000:]}")
    return res.stdout


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("e2e")
    model = tiny_llama("eager")
    model.generation_config.eos_token_id = 96
    model.save_pretrained(d / "model")
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({f"w{i}": i for i in range(97)} | {"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok).save_pretrained(d / "model")
    (d / "prompts.json").write_text(json.dumps([{"id": "p/1", "input_ids": [3, 4, 5]},
                                                {"id": "p/2", "input_ids": [7, 8]}]))
    raw = yaml.safe_load((ROOT / "sites" / "llama-3.1-8b.yaml").read_text())
    raw["n_layers"] = 2
    (d / "sites.yaml").write_text(yaml.safe_dump(raw))
    base = ["--model-path", d / "model", "--model-id", "tiny/llama", "--revision", "abc123", "--vendor", "amd",
            "--device-name", "cpu", "--generation", "gen-a", "--setting", "dtype=bf16", "--component", "attention=eager:x",
            "--setting", "batch_size=1", "--setting", "kv_cache=false", "--prompts", d / "prompts.json",
            "--device", "cpu", "--logit-prompts", "2"]
    gen = ["--workload-name", "g", "--track", "inference", "--mode", "generate", "--max-new-tokens", "5"]
    run("scripts/run_workload.py", *base, *gen, "--run-dir", d / "gen-a", "--role", "reference")
    run("scripts/run_workload.py", *base, *gen, "--run-dir", d / "gen-b", "--role", "self_repeat")
    score = ["--workload-name", "s", "--track", "training", "--mode", "score", "--continuations-from", d / "gen-a",
             "--probe-prompts", "1", "--capture-steps", "all", "--sites", d / "sites.yaml", "--inventory", HF_INV]
    run("scripts/run_workload.py", *base, *score, "--run-dir", d / "score-a", "--role", "reference")
    run("scripts/run_workload.py", *base, *score, "--run-dir", d / "score-b", "--role", "self_repeat")
    return d


def test_generate_comparison_reports_token_agreement_only(setup):
    d = setup
    run("scripts/compare_runs.py", "--reference", d / "gen-a", "--target", d / "gen-b", "--kind", "self_repeat",
        "--out", d / "cmp-gen.json", "--boot", "50")
    s = json.loads((d / "cmp-gen.summary.json").read_text())
    assert s["mode"] == "generate" and s["rollouts"]["rollout_equal"] == 2
    assert "probe" not in s and "recorded_top_k" not in s


def test_score_comparison_and_replay_and_tier1_on_a_self_repeat(setup):
    d = setup
    common = ["--sites", d / "sites.yaml", "--reference-inventory", HF_INV, "--target-inventory", HF_INV]
    run("scripts/compare_runs.py", "--reference", d / "score-a", "--target", d / "score-b", "--kind", "self_repeat",
        *common, "--out", d / "cmp-score.json", "--boot", "50")
    s = json.loads((d / "cmp-score.summary.json").read_text())
    assert s["probe"]["all_bits_equal"] and s["recorded_top_k"]["top1_frac"] == 1.0
    assert len(s["sites"]["p__1"]) == 32
    out = run("scripts/replay_local.py", "--reference", d / "score-a", "--target-run", d / "score-b", "--kind",
              "self_repeat", "--model-path", d / "model", *common, "--device", "cpu", "--checkpoint-verified", "--out", d / "replay.json")
    assert "0 with accumulated mismatch, 0 with local mismatch" in out
    rep = json.loads((d / "replay.json").read_text())
    assert set(rep["prompts"]["p__1"]["L1.attn.q"]) == {"accumulated", "local"}
    out = run("scripts/tier1_replay.py", "--reference", d / "score-a", "--target-run", d / "score-b", "--kind",
              "self_repeat", "--model-path", d / "model", "--sites", d / "sites.yaml", "--inventory", HF_INV,
              "--device", "cpu", "--checkpoint-verified", "--out", d / "tier1.json")
    assert "0 differ from the reference" in out


def test_score_runs_on_different_tokens_are_refused(setup, tmp_path):
    d = setup
    import shutil

    shutil.copytree(d / "score-b", tmp_path / "score-x")
    inputs = json.loads((tmp_path / "score-x" / "inputs.json").read_text())
    inputs["inputs"]["p/1"][-1] = (inputs["inputs"]["p/1"][-1] + 1) % 97
    (tmp_path / "score-x" / "inputs.json").write_text(json.dumps(inputs))
    with pytest.raises(AssertionError, match="different token ids"):
        run("scripts/compare_runs.py", "--reference", d / "score-a", "--target", tmp_path / "score-x", "--kind",
            "self_repeat", "--out", tmp_path / "x.json")
