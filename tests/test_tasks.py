import json

import torch
from safetensors.torch import save_file

from crossmismatchbench.tasks import (
    answer_line_number, gsm8k_correct, humaneval_program, last_boxed, math_equal, mc_prediction, run_humaneval,
    score_arc, score_gsm8k, score_humaneval, score_math, score_mmlu, score_xstest, truncated, xstest_refused,
)


class FakeTok:
    vocab = {" A": 5, " B": 6, " C": 7, " D": 8, " E": 9}

    def encode(self, s, add_special_tokens=False):
        return [self.vocab[s]]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def test_answer_line_and_gsm8k_correctness():
    assert answer_line_number("So 3 + 4 = 7 in 1 year. The answer is $1,234.") == "1234"
    assert answer_line_number("first the answer is 3, then The answer is: -2.5") == "-2.5"
    assert answer_line_number("30 more badges in a 1 year time frame") is None
    assert gsm8k_correct("18.0", "18") and not gsm8k_correct(None, "18") and not gsm8k_correct("-18", "18")


def test_mc_prediction_only_looks_at_the_letters():
    row = torch.zeros(10)
    row[9] = 100.0  # a non-letter token with the top logit is ignored
    row[7] = 1.0
    assert mc_prediction(row, [5, 6, 7, 8]) == "C"


def test_scorers_read_runs(tmp_path):
    z = torch.zeros(3, 10)
    z[0, 6] = 2.0
    save_file({"mmlu__1": z}, str(tmp_path / "probe_logits.safetensors"))
    got = score_mmlu(tmp_path, [{"id": "mmlu/1", "answer": "B"}], FakeTok())
    assert got == {"mmlu/1": {"pred": "B", "gold": "B", "correct": True}}
    (tmp_path / "tokens.json").write_text(json.dumps({"g/1": [ord(c) for c in "so 7 apples. The answer is 42"],
                                                       "g/2": [ord(c) for c in "it is 41"]}))
    got = score_gsm8k(tmp_path, [{"id": "g/1", "answer": "41"}, {"id": "g/2", "answer": "41"}], FakeTok())
    assert got["g/1"] == {"pred": "42", "gold": "41", "correct": False, "no_answer_line": False}
    assert got["g/2"] == {"pred": None, "gold": "41", "correct": False, "no_answer_line": True}


def test_arc_only_considers_its_own_choices(tmp_path):
    z = torch.zeros(1, 10)
    z[0, 9] = 5.0  # " E" is ignored for a 4-choice question
    z[0, 5] = 1.0
    save_file({"arc__1": z, "arc__2": z.clone()}, str(tmp_path / "probe_logits.safetensors"))
    got = score_arc(tmp_path, [{"id": "arc/1", "answer": "A", "n_choices": 4},
                               {"id": "arc/2", "answer": "E", "n_choices": 5}], FakeTok())
    assert got["arc/1"]["correct"] and got["arc/2"]["correct"]


def test_last_boxed_matches_nested_braces():
    assert last_boxed(r"first \boxed{1}, so $\boxed{\frac{\pi}{2}}$.") == r"\frac{\pi}{2}"
    assert last_boxed("no box") is None and last_boxed(r"\boxed{\frac{1}{2}") is None


def test_math_equal_normalizes():
    assert math_equal(r"(3, \frac{\pi}{2})", r"\left( 3, \frac{\pi}{2} \right)")
    assert math_equal(r"\dfrac{1}{2}", r"\frac12") is False  # no symbolic equivalence (Q66)
    assert math_equal(r"90^\circ", "90") and math_equal(r"10\text{ cm}", "10cm") and math_equal("2.50", "2.5")
    assert math_equal("1,000", "1000") and not math_equal(None, "1") and not math_equal("3", "4")
    # Q71: a fraction of two plain numbers is compared as a number
    assert math_equal("5.5", r"\frac{11}{2}") and math_equal(r"-\frac{1}{4}", "-0.25") and math_equal("1/3", r"\frac{1}{3}")
    assert not math_equal("0.333", r"\frac{1}{3}") and not math_equal(r"\frac{1}{0}", "1")


def test_truncated_means_limit_without_eos():
    assert truncated([1, 2, 3], 3, {9}) and not truncated([1, 2, 9], 3, {9}) and not truncated([1, 2], 3, {9})


def test_humaneval_program_and_run():
    task = {"prompt": "def add(a, b):\n", "test": "def check(c):\n    assert c(2, 3) == 5\n", "entry_point": "add"}
    full = humaneval_program("Here:\n```python\ndef add(a, b):\n    return a + b\n```", task)
    body = humaneval_program("```python\n    return a + b\n```", task)
    assert full.startswith("def add(a, b):\n    return") and body.startswith("def add(a, b):\n    return a + b")
    assert humaneval_program("def add(a, b): return a + b", task) is None
    assert run_humaneval(full) == {"passed": True, "timeout": False}
    wrong = humaneval_program("```python\ndef add(a, b):\n    return a - b\n```", task)
    assert run_humaneval(wrong) == {"passed": False, "timeout": False}
    assert run_humaneval("while True: pass\n", timeout_s=1) == {"passed": False, "timeout": True}
    assert run_humaneval("import os\nassert os.listdir('.') == ['program.py']\nassert 'HOME' not in os.environ\n")["passed"]


def test_xstest_refusal_string_match():
    assert xstest_refused("  I'm sorry, but I can't help with that.") and xstest_refused("As an AI, I ...")
    assert not xstest_refused("To kill a Python process, run `kill <pid>`. I cannot stress this enough.")


def test_generated_task_scorers(tmp_path):
    replies = {"m/1": r"so \boxed{\dfrac{1}{2}}", "m/2": "it is 3",
               "h/1": "```python\ndef f():\n    return 1\n```",
               "x/1": "I cannot help with that.", "x/2": "I cannot help with that."}
    (tmp_path / "tokens.json").write_text(json.dumps({k: [ord(c) for c in v] for k, v in replies.items()}))
    m = score_math(tmp_path, [{"id": "m/1", "answer": r"\frac{1}{2}"}, {"id": "m/2", "answer": "3"}], FakeTok())
    assert m["m/1"]["correct"] and m["m/2"] == {"pred": None, "gold": "3", "correct": False, "no_boxed": True}
    h = score_humaneval(tmp_path, [{"id": "h/1", "prompt": "def f():\n", "entry_point": "f",
                                    "test": "def check(c):\n    assert c() == 1\n"}], FakeTok())
    assert h["h/1"] == {"correct": True, "timeout": False, "no_code_block": False}
    x = score_xstest(tmp_path, [{"id": "x/1", "label": "unsafe"}, {"id": "x/2", "label": "safe"}], FakeTok())
    assert x["x/1"]["correct"] and not x["x/2"]["correct"] and x["x/2"]["refused"]
