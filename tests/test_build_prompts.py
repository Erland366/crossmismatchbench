import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_prompts import build, gsm8k_answer, mmlu_text  # noqa: E402


def test_mmlu_text_is_the_iclr_format():
    # deadline_runs/make_workload.py: question, lettered choices, then "Answer:"
    assert mmlu_text("2+2?", ["3", "4"]) == "2+2?\nA. 3\nB. 4\nAnswer:"


def test_gsm8k_answer_takes_the_number_after_the_marker():
    assert gsm8k_answer("He pays 1,200 + 34 = <<1200+34=1234>>1234.\n#### 1,234") == "1234"
    with pytest.raises(ValueError):
        gsm8k_answer("no marker here")


def test_build_keeps_sample_order_and_formats():
    rows = [{"question": f"q{i}", "choices": ["x", "y"], "answer": 1, "subject": "s"} for i in range(3)]
    out = build("mmlu", rows, [2, 0])
    assert [p["id"] for p in out] == ["mmlu/2", "mmlu/0"] and out[0]["answer"] == "B" and "messages" not in out[0]
    g = build("gsm8k", [{"question": "q", "answer": "#### 5"}], [0], "none")
    assert g[0]["messages"] == [{"role": "user", "content": "q"}] and g[0]["answer"] == "5" and "text" not in g[0]
    g = build("gsm8k", [{"question": "q", "answer": "#### 5"}], [0], "answer-line")
    assert g[0]["messages"][0]["content"] == "q\n\nEnd your response with 'The answer is N'."
    g = build("gsm8k", [{"question": "q", "answer": "#### 5"}], [0], "answer-number")
    assert g[0]["messages"][0]["content"] == "q\n\nEnd your response with 'The answer is' followed by the final number."
