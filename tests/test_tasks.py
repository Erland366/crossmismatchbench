import json

import torch
from safetensors.torch import save_file

from crossmismatchbench.tasks import answer_line_number, gsm8k_correct, mmlu_prediction, score_gsm8k, score_mmlu


class FakeTok:
    vocab = {" A": 5, " B": 6, " C": 7, " D": 8}

    def encode(self, s, add_special_tokens=False):
        return [self.vocab[s]]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def test_answer_line_and_gsm8k_correctness():
    assert answer_line_number("So 3 + 4 = 7 in 1 year. The answer is $1,234.") == "1234"
    assert answer_line_number("first the answer is 3, then The answer is: -2.5") == "-2.5"
    assert answer_line_number("30 more badges in a 1 year time frame") is None
    assert gsm8k_correct("18.0", "18") and not gsm8k_correct(None, "18") and not gsm8k_correct("-18", "18")


def test_mmlu_prediction_only_looks_at_the_letters():
    row = torch.zeros(10)
    row[9] = 100.0  # a non-letter token with the top logit is ignored
    row[7] = 1.0
    assert mmlu_prediction(row, [5, 6, 7, 8]) == "C"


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
