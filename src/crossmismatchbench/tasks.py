"""Per-prompt task correctness for the accuracy family (Q59).

- MMLU: the letter whose token (" A" .. " D") has the largest logit at the
  `Answer:` position, as in the ICLR accuracy stage (deadline_runs/olmoe_run.py).
  Read from a score run's full logits, row 0 (the last prompt position). MMLU
  questions always have four choices.
- GSM8K: the number after the last "The answer is" in the decoded reply of a
  generate run (the prompt asks for that line, Q63), compared numerically with
  the gold number. A reply without the line is wrong and marked
  "no_answer_line". (The first E5 runs used the last number in the reply; it
  picked a number other than the answer in 2 of 32 replies.)

Results are written to <run>/task_scores.json, next to the run's record (records
are write-once, so the scores are a separate file).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .executor import safe_key

MMLU_LETTERS = "ABCD"
_ANSWER_LINE = re.compile(r"The answer is\s*:?\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)


def mmlu_letter_ids(tokenizer) -> list[int]:
    ids = [tokenizer.encode(" " + c, add_special_tokens=False) for c in MMLU_LETTERS]
    if any(len(i) != 1 for i in ids):
        raise ValueError(f"letter tokens are not single tokens: {ids}")
    return [i[0] for i in ids]


def mmlu_prediction(answer_row, letter_ids: Sequence[int]) -> str:
    cand = answer_row.float()[list(letter_ids)]
    return MMLU_LETTERS[int(cand.argmax())]


def answer_line_number(text: str) -> str | None:
    found = _ANSWER_LINE.findall(text)
    return found[-1].replace(",", "") if found else None


def gsm8k_correct(pred: str | None, gold: str) -> bool:
    return pred is not None and float(pred) == float(gold)


def score_mmlu(run_dir: Path, prompts: Sequence[Mapping[str, Any]], tokenizer) -> dict[str, dict]:
    from safetensors.torch import load_file

    path = Path(run_dir) / "probe_logits.safetensors"
    if not path.exists():
        raise FileNotFoundError(f"{path}: MMLU is scored from a score run's full logits (--logit-prompts)")
    logits = load_file(str(path))
    ids = mmlu_letter_ids(tokenizer)
    out = {}
    for p in prompts:
        key = safe_key(p["id"])
        if key not in logits:
            raise KeyError(f"{p['id']}: no full logits in {path}")
        pred = mmlu_prediction(logits[key][0], ids)
        out[p["id"]] = {"pred": pred, "gold": p["answer"], "correct": pred == p["answer"]}
    return out


def score_gsm8k(run_dir: Path, prompts: Sequence[Mapping[str, Any]], tokenizer) -> dict[str, dict]:
    path = Path(run_dir) / "tokens.json"
    if not path.exists():
        raise FileNotFoundError(f"{path}: GSM8K is scored from a generate run's tokens")
    tokens = json.loads(path.read_text())
    out = {}
    for p in prompts:
        if p["id"] not in tokens:
            raise KeyError(f"{p['id']}: no generated tokens in {path}")
        pred = answer_line_number(tokenizer.decode(tokens[p["id"]], skip_special_tokens=True))
        out[p["id"]] = {"pred": pred, "gold": p["answer"], "correct": gsm8k_correct(pred, p["answer"]),
                        "no_answer_line": pred is None}
    return out


SCORERS = {"mmlu": score_mmlu, "gsm8k": score_gsm8k}
