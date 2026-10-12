"""Score each prompt of a run as right or wrong and write <run>/task_scores.json (Q59).

    python scripts/score_tasks.py --run runs/<score run> --task mmlu --prompts workloads/e5/mmlu32.json
    python scripts/score_tasks.py --run runs/<generate run> --task gsm8k --prompts workloads/e5/gsm8k32.json

MMLU and ARC need a score run with full logits; GSM8K, MATH, HumanEval and XSTest
a generate run (see tasks.py). HumanEval runs the model's code in a subprocess.
The prompts file must be the one the run used (checked by sha256). compare_runs.py
adds the task family when both runs have task_scores.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from crossmismatchbench.record import read_record
from crossmismatchbench.tasks import SCORERS, truncated


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--task", required=True, choices=sorted(SCORERS))
    ap.add_argument("--prompts", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True, type=Path, help="model dir whose tokenizer the run used")
    args = ap.parse_args()
    out = args.run / "task_scores.json"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    rec = read_record(args.run / "record.json")
    digest = hashlib.sha256(args.prompts.read_bytes()).hexdigest()
    if rec["environment"].get("prompts_sha256") != digest:
        raise SystemExit(f"{args.prompts} is not the prompts file this run used (sha256 differs)")
    prompts = json.loads(args.prompts.read_text())
    scores = SCORERS[args.task](args.run, prompts, AutoTokenizer.from_pretrained(args.tokenizer))
    if rec["workload"]["mode"] == "generate":
        eos = json.loads((args.tokenizer / "generation_config.json").read_text())["eos_token_id"]
        eos = set(eos if isinstance(eos, list) else [eos])
        tokens = json.loads((args.run / "tokens.json").read_text())
        for pid, s in scores.items():
            s["truncated"] = truncated(tokens[pid], rec["workload"]["max_new_tokens"], eos)
    out.write_text(json.dumps(scores, indent=1))
    n = sum(s["correct"] for s in scores.values())
    cut = sum(s.get("truncated", False) for s in scores.values())
    print(f"{args.task}: {n}/{len(scores)} correct, {cut} truncated, wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
