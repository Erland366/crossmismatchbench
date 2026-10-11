"""Build a prompts file for run_workload.py from a pinned dataset revision (E9, Q59).

    python scripts/build_prompts.py --dataset mmlu --n 32 --seed 0 --out workloads/e5/mmlu32.json
    python scripts/build_prompts.py --dataset gsm8k --n 32 --seed 0 --gsm8k-instruction answer-number \
        --out workloads/e5/gsm8k32-answernumber.json

The parquet file is fetched at the revision pinned in docs/WORKLOADS.md and its
sha256 is checked against the hub's LFS hash, so a changed file fails loudly.
Questions are a seeded random sample of the test split, kept in sample order
(the first prompts are the ones that get step captures).

Formats (Q59):
- mmlu: {"id", "text", "answer"}; text is the ICLR format, question, lettered
  choices, then "Answer:" (no chat template); answer is the gold letter.
- gsm8k: {"id", "messages", "answer"}; one user message, sent through the chat
  template by run_workload.py; answer is the gold number after "####". The
  message is the question alone (--gsm8k-instruction none, the first E5 runs) or
  the question followed by an instruction to end with "The answer is" and the
  number (answer-number, Q64; answer-line was the Q63 wording), which tasks.py reads.
A manifest (<out>.manifest.json) records the dataset, revision, file hash and seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

# Pinned in docs/WORKLOADS.md; sha256 is the hub's LFS oid of the file at that revision.
DATASETS = {
    "mmlu": {"repo": "cais/mmlu", "revision": "c30699e8356da336a370243923dbaf21066bb9fe",
             "file": "all/test-00000-of-00001.parquet",
             "sha256": "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"},
    "gsm8k": {"repo": "openai/gsm8k", "revision": "740312add88f781978c0658806c59bc2815b9866",
              "file": "main/test-00000-of-00001.parquet",
              "sha256": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"},
}
LETTERS = "ABCDE"
# Q63, Q64: "answer-line" made 5/32 replies copy the placeholder ("The answer is N."); "answer-number" replaces it.
GSM8K_INSTRUCTIONS = {"none": "", "answer-line": "\n\nEnd your response with 'The answer is N'.",
                      "answer-number": "\n\nEnd your response with 'The answer is' followed by the final number."}


def mmlu_text(question: str, choices: list[str]) -> str:
    """The ICLR prompt (deadline_runs/make_workload.py)."""
    return question + "\n" + "".join(f"{LETTERS[i]}. {x}\n" for i, x in enumerate(choices)) + "Answer:"


def gsm8k_answer(solution: str) -> str:
    if solution.count("####") != 1:
        raise ValueError(f"expected one '####' in the GSM8K solution, got: {solution[-200:]!r}")
    return solution.split("####")[1].strip().replace(",", "")


def build(name: str, rows: list[dict], idx: list[int], gsm8k_instruction: str | None = None) -> list[dict]:
    out = []
    for i in idx:
        r = rows[i]
        if name == "mmlu":
            out.append({"id": f"mmlu/{i}", "text": mmlu_text(r["question"], list(r["choices"])),
                        "answer": LETTERS[r["answer"]], "subject": r["subject"]})
        else:
            content = r["question"] + GSM8K_INSTRUCTIONS[gsm8k_instruction]
            out.append({"id": f"gsm8k/{i}", "messages": [{"role": "user", "content": content}],
                        "answer": gsm8k_answer(r["answer"])})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--n", required=True, type=int)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gsm8k-instruction", choices=sorted(GSM8K_INSTRUCTIONS), help="required for gsm8k (Q63)")
    ap.add_argument("--cache-dir", type=Path, default=Path("data/hub-cache"))
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    if (args.dataset == "gsm8k") != (args.gsm8k_instruction is not None):
        raise SystemExit("--gsm8k-instruction is required for gsm8k and only for gsm8k")

    d = DATASETS[args.dataset]
    path = Path(hf_hub_download(d["repo"], d["file"], repo_type="dataset", revision=d["revision"],
                                cache_dir=args.cache_dir))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != d["sha256"]:
        raise SystemExit(f"{d['repo']}/{d['file']}@{d['revision']}: sha256 {digest} != pinned {d['sha256']}")
    rows = pq.read_table(path).to_pylist()
    if args.n > len(rows):
        raise SystemExit(f"--n {args.n} exceeds the {len(rows)} test rows")
    idx = random.Random(args.seed).sample(range(len(rows)), args.n)
    prompts = build(args.dataset, rows, idx, args.gsm8k_instruction)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(prompts, indent=1, ensure_ascii=False) + "\n")
    manifest = {"dataset": d["repo"], "revision": d["revision"], "file": d["file"], "sha256": digest,
                "split_rows": len(rows), "n": args.n, "seed": args.seed, "sampler": "random.Random(seed).sample",
                "row_indices": idx, "gsm8k_instruction": args.gsm8k_instruction}
    Path(f"{args.out}.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {len(prompts)} prompts to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
