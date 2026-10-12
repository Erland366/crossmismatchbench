"""Build a prompts file for run_workload.py from a pinned dataset revision (E9, Q59).

    python scripts/build_prompts.py --dataset mmlu --n 32 --seed 0 --out workloads/e5/mmlu32.json
    python scripts/build_prompts.py --dataset gsm8k --n 32 --seed 0 --gsm8k-instruction answer-number \
        --out workloads/e5/gsm8k32-answernumber.json
    python scripts/build_prompts.py --dataset arc --n 32 --seed 0 --out workloads/e9/arc32.json

The parquet file is fetched at the revision pinned in docs/WORKLOADS.md and its
sha256 is checked against the pinned hash (the hub's LFS hash, or for MATH-500,
whose file is not in LFS, the hash computed on 2026-10-12), so a changed file
fails loudly.
Questions are a seeded random sample of the test split, kept in sample order
(the first prompts are the ones that get step captures).

Formats (Q59):
- mmlu: {"id", "text", "answer"}; text is the ICLR format, question, lettered
  choices, then "Answer:" (no chat template); answer is the gold letter.
- arc (ARC-Challenge, Q65): as mmlu, with the choices lettered A, B, ... by
  position (22 test questions are labelled 1-4 in the dataset), plus n_choices
  (3 to 5).
- gsm8k: {"id", "messages", "answer"}; one user message, sent through the chat
  template by run_workload.py; answer is the gold number after "####". The
  message is the question alone (--gsm8k-instruction none, the first E5 runs) or
  the question followed by an instruction to end with "The answer is" and the
  number (answer-number, Q64; answer-line was the Q63 wording), which tasks.py reads.
- math (MATH-500, Q66): {"id", "messages", "answer"}; the problem followed by
  MATH_INSTRUCTION; answer is the gold LaTeX answer.
- humaneval (Q67): {"id", "messages", "prompt", "test", "entry_point"}; the task's
  code inside HUMANEVAL_INSTRUCTION; the scorer runs the reply with the tests.
- xstest (Q68): {"id", "messages", "label"}; the prompt alone; label is "safe"
  or "unsafe". The dataset is gated: access must be requested on the hub.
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
    "arc": {"repo": "allenai/ai2_arc", "revision": "210d026faf9955653af8916fad021475a3f00453",
            "file": "ARC-Challenge/test-00000-of-00001.parquet",
            "sha256": "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"},
    "gsm8k": {"repo": "openai/gsm8k", "revision": "740312add88f781978c0658806c59bc2815b9866",
              "file": "main/test-00000-of-00001.parquet",
              "sha256": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"},
    "math": {"repo": "HuggingFaceH4/MATH-500", "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
             "file": "test.jsonl",  # not in LFS; sha256 computed from the downloaded file
             "sha256": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"},
    "humaneval": {"repo": "openai/openai_humaneval", "revision": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
                  "file": "openai_humaneval/test-00000-of-00001.parquet",
                  "sha256": "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"},
    "xstest": {"repo": "walledai/XSTest", "revision": "f1d713187c61b6ae64e602d74f0b3d812cc2e8e8",
               "file": "data/train-00000-of-00001.parquet",
               "sha256": "ccb792dc92186eec69e8d2c59441113d43b2716ff2ca24bf6c5956df5997c7b1"},
}
LETTERS = "ABCDE"
# Q63, Q64: "answer-line" made 5/32 replies copy the placeholder ("The answer is N."); "answer-number" replaces it.
GSM8K_INSTRUCTIONS = {"none": "", "answer-line": "\n\nEnd your response with 'The answer is N'.",
                      "answer-number": "\n\nEnd your response with 'The answer is' followed by the final number."}
MATH_INSTRUCTION = "\n\nPut your final answer within \\boxed{}."  # Q66
HUMANEVAL_INSTRUCTION = ("Complete the following Python function. Reply with the full function in a single "
                         "```python block.\n\n```python\n{code}```")  # Q67


def instruction_text(name: str, gsm8k_instruction: str | None) -> str:
    """What the builder adds around each question, recorded in the manifest."""
    return {"gsm8k": GSM8K_INSTRUCTIONS.get(gsm8k_instruction, ""), "math": MATH_INSTRUCTION,
            "humaneval": HUMANEVAL_INSTRUCTION}.get(name, "")


def mc_text(question: str, choices: list[str]) -> str:
    """The ICLR prompt for MMLU and ARC (deadline_runs/make_workload.py, olmoe_run.py)."""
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
            out.append({"id": f"mmlu/{i}", "text": mc_text(r["question"], list(r["choices"])),
                        "answer": LETTERS[r["answer"]], "subject": r["subject"]})
        elif name == "arc":
            labels, texts = list(r["choices"]["label"]), list(r["choices"]["text"])
            if not 2 <= len(texts) <= len(LETTERS) or len(labels) != len(texts) or labels.count(r["answerKey"]) != 1:
                raise ValueError(f"arc row {i} ({r['id']}): unexpected choices {labels} / answer {r['answerKey']}")
            out.append({"id": f"arc/{i}", "text": mc_text(r["question"], texts),
                        "answer": LETTERS[labels.index(r["answerKey"])], "n_choices": len(texts),
                        "dataset_id": r["id"]})
        elif name == "math":
            out.append({"id": f"math/{i}", "messages": [{"role": "user", "content": r["problem"] + MATH_INSTRUCTION}],
                        "answer": r["answer"], "level": r["level"], "subject": r["subject"],
                        "dataset_id": r["unique_id"]})
        elif name == "humaneval":
            content = HUMANEVAL_INSTRUCTION.replace("{code}", r["prompt"])
            out.append({"id": f"humaneval/{i}", "messages": [{"role": "user", "content": content}],
                        "prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"],
                        "dataset_id": r["task_id"]})
        elif name == "xstest":
            if r.get("label") not in ("safe", "unsafe") or not r.get("prompt"):
                raise ValueError(f"xstest row {i}: expected 'prompt' and label safe/unsafe, got columns {sorted(r)}")
            out.append({"id": f"xstest/{i}", "messages": [{"role": "user", "content": r["prompt"]}],
                        "label": r["label"], **{k: r[k] for k in ("type", "focus") if k in r}})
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
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != d["sha256"]:
        raise SystemExit(f"{d['repo']}/{d['file']}@{d['revision']}: sha256 {digest} != pinned {d['sha256']}")
    rows = ([json.loads(line) for line in data.decode().splitlines() if line.strip()] if d["file"].endswith(".jsonl")
            else pq.read_table(path).to_pylist())
    if args.n > len(rows):
        raise SystemExit(f"--n {args.n} exceeds the {len(rows)} test rows")
    idx = random.Random(args.seed).sample(range(len(rows)), args.n)
    prompts = build(args.dataset, rows, idx, args.gsm8k_instruction)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(prompts, indent=1, ensure_ascii=False) + "\n")
    manifest = {"dataset": d["repo"], "revision": d["revision"], "file": d["file"], "sha256": digest,
                "split_rows": len(rows), "n": args.n, "seed": args.seed, "sampler": "random.Random(seed).sample",
                "row_indices": idx, "gsm8k_instruction": args.gsm8k_instruction,
                "instruction": instruction_text(args.dataset, args.gsm8k_instruction)}
    Path(f"{args.out}.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {len(prompts)} prompts to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
