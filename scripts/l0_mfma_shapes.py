"""Run the earlier L0 feature cases through tl.dot with 32x32 and 16x16 MFMA shapes (E11).

    python scripts/l0_mfma_shapes.py --legacy-root <amd_nvidia_mismatch_mma_ptx> \
        --capture results/gemm-probes/mi210-inline-features-final-20260818 --out <json>

Step 1 validates the probe: its 32x32 outputs must equal the inline-assembly
capture's recorded hashes. Step 2 runs the same cases with 16x16 instructions and
reports, per case, whether the output bits equal the 32x32 ones. Exploratory
diagnostic: it reports bit equality and instructions, not arithmetic models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from crossmismatchbench.probes.legacy_mma import legacy_cases
from crossmismatchbench.probes.triton_dot import TritonDotProbe


def sha(bits: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(bits.astype(np.uint32)).tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy-root", required=True, type=Path)
    ap.add_argument("--capture", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    cap = json.loads((args.legacy_root / args.capture / "capture.json").read_text())
    recorded = {c["case_id"]: c["output"]["sha256"] for c in cap["cases"]}
    cases = legacy_cases(args.legacy_root / "src", args.legacy_root / cap["case_set"]["path"])
    p32, p16 = TritonDotProbe(32), TritonDotProbe(16)
    rows, validated, mismatched_validation, not_validated = [], 0, [], []
    for case in cases:
        a, b, c = case["a_bf16_bits"], case["b_bf16_bits"], case["accumulator_f32_bits"]
        o32, o16 = p32.run_bits(np.asarray(a), np.asarray(b), np.asarray(c)), p16.run_bits(np.asarray(a), np.asarray(b), np.asarray(c))
        cid = case["case_id"]
        if cid not in recorded:
            not_validated.append(cid)
        else:
            if sha(o32) == recorded[cid]:
                validated += 1
            else:
                mismatched_validation.append(cid)
        diff = int((o32 != o16).sum())
        rows.append({"case_id": cid, "tags": case.get("tags", []), "elements_differ_16_vs_32": diff})
    result = {
        "device": torch.cuda.get_device_name(0), "instructions_32": p32.instructions, "instructions_16": p16.instructions,
        "validation": {"cases_matching_inline_capture": validated, "cases_not_matching": mismatched_validation,
                       "cases_without_a_recorded_hash": not_validated},
        "cases": rows,
    }
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=1))
    for r in rows:
        if r["elements_differ_16_vs_32"]:
            print(f"  16x16 differs from 32x32 on {r['case_id']} ({r['elements_differ_16_vs_32']} elements)")
    return 0 if not mismatched_validation else 1


if __name__ == "__main__":
    sys.exit(main())
