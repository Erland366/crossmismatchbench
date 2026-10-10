"""Re-run an earlier inline-assembly L0 capture through LegacyMMAProbe and check that
every case reproduces its recorded output hash (E11 validation).

    python scripts/reproduce_l0_capture.py --legacy-root <amd_nvidia_mismatch_mma_ptx> \
        --capture results/gemm-probes/mi210-inline-features-final-20260818 --vendor amd
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from crossmismatchbench.probes.legacy_mma import LegacyMMAProbe, legacy_cases, output_sha256


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy-root", required=True, type=Path)
    ap.add_argument("--capture", required=True, type=Path, help="capture directory, relative to the legacy root")
    ap.add_argument("--vendor", required=True, choices=["amd", "nvidia"])
    args = ap.parse_args()
    src = args.legacy_root / "src"
    cap = json.loads((args.legacy_root / args.capture / "capture.json").read_text())
    recorded = {c["case_id"]: c["output"]["sha256"] for c in cap["cases"]}
    cases = legacy_cases(src, args.legacy_root / cap["case_set"]["path"])
    probe = LegacyMMAProbe(src, args.vendor)
    same, differ, missing = [], [], []
    for case in cases:
        cid = case["case_id"]
        if cid not in recorded:
            missing.append(cid)
            continue
        got = output_sha256(src, probe.run_legacy_case(case))
        (same if got == recorded[cid] else differ).append(cid)
    print(json.dumps({"device": probe.spec.device, "capture": str(args.capture), "reproduced": len(same),
                      "differ": differ, "not_in_capture": missing,
                      "capture_cases_not_run": sorted(set(recorded) - {c["case_id"] for c in cases})}, indent=1))
    return 0 if not differ else 1


if __name__ == "__main__":
    sys.exit(main())
