"""Run a target-side swap path against one reference score run and compare every step (E12).

    python scripts/run_swap_path.py --reference runs/<ref score run> --start-run runs/<target score run> \
        --swaps swaps.json --kind matched [--cross-generation] --model-path <dir> \
        --sites sites/llama-3.1-8b.yaml --reference-inventory <yaml> --target-inventory <yaml> \
        --probe-prompts 2 --logit-prompts 64 --out-dir runs/<path id>

The start stack is the stack of --start-run (its record). swaps.json is a list of
{"name", "kind", "side": "target", "levels": [...], "components": [...]} (see
swappath.load_swaps). Each step is run in score mode on the reference's token ids,
then compared with compare_runs.py; summary.json lists the families per step.
Attribution can depend on the order of swaps, so report at least two orders (ADR 0002).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from crossmismatchbench.executor import load_model
from crossmismatchbench.inventory import load_inventory
from crossmismatchbench.sites import load_site_list
from crossmismatchbench.swappath import load_swaps, run_swap_path, stack_of
from crossmismatchbench.workload import Capture


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--start-run", required=True, type=Path)
    ap.add_argument("--swaps", required=True, type=Path)
    ap.add_argument("--kind", required=True, choices=["matched", "calibration"])
    ap.add_argument("--cross-generation", action="store_true")
    ap.add_argument("--purpose", default="")
    ap.add_argument("--model-path", required=True, type=Path)
    ap.add_argument("--sites", required=True, type=Path)
    ap.add_argument("--reference-inventory", required=True, type=Path)
    ap.add_argument("--target-inventory", required=True, type=Path)
    ap.add_argument("--probe-prompts", type=int, default=1)
    ap.add_argument("--logit-prompts", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    if args.out_dir.exists():
        raise SystemExit(f"refusing to overwrite {args.out_dir}")

    sites = load_site_list(args.sites)
    inv = load_inventory(args.target_inventory, sites.n_layers)
    runs = run_swap_path(args.reference, stack_of(args.start_run), load_swaps(args.swaps),
                         lambda st: load_model(args.model_path, dict(st.settings), args.device, st.components), inv,
                         Capture(probe_prompts=args.probe_prompts, steps=None, logit_prompts=args.logit_prompts), args.out_dir)
    summary = []
    for run in runs:
        out = args.out_dir / f"compare-{run.name}.json"
        cmd = [sys.executable, str(Path(__file__).with_name("compare_runs.py")), "--reference", str(args.reference),
               "--target", str(run), "--kind", args.kind, "--sites", str(args.sites),
               "--reference-inventory", str(args.reference_inventory), "--target-inventory", str(args.target_inventory),
               "--out", str(out)]
        if args.cross_generation:
            cmd.append("--cross-generation")
        if args.purpose:
            cmd += ["--purpose", args.purpose]
        subprocess.run(cmd, check=True, capture_output=True)
        s = json.loads(out.with_suffix(".summary.json").read_text())
        probe = s.get("probe", {})
        summary.append({"step": run.name, "labels": s["labels"],
                        **{k: probe.get(k) for k in ("equal_bits_frac", "raw_logit_mse", "forward_kl", "top1_frac",
                                                     "ord5_frac")},
                        "recorded_top1_frac": s["recorded_top_k"]["top1_frac"]})
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
