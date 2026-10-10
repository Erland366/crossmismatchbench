"""Tier 1 (ADR 0005): replay a reference run's recorded inputs into single operators of
the target stack on this device, without running the model.

    python scripts/tier1_replay.py --reference runs/<ref score run> --target-run runs/<tgt run> \
        --kind matched --model-path <dir> --sites sites/llama-3.1-8b.yaml \
        --inventory <target inventory yaml> [--steps L3.attn.q,L3.mlp.down] --out <json>

The target stack (settings, components) comes from the target run's record. Steps
fed by tokens or positions (embedding, rotary table) need a full forward and are
skipped by default. Prints, per prompt, how many steps differ from the reference.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from crossmismatchbench.executor import environment
from crossmismatchbench.inventory import load_inventory
from crossmismatchbench.metrics import site_value_stats
from crossmismatchbench.record import check_target_environment, read_record, validate_pair
from crossmismatchbench.sites import EXTERNAL_INPUTS, load_site_list
from crossmismatchbench.stack import stack_from_dict
from crossmismatchbench.tier1 import Tier1Harness


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--target-run", required=True, type=Path)
    ap.add_argument("--kind", required=True, choices=["matched", "self_repeat", "calibration"])
    ap.add_argument("--cross-generation", action="store_true")
    ap.add_argument("--purpose", default="")
    ap.add_argument("--model-path", required=True, type=Path)
    ap.add_argument("--sites", required=True, type=Path)
    ap.add_argument("--inventory", required=True, type=Path)
    ap.add_argument("--steps", help="comma-separated step ids (default: every step not fed by tokens/positions)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--checkpoint-verified", action="store_true",
                    help="the model path holds the recorded checkpoint even though its path lacks the revision")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    rrec, trec = read_record(args.reference / "record.json"), read_record(args.target_run / "record.json")
    labels = validate_pair(rrec, trec, args.kind, args.cross_generation, args.purpose)
    check_target_environment(trec, args.model_path, args.device, args.checkpoint_verified)
    stack = stack_from_dict(trec["stack"])
    sites = load_site_list(args.sites)
    inv = load_inventory(args.inventory, sites.n_layers)
    steps = args.steps.split(",") if args.steps else [s.id for s in sites.steps if not set(s.inputs) & EXTERNAL_INPUTS]
    t0 = time.time()
    harness = Tier1Harness.load(args.model_path, dict(stack.settings), stack.components, inv, sites, args.device)
    load_s = time.time() - t0
    result: dict[str, object] = {"environment": environment(), "labels": labels, "load_seconds": load_s, "prompts": {}}
    for f in sorted((args.reference / "captures").glob("*.safetensors")):
        stem = f.name[: -len(".safetensors")]
        ref = load_file(str(f))
        t1 = time.time()
        with torch.no_grad():
            local = harness.replay(steps, ref)
        rows = {s: site_value_stats(ref[s], local[s].cpu()) for s in steps}
        n_diff = sum(1 for v in rows.values() if v["equal_bits"] != v["elements"])
        result["prompts"][stem] = {"seconds": time.time() - t1, "steps": rows}
        print(f"{stem}: {len(steps)} steps replayed in {time.time() - t1:.1f}s, {n_diff} differ from the reference")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(f"model load {load_s:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
