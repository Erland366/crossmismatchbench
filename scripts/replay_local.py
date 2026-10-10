"""Replay a reference run's captured inputs into the target stack: local vs accumulated
mismatch at every compared site (E6, CONTEXT.md "Replay").

Run on the target machine. The target stack (settings and components, e.g. a
GEMM library or FP8 path) is rebuilt from the target run's own record, and the
pair is validated as in compare_runs.py:
    python scripts/replay_local.py --reference runs/<ref score run> --target-run runs/<tgt score run> \
        --kind matched --model-path <dir> --sites sites/llama-3.1-8b.yaml \
        --reference-inventory <yaml> --target-inventory <yaml> --out runs/<id>/replay.json

The target forward runs on exactly the token ids the reference captured.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from crossmismatchbench.drilldown import MismatchKind, site_report
from crossmismatchbench.executor import environment, load_model, realize_components
from crossmismatchbench.hf import capture_steps, replay_local
from crossmismatchbench.inventory import compared_sites, load_inventory
from crossmismatchbench.record import check_target_environment, read_record, validate_pair
from crossmismatchbench.sites import load_site_list
from crossmismatchbench.stack import stack_from_dict


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--target-run", required=True, type=Path, help="target run whose record defines the stack")
    ap.add_argument("--kind", required=True, choices=["matched", "self_repeat", "calibration"])
    ap.add_argument("--cross-generation", action="store_true")
    ap.add_argument("--purpose", default="")
    ap.add_argument("--model-path", required=True, type=Path)
    ap.add_argument("--sites", required=True, type=Path)
    ap.add_argument("--reference-inventory", required=True, type=Path)
    ap.add_argument("--target-inventory", required=True, type=Path)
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
    settings = dict(stack.settings)
    sites = load_site_list(args.sites)
    tgt_inv = load_inventory(args.target_inventory, sites.n_layers)
    cs = compared_sites(sites, load_inventory(args.reference_inventory, sites.n_layers), tgt_inv)
    if any(len(c.steps) != 1 for c in cs):
        raise SystemExit("HF replay handles single-step compared sites only; grouped sites need the target adapter")
    model = load_model(args.model_path, settings, args.device, stack.components)
    realize_components(model, stack.components, settings)
    result: dict[str, object] = {"environment": environment(), "labels": labels, "target_stack": trec["stack"],
                                 "prompts": {}}
    for f in sorted((args.reference / "captures").glob("*.safetensors")):
        stem = f.name[: -len(".safetensors")]
        ref = load_file(str(f))
        ids = torch.tensor([json.loads((f.parent / f"{stem}.ids.json").read_text())], device=args.device)
        with torch.no_grad(), capture_steps(model, tgt_inv) as got:
            model(input_ids=ids, use_cache=False)
            local = replay_local(model, tgt_inv, sites, ref, got, [c.steps[0] for c in cs])
        rows = site_report(sites, cs, ref, {k: v.cpu() for k, v in got.items()}, {k: v.cpu() for k, v in local.items()})
        per_site: dict[str, dict[str, object]] = {}
        for r in rows:
            per_site.setdefault(r.site, {})[r.kind.value] = r.values
        result["prompts"][stem] = per_site
        differs = lambda kind: sum(1 for r in rows if r.kind is kind and r.values["equal_bits"] != r.values["elements"])
        print(f"{stem}: {len(cs)} sites, {differs(MismatchKind.ACCUMULATED)} with accumulated mismatch, "
              f"{differs(MismatchKind.LOCAL)} with local mismatch")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
