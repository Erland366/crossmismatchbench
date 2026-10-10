"""Replay a reference run's captured inputs into a target model: local vs accumulated
mismatch at every compared site (E6, CONTEXT.md "Replay").

Run on the target machine with the target's model and settings:
    python scripts/replay_local.py --reference runs/<ref score run> --model-path <dir> \
        --setting dtype=bf16 --setting attn=eager --setting batch_size=1 --setting kv_cache=false \
        --sites sites/llama-3.1-8b.yaml --reference-inventory <yaml> --target-inventory <yaml> \
        --out runs/<id>/replay.json

The target forward runs on the same token ids the reference captured.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from crossmismatchbench.drilldown import MismatchKind, site_report
from crossmismatchbench.executor import environment, load_model
from crossmismatchbench.hf import capture_steps, replay_local
from crossmismatchbench.inventory import compared_sites, load_inventory
from crossmismatchbench.sites import load_site_list


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--model-path", required=True, type=Path)
    ap.add_argument("--setting", action="append", default=[])
    ap.add_argument("--sites", required=True, type=Path)
    ap.add_argument("--reference-inventory", required=True, type=Path)
    ap.add_argument("--target-inventory", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    settings = dict(s.split("=", 1) for s in args.setting)
    sites = load_site_list(args.sites)
    tgt_inv = load_inventory(args.target_inventory, sites.n_layers)
    cs = compared_sites(sites, load_inventory(args.reference_inventory, sites.n_layers), tgt_inv)
    single = [c for c in cs if len(c.steps) == 1]
    if len(single) != len(cs):
        raise SystemExit("HF replay handles single-step compared sites only; grouped sites need the target adapter")
    model = load_model(args.model_path, settings, args.device)
    result: dict[str, object] = {"environment": environment(), "settings": settings, "prompts": {}}
    for f in sorted((args.reference / "captures").glob("*.safetensors")):
        ref = load_file(str(f))
        ids = torch.tensor([json.loads(f.with_suffix("").with_suffix(".ids.json").read_text())], device=args.device)
        with torch.no_grad(), capture_steps(model, tgt_inv) as got:
            model(input_ids=ids, use_cache=False)
            local = replay_local(model, tgt_inv, sites, ref, got, [c.steps[0] for c in cs])
        rows = site_report(sites, cs, ref, {k: v.cpu() for k, v in got.items()}, {k: v.cpu() for k, v in local.items()})
        result["prompts"][f.stem] = {
            r.site: {**result["prompts"].get(f.stem, {}).get(r.site, {}), r.kind.value: r.values} for r in rows
        }
        n_local = sum(1 for r in rows if r.kind is MismatchKind.LOCAL and r.values["equal_bits"] != r.values["elements"])
        n_acc = sum(1 for r in rows if r.kind is MismatchKind.ACCUMULATED and r.values["equal_bits"] != r.values["elements"])
        print(f"{f.stem}: {len(cs)} sites, {n_acc} with accumulated mismatch, {n_local} with local mismatch")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
