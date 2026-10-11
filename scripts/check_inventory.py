"""Check an HF operator inventory against a site list by tracing one real forward (Q52).

Usage:
    python scripts/check_inventory.py --model-path <dir> --sites sites/llama-3.1-8b.yaml \
        --inventory inventories/llama-3.1-8b/hf-mi210.yaml --attn eager --device cuda:0 [--tokens 16]

Exits non-zero, with the unmapped ops listed, when the inventory is incomplete.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from crossmismatchbench.hf import HFInventoryChecker
from crossmismatchbench.inventory import load_inventory
from crossmismatchbench.sites import load_site_list


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, type=Path)
    ap.add_argument("--sites", required=True, type=Path)
    ap.add_argument("--inventory", required=True, type=Path)
    ap.add_argument("--device", required=True)
    ap.add_argument("--attn", required=True, choices=["eager", "sdpa"])
    ap.add_argument("--experts", help="MoE only: HF experts implementation")
    ap.add_argument("--tokens", type=int, default=16)
    args = ap.parse_args()

    sites = load_site_list(args.sites)
    inv = load_inventory(args.inventory, sites.n_layers)
    inv.validate_against(sites)
    extra = {"experts_implementation": args.experts} if args.experts else {}
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation=args.attn, **extra
    ).to(args.device).eval()
    if model.config.num_hidden_layers != sites.n_layers:
        raise SystemExit(f"model has {model.config.num_hidden_layers} layers, site list {sites.n_layers}")
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(0, model.config.vocab_size, (1, args.tokens), generator=gen).to(args.device)
    report = HFInventoryChecker(model, ids).check(inv)
    print(json.dumps({
        "inventory": str(args.inventory), "device": torch.cuda.get_device_name(args.device)
        if args.device.startswith("cuda") else "cpu",
        "torch": torch.__version__, "traced_ops": report.traced_ops, "complete": report.complete,
        "unmapped": list(report.unmapped), "unused_entries": list(report.unused_entries),
    }, indent=2))
    return 0 if report.complete else 1


if __name__ == "__main__":
    sys.exit(main())
