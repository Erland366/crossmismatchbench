"""List the GPU kernels each inventory entry launches in one real forward.

    python scripts/profile_kernels.py --model-path <dir> --sites sites/llama-3.1-8b.yaml \
        --inventory inventories/llama-3.1-8b/hf-mi210.yaml --attn eager --device cuda:0 \
        --out inventories/llama-3.1-8b/hf-mi210.kernels.json

Kernels depend on shapes, so the report records the token count it was made with.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from crossmismatchbench.executor import environment
from crossmismatchbench.hf import profile_kernels
from crossmismatchbench.inventory import load_inventory
from crossmismatchbench.sites import load_site_list


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, type=Path)
    ap.add_argument("--sites", required=True, type=Path)
    ap.add_argument("--inventory", required=True, type=Path)
    ap.add_argument("--attn", required=True)
    ap.add_argument("--experts")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    sites = load_site_list(args.sites)
    inv = load_inventory(args.inventory, sites.n_layers)
    extra = {"experts_implementation": args.experts} if args.experts else {}
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16,
                                                 attn_implementation=args.attn, **extra).to(args.device).eval()
    ids = torch.randint(0, model.config.vocab_size, (1, args.tokens), generator=torch.Generator().manual_seed(0))
    ids = ids.to(args.device)
    model(input_ids=ids, use_cache=False)  # warm-up so autotuned or lazily built kernels are settled
    kernels = profile_kernels(model, inv, ids)
    layer0 = {k: v for k, v in kernels.items() if ".layers.0." in k or ".layers." not in k}
    args.out.write_text(json.dumps({
        "inventory": str(args.inventory), "attn": args.attn, "experts": args.experts, "tokens": args.tokens,
        "environment": environment(), "kernels": kernels,
    }, indent=1))
    for k, v in layer0.items():
        print(k, "->", v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
