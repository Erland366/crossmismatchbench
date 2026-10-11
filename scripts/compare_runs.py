"""Compare a target run with a reference run and write a ComparisonRecord (E5/E6).

Usage:
    python scripts/compare_runs.py --reference runs/<ref> --target runs/<tgt> --kind matched \
        [--cross-generation] [--sites sites/llama-3.1-8b.yaml \
         --reference-inventory <yaml> --target-inventory <yaml>] --out comparisons/<id>.json

--kind matched      a cross-vendor matched pair (validated, ADR 0006/0007/0009)
--kind self_repeat  the same stack run twice: a noise floor
--kind calibration  same vendor, different stacks (needs --purpose)

What is computed depends on the mode, following the ICLR definitions:
- generate runs: token agreement (rollouts) only. Each side followed its own
  continuation, so logits and top-K are not on the same inputs.
- score runs (both sides on the same token ids, checked): recorded top-K over
  every position (each side's native argmax and top-5), the logit families on
  the probe prompts' full logits, router agreement from the captured router
  logits and selections, and accumulated mismatch at every compared site.
Local mismatch needs a replay on the target device (scripts/replay_local.py).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from crossmismatchbench.drilldown import site_report
from crossmismatchbench.inventory import compared_sites, load_inventory
from crossmismatchbench.levels import Level
from crossmismatchbench.metrics import (FamilyResult, MetricFamily, family_results, logit_case_stats, rollout_stats,
                                        router_case_stats, summarize, task_stats, topk_case_stats)
from crossmismatchbench.record import ComparisonRecord, read_record, validate_pair, write_record
from crossmismatchbench.sites import load_site_list


def router_tensors(caps: dict[str, torch.Tensor], n_layers: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    keys = [f"L{i}.moe.router_logits" for i in range(n_layers)]
    if not all(k in caps for k in keys):
        return None
    logits = torch.stack([caps[k] for k in keys])
    chosen = torch.stack([caps[f"L{i}.moe.route_experts"] for i in range(n_layers)])
    return logits, chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--target", required=True, type=Path)
    ap.add_argument("--kind", required=True, choices=["matched", "self_repeat", "calibration"])
    ap.add_argument("--cross-generation", action="store_true")
    ap.add_argument("--purpose", default="")
    ap.add_argument("--sites", type=Path)
    ap.add_argument("--reference-inventory", type=Path)
    ap.add_argument("--target-inventory", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    rr, tr = read_record(args.reference / "record.json"), read_record(args.target / "record.json")
    labels = validate_pair(rr, tr, args.kind, args.cross_generation, args.purpose)
    ri = json.loads((args.reference / "inputs.json").read_text())
    ti = json.loads((args.target / "inputs.json").read_text())
    if ri["mode"] != ti["mode"]:
        raise SystemExit("runs are in different modes")
    summary: dict[str, object] = {"labels": labels, "kind": args.kind, "mode": ri["mode"]}
    families: tuple = ()
    drill: list = []

    if ri["mode"] == "generate":
        if ri["inputs"] != ti["inputs"]:
            raise SystemExit("generate runs started from different prompt tokens")
        rt, tt = json.loads((args.reference / "tokens.json").read_text()), json.loads((args.target / "tokens.json").read_text())
        rollouts = {p: rollout_stats(rt[p], tt[p]) for p in rt}
        eq = [r["equal"] for r in rollouts.values()]
        firsts = sorted(r["first_divergence"] for r in rollouts.values())
        median = (firsts[(len(firsts) - 1) // 2] + firsts[len(firsts) // 2]) / 2
        summary["rollouts"] = {"rollout_equal": sum(eq), "rollout_cases": len(eq), "rollout_equal_frac": sum(eq) / len(eq),
                               "rollout_median_first_divergence": median, "per_prompt": rollouts}
        families = (FamilyResult(MetricFamily.TOKENS, Level.L5_WORKLOAD,
                                 {k: float(v) for k, v in summary["rollouts"].items() if k != "per_prompt"}),)
        summary["note"] = "generate mode: only token agreement; logit and top-K families need score runs"
    else:
        if ri["inputs"] != ti["inputs"]:
            bad = sorted(p for p in set(ri["inputs"]) | set(ti["inputs"]) if ri["inputs"].get(p) != ti["inputs"].get(p))
            raise SystemExit(f"score runs ran on different token ids for {len(bad)} prompts, e.g. {bad[:3]}")
        ref_top, tgt_top = load_file(str(args.reference / "top_k.safetensors")), load_file(str(args.target / "top_k.safetensors"))
        prompts = sorted({k.rsplit("/", 1)[0] for k in ref_top})
        per_topk = {p: topk_case_stats(ref_top[f"{p}/argmax"], tgt_top[f"{p}/argmax"], ref_top[f"{p}/top5"],
                                       tgt_top[f"{p}/top5"]) for p in prompts}
        summary["recorded_top_k"] = summarize(per_topk, boot=args.boot)
        rec_top = {f"recorded_{k}": float(v) for k, v in summary["recorded_top_k"].items()
                   if isinstance(v, (int, float)) and k not in ("cases",)}
        rp, tp = args.reference / "probe_logits.safetensors", args.target / "probe_logits.safetensors"
        if rp.exists() != tp.exists():
            raise SystemExit("only one run saved probe logits")
        if rp.exists():
            rl, tl = load_file(str(rp)), load_file(str(tp))
            if sorted(rl) != sorted(tl):
                raise SystemExit("probe prompts differ between runs")
            summary["probe"] = summarize({p: logit_case_stats(rl[p], tl[p]) for p in rl}, boot=args.boot)
            families = family_results(summary["probe"])
        families = tuple(families) + (FamilyResult(MetricFamily.TOP_K, Level.L4_LOGITS, rec_top),)
        rc, tc = args.reference / "captures", args.target / "captures"
        has = lambda d: d.is_dir() and any(d.glob("*.safetensors"))
        if has(rc) != has(tc):
            raise SystemExit("only one run has step captures")
        if has(rc):
            if not (args.sites and args.reference_inventory and args.target_inventory):
                raise SystemExit("runs have step captures: pass --sites and both inventories")
            sites = load_site_list(args.sites)
            cs = compared_sites(sites, load_inventory(args.reference_inventory, sites.n_layers),
                                load_inventory(args.target_inventory, sites.n_layers))
            per_router = {}
            for f in sorted(rc.glob("*.safetensors")):
                rcap, tcap = load_file(str(f)), load_file(str(tc / f.name))
                rows = site_report(sites, cs, rcap, tcap)
                drill += rows
                summary.setdefault("sites", {})[f.stem] = {f"{r.site}/{r.kind.value}": r.values for r in rows}
                rt_, tt_ = router_tensors(rcap, sites.n_layers), router_tensors(tcap, sites.n_layers)
                if rt_ is not None and tt_ is not None:
                    per_router[f.stem] = router_case_stats(rt_[0], tt_[0], rt_[1], tt_[1])
            if per_router:
                summary["router"] = summarize(per_router, boot=args.boot)

    rs, ts = args.reference / "task_scores.json", args.target / "task_scores.json"
    if rs.exists() != ts.exists():
        raise SystemExit("only one run has task_scores.json (scripts/score_tasks.py)")
    if rs.exists():
        rsc, tsc = json.loads(rs.read_text()), json.loads(ts.read_text())
        if sorted(rsc) != sorted(tsc):
            raise SystemExit("task scores cover different prompts")
        ids = sorted(rsc)
        st = task_stats([rsc[i]["correct"] for i in ids], [tsc[i]["correct"] for i in ids])
        summary["task"] = {**dataclasses.asdict(st), "flipped": [i for i in ids if rsc[i]["correct"] != tsc[i]["correct"]]}
        families = tuple(families) + (FamilyResult(MetricFamily.TASK, Level.L5_WORKLOAD,
                                                   {k: float(v) for k, v in dataclasses.asdict(st).items()}),)

    router = {k: float(v) for k, v in summary.get("router", {}).items() if isinstance(v, (int, float))}
    rec = ComparisonRecord(comparison_id=args.out.stem, reference_run=rr["run_id"], target_run=tr["run_id"],
                           approximations=tuple(labels), families=families, drilldown=tuple(drill), router=router)
    write_record(rec, args.out)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    head = summary.get("probe") or summary.get("recorded_top_k") or summary.get("rollouts")
    print(json.dumps({k: v for k, v in head.items() if not isinstance(v, (list, dict))}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
