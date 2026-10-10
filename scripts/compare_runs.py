"""Compare a target run with a reference run and write a ComparisonRecord (E5/E6).

Usage:
    python scripts/compare_runs.py --reference runs/<ref> --target runs/<tgt> --kind matched \
        [--cross-generation] [--sites sites/llama-3.1-8b.yaml \
         --reference-inventory <yaml> --target-inventory <yaml>] --out comparisons/<id>.json

--kind matched      a cross-vendor matched pair (validated, ADR 0006/0007/0009)
--kind self_repeat  the same stack run twice: a noise floor
--kind calibration  same vendor, different stacks (needs --purpose)

Families on the probe prompts (full logits) follow the ICLR code; "recorded top-K"
counts use the executors' own top-K over every position. Site mismatch here is
accumulated only; local mismatch needs a replay on the target device.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from safetensors.torch import load_file

from crossmismatchbench.drilldown import site_report
from crossmismatchbench.inventory import compared_sites, load_inventory
from crossmismatchbench.metrics import family_results, logit_case_stats, rollout_stats, summarize, topk_case_stats
from crossmismatchbench.record import ComparisonRecord, read_record, write_record
from crossmismatchbench.sites import load_site_list
from crossmismatchbench.stack import CalibrationPair, MatchedPair, stack_from_dict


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

    rr, tr = read_record(args.reference / "record.json"), read_record(args.target / "record.json")
    rs, ts = stack_from_dict(rr["stack"]), stack_from_dict(tr["stack"])
    labels: list[str] = []
    if args.kind == "matched":
        labels = MatchedPair(rs, ts, cross_generation=args.cross_generation).labels()
    elif args.kind == "calibration":
        CalibrationPair(rs, ts, args.purpose)
        labels = [f"calibration: {args.purpose}"]
    elif rr["stack"] != tr["stack"]:
        raise SystemExit("self_repeat needs identical stacks")
    if rr["model"] != tr["model"] or rr["workload"] != tr["workload"]:
        raise SystemExit("reference and target ran different models or workloads")

    summary: dict[str, object] = {"labels": labels, "kind": args.kind}
    ref_top, tgt_top = load_file(str(args.reference / "top_k.safetensors")), load_file(str(args.target / "top_k.safetensors"))
    prompts = sorted({k.rsplit("/", 1)[0] for k in ref_top})
    if prompts != sorted({k.rsplit("/", 1)[0] for k in tgt_top}):
        raise SystemExit("runs cover different prompts")
    per_topk = {p: topk_case_stats(ref_top[f"{p}/indices"], tgt_top[f"{p}/indices"]) for p in prompts}
    summary["recorded_top_k"] = summarize(per_topk, boot=args.boot)

    rollouts = None
    if (args.reference / "tokens.json").exists() and (args.target / "tokens.json").exists():
        rt, tt = json.loads((args.reference / "tokens.json").read_text()), json.loads((args.target / "tokens.json").read_text())
        rollouts = {p: rollout_stats(rt[p], tt[p]) for p in rt}

    families = ()
    if (args.reference / "probe_logits.safetensors").exists() and (args.target / "probe_logits.safetensors").exists():
        rl, tl = load_file(str(args.reference / "probe_logits.safetensors")), load_file(str(args.target / "probe_logits.safetensors"))
        if sorted(rl) != sorted(tl):
            raise SystemExit("probe prompts differ between runs")
        per = {p: logit_case_stats(rl[p], tl[p]) for p in rl}
        summary["probe"] = summarize(per, rollouts=rollouts, boot=args.boot)
        families = family_results(summary["probe"])
    elif rollouts:
        summary["rollouts"] = summarize(per_topk, rollouts=rollouts, boot=args.boot)

    drill = []
    rc, tc = args.reference / "captures", args.target / "captures"
    if rc.is_dir() and tc.is_dir() and args.sites:
        sites = load_site_list(args.sites)
        cs = compared_sites(sites, load_inventory(args.reference_inventory, sites.n_layers),
                            load_inventory(args.target_inventory, sites.n_layers))
        for f in sorted(rc.glob("*.safetensors")):
            rows = site_report(sites, cs, load_file(str(f)), load_file(str(tc / f.name)))
            drill += [r for r in rows]
            summary.setdefault("sites", {})[f.stem] = {
                f"{r.site}/{r.kind.value}": r.values for r in rows
            }

    rec = ComparisonRecord(comparison_id=args.out.stem, reference_run=rr["run_id"], target_run=tr["run_id"],
                           approximations=tuple(labels), families=families, drilldown=tuple(drill))
    write_record(rec, args.out)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    top = summary.get("probe") or summary["recorded_top_k"]
    print(json.dumps({k: v for k, v in top.items() if not isinstance(v, list)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
