"""Run one workload for one model on one stack and write its RunRecord (E4/E5).

Usage (score mode on reference continuations, capturing all steps on 2 probe prompts):
    python scripts/run_workload.py --run-dir runs/<id> --role target \
        --model-path <snapshot dir> --model-id unsloth/Llama-3.1-8B-Instruct --revision <hash> \
        --vendor amd --device-name MI210 --generation gen-a \
        --component gemm=hipBLASLt:<ver>:cuBLASLt --component model_impl=hf:5.13.0 --component attention=eager:2.7.1 \
        --setting dtype=bf16 --setting batch_size=1 --setting kv_cache=false \
        --workload-name smoke --track training --mode score --prompts prompts.json \
        --continuations-from runs/<reference run> --probe-prompts 2 --logit-prompts 64 --capture-steps all \
        --sites sites/llama-3.1-8b.yaml --inventory inventories/llama-3.1-8b/hf-mi210.yaml

A prompts file is a JSON list of {"id", "input_ids"}, {"id", "text"} or
{"id", "messages"}. "text" is tokenized with add_special_tokens=True and no chat
template (MMLU/ARC, Q59); "messages" goes through the tokenizer's chat template
with the generation prompt added (GSM8K, MATH, HumanEval, safety, Q59). The
token ids actually used are written to inputs.json. Every stack component and
setting is given explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from crossmismatchbench.executor import (
    HFExecutor,
    PromptInput,
    apply_reduced_precision_reduction_flags,
    environment,
    load_model,
)
from crossmismatchbench.inventory import load_inventory
from crossmismatchbench.levels import Track, Vendor
from crossmismatchbench.model import ModelSpec
from crossmismatchbench.record import RunRecord, RunRole, write_record
from crossmismatchbench.sites import load_site_list
from crossmismatchbench.stack import Component, Stack
from crossmismatchbench.workload import Capture, InputSet, Mode, Workload


def parse_component(spec: str) -> Component:
    """role=name:version[:counterpart_of]"""
    role, rest = spec.split("=", 1)
    parts = rest.split(":")
    if len(parts) not in (2, 3):
        raise SystemExit(f"--component {spec!r}: expected role=name:version[:counterpart_of]")
    return Component(role, parts[0], parts[1], parts[2] if len(parts) == 3 else None)


def load_prompts(path: Path, tokenizer, continuations: dict[str, list[int]] | None) -> list[PromptInput]:
    raw = json.loads(path.read_text())
    out = []
    for p in raw:
        given = [k for k in ("input_ids", "text", "messages") if k in p]
        if len(given) != 1:
            raise SystemExit(f"prompt {p.get('id')!r} must have exactly one of input_ids, text, messages; got {given}")
        if "input_ids" in p:
            ids = p["input_ids"]
        elif "text" in p:
            ids = tokenizer(p["text"], add_special_tokens=True)["input_ids"]
        else:
            ids = tokenizer.apply_chat_template(p["messages"], add_generation_prompt=True, tokenize=True,
                                                return_dict=True)["input_ids"]
        cont = ()
        if continuations is not None:
            if p["id"] not in continuations:
                raise SystemExit(f"no continuation for prompt {p['id']!r}")
            cont = tuple(continuations[p["id"]])
        out.append(PromptInput(p["id"], tuple(ids), cont))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--role", required=True, choices=[r.value for r in RunRole])
    ap.add_argument("--model-path", required=True, type=Path)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--vendor", required=True, choices=[v.value for v in Vendor])
    ap.add_argument("--device-name", required=True)
    ap.add_argument("--generation", required=True)
    ap.add_argument("--component", action="append", default=[], help="role=name:version[:counterpart_of]")
    ap.add_argument("--setting", action="append", default=[], help="key=value")
    ap.add_argument("--workload-name", required=True)
    ap.add_argument("--track", required=True, choices=[t.value for t in Track])
    ap.add_argument("--mode", required=True, choices=[m.value for m in Mode])
    ap.add_argument("--prompts", required=True, type=Path)
    ap.add_argument("--continuations-from", type=Path, help="run dir whose tokens.json gives score-mode continuations")
    ap.add_argument("--max-new-tokens", type=int, default=0)
    ap.add_argument("--top-k-saved", type=int, default=20)
    ap.add_argument("--probe-prompts", type=int, default=0, help="prompts with step captures")
    ap.add_argument("--logit-prompts", type=int, required=True, help="prompts with full-vocabulary logits (Q55)")
    ap.add_argument("--capture-steps", default="none", help="none | all | comma-separated step ids")
    ap.add_argument("--sites", type=Path)
    ap.add_argument("--inventory", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--bf16-reduced-precision-reduction",
        choices=["default", "true", "false"],
        default="default",
        help="Diagnostic-only override for torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction "
        "(default: untouched out-of-the-box behavior).",
    )
    ap.add_argument(
        "--fp16-reduced-precision-reduction",
        choices=["default", "true", "false"],
        default="default",
        help="Diagnostic-only override for torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction "
        "(default: untouched out-of-the-box behavior).",
    )
    args = ap.parse_args()

    bf16_rpr = (
        None
        if args.bf16_reduced_precision_reduction == "default"
        else args.bf16_reduced_precision_reduction == "true"
    )
    fp16_rpr = (
        None
        if args.fp16_reduced_precision_reduction == "default"
        else args.fp16_reduced_precision_reduction == "true"
    )
    apply_reduced_precision_reduction_flags(bf16=bf16_rpr, fp16=fp16_rpr)

    settings = dict(s.split("=", 1) for s in args.setting)
    stack = Stack(Vendor(args.vendor), args.device_name, args.generation,
                  tuple(parse_component(c) for c in args.component), settings)
    mode = Mode(args.mode)
    model_spec = ModelSpec(args.model_id, args.revision)
    model = load_model(args.model_path, settings, args.device, stack.components)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path)
    conts = None
    if mode is Mode.SCORE:
        if args.continuations_from is None:
            raise SystemExit("score mode needs --continuations-from")
        conts = json.loads((args.continuations_from / "tokens.json").read_text())
    prompts = load_prompts(args.prompts, tok, conts)
    prompt_hash = hashlib.sha256(args.prompts.read_bytes()).hexdigest()
    manifest_path = Path(f"{args.prompts}.manifest.json")
    if manifest_path.exists():  # written by build_prompts.py: record the dataset, not just the file
        man = json.loads(manifest_path.read_text())
        if man["n"] != len(prompts):
            raise SystemExit(f"{manifest_path} lists {man['n']} prompts, the file has {len(prompts)}")
        inputs = InputSet(man["dataset"], man["revision"], man["file"], len(prompts), "unspecified", man["seed"])
    else:
        inputs = InputSet(str(args.prompts), prompt_hash[:16], "file", len(prompts), "unspecified")
    workload = Workload(args.workload_name, Track(args.track), mode, inputs,
                        max_new_tokens=args.max_new_tokens, top_k_saved=args.top_k_saved)
    steps = {"none": (), "all": None}.get(args.capture_steps, tuple(args.capture_steps.split(",")))
    inventory = None
    if steps != ():
        if not (args.sites and args.inventory):
            raise SystemExit("step capture needs --sites and --inventory")
        sites = load_site_list(args.sites)
        inventory = load_inventory(args.inventory, sites.n_layers)
        inventory.validate_against(sites)
    capture = Capture(probe_prompts=args.probe_prompts, steps=steps, logit_prompts=args.logit_prompts)

    started = datetime.now(timezone.utc).isoformat()
    outputs = HFExecutor(model, settings, inventory, stack.components).run(workload, prompts, capture, args.run_dir)
    env = environment()
    env["blas_backend"] = str(torch.backends.cuda.preferred_blas_library())
    if bf16_rpr is not None:
        env["diagnostic_bf16_reduced_precision_reduction_override"] = "true" if bf16_rpr else "false"
    if fp16_rpr is not None:
        env["diagnostic_fp16_reduced_precision_reduction_override"] = "true" if fp16_rpr else "false"
    env.update({"prompts_sha256": prompt_hash, "prompts_file": str(args.prompts), "finished_at": datetime.now(timezone.utc).isoformat(),
                "sites": str(args.sites or ""), "inventory": str(args.inventory or ""),
                "continuations_from": str(args.continuations_from or "")})
    record = RunRecord(run_id=args.run_dir.name, role=RunRole(args.role), created_at=started, model=model_spec,
                       stack=stack, workload=workload, capture=capture, swaps=(), environment=env, outputs=outputs)
    write_record(record, args.run_dir / "record.json")
    print(f"wrote {args.run_dir / 'record.json'} ({len(prompts)} prompts, peak memory "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)" if torch.cuda.is_available() else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
