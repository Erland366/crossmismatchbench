"""Run a swap path on the target side against one recorded reference run (E12, ADR 0002).

Starting from a target stack, each swap step changes target components only
(Side.TARGET). After every step the target is re-run in score mode on exactly the
reference's token ids, and a run directory plus RunRecord are written for it, so
compare_runs.py and replay_local.py can attribute the change to that step. Swaps
that change shared settings (Side.BOTH) need a new reference run on the
reference hardware, so they raise here.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .executor import HFExecutor, PromptInput, environment
from .inventory import OperatorInventory
from .levels import Level, Side, Track
from .model import ModelSpec
from .record import RunRecord, RunRole, read_record, write_record
from .stack import Component, Stack, stack_from_dict
from .swap import Swap, SwapKind
from .workload import Capture, InputSet, Mode, Workload


def load_swaps(path: Path) -> list[Swap]:
    """Swaps from JSON: [{"name", "kind", "side", "levels": [...], "components": [{role, name, version,
    counterpart_of?, approximate?, note?}], "settings": {}}]."""
    out = []
    for d in json.loads(Path(path).read_text()):
        comps = tuple(Component(c["role"], c["name"], c["version"], c.get("counterpart_of"),
                                bool(c.get("approximate", False)), c.get("note", "")) for c in d.get("components", []))
        out.append(Swap(d["name"], SwapKind(d["kind"]), Side(d["side"]), tuple(Level(x) for x in d["levels"]),
                        comps, d.get("settings", {})))
    return out


def reference_prompts(reference_run: Path) -> list[PromptInput]:
    """The exact prompts and continuations a reference score run used (from its
    inputs.json and the generate run it was continued from)."""
    rec = read_record(reference_run / "record.json")
    if rec["workload"]["mode"] != "score":
        raise ValueError("a swap path is measured in score mode; the reference must be a score run")
    inputs = json.loads((reference_run / "inputs.json").read_text())["inputs"]
    cont_dir = Path(rec["environment"]["continuations_from"])
    conts = json.loads((cont_dir / "tokens.json").read_text())
    prompts = []
    for pid, ids in inputs.items():
        c = conts[pid]
        if ids[len(ids) - len(c):] != c:
            raise ValueError(f"{pid}: reference inputs do not end with the recorded continuation")
        prompts.append(PromptInput(pid, tuple(ids[: len(ids) - len(c)]), tuple(c)))
    return prompts


def apply_target_swap(stack: Stack, swap: Swap) -> Stack:
    if swap.side is not Side.TARGET:
        raise ValueError(f"swap {swap.name!r} changes shared settings; it needs a new reference run")
    by_role = {c.role: c for c in stack.components}
    by_role.update({c.role: c for c in swap.components})
    return replace(stack, components=tuple(by_role.values()))


def run_swap_path(
    reference_run: Path,
    start: Stack,
    swaps: Sequence[Swap],
    load_model: Callable[[Stack], Any],
    inventory: OperatorInventory | None,
    capture: Capture,
    out_dir: Path,
) -> list[Path]:
    """Run step 0 (the start stack) and one run per swap; returns the run directories.
    `load_model(stack)` must return a freshly loaded model for that stack's settings,
    since some components (FP8 linears) change the model in place."""
    rec = read_record(reference_run / "record.json")
    w = rec["workload"]
    workload = Workload(w["name"], Track(w["track"]), Mode(w["mode"]), InputSet(**w["inputs"]),
                        max_new_tokens=w["max_new_tokens"], top_k_saved=w["top_k_saved"])
    m = rec["model"]
    model_spec = ModelSpec(m["hf_id"], m["revision"], m.get("family"))
    prompts = reference_prompts(reference_run)
    out_dir = Path(out_dir)
    stacks = [start]
    for s in swaps:
        stacks.append(apply_target_swap(stacks[-1], s))
    runs = []
    for k, stack in enumerate(stacks):
        run_dir = out_dir / f"step{k:02d}"
        model = load_model(stack)
        started = datetime.now(timezone.utc).isoformat()
        outputs = HFExecutor(model, dict(stack.settings), inventory, stack.components).run(workload, prompts, capture,
                                                                                            run_dir)
        env = environment()
        env.update({"continuations_from": rec["environment"]["continuations_from"],
                    "reference_run": str(reference_run), "swap_path_step": str(k)})
        record = RunRecord(run_dir.name, RunRole.TARGET, started, model_spec, stack, workload, capture,
                           tuple(swaps[:k]), env, outputs)
        write_record(record, run_dir / "record.json")
        runs.append(run_dir)
    return runs


def stack_of(run_dir: Path) -> Stack:
    return stack_from_dict(read_record(Path(run_dir) / "record.json")["stack"])
