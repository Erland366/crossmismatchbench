"""CPU-only comparison engine for recorded CrossMismatchBench vLLM runs.

Compares two vLLM run bundles produced on reference (NVIDIA) and target
(e.g. AMD) stacks, or same-vendor self-repeat / calibration pairs, using pure
Python, NumPy, and safetensors without requiring CUDA or vLLM.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..levels import Level
from ..record import ComparisonRecord, write_record
from . import report
from .schema import (
    TOP_K_PAD_ID,
    load_run_bundle,
    load_topk_safetensors,
    safe_key,
)

WORKLOAD_SETTINGS: tuple[str, ...] = (
    "dtype",
    "max_num_seqs",
    "enforce_eager",
    "enable_prefix_caching",
    "seed",
    "temperature",
)

STACK_DIFF_FIELDS: tuple[str, ...] = (
    "vendor",
    "device",
    "generation",
    "vllm",
    "vllm_commit",
    "attention",
    "torch",
    "triton",
    "transformers",
    "cuda_or_hip",
    "driver",
    "dtype",
    "batching",
    "max_num_seqs",
    "enforce_eager",
    "enable_prefix_caching",
    "max_model_len",
    "seed",
    "bf16_reduced_precision_reduction",
    "fp16_reduced_precision_reduction",
    "vllm_env",
)

VALID_KINDS: tuple[str, ...] = ("auto", "matched", "self_repeat", "calibration")


def _norm_setting(key: str, val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return "true" if val else "false"
    s = str(val).strip()
    if s == "":
        return None
    low = s.lower()
    if low in ("true", "false"):
        return low
    if key == "temperature":
        try:
            return f"{float(s):g}"
        except ValueError:
            return s
    return s


def _components_by_role(stack: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    for comp in stack.get("components", ()):
        role = str(comp.get("role", ""))
        if role:
            out[role] = comp
    return out


def _clean_env_val(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if s.lower() in ("none", "null"):
        return ""
    return s


def _format_vllm_env(raw: Any) -> str:
    if raw is None or raw == "" or raw == {}:
        return ""
    if isinstance(raw, Mapping):
        if not raw:
            return ""
        return ", ".join(f"{k}={raw[k]}" for k in sorted(raw))
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s == "{}" or s.lower() == "none":
            return ""
        try:
            parsed = json.loads(s)
            if isinstance(parsed, Mapping):
                if not parsed:
                    return ""
                return ", ".join(f"{k}={parsed[k]}" for k in sorted(parsed))
        except json.JSONDecodeError:
            pass
        return s
    return str(raw)


def _extract_attention_name(rec: Mapping[str, Any]) -> str:
    stack = rec.get("stack", {})
    comps = _components_by_role(stack)
    if "attention" in comps and comps["attention"].get("name"):
        return str(comps["attention"]["name"])
    settings = stack.get("settings", {})
    if settings.get("attention"):
        return str(settings["attention"])
    env = rec.get("environment", {})
    if env.get("attention_backend"):
        return str(env["attention_backend"])
    if env.get("attention"):
        return str(env["attention"])
    return ""


def _extract_vllm_commit(rec: Mapping[str, Any]) -> str:
    env = rec.get("environment", {})
    for key in ("vllm_commit", "vllm_git_commit"):
        val = _clean_env_val(env.get(key))
        if val and val.lower() not in ("unknown", "n/a"):
            return val
    return ""


def _extract_stack_field(rec: Mapping[str, Any], field: str) -> str:
    stack = rec.get("stack", {})
    comps = _components_by_role(stack)
    settings = stack.get("settings", {})
    env = rec.get("environment", {})

    if field in ("vendor", "device", "generation"):
        return _clean_env_val(stack.get(field))
    if field == "vllm":
        v = _clean_env_val(env.get("vllm") or env.get("vllm_version"))
        if v:
            return v
        for role in ("vllm", "serving"):
            if role in comps:
                ver = _clean_env_val(comps[role].get("version"))
                if ver:
                    return ver
        return ""
    if field == "vllm_commit":
        return _extract_vllm_commit(rec)
    if field == "attention":
        if "attention" in comps:
            name = _clean_env_val(comps["attention"].get("name"))
            ver = _clean_env_val(comps["attention"].get("version"))
            if name and ver and ver.lower() not in ("unknown", name.lower()):
                return f"{name} ({ver})"
            return name
        return _extract_attention_name(rec)
    if field in ("torch", "triton", "transformers"):
        v = _clean_env_val(env.get(field) or env.get(f"{field}_version"))
        if v:
            return v
        if field in comps:
            return _clean_env_val(comps[field].get("version"))
        return ""
    if field == "cuda_or_hip":
        direct = _clean_env_val(env.get("cuda_or_hip"))
        if direct:
            return direct
        hip = _clean_env_val(env.get("hip") or env.get("rocm"))
        if hip:
            return f"HIP {hip}" if not hip.upper().startswith(("HIP", "ROCM")) else hip
        cuda = _clean_env_val(env.get("cuda"))
        if cuda:
            return f"CUDA {cuda}" if not cuda.upper().startswith("CUDA") else cuda
        return ""
    if field == "driver":
        return _clean_env_val(env.get("driver") or env.get("driver_version"))
    if field in (
        "dtype",
        "batching",
        "max_num_seqs",
        "enforce_eager",
        "enable_prefix_caching",
        "max_model_len",
        "seed",
    ):
        val = settings.get(field)
        return "" if val is None else str(val)
    if field in ("bf16_reduced_precision_reduction", "fp16_reduced_precision_reduction"):
        val = settings.get(field)
        if val is not None:
            return str(val)
        return _clean_env_val(env.get(field))
    if field == "vllm_env":
        return _format_vllm_env(env.get("vllm_env") or env.get("vllm_env_json"))
    return ""


def _build_stack_diff(ref_rec: Mapping[str, Any], tgt_rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for field in STACK_DIFF_FIELDS:
        r_val = _extract_stack_field(ref_rec, field)
        t_val = _extract_stack_field(tgt_rec, field)
        same = _norm_setting(field, r_val) == _norm_setting(field, t_val)
        rows.append(
            {
                "field": field,
                "reference": r_val,
                "target": t_val,
                "same": same,
            }
        )
    return rows


def _norm_components(stack: Mapping[str, Any]) -> dict[str, tuple[str, str, str | None, bool, str]]:
    out: dict[str, tuple[str, str, str | None, bool, str]] = {}
    for comp in stack.get("components", ()):
        role = str(comp["role"])
        out[role] = (
            str(comp.get("name", "")),
            str(comp.get("version", "")),
            None if comp.get("counterpart_of") is None else str(comp["counterpart_of"]),
            bool(comp.get("approximate", False)),
            str(comp.get("note", "")),
        )
    return out


def _describe_stack_differences(ref_stack: Mapping[str, Any], tgt_stack: Mapping[str, Any]) -> list[str]:
    diffs: list[str] = []
    r_dev, t_dev = str(ref_stack.get("device", "")), str(tgt_stack.get("device", ""))
    if r_dev != t_dev:
        diffs.append(f"device {r_dev} vs {t_dev}")
    r_gen, t_gen = str(ref_stack.get("generation", "")), str(tgt_stack.get("generation", ""))
    if r_gen != t_gen:
        diffs.append(f"generation {r_gen} vs {t_gen}")

    r_comps = _components_by_role(ref_stack)
    t_comps = _components_by_role(tgt_stack)
    for role in sorted(set(r_comps) | set(t_comps)):
        rc = r_comps.get(role)
        tc = t_comps.get(role)
        r_sig = None if rc is None else (str(rc.get("name", "")), str(rc.get("version", "")))
        t_sig = None if tc is None else (str(tc.get("name", "")), str(tc.get("version", "")))
        if r_sig != t_sig:
            r_str = "<missing>" if rc is None else f"{rc.get('name', '')}:{rc.get('version', '')}".rstrip(":")
            t_str = "<missing>" if tc is None else f"{tc.get('name', '')}:{tc.get('version', '')}".rstrip(":")
            diffs.append(f"{role} {r_str} vs {t_str}")

    r_set = ref_stack.get("settings", {})
    t_set = tgt_stack.get("settings", {})
    for key in sorted(set(r_set) | set(t_set)):
        if _norm_setting(key, r_set.get(key)) != _norm_setting(key, t_set.get(key)):
            diffs.append(f"{key} {r_set.get(key)!r} vs {t_set.get(key)!r}")
    return diffs


def classify_pair(
    ref_rec: Mapping[str, Any],
    tgt_rec: Mapping[str, Any],
    kind: str = "auto",
) -> dict[str, Any]:
    """Classify and validate a reference/target vLLM run pair.

    Returns `{"kind": str, "labels": list[str], "stack_diff": list[dict]}`.
    Raises `ValueError` on self-comparison, mismatched models, invalid kind,
    non-NVIDIA reference on cross-vendor runs (ADR 0007), or differing
    workload-defining settings on matched cross-vendor pairs.
    """
    if kind not in VALID_KINDS:
        raise ValueError(f"unknown comparison kind {kind!r}; expected one of {VALID_KINDS}")

    if ref_rec["run_id"] == tgt_rec["run_id"] and ref_rec["created_at"] == tgt_rec["created_at"]:
        raise ValueError(
            f"a run cannot be compared with itself (run_id={ref_rec['run_id']!r}, created_at={ref_rec['created_at']!r})"
        )

    if ref_rec["model"] != tgt_rec["model"]:
        raise ValueError(
            f"reference and target ran different models: {ref_rec['model']!r} vs {tgt_rec['model']!r}"
        )

    ref_stack = ref_rec["stack"]
    tgt_stack = tgt_rec["stack"]
    ref_vendor = str(ref_stack["vendor"]).lower()
    tgt_vendor = str(tgt_stack["vendor"]).lower()
    ref_dev = str(ref_stack.get("device", ""))
    tgt_dev = str(tgt_stack.get("device", ""))
    ref_gen = str(ref_stack.get("generation", ""))
    tgt_gen = str(tgt_stack.get("generation", ""))

    ref_settings = ref_stack.get("settings", {})
    tgt_settings = tgt_stack.get("settings", {})

    workload_diffs: list[str] = []
    for key in WORKLOAD_SETTINGS:
        rv = _norm_setting(key, ref_settings.get(key))
        tv = _norm_setting(key, tgt_settings.get(key))
        if rv != tv:
            workload_diffs.append(f"{key} ({ref_settings.get(key)!r} vs {tgt_settings.get(key)!r})")

    all_setting_keys = set(ref_settings) | set(tgt_settings)
    same_settings = all(
        _norm_setting(k, ref_settings.get(k)) == _norm_setting(k, tgt_settings.get(k))
        for k in all_setting_keys
    )
    same_components = _norm_components(ref_stack) == _norm_components(tgt_stack)
    same_vendor = ref_vendor == tgt_vendor
    same_device = ref_dev == tgt_dev
    same_stack = same_vendor and same_device and ref_gen == tgt_gen and same_components and same_settings

    stack_diff = _build_stack_diff(ref_rec, tgt_rec)
    stack_diffs_desc = _describe_stack_differences(ref_stack, tgt_stack)

    if kind == "auto":
        if same_vendor:
            resolved_kind = "self_repeat" if same_stack else "calibration"
        else:
            resolved_kind = "matched"
    else:
        resolved_kind = kind

    labels: list[str] = []

    if resolved_kind == "self_repeat":
        if not same_vendor:
            raise ValueError(
                f"self_repeat requires identical vendor on both runs, got {ref_vendor!r} vs {tgt_vendor!r}"
            )
        if not same_stack:
            diff_text = ", ".join(stack_diffs_desc) if stack_diffs_desc else "stack metadata differs"
            raise ValueError(
                f"self_repeat requires identical device, components, and settings; differences: {diff_text}"
            )
        labels = ["self-repeat (noise floor)"]

    elif resolved_kind == "calibration":
        if not same_vendor:
            raise ValueError(
                f"calibration requires same vendor on both runs, got {ref_vendor!r} vs {tgt_vendor!r}"
            )
        if stack_diffs_desc:
            diff_desc = ", ".join(stack_diffs_desc)
        else:
            env_diffs = [
                f"{row['field']} {row['reference']!r} vs {row['target']!r}"
                for row in stack_diff
                if not row["same"]
            ]
            if not env_diffs:
                raise ValueError(
                    "calibration requires at least one difference in stack or settings; "
                    "runs have identical stacks (use kind='self_repeat')"
                )
            diff_desc = ", ".join(env_diffs)
        labels = [f"calibration: {diff_desc}"]

    elif resolved_kind == "matched":
        if same_vendor:
            raise ValueError(
                f"matched comparison requires different vendors, got {ref_vendor!r} vs {tgt_vendor!r}; "
                "use 'self_repeat' or 'calibration' for same-vendor runs"
            )
        if ref_vendor != "nvidia":
            raise ValueError(
                f"reference must be NVIDIA (ADR 0007: NVIDIA is the reference by definition), got {ref_vendor!r}"
            )
        if workload_diffs:
            raise ValueError(
                "workload-defining settings differ between reference and target: " + ", ".join(workload_diffs)
            )

        ref_attn = _extract_attention_name(ref_rec) or "unknown"
        tgt_attn = _extract_attention_name(tgt_rec) or "unknown"
        if ref_attn == tgt_attn:
            labels.append(f"matched attention: {ref_attn}")
        else:
            labels.append(f"approximate counterpart attention: {ref_attn} vs {tgt_attn}")

        if ref_gen != tgt_gen:
            labels.append(f"cross-generation: {ref_dev} ({ref_gen}) vs {tgt_dev} ({tgt_gen})")

        ref_commit = _extract_vllm_commit(ref_rec)
        tgt_commit = _extract_vllm_commit(tgt_rec)
        if ref_commit and tgt_commit and ref_commit != tgt_commit:
            labels.append(f"vllm commit differs: {ref_commit} vs {tgt_commit}")

        for comp in tgt_stack.get("components", ()):
            if comp.get("approximate") and comp.get("role") != "attention" and comp.get("note"):
                labels.append(f"approximate counterpart {comp['role']}: {comp['note']}")

    for side_name, rec in (("reference", ref_rec), ("target", tgt_rec)):
        rec_env = rec.get("environment") or {}
        for key, flag in (
            ("diagnostic_bf16_reduced_precision_reduction_override", "allow_bf16_reduced_precision_reduction"),
            ("diagnostic_fp16_reduced_precision_reduction_override", "allow_fp16_reduced_precision_reduction"),
        ):
            val = rec_env.get(key)
            if val not in (None, ""):
                labels.append(
                    f"diagnostic override on {side_name}: {flag}={val} (not a deployment default)"
                )

    return {
        "kind": resolved_kind,
        "labels": labels,
        "stack_diff": stack_diff,
    }


def _resolve_task_groups(
    prompt_ids: Sequence[str],
    inputs: Mapping[str, Any],
    prompts_meta: Mapping[str, Any],
) -> dict[str, str]:
    prompt_set = set(prompt_ids)
    groups: dict[str, str] = {}

    raw_groups = inputs.get("task_groups")
    if isinstance(raw_groups, Mapping):
        for pid, grp in raw_groups.items():
            if str(pid) in prompt_set and grp:
                groups[str(pid)] = str(grp)

    raw_tasks = inputs.get("tasks")
    if isinstance(raw_tasks, Mapping):
        if raw_tasks and all(k in prompt_set and isinstance(v, str) for k, v in raw_tasks.items()):
            for pid, grp in raw_tasks.items():
                groups[str(pid)] = grp
        else:
            for grp, val in raw_tasks.items():
                if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                    for pid in val:
                        if str(pid) in prompt_set:
                            groups[str(pid)] = str(grp)
                elif isinstance(val, Mapping):
                    ids = val.get("prompt_ids") or val.get("ids") or ()
                    for pid in ids:
                        if str(pid) in prompt_set:
                            groups[str(pid)] = str(grp)

    for pid in prompt_ids:
        if pid in groups:
            continue
        meta = prompts_meta.get(pid)
        if isinstance(meta, Mapping):
            grp = meta.get("task_group") or meta.get("task")
            if grp:
                groups[pid] = str(grp)
                continue
        groups[pid] = pid.split("/", 1)[0] if "/" in pid else "default"

    return groups


def _decode_token(tok_id: int, primary: Mapping[str, str], fallback: Mapping[str, str]) -> str:
    key = str(tok_id)
    if key in primary:
        return str(primary[key])
    if key in fallback:
        return str(fallback[key])
    return f"<tok:{tok_id}>"


def _extract_tokens(raw_entry: Any) -> list[int]:
    if isinstance(raw_entry, Mapping):
        seq = raw_entry.get("tokens", raw_entry.get("token_ids", ()))
        return [int(t) for t in seq]
    return [int(t) for t in raw_entry]


def _extract_finish(meta: Mapping[str, Any], raw_tok_entry: Any) -> str | None:
    if isinstance(meta, Mapping):
        for k in ("finish_reason", "finish"):
            if meta.get(k) is not None:
                return str(meta[k])
    if isinstance(raw_tok_entry, Mapping):
        for k in ("finish_reason", "finish"):
            if raw_tok_entry.get(k) is not None:
                return str(raw_tok_entry[k])
    return None


def _extract_truncated(
    meta: Mapping[str, Any],
    task_entry: Mapping[str, Any] | None,
    finish: str | None,
) -> bool:
    if isinstance(meta, Mapping) and "truncated" in meta and meta["truncated"] is not None:
        return bool(meta["truncated"])
    if isinstance(task_entry, Mapping) and "truncated" in task_entry and task_entry["truncated"] is not None:
        return bool(task_entry["truncated"])
    return finish == "length"


def _extract_top5_at_pos(
    topk_map: Mapping[str, tuple[np.ndarray, np.ndarray]] | None,
    pid: str,
    pos: int,
    primary_strs: Mapping[str, str],
    fallback_strs: Mapping[str, str],
) -> list[list[Any]] | None:
    if topk_map is None or pid not in topk_map:
        return None
    ids, lps = topk_map[pid]
    if pos < 0 or pos >= ids.shape[0]:
        return None
    k = min(5, ids.shape[1])
    out: list[list[Any]] = []
    for j in range(k):
        tid = int(ids[pos, j])
        lp = float(lps[pos, j])
        if tid == TOP_K_PAD_ID or not np.isfinite(lp):
            continue
        out.append([tid, _decode_token(tid, primary_strs, fallback_strs), lp])
    return out


def _aggregate_generate(
    pids: Sequence[str],
    gen_per_prompt: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    cases = len(pids)
    if cases == 0:
        return {
            "rollout_equal": 0,
            "rollout_cases": 0,
            "rollout_equal_frac": 0.0,
            "rollout_median_first_divergence": 0.0,
            "diverged_cases": 0,
            "diverged_median_first_divergence": None,
            "ref_truncated": 0,
            "tgt_truncated": 0,
        }
    rows = [gen_per_prompt[pid] for pid in pids]
    eq = sum(1 for r in rows if r["equal"])
    all_firsts = [r["first_divergence"] for r in rows]
    div_firsts = [r["first_divergence"] for r in rows if not r["equal"]]
    return {
        "rollout_equal": int(eq),
        "rollout_cases": int(cases),
        "rollout_equal_frac": float(eq / cases),
        "rollout_median_first_divergence": float(np.median(all_firsts)),
        "diverged_cases": int(len(div_firsts)),
        "diverged_median_first_divergence": float(np.median(div_firsts)) if div_firsts else None,
        "ref_truncated": int(sum(1 for r in rows if r["ref_truncated"])),
        "tgt_truncated": int(sum(1 for r in rows if r["tgt_truncated"])),
    }


def _aggregate_task(
    pids: Sequence[str],
    task_per_prompt: Mapping[str, Mapping[str, Any]],
    ref_task_raw: Mapping[str, Mapping[str, Any]],
    tgt_task_raw: Mapping[str, Mapping[str, Any]],
    gen_per_prompt: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any] | None:
    scored = [pid for pid in pids if pid in task_per_prompt]
    if not scored:
        return None
    n = len(scored)
    ref_corr = sum(1 for pid in scored if task_per_prompt[pid]["ref_correct"])
    tgt_corr = sum(1 for pid in scored if task_per_prompt[pid]["tgt_correct"])
    lost = sum(1 for pid in scored if task_per_prompt[pid]["flip_kind"] == "lost")
    gained = sum(1 for pid in scored if task_per_prompt[pid]["flip_kind"] == "gained")
    flipped_ids = [pid for pid in scored if task_per_prompt[pid]["flip_kind"] != "none"]

    def _is_trunc(raw: Mapping[str, Any], pid: str, side_key: str) -> bool:
        if "truncated" in raw and raw["truncated"] is not None:
            return bool(raw["truncated"])
        if gen_per_prompt is not None and pid in gen_per_prompt:
            return bool(gen_per_prompt[pid][side_key])
        return False

    ref_trunc = sum(1 for pid in scored if _is_trunc(ref_task_raw[pid], pid, "ref_truncated"))
    tgt_trunc = sum(1 for pid in scored if _is_trunc(tgt_task_raw[pid], pid, "tgt_truncated"))
    ref_acc = ref_corr / n
    tgt_acc = tgt_corr / n
    return {
        "n": int(n),
        "reference_correct": int(ref_corr),
        "target_correct": int(tgt_corr),
        "reference_acc": float(ref_acc),
        "target_acc": float(tgt_acc),
        "acc_delta": float(tgt_acc - ref_acc),
        "flips_lost": int(lost),
        "flips_gained": int(gained),
        "total_flips": int(lost + gained),
        "flipped_ids": flipped_ids,
        "ref_truncated": int(ref_trunc),
        "tgt_truncated": int(tgt_trunc),
    }


def _score_prompt_stats(
    pid: str,
    r_ids: np.ndarray,
    r_lps: np.ndarray,
    t_ids: np.ndarray,
    t_lps: np.ndarray,
) -> dict[str, Any]:
    if r_ids.ndim != 2 or t_ids.ndim != 2:
        raise ValueError(f"{pid}: expected 2D top-K arrays [positions, K], got {r_ids.shape} vs {t_ids.shape}")
    if r_ids.shape != r_lps.shape or t_ids.shape != t_lps.shape:
        raise ValueError(f"{pid}: ids/logprobs shape mismatch: ref {r_ids.shape}/{r_lps.shape}, tgt {t_ids.shape}/{t_lps.shape}")
    if r_ids.shape[0] != t_ids.shape[0]:
        raise ValueError(f"{pid}: score position count differs: {r_ids.shape[0]} vs {t_ids.shape[0]}")
    if r_ids.shape[1] != t_ids.shape[1]:
        raise ValueError(f"{pid}: score top-K width differs: {r_ids.shape[1]} vs {t_ids.shape[1]}")

    r_ids = np.asarray(r_ids, dtype=np.int32)
    t_ids = np.asarray(t_ids, dtype=np.int32)
    r_lps = np.asarray(r_lps, dtype=np.float64)
    t_lps = np.asarray(t_lps, dtype=np.float64)

    n_pos, k = r_ids.shape
    k5 = min(5, k)

    positions = 0
    top1 = 0
    ord5 = 0
    set5 = 0
    ord_k = 0
    set_k = 0
    exact_topk = 0
    abs_diffs: list[float] = []
    kl_values: list[float] = []
    gaps_flipped: list[float] = []
    gaps_equal: list[float] = []

    for pos in range(n_pos):
        r_row_ids = r_ids[pos]
        t_row_ids = t_ids[pos]
        r_row_lps = r_lps[pos]
        t_row_lps = t_lps[pos]

        r_empty = bool(r_row_ids[0] == TOP_K_PAD_ID) if k > 0 else True
        t_empty = bool(t_row_ids[0] == TOP_K_PAD_ID) if k > 0 else True
        if r_empty and t_empty:
            continue
        if r_empty != t_empty:
            raise ValueError(f"{pid}: position {pos} has top-K logprobs on only one side")

        positions += 1
        same_top1 = bool(r_row_ids[0] == t_row_ids[0])
        if same_top1:
            top1 += 1
        if np.array_equal(r_row_ids[:k5], t_row_ids[:k5]):
            ord5 += 1
        if np.array_equal(np.sort(r_row_ids[:k5]), np.sort(t_row_ids[:k5])):
            set5 += 1
        same_ord_k = bool(np.array_equal(r_row_ids, t_row_ids))
        if same_ord_k:
            ord_k += 1
        if np.array_equal(np.sort(r_row_ids), np.sort(t_row_ids)):
            set_k += 1

        valid_r = (r_row_ids != TOP_K_PAD_ID) & np.isfinite(r_row_lps)
        valid_t = (t_row_ids != TOP_K_PAD_ID) & np.isfinite(t_row_lps)
        nonpad_r = r_row_ids != TOP_K_PAD_ID
        is_exact = same_ord_k and bool(np.array_equal(r_row_lps[nonpad_r], t_row_lps[nonpad_r]))
        if is_exact:
            exact_topk += 1

        if k >= 2 and valid_r[0] and valid_r[1]:
            gap = float(r_row_lps[0] - r_row_lps[1])
            if same_top1:
                gaps_equal.append(gap)
            else:
                gaps_flipped.append(gap)

        if is_exact and bool(np.all(valid_r[nonpad_r])):
            n_valid = int(np.sum(nonpad_r))
            if n_valid > 0:
                abs_diffs.extend([0.0] * n_valid)
                kl_values.append(0.0)
            continue

        dr = {int(tid): float(lp) for tid, lp, ok in zip(r_row_ids, r_row_lps, valid_r) if ok}
        dt = {int(tid): float(lp) for tid, lp, ok in zip(t_row_ids, t_row_lps, valid_t) if ok}
        shared = [tid for tid in dr if tid in dt]
        if shared:
            lr = np.fromiter((dr[tid] for tid in shared), dtype=np.float64, count=len(shared))
            lt = np.fromiter((dt[tid] for tid in shared), dtype=np.float64, count=len(shared))
            abs_diffs.extend(np.abs(lr - lt).tolist())

            lr_s = lr - np.max(lr)
            log_pr = lr_s - np.log(np.sum(np.exp(lr_s)))
            pr = np.exp(log_pr)

            lt_s = lt - np.max(lt)
            log_pt = lt_s - np.log(np.sum(np.exp(lt_s)))

            kl = float(np.sum(pr * (log_pr - log_pt)))
            if -1e-15 < kl < 0.0:
                kl = 0.0
            kl_values.append(kl)

    return {
        "k": int(k),
        "positions": int(positions),
        "top1": int(top1),
        "all_top1_equal": bool(top1 == positions and positions > 0),
        "ord5": int(ord5),
        "set5": int(set5),
        "ord_k": int(ord_k),
        "set_k": int(set_k),
        "exact_topk_positions": int(exact_topk),
        "abs_diffs": abs_diffs,
        "kl_values": kl_values,
        "gaps_flipped": gaps_flipped,
        "gaps_equal": gaps_equal,
    }


def _aggregate_score(
    pids: Sequence[str],
    score_per_prompt: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    scored = [pid for pid in pids if pid in score_per_prompt]
    if not scored:
        return None
    k = int(score_per_prompt[scored[0]]["k"])
    positions = sum(int(score_per_prompt[pid]["positions"]) for pid in scored)
    top1 = sum(int(score_per_prompt[pid]["top1"]) for pid in scored)
    ord5 = sum(int(score_per_prompt[pid]["ord5"]) for pid in scored)
    set5 = sum(int(score_per_prompt[pid]["set5"]) for pid in scored)
    ord_k = sum(int(score_per_prompt[pid]["ord_k"]) for pid in scored)
    set_k = sum(int(score_per_prompt[pid]["set_k"]) for pid in scored)
    exact_topk = sum(int(score_per_prompt[pid]["exact_topk_positions"]) for pid in scored)

    scored_with_pos = [pid for pid in scored if int(score_per_prompt[pid]["positions"]) > 0]
    ref_input_seq_cases = len(scored_with_pos)
    ref_input_seq_equal = sum(1 for pid in scored_with_pos if score_per_prompt[pid]["all_top1_equal"])
    ref_input_seq_equal_frac = float(ref_input_seq_equal / ref_input_seq_cases) if ref_input_seq_cases else 0.0

    all_diffs: list[float] = []
    all_kls: list[float] = []
    all_gaps_flipped: list[float] = []
    all_gaps_equal: list[float] = []
    for pid in scored:
        row = score_per_prompt[pid]
        all_diffs.extend(row["abs_diffs"])
        all_kls.extend(row["kl_values"])
        all_gaps_flipped.extend(row["gaps_flipped"])
        all_gaps_equal.extend(row["gaps_equal"])

    denom = float(positions) if positions > 0 else 1.0
    top1_frac = float(top1 / denom) if positions else 0.0
    diffs_arr = np.asarray(all_diffs, dtype=np.float64)
    return {
        "k": k,
        "positions": int(positions),
        "top1": int(top1),
        "top1_frac": top1_frac,
        "same_greedy_token": int(top1),
        "same_greedy_token_frac": top1_frac,
        "ref_input_seq_equal": int(ref_input_seq_equal),
        "ref_input_seq_cases": int(ref_input_seq_cases),
        "ref_input_seq_equal_frac": ref_input_seq_equal_frac,
        "ord5": int(ord5),
        "ord5_frac": float(ord5 / denom) if positions else 0.0,
        "set5": int(set5),
        "set5_frac": float(set5 / denom) if positions else 0.0,
        "ord_k": int(ord_k),
        "ord_k_frac": float(ord_k / denom) if positions else 0.0,
        "set_k": int(set_k),
        "set_k_frac": float(set_k / denom) if positions else 0.0,
        "exact_topk_positions": int(exact_topk),
        "exact_topk_frac": float(exact_topk / denom) if positions else 0.0,
        "max_abs_logprob_diff": float(np.max(diffs_arr)) if diffs_arr.size else None,
        "mean_abs_logprob_diff": float(np.mean(diffs_arr)) if diffs_arr.size else None,
        "p95_abs_logprob_diff": float(np.percentile(diffs_arr, 95)) if diffs_arr.size else None,
        "topk_kl_approx_mean": float(np.mean(all_kls)) if all_kls else None,
        "fragility_median_gap_flipped": float(np.median(all_gaps_flipped)) if all_gaps_flipped else None,
        "fragility_median_gap_equal": float(np.median(all_gaps_equal)) if all_gaps_equal else None,
        "top1_flipped_positions": int(positions - top1),
        "top1_equal_positions": int(top1),
    }


def _aggregate_tokens(
    gen_agg: Mapping[str, Any] | None,
    score_agg: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if gen_agg is None and score_agg is None:
        return None
    out: dict[str, Any] = {}
    if score_agg is not None:
        out.update(
            {
                "same_greedy_token": score_agg["same_greedy_token"],
                "same_greedy_token_positions": score_agg["positions"],
                "same_greedy_token_frac": score_agg["same_greedy_token_frac"],
                "ref_input_seq_equal": score_agg["ref_input_seq_equal"],
                "ref_input_seq_cases": score_agg["ref_input_seq_cases"],
                "ref_input_seq_equal_frac": score_agg["ref_input_seq_equal_frac"],
            }
        )
    if gen_agg is not None:
        out.update(
            {
                "rollout_equal": gen_agg["rollout_equal"],
                "rollout_cases": gen_agg["rollout_cases"],
                "rollout_equal_frac": gen_agg["rollout_equal_frac"],
                "rollout_median_first_divergence": gen_agg["rollout_median_first_divergence"],
                "diverged_cases": gen_agg["diverged_cases"],
                "diverged_median_first_divergence": gen_agg["diverged_median_first_divergence"],
                "ref_truncated": gen_agg["ref_truncated"],
                "tgt_truncated": gen_agg["tgt_truncated"],
            }
        )
    return out


def _finite_float_or_none(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if np.isfinite(f) else None


def _finite_ci_or_none(ci: Any) -> list[float] | None:
    if not isinstance(ci, (list, tuple)) or len(ci) != 2:
        return None
    lo, hi = float(ci[0]), float(ci[1])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    return [lo, hi]


def _dtype_label(dt: Any) -> str:
    s = str(dt)
    return s[len("torch.") :] if s.startswith("torch.") else s


def _compare_probe_logits(
    ref_path: Path,
    tgt_path: Path,
    prompt_ids: Sequence[str],
    group_order: Sequence[str],
    group_to_pids: Mapping[str, Sequence[str]],
    *,
    boot: int = 10000,
) -> tuple[dict[str, Any], dict[str, dict[str, Any] | None]]:
    """Compute ICLR Families 1 & 2 (plus probe top-K cross-check) from `probe_logits.safetensors`."""
    import torch
    from safetensors.torch import load_file as torch_load_file

    from ..metrics import logit_case_stats, summarize

    ref_logits = torch_load_file(str(ref_path))
    tgt_logits = torch_load_file(str(tgt_path))

    if sorted(ref_logits) != sorted(tgt_logits):
        only_ref = sorted(set(ref_logits) - set(tgt_logits))[:5]
        only_tgt = sorted(set(tgt_logits) - set(ref_logits))[:5]
        raise ValueError(
            "probe_logits.safetensors keys differ between runs "
            f"(only in reference: {only_ref}, only in target: {only_tgt})"
        )
    if not ref_logits:
        raise ValueError("probe_logits.safetensors contains no tensors")

    key_to_pid = {safe_key(pid): pid for pid in prompt_ids}
    unknown_keys = [k for k in sorted(ref_logits) if k not in key_to_pid]
    if unknown_keys:
        raise ValueError(
            f"probe_logits.safetensors contains keys not in inputs.json prompts: {unknown_keys[:5]}"
        )

    probe_pids = [pid for pid in prompt_ids if safe_key(pid) in ref_logits]
    int_views = {
        torch.float16: torch.int16,
        torch.float32: torch.int32,
        torch.float64: torch.int64,
    }

    per_case: dict[str, dict[str, Any]] = {}
    ref_dtypes: dict[str, str] = {}
    tgt_dtypes: dict[str, str] = {}
    vocab_size: int | None = None

    for pid in probe_pids:
        key = safe_key(pid)
        zr = ref_logits[key].contiguous()
        zt = tgt_logits[key].contiguous()
        if zr.dim() != 2 or zr.shape[0] == 0:
            raise ValueError(f"{pid}: probe logits must have shape [positions > 0, vocab], got {tuple(zr.shape)}")
        stats: dict[str, Any] = dict(logit_case_stats(zr, zt))
        if vocab_size is None:
            vocab_size = int(stats["vocab"])
        elif int(stats["vocab"]) != vocab_size:
            raise ValueError(
                f"{pid}: probe logits vocab size {stats['vocab']} differs from previous {vocab_size}"
            )

        if zr.dtype == zt.dtype:
            if zr.dtype in int_views:
                iv = int_views[zr.dtype]
                stats["equal_bits"] = int((zr.view(iv) == zt.view(iv)).sum())
        else:
            stats["equal_bits"] = None
            stats["bf16_rounded_equal_bits"] = int(
                (zr.to(torch.bfloat16).contiguous().view(torch.int16)
                 == zt.to(torch.bfloat16).contiguous().view(torch.int16)).sum()
            )

        per_case[pid] = stats
        ref_dtypes[pid] = _dtype_label(zr.dtype)
        tgt_dtypes[pid] = _dtype_label(zt.dtype)

    def _pool(pids: Sequence[str]) -> dict[str, Any] | None:
        subset_pids = [pid for pid in pids if pid in per_case]
        if not subset_pids:
            return None
        subset = {pid: dict(per_case[pid]) for pid in subset_pids}
        # Ensure summarize sees consistent native equal_bits availability across the subset.
        has_native_bits = all(subset[pid]["equal_bits"] is not None for pid in subset_pids)
        if not has_native_bits:
            for pid in subset_pids:
                subset[pid]["equal_bits"] = None

        raw = summarize(subset, boot=boot, seed=20260820)
        v = int(subset[subset_pids[0]]["vocab"])
        elements = int(raw["elements"])
        r_dts = sorted({ref_dtypes[pid] for pid in subset_pids})
        t_dts = sorted({tgt_dtypes[pid] for pid in subset_pids})

        pooled: dict[str, Any] = {
            "cases": int(raw["cases"]),
            "positions": int(raw["positions"]),
            "vocab": v,
            "elements": elements,
            "equal_bits": int(raw["equal_bits"]) if has_native_bits else None,
            "equal_bits_frac": float(raw["equal_bits_frac"]) if has_native_bits else None,
            "all_bits_equal": bool(raw["all_bits_equal"]) if has_native_bits else None,
            "native_dtype_ref": r_dts[0] if len(r_dts) == 1 else ",".join(r_dts),
            "native_dtype_tgt": t_dts[0] if len(t_dts) == 1 else ",".join(t_dts),
            "raw_logit_mse": _finite_float_or_none(raw.get("raw_logit_mse")),
            "raw_logit_mse_ci95": _finite_ci_or_none(raw.get("raw_logit_mse_ci95")),
            "prob_mse": _finite_float_or_none(raw.get("prob_mse")),
            "prob_mse_ci95": _finite_ci_or_none(raw.get("prob_mse_ci95")),
            "forward_kl": _finite_float_or_none(raw.get("forward_kl")),
            "forward_kl_ci95": _finite_ci_or_none(raw.get("forward_kl_ci95")),
            "nonfinite_target": int(raw["nonfinite_target"]),
            "top1": int(raw["top1"]),
            "top1_frac": float(raw["top1_frac"]),
            "ord5": int(raw["ord5"]),
            "ord5_frac": float(raw["ord5_frac"]),
            "set5": int(raw["set5"]),
            "set5_frac": float(raw["set5_frac"]),
        }

        if not has_native_bits and all("bf16_rounded_equal_bits" in subset[pid] for pid in subset_pids):
            bf16_eq = sum(int(subset[pid]["bf16_rounded_equal_bits"]) for pid in subset_pids)
            pooled["bf16_rounded_equal_bits"] = int(bf16_eq)
            pooled["bf16_rounded_equal_bits_frac"] = float(bf16_eq / elements) if elements > 0 else 0.0

        return pooled

    overall_logits = _pool(probe_pids)
    assert overall_logits is not None
    by_task_logits: dict[str, dict[str, Any] | None] = {
        grp: _pool(group_to_pids[grp]) for grp in group_order
    }
    return overall_logits, by_task_logits


def _float_dict(src: Mapping[str, Any], keys: Sequence[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        v = src.get(k)
        if v is not None and isinstance(v, (int, float)) and np.isfinite(float(v)):
            out[k] = float(v)
    return out


def compare_vllm_runs(
    ref_dir: Path,
    tgt_dir: Path,
    out_dir: Path,
    *,
    kind: str = "auto",
    verify: bool = True,
    max_examples: int = 10,
    boot: int = 10000,
) -> dict[str, Any]:
    """Compare two recorded vLLM run directories and write all comparison artifacts.

    Writes into `out_dir`:
    - `comparison.json` (immutable `ComparisonRecord`)
    - `summary.json` (complete overall and per-task comparison data)
    - `report.md` (developer-facing Markdown report)
    - `drilldown_prompts.json` (ordered prompts for PyTorch drill-down)
    """
    if boot < 1:
        raise ValueError(f"boot must be >= 1, got {boot}")
    ref_dir = Path(ref_dir)
    tgt_dir = Path(tgt_dir)
    out_dir = Path(out_dir)

    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"output path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"output directory is non-empty, refusing to overwrite: {out_dir}")

    ref = load_run_bundle(ref_dir, verify=verify)
    tgt = load_run_bundle(tgt_dir, verify=verify)

    pair = classify_pair(ref["record"], tgt["record"], kind=kind)

    # Hard validation of prompt IDs and prompt token IDs.
    ref_prompts = ref["inputs"].get("prompts") or ref["inputs"].get("inputs")
    tgt_prompts = tgt["inputs"].get("prompts") or tgt["inputs"].get("inputs")
    if ref_prompts is None or tgt_prompts is None:
        raise ValueError("inputs.json must contain a 'prompts' or 'inputs' mapping on both runs")

    ref_id_set = set(ref_prompts)
    tgt_id_set = set(tgt_prompts)
    if ref_id_set != tgt_id_set:
        only_ref = sorted(ref_id_set - tgt_id_set)[:5]
        only_tgt = sorted(tgt_id_set - ref_id_set)[:5]
        raise ValueError(
            f"prompt ID sets differ between runs (only in reference: {only_ref}, only in target: {only_tgt})"
        )

    prompt_ids = list(ref_prompts.keys())
    diff_prompt_ids = [
        pid for pid in prompt_ids if [int(x) for x in ref_prompts[pid]] != [int(x) for x in tgt_prompts[pid]]
    ]
    if diff_prompt_ids:
        raise ValueError(
            f"prompt token IDs differ for {len(diff_prompt_ids)} prompt(s), first differing: {diff_prompt_ids[:5]}"
        )

    # Hard validation of artifact symmetry.
    has_ref_gen = ref["tokens"] is not None
    has_tgt_gen = tgt["tokens"] is not None
    if has_ref_gen != has_tgt_gen:
        raise ValueError("generate tokens exist on only one run")

    has_ref_score = ref["score_logprobs_path"] is not None
    has_tgt_score = tgt["score_logprobs_path"] is not None
    if has_ref_score != has_tgt_score:
        raise ValueError("score_logprobs.safetensors exists on only one run")

    has_ref_task = ref["task_scores"] is not None
    has_tgt_task = tgt["task_scores"] is not None
    if has_ref_task != has_tgt_task:
        raise ValueError("task_scores.json exists on only one run")

    has_ref_probe = ref["probe_logits_path"] is not None
    has_tgt_probe = tgt["probe_logits_path"] is not None
    if has_ref_probe != has_tgt_probe:
        raise ValueError("probe_logits.safetensors exists on only one run")

    if has_ref_gen:
        if set(ref["tokens"]) != ref_id_set or set(tgt["tokens"]) != ref_id_set:
            missing_ref = sorted(ref_id_set - set(ref["tokens"]))[:5]
            missing_tgt = sorted(ref_id_set - set(tgt["tokens"]))[:5]
            raise ValueError(
                f"tokens.json prompt IDs do not match inputs.json (missing ref: {missing_ref}, missing tgt: {missing_tgt})"
            )

    score_prompt_ids: list[str] = []
    if has_ref_score:
        ref_conts = ref["inputs"].get("score_continuations")
        tgt_conts = tgt["inputs"].get("score_continuations")
        if ref_conts is None or tgt_conts is None:
            raise ValueError("score_logprobs.safetensors present but 'score_continuations' missing from inputs.json")
        if set(ref_conts) != set(tgt_conts):
            only_ref = sorted(set(ref_conts) - set(tgt_conts))[:5]
            only_tgt = sorted(set(tgt_conts) - set(ref_conts))[:5]
            raise ValueError(
                f"score_continuations prompt IDs differ (only in reference: {only_ref}, only in target: {only_tgt})"
            )
        score_prompt_ids = [pid for pid in prompt_ids if pid in ref_conts]
        diff_cont_ids = [
            pid for pid in score_prompt_ids if [int(x) for x in ref_conts[pid]] != [int(x) for x in tgt_conts[pid]]
        ]
        if diff_cont_ids:
            raise ValueError(
                f"score_continuations differ for {len(diff_cont_ids)} prompt(s), first differing: {diff_cont_ids[:5]}"
            )

    if has_ref_task:
        if set(ref["task_scores"]) != set(tgt["task_scores"]):
            only_ref = sorted(set(ref["task_scores"]) - set(tgt["task_scores"]))[:5]
            only_tgt = sorted(set(tgt["task_scores"]) - set(ref["task_scores"]))[:5]
            raise ValueError(
                f"task_scores.json cover different prompts (only in reference: {only_ref}, only in target: {only_tgt})"
            )

    task_groups = _resolve_task_groups(prompt_ids, ref["inputs"], ref["prompts_meta"])
    group_order: list[str] = []
    group_to_pids: dict[str, list[str]] = {}
    for pid in prompt_ids:
        grp = task_groups[pid]
        if grp not in group_to_pids:
            group_order.append(grp)
            group_to_pids[grp] = []
        group_to_pids[grp].append(pid)

    # Task accuracy & flips (L5).
    task_per_prompt: dict[str, dict[str, Any]] = {}
    if has_ref_task:
        for pid in prompt_ids:
            if pid not in ref["task_scores"]:
                continue
            rs = ref["task_scores"][pid]
            ts = tgt["task_scores"][pid]
            r_corr = bool(rs["correct"])
            t_corr = bool(ts["correct"])
            if r_corr and not t_corr:
                flip_kind = "lost"
            elif not r_corr and t_corr:
                flip_kind = "gained"
            else:
                flip_kind = "none"
            task_per_prompt[pid] = {
                "ref_correct": r_corr,
                "tgt_correct": t_corr,
                "ref_pred": rs.get("pred", rs.get("refused")),
                "tgt_pred": ts.get("pred", ts.get("refused")),
                "gold": rs.get("gold", rs.get("label")),
                "flip_kind": flip_kind,
            }

    # Generate mode (L5).
    gen_per_prompt: dict[str, dict[str, Any]] | None = None
    ref_gen_lp = (
        load_topk_safetensors(ref["gen_logprobs_path"], prompt_ids)
        if has_ref_gen and ref["gen_logprobs_path"] is not None
        else None
    )
    tgt_gen_lp = (
        load_topk_safetensors(tgt["gen_logprobs_path"], prompt_ids)
        if has_tgt_gen and tgt["gen_logprobs_path"] is not None
        else None
    )
    ref_tok_strs: Mapping[str, str] = ref["token_strings"] or {}
    tgt_tok_strs: Mapping[str, str] = tgt["token_strings"] or {}

    if has_ref_gen:
        gen_per_prompt = {}
        for pid in prompt_ids:
            r_raw = ref["tokens"][pid]
            t_raw = tgt["tokens"][pid]
            r_toks = _extract_tokens(r_raw)
            t_toks = _extract_tokens(t_raw)
            equal = r_toks == t_toks
            first_div = next(
                (i for i, (a, b) in enumerate(zip(r_toks, t_toks)) if a != b),
                min(len(r_toks), len(t_toks)),
            )
            r_meta = ref["prompts_meta"].get(pid, {})
            t_meta = tgt["prompts_meta"].get(pid, {})
            r_finish = _extract_finish(r_meta, r_raw)
            t_finish = _extract_finish(t_meta, t_raw)
            r_task_raw = ref["task_scores"].get(pid) if has_ref_task else None
            t_task_raw = tgt["task_scores"].get(pid) if has_tgt_task else None
            gen_per_prompt[pid] = {
                "equal": bool(equal),
                "first_divergence": int(first_div),
                "ref_len": int(len(r_toks)),
                "tgt_len": int(len(t_toks)),
                "ref_finish": r_finish,
                "tgt_finish": t_finish,
                "ref_truncated": _extract_truncated(r_meta, r_task_raw, r_finish),
                "tgt_truncated": _extract_truncated(t_meta, t_task_raw, t_finish),
            }

    # Score mode (L4).
    score_per_prompt: dict[str, dict[str, Any]] | None = None
    if has_ref_score:
        ref_score_lp = load_topk_safetensors(ref["score_logprobs_path"], score_prompt_ids)
        tgt_score_lp = load_topk_safetensors(tgt["score_logprobs_path"], score_prompt_ids)
        score_per_prompt = {}
        for pid in score_prompt_ids:
            r_ids, r_lps = ref_score_lp[pid]
            t_ids, t_lps = tgt_score_lp[pid]
            score_per_prompt[pid] = _score_prompt_stats(pid, r_ids, r_lps, t_ids, t_lps)

    # Full-vocabulary probe logits (Families 1 & 2, L4).
    overall_logits: dict[str, Any] | None = None
    by_task_logits: dict[str, dict[str, Any] | None] = {grp: None for grp in group_order}
    if has_ref_probe:
        overall_logits, by_task_logits = _compare_probe_logits(
            ref["probe_logits_path"],
            tgt["probe_logits_path"],
            prompt_ids,
            group_order,
            group_to_pids,
            boot=boot,
        )

    # Aggregate overall and per-task-group metrics.
    overall_gen = _aggregate_generate(prompt_ids, gen_per_prompt) if gen_per_prompt is not None else None
    overall_task = (
        _aggregate_task(prompt_ids, task_per_prompt, ref["task_scores"], tgt["task_scores"], gen_per_prompt)
        if has_ref_task
        else None
    )
    overall_score = _aggregate_score(prompt_ids, score_per_prompt) if score_per_prompt is not None else None
    overall_tokens = _aggregate_tokens(overall_gen, overall_score)

    overall: dict[str, Any] = {
        "prompts": len(prompt_ids),
        "logits": overall_logits,
        "generate": overall_gen,
        "tokens": overall_tokens,
        "task": overall_task,
        "score": overall_score,
    }

    by_task: dict[str, dict[str, Any]] = {}
    for grp in group_order:
        grp_pids = group_to_pids[grp]
        grp_gen = _aggregate_generate(grp_pids, gen_per_prompt) if gen_per_prompt is not None else None
        grp_score = _aggregate_score(grp_pids, score_per_prompt) if score_per_prompt is not None else None
        by_task[grp] = {
            "prompts": len(grp_pids),
            "logits": by_task_logits[grp],
            "generate": grp_gen,
            "tokens": _aggregate_tokens(grp_gen, grp_score),
            "task": (
                _aggregate_task(grp_pids, task_per_prompt, ref["task_scores"], tgt["task_scores"], gen_per_prompt)
                if has_ref_task
                else None
            ),
            "score": grp_score,
        }

    # Build ordered drill-down list: task flips lost, task flips gained, then remaining diverged prompts.
    lost_pids = [pid for pid in prompt_ids if task_per_prompt.get(pid, {}).get("flip_kind") == "lost"]
    gained_pids = [pid for pid in prompt_ids if task_per_prompt.get(pid, {}).get("flip_kind") == "gained"]
    seen_dd = set(lost_pids) | set(gained_pids)
    other_div_pids = [
        pid
        for pid in prompt_ids
        if pid not in seen_dd and gen_per_prompt is not None and not gen_per_prompt[pid]["equal"]
    ]
    ordered_changed_pids = lost_pids + gained_pids + other_div_pids

    ref_conts_map = ref["inputs"].get("score_continuations") or {}
    drilldown_prompts: list[dict[str, Any]] = []
    for pid in ordered_changed_pids:
        if pid in ref_conts_map:
            cont = [int(x) for x in ref_conts_map[pid]]
        elif has_ref_gen:
            cont = _extract_tokens(ref["tokens"][pid])
        else:
            cont = []
        drilldown_prompts.append(
            {
                "id": pid,
                "task_group": task_groups[pid],
                "input_ids": [int(x) for x in ref_prompts[pid]],
                "continuation": cont,
                "flip_kind": task_per_prompt.get(pid, {}).get("flip_kind", "none"),
                "first_divergence": gen_per_prompt[pid]["first_divergence"] if gen_per_prompt is not None else None,
            }
        )

    # Build detailed examples for report and summary.
    examples: list[dict[str, Any]] = []
    for pid in ordered_changed_pids:
        t_info = task_per_prompt.get(pid)
        g_info = gen_per_prompt[pid] if gen_per_prompt is not None else None
        ex: dict[str, Any] = {
            "id": pid,
            "task_group": task_groups[pid],
            "flip_kind": t_info["flip_kind"] if t_info is not None else "none",
            "task": t_info,
        }
        if g_info is not None:
            r_toks = _extract_tokens(ref["tokens"][pid])
            t_toks = _extract_tokens(tgt["tokens"][pid])
            k = g_info["first_divergence"]
            prefix_ids = (list(int(x) for x in ref_prompts[pid]) + r_toks[:k])[-12:]
            prefix_text = "".join(_decode_token(tid, ref_tok_strs, tgt_tok_strs) for tid in prefix_ids)
            ref_token = _decode_token(r_toks[k], ref_tok_strs, tgt_tok_strs) if k < len(r_toks) else "<EOS>"
            tgt_token = _decode_token(t_toks[k], tgt_tok_strs, ref_tok_strs) if k < len(t_toks) else "<EOS>"
            ref_snippet = "".join(_decode_token(tid, ref_tok_strs, tgt_tok_strs) for tid in r_toks[k : k + 20])
            tgt_snippet = "".join(_decode_token(tid, tgt_tok_strs, ref_tok_strs) for tid in t_toks[k : k + 20])

            ref_top5 = _extract_top5_at_pos(ref_gen_lp, pid, k, ref_tok_strs, tgt_tok_strs)
            tgt_top5 = _extract_top5_at_pos(tgt_gen_lp, pid, k, tgt_tok_strs, ref_tok_strs)
            div_top5 = (
                {"reference": ref_top5 or [], "target": tgt_top5 or []}
                if (ref_top5 is not None or tgt_top5 is not None)
                else None
            )

            ex.update(
                {
                    "equal": g_info["equal"],
                    "first_divergence": k,
                    "ref_len": g_info["ref_len"],
                    "tgt_len": g_info["tgt_len"],
                    "ref_finish": g_info["ref_finish"],
                    "tgt_finish": g_info["tgt_finish"],
                    "ref_truncated": g_info["ref_truncated"],
                    "tgt_truncated": g_info["tgt_truncated"],
                    "prefix_text": prefix_text,
                    "ref_token": ref_token,
                    "tgt_token": tgt_token,
                    "ref_snippet": ref_snippet,
                    "tgt_snippet": tgt_snippet,
                    "divergence_top5": div_top5,
                }
            )
        examples.append(ex)

    per_prompt: dict[str, dict[str, Any]] = {}
    for pid in prompt_ids:
        entry: dict[str, Any] = {"task_group": task_groups[pid]}
        if gen_per_prompt is not None:
            entry["generate"] = gen_per_prompt[pid]
        if pid in task_per_prompt:
            entry["task"] = task_per_prompt[pid]
        per_prompt[pid] = entry

    summary: dict[str, Any] = {
        "kind": pair["kind"],
        "labels": pair["labels"],
        "model": ref["record"]["model"],
        "reference_run": ref["record"]["run_id"],
        "target_run": tgt["record"]["run_id"],
        "reference_dir": str(ref_dir),
        "target_dir": str(tgt_dir),
        "stack_diff": pair["stack_diff"],
        "overall": overall,
        "by_task": by_task,
        "per_prompt": per_prompt,
        "examples": examples,
        "drilldown_count": len(drilldown_prompts),
    }

    # Populate immutable ComparisonRecord families (imported lazily to keep module top-level pure-CPU).
    from ..metrics import FamilyResult, MetricFamily

    families: list[FamilyResult] = []
    if overall_logits is not None and overall_logits.get("equal_bits") is not None:
        bit_vals = _float_dict(
            overall_logits,
            (
                "equal_bits",
                "equal_bits_frac",
                "all_bits_equal",
                "elements",
                "positions",
            ),
        )
        families.append(FamilyResult(MetricFamily.BITWISE, Level.L4_LOGITS, bit_vals))

    if overall_logits is not None or overall_score is not None:
        val_vals: dict[str, float] = {}
        if overall_score is not None:
            val_vals.update(
                _float_dict(
                    overall_score,
                    (
                        "positions",
                        "max_abs_logprob_diff",
                        "mean_abs_logprob_diff",
                        "p95_abs_logprob_diff",
                        "topk_kl_approx_mean",
                        "exact_topk_frac",
                    ),
                )
            )
        if overall_logits is not None:
            val_vals.update(
                _float_dict(
                    overall_logits,
                    (
                        "positions",
                        "elements",
                        "raw_logit_mse",
                        "prob_mse",
                        "forward_kl",
                        "nonfinite_target",
                    ),
                )
            )
        if val_vals:
            families.append(FamilyResult(MetricFamily.VALUES, Level.L4_LOGITS, val_vals))

    if overall_score is not None:
        topk_vals = _float_dict(
            overall_score,
            (
                "positions",
                "top1",
                "top1_frac",
                "ord5",
                "ord5_frac",
                "set5",
                "set5_frac",
                "ord_k",
                "ord_k_frac",
                "set_k",
                "set_k_frac",
                "exact_topk_positions",
                "exact_topk_frac",
                "top1_flipped_positions",
                "top1_equal_positions",
                "fragility_median_gap_flipped",
                "fragility_median_gap_equal",
            ),
        )
        families.append(FamilyResult(MetricFamily.TOP_K, Level.L4_LOGITS, topk_vals))
    elif overall_logits is not None:
        topk_vals = _float_dict(
            overall_logits,
            (
                "positions",
                "top1",
                "top1_frac",
                "ord5",
                "ord5_frac",
                "set5",
                "set5_frac",
            ),
        )
        families.append(FamilyResult(MetricFamily.TOP_K, Level.L4_LOGITS, topk_vals))

    if overall_gen is not None or overall_score is not None:
        tok_vals: dict[str, float] = {}
        if overall_gen is not None:
            tok_vals.update(
                _float_dict(
                    overall_gen,
                    (
                        "rollout_equal",
                        "rollout_cases",
                        "rollout_equal_frac",
                        "rollout_median_first_divergence",
                        "diverged_cases",
                        "diverged_median_first_divergence",
                        "ref_truncated",
                        "tgt_truncated",
                    ),
                )
            )
        if overall_score is not None:
            tok_vals.update(
                _float_dict(
                    overall_score,
                    (
                        "same_greedy_token",
                        "same_greedy_token_frac",
                        "ref_input_seq_equal",
                        "ref_input_seq_cases",
                        "ref_input_seq_equal_frac",
                    ),
                )
            )
        if tok_vals:
            families.append(FamilyResult(MetricFamily.TOKENS, Level.L5_WORKLOAD, tok_vals))

    if overall_task is not None:
        task_vals = _float_dict(
            overall_task,
            (
                "n",
                "reference_correct",
                "target_correct",
                "reference_acc",
                "target_acc",
                "acc_delta",
                "flips_lost",
                "flips_gained",
                "total_flips",
                "ref_truncated",
                "tgt_truncated",
            ),
        )
        families.append(FamilyResult(MetricFamily.TASK, Level.L5_WORKLOAD, task_vals))

    comp_record = ComparisonRecord(
        comparison_id=out_dir.name,
        reference_run=str(ref["record"]["run_id"]),
        target_run=str(tgt["record"]["run_id"]),
        approximations=tuple(pair["labels"]),
        families=tuple(families),
    )

    # Write all four output files.
    out_dir.mkdir(parents=True, exist_ok=True)
    write_record(comp_record, out_dir / "comparison.json")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (out_dir / "report.md").write_text(report.render_markdown(summary, max_examples=max_examples))
    (out_dir / "drilldown_prompts.json").write_text(
        json.dumps(drilldown_prompts, indent=2, allow_nan=False) + "\n"
    )

    return summary
