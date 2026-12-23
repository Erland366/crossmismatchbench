"""Shared schema, artifact I/O, prompt loading and verification for the vLLM tool.

This module intentionally avoids importing torch or vllm so that `cmb compare`,
`cmb verify` and `cmb report` run cleanly on any CPU machine with only the core
dependencies (numpy, pyyaml, safetensors).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from safetensors.numpy import load_file as np_load_file
from safetensors.numpy import save_file as np_save_file

from ..levels import Vendor
from ..record import read_record

TOP_K_PAD_ID = -1

RECORD_FILE = "record.json"
INPUTS_FILE = "inputs.json"
TOKENS_FILE = "tokens.json"
PROMPTS_META_FILE = "prompts_meta.json"
TOKEN_STRINGS_FILE = "token_strings.json"
GEN_LOGPROBS_FILE = "gen_logprobs.safetensors"
SCORE_LOGPROBS_FILE = "score_logprobs.safetensors"
PROBE_LOGITS_FILE = "probe_logits.safetensors"
TASK_SCORES_FILE = "task_scores.json"
SHA256SUMS_FILE = "SHA256SUMS"

VALID_GRADERS = ("mmlu", "arc", "gsm8k", "math", "humaneval", "xstest")
VALID_MODES = ("both", "generate", "score")
VALID_DTYPES = ("bfloat16", "float16", "float32")


def safe_key(prompt_id: str) -> str:
    """Safetensors-safe key matching `crossmismatchbench.executor.safe_key`."""
    return prompt_id.replace("/", "__")


@dataclass(frozen=True)
class TaskSpec:
    """One prompt file (and its generation budget / optional grader) in a record run."""

    name: str
    prompts_path: Path
    max_new_tokens: int
    grader: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("task name cannot be empty")
        if self.max_new_tokens < 0:
            raise ValueError(f"{self.name}: max_new_tokens must be >= 0, got {self.max_new_tokens}")
        if self.grader is not None and self.grader not in VALID_GRADERS:
            raise ValueError(f"{self.name}: unknown grader {self.grader!r}; valid: {VALID_GRADERS}")


def parse_task_spec(
    raw: str,
    default_max_new_tokens: int | None = None,
    default_grader: str | None = None,
) -> TaskSpec:
    """Parse `--prompts` argument.

    Accepts either:
    - a plain path (`workloads/e5/gsm8k32.json`), using `default_max_new_tokens` and `default_grader`
    - `name:path:max_new_tokens` or `name:path:max_new_tokens:grader`
    """
    p = Path(raw)
    if p.exists() or ":" not in raw:
        if default_max_new_tokens is None:
            raise ValueError(f"--prompts {raw!r}: pass --max-new-tokens or use name:path:max_new_tokens[:grader]")
        return TaskSpec(name=p.stem, prompts_path=p, max_new_tokens=default_max_new_tokens, grader=default_grader)

    parts = raw.split(":")
    if len(parts) not in (3, 4):
        raise ValueError(
            f"--prompts {raw!r}: expected a path or name:path:max_new_tokens[:grader]"
        )
    name, path_str, max_tok_str = parts[0], parts[1], parts[2]
    grader = parts[3] if len(parts) == 4 and parts[3] else default_grader
    try:
        max_tok = int(max_tok_str)
    except ValueError as exc:
        raise ValueError(f"--prompts {raw!r}: max_new_tokens must be an integer, got {max_tok_str!r}") from exc
    return TaskSpec(name=name, prompts_path=Path(path_str), max_new_tokens=max_tok, grader=grader)


@dataclass(frozen=True)
class VLLMPrompt:
    """One tokenized prompt ready for vLLM generate and/or score execution."""

    id: str
    task_group: str
    input_ids: tuple[int, ...]
    max_new_tokens: int
    grader: str | None = None
    score_continuation: tuple[int, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)


def parse_logit_prompts_spec(raw: str | int | None) -> int | None:
    """Parse `--logit-prompts`: 'all' (or None) -> None (every prompt), 0 -> none, N > 0 -> first N per task."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"logit_prompts must be 'all' or a non-negative integer, got {raw!r}")
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError(f"logit_prompts must be >= 0, got {raw}")
        return raw
    s = str(raw).strip().lower()
    if s in ("all", "none_limit"):
        return None
    try:
        n = int(s)
    except ValueError as exc:
        raise ValueError(f"logit_prompts must be 'all' or a non-negative integer, got {raw!r}") from exc
    if n < 0:
        raise ValueError(f"logit_prompts must be >= 0, got {n}")
    return n


def select_logit_prompt_ids(prompts: Sequence[VLLMPrompt], limit_per_task: int | None) -> list[str]:
    """Select prompt IDs for full-vocabulary logit capture (in prompt order)."""
    if limit_per_task == 0:
        return []
    counts: dict[str, int] = {}
    selected: list[str] = []
    for p in prompts:
        if not p.score_continuation:
            continue
        if limit_per_task is None:
            selected.append(p.id)
            continue
        c = counts.get(p.task_group, 0)
        if c < limit_per_task:
            selected.append(p.id)
            counts[p.task_group] = c + 1
    return selected


def infer_vendor_and_generation(
    device_name: str,
    cuda_version: str | None = None,
    hip_version: str | None = None,
) -> tuple[Vendor, str, str]:
    """Infer `(Vendor, short_device_name, generation)` from GPU device string and runtime."""
    low = device_name.lower()
    if hip_version or any(tag in low for tag in ("amd", "instinct", "radeon", "mi100", "mi210", "mi250", "mi300", "mi325", "mi350", "mi355")):
        vendor = Vendor.AMD
    elif cuda_version or any(tag in low for tag in ("nvidia", "a100", "h100", "h200", "b100", "b200", "l40", "rtx", "v100", "a10", "a6000")):
        vendor = Vendor.NVIDIA
    else:
        raise ValueError(
            f"cannot infer vendor from device {device_name!r} (cuda={cuda_version!r}, hip={hip_version!r}); "
            "pass --vendor and --generation explicitly"
        )

    m = re.search(r"\b(MI\d+[A-Z]*|A100|H100|H200|B100|B200|L40S?|V100|A10G?|RTX\s*\d+)\b", device_name, re.IGNORECASE)
    if m:
        short = m.group(1).upper().replace(" ", "")
    elif "gfx90a" in low:
        short = "MI210"
    elif "gfx942" in low:
        short = "MI300X"
    elif "gfx950" in low:
        short = "MI350"
    elif "gfx908" in low:
        short = "MI100"
    else:
        short = device_name.strip() or "unknown"

    if any(k in low for k in ("a100", "mi210", "mi250", "gfx90a")):
        gen = "gen-a"
    elif any(k in low for k in ("h100", "h200", "mi300", "mi325", "gfx942")):
        gen = "gen-h"
    elif any(k in low for k in ("b100", "b200", "mi350", "mi355", "gfx950")):
        gen = "gen-b"
    elif any(k in low for k in ("l40", "rtx 40", "rtx40")):
        gen = "gen-ada"
    else:
        gen = f"gen-{short.lower()}"
    return vendor, short, gen


def load_prompt_file(path: Path) -> tuple[list[dict[str, Any]], str, dict[str, Any] | None]:
    """Load a prompt JSON list, its SHA-256 hex digest, and optional sibling `.manifest.json`."""
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    entries = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: expected a non-empty JSON list of prompt entries")
    manifest_path = Path(f"{path}.manifest.json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if manifest is not None and manifest.get("n") is not None and manifest["n"] != len(entries):
        raise ValueError(f"{manifest_path} lists {manifest['n']} prompts, but {path} has {len(entries)}")
    return entries, digest, manifest


def tokenize_prompt_entry(entry: Mapping[str, Any], tokenizer: Any) -> tuple[tuple[int, ...], str | None]:
    """Tokenize one prompt entry following `scripts/run_workload.py` rules (Q59)."""
    given = [k for k in ("input_ids", "text", "messages") if k in entry]
    if len(given) != 1:
        raise ValueError(
            f"prompt {entry.get('id')!r} must have exactly one of input_ids, text, messages; got {given}"
        )
    if "input_ids" in entry:
        ids = [int(t) for t in entry["input_ids"]]
        text = None
        if tokenizer is not None and hasattr(tokenizer, "decode"):
            text = tokenizer.decode(ids, skip_special_tokens=False)
        return tuple(ids), text
    if tokenizer is None:
        raise ValueError(f"prompt {entry.get('id')!r} requires a tokenizer for {given[0]!r}")
    if "text" in entry:
        encoded = tokenizer(entry["text"], add_special_tokens=True)
        ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
        return tuple(int(t) for t in ids), str(entry["text"])
    rendered = tokenizer.apply_chat_template(
        entry["messages"],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
    )
    ids = rendered["input_ids"] if isinstance(rendered, Mapping) else rendered
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    prompt_text = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in entry["messages"])
    return tuple(int(t) for t in ids), prompt_text


def pack_topk_arrays(
    entries: Sequence[Sequence[tuple[int, float]] | None],
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack per-position top-K `(token_id, logprob)` sequences into `(ids[P, K], logprobs[P, K])`."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    n_pos = len(entries)
    ids = np.full((n_pos, k), TOP_K_PAD_ID, dtype=np.int32)
    lps = np.full((n_pos, k), np.nan, dtype=np.float64)
    for i, row in enumerate(entries):
        if row is None:
            continue
        for j, (tok_id, lp) in enumerate(row[:k]):
            ids[i, j] = int(tok_id)
            lps[i, j] = float(lp)
    return ids, lps


def save_topk_safetensors(data: Mapping[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    """Save `{prompt_id: (ids_int32, logprobs_float64)}` to a safetensors file."""
    tensors: dict[str, np.ndarray] = {}
    for pid, (ids, lps) in data.items():
        key = safe_key(pid)
        tensors[f"{key}/ids"] = np.ascontiguousarray(ids, dtype=np.int32)
        tensors[f"{key}/logprobs"] = np.ascontiguousarray(lps, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np_save_file(tensors, str(path))


def load_topk_safetensors(path: Path, prompt_ids: Sequence[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load `{prompt_id: (ids_int32, logprobs_float64)}` from a safetensors file."""
    raw = np_load_file(str(path))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pid in prompt_ids:
        key = safe_key(pid)
        id_k, lp_k = f"{key}/ids", f"{key}/logprobs"
        if id_k not in raw or lp_k not in raw:
            raise KeyError(f"{path}: missing top-K tensors for prompt {pid!r}")
        out[pid] = (raw[id_k], raw[lp_k])
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256sums(run_dir: Path) -> Path:
    """Write `SHA256SUMS` covering every regular file in `run_dir` except `SHA256SUMS` itself."""
    run_dir = Path(run_dir)
    out = run_dir / SHA256SUMS_FILE
    lines: list[str] = []
    for f in sorted(run_dir.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(run_dir).as_posix()
        if rel == SHA256SUMS_FILE:
            continue
        lines.append(f"{sha256_file(f)}  {rel}\n")
    out.write_text("".join(lines))
    return out


def verify_sha256sums(run_dir: Path) -> list[str]:
    """Verify every file listed in `run_dir/SHA256SUMS`; raises `ValueError` on any mismatch."""
    run_dir = Path(run_dir)
    manifest = run_dir / SHA256SUMS_FILE
    if not manifest.exists():
        raise FileNotFoundError(f"no {SHA256SUMS_FILE} in {run_dir}")
    checked: list[str] = []
    errors: list[str] = []
    for lineno, line in enumerate(manifest.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"line {lineno}: malformed entry {line!r}")
            continue
        expected, rel = parts[0], parts[1].lstrip("*")
        target = run_dir / rel
        if not target.is_file():
            errors.append(f"missing file: {rel}")
            continue
        actual = sha256_file(target)
        if actual != expected:
            errors.append(f"sha256 mismatch for {rel}: expected {expected[:12]}..., got {actual[:12]}...")
            continue
        checked.append(rel)
    if errors:
        raise ValueError(f"{run_dir} failed checksum verification:\n  - " + "\n  - ".join(errors))
    return checked


def load_run_bundle(run_dir: Path, verify: bool = True) -> dict[str, Any]:
    """Load a recorded vLLM run directory into a plain dictionary for replay or comparison."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {run_dir}")
    sums_path = run_dir / SHA256SUMS_FILE
    verified_files: list[str] | None = None
    if verify and sums_path.exists():
        verified_files = verify_sha256sums(run_dir)

    record = read_record(run_dir / RECORD_FILE)
    inputs = json.loads((run_dir / INPUTS_FILE).read_text())
    tokens_path = run_dir / TOKENS_FILE
    tokens = json.loads(tokens_path.read_text()) if tokens_path.exists() else None
    meta_path = run_dir / PROMPTS_META_FILE
    prompts_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    tok_str_path = run_dir / TOKEN_STRINGS_FILE
    token_strings = json.loads(tok_str_path.read_text()) if tok_str_path.exists() else {}
    scores_path = run_dir / TASK_SCORES_FILE
    task_scores = json.loads(scores_path.read_text()) if scores_path.exists() else None
    gen_lp_path = run_dir / GEN_LOGPROBS_FILE
    score_lp_path = run_dir / SCORE_LOGPROBS_FILE
    probe_logits_path = run_dir / PROBE_LOGITS_FILE

    return {
        "run_dir": run_dir,
        "record": record,
        "inputs": inputs,
        "tokens": tokens,
        "prompts_meta": prompts_meta,
        "token_strings": token_strings,
        "task_scores": task_scores,
        "gen_logprobs_path": gen_lp_path if gen_lp_path.exists() else None,
        "score_logprobs_path": score_lp_path if score_lp_path.exists() else None,
        "probe_logits_path": probe_logits_path if probe_logits_path.exists() else None,
        "verified_files": verified_files,
    }
