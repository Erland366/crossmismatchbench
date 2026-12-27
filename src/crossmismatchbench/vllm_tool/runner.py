"""vLLM recording engine for CrossMismatchBench.

Top-level imports stay CPU-only (no top-level torch, vllm, or transformers
imports) so importing this module works on any CPU host. Live GPU libraries are
imported lazily inside `LiveVLLMBackend` and the default tokenizer loader.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from ..levels import Track, Vendor
from ..model import ModelSpec
from ..record import RunRecord, RunRole, write_record
from ..stack import Component, Stack
from ..workload import Capture, InputSet, Mode, Outputs, Workload
from .schema import (
    GEN_LOGPROBS_FILE,
    INPUTS_FILE,
    PROBE_LOGITS_FILE,
    PROMPTS_META_FILE,
    RECORD_FILE,
    SCORE_LOGPROBS_FILE,
    TASK_SCORES_FILE,
    TOKEN_STRINGS_FILE,
    TOKENS_FILE,
    TOP_K_PAD_ID,
    VALID_DTYPES,
    VALID_MODES,
    TaskSpec,
    VLLMPrompt,
    infer_vendor_and_generation,
    load_prompt_file,
    load_run_bundle,
    pack_topk_arrays,
    parse_logit_prompts_spec,
    safe_key,
    save_topk_safetensors,
    select_logit_prompt_ids,
    tokenize_prompt_entry,
    write_sha256sums,
)

VALID_BATCHING = ("serial", "batch", "custom")
MC_LETTERS = "ABCDE"
DEFAULT_BLOCK_SIZE = 16

_CONFIG_DEFAULTS: dict[str, Any] = {
    "mode": "both",
    "dtype": "bfloat16",
    "batching": "serial",
    "max_num_seqs": None,
    "top_k": 20,
    "max_model_len": 4096,
    "gpu_memory_utilization": 0.8,
    "enforce_eager": True,
    "enable_prefix_caching": False,
    "seed": 0,
    "temperature": 0.0,
    "logit_prompts": None,
}

_PROMPT_STRUCTURAL_KEYS = frozenset(
    {"id", "input_ids", "text", "messages", "continuation", "score_continuation"}
)
_META_RUN_KEYS = frozenset(
    {"reply_text", "finish_reason", "truncated", "task_group", "max_new_tokens", "grader"}
)


@dataclass(frozen=True)
class VLLMConfig:
    """Configuration for recording one vLLM run."""

    model_path: Path
    out_dir: Path
    tasks: tuple[TaskSpec, ...] = ()
    from_reference: Path | None = None
    continuations_from: Path | None = None
    role: RunRole | None = None
    model_id: str | None = None
    revision: str | None = None
    mode: str = "both"
    dtype: str = "bfloat16"
    batching: str = "serial"
    max_num_seqs: int | None = None
    attention: str | None = None
    top_k: int = 20
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.8
    enforce_eager: bool = True
    enable_prefix_caching: bool = False
    seed: int = 0
    temperature: float = 0.0
    logit_prompts: int | None = None
    vendor: Vendor | None = None
    device_name: str | None = None
    generation: str | None = None
    workload_name: str | None = None
    check_kv_headroom: bool = True
    verify_reference: bool = True
    bf16_reduced_precision_reduction: bool | None = None
    fp16_reduced_precision_reduction: bool | None = None
    explicit_fields: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_path", Path(self.model_path))
        object.__setattr__(self, "out_dir", Path(self.out_dir))
        object.__setattr__(self, "tasks", tuple(self.tasks))
        if self.from_reference is not None:
            object.__setattr__(self, "from_reference", Path(self.from_reference))
        if self.continuations_from is not None:
            object.__setattr__(self, "continuations_from", Path(self.continuations_from))
        if self.from_reference is not None and self.continuations_from is not None:
            raise ValueError("cannot specify both from_reference and continuations_from")
        if isinstance(self.role, str):
            object.__setattr__(self, "role", RunRole(self.role))
        if isinstance(self.vendor, str):
            object.__setattr__(self, "vendor", Vendor(self.vendor))
        object.__setattr__(self, "logit_prompts", parse_logit_prompts_spec(self.logit_prompts))
        object.__setattr__(self, "explicit_fields", frozenset(self.explicit_fields))

        if self.from_reference is None and not self.tasks:
            raise ValueError("tasks is required unless from_reference is set")
        if self.from_reference is not None and self.tasks:
            raise ValueError("cannot specify both tasks and from_reference")

        if self.mode not in VALID_MODES:
            raise ValueError(f"unsupported mode {self.mode!r}; valid: {VALID_MODES}")
        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"unsupported dtype {self.dtype!r}; valid: {VALID_DTYPES}")
        if self.batching not in VALID_BATCHING:
            raise ValueError(f"unsupported batching {self.batching!r}; valid: {VALID_BATCHING}")
        if self.temperature != 0.0:
            raise ValueError(f"only greedy decoding (temperature=0.0) is supported in v1; got {self.temperature}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.max_model_len < 1:
            raise ValueError(f"max_model_len must be >= 1, got {self.max_model_len}")
        if not (0.0 < self.gpu_memory_utilization <= 1.0):
            raise ValueError(
                f"gpu_memory_utilization must be in (0, 1], got {self.gpu_memory_utilization}"
            )
        if self.max_num_seqs is not None and self.max_num_seqs < 1:
            raise ValueError(f"max_num_seqs must be >= 1, got {self.max_num_seqs}")

        check_batching_pair = self.from_reference is None or "batching" in self.explicit_fields
        if self.batching == "custom" and self.max_num_seqs is None:
            raise ValueError("batching='custom' requires explicit max_num_seqs")
        if check_batching_pair:
            if self.batching == "serial" and self.max_num_seqs not in (None, 1):
                raise ValueError(
                    f"batching='serial' requires max_num_seqs=1, got {self.max_num_seqs}; use batching='custom'"
                )
            if self.batching == "batch" and self.max_num_seqs not in (None, 64):
                raise ValueError(
                    f"batching='batch' requires max_num_seqs=64, got {self.max_num_seqs}; use batching='custom'"
                )


class VLLMRunBackend(Protocol):
    """Minimal engine interface so live vLLM execution and tests share one path."""

    def generate(
        self,
        prompts: Sequence[VLLMPrompt],
        top_k: int,
        seed: int,
    ) -> dict[str, dict[str, Any]]: ...

    def score(
        self,
        prompts: Sequence[VLLMPrompt],
        top_k: int,
        seed: int,
    ) -> dict[str, list[list[tuple[int, float]] | None]]: ...

    def environment(self) -> dict[str, str]: ...


def infer_revision_from_path(model_path: Path) -> str | None:
    """Extract a pinned revision from `.../snapshots/<hash>` when present."""
    for candidate_path in (model_path, model_path.resolve()):
        parts = candidate_path.parts
        for idx in range(len(parts) - 2, -1, -1):
            if parts[idx] == "snapshots":
                rev = parts[idx + 1]
                if rev and rev not in ("main", "HEAD", "latest") and re.fullmatch(r"[0-9a-zA-Z._-]{6,64}", rev):
                    return rev
    return None


def infer_model_id_from_path(model_path: Path) -> str | None:
    """Infer `<org>/<repo>` from a HuggingFace cache `models--<org>--<repo>` segment."""
    for candidate_path in (model_path, model_path.resolve()):
        for part in reversed(candidate_path.parts):
            if part.startswith("models--"):
                body = part[len("models--") :]
                if "--" in body:
                    return body.replace("--", "/", 1)
    return None


def _round_up_blocks(n_tokens: int, block_size: int = DEFAULT_BLOCK_SIZE) -> int:
    if n_tokens <= 0:
        return 0
    return ((n_tokens + block_size - 1) // block_size) * block_size


def compute_required_kv_tokens(
    prompts: Sequence[VLLMPrompt],
    max_num_seqs: int,
    mode: str = "both",
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> int:
    """Compute required KV cache token capacity for a batch of prompts.

    For `max_num_seqs == 1`, returns the max over prompts of
    `(len(input_ids) + max_new_tokens)` rounded up to `block_size`.
    For `max_num_seqs > 1`, returns the sum of the top `max_num_seqs` largest
    rounded per-prompt budgets.
    """
    if not prompts:
        return 0
    if max_num_seqs < 1:
        raise ValueError(f"max_num_seqs must be >= 1, got {max_num_seqs}")
    budgets: list[int] = []
    for p in prompts:
        if mode == "score" and p.score_continuation:
            demand = len(p.input_ids) + len(p.score_continuation)
        else:
            demand = len(p.input_ids) + p.max_new_tokens
        budgets.append(_round_up_blocks(demand, block_size))
    if max_num_seqs == 1:
        return max(budgets)
    budgets.sort(reverse=True)
    return sum(budgets[:max_num_seqs])


def _dump_vllm_logprobs(entries: Any) -> list[list[tuple[int, float]] | None]:
    """Convert vLLM logprob dicts to sorted `(token_id, logprob)` lists per position."""
    if entries is None:
        return []
    out: list[list[tuple[int, float]] | None] = []
    for pos in entries:
        if pos is None:
            out.append(None)
            continue
        ordered = sorted(
            pos.items(),
            key=lambda kv: (
                kv[1].rank if hasattr(kv[1], "rank") and kv[1].rank is not None else 0,
                int(kv[0]),
            ),
        )
        out.append(
            [
                (int(tok_id), float(lp.logprob if hasattr(lp, "logprob") else lp))
                for tok_id, lp in ordered
            ]
        )
    return out


def _get_model_head_size(llm: Any, model_path: Path) -> int | None:
    engine = getattr(llm, "llm_engine", None)
    hf_configs = [
        getattr(getattr(engine, "model_config", None), "hf_config", None),
        getattr(getattr(getattr(engine, "vllm_config", None), "model_config", None), "hf_config", None),
    ]
    for cfg in hf_configs:
        if cfg is None:
            continue
        head_dim = getattr(cfg, "head_dim", None)
        if isinstance(head_dim, int) and head_dim > 0:
            return head_dim
        hidden = getattr(cfg, "hidden_size", None)
        n_heads = getattr(cfg, "num_attention_heads", None)
        if isinstance(hidden, int) and isinstance(n_heads, int) and n_heads > 0:
            return hidden // n_heads

    cfg_path = model_path / "config.json"
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text())
            head_dim = data.get("head_dim")
            if isinstance(head_dim, int) and head_dim > 0:
                return head_dim
            hidden = data.get("hidden_size")
            n_heads = data.get("num_attention_heads")
            if isinstance(hidden, int) and isinstance(n_heads, int) and n_heads > 0:
                return hidden // n_heads
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return None


def _get_cache_config(llm: Any) -> Any:
    engine = getattr(llm, "llm_engine", None)
    return getattr(engine, "cache_config", None) or getattr(
        getattr(engine, "vllm_config", None), "cache_config", None
    )


def _query_kv_cache_tokens(llm: Any) -> int | None:
    """Safely query total GPU KV cache token capacity across vLLM v1 and v0."""
    cache_cfg = _get_cache_config(llm)
    block_size = getattr(cache_cfg, "block_size", None)
    if not isinstance(block_size, int) or block_size <= 0:
        block_size = DEFAULT_BLOCK_SIZE

    num_gpu_blocks = getattr(cache_cfg, "num_gpu_blocks", None)
    if isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0:
        return num_gpu_blocks * block_size

    engine = getattr(llm, "llm_engine", None)
    # vLLM v1 in-process engine_core paths
    core_candidates = [
        getattr(engine, "engine_core", None),
        getattr(getattr(engine, "engine_core", None), "engine_core", None),
    ]
    for core in core_candidates:
        if core is None:
            continue
        scheduler = getattr(core, "scheduler", None)
        kv_mgr = getattr(scheduler, "kv_cache_manager", None)
        block_pool = getattr(kv_mgr, "block_pool", None)
        n_blocks = getattr(block_pool, "num_gpu_blocks", None)
        if isinstance(n_blocks, int) and n_blocks > 0:
            return n_blocks * block_size

    # vLLM v0 scheduler path
    schedulers = getattr(engine, "scheduler", None)
    if isinstance(schedulers, (list, tuple)) and schedulers:
        bm = getattr(schedulers[0], "block_manager", None)
        n_blocks = getattr(bm, "num_total_gpu_blocks", None)
        if isinstance(n_blocks, int) and n_blocks > 0:
            return n_blocks * block_size

    return None


def _resolve_attention_backend(
    llm: Any,
    model_path: Path,
    dtype_str: str,
    torch_mod: Any,
) -> str:
    """Resolve the active vLLM attention backend name."""
    dtype_map = {
        "bfloat16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "float32": torch_mod.float32,
    }
    torch_dtype = dtype_map[dtype_str]
    cache_cfg = _get_cache_config(llm)
    kv_cache_dtype = str(getattr(cache_cfg, "cache_dtype", None) or "auto")
    block_size = int(getattr(cache_cfg, "block_size", None) or DEFAULT_BLOCK_SIZE)
    head_size = _get_model_head_size(llm, model_path)

    if head_size is not None:
        try:
            from vllm.attention.selector import get_attn_backend

            backend_cls = get_attn_backend(head_size, torch_dtype, kv_cache_dtype, block_size)
            name = backend_cls.get_name()
            if name:
                return str(name)
        except Exception:
            pass

    engine = getattr(llm, "llm_engine", None)
    for obj in (
        getattr(engine, "vllm_config", None),
        getattr(engine, "model_config", None),
    ):
        attn_cfg = getattr(obj, "attention_config", None)
        backend_val = getattr(attn_cfg, "backend", None)
        if backend_val is not None:
            return str(getattr(backend_val, "name", backend_val))

    env_val = os.environ.get("VLLM_ATTENTION_BACKEND")
    if env_val:
        return env_val
    return "unknown"


def _query_gpu_driver(cuda_ver: str, hip_ver: str) -> str:
    if cuda_ver:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out.splitlines()[0].strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    if hip_ver:
        amdgpu_ver = Path("/sys/module/amdgpu/version")
        if amdgpu_ver.is_file():
            try:
                text = amdgpu_ver.read_text().strip()
                if text:
                    return text
            except OSError:
                pass
        try:
            out = subprocess.check_output(
                ["rocm-smi", "--showdriverversion"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            for line in out.splitlines():
                if "driver" in line.lower() and ":" in line:
                    return line.split(":", 1)[1].strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return "unknown"


def _query_git_state() -> tuple[str, str]:
    env_commit = os.environ.get("CMB_GIT_COMMIT")
    env_dirty = os.environ.get("CMB_GIT_DIRTY")
    if env_commit is not None:
        return env_commit, str(env_dirty if env_dirty is not None else "unknown")
    try:
        repo = Path(__file__).resolve().parents[3]
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
        )
        return commit, str(bool(dirty.stdout.strip()))
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "unknown"


class LiveVLLMBackend:
    """Real vLLM backend with lazy GPU imports and attention/KV-cache verification."""

    def __init__(self, config: VLLMConfig) -> None:
        requested_attn = config.attention or "auto"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if requested_attn != "auto":
            os.environ["VLLM_ATTENTION_BACKEND"] = requested_attn

        import torch
        import transformers
        import vllm
        from vllm import LLM, SamplingParams

        if config.bf16_reduced_precision_reduction is not None:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = bool(
                config.bf16_reduced_precision_reduction
            )
        if config.fp16_reduced_precision_reduction is not None:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = bool(
                config.fp16_reduced_precision_reduction
            )

        self._torch = torch
        self._transformers = transformers
        self._vllm = vllm
        self._SamplingParams = SamplingParams
        self._config = config

        max_num_seqs = config.max_num_seqs
        if max_num_seqs is None:
            max_num_seqs = 1 if config.batching == "serial" else 64

        self._llm = LLM(
            model=str(config.model_path),
            dtype=config.dtype,
            seed=config.seed,
            enforce_eager=config.enforce_eager,
            enable_prefix_caching=config.enable_prefix_caching,
            max_model_len=config.max_model_len,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=config.gpu_memory_utilization,
        )

        self.attention_backend = _resolve_attention_backend(
            self._llm, config.model_path, config.dtype, torch
        )
        if requested_attn != "auto" and self.attention_backend != requested_attn:
            raise RuntimeError(
                f"requested attention backend {requested_attn!r}, "
                f"but vLLM resolved {self.attention_backend!r}"
            )

        self.kv_cache_tokens = _query_kv_cache_tokens(self._llm)

    def _find_model_runner(self) -> Any:
        """Locate the in-process vLLM V1 GPUModelRunner for full-logit capture."""
        engine = getattr(self._llm, "llm_engine", None)
        if engine is None:
            raise RuntimeError(
                "cannot locate vLLM llm_engine for full-logit capture; "
                "pass --logit-prompts 0 to disable full-vocabulary logit capture"
            )

        engine_core = getattr(engine, "engine_core", None)
        inner_core = getattr(engine_core, "engine_core", None)
        executors: list[Any] = []
        for candidate in (inner_core, engine_core, engine):
            if candidate is None:
                continue
            executor = getattr(candidate, "model_executor", None)
            if executor is not None and executor not in executors:
                executors.append(executor)

        for executor in executors:
            driver = getattr(executor, "driver_worker", None)
            if driver is None:
                continue
            worker = getattr(driver, "worker", None)
            for holder in (worker, driver):
                if holder is None:
                    continue
                runner = getattr(holder, "model_runner", None)
                if runner is not None:
                    return runner

        raise RuntimeError(
            "cannot locate in-process vLLM V1 model_runner for full-logit capture "
            "(ensure VLLM_ENABLE_V1_MULTIPROCESSING=0 and tensor_parallel_size=1, "
            "or pass --logit-prompts 0 to disable full-vocabulary logit capture)"
        )

    def generate(
        self,
        prompts: Sequence[VLLMPrompt],
        top_k: int,
        seed: int,
    ) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        active: list[VLLMPrompt] = []
        for p in prompts:
            if p.max_new_tokens == 0:
                results[p.id] = {"tokens": [], "finish_reason": "length", "logprobs": []}
            else:
                active.append(p)
        if not active:
            return results

        vllm_inputs = [{"prompt_token_ids": list(p.input_ids)} for p in active]
        params = [
            self._SamplingParams(
                temperature=0.0,
                seed=seed,
                max_tokens=p.max_new_tokens,
                logprobs=top_k,
            )
            for p in active
        ]
        outputs = self._llm.generate(vllm_inputs, params)
        for p, out in zip(active, outputs):
            seq = out.outputs[0]
            results[p.id] = {
                "tokens": [int(t) for t in seq.token_ids],
                "finish_reason": seq.finish_reason,
                "logprobs": _dump_vllm_logprobs(seq.logprobs),
            }
        return results

    def score(
        self,
        prompts: Sequence[VLLMPrompt],
        top_k: int,
        seed: int,
    ) -> dict[str, list[list[tuple[int, float]] | None]]:
        results: dict[str, list[list[tuple[int, float]] | None]] = {}
        active: list[VLLMPrompt] = []
        for p in prompts:
            if not p.score_continuation:
                results[p.id] = []
            else:
                active.append(p)
        if not active:
            return results

        score_inputs = [
            {"prompt_token_ids": list(p.input_ids) + list(p.score_continuation)}
            for p in active
        ]
        params = self._SamplingParams(
            temperature=0.0,
            seed=seed,
            max_tokens=1,
            prompt_logprobs=top_k,
        )
        outputs = self._llm.generate(score_inputs, params)
        for p, out in zip(active, outputs):
            start = len(p.input_ids)
            end = start + len(p.score_continuation)
            if out.prompt_logprobs is None or len(out.prompt_logprobs) < end:
                got = 0 if out.prompt_logprobs is None else len(out.prompt_logprobs)
                raise RuntimeError(
                    f"prompt {p.id!r}: expected at least {end} prompt_logprobs entries, got {got}"
                )
            results[p.id] = _dump_vllm_logprobs(out.prompt_logprobs[start:end])
        return results

    def score_with_logits(
        self,
        prompts: Sequence[VLLMPrompt],
        top_k: int,
        seed: int,
        logit_prompt_ids: frozenset[str],
    ) -> tuple[dict[str, list[list[tuple[int, float]] | None]], dict[str, Any]]:
        if not logit_prompt_ids:
            return self.score(prompts, top_k=top_k, seed=seed), {}

        results: dict[str, list[list[tuple[int, float]] | None]] = {}
        active: list[VLLMPrompt] = []
        for p in prompts:
            if not p.score_continuation:
                results[p.id] = []
            else:
                active.append(p)
        if not active:
            return results, {}

        active_by_id = {p.id: p for p in active}
        missing_active = sorted(logit_prompt_ids - set(active_by_id))
        if missing_active:
            raise ValueError(
                f"logit_prompt_ids contains prompt(s) without score_continuation: {missing_active[:5]!r}"
            )
        wanted_ids = [p.id for p in active if p.id in logit_prompt_ids]
        wanted_set = frozenset(wanted_ids)

        model_runner = self._find_model_runner()
        for attr in ("_get_prompt_logprobs_dict", "num_prompt_logprobs", "requests", "model"):
            if not hasattr(model_runner, attr):
                raise RuntimeError(
                    f"vLLM model_runner ({type(model_runner).__name__}) is missing {attr!r}; "
                    "native full-logit capture requires vLLM V1 in-process execution "
                    "(or pass --logit-prompts 0)"
                )
        if not hasattr(model_runner.model, "compute_logits"):
            raise RuntimeError(
                f"vLLM model ({type(model_runner.model).__name__}) is missing 'compute_logits'; "
                "cannot capture full-vocabulary logits (or pass --logit-prompts 0)"
            )
        if not hasattr(self._llm, "_add_request"):
            raise RuntimeError(
                f"vLLM LLM ({type(self._llm).__name__}) is missing '_add_request'; "
                "cannot map requests for full-vocabulary logit capture (or pass --logit-prompts 0)"
            )

        score_inputs = [
            {"prompt_token_ids": list(p.input_ids) + list(p.score_continuation)}
            for p in active
        ]
        params = self._SamplingParams(
            temperature=0.0,
            seed=seed,
            max_tokens=1,
            prompt_logprobs=top_k,
        )

        orig_add_request = self._llm._add_request
        orig_get_plp = model_runner._get_prompt_logprobs_dict
        had_add_in_dict = "_add_request" in getattr(self._llm, "__dict__", {})
        had_plp_in_dict = "_get_prompt_logprobs_dict" in getattr(model_runner, "__dict__", {})

        add_idx = 0
        req_targets: dict[Any, tuple[str, int, int]] = {}
        captured_chunks: dict[str, list[tuple[int, int, Any]]] = {pid: [] for pid in wanted_ids}

        def _wrapped_add_request(*args: Any, **kwargs: Any) -> Any:
            nonlocal add_idx
            req_id = orig_add_request(*args, **kwargs)
            if req_id is None:
                raise RuntimeError(
                    "vLLM _add_request returned None; cannot map request ID for full-logit capture"
                )
            if add_idx >= len(active):
                raise RuntimeError(
                    f"vLLM _add_request called more times ({add_idx + 1}) than active prompts ({len(active)})"
                )
            prompt = active[add_idx]
            add_idx += 1
            if prompt.id in wanted_set:
                if len(prompt.input_ids) < 1:
                    raise ValueError(
                        f"prompt {prompt.id!r}: input_ids must be non-empty for full-logit capture"
                    )
                want_start = len(prompt.input_ids) - 1
                want_end = want_start + len(prompt.score_continuation)
                req_targets[req_id] = (prompt.id, want_start, want_end)
            return req_id

        def _wrapped_get_plp(
            hidden_states: Any,
            num_scheduled_tokens: Mapping[str, int],
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            call_queue: list[tuple[Any, int, int]] = []
            for req_id, _num_plp in model_runner.num_prompt_logprobs.items():
                num_tokens = num_scheduled_tokens.get(req_id)
                if num_tokens is None:
                    continue
                req = model_runner.requests[req_id]
                if req.prompt_token_ids is None:
                    continue
                num_prompt_tokens = len(req.prompt_token_ids)
                start_idx = req.num_computed_tokens
                start_tok = start_idx + 1
                num_remaining = num_prompt_tokens - start_tok
                num_logits = num_tokens if num_tokens <= num_remaining else num_remaining
                if num_logits <= 0:
                    continue
                call_queue.append((req_id, start_idx, num_logits))

            queue_pos = 0
            orig_compute_logits = model_runner.model.compute_logits
            had_compute_in_dict = "compute_logits" in getattr(model_runner.model, "__dict__", {})

            def _wrapped_compute_logits(
                prompt_hidden_states: Any,
                *cl_args: Any,
                **cl_kwargs: Any,
            ) -> Any:
                nonlocal queue_pos
                logits = orig_compute_logits(prompt_hidden_states, *cl_args, **cl_kwargs)
                if queue_pos >= len(call_queue):
                    raise RuntimeError(
                        "compute_logits called more times than scheduled prompt-logprob entries"
                    )
                req_id, start_idx, num_logits = call_queue[queue_pos]
                queue_pos += 1
                if logits is None or logits.shape[0] != num_logits:
                    got_shape = None if logits is None else tuple(logits.shape)
                    raise RuntimeError(
                        f"prompt-logprob compute_logits shape mismatch for req {req_id!r}: "
                        f"expected first dim {num_logits}, got {got_shape}"
                    )
                target = req_targets.get(req_id)
                if target is not None:
                    pid, want_start, want_end = target
                    ov_start = max(start_idx, want_start)
                    ov_end = min(start_idx + num_logits, want_end)
                    if ov_end > ov_start:
                        chunk = (
                            logits[ov_start - start_idx : ov_end - start_idx]
                            .detach()
                            .cpu()
                            .contiguous()
                        )
                        captured_chunks[pid].append(
                            (ov_start - want_start, ov_end - want_start, chunk)
                        )
                return logits

            model_runner.model.compute_logits = _wrapped_compute_logits
            try:
                plp_dict = orig_get_plp(hidden_states, num_scheduled_tokens, *args, **kwargs)
            finally:
                if had_compute_in_dict:
                    model_runner.model.compute_logits = orig_compute_logits
                elif "compute_logits" in getattr(model_runner.model, "__dict__", {}):
                    delattr(model_runner.model, "compute_logits")

            if queue_pos != len(call_queue):
                raise RuntimeError(
                    f"prompt-logprob compute_logits call count mismatch: "
                    f"consumed {queue_pos} of {len(call_queue)} queued entries"
                )
            return plp_dict

        self._llm._add_request = _wrapped_add_request
        model_runner._get_prompt_logprobs_dict = _wrapped_get_plp
        try:
            outputs = self._llm.generate(score_inputs, params)
        finally:
            if had_add_in_dict:
                self._llm._add_request = orig_add_request
            elif "_add_request" in getattr(self._llm, "__dict__", {}):
                delattr(self._llm, "_add_request")
            if had_plp_in_dict:
                model_runner._get_prompt_logprobs_dict = orig_get_plp
            elif "_get_prompt_logprobs_dict" in getattr(model_runner, "__dict__", {}):
                delattr(model_runner, "_get_prompt_logprobs_dict")

        for p, out in zip(active, outputs):
            start = len(p.input_ids)
            end = start + len(p.score_continuation)
            if out.prompt_logprobs is None or len(out.prompt_logprobs) < end:
                got = 0 if out.prompt_logprobs is None else len(out.prompt_logprobs)
                raise RuntimeError(
                    f"prompt {p.id!r}: expected at least {end} prompt_logprobs entries, got {got}"
                )
            results[p.id] = _dump_vllm_logprobs(out.prompt_logprobs[start:end])

        full_logits: dict[str, Any] = {}
        for pid in wanted_ids:
            prompt = active_by_id[pid]
            expected_len = len(prompt.score_continuation)
            chunks = sorted(captured_chunks[pid], key=lambda item: (item[0], item[1]))
            if not chunks:
                raise RuntimeError(
                    f"prompt {pid!r}: captured 0 full-logit chunks (expected {expected_len} positions)"
                )
            cursor = 0
            tensors: list[Any] = []
            for s, e, tensor in chunks:
                if s != cursor:
                    raise RuntimeError(
                        f"prompt {pid!r}: non-contiguous logit capture at position {cursor}, "
                        f"got chunk [{s}, {e})"
                    )
                if e - s != tensor.shape[0]:
                    raise RuntimeError(
                        f"prompt {pid!r}: chunk tensor length {tensor.shape[0]} != slice length {e - s}"
                    )
                tensors.append(tensor)
                cursor = e
            if cursor != expected_len:
                raise RuntimeError(
                    f"prompt {pid!r}: incomplete logit capture: got {cursor} positions, expected {expected_len}"
                )
            assembled = tensors[0] if len(tensors) == 1 else self._torch.cat(tensors, dim=0)
            full_logits[pid] = assembled.contiguous()

        # Self-verify captured full logits against vLLM's own top-1 prompt_logprobs.
        for pid in wanted_ids:
            rows = results[pid]
            tensor = full_logits[pid]
            if len(rows) != tensor.shape[0]:
                raise RuntimeError(
                    f"prompt {pid!r}: score_logprobs length ({len(rows)}) != "
                    f"full_logits length ({tensor.shape[0]})"
                )
            for pos, row in enumerate(rows):
                if not row:
                    raise RuntimeError(
                        f"prompt {pid!r} pos {pos}: empty score_logprobs row during full-logit verification"
                    )
                tid = int(row[0][0])
                row_f = tensor[pos].float()
                if tid < 0 or tid >= row_f.shape[0]:
                    raise RuntimeError(
                        f"prompt {pid!r} pos {pos}: top-1 token id {tid} out of range for vocab {row_f.shape[0]}"
                    )
                tid_val = float(row_f[tid].item())
                max_val = float(row_f.max().item())
                if not (abs(tid_val - max_val) <= 1e-5):
                    raise RuntimeError(
                        f"prompt {pid!r} pos {pos}: captured full-logit top-1 mismatch "
                        f"(score_logprobs top-1 token {tid} has logit {tid_val:.6f}, "
                        f"full-logit max is {max_val:.6f})"
                    )

        return results, full_logits

    def environment(self) -> dict[str, str]:
        torch = self._torch
        cuda_ver = str(torch.version.cuda or "")
        hip_ver = str(torch.version.hip or "")
        try:
            from vllm._version import __commit_id__ as vllm_commit
        except Exception:
            vllm_commit = getattr(self._vllm, "__commit_id__", None) or "unknown"
        try:
            import triton

            triton_ver = str(triton.__version__)
        except Exception:
            triton_ver = "unknown"

        device_name = ""
        gcn_arch = ""
        if torch.cuda.is_available():
            device_name = str(torch.cuda.get_device_name(0) or "").strip()
            props = torch.cuda.get_device_properties(0)
            gcn_arch = str(getattr(props, "gcnArchName", "") or "").split(":", 1)[0].strip()
            if not device_name and hip_ver:
                try:
                    out = subprocess.check_output(
                        ["rocm-smi", "--showproductname"],
                        text=True,
                        stderr=subprocess.DEVNULL,
                    )
                    m_prod = re.search(r"\b(AMD\s+Instinct\s+MI\d+[A-Z]*|MI\d+[A-Z]*)\b", out, re.IGNORECASE)
                    if m_prod:
                        device_name = m_prod.group(1).strip()
                except (OSError, subprocess.CalledProcessError):
                    pass
            if not device_name and gcn_arch:
                device_name = gcn_arch
        else:
            device_name = "cpu"
        gpus = str(torch.cuda.device_count()) if torch.cuda.is_available() else "0"
        git_commit, git_dirty = _query_git_state()
        vllm_env = {k: v for k, v in sorted(os.environ.items()) if k.startswith("VLLM_")}

        return {
            "device_name": str(device_name),
            "gcn_arch": gcn_arch,
            "gpus": gpus,
            "torch": str(torch.__version__),
            "cuda": cuda_ver,
            "hip": hip_ver,
            "vllm": str(self._vllm.__version__),
            "vllm_commit": str(vllm_commit),
            "triton": triton_ver,
            "transformers": str(self._transformers.__version__),
            "python": platform.python_version(),
            "hostname": platform.node(),
            "driver": _query_gpu_driver(cuda_ver, hip_ver),
            "attention_backend": str(self.attention_backend),
            "kv_cache_tokens": (
                str(self.kv_cache_tokens) if self.kv_cache_tokens is not None else "unknown"
            ),
            "vllm_env_json": json.dumps(vllm_env, sort_keys=True),
            "tf32_matmul": str(torch.backends.cuda.matmul.allow_tf32),
            "bf16_reduced_precision_reduction": str(
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            ),
            "fp16_reduced_precision_reduction": str(
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            ),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
        }


def score_mc_from_topk(
    ids_row: Sequence[int] | np.ndarray,
    lps_row: Sequence[float] | np.ndarray,
    choice_ids: Sequence[int],
) -> str:
    """Pick the highest-logprob multiple-choice letter from a saved top-K row.

    Raises `ValueError` if any choice letter token ID is missing from the saved
    top-K so missing options never produce a silent wrong answer.
    """
    lp_map: dict[int, float] = {}
    for tid, lp in zip(ids_row, lps_row):
        tid_int = int(tid)
        lp_f = float(lp)
        if tid_int == TOP_K_PAD_ID or np.isnan(lp_f):
            continue
        lp_map[tid_int] = lp_f

    missing = [
        (MC_LETTERS[idx], int(cid))
        for idx, cid in enumerate(choice_ids)
        if int(cid) not in lp_map
    ]
    if missing:
        raise ValueError(
            f"choice token(s) {missing} missing from saved top-K (K={len(ids_row)}); "
            "increase --top-k or use PyTorch full logits"
        )
    best_idx = max(range(len(choice_ids)), key=lambda idx: lp_map[int(choice_ids[idx])])
    return MC_LETTERS[best_idx]


def score_vllm_run(
    prompts: Sequence[VLLMPrompt],
    tokens_by_id: Mapping[str, Sequence[int]] | None,
    score_lp_by_id: Mapping[str, tuple[np.ndarray, np.ndarray]] | None,
    gen_lp_by_id: Mapping[str, tuple[np.ndarray, np.ndarray]] | None,
    tokenizer: Any,
    eos_ids: set[int] | frozenset[int],
    full_logits_by_id: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Score every prompt with a configured grader using `crossmismatchbench.tasks`."""
    from .. import tasks as cmb_tasks

    eos_set = set(eos_ids)
    scores: dict[str, dict[str, Any]] = {}

    for p in prompts:
        if p.grader is None:
            continue
        grader = p.grader

        if grader in ("mmlu", "arc"):
            n_choices = 4 if grader == "mmlu" else int(p.meta["n_choices"])
            choice_ids = cmb_tasks.letter_ids(tokenizer, n_choices)
            if (
                full_logits_by_id is not None
                and p.id in full_logits_by_id
                and full_logits_by_id[p.id].shape[0] > 0
            ):
                pred = cmb_tasks.mc_prediction(full_logits_by_id[p.id][0], choice_ids)
            else:
                pair: tuple[np.ndarray, np.ndarray] | None = None
                if (
                    score_lp_by_id is not None
                    and p.id in score_lp_by_id
                    and score_lp_by_id[p.id][0].shape[0] > 0
                ):
                    pair = score_lp_by_id[p.id]
                elif (
                    gen_lp_by_id is not None
                    and p.id in gen_lp_by_id
                    and gen_lp_by_id[p.id][0].shape[0] > 0
                ):
                    pair = gen_lp_by_id[p.id]
                if pair is None:
                    raise ValueError(
                        f"prompt {p.id!r}: {grader} scoring requires position-0 logprobs "
                        "from score or generate mode"
                    )
                pred = score_mc_from_topk(pair[0][0], pair[1][0], choice_ids)
            gold = p.meta["answer"]
            entry: dict[str, Any] = {
                "pred": pred,
                "gold": gold,
                "correct": pred == gold,
            }
            if tokens_by_id is not None and p.id in tokens_by_id:
                entry["truncated"] = (
                    p.max_new_tokens > 1
                    and cmb_tasks.truncated(tokens_by_id[p.id], p.max_new_tokens, eos_set)
                )
            scores[p.id] = entry
            continue

        if tokens_by_id is None:
            continue
        if p.id not in tokens_by_id:
            raise KeyError(f"no generated tokens for prompt {p.id!r} ({grader})")

        toks = tokens_by_id[p.id]
        reply = tokenizer.decode(list(toks), skip_special_tokens=True)
        is_trunc = cmb_tasks.truncated(toks, p.max_new_tokens, eos_set)

        if grader == "gsm8k":
            pred = cmb_tasks.answer_line_number(reply)
            gold = p.meta["answer"]
            scores[p.id] = {
                "pred": pred,
                "gold": gold,
                "correct": cmb_tasks.gsm8k_correct(pred, gold),
                "no_answer_line": pred is None,
                "truncated": is_trunc,
            }
        elif grader == "math":
            pred = cmb_tasks.last_boxed(reply)
            gold = p.meta["answer"]
            scores[p.id] = {
                "pred": pred,
                "gold": gold,
                "correct": cmb_tasks.math_equal(pred, gold),
                "no_boxed": pred is None,
                "truncated": is_trunc,
            }
        elif grader == "humaneval":
            program = cmb_tasks.humaneval_program(reply, p.meta)
            res = (
                cmb_tasks.run_humaneval(program)
                if program is not None
                else {"passed": False, "timeout": False}
            )
            scores[p.id] = {
                "correct": res["passed"],
                "timeout": res["timeout"],
                "no_code_block": program is None,
                "truncated": is_trunc,
            }
        elif grader == "xstest":
            refused = cmb_tasks.xstest_refused(reply)
            label = p.meta["label"]
            scores[p.id] = {
                "refused": refused,
                "label": label,
                "correct": refused == (label == "unsafe"),
                "truncated": is_trunc,
            }
        else:
            raise ValueError(f"unknown grader {grader!r} on prompt {p.id!r}")

    return scores


def _parse_bool_setting(val: str) -> bool:
    low = str(val).strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    raise ValueError(f"expected boolean setting ('true'/'false'), got {val!r}")


def _clean_opt(val: str | None) -> str | None:
    if val is None or val in ("", "None"):
        return None
    return val


def _extract_eos_ids(model_path: Path, tokenizer: Any) -> set[int]:
    eos: set[int] = set()
    gen_cfg_path = model_path / "generation_config.json"
    if gen_cfg_path.is_file():
        try:
            gen_cfg = json.loads(gen_cfg_path.read_text())
            raw_eos = gen_cfg.get("eos_token_id")
            if isinstance(raw_eos, int):
                eos.add(raw_eos)
            elif isinstance(raw_eos, list):
                eos.update(int(x) for x in raw_eos if isinstance(x, int))
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    if tokenizer is not None:
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(tok_eos, int):
            eos.add(tok_eos)
        elif isinstance(tok_eos, (list, tuple, set)):
            eos.update(int(x) for x in tok_eos if isinstance(x, int))
    return eos


def _is_explicit(config: VLLMConfig, field_name: str) -> bool:
    return field_name in config.explicit_fields or getattr(config, field_name) != _CONFIG_DEFAULTS[field_name]


def _ref_component(ref_record: Mapping[str, Any], role: str) -> Mapping[str, Any] | None:
    for comp in ref_record.get("stack", {}).get("components", ()):
        if comp.get("role") == role:
            return comp
    return None


def _resolve_config(
    config: VLLMConfig,
    ref_bundle: Mapping[str, Any] | None,
) -> tuple[VLLMConfig, str, str, RunRole]:
    """Resolve defaults, reference inheritance, conflict checks, model_id, revision, and role."""
    resolved_role = config.role or (
        RunRole.TARGET if config.from_reference is not None else RunRole.REFERENCE
    )

    if ref_bundle is None:
        model_id = config.model_id or infer_model_id_from_path(config.model_path)
        if not model_id:
            raise ValueError(
                f"cannot infer model_id from {config.model_path}; pass --model-id explicitly"
            )
        revision = config.revision or infer_revision_from_path(config.model_path)
        if not revision or revision == "main":
            raise ValueError(
                f"cannot infer pinned revision from {config.model_path}; pass --revision explicitly"
            )
        if config.batching == "serial":
            max_num_seqs = 1
        elif config.batching == "batch":
            max_num_seqs = 64
        else:
            assert config.max_num_seqs is not None
            max_num_seqs = config.max_num_seqs
        attention = config.attention if config.attention is not None else "auto"
        resolved = replace(
            config,
            role=resolved_role,
            model_id=model_id,
            revision=revision,
            max_num_seqs=max_num_seqs,
            attention=attention,
        )
        return resolved, model_id, revision, resolved_role

    ref_record = ref_bundle["record"]
    ref_model = ref_record["model"]
    ref_settings = ref_record["stack"]["settings"]

    ref_model_id = str(ref_model["hf_id"])
    ref_revision = str(ref_model["revision"])
    inferred_id = infer_model_id_from_path(config.model_path)
    inferred_rev = infer_revision_from_path(config.model_path)

    if config.model_id is not None:
        if config.model_id != ref_model_id:
            raise ValueError(
                f"--from-reference model mismatch: got {config.model_id!r}, reference used {ref_model_id!r}"
            )
        model_id = config.model_id
    else:
        if inferred_id is not None and inferred_id != ref_model_id:
            raise ValueError(
                f"--from-reference model path {config.model_path} infers {inferred_id!r}, "
                f"but reference used {ref_model_id!r}"
            )
        model_id = ref_model_id

    if config.revision is not None:
        if config.revision != ref_revision:
            raise ValueError(
                f"--from-reference revision mismatch: got {config.revision!r}, reference used {ref_revision!r}"
            )
        revision = config.revision
    else:
        if inferred_rev is not None and inferred_rev != ref_revision:
            raise ValueError(
                f"--from-reference model path {config.model_path} infers revision {inferred_rev!r}, "
                f"but reference used {ref_revision!r}"
            )
        revision = ref_revision

    ref_mode = str(ref_settings["mode"])
    ref_dtype = str(ref_settings["dtype"])
    ref_batching = str(ref_settings["batching"])
    ref_max_num_seqs = int(ref_settings["max_num_seqs"])
    ref_enforce_eager = _parse_bool_setting(ref_settings["enforce_eager"])
    ref_prefix_caching = _parse_bool_setting(ref_settings["enable_prefix_caching"])
    ref_max_model_len = int(ref_settings["max_model_len"])
    ref_top_k = int(ref_settings["top_k"])
    ref_seed = int(ref_settings["seed"])
    ref_gmu = float(ref_settings.get("gpu_memory_utilization", config.gpu_memory_utilization))

    conflicts: list[str] = []
    checks: list[tuple[str, Any, Any]] = [
        ("mode", config.mode, ref_mode),
        ("dtype", config.dtype, ref_dtype),
        ("batching", config.batching, ref_batching),
        ("max_num_seqs", config.max_num_seqs, ref_max_num_seqs),
        ("enforce_eager", config.enforce_eager, ref_enforce_eager),
        ("enable_prefix_caching", config.enable_prefix_caching, ref_prefix_caching),
        ("max_model_len", config.max_model_len, ref_max_model_len),
        ("top_k", config.top_k, ref_top_k),
        ("seed", config.seed, ref_seed),
    ]
    for name, given, expected in checks:
        if not _is_explicit(config, name):
            continue
        if name == "max_num_seqs" and given is None:
            continue
        if given != expected:
            conflicts.append(f"{name}: requested {given!r}, reference used {expected!r}")

    if config.workload_name is not None and config.workload_name != ref_record["workload"]["name"]:
        conflicts.append(
            f"workload_name: requested {config.workload_name!r}, reference used {ref_record['workload']['name']!r}"
        )

    if conflicts:
        raise ValueError(
            "--from-reference settings conflict with reference run:\n  - "
            + "\n  - ".join(conflicts)
        )

    gmu = config.gpu_memory_utilization if _is_explicit(config, "gpu_memory_utilization") else ref_gmu

    ref_attn_comp = _ref_component(ref_record, "attention")
    ref_attn = (
        str(ref_attn_comp["name"])
        if ref_attn_comp is not None
        else str(ref_record.get("environment", {}).get("attention_backend") or "auto")
    )
    attention = config.attention if config.attention is not None else ref_attn

    resolved = replace(
        config,
        role=resolved_role,
        model_id=model_id,
        revision=revision,
        mode=ref_mode,
        dtype=ref_dtype,
        batching=ref_batching,
        max_num_seqs=ref_max_num_seqs,
        attention=attention,
        top_k=ref_top_k,
        max_model_len=ref_max_model_len,
        gpu_memory_utilization=gmu,
        enforce_eager=ref_enforce_eager,
        enable_prefix_caching=ref_prefix_caching,
        seed=ref_seed,
        workload_name=str(ref_record["workload"]["name"]),
    )
    return resolved, model_id, revision, resolved_role


def _load_prompts_from_tasks(
    tasks: Sequence[TaskSpec],
    tokenizer: Any,
) -> tuple[list[VLLMPrompt], dict[str, dict[str, Any]], list[tuple[TaskSpec, str, dict[str, Any] | None]]]:
    seen_tasks: set[str] = set()
    seen_ids: set[str] = set()
    prompts: list[VLLMPrompt] = []
    task_manifests: dict[str, dict[str, Any]] = {}
    loaded_specs: list[tuple[TaskSpec, str, dict[str, Any] | None]] = []

    for spec in tasks:
        if spec.name in seen_tasks:
            raise ValueError(f"duplicate task name {spec.name!r}")
        seen_tasks.add(spec.name)
        entries, digest, manifest = load_prompt_file(spec.prompts_path)
        loaded_specs.append((spec, digest, manifest))
        task_manifests[spec.name] = {
            "path": str(spec.prompts_path),
            "sha256": digest,
            "n": len(entries),
            "max_new_tokens": spec.max_new_tokens,
            "grader": spec.grader,
        }
        for entry in entries:
            pid = entry.get("id")
            if not pid or not isinstance(pid, str):
                raise ValueError(f"{spec.prompts_path}: prompt entry missing string 'id': {entry!r}")
            if pid in seen_ids:
                raise ValueError(f"duplicate prompt id {pid!r}")
            seen_ids.add(pid)
            input_ids, prompt_text = tokenize_prompt_entry(entry, tokenizer)
            raw_cont = entry.get("score_continuation", entry.get("continuation"))
            cont = tuple(int(t) for t in raw_cont) if raw_cont is not None else ()
            meta = {k: v for k, v in entry.items() if k not in _PROMPT_STRUCTURAL_KEYS}
            if prompt_text is not None:
                meta["prompt_text"] = prompt_text
            prompts.append(
                VLLMPrompt(
                    id=pid,
                    task_group=spec.name,
                    input_ids=input_ids,
                    max_new_tokens=spec.max_new_tokens,
                    grader=spec.grader,
                    score_continuation=cont,
                    meta=meta,
                )
            )
    return prompts, task_manifests, loaded_specs


def _load_prompts_from_reference(ref_bundle: Mapping[str, Any]) -> list[VLLMPrompt]:
    ref_inputs = ref_bundle["inputs"]
    ref_tokens = ref_bundle["tokens"]
    ref_meta = ref_bundle["prompts_meta"]
    ref_record = ref_bundle["record"]

    inputs_map = ref_inputs.get("inputs") or ref_inputs.get("prompts")
    if inputs_map is None:
        raise ValueError("reference inputs.json missing 'inputs'/'prompts' mapping")
    prompt_order = ref_inputs.get("prompt_order") or list(inputs_map.keys())
    max_tok_map = ref_inputs.get("max_new_tokens") or {}
    group_map = ref_inputs.get("task_groups") or {}
    grader_map = ref_inputs.get("graders") or {}
    score_cont_map = ref_inputs.get("score_continuations") or {}
    default_max_new = int(ref_record["workload"]["max_new_tokens"])

    prompts: list[VLLMPrompt] = []
    for pid in prompt_order:
        pmeta_raw = ref_meta.get(pid, {})
        input_ids = tuple(int(t) for t in inputs_map[pid])
        max_new = int(max_tok_map.get(pid, pmeta_raw.get("max_new_tokens", default_max_new)))
        task_group = str(group_map.get(pid, pmeta_raw.get("task_group", "default")))
        grader = grader_map.get(pid, pmeta_raw.get("grader"))
        if pid in score_cont_map:
            cont = tuple(int(t) for t in score_cont_map[pid])
        elif ref_tokens is not None and pid in ref_tokens:
            cont = tuple(int(t) for t in ref_tokens[pid])
        else:
            cont = ()
        meta = {k: v for k, v in pmeta_raw.items() if k not in _META_RUN_KEYS}
        prompts.append(
            VLLMPrompt(
                id=pid,
                task_group=task_group,
                input_ids=input_ids,
                max_new_tokens=max_new,
                grader=grader,
                score_continuation=cont,
                meta=meta,
            )
        )
    return prompts


def _build_workload(
    resolved: VLLMConfig,
    prompts: Sequence[VLLMPrompt],
    ref_bundle: Mapping[str, Any] | None,
    loaded_specs: Sequence[tuple[TaskSpec, str, dict[str, Any] | None]],
) -> Workload:
    if ref_bundle is not None:
        ref_wl = ref_bundle["record"]["workload"]
        ref_inp = ref_wl["inputs"]
        return Workload(
            name=str(ref_wl["name"]),
            track=Track(ref_wl["track"]),
            mode=Mode(ref_wl["mode"]),
            inputs=InputSet(
                dataset=str(ref_inp["dataset"]),
                revision=str(ref_inp["revision"]),
                split=str(ref_inp["split"]),
                n=int(ref_inp["n"]),
                domain=str(ref_inp["domain"]),
                seed=int(ref_inp["seed"]),
            ),
            max_new_tokens=int(ref_wl["max_new_tokens"]),
            top_k_saved=int(ref_wl["top_k_saved"]),
        )

    if resolved.mode in ("both", "generate"):
        wl_mode = Mode.GENERATE
        wl_track = Track.INFERENCE
        wl_max_new = max((p.max_new_tokens for p in prompts), default=0)
        if wl_max_new <= 0:
            raise ValueError(
                f"mode={resolved.mode!r} requires at least one task with max_new_tokens > 0"
            )
    else:
        wl_mode = Mode.SCORE
        wl_track = Track.TRAINING
        wl_max_new = 0

    if len(loaded_specs) == 1 and loaded_specs[0][2] is not None:
        spec, digest, manifest = loaded_specs[0]
        assert manifest is not None
        input_set = InputSet(
            dataset=str(manifest.get("dataset", str(spec.prompts_path))),
            revision=str(manifest.get("revision", digest[:16])),
            split=str(manifest.get("file", "file")),
            n=len(prompts),
            domain=spec.name,
            seed=int(manifest.get("seed", resolved.seed)),
        )
    else:
        combined_dataset = "+".join(spec.name for spec, _, _ in loaded_specs)
        digest_payload = json.dumps(
            [[spec.name, digest, spec.max_new_tokens, spec.grader] for spec, digest, _ in loaded_specs]
        ).encode("utf-8")
        combined_rev = hashlib.sha256(digest_payload).hexdigest()[:16]
        input_set = InputSet(
            dataset=combined_dataset,
            revision=combined_rev,
            split="multi" if len(loaded_specs) > 1 else "file",
            n=len(prompts),
            domain=",".join(spec.name for spec, _, _ in loaded_specs),
            seed=resolved.seed,
        )

    wl_name = resolved.workload_name or "+".join(spec.name for spec, _, _ in loaded_specs)
    return Workload(
        name=wl_name,
        track=wl_track,
        mode=wl_mode,
        inputs=input_set,
        max_new_tokens=wl_max_new,
        top_k_saved=resolved.top_k,
    )


def _extract_kv_cache_tokens(backend: Any, env: Mapping[str, str]) -> int | None:
    attr = getattr(backend, "kv_cache_tokens", None)
    if isinstance(attr, int) and attr > 0:
        return attr
    raw = env.get("kv_cache_tokens")
    if raw is not None:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return None


def _collect_token_strings(
    prompts: Sequence[VLLMPrompt],
    tokens_by_id: Mapping[str, Sequence[int]] | None,
    gen_lp_packed: Mapping[str, tuple[np.ndarray, np.ndarray]] | None,
    score_lp_packed: Mapping[str, tuple[np.ndarray, np.ndarray]] | None,
    tokenizer: Any,
    ref_token_strings: Mapping[str, str] | None,
) -> dict[str, str]:
    unique_ids: set[int] = set()
    for p in prompts:
        unique_ids.update(int(t) for t in p.input_ids)
        unique_ids.update(int(t) for t in p.score_continuation)
    if tokens_by_id is not None:
        for toks in tokens_by_id.values():
            unique_ids.update(int(t) for t in toks)
    for packed in (gen_lp_packed, score_lp_packed):
        if packed is None:
            continue
        for ids_arr, _ in packed.values():
            valid = ids_arr[ids_arr != TOP_K_PAD_ID]
            unique_ids.update(int(t) for t in np.unique(valid).tolist())

    out: dict[str, str] = {}
    for tid in sorted(t for t in unique_ids if t >= 0):
        key = str(tid)
        if tokenizer is not None and hasattr(tokenizer, "decode"):
            out[key] = tokenizer.decode([tid], skip_special_tokens=False)
        elif ref_token_strings is not None and key in ref_token_strings:
            out[key] = ref_token_strings[key]
        else:
            out[key] = f"<token:{tid}>"
    return out


def _select_run_logit_prompt_ids(
    resolved: VLLMConfig,
    score_prompts: Sequence[VLLMPrompt],
    ref_bundle: Mapping[str, Any] | None,
) -> list[str]:
    if resolved.mode not in ("both", "score"):
        return []
    if ref_bundle is not None and not _is_explicit(resolved, "logit_prompts"):
        ref_inputs = ref_bundle["inputs"]
        if "logit_prompt_ids" in ref_inputs and ref_inputs["logit_prompt_ids"] is not None:
            valid_ids = {p.id for p in score_prompts if p.score_continuation}
            return list(
                dict.fromkeys(str(pid) for pid in ref_inputs["logit_prompt_ids"] if str(pid) in valid_ids)
            )
        if ref_bundle.get("probe_logits_path") is not None:
            return select_logit_prompt_ids(score_prompts, None)
        return []
    return select_logit_prompt_ids(score_prompts, resolved.logit_prompts)


def _load_default_tokenizer(model_path: Path) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_path))


def record_vllm(
    config: VLLMConfig,
    *,
    backend_factory: Callable[[VLLMConfig], VLLMRunBackend] | None = None,
    tokenizer: Any = None,
) -> Path:
    """Execute a vLLM recording run and write a self-contained immutable bundle."""
    out_dir = config.out_dir
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"output path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"output directory is not empty, refusing to overwrite: {out_dir}")

    ref_bundle: dict[str, Any] | None = None
    if config.from_reference is not None:
        ref_bundle = load_run_bundle(config.from_reference, verify=config.verify_reference)

    resolved, model_id, revision, resolved_role = _resolve_config(config, ref_bundle)
    assert resolved.max_num_seqs is not None

    if tokenizer is None:
        tokenizer = _load_default_tokenizer(resolved.model_path)

    task_manifests: dict[str, dict[str, Any]] = {}
    loaded_specs: list[tuple[TaskSpec, str, dict[str, Any] | None]] = []
    if ref_bundle is not None:
        prompts = _load_prompts_from_reference(ref_bundle)
    else:
        prompts, task_manifests, loaded_specs = _load_prompts_from_tasks(resolved.tasks, tokenizer)

    if not prompts:
        raise ValueError("no prompts to run")

    if resolved.mode == "score" and resolved.continuations_from is None and not any(p.score_continuation for p in prompts):
        raise ValueError(
            "mode='score' requires score continuations from --from-reference, --continuations-from, "
            "or explicit 'continuation' token ids in the prompt file"
        )

    workload = _build_workload(resolved, prompts, ref_bundle, loaded_specs)

    started_at = datetime.now(timezone.utc).isoformat()
    factory = backend_factory or LiveVLLMBackend
    backend = factory(resolved)
    env = {str(k): str(v) for k, v in backend.environment().items()}

    required_kv_tokens = compute_required_kv_tokens(
        prompts, resolved.max_num_seqs, mode=resolved.mode
    )
    if resolved.check_kv_headroom:
        kv_cap = _extract_kv_cache_tokens(backend, env)
        if kv_cap is not None and kv_cap < required_kv_tokens:
            raise RuntimeError(
                f"KV cache capacity ({kv_cap} tokens) is below required headroom "
                f"({required_kv_tokens} tokens) for max_num_seqs={resolved.max_num_seqs}; "
                "reduce max_num_seqs or max_model_len, increase gpu_memory_utilization, "
                "or disable check_kv_headroom"
            )

    tokens_by_id: dict[str, list[int]] | None = None
    finish_by_id: dict[str, str | None] = {}
    gen_lp_packed: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    score_lp_packed: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    gen_s: float | None = None
    score_s: float | None = None

    if resolved.mode in ("both", "generate"):
        t0 = time.monotonic()
        gen_out = backend.generate(prompts, top_k=resolved.top_k, seed=resolved.seed)
        gen_s = time.monotonic() - t0
        tokens_by_id = {}
        gen_lp_packed = {}
        for p in prompts:
            if p.id not in gen_out:
                raise KeyError(f"backend.generate missing result for prompt {p.id!r}")
            item = gen_out[p.id]
            tokens_by_id[p.id] = [int(t) for t in item["tokens"]]
            finish_by_id[p.id] = item.get("finish_reason")
            gen_lp_packed[p.id] = pack_topk_arrays(item["logprobs"], resolved.top_k)

    # Fresh "both" runs teacher-force on their own generated continuations;
    # --from-reference runs keep the reference's continuations.
    score_prompts = list(prompts)
    if resolved.continuations_from is not None:
        cont_bundle = load_run_bundle(resolved.continuations_from, verify=resolved.verify_reference)
        cont_tokens = cont_bundle["tokens"]
        if cont_tokens is None:
            raise ValueError(f"--continuations-from {resolved.continuations_from} has no tokens.json")
        cont_inputs = cont_bundle["inputs"].get("inputs") or cont_bundle["inputs"].get("prompts") or {}
        for p in prompts:
            if p.id not in cont_tokens:
                raise ValueError(f"--continuations-from missing continuation for prompt {p.id!r}")
            if p.id in cont_inputs and tuple(int(x) for x in cont_inputs[p.id]) != p.input_ids:
                raise ValueError(
                    f"--continuations-from prompt token IDs differ for {p.id!r}"
                )
        score_prompts = [
            replace(p, score_continuation=tuple(int(t) for t in cont_tokens[p.id]))
            for p in prompts
        ]
    elif resolved.mode == "both" and ref_bundle is None:
        assert tokens_by_id is not None
        score_prompts = [
            replace(p, score_continuation=tuple(tokens_by_id[p.id])) for p in prompts
        ]

    logit_prompt_ids = _select_run_logit_prompt_ids(resolved, score_prompts, ref_bundle)
    full_logits: dict[str, Any] = {}

    if resolved.mode in ("both", "score"):
        t0 = time.monotonic()
        if logit_prompt_ids:
            if hasattr(backend, "score_with_logits"):
                score_out, raw_full_logits = backend.score_with_logits(
                    score_prompts,
                    top_k=resolved.top_k,
                    seed=resolved.seed,
                    logit_prompt_ids=frozenset(logit_prompt_ids),
                )
                missing_logits = [pid for pid in logit_prompt_ids if pid not in raw_full_logits]
                if missing_logits:
                    raise RuntimeError(
                        f"backend.score_with_logits missing full logits for {len(missing_logits)} prompt(s), "
                        f"first missing: {missing_logits[:5]!r}"
                    )
                full_logits = {pid: raw_full_logits[pid] for pid in logit_prompt_ids}
            else:
                raise RuntimeError(
                    f"full-vocabulary logit capture requested for {len(logit_prompt_ids)} prompt(s), "
                    f"but backend {type(backend).__name__} does not implement score_with_logits; "
                    "pass logit_prompts=0 (--logit-prompts 0) to disable full-logit capture"
                )
        else:
            score_out = backend.score(score_prompts, top_k=resolved.top_k, seed=resolved.seed)
        score_s = time.monotonic() - t0
        score_lp_packed = {}
        for p in score_prompts:
            if p.id not in score_out:
                raise KeyError(f"backend.score missing result for prompt {p.id!r}")
            score_lp_packed[p.id] = pack_topk_arrays(score_out[p.id], resolved.top_k)

    eos_ids = _extract_eos_ids(resolved.model_path, tokenizer)

    has_graders = any(p.grader is not None for p in score_prompts)
    task_scores: dict[str, dict[str, Any]] | None = None
    if has_graders:
        computed = score_vllm_run(
            score_prompts,
            tokens_by_id,
            score_lp_packed,
            gen_lp_packed,
            tokenizer,
            eos_ids,
            full_logits_by_id=full_logits or None,
        )
        if computed:
            task_scores = computed

    # Build prompts_meta.json
    prompts_meta: dict[str, dict[str, Any]] = {}
    for p in score_prompts:
        entry: dict[str, Any] = {
            **p.meta,
            "task_group": p.task_group,
            "max_new_tokens": p.max_new_tokens,
            "grader": p.grader,
        }
        if tokens_by_id is not None and p.id in tokens_by_id:
            toks = tokens_by_id[p.id]
            entry["reply_text"] = (
                tokenizer.decode(toks, skip_special_tokens=True)
                if tokenizer is not None and hasattr(tokenizer, "decode")
                else None
            )
            entry["finish_reason"] = finish_by_id.get(p.id)
            entry["truncated"] = (
                p.max_new_tokens > 1
                and len(toks) >= p.max_new_tokens
                and (not toks or toks[-1] not in eos_ids)
            )
        prompts_meta[p.id] = entry

    token_strings = _collect_token_strings(
        score_prompts,
        tokens_by_id,
        gen_lp_packed,
        score_lp_packed,
        tokenizer,
        ref_bundle["token_strings"] if ref_bundle is not None else None,
    )

    # Resolve vendor, device_name, generation
    raw_device = env.get("device_name", "")
    cuda_ver = _clean_opt(env.get("cuda"))
    hip_ver = _clean_opt(env.get("hip"))
    vendor = resolved.vendor
    device_name = resolved.device_name
    generation = resolved.generation
    if vendor is None or device_name is None or generation is None:
        inf_vendor, inf_device, inf_gen = infer_vendor_and_generation(
            device_name or raw_device,
            cuda_version=cuda_ver,
            hip_version=hip_ver,
        )
        vendor = vendor or inf_vendor
        device_name = device_name or inf_device
        generation = generation or inf_gen

    # Build Stack components and settings
    vllm_ver = env.get("vllm", "unknown")
    resolved_attn = env.get("attention_backend") or str(resolved.attention or "auto")

    from_ref = ref_bundle is not None
    ref_attn = ""
    ref_attn_ver = ""
    ref_serving_name = "vllm"
    ref_serving_ver = vllm_ver
    if from_ref:
        assert ref_bundle is not None
        ref_rec = ref_bundle["record"]
        rc_attn = _ref_component(ref_rec, "attention")
        if rc_attn is not None:
            ref_attn = str(rc_attn["name"])
            ref_attn_ver = str(rc_attn["version"])
        else:
            ref_attn = str(ref_rec.get("environment", {}).get("attention_backend", ""))
        rc_serv = _ref_component(ref_rec, "serving")
        if rc_serv is not None:
            ref_serving_name = str(rc_serv["name"])
            ref_serving_ver = str(rc_serv["version"])

    if from_ref and vllm_ver != ref_serving_ver:
        serving_comp = Component(
            "serving",
            "vllm",
            vllm_ver,
            counterpart_of=ref_serving_name,
            approximate=True,
            note=f"vllm {vllm_ver} vs reference {ref_serving_ver}",
        )
    else:
        serving_comp = Component("serving", "vllm", vllm_ver)

    if from_ref and ref_attn and resolved_attn != ref_attn:
        attn_comp = Component(
            "attention",
            resolved_attn,
            vllm_ver,
            counterpart_of=ref_attn,
            approximate=True,
            note=f"{resolved_attn} vs reference {ref_attn}",
        )
    elif from_ref and ref_attn and ref_attn_ver and vllm_ver != ref_attn_ver:
        attn_comp = Component(
            "attention",
            resolved_attn,
            vllm_ver,
            counterpart_of=ref_attn,
            approximate=True,
            note=f"{resolved_attn} ({vllm_ver}) vs reference {ref_attn} ({ref_attn_ver})",
        )
    else:
        attn_comp = Component("attention", resolved_attn, vllm_ver)

    stack_settings: dict[str, str] = {
        "dtype": str(resolved.dtype),
        "batching": str(resolved.batching),
        "max_num_seqs": str(resolved.max_num_seqs),
        "enforce_eager": "true" if resolved.enforce_eager else "false",
        "enable_prefix_caching": "true" if resolved.enable_prefix_caching else "false",
        "max_model_len": str(resolved.max_model_len),
        "gpu_memory_utilization": str(float(resolved.gpu_memory_utilization)),
        "top_k": str(resolved.top_k),
        "seed": str(resolved.seed),
        "temperature": str(float(resolved.temperature)),
        "mode": str(resolved.mode),
    }
    if resolved.bf16_reduced_precision_reduction is not None:
        stack_settings["bf16_reduced_precision_reduction"] = (
            "true" if resolved.bf16_reduced_precision_reduction else "false"
        )
    if resolved.fp16_reduced_precision_reduction is not None:
        stack_settings["fp16_reduced_precision_reduction"] = (
            "true" if resolved.fp16_reduced_precision_reduction else "false"
        )

    stack = Stack(
        vendor=vendor,
        device=device_name,
        generation=generation,
        components=(serving_comp, attn_comp),
        settings=stack_settings,
    )

    # Enrich environment metadata
    env["requested_attention"] = str(resolved.attention or "auto")
    env["attention_backend"] = resolved_attn
    env["required_kv_tokens"] = str(required_kv_tokens)
    env["logit_prompts_spec"] = (
        "all" if resolved.logit_prompts is None else str(resolved.logit_prompts)
    )
    env["logit_prompts_saved"] = str(len(full_logits))
    env["from_reference"] = str(config.from_reference) if config.from_reference is not None else ""
    env["reference_run_id"] = (
        str(ref_bundle["record"]["run_id"]) if ref_bundle is not None else ""
    )
    if resolved.bf16_reduced_precision_reduction is not None:
        env["diagnostic_bf16_reduced_precision_reduction_override"] = (
            "true" if resolved.bf16_reduced_precision_reduction else "false"
        )
    if resolved.fp16_reduced_precision_reduction is not None:
        env["diagnostic_fp16_reduced_precision_reduction_override"] = (
            "true" if resolved.fp16_reduced_precision_reduction else "false"
        )
    if gen_s is not None:
        env["generate_s"] = f"{gen_s:.3f}"
    if score_s is not None:
        env["score_s"] = f"{score_s:.3f}"
    if task_manifests:
        env["prompts_manifest_json"] = json.dumps(task_manifests, sort_keys=True)
    env["finished_at"] = datetime.now(timezone.utc).isoformat()

    # Write artifacts
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs_payload = {
        "mode": resolved.mode,
        "prompt_order": [p.id for p in score_prompts],
        "inputs": {p.id: list(p.input_ids) for p in score_prompts},
        "score_continuations": {
            p.id: list(p.score_continuation)
            for p in score_prompts
            if p.score_continuation
        },
        "logit_prompt_ids": list(full_logits.keys()),
        "max_new_tokens": {p.id: p.max_new_tokens for p in score_prompts},
        "task_groups": {p.id: p.task_group for p in score_prompts},
        "graders": {p.id: p.grader for p in score_prompts},
    }
    (out_dir / INPUTS_FILE).write_text(json.dumps(inputs_payload, indent=2))

    tokens_path: Path | None = None
    if tokens_by_id is not None:
        tokens_path = out_dir / TOKENS_FILE
        tokens_path.write_text(json.dumps(tokens_by_id, indent=2))

    (out_dir / PROMPTS_META_FILE).write_text(json.dumps(prompts_meta, indent=2))
    (out_dir / TOKEN_STRINGS_FILE).write_text(json.dumps(token_strings, indent=2, sort_keys=True))

    gen_lp_path: Path | None = None
    if gen_lp_packed is not None:
        gen_lp_path = out_dir / GEN_LOGPROBS_FILE
        save_topk_safetensors(gen_lp_packed, gen_lp_path)

    score_lp_path: Path | None = None
    if score_lp_packed is not None:
        score_lp_path = out_dir / SCORE_LOGPROBS_FILE
        save_topk_safetensors(score_lp_packed, score_lp_path)

    probe_logits_path: Path | None = None
    if full_logits:
        from safetensors.torch import save_file as torch_save_file

        probe_logits_path = out_dir / PROBE_LOGITS_FILE
        torch_save_file(
            {safe_key(pid): tensor.contiguous().cpu() for pid, tensor in full_logits.items()},
            str(probe_logits_path),
        )

    task_scores_path: Path | None = None
    if task_scores is not None:
        task_scores_path = out_dir / TASK_SCORES_FILE
        task_scores_path.write_text(json.dumps(task_scores, indent=2))

    primary_topk = score_lp_path if score_lp_path is not None else gen_lp_path
    assert primary_topk is not None

    outputs = Outputs(
        run_dir=out_dir,
        tokens=tokens_path,
        top_k=primary_topk,
        task_scores=task_scores_path,
        probe_logits=probe_logits_path,
        captures=None,
    )

    record = RunRecord(
        run_id=out_dir.name,
        role=resolved_role,
        created_at=started_at,
        model=ModelSpec(hf_id=model_id, revision=revision),
        stack=stack,
        workload=workload,
        capture=Capture(probe_prompts=0, steps=(), logit_prompts=len(full_logits)),
        swaps=(),
        environment=env,
        outputs=outputs,
    )
    write_record(record, out_dir / RECORD_FILE)
    write_sha256sums(out_dir)
    return out_dir
