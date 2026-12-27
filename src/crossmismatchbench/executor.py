"""HF/PyTorch executor: runs one workload for one model on one stack (Q33, ADR 0010).

Settings it requires on the stack (never defaulted, since each changes results):
    dtype        "bf16" | "fp16" | "fp32"
    batch_size   "1" (the only supported value for now)
    kv_cache     "true" | "false", used by generate mode
    format       optional: "fp8_w8a8" requires an fp8_linear component (ADR 0009: the format is
                 shared by both sides, the emulated or native path is each side's component)
Any other setting raises: a recorded setting must have an effect.

Components it realizes (any other role raises, so a recorded component is never
just a label):
    model_impl   name "hf", version = the installed transformers version
    attention    required: an HF attention implementation, e.g. "eager" (ICLR runs) or "sdpa";
                 a kernel choice, so a target-side swap may change it (swap table, proposal)
    experts      required for MoE models, refused for dense ones: an HF experts
                 implementation ("eager", "batched_mm", "grouped_mm")
    gemm         cuBLASLt | cuBLAS on CUDA builds, hipBLASLt | rocBLAS on ROCm builds,
                 selected with torch.backends.cuda.preferred_blas_library; the library
                 version is recorded as given and not verified
    fp8_linear   "emulated" | "native": every Linear except lm_head becomes an FP8
                 W8A8 linear (fp8.py, ADR 0009), quantized from the loaded weights;
                 needs setting format=fp8_w8a8; not supported for MoE models yet
    linear_override  "<module_path>:<attr_name>[@<selector>]": replaces selected nn.Linear
                     modules with OverrideLinear (override.py, ADR 0005), routing forward
                     through a drop-in kernel callable on both tier 1 and tier 2
    non_mma_override "<module_path>:<attr_name>[@<selector>]": replaces selected non-MMA
                     modules (norms, activations, rotary embeddings) with OverrideModule
                     (override.py), routing forward through a drop-in callable on both
                     tier 1 and tier 2
    fault        tooling checks only: "ulp_away@<parameter name>" moves every bf16 element of
                 that parameter one ULP away from zero, so a drill-down can be checked against
                 a fault at a known step. Recorded like any component, so replay rebuilds it;
                 a matched pair refuses it (no counterpart on the other side)

Score mode is teacher-forced: each prompt is its input tokens followed by
fixed continuation tokens, and the logits that predict the continuation are
recorded, one forward per prompt, without a KV cache. Generate mode is greedy
decoding until an end-of-sequence token or `max_new_tokens`.

Artifacts written to the run directory:
    inputs.json               mode and the exact token ids each prompt ran on (score: prompt +
                              continuation; generate: prompt)
    top_k.safetensors         "<prompt>/indices" (int64), "<prompt>/values" (model dtype), [positions, K];
                              "<prompt>/argmax" and "<prompt>/top5": the native argmax and top-5
                              (K = 5 call), used by the recorded top-K family
    tokens.json               generate mode: generated tokens per prompt
    probe_logits.safetensors  full logits [positions, vocab] for the probe prompts
    captures/<prompt>.safetensors  step outputs for the probe prompts (score mode only)
    captures/<prompt>.ids.json     the token ids those captures were made with
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from safetensors.torch import save_file

from typing import TYPE_CHECKING

from .inventory import OperatorInventory

if TYPE_CHECKING:
    from .stack import Component
from .workload import Capture, Mode, Outputs, Workload

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
REQUIRED_SETTINGS = ("dtype", "batch_size", "kv_cache")
OPTIONAL_SETTINGS = ("format",)


@dataclass(frozen=True)
class PromptInput:
    """One prompt as token ids. `continuation` is the fixed text scored in score mode."""

    id: str
    input_ids: tuple[int, ...]
    continuation: tuple[int, ...] = ()


def safe_key(prompt_id: str) -> str:
    return prompt_id.replace("/", "__")


def apply_reduced_precision_reduction_flags(
    bf16: bool | None = None,
    fp16: bool | None = None,
) -> None:
    """Apply optional diagnostic reduced-precision reduction overrides to PyTorch.

    When an argument is `None` (the default), the corresponding PyTorch matmul
    flag is left strictly untouched at its out-of-the-box runtime value.
    """
    if bf16 is not None:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = bool(bf16)
    if fp16 is not None:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = bool(fp16)


def environment() -> dict[str, str]:
    """Captured, never typed by hand (RunRecord.environment)."""
    env = {
        "torch": torch.__version__,
        "hip": str(torch.version.hip),
        "cuda": str(torch.version.cuda),
        "python": platform.python_version(),
        "hostname": platform.node(),
        "tf32_matmul": str(torch.backends.cuda.matmul.allow_tf32),
        "bf16_reduced_precision_reduction": str(
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        ),
        "fp16_reduced_precision_reduction": str(
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        ),
        "deterministic_algorithms": str(torch.are_deterministic_algorithms_enabled()),
    }
    try:
        import transformers

        env["transformers"] = transformers.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        env["device_name"] = torch.cuda.get_device_name(0)
        env["visible_devices"] = os.environ.get("HIP_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    try:
        repo = Path(__file__).resolve().parents[2]
        env["git_commit"] = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True)
        env["git_dirty"] = str(bool(dirty.stdout.strip()))
    except (OSError, subprocess.CalledProcessError):
        env["git_commit"] = "unknown"
    return env


def check_settings(settings: dict[str, str]) -> None:
    missing = [k for k in REQUIRED_SETTINGS if k not in settings]
    if missing:
        raise ValueError(f"stack settings lack {missing}; the executor never defaults them")
    if settings["dtype"] not in DTYPES:
        raise ValueError(f"unsupported dtype {settings['dtype']!r}")
    if settings["batch_size"] != "1":
        raise ValueError("only batch_size 1 is supported so far")
    if settings["kv_cache"] not in ("true", "false"):
        raise ValueError(f"kv_cache must be 'true' or 'false', got {settings['kv_cache']!r}")
    unknown = set(settings) - set(REQUIRED_SETTINGS) - set(OPTIONAL_SETTINGS)
    if unknown:
        raise ValueError(f"the HF executor has no effect for settings {sorted(unknown)}; refusing to record them")
    if settings.get("format", "fp8_w8a8") != "fp8_w8a8":
        raise ValueError(f"unsupported format {settings['format']!r}")


BLAS = {
    ("cuda", "cuBLASLt"): "cublaslt", ("cuda", "cuBLAS"): "cublas",
    ("hip", "hipBLASLt"): "cublaslt", ("hip", "rocBLAS"): "cublas",
}


def realize_components(model: torch.nn.Module, components: Sequence["Component"],
                       settings: dict[str, str] | None = None) -> None:
    """Apply every stack component to this process and model, or raise."""
    settings = settings or {}
    platform_name = "hip" if torch.version.hip else "cuda"
    has_fp8 = any(c.role == "fp8_linear" for c in components)
    if has_fp8 != (settings.get("format") == "fp8_w8a8"):
        raise ValueError("an fp8_linear component and the setting format=fp8_w8a8 go together (ADR 0009: the "
                         "format is shared by both sides)")
    for c in components:
        if c.role == "model_impl":
            import transformers

            if c.name != "hf" or c.version != transformers.__version__:
                raise ValueError(f"model_impl {c.name}:{c.version} but transformers {transformers.__version__} "
                                 "is installed")
        elif c.role == "gemm":
            backend = BLAS.get((platform_name, c.name))
            if backend is None:
                raise ValueError(f"gemm library {c.name!r} cannot be selected on a {platform_name} build "
                                 f"(choices: {[n for p, n in BLAS if p == platform_name]})")
            torch.backends.cuda.preferred_blas_library(backend)
        elif c.role in ("attention", "experts"):
            pass  # applied when the model is loaded (load_kwargs) and checked by HFExecutor
        elif c.role == "fp8_linear":
            from .fp8 import swap_linears

            if c.name not in ("emulated", "native"):
                raise ValueError(f"fp8_linear must be 'emulated' or 'native', got {c.name!r}")
            if is_moe(model.config):
                raise ValueError("FP8 for MoE models is not implemented: router and expert weights are not "
                                 "nn.Linear, so swapping only the attention projections would mislabel the run")
            swap_linears(model, c.name)
        elif c.role == "linear_override":
            from .override import apply_linear_override

            apply_linear_override(model, c.name)
        elif c.role == "non_mma_override":
            from .override import apply_non_mma_override

            apply_non_mma_override(model, c.name)
        elif c.role == "fault":
            apply_fault(model, c.name)
        else:
            raise ValueError(f"the HF executor cannot realize a {c.role!r} component ({c.name})")


def apply_fault(model: torch.nn.Module, spec: str) -> None:
    """Planted fault for tooling checks (see the module docstring)."""
    kind, _, name = spec.partition("@")
    if kind != "ulp_away" or not name:
        raise ValueError(f"fault must be 'ulp_away@<parameter name>', got {spec!r}")
    params = dict(model.named_parameters())
    if name not in params:
        raise ValueError(f"fault: the model has no parameter {name!r}")
    p = params[name]
    if p.dtype != torch.bfloat16:
        raise ValueError(f"fault: {name} is {p.dtype}, ulp_away is defined for bf16")
    if getattr(p, "_cmb_fault", False):
        raise ValueError(f"fault: {name} already has a planted fault; components are applied once")
    if not torch.isfinite(p).all():
        raise ValueError(f"fault: {name} has non-finite values")
    with torch.no_grad():
        bits = p.data.view(torch.int16)
        bits.add_(1)  # sign-magnitude: one more ULP of magnitude, for either sign
    p._cmb_fault = True


class HFExecutor:
    """Executes on an already-loaded HF causal LM (load it with `load_model`)."""

    def __init__(self, model: torch.nn.Module, settings: dict[str, str], inventory: OperatorInventory | None = None,
                 components: Sequence["Component"] = ()):
        check_settings(settings)
        if model.dtype != DTYPES[settings["dtype"]]:
            raise ValueError(f"model is {model.dtype}, stack says {settings['dtype']}")
        loaded = load_kwargs(model.config, components)
        if model.config._attn_implementation != loaded["attn_implementation"]:
            raise ValueError(f"model attention is {model.config._attn_implementation!r}, stack says "
                             f"{loaded['attn_implementation']!r}")
        if "experts_implementation" in loaded and model.config._experts_implementation != loaded["experts_implementation"]:
            raise ValueError(f"model experts implementation is {model.config._experts_implementation!r}, "
                             f"stack says {loaded['experts_implementation']!r}")
        realize_components(model, components, settings)
        self.model = model
        self.settings = settings
        self.inventory = inventory
        self.components = tuple(components)
        self.device = next(model.parameters()).device

    def run(self, workload: Workload, prompts: Sequence[PromptInput], capture: Capture, run_dir: Path) -> Outputs:
        run_dir = Path(run_dir)
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(f"run directory is not empty, refusing to overwrite: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=True)
        if capture.steps != () and workload.mode is not Mode.SCORE:
            raise ValueError("step captures run in score mode only (ADR 0010)")
        if capture.steps != () and self.inventory is None:
            raise ValueError("step captures need the implementation's operator inventory")
        if len({p.id for p in prompts}) != len(prompts):
            raise ValueError("prompt ids must be unique")
        if len({safe_key(p.id) for p in prompts}) != len(prompts):
            raise ValueError("two prompt ids map to the same file key (safe_key replaces '/' with '__')")
        k = workload.top_k_saved
        top: dict[str, torch.Tensor] = {}
        probe: dict[str, torch.Tensor] = {}
        tokens: dict[str, list[int]] = {}
        inputs: dict[str, list[int]] = {}
        (run_dir / "captures").mkdir(exist_ok=True)
        for n, p in enumerate(prompts):
            is_probe = n < capture.probe_prompts
            if workload.mode is Mode.SCORE:
                logits = self._score(p, is_probe and capture.steps != (), capture, run_dir)
            else:
                logits, tokens[p.id] = self._generate(p, workload.max_new_tokens)
            inputs[p.id] = list(p.input_ids) + (list(p.continuation) if workload.mode is Mode.SCORE else [])
            vals, idx = torch.topk(logits, k, dim=-1)
            key = safe_key(p.id)
            top[f"{key}/indices"] = idx.cpu()
            top[f"{key}/values"] = vals.cpu()
            top[f"{key}/argmax"] = logits.argmax(-1).cpu()
            top[f"{key}/top5"] = torch.topk(logits, 5, dim=-1).indices.cpu()
            if n < capture.logit_prompts:
                probe[safe_key(p.id)] = logits.cpu()
        save_file(top, str(run_dir / "top_k.safetensors"))
        (run_dir / "inputs.json").write_text(json.dumps({"mode": workload.mode.value, "inputs": inputs}))
        probe_path = None
        if probe:
            probe_path = run_dir / "probe_logits.safetensors"
            save_file(probe, str(probe_path))
        tok_path = None
        if workload.mode is Mode.GENERATE:
            tok_path = run_dir / "tokens.json"
            tok_path.write_text(json.dumps(tokens))
        has_captures = any((run_dir / "captures").iterdir())
        return Outputs(
            run_dir=run_dir, tokens=tok_path, top_k=run_dir / "top_k.safetensors", task_scores=None,
            probe_logits=probe_path, captures=(run_dir / "captures") if has_captures else None,
        )

    @torch.no_grad()
    def _score(self, p: PromptInput, do_capture: bool, capture: Capture, run_dir: Path) -> torch.Tensor:
        if not p.continuation:
            raise ValueError(f"{p.id}: score mode needs continuation tokens")
        ids = torch.tensor([list(p.input_ids) + list(p.continuation)], device=self.device)
        start = len(p.input_ids) - 1
        if do_capture:
            from .hf import capture_steps

            wanted = None if capture.steps is None else set(capture.steps)
            with capture_steps(self.model, self.inventory, wanted) as got:
                logits = self.model(input_ids=ids, use_cache=False).logits[0]
            save_file({k: v.contiguous().cpu() for k, v in got.items()},
                      str(run_dir / "captures" / f"{safe_key(p.id)}.safetensors"))
            (run_dir / "captures" / f"{safe_key(p.id)}.ids.json").write_text(json.dumps(ids[0].tolist()))
        else:
            logits = self.model(input_ids=ids, use_cache=False).logits[0]
        return logits[start: start + len(p.continuation)]

    @torch.no_grad()
    def _generate(self, p: PromptInput, max_new_tokens: int) -> tuple[torch.Tensor, list[int]]:
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos]) - {None}
        if not eos:
            raise ValueError("model has no eos_token_id in its generation config")
        use_cache = self.settings["kv_cache"] == "true"
        seq = torch.tensor([list(p.input_ids)], device=self.device)
        step_logits: list[torch.Tensor] = []
        out: list[int] = []
        past = None
        for _ in range(max_new_tokens):
            if use_cache:
                inp = seq if past is None else seq[:, -1:]
                res = self.model(input_ids=inp, past_key_values=past, use_cache=True)
                past = res.past_key_values
            else:
                res = self.model(input_ids=seq, use_cache=False)
            z = res.logits[0, -1].clone()  # a view would keep each step's [1, L, vocab] logits alive
            step_logits.append(z)
            nxt = int(z.argmax())
            out.append(nxt)
            seq = torch.cat([seq, torch.tensor([[nxt]], device=self.device)], dim=1)
            if nxt in eos:
                break
        return torch.stack(step_logits), out


def is_moe(config) -> bool:
    return any(getattr(config, k, None) for k in ("num_experts", "num_local_experts"))


def load_kwargs(config, components: Sequence["Component"]) -> dict[str, str]:
    """from_pretrained arguments set by the attention and experts components; raises if a
    required one is missing or one is given that has no effect."""
    by_role = {c.role: c for c in components}
    if "attention" not in by_role:
        raise ValueError("stack lacks an 'attention' component (e.g. attention=eager:<torch version>)")
    kwargs = {"attn_implementation": by_role["attention"].name}
    if is_moe(config):
        if "experts" not in by_role:
            raise ValueError("MoE model: stack lacks an 'experts' component (e.g. experts=grouped_mm:<version>)")
        kwargs["experts_implementation"] = by_role["experts"].name
    elif "experts" in by_role:
        raise ValueError("an experts component has no effect on a dense model")
    return kwargs


def load_model(path: Path, settings: dict[str, str], device: str, components: Sequence["Component"]) -> torch.nn.Module:
    from transformers import AutoConfig, AutoModelForCausalLM

    check_settings(settings)
    kwargs = {"dtype": DTYPES[settings["dtype"]], **load_kwargs(AutoConfig.from_pretrained(path), components)}
    return AutoModelForCausalLM.from_pretrained(path, **kwargs).to(device).eval()
