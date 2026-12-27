"""Drop-in linear and non-MMA kernel override plug-ins (ADR 0005, tier 1 and tier 2).

Linear overrides (`linear_override`):
Allows any Python/Triton/HIP linear kernel implementing the callable contract:

    fn(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor

where `x` has shape `[..., K]`, `weight` has shape `[N, K]`, and `bias` (if given)
has shape `[N]`, to replace selected `nn.Linear` modules in place without modifying
model code. Because `realize_components` applies `linear_override` to both full
runs (`HFExecutor`) and single-operator replays (`Tier1Harness`), both tiers run
the exact same override path.

Component spec syntax:
    "<module_path>:<attr_name>[@<selector>]"

When `@<selector>` is omitted, the default selector is `"all_no_head"`.
Supported linear selectors:
    all                      every nn.Linear
    all_no_head              every nn.Linear except lm_head (and *.lm_head)
    min_k=<int>              every nn.Linear with in_features >= <int>, excluding lm_head
    min_k=<int>,include_head same, including lm_head
    tok1,tok2,...            comma-separated exact names, suffix names (".<tok>"),
                             or fnmatch globs

Non-MMA overrides (`non_mma_override`):
Allows any Python/Triton/HIP non-MMA callable implementing:

    fn(module: nn.Module, *args, **kwargs)  # optional keyword-only site_name: str | None = None

to wrap selected non-`nn.Linear` modules (norms, activations, rotary embeddings)
in place via `OverrideModule`. When `@<selector>` is omitted, the default selector
is `"all_norms"`. Supported non-MMA selectors:
    all_norms                RMSNorm / LayerNorm modules (excluding nn.Linear)
    all_activations          act_fn or SiLU / GELU / ReLU modules
    all_non_mma              union of all_norms, all_activations, and rotary embeddings
    tok1,tok2,...            comma-separated exact names, suffix names (".<tok>"),
                             or fnmatch globs
"""

from __future__ import annotations

import fnmatch
import importlib
import inspect
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

LinearOverrideFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor]
NonMmaOverrideFn = Callable[..., Any]

DEFAULT_SELECTOR = "all_no_head"
DEFAULT_NON_MMA_SELECTOR = "all_norms"


def adapt_2d_matmul(
    fn_2d: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    weight_transposed: bool = False,
) -> LinearOverrideFn:
    """Wrap a 2D matmul kernel for the drop-in linear override contract.

    With `weight_transposed=False` (default), calls `fn_2d(x_2d, weight)` with
    `x_2d` shaped `[M, K]` and `weight` shaped `[N, K]`, expecting `[M, N]`.
    With `weight_transposed=True`, calls `fn_2d(x_2d, weight.t().contiguous())`
    with `x_2d` shaped `[M, K]` and `b` shaped `[K, N]`, expecting `[M, N]`.

    Reshapes back to `(*x.shape[:-1], weight.shape[0])`, preserves the kernel's
    output dtype, and adds `bias` when `bias is not None`.
    """
    if not callable(fn_2d):
        raise TypeError(f"adapt_2d_matmul expects a callable, got {type(fn_2d).__name__}")

    def wrapped(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim < 1:
            raise ValueError(f"linear_override input must have at least 1 dim, got shape {tuple(x.shape)}")
        out_features, in_features = weight.shape
        if x.shape[-1] != in_features:
            raise ValueError(
                f"linear_override input last dim {x.shape[-1]} does not match weight in_features {in_features}"
            )
        x_2d = x.reshape(-1, in_features).contiguous()
        rhs = weight.t().contiguous() if weight_transposed else weight
        y_2d = fn_2d(x_2d, rhs)
        if not isinstance(y_2d, torch.Tensor):
            raise ValueError(f"2D matmul kernel must return a torch.Tensor, got {type(y_2d).__name__}")
        expected_2d = (x_2d.shape[0], out_features)
        if tuple(y_2d.shape) != expected_2d:
            raise ValueError(f"2D matmul kernel returned shape {tuple(y_2d.shape)}, expected {expected_2d}")
        y = y_2d.reshape(*x.shape[:-1], out_features)
        if bias is not None and y.is_floating_point():
            y = y + (bias if bias.dtype == y.dtype else bias.to(y.dtype))
        return y

    return wrapped


class OverrideLinear(nn.Module):
    """Drop-in replacement for an nn.Linear that routes forward through `fn`."""

    def __init__(
        self,
        linear: nn.Linear,
        fn: LinearOverrideFn,
        *,
        spec: str,
        module_name: str = "",
    ) -> None:
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"OverrideLinear requires an nn.Linear, got {type(linear).__name__}")
        if not callable(fn):
            raise TypeError(f"OverrideLinear requires a callable fn, got {type(fn).__name__}")
        self.weight = linear.weight
        if linear.bias is not None:
            self.bias: nn.Parameter | None = linear.bias
        else:
            self.register_parameter("bias", None)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.override_spec = spec
        self.module_name = module_name
        self.fn = fn
        self._cmb_linear_override = spec
        self._pass_out_dtype, self._pass_site_name = _detect_optional_kwargs(fn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kwargs: dict[str, object] = {}
        if self._pass_out_dtype:
            kwargs["out_dtype"] = x.dtype
        if self._pass_site_name:
            kwargs["site_name"] = self.module_name
        y = self.fn(x, self.weight, self.bias, **kwargs) if kwargs else self.fn(x, self.weight, self.bias)
        label = self.module_name or "<unnamed>"
        if not isinstance(y, torch.Tensor):
            raise ValueError(
                f"linear_override {self.override_spec!r} on {label}: "
                f"expected torch.Tensor output, got {type(y).__name__}"
            )
        expected_shape = (*x.shape[:-1], self.out_features)
        if tuple(y.shape) != expected_shape:
            raise ValueError(
                f"linear_override {self.override_spec!r} on {label}: "
                f"expected output shape {expected_shape}, got {tuple(y.shape)}"
            )
        if y.dtype != x.dtype:
            raise ValueError(
                f"linear_override {self.override_spec!r} on {label}: "
                f"expected output dtype {x.dtype}, got {y.dtype}"
            )
        if y.device != x.device:
            raise ValueError(
                f"linear_override {self.override_spec!r} on {label}: "
                f"expected output device {x.device}, got {y.device}"
            )
        return y

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, override_spec={self.override_spec!r}"
        )


def _detect_optional_kwargs(fn: Callable) -> tuple[bool, bool]:
    """Check whether `fn` accepts optional `out_dtype` and/or `site_name` keyword arguments."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False, False
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kw_ok = {inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
    pass_out_dtype = has_var_kw or (
        "out_dtype" in params and params["out_dtype"].kind in kw_ok
    )
    pass_site_name = has_var_kw or (
        "site_name" in params and params["site_name"].kind in kw_ok
    )
    return pass_out_dtype, pass_site_name


def parse_override_spec(spec: str) -> tuple[str, str, str]:
    """Parse '<module_path>:<attr_name>[@<selector>]' into (module_path, attr_name, selector)."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(f"linear_override spec must be a non-empty string, got {spec!r}")
    callable_part, at_sep, raw_selector = spec.partition("@")
    if at_sep:
        selector = raw_selector.strip()
        if not selector:
            raise ValueError(
                f"linear_override spec {spec!r} has an empty selector after '@'; "
                "expected '<module_path>:<attr_name>[@<selector>]'"
            )
    else:
        selector = DEFAULT_SELECTOR

    module_path, colon, attr_name = callable_part.partition(":")
    if not colon or ":" in attr_name:
        raise ValueError(
            f"linear_override spec {spec!r} must have the form '<module_path>:<attr_name>[@<selector>]'"
        )
    module_path = module_path.strip()
    attr_name = attr_name.strip()
    if not module_path or any(not part for part in module_path.split(".")):
        raise ValueError(f"linear_override spec {spec!r} has invalid module_path {module_path!r}")
    if not attr_name or any(not part for part in attr_name.split(".")):
        raise ValueError(f"linear_override spec {spec!r} has invalid attr_name {attr_name!r}")
    return module_path, attr_name, selector


def load_override_callable(module_path: str, attr_name: str) -> LinearOverrideFn:
    """Import `module_path`, resolve dotted `attr_name`, and verify it is callable."""
    if not module_path or not attr_name:
        raise ValueError(f"linear_override requires non-empty module_path and attr_name, got {module_path!r}:{attr_name!r}")
    try:
        obj: object = importlib.import_module(module_path)
    except Exception as exc:
        raise ValueError(f"linear_override: could not import module {module_path!r}: {exc}") from exc

    parts = attr_name.split(".")
    if any(not part for part in parts):
        raise ValueError(f"linear_override: invalid attr_name {attr_name!r} for module {module_path!r}")
    for part in parts:
        if not hasattr(obj, part):
            raise ValueError(f"linear_override: module {module_path!r} has no attribute {attr_name!r}")
        obj = getattr(obj, part)

    if not callable(obj):
        raise ValueError(
            f"linear_override: {module_path}:{attr_name} is not callable (got {type(obj).__name__})"
        )
    return obj  # type: ignore[return-value]


def _is_lm_head(name: str) -> bool:
    return name == "lm_head" or name.endswith(".lm_head")


def _build_selector_predicate(selector: str) -> Callable[[str, nn.Module], bool]:
    sel = selector.strip()
    if not sel:
        raise ValueError("linear_override selector must be non-empty")
    if sel == "all":
        return lambda name, mod: True
    if sel == "all_no_head":
        return lambda name, mod: not _is_lm_head(name)

    parts = [p.strip() for p in sel.split(",")]
    if any(not p for p in parts):
        raise ValueError(f"linear_override selector {selector!r} contains an empty token")

    min_k_parts = [p for p in parts if p.startswith("min_k=")]
    if min_k_parts:
        if len(min_k_parts) > 1:
            raise ValueError(f"linear_override selector {selector!r} specifies min_k more than once")
        raw_k = min_k_parts[0].removeprefix("min_k=")
        try:
            min_k = int(raw_k)
        except ValueError as exc:
            raise ValueError(f"linear_override selector {selector!r}: min_k must be an integer, got {raw_k!r}") from exc
        if min_k < 0:
            raise ValueError(f"linear_override selector {selector!r}: min_k must be non-negative, got {min_k}")
        extras = [p for p in parts if p != min_k_parts[0]]
        if extras and extras != ["include_head"]:
            raise ValueError(
                f"linear_override selector {selector!r}: only 'include_head' may accompany min_k=<int>, "
                f"got {extras}"
            )
        include_head = "include_head" in extras
        return lambda name, mod: (
            getattr(mod, "in_features", -1) >= min_k and (include_head or not _is_lm_head(name))
        )

    def match_tokens(name: str, mod: nn.Module) -> bool:
        return any(
            name == tok or name.endswith("." + tok) or fnmatch.fnmatch(name, tok)
            for tok in parts
        )

    return match_tokens


def select_linear_modules(model: nn.Module, selector: str) -> list[str]:
    """Return names of nn.Linear modules in `model` matching `selector`.

    Raises ValueError if any matching module is already an OverrideLinear (double
    override) or if zero modules match.
    """
    predicate = _build_selector_predicate(selector)
    candidates: list[tuple[str, nn.Module]] = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, (nn.Linear, OverrideLinear)) or hasattr(mod, "_cmb_linear_override")
    ]
    selected: list[str] = []
    for name, mod in candidates:
        if not predicate(name, mod):
            continue
        if isinstance(mod, OverrideLinear) or hasattr(mod, "_cmb_linear_override"):
            existing = getattr(mod, "_cmb_linear_override", "<unknown>")
            raise ValueError(
                f"linear_override: module {name!r} already has an override ({existing!r}); "
                "double-overriding is not allowed"
            )
        selected.append(name)

    if not selected:
        sample = [name for name, mod in candidates if isinstance(mod, nn.Linear)][:8]
        raise ValueError(
            f"linear_override selector {selector!r} matched 0 nn.Linear modules "
            f"(model has {sum(1 for _, m in candidates if isinstance(m, nn.Linear))} nn.Linear modules; "
            f"sample: {sample})"
        )
    return selected


def apply_linear_override(
    model: nn.Module,
    spec: str,
    *,
    fn: LinearOverrideFn | None = None,
) -> list[str]:
    """Apply a linear override spec to `model` in place, returning replaced module names."""
    module_path, attr_name, selector = parse_override_spec(spec)
    if fn is None:
        callable_fn = load_override_callable(module_path, attr_name)
    else:
        if not callable(fn):
            raise ValueError(f"linear_override: provided fn for {spec!r} is not callable (got {type(fn).__name__})")
        callable_fn = fn

    targets = select_linear_modules(model, selector)
    modules = dict(model.named_modules())
    for name in targets:
        if not name:
            raise ValueError("linear_override: cannot replace a root nn.Linear in place")
        parent_name, _, child = name.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        lin = modules[name]
        if not isinstance(lin, nn.Linear):
            raise TypeError(f"linear_override: {name!r} is not an nn.Linear (got {type(lin).__name__})")
        setattr(parent, child, OverrideLinear(lin, callable_fn, spec=spec, module_name=name))
    return targets


def fp32_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Reference override: full-FP32 linear cast back to `x.dtype`."""
    b = bias.float() if bias is not None else None
    return F.linear(x.float(), weight.float(), b).to(x.dtype)


def chunked_fp32_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    chunk_k: int = 64,
) -> torch.Tensor:
    """Reference override: deterministic K-chunked FP32 accumulation cast back to `x.dtype`."""
    if chunk_k <= 0:
        raise ValueError(f"chunk_k must be positive, got {chunk_k}")
    out_features, in_features = weight.shape
    if x.shape[-1] != in_features:
        raise ValueError(
            f"chunked_fp32_linear input last dim {x.shape[-1]} does not match weight in_features {in_features}"
        )
    x_2d = x.reshape(-1, in_features)
    acc = torch.zeros((x_2d.shape[0], out_features), dtype=torch.float32, device=x.device)
    for start in range(0, in_features, chunk_k):
        end = min(start + chunk_k, in_features)
        acc = acc + torch.matmul(x_2d[:, start:end].float(), weight[:, start:end].float().t())
    if bias is not None:
        acc = acc + bias.float()
    return acc.reshape(*x.shape[:-1], out_features).to(x.dtype)


# ---------------------------------------------------------------------------
# Non-MMA module overrides (norms, activations, rotary embeddings, etc.)
# ---------------------------------------------------------------------------


def _detect_site_name_kwarg(fn: Callable) -> bool:
    """Check whether `fn` explicitly accepts a `site_name` keyword argument.

    Unlike `_detect_optional_kwargs`, a bare `**kwargs` parameter does NOT
    enable `site_name` injection, because non-MMA callables such as
    `fp32_module(module, *args, **kwargs)` forward `**kwargs` directly to the
    wrapped `module`.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    kw_ok = {inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
    return "site_name" in params and params["site_name"].kind in kw_ok


def _load_callable(module_path: str, attr_name: str, *, label: str) -> Callable[..., Any]:
    """Import `module_path`, resolve dotted `attr_name`, and verify it is callable."""
    if not module_path or not attr_name:
        raise ValueError(f"{label} requires non-empty module_path and attr_name, got {module_path!r}:{attr_name!r}")
    try:
        obj: object = importlib.import_module(module_path)
    except Exception as exc:
        raise ValueError(f"{label}: could not import module {module_path!r}: {exc}") from exc

    parts = attr_name.split(".")
    if any(not part for part in parts):
        raise ValueError(f"{label}: invalid attr_name {attr_name!r} for module {module_path!r}")
    for part in parts:
        if not hasattr(obj, part):
            raise ValueError(f"{label}: module {module_path!r} has no attribute {attr_name!r}")
        obj = getattr(obj, part)

    if not callable(obj):
        raise ValueError(f"{label}: {module_path}:{attr_name} is not callable (got {type(obj).__name__})")
    return obj


def parse_non_mma_override_spec(spec: str) -> tuple[str, str, str]:
    """Parse '<module_path>:<attr_name>[@<selector>]' with default selector 'all_norms'."""
    module_path, attr_name, selector = parse_override_spec(spec)
    if "@" not in spec:
        selector = DEFAULT_NON_MMA_SELECTOR
    return module_path, attr_name, selector


class OverrideModule(nn.Module):
    """Drop-in wrapper for any non-`nn.Linear` module that routes forward through `fn`."""

    def __init__(
        self,
        mod: nn.Module,
        fn: NonMmaOverrideFn,
        *,
        spec: str,
        module_name: str = "",
    ) -> None:
        super().__init__()
        if not isinstance(mod, nn.Module):
            raise TypeError(f"OverrideModule requires an nn.Module, got {type(mod).__name__}")
        if isinstance(mod, (nn.Linear, OverrideLinear)) or hasattr(mod, "_cmb_linear_override"):
            raise TypeError(
                f"OverrideModule wraps non-nn.Linear modules; use linear_override for {type(mod).__name__}"
            )
        if isinstance(mod, OverrideModule) or hasattr(mod, "_cmb_non_mma_override"):
            existing = getattr(mod, "_cmb_non_mma_override", "<unknown>")
            raise ValueError(
                f"non_mma_override: module {module_name or '<unnamed>'!r} already has an override "
                f"({existing!r}); double-overriding is not allowed"
            )
        if not callable(fn):
            raise TypeError(f"OverrideModule requires a callable fn, got {type(fn).__name__}")
        self.original = mod
        self.fn = fn
        self.override_spec = spec
        self.module_name = module_name
        self._cmb_non_mma_override = spec
        self._pass_site_name = _detect_site_name_kwarg(fn)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            modules = self.__dict__.get("_modules")
            if modules is not None and "original" in modules:
                original = modules["original"]
                if original is not None:
                    return getattr(original, name)
            raise

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if self._pass_site_name and "site_name" not in kwargs:
            out = self.fn(self.original, *args, site_name=self.module_name, **kwargs)
        else:
            out = self.fn(self.original, *args, **kwargs)

        first_tensor = args[0] if args and isinstance(args[0], torch.Tensor) else None
        if first_tensor is not None:
            label = self.module_name or "<unnamed>"
            if isinstance(out, torch.Tensor):
                if out.device != first_tensor.device:
                    raise ValueError(
                        f"non_mma_override {self.override_spec!r} on {label}: "
                        f"expected output device {first_tensor.device}, got {out.device}"
                    )
            elif isinstance(out, tuple):
                for idx, item in enumerate(out):
                    if isinstance(item, torch.Tensor) and item.device != first_tensor.device:
                        raise ValueError(
                            f"non_mma_override {self.override_spec!r} on {label}: "
                            f"expected output[{idx}] device {first_tensor.device}, got {item.device}"
                        )
        return out

    def extra_repr(self) -> str:
        return f"original_type={type(self.original).__name__}, override_spec={self.override_spec!r}"


def _unwrap_non_mma(mod: nn.Module) -> nn.Module:
    return mod.original if isinstance(mod, OverrideModule) else mod


def _is_linear_like(mod: nn.Module) -> bool:
    return isinstance(mod, (nn.Linear, OverrideLinear)) or hasattr(mod, "_cmb_linear_override")


def _is_norm_module(name: str, mod: nn.Module) -> bool:
    if _is_linear_like(mod):
        return False
    target = _unwrap_non_mma(mod)
    cls_lower = type(target).__name__.lower()
    if "rmsnorm" in cls_lower or "layernorm" in cls_lower:
        return True
    is_leaf = len(target._modules) == 0
    name_lower = name.lower()
    return is_leaf and (name_lower.endswith("norm") or name_lower.endswith("layernorm"))


def _is_activation_module(name: str, mod: nn.Module) -> bool:
    if _is_linear_like(mod):
        return False
    target = _unwrap_non_mma(mod)
    if isinstance(target, (nn.SiLU, nn.GELU, nn.ReLU)):
        return True
    return name.endswith("act_fn")


def _is_rotary_module(name: str, mod: nn.Module) -> bool:
    if _is_linear_like(mod):
        return False
    target = _unwrap_non_mma(mod)
    if "rotaryembedding" in type(target).__name__.lower():
        return True
    return name.endswith("rotary_emb")


def _is_non_mma_candidate(name: str, mod: nn.Module) -> bool:
    return (
        _is_norm_module(name, mod)
        or _is_activation_module(name, mod)
        or _is_rotary_module(name, mod)
    )


def _iter_model_modules(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """Yield `(name, mod)` across `model` without descending into `OverrideModule.original`."""
    seen: set[int] = set()

    def walk(mod: nn.Module, prefix: str) -> Iterator[tuple[str, nn.Module]]:
        mod_id = id(mod)
        if mod_id in seen:
            return
        seen.add(mod_id)
        yield prefix, mod
        if isinstance(mod, OverrideModule):
            return
        for child_name, child in mod._modules.items():
            if child is None:
                continue
            sub = f"{prefix}.{child_name}" if prefix else child_name
            yield from walk(child, sub)

    yield from walk(model, "")


def _build_non_mma_selector_predicate(selector: str) -> Callable[[str, nn.Module], bool]:
    sel = selector.strip()
    if not sel:
        raise ValueError("non_mma_override selector must be non-empty")
    if sel == "all_norms":
        return _is_norm_module
    if sel == "all_activations":
        return _is_activation_module
    if sel == "all_non_mma":
        return _is_non_mma_candidate

    parts = [p.strip() for p in sel.split(",")]
    if any(not p for p in parts):
        raise ValueError(f"non_mma_override selector {selector!r} contains an empty token")

    def match_token(tok: str, name: str, mod: nn.Module) -> bool:
        if tok == "all_norms":
            return _is_norm_module(name, mod)
        if tok == "all_activations":
            return _is_activation_module(name, mod)
        if tok == "all_non_mma":
            return _is_non_mma_candidate(name, mod)
        return name == tok or name.endswith("." + tok) or fnmatch.fnmatch(name, tok)

    return lambda name, mod: any(match_token(tok, name, mod) for tok in parts)


def select_non_mma_modules(model: nn.Module, selector: str) -> list[str]:
    """Return names of non-MMA modules in `model` matching `selector`.

    Raises ValueError if any matching module is an `nn.Linear`/`OverrideLinear`,
    is already an `OverrideModule` (double override), is the root `""` module,
    or if zero modules match.
    """
    predicate = _build_non_mma_selector_predicate(selector)
    all_modules = list(_iter_model_modules(model))
    selected: list[str] = []
    for name, mod in all_modules:
        if not predicate(name, mod):
            continue
        if not name:
            raise ValueError(
                f"non_mma_override selector {selector!r} matched the root '' module; "
                "cannot replace the root module in place"
            )
        if _is_linear_like(mod):
            raise ValueError(
                f"non_mma_override selector {selector!r} matched linear module {name!r} "
                f"({type(mod).__name__}); use linear_override for nn.Linear modules"
            )
        if isinstance(mod, OverrideModule) or hasattr(mod, "_cmb_non_mma_override"):
            existing = getattr(mod, "_cmb_non_mma_override", "<unknown>")
            raise ValueError(
                f"non_mma_override: module {name!r} already has an override ({existing!r}); "
                "double-overriding is not allowed"
            )
        selected.append(name)

    if not selected:
        candidates = [name for name, mod in all_modules if name and _is_non_mma_candidate(name, mod)]
        sample = candidates[:8]
        raise ValueError(
            f"non_mma_override selector {selector!r} matched 0 non-MMA modules "
            f"(model has {len(candidates)} candidate non-MMA modules; sample: {sample})"
        )
    return selected


def apply_non_mma_override(
    model: nn.Module,
    spec: str,
    *,
    fn: NonMmaOverrideFn | None = None,
) -> list[str]:
    """Apply a non-MMA override spec to `model` in place, returning replaced module names."""
    module_path, attr_name, selector = parse_non_mma_override_spec(spec)
    if fn is None:
        callable_fn = _load_callable(module_path, attr_name, label="non_mma_override")
    else:
        if not callable(fn):
            raise ValueError(
                f"non_mma_override: provided fn for {spec!r} is not callable (got {type(fn).__name__})"
            )
        callable_fn = fn

    targets = select_non_mma_modules(model, selector)
    modules = dict(model.named_modules())
    for name in targets:
        if not name:
            raise ValueError("non_mma_override: cannot replace a root module in place")
        parent_name, _, child = name.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        target_mod = modules[name]
        setattr(parent, child, OverrideModule(target_mod, callable_fn, spec=spec, module_name=name))
    return targets


def fp32_rmsnorm(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Reference non-MMA override: deterministic IEEE FP32 RMSNorm cast back to `x.dtype`."""
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    if eps is None:
        eps = 1e-6
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    weight = getattr(module, "weight", None)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def fp32_activation(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Reference non-MMA override: run activation module in FP32 and cast back to `x.dtype`."""
    return module(x.float()).to(x.dtype)


def fp32_module(module: nn.Module, *args: Any, **kwargs: Any) -> Any:
    """Reference non-MMA override: run `module` on FP32 floating inputs and cast outputs back.

    Delegates RMSNorm modules to `fp32_rmsnorm` and `nn.LayerNorm` to FP32
    `F.layer_norm` so low-precision module weights do not mismatch FP32 inputs.
    """
    if "rmsnorm" in type(module).__name__.lower():
        if len(args) == 1 and not kwargs and isinstance(args[0], torch.Tensor):
            return fp32_rmsnorm(module, args[0])
        if (
            not args
            and len(kwargs) == 1
            and "hidden_states" in kwargs
            and isinstance(kwargs["hidden_states"], torch.Tensor)
        ):
            return fp32_rmsnorm(module, kwargs["hidden_states"])

    if isinstance(module, nn.LayerNorm) and len(args) == 1 and not kwargs and isinstance(args[0], torch.Tensor):
        x = args[0]
        w = module.weight.float() if module.weight is not None else None
        b = module.bias.float() if module.bias is not None else None
        return F.layer_norm(x.float(), module.normalized_shape, w, b, module.eps).to(x.dtype)

    orig_dtype: torch.dtype | None = None
    fp32_args = []
    for arg in args:
        if isinstance(arg, torch.Tensor) and arg.is_floating_point():
            if orig_dtype is None:
                orig_dtype = arg.dtype
            fp32_args.append(arg.float())
        else:
            fp32_args.append(arg)

    fp32_kwargs = {}
    for key, val in kwargs.items():
        if isinstance(val, torch.Tensor) and val.is_floating_point():
            if orig_dtype is None:
                orig_dtype = val.dtype
            fp32_kwargs[key] = val.float()
        else:
            fp32_kwargs[key] = val

    out = module(*fp32_args, **fp32_kwargs)
    if orig_dtype is None:
        return out
    if isinstance(out, torch.Tensor):
        return out.to(orig_dtype) if out.is_floating_point() else out
    if isinstance(out, tuple):
        return tuple(
            item.to(orig_dtype) if isinstance(item, torch.Tensor) and item.is_floating_point() else item
            for item in out
        )
    return out
