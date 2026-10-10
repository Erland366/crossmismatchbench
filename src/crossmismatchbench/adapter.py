"""Implementation adapters: how one model implementation meets the shared contract.

An adapter supplies the implementation's operator inventory and turns any
captured tensor into the reference implementation's layout. That transform
may only reshape, unpad or permute (ADR 0010); `check_value_preserving`
enforces this on every captured tensor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from .inventory import OperatorInventory

_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def bit_view(t: torch.Tensor) -> torch.Tensor:
    """The raw bit patterns of a floating-point tensor, flattened."""
    if not t.dtype.is_floating_point:
        raise TypeError(f"expected a floating-point tensor, got {t.dtype}")
    return t.detach().contiguous().view(_BITS[t.element_size()]).reshape(-1)


class ValueChangedError(ValueError):
    """A layout transform changed values instead of only moving them."""


def check_value_preserving(source: torch.Tensor, result: torch.Tensor, what: str) -> None:
    """Raise unless every value in `result` is a value of `source` (as a multiset of bit
    patterns, so unpadding may drop values but nothing may be created or rounded)."""
    if source.dtype != result.dtype:
        raise ValueChangedError(f"{what}: dtype changed from {source.dtype} to {result.dtype}")
    src_vals, src_counts = torch.unique(bit_view(source).cpu(), return_counts=True)
    res_vals, res_counts = torch.unique(bit_view(result).cpu(), return_counts=True)
    idx = torch.searchsorted(src_vals, res_vals).clamp(max=max(len(src_vals) - 1, 0))
    present = (src_vals[idx] == res_vals) if len(src_vals) else torch.zeros_like(res_vals, dtype=torch.bool)
    if not bool(present.all()):
        raise ValueChangedError(f"{what}: result has {int((~present).sum())} bit patterns absent from the source")
    if bool((res_counts > src_counts[idx]).any()):
        raise ValueChangedError(f"{what}: result repeats values more often than the source holds them")


class ImplementationAdapter(Protocol):
    """What a model implementation provides to the pipeline (contract item 2, Q38)."""

    implementation: str

    def inventory(self) -> "OperatorInventory": ...

    def to_reference_layout(self, step_id: str, tensor: torch.Tensor) -> torch.Tensor:
        """Return the tensor for `step_id` in the reference layout, using only
        reshape, unpad and permute. Callers check the result with
        check_value_preserving."""
        ...
