"""Tier 1: the operator harness (ADR 0005). Replays recorded reference inputs into
single operators on the target device without running the model.

The checkpoint is loaded on CPU through the HF loader, so checkpoint conversions
(such as fused expert weights) are handled exactly as in a full run. Only the
modules a requested step needs are moved to the device. Steps are recomputed with
the same replay rules as the full-model replay (`hf.replay_local`), so tier 1 and
tier 2 run the same code path; tests check that they agree bit for bit.

Attention steps need the causal mask, which a full run builds in its forward;
tier 1 builds it with transformers' own `create_causal_mask` for the sequence
length of the recorded inputs.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import torch

from .executor import load_model, realize_components
from .hf import AttentionCall, replay_local, step_capture_rules
from .inventory import OperatorInventory
from .sites import EXTERNAL_INPUTS, OperatorKind, SiteList


class Tier1Harness:
    def __init__(self, model: torch.nn.Module, inventory: OperatorInventory, sites: SiteList,
                 device: str | torch.device) -> None:
        if next(model.parameters()).device.type != "cpu":
            raise ValueError("load the model on CPU; the harness moves only the modules a step needs")
        self.model = model
        self.inventory = inventory
        self.sites = sites
        self.device = torch.device(device)
        self.modules = dict(model.named_modules())
        self.rules = {st: rule for st, rule, _ in step_capture_rules(inventory)}
        self._on_device: set[str] = set()

    @classmethod
    def load(cls, model_path: Path, settings: dict[str, str], components: Sequence, inventory: OperatorInventory,
             sites: SiteList, device: str) -> "Tier1Harness":
        if any(c.role == "fp8_linear" for c in components):
            raise ValueError("tier 1 with FP8 linears is not supported: weights would be quantized on CPU, "
                             "while full runs quantize on the device")
        model = load_model(model_path, settings, "cpu", components)
        realize_components(model, components, settings)
        return cls(model, inventory, sites, device)

    def _needed(self, step_id: str) -> list[str]:
        step, rule = self.sites.step(step_id), self.rules[step_id]
        names = [rule["module"]]
        if step.op is OperatorKind.ACTIVATION:
            names = [rule["module"].rsplit(".", 1)[0]]
        return names

    def _to_device(self, name: str) -> None:
        if name not in self._on_device and not any(name.startswith(n + ".") for n in self._on_device):
            self.modules[name].to(self.device)
            self._on_device.add(name)

    def _attention_call(self, attn_name: str, seq_len: int, dtype: torch.dtype) -> AttentionCall:
        from transformers.masking_utils import create_causal_mask
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        mod = self.modules[attn_name]
        cfg = self.model.config
        backend = cfg._attn_implementation
        fn = (sys.modules[type(mod).__module__].eager_attention_forward if backend == "eager"
              else ALL_ATTENTION_FUNCTIONS[backend])
        pos = torch.arange(seq_len, device=self.device)[None]
        emb = torch.zeros(1, seq_len, cfg.hidden_size, dtype=dtype, device=self.device)
        mask = create_causal_mask(config=cfg, inputs_embeds=emb, attention_mask=None, past_key_values=None,
                                  position_ids=pos)
        return AttentionCall(fn, mask, {"dropout": 0.0, "scaling": mod.scaling, "position_ids": pos})

    def replay(self, steps: Sequence[str], reference: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Local outputs of `steps` on the target device from the reference's recorded inputs."""
        calls: dict[str, AttentionCall] = {}
        for s in steps:
            step = self.sites.step(s)
            if set(step.inputs) & EXTERNAL_INPUTS:
                raise ValueError(f"{s} is fed by tokens or positions; tier 1 replays operators on recorded tensors")
            for name in self._needed(s):
                self._to_device(name)
            if step.op is OperatorKind.ATTENTION:
                name = self.rules[s]["module"]
                qk = reference[step.inputs[0]]
                calls[name] = self._attention_call(name, qk.shape[2], qk.dtype)
        return replay_local(self.model, self.inventory, self.sites, reference, {}, list(steps),
                            device=self.device, attention_calls=calls)
