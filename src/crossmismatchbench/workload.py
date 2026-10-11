"""Workloads (L5) and the executor that runs one on one stack."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Sequence

from .levels import Track

if TYPE_CHECKING:
    from .executor import PromptInput


class Mode(str, Enum):
    GENERATE = "generate"  # inference track: tokens and answers
    SCORE = "score"  # training track: teacher-forced log-probs on fixed text


@dataclass(frozen=True)
class InputSet:
    """Prompts pinned to a dataset revision. `domain` is code, math, chat, ... (open question)."""

    dataset: str
    revision: str
    split: str
    n: int
    domain: str
    seed: int = 0


@dataclass(frozen=True)
class Workload:
    name: str
    track: Track
    mode: Mode
    inputs: InputSet
    max_new_tokens: int = 0  # GENERATE only; greedy decoding
    top_k_saved: int = 20

    def __post_init__(self) -> None:
        if (self.mode is Mode.GENERATE) != (self.max_new_tokens > 0):
            raise ValueError(f"{self.name}: max_new_tokens > 0 exactly when mode is GENERATE")


@dataclass(frozen=True)
class Capture:
    """What to record beyond top-K outputs (Q55).

    `logit_prompts`: the full-vocabulary logits of the first `logit_prompts`
    prompts are saved; the bitwise and value families need them.
    `probe_prompts`: on the first `probe_prompts` prompts, the output tensors of
    `steps` (site-list step ids) are captured in score mode (ADR 0010); an empty
    tuple captures none, and None captures every step. The two counts are
    separate because step captures are about ten times larger than full logits.
    """

    probe_prompts: int = 0
    steps: tuple[str, ...] | None = ()
    logit_prompts: int = 0


@dataclass(frozen=True)
class Outputs:
    """Artifacts of one executed run, as paths inside the run directory."""

    run_dir: Path
    tokens: Path | None  # GENERATE: generated token ids per prompt
    top_k: Path  # top-K ids and logits per position
    task_scores: Path | None  # per-prompt correctness, when the workload has labels
    probe_logits: Path | None  # full logits on the probe subset
    captures: Path | None  # step outputs on the probe subset, per Capture


class Executor(Protocol):
    """Runs a workload on one stack, writing Outputs (executor.HFExecutor for HF).

    The stack is the full description of the execution: swaps are already
    applied to it (swap.apply), and the executor realizes each component and
    setting, e.g. by registering a kernel as an operator override (tier 2,
    ADR 0005). An executor that cannot realize a component or lacks a
    required setting must raise, not skip it.
    """

    def run(self, workload: Workload, prompts: Sequence["PromptInput"], capture: Capture, run_dir: Path) -> Outputs: ...
