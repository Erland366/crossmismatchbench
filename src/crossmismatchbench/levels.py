"""Shared enums: vendors, levels, tracks and swap sides (docs/CONTEXT.md)."""

from enum import Enum


class Vendor(str, Enum):
    NVIDIA = "nvidia"
    AMD = "amd"
    TENSTORRENT = "tenstorrent"  # Blackhole p150b (Q34), a target like AMD


class Level(str, Enum):
    """Rungs where mismatch is measured. Metric families sit above L4 (CONTEXT.md)."""

    L0_INSTRUCTION = "L0"
    L1_KERNEL = "L1"
    L2_OPERATOR = "L2"
    L3_LAYER = "L3"
    L4_LOGITS = "L4"
    L5_WORKLOAD = "L5"


class Track(str, Enum):
    """ADR 0003: each track has its own reference format and primary families."""

    INFERENCE = "inference"
    TRAINING = "training"


class Side(str, Enum):
    """Which run a swap changes. The NVIDIA reference never changes on its own."""

    TARGET = "target"  # AMD side only: kernels, libraries, precision of one part
    BOTH = "both"  # workload-defining settings: batch size, format, architecture
