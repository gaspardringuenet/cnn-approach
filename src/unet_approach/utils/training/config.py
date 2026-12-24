from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    output: str
    frequencies_hz: tuple[float, ...]
    store: str | None = None
    train: tuple[str, ...] = ()
    validation: tuple[str, ...] = ()
    train_fraction: float = 0.8
    buffer_hours: float = 24
    max_gap_seconds: float = 300
    center_mode: str = "global"
    clusters: int = 8
    hidden_channels: int = 32
    patch_pings: int = 256
    patch_depth: int = 128
    min_samples: int = 1
    epochs: int = 20
    batch_size: int = 2
    learning_rate: float = 0.001
    fuzzifier: float = 2.0
    spatial_weight: float = 10.0
    ping_weight: float = 1.0
    depth_weight: float = 1.0
    diagonal_weight: float = 1.0
    shift_size_pct: float = 10.0
    seed: int = 0
    device: str = "auto"
    num_workers: int = 0

    def __post_init__(self) -> None:
        if not self.output:
            raise ValueError("output directory is required")
        if bool(self.store) == bool(self.train or self.validation):
            raise ValueError(
                "provide either one source store or explicit train and validation stores"
            )
        if not self.store and (not self.train or not self.validation):
            raise ValueError(
                "explicit mode requires both training and validation stores"
            )
        if len(self.frequencies_hz) != 3 or len(set(self.frequencies_hz)) != 3:
            raise ValueError("exactly three distinct nominal frequencies are required")
        if not all(math.isfinite(f) and f > 0 for f in self.frequencies_hz):
            raise ValueError("frequencies_hz must be finite and positive")
        if self.center_mode not in ("global", "patch"):
            raise ValueError("center_mode must be global or patch")
        if (
            min(
                self.clusters - 1,
                self.hidden_channels,
                self.patch_pings,
                self.patch_depth,
                self.epochs,
                self.batch_size,
            )
            < 1
        ):
            raise ValueError(
                "clusters must be at least 2 and other dimensions positive"
            )
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if self.min_samples < 1:
            raise ValueError("min_samples must be at least 1")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.shift_size_pct) or self.shift_size_pct < 0:
            raise ValueError("shift_size_pct must be finite and nonnegative")
        if self.device not in ("auto", "cpu", "mps", "cuda"):
            raise ValueError("device must be auto, cpu, mps or cuda")
        if self.num_workers < 0:
            raise ValueError("num_workers must be nonnegative")
