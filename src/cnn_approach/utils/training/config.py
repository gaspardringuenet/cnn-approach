from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

FREQUENCIES_HZ = (38000.0, 70000.0, 120000.0)


@dataclass
class RunConfig: ...


@dataclass
class ModelConfig:
    # number of membership classes K (at least 2)
    clusters: int = 8
    # width of the hidden CNN layers
    hidden_channels: int = 32


@dataclass
class DataConfig:
    # source store, split chronologically into train/validation
    store: str | None = None
    # nominal Hz: reference, 2nd, 3rd
    frequencies_hz: tuple[float, ...] = FREQUENCIES_HZ
    # share of pings used for training in the chronological split
    train_fraction: float = 0.8
    # hours skipped before validation to limit leakage
    buffer_hours: float = 24
    # ping-time gap that splits a scene into independent segments
    max_gap_seconds: float = 300
    # one shared set or one per patch
    center_mode: Literal["global", "patch"] = "global"
    # patch length along pings
    patch_pings: int = 256
    # patch length along depth samples
    patch_depth: int = 128
    # drop patches with fewer valid pixels than this
    min_samples: int = 1
    # random patch offset within its cell, % of patch size
    shift_size_pct: float = 10.0


@dataclass
class LossConfig:
    # fuzzy exponent m (> 1); higher gives softer memberships
    fuzzifier: float = 2.0
    # weight of the cross-cluster neighbour penalty
    spatial_weight: float = 10.0
    # neighbour penalty weight along pings
    ping_weight: float = 1.0
    # neighbour penalty weight along depth
    depth_weight: float = 1.0
    # neighbour penalty weight for diagonal neighbours
    diagonal_weight: float = 1.0


@dataclass
class TrainingConfig2:
    # Run configuration
    run: RunConfig
    # Dataset configuration
    data: DataConfig
    # MembershipNet model configuration
    model: ModelConfig
    # loss configuration
    loss: LossConfig
    # new output directory
    output: str
    # training passes over the training patches
    epochs: int = 20
    # patches per optimizer step
    batch_size: int = 2
    # Adam learning rate
    learning_rate: float = 0.001
    # random seed (nonnegative)
    seed: int = 0
    # compute device
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    # DataLoader workers for patch loading (0 = in-process)
    num_workers: int = 0


@dataclass(frozen=True)
class TrainingConfig:
    # new output directory
    output: str
    # nominal Hz: reference, 2nd, 3rd
    frequencies_hz: tuple[float, ...] = FREQUENCIES_HZ
    # source store, split chronologically into train/validation
    store: str | None = None
    # explicit training Zarr stores
    train: tuple[str, ...] = ()
    # explicit validation stores (required with --train)
    validation: tuple[str, ...] = ()
    # share of pings used for training in the chronological split
    train_fraction: float = 0.8
    # hours skipped before validation to limit leakage
    buffer_hours: float = 24
    # ping-time gap that splits a scene into independent segments
    max_gap_seconds: float = 300
    # one shared set or one per patch
    center_mode: Literal["global", "patch"] = "global"
    # number of membership classes K (at least 2)
    clusters: int = 8
    # width of the hidden CNN layers
    hidden_channels: int = 32
    # patch length along pings
    patch_pings: int = 256
    # patch length along depth samples
    patch_depth: int = 128
    # drop patches with fewer valid pixels than this
    min_samples: int = 1
    # training passes over the training patches
    epochs: int = 20
    # patches per optimizer step
    batch_size: int = 2
    # Adam learning rate
    learning_rate: float = 0.001
    # fuzzy exponent m (> 1); higher gives softer memberships
    fuzzifier: float = 2.0
    # weight of the cross-cluster neighbour penalty
    spatial_weight: float = 10.0
    # neighbour penalty weight along pings
    ping_weight: float = 1.0
    # neighbour penalty weight along depth
    depth_weight: float = 1.0
    # neighbour penalty weight for diagonal neighbours
    diagonal_weight: float = 1.0
    # random patch offset within its cell, % of patch size
    shift_size_pct: float = 10.0
    # random seed (nonnegative)
    seed: int = 0
    # compute device
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    # DataLoader workers for patch loading (0 = in-process)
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
