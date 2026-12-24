"""Split-safe, streamed patches and training-only normalization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

from ...utils.data import resolve_channel_indices
from .. import FREQUENCIES_HZ


@dataclass(frozen=True)
class Normalization:
    mean: tuple[float, float]
    std: tuple[float, float]


class PatchDataset(Dataset):
    """Non-overlapping patches loaded lazily from whole-scene Zarr stores."""

    def __init__(self, paths: list[Path], patch_shape: tuple[int, int]):
        if not paths or len(patch_shape) != 2 or min(patch_shape) < 1:
            raise ValueError(
                "at least one scene and positive patch dimensions are required"
            )
        self.patch_shape = patch_shape
        self.normalization: Normalization | None = None
        self.scenes: list[xr.Dataset] = []
        self.windows: list[tuple[int, int, int]] = []
        self.channel_indices: list[tuple[int, ...]] = []
        try:
            for path in paths:
                scene = xr.open_zarr(path, chunks=None)
                self.scenes.append(scene)
                if "Sv" not in scene or set(scene.Sv.dims) != {
                    "ping_time",
                    "depth",
                    "channel",
                }:
                    raise ValueError(
                        f"{path}: Sv must have ping_time, depth and channel dimensions"
                    )
                try:
                    channel_indices = resolve_channel_indices(scene, FREQUENCIES_HZ)
                except ValueError as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                self.channel_indices.append(channel_indices)
                if "valid" in scene and (
                    set(scene.valid.dims) != {"ping_time", "depth"}
                    or scene.valid.dtype != np.dtype(bool)
                ):
                    raise ValueError(
                        f"{path}: valid must be a boolean ping_time × depth mask"
                    )
                n_pings, n_depths = scene.sizes["ping_time"], scene.sizes["depth"]
                if not n_pings or not n_depths:
                    raise ValueError(f"{path}: empty scene")
                index = len(self.scenes) - 1
                self.windows.extend(
                    (index, p, d)
                    for p in range(0, n_pings, patch_shape[0])
                    for d in range(0, n_depths, patch_shape[1])
                )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for scene in self.scenes:
            scene.close()

    def __len__(self) -> int:
        return len(self.windows)

    def read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        scene_index, ping, depth = self.windows[index]
        scene = self.scenes[scene_index]
        selection = {
            "ping_time": slice(ping, ping + self.patch_shape[0]),
            "depth": slice(depth, depth + self.patch_shape[1]),
        }
        sv = np.asarray(
            scene.Sv.isel(channel=list(self.channel_indices[scene_index]), **selection)
            .transpose("channel", "ping_time", "depth")
            .values,
            dtype=np.float32,
        )
        valid = np.isfinite(sv).all(axis=0)
        if "valid" in scene:
            valid &= np.asarray(
                scene.valid.isel(**selection).transpose("ping_time", "depth").values
            )
        with np.errstate(over="ignore", invalid="ignore"):
            dsv = sv[1:] - sv[:1]
        valid &= np.isfinite(dsv).all(axis=0)
        result = np.zeros((2, *self.patch_shape), dtype=np.float32)
        mask = np.zeros(self.patch_shape, dtype=bool)
        p, d = valid.shape
        result[:, :p, :d] = np.where(valid[None], dsv, 0)
        mask[:p, :d] = valid
        return result, mask

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.normalization is None:
            raise RuntimeError(
                "normalization must be fitted on training data before loading patches"
            )
        raw, valid = self.read(index)
        mean = np.asarray(self.normalization.mean, dtype=np.float32)[:, None, None]
        std = np.asarray(self.normalization.std, dtype=np.float32)[:, None, None]
        normalized = np.where(valid[None], (raw - mean) / std, 0)
        inputs = np.concatenate((normalized, valid[None].astype(np.float32)))
        return {
            "input": torch.from_numpy(inputs),
            "target": torch.from_numpy(raw),
            "valid": torch.from_numpy(valid),
        }


def fit_normalization(dataset: PatchDataset) -> Normalization:
    """Compute population statistics once per valid training pixel."""
    count = 0
    total = np.zeros(2, dtype=np.float64)
    total_sq = np.zeros(2, dtype=np.float64)
    for index in range(len(dataset)):
        values, mask = dataset.read(index)
        valid_values = values[:, mask].astype(np.float64)
        count += valid_values.shape[1]
        total += valid_values.sum(axis=1)
        total_sq += (valid_values * valid_values).sum(axis=1)
    if not count:
        raise ValueError("training scenes contain no valid pixels")
    mean = total / count
    variance = np.maximum(total_sq / count - mean * mean, 0)
    std = np.sqrt(variance)
    if not np.isfinite(std).all() or np.any(std < 1e-6):
        raise ValueError(
            "each training dSv channel must have finite, nonzero variation"
        )
    return Normalization(tuple(mean.tolist()), tuple(std.tolist()))


def validate_splits(train: list[Path], validation: list[Path]) -> None:
    if not train or not validation:
        raise ValueError("at least one training and one validation scene are required")
    resolved_train = [path.resolve(strict=True) for path in train]
    resolved_val = [path.resolve(strict=True) for path in validation]
    all_paths = resolved_train + resolved_val
    if len(set(all_paths)) != len(all_paths):
        raise ValueError("a scene cannot be repeated or used in both splits")
    # Copies of this project's synthetic scenes with the same seed are not independent.
    seeds: list[set[int]] = []
    for paths in (resolved_train, resolved_val):
        split_seeds: set[int] = set()
        for path in paths:
            with xr.open_zarr(path, chunks=None) as scene:
                if scene.attrs.get("description", "").startswith(
                    "Synthetic acoustic scene;"
                ):
                    split_seeds.add(int(json.loads(scene.attrs["config"])["seed"]))
        seeds.append(split_seeds)
    if seeds[0] & seeds[1]:
        raise ValueError(
            "synthetic training and validation scenes must use different seeds"
        )
