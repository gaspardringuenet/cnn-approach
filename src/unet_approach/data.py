"""Chronological splits and streamed Zarr-backed acoustic patches."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import product
from math import ceil
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

CHANNELS = ("38 kHz", "70 kHz", "120 kHz")


@dataclass(frozen=True)
class Normalization:
    mean: tuple[float, float]
    std: tuple[float, float]


@dataclass
class Window:
    index: int
    scene_index: int
    p: int
    d: int
    p_limit: int
    d_limit: int
    cell_p: int
    cell_d: int

    def __iter__(self):
        yield self.scene_index
        yield self.p
        yield self.d


def validate_input(ds: xr.Dataset, channels: tuple[str, ...] = CHANNELS) -> None:
    if "Sv" not in ds or set(ds.Sv.dims) != {"ping_time", "depth", "channel"}:
        raise ValueError("Sv must have ping_time, depth and channel dimensions")
    channel_names = ds.channel.values.tolist()
    if any(channel_names.count(name) != 1 for name in channels):
        raise ValueError("Sv must contain each required channel exactly once")
    if "valid" in ds and (
        set(ds.valid.dims) != {"ping_time", "depth"}
        or ds.valid.dtype != np.dtype(bool)
    ):
        raise ValueError("valid must be a boolean ping_time × depth mask")
    if not ds.sizes["ping_time"] or not ds.sizes["depth"]:
        raise ValueError("Sv must not have empty ping_time or depth dimensions")


def split_chronologically(
    ds: xr.Dataset,
    *,
    train_fraction: float = 0.8,
    buffer_hours: float = 24,
) -> tuple[xr.Dataset, xr.Dataset, dict]:
    """Split by ping order; leave the requested time buffer before validation."""
    validate_input(ds)
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be strictly between 0 and 1")
    if not np.isfinite(buffer_hours) or buffer_hours < 0:
        raise ValueError("buffer_hours must be finite and nonnegative")
    times = np.asarray(ds.ping_time.values)
    if not np.issubdtype(times.dtype, np.datetime64) or np.isnat(times).any():
        raise ValueError("ping_time must contain finite datetime64 timestamps")
    if np.any(np.diff(times).astype("timedelta64[ns]") <= np.timedelta64(0, "ns")):
        raise ValueError("ping_time must be strictly increasing")
    split_index = int(np.floor(ds.sizes["ping_time"] * train_fraction))
    if split_index < 1 or split_index >= ds.sizes["ping_time"]:
        raise ValueError("chronological split leaves an empty partition")
    split_time = times[split_index]
    validation_start_time = split_time + np.timedelta64(
        int(round(buffer_hours * 3600 * 1_000_000_000)), "ns"
    )
    validation_index = int(np.searchsorted(times, validation_start_time, side="left"))
    if validation_index >= ds.sizes["ping_time"]:
        raise ValueError("buffer leaves no validation pings")
    train = ds.isel(ping_time=slice(0, split_index))
    validation = ds.isel(ping_time=slice(validation_index, None))
    metadata = {
        "train_fraction_by_ping_index": train_fraction,
        "buffer_hours": buffer_hours,
        "split_index": split_index,
        "split_time": str(np.datetime_as_string(split_time, unit="ns")),
        "validation_start_index": validation_index,
        "validation_start_time": str(np.datetime_as_string(times[validation_index], unit="ns")),
        "buffered_ping_count": validation_index - split_index,
    }
    return train, validation, metadata


def split_at_time_gaps(ds: xr.Dataset, max_gap_seconds: float) -> list[xr.Dataset]:
    """Return views that do not cross a large ping-time gap."""
    if not np.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
        raise ValueError("max_gap_seconds must be finite and positive")
    times = np.asarray(ds.ping_time.values)
    if not np.issubdtype(times.dtype, np.datetime64) or np.isnat(times).any():
        raise ValueError("ping_time must contain finite datetime64 timestamps")
    delta_seconds = np.diff(times).astype("timedelta64[ns]").astype(np.float64) / 1e9
    if np.any(delta_seconds <= 0):
        raise ValueError("ping_time must be strictly increasing")
    starts = np.concatenate(([0], np.flatnonzero(delta_seconds > max_gap_seconds) + 1))
    stops = np.concatenate((starts[1:], [len(times)]))
    return [ds.isel(ping_time=slice(int(start), int(stop))) for start, stop in zip(starts, stops, strict=True)]


class PatchDataset(Dataset):
    """Lazy patches over xarray scene views with fixed or randomized sampling."""

    def __init__(
        self,
        input: list[xr.Dataset | str],
        patch_shape: tuple[int, int],
        *,
        channels: tuple[str, ...] = CHANNELS,
        shift_patches: bool = False,
        sampling: str | None = None,
        seed: int = 0,
        shift_size_pct: float = 10,
        overlap_fraction: float = 0.5,
    ):
        if not input or len(patch_shape) != 2 or any(x < 1 for x in patch_shape):
            raise ValueError("at least one scene and positive patch dimensions are required")
        if len(channels) != 3 or len(set(channels)) != 3:
            raise ValueError("provide three distinct acoustic channels including the reference")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not np.isfinite(shift_size_pct) or shift_size_pct < 0:
            raise ValueError("shift_size_pct must be finite and nonnegative")
        if not 0 <= overlap_fraction < 1:
            raise ValueError("overlap_fraction must be in [0, 1)")
        if sampling is None:
            sampling = "cells" if shift_patches else "fixed"
        if sampling not in ("cells", "fixed", "overlap"):
            raise ValueError("sampling must be cells, fixed, or overlap")
        self.patch_shape = tuple(map(int, patch_shape))
        self.channels = tuple(channels)
        self.normalization: Normalization | None = None
        self._opened: list[xr.Dataset] = []
        self.data: list[xr.Dataset] = []
        self.scenes = self.data
        self.sampling = sampling
        self.seed = seed
        self.epoch = 0
        self.shift_size_pct = shift_size_pct
        self.overlap_fraction = overlap_fraction
        self.windows: list[Window] = []
        try:
            for scene in input:
                if isinstance(scene, (str, bytes, Path)):
                    ds = xr.open_zarr(scene, chunks=None)
                    self._opened.append(ds)
                elif isinstance(scene, xr.Dataset):
                    ds = scene
                else:
                    raise TypeError("patch inputs must be xarray datasets or Zarr paths")
                self.data.append(ds)
            for scene_index, ds in enumerate(self.data):
                validate_input(ds, self.channels)
                self._add_scene_windows(scene_index, ds)
        except Exception:
            self.close()
            raise

    def _add_scene_windows(self, scene_index: int, ds: xr.Dataset) -> None:
        n_pings, n_depths = ds.sizes["ping_time"], ds.sizes["depth"]
        patch_p, patch_d = self.patch_shape
        if self.sampling == "cells":
            cell_p = patch_p + ceil(patch_p * self.shift_size_pct / 100)
            cell_d = patch_d + ceil(patch_d * self.shift_size_pct / 100)
            cells = (
                (p, d, min(p + cell_p, n_pings), min(d + cell_d, n_depths))
                for p, d in product(range(0, n_pings, cell_p), range(0, n_depths, cell_d))
            )
        else:
            if self.sampling == "fixed":
                stride_p, stride_d = patch_p, patch_d
                starts_p = list(range(0, n_pings, patch_p))
                starts_d = list(range(0, n_depths, patch_d))
            else:
                stride_p = max(1, int(round(patch_p * (1 - self.overlap_fraction))))
                stride_d = max(1, int(round(patch_d * (1 - self.overlap_fraction))))
                starts_p = _covering_starts(n_pings, patch_p, stride_p)
                starts_d = _covering_starts(n_depths, patch_d, stride_d)
            cells = (
                (p, d, min(p + patch_p, n_pings), min(d + patch_d, n_depths))
                for p, d in product(starts_p, starts_d)
            )
        for cell_p, cell_d, p_limit, d_limit in cells:
            self.windows.append(Window(
                index=len(self.windows), scene_index=scene_index,
                p=cell_p, d=cell_d, p_limit=p_limit, d_limit=d_limit,
                cell_p=cell_p, cell_d=cell_d,
            ))
        if self.sampling == "cells":
            self.set_epoch(self.epoch)

    def set_epoch(self, epoch: int) -> None:
        """Set deterministic one-per-parent-cell offsets for this epoch."""
        self.epoch = int(epoch)
        if self.sampling != "cells":
            return
        patch_p, patch_d = self.patch_shape
        for window in self.windows:
            ds = self.data[window.scene_index]
            cell_p = patch_p + ceil(patch_p * self.shift_size_pct / 100)
            cell_d = patch_d + ceil(patch_d * self.shift_size_pct / 100)
            p_limit = min(window.cell_p + cell_p, ds.sizes["ping_time"])
            d_limit = min(window.cell_d + cell_d, ds.sizes["depth"])
            available_p = max(0, p_limit - window.cell_p - patch_p)
            available_d = max(0, d_limit - window.cell_d - patch_d)
            rng = np.random.default_rng(np.random.SeedSequence(
                [self.seed, self.epoch, window.scene_index, window.cell_p, window.cell_d]
            ))
            window.p = window.cell_p + int(rng.integers(available_p + 1))
            window.d = window.cell_d + int(rng.integers(available_d + 1))
            window.p_limit, window.d_limit = p_limit, d_limit

    def close(self) -> None:
        for ds in self._opened:
            ds.close()
        self._opened.clear()

    def __len__(self) -> int:
        return len(self.windows)

    def read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        return self._read_window(self.windows[index])

    def _read_window(self, window: Window) -> tuple[np.ndarray, np.ndarray]:
        ds = self.data[window.scene_index]
        selection = {
            "ping_time": slice(window.p, min(window.p + self.patch_shape[0], window.p_limit)),
            "depth": slice(window.d, min(window.d + self.patch_shape[1], window.d_limit)),
        }
        sv = np.asarray(
            ds.Sv.isel(**selection).sel(channel=list(self.channels))
            .transpose("channel", "ping_time", "depth").values,
            dtype=np.float32,
        )
        valid = np.isfinite(sv).all(axis=0)
        if "valid" in ds:
            valid &= np.asarray(ds.valid.isel(**selection).transpose("ping_time", "depth").values)
        with np.errstate(over="ignore", invalid="ignore"):
            dsv = sv[1:] - sv[:1]
        valid &= np.isfinite(dsv).all(axis=0)
        raw = np.zeros((2, *self.patch_shape), dtype=np.float32)
        mask = np.zeros(self.patch_shape, dtype=bool)
        p, d = valid.shape
        raw[:, :p, :d] = np.where(valid[None], dsv, 0)
        mask[:p, :d] = valid
        return raw, mask

    def read_scene_window(self, scene_index: int, p: int, d: int) -> tuple[np.ndarray, np.ndarray]:
        """Read a fixed, padded window without changing the sampler state."""
        ds = self.data[scene_index]
        window = Window(
            0, scene_index, p, d, ds.sizes["ping_time"], ds.sizes["depth"], p, d
        )
        return self._read_window(window)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.normalization is None:
            raise RuntimeError("normalization must be fitted on training data before loading patches")
        raw, valid = self.read(index)
        mean = np.asarray(self.normalization.mean, dtype=np.float32)[:, None, None]
        std = np.asarray(self.normalization.std, dtype=np.float32)[:, None, None]
        normalized = np.where(valid[None], (raw - mean) / std, 0)
        model_input = np.concatenate((normalized, valid[None].astype(np.float32)))
        return {
            "input": torch.from_numpy(model_input),
            "target": torch.from_numpy(raw),
            "valid": torch.from_numpy(valid),
        }

    def iter_all_valid_values(self):
        """Yield each pixel in every scene once, independent of sampler offsets."""
        patch_p, patch_d = self.patch_shape
        for scene_index, ds in enumerate(self.data):
            for p in range(0, ds.sizes["ping_time"], patch_p):
                for d in range(0, ds.sizes["depth"], patch_d):
                    raw, valid = self.read_scene_window(scene_index, p, d)
                    if valid.any():
                        yield raw[:, valid].T


def _covering_starts(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    last = length - patch
    if starts[-1] != last:
        starts.append(last)
    return starts


def fit_normalization(dataset: PatchDataset) -> Normalization:
    count = 0
    total = np.zeros(2, dtype=np.float64)
    total_sq = np.zeros(2, dtype=np.float64)
    for values in dataset.iter_all_valid_values():
        values = values.astype(np.float64)
        count += len(values)
        total += values.sum(axis=0)
        total_sq += (values * values).sum(axis=0)
    if not count:
        raise ValueError("training scenes contain no valid pixels")
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 0))
    if not np.isfinite(std).all() or np.any(std < 1e-6):
        raise ValueError("each training dSv channel must have finite, nonzero variation")
    return Normalization(tuple(mean.tolist()), tuple(std.tolist()))


def validate_splits(
    train: list[xr.Dataset | str],
    validation: list[xr.Dataset | str],
    *,
    channels: tuple[str, ...] = CHANNELS,
) -> None:
    if not train or not validation:
        raise ValueError("at least one training and one validation xarray view are required")
    train_paths = {str(Path(ds).resolve()) for ds in train if isinstance(ds, (str, bytes, Path))}
    validation_paths = {str(Path(ds).resolve()) for ds in validation if isinstance(ds, (str, bytes, Path))}
    if train_paths & validation_paths or (
        {id(ds) for ds in train if isinstance(ds, xr.Dataset)}
        & {id(ds) for ds in validation if isinstance(ds, xr.Dataset)}
    ):
        raise ValueError("the same store or dataset cannot occur in both splits")

    def open_if_needed(item):
        return xr.open_zarr(item, chunks=None) if isinstance(item, (str, bytes, Path)) else item

    opened: list[xr.Dataset] = []
    try:
        train_ds = []
        validation_ds = []
        for item, result in [
            *((item, train_ds) for item in train),
            *((item, validation_ds) for item in validation),
        ]:
            ds = open_if_needed(item)
            if ds is not item:
                opened.append(ds)
            result.append(ds)
        for ds in (*train_ds, *validation_ds):
            validate_input(ds, channels)
        train_seeds = {
            json_seed for ds in train_ds if (json_seed := _synthetic_seed(ds)) is not None
        }
        validation_seeds = {
            json_seed for ds in validation_ds if (json_seed := _synthetic_seed(ds)) is not None
        }
        if train_seeds & validation_seeds:
            raise ValueError("synthetic training and validation scenes must use different seeds")
    finally:
        for ds in opened:
            ds.close()


def _synthetic_seed(ds: xr.Dataset) -> int | None:
    if not ds.attrs.get("description", "").startswith("Synthetic acoustic scene;"):
        return None
    config = ds.attrs.get("config")
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except json.JSONDecodeError:
            return None
    return config.get("seed") if isinstance(config, dict) else None
