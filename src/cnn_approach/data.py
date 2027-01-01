"""Lazy sampling of dSv patches from acoustic xarray data."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise, product
from math import ceil

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

FREQUENCIES_HZ: tuple[float, float, float] = (38e3, 70e3, 120e3)

# One PatchDataset item, or a batch of them.
Item = dict[str, torch.Tensor]


@dataclass(frozen=True)
class Cell:
    """Region of a scene in sample indices; limits are exclusive."""

    p: int
    d: int
    p_limit: int
    d_limit: int


@dataclass(frozen=True)
class Patch:
    """First ping and depth indices of a patch in ``scenes[scene_index]``."""

    scene_index: int
    p: int
    d: int


def make_cells(
    n_pings: int,
    n_depths: int,
    patch_shape: tuple[int, int],
    shift_size_pct: float,
) -> Iterator[Cell]:
    """Tile a scene with cells ``shift_size_pct`` percent larger than a patch."""
    cell_p, cell_d = (s + ceil(s * shift_size_pct / 100) for s in patch_shape)
    for p, d in product(range(0, n_pings, cell_p), range(0, n_depths, cell_d)):
        yield Cell(p, d, min(p + cell_p, n_pings), min(d + cell_d, n_depths))


def sample_patch(
    cell: Cell, patch_shape: tuple[int, int], seed: int, scene_index: int
) -> Patch:
    """Place a patch at a reproducible random position within a cell."""
    rng: np.random.Generator = np.random.default_rng(
        np.random.SeedSequence([seed, scene_index, cell.p, cell.d])
    )
    slack_p: int = max(0, cell.p_limit - cell.p - patch_shape[0])
    slack_d: int = max(0, cell.d_limit - cell.d - patch_shape[1])
    p: int = cell.p + int(rng.integers(slack_p + 1))
    d: int = cell.d + int(rng.integers(slack_d + 1))
    return Patch(scene_index, p, d)


def channel_labels(
    ds: xr.Dataset, frequencies_hz: tuple[float, ...]
) -> tuple[str, ...]:
    """Labels of the channels within 1 Hz of each frequency, in the order given."""
    nominal: np.ndarray = ds.frequency_nominal.values
    labels: list[str] = []
    for frequency in frequencies_hz:
        matches: np.ndarray = np.flatnonzero(np.abs(nominal - frequency) <= 1)
        if len(matches) != 1:
            raise ValueError(f"expected exactly one channel at {frequency:g} Hz")
        labels.append(str(ds.channel.values[matches[0]]))
    return tuple(labels)


def to_dsv(sv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn ``(3, pings, depths)`` Sv into dSv, a validity mask and reference Sv.

    The first channel is the reference. A pixel is valid when all three channels
    are finite. The ``(2, ...)`` dSv and ``(1, ...)`` reference Sv are
    zero-filled elsewhere.
    """
    sv = np.asarray(sv, dtype=np.float32)
    valid: np.ndarray = np.isfinite(sv).all(axis=0)
    with np.errstate(invalid="ignore"):
        dsv: np.ndarray = sv[1:] - sv[:1]
    return np.where(valid, dsv, 0), valid, np.where(valid, sv[:1], 0)


def split_at_time_gaps[T: (xr.Dataset, xr.DataArray)](
    data: T, max_gap_seconds: float
) -> list[T]:
    """Split along ``ping_time`` wherever the time step exceeds the maximum gap."""
    seconds: np.ndarray = np.diff(data.ping_time.values) / np.timedelta64(1, "s")
    gaps: list[int] = (np.flatnonzero(seconds > max_gap_seconds) + 1).tolist()
    bounds: list[int] = [0, *gaps, data.ping_time.size]
    return [data.isel(ping_time=slice(start, stop)) for start, stop in pairwise(bounds)]


class PatchDataset(Dataset[Item]):
    """Randomly shifted dSv patches, one per cell, read on demand.

    Parameters
    ----------
    scenes : list of xarray.Dataset
        Each has an ``Sv`` variable on ``ping_time``, ``depth`` and ``channel``,
        a ``frequency_nominal`` variable in Hz and optionally a boolean
        ``valid`` mask. Patches never span two scenes.
    patch_shape : tuple of int
        Patch size as ``(pings, depth samples)``.
    frequencies_hz : tuple of float
        The reference frequency followed by the two compared to it.
    seed : int
        Seed of the patch offsets, which are drawn once at creation.
    shift_size_pct : float
        Extra cell size, as a percentage of the patch size, per axis.
    min_samples : int
        Patches with fewer valid pixels are dropped.

    Notes
    -----
    Items hold ``target``, the raw ``(2, pings, depths)`` dSv, ``reference``,
    the ``(1, pings, depths)`` Sv of the reference channel, and the boolean
    ``valid`` mask. Patches crossing a scene edge are padded with invalid pixels.
    Creation reads every candidate patch once to count its valid pixels.
    """

    def __init__(
        self,
        scenes: list[xr.Dataset],
        patch_shape: tuple[int, int],
        *,
        frequencies_hz: tuple[float, ...] = FREQUENCIES_HZ,
        seed: int = 0,
        shift_size_pct: float = 10,
        min_samples: int = 100,
    ):
        if not scenes:
            raise ValueError("at least one scene is required")
        self.scenes: list[xr.Dataset] = scenes
        self.patch_shape: tuple[int, int] = patch_shape
        self.channels: tuple[str, ...] = channel_labels(scenes[0], frequencies_hz)
        self.patches: list[Patch] = []
        for scene_index, ds in enumerate(scenes):
            cells: Iterator[Cell] = make_cells(
                ds.sizes["ping_time"], ds.sizes["depth"], patch_shape, shift_size_pct
            )
            for cell in cells:
                patch: Patch = sample_patch(cell, patch_shape, seed, scene_index)
                if self._read(patch)[1].sum() >= min_samples:
                    self.patches.append(patch)
        if not self.patches:
            raise ValueError("no patch has enough valid pixels")

    def _read(self, patch: Patch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ds: xr.Dataset = self.scenes[patch.scene_index]
        window: dict[str, slice] = {
            "ping_time": slice(patch.p, patch.p + self.patch_shape[0]),
            "depth": slice(patch.d, patch.d + self.patch_shape[1]),
        }
        sv: xr.DataArray = ds.Sv.isel(window).sel(channel=list(self.channels))
        dsv, valid, reference_sv = to_dsv(
            sv.transpose("channel", "ping_time", "depth").values
        )
        if "valid" in ds:
            valid &= ds.valid.isel(window).transpose("ping_time", "depth").values
        target: np.ndarray = np.zeros((2, *self.patch_shape), dtype=np.float32)
        mask: np.ndarray = np.zeros(self.patch_shape, dtype=bool)
        p, d = valid.shape
        target[:, :p, :d] = np.where(valid, dsv, 0)
        mask[:p, :d] = valid
        reference: np.ndarray = np.zeros((1, *self.patch_shape), dtype=np.float32)
        reference[:, :p, :d] = np.where(valid, reference_sv, 0)
        return target, mask, reference

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int) -> Item:
        target, valid, reference = self._read(self.patches[index])
        return {
            "target": torch.from_numpy(target),
            "valid": torch.from_numpy(valid),
            "reference": torch.from_numpy(reference),
        }
