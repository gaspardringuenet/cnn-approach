"""PatchDataset(torch.utils.data.Dataset) class performing lazy sampling of
acoustic data patches"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

from .sampler import Cell, Patch, make_scene_cells, shift_patches_in_cells
from .validate import resolve_channel_indices, validate_input


@dataclass(frozen=True)
class Normalization:
    mean: tuple[float, float]
    std: tuple[float, float]


class PatchDatasetError(ValueError):
    """Exception raised when building a PatchDataset"""


class PatchDataset(Dataset):
    """Lazily read dSv patches from xarray scenes or Zarr stores.

    A *scene* is one acoustic data array used as a source of patches: an
    xarray Dataset, or a Zarr store given as a path. Each scene has an ``Sv``
    variable on ``ping_time``, ``depth`` and ``channel`` dimensions and an
    optional boolean ``valid`` mask. A scene's ``scene_index`` is its position
    in ``input``, and ``scenes`` holds the opened scenes in that same order.

    Each item is a ``(2, patch_pings, patch_depth)`` raw dSv target with a
    boolean validity mask, plus a normalized model input that adds a validity
    channel. Patches are read on demand, so scenes are never fully loaded.

    Parameters
    ----------
    input : list of xarray.Dataset or path-like
        One or more scenes to sample. Paths are opened lazily and closed by
        ``close``.
        Each scene needs an ``Sv`` variable with ``ping_time``, ``depth`` and
        ``channel`` dimensions and must contain every requested channel once.
        An optional boolean ``valid`` mask of shape ``(ping_time, depth)`` is
        combined with the finiteness of the selected channels.
    patch_shape : tuple of int
        Patch size as ``(pings, depth samples)``.
    frequencies_hz : tuple of float
        Three distinct nominal frequencies in Hz: the reference followed by the
        two frequencies whose responses relative to the reference are formed.
        Each scene must have exactly one channel within 1 Hz of each frequency,
        as given by its ``frequency_nominal`` variable.
    shift_patches : bool, default False
        Legacy switch. Used only when ``sampling`` is None; ``True`` selects
        ``"cells"`` and ``False`` selects ``"fixed"``.
    sampling : {"cells", "fixed", "overlap"}, optional
        ``"cells"`` tiles each scene into parent cells larger than the patch
        by ``shift_size_pct`` percent and places one randomly shifted patch in
        each cell. The offsets are drawn once, when the dataset is created.
        ``"fixed"`` gives a gap-free, non-overlapping tiling for validation.
        ``"overlap"`` gives a covering tiling whose stride is set by
        ``overlap_fraction``, for inference.
    seed : int, default 0
        Seed for the random cell offsets in ``"cells"`` mode.
    shift_size_pct : float, default 10
        Extra parent-cell size, as a percentage of the patch size, per axis.
    overlap_fraction : float, default 0.5
        Fraction of each patch shared with its neighbour in ``"overlap"`` mode.
    min_samples : int, default 100
        Minimum number of valid pixels a patch needs to be kept. Patches below
        this are not sampled, so the default drops empty patches.

    Attributes
    ----------
    patches : list of Patch
        Patch locations, fixed when the dataset is created.
    scenes : list of xarray.Dataset
        Opened scenes in the order given. ``scene_index`` values refer to
        positions in this list.
    normalization : Normalization or None
        Per-channel dSv mean and standard deviation. Must be set before items
        are read.

    Raises
    ------
    ValueError
        If the patch shape, channels, seed, shift, overlap or sampling mode
        are invalid.
    PatchDatasetError
        If an input is neither an xarray Dataset nor a path, or if a scene
        cannot be opened or does not match the input contract. The original
        exception is chained as ``__cause__``.

    Notes
    -----
    Patches that extend past a scene edge are padded with invalid pixels, and
    the item's ``valid`` mask marks where data exists. Accessing an item
    before ``normalization`` is set raises ``RuntimeError``. Construction reads
    every candidate patch once to count its valid pixels, so it costs one full
    pass over the scenes.
    """

    def __init__(
        self,
        input: list[xr.Dataset | str],
        patch_shape: tuple[int, int],
        *,
        frequencies_hz: tuple[float, ...],
        shift_patches: bool = False,
        sampling: Literal["cells", "fixed", "overlap"] | None = None,
        seed: int = 0,
        shift_size_pct: float = 10,
        overlap_fraction: float = 0.5,
        min_samples: int = 100,
    ):

        # Validate arguments
        if not input or len(patch_shape) != 2 or any(x < 1 for x in patch_shape):
            raise ValueError(
                "at least one scene and positive patch dimensions are required"
            )
        if len(frequencies_hz) != 3 or len(set(frequencies_hz)) != 3:
            raise ValueError("provide three distinct nominal frequencies")
        if not all(np.isfinite(f) and f > 0 for f in frequencies_hz):
            raise ValueError("frequencies_hz must be finite and positive")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not np.isfinite(shift_size_pct) or shift_size_pct < 0:
            raise ValueError("shift_size_pct must be finite and nonnegative")
        if not 0 <= overlap_fraction < 1:
            raise ValueError("overlap_fraction must be in [0, 1)")
        if not isinstance(min_samples, int) or not (
            1 <= min_samples <= patch_shape[0] * patch_shape[1]
        ):
            raise ValueError("min_samples must be an integer from 1 to the patch area")
        if sampling is None:
            sampling = "cells" if shift_patches else "fixed"
        if sampling not in ("cells", "fixed", "overlap"):
            raise ValueError("sampling must be cells, fixed, or overlap")

        # Init attributes
        self.patch_shape: tuple[int, int] = (int(patch_shape[0]), int(patch_shape[1]))
        self.frequencies_hz: tuple[float, ...] = tuple(float(f) for f in frequencies_hz)
        self.channel_indices: list[tuple[int, ...]] = []
        self.normalization: Normalization | None = None
        self._opened: list[xr.Dataset] = []
        self.scenes: list[xr.Dataset] = []
        self.sampling: Literal["cells", "fixed", "overlap"] = sampling
        self.seed: int = seed
        self.shift_size_pct: float = shift_size_pct
        self.overlap_fraction: float = overlap_fraction
        self.min_samples: int = min_samples
        self.patches: list[Patch] = []

        # Sample Patches for all 'scenes' (xr.Datasets) based on sampling mode
        try:
            # Open all xr.Datasets
            for scene in input:
                if isinstance(scene, (str, Path)):
                    ds = xr.open_zarr(scene, chunks=None)
                    self._opened.append(ds)
                elif isinstance(scene, xr.Dataset):
                    ds = scene
                else:
                    raise TypeError(
                        "Patch inputs must be xarray datasets or Zarr paths"
                    )
                self.scenes.append(ds)
            # Validate all xr.Datasets & sample patches
            for scene_index, ds in enumerate(self.scenes):
                validate_input(ds, frequencies_hz=self.frequencies_hz)
                self.channel_indices.append(
                    resolve_channel_indices(ds, self.frequencies_hz)
                )
                self._add_scene_patches(scene_index, ds)
        # If any Exception is raised, close all xr.Datasets and raise PatchDatasetError
        except Exception as e:
            self.close()
            raise PatchDatasetError("Failed to initialize the dataset") from e

    def _add_scene_patches(self, scene_index: int, ds: xr.Dataset) -> None:
        n_pings, n_depths = ds.sizes["ping_time"], ds.sizes["depth"]
        cells = make_scene_cells(
            sampling=self.sampling,
            patch_shape=self.patch_shape,
            n_pings=n_pings,
            n_depths=n_depths,
            shift_size_pct=self.shift_size_pct,
            overlap_fraction=self.overlap_fraction,
        )
        scene_patches = [
            Patch(index=-1, scene_index=scene_index, p=cell.p, d=cell.d, cell=cell)
            for cell in cells
        ]
        if self.sampling == "cells":
            shift_patches_in_cells(
                scene_patches,
                patch_shape=self.patch_shape,
                seed=self.seed,
                scene_index=scene_index,
            )
        # Indices are assigned only to kept patches, so they stay contiguous.
        for patch in scene_patches:
            _, valid = _read_patch(self, patch)
            if valid.sum() >= self.min_samples:
                patch.index = len(self.patches)
                self.patches.append(patch)

    def close(self) -> None:
        for ds in self._opened:
            ds.close()
        self._opened.clear()

    def __len__(self) -> int:
        return len(self.patches)

    def read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        return _read_patch(self, self.patches[index])

    def read_scene_patch(
        self, scene_index: int, p: int, d: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read a fixed, padded patch without changing the sampler state."""
        # Create a Patch object at the required position in the scene
        ds = self.scenes[scene_index]
        n_pings, n_depths = ds.sizes["ping_time"], ds.sizes["depth"]
        cell = Cell(p, d, n_pings, n_depths)
        patch = Patch(0, scene_index, p, d, cell)

        # Read the Patch's data
        return _read_patch(self, patch)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.normalization is None:
            raise RuntimeError(
                "normalization must be fitted on training data before loading patches"
            )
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
        for scene_index, ds in enumerate(self.scenes):
            for p in range(0, ds.sizes["ping_time"], patch_p):
                for d in range(0, ds.sizes["depth"], patch_d):
                    raw, valid = self.read_scene_patch(scene_index, p, d)
                    if valid.any():
                        yield raw[:, valid].T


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
        raise ValueError(
            "each training dSv channel must have finite, nonzero variation"
        )
    return Normalization(tuple(mean.tolist()), tuple(std.tolist()))


def _read_patch(dataset: PatchDataset, patch: Patch) -> tuple[np.ndarray, np.ndarray]:
    ds = dataset.scenes[patch.scene_index]
    selection = {
        "ping_time": slice(
            patch.p, min(patch.p + dataset.patch_shape[0], patch.cell.p_limit)
        ),
        "depth": slice(
            patch.d, min(patch.d + dataset.patch_shape[1], patch.cell.d_limit)
        ),
    }
    sv = np.asarray(
        ds.Sv.isel(
            channel=list(dataset.channel_indices[patch.scene_index]), **selection
        )
        .transpose("channel", "ping_time", "depth")
        .values,
        dtype=np.float32,
    )
    valid = np.isfinite(sv).all(axis=0)
    if "valid" in ds:
        valid &= np.asarray(
            ds.valid.isel(**selection).transpose("ping_time", "depth").values
        )
    with np.errstate(over="ignore", invalid="ignore"):
        dsv = sv[1:] - sv[:1]
    valid &= np.isfinite(dsv).all(axis=0)
    raw = np.zeros((2, *dataset.patch_shape), dtype=np.float32)
    mask = np.zeros(dataset.patch_shape, dtype=bool)
    p, d = valid.shape
    raw[:, :p, :d] = np.where(valid[None], dsv, 0)
    mask[:p, :d] = valid
    return raw, mask
