from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from math import ceil
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Cell:
    """Rectangular region of a scene, in ping and depth sample indices.

    Attributes
    ----------
    p : int
        First ping index of the cell.
    d : int
        First depth sample index of the cell.
    p_limit : int
        Exclusive end ping index of the cell, clipped to the scene.
    d_limit : int
        Exclusive end depth sample index of the cell, clipped to the scene.
    """

    p: int
    d: int
    p_limit: int
    d_limit: int


@dataclass
class Patch:
    """Patch location within a scene, sampled from a parent cell.

    Attributes
    ----------
    index : int
        Position of the Patch in the dataset's Patch list.
    scene_index : int
        Index of the scene the patch reads from.
    p : int
        First ping index of the patch. In cells mode, shifted within the cell.
    d : int
        First depth sample index of the patch. In cells mode, shifted within
        the cell.
    cell : Cell
        Parent Cell the Patch was sampled from.
    """

    index: int
    scene_index: int
    p: int
    d: int
    cell: Cell

    def __iter__(self):
        yield self.scene_index
        yield self.p
        yield self.d


def parent_cell_shape(
    patch_shape: tuple[int, int], shift_size_pct: float
) -> tuple[int, int]:
    """Size of the non-overlapping cell that holds one randomly shifted patch."""
    patch_p, patch_d = patch_shape
    return (
        patch_p + ceil(patch_p * shift_size_pct / 100),
        patch_d + ceil(patch_d * shift_size_pct / 100),
    )


def _make_cells_cells(
    patch_shape: tuple[int, int],
    n_pings: int,
    n_depths: int,
    shift_size_pct: float,
    **_,
) -> Iterator[Cell]:
    cell_p, cell_d = parent_cell_shape(patch_shape, shift_size_pct)
    return (
        Cell(
            p,
            d,
            min(p + cell_p, n_pings),
            min(d + cell_d, n_depths),
        )
        for p, d in product(range(0, n_pings, cell_p), range(0, n_depths, cell_d))
    )


def _make_cells_fixed(
    patch_shape: tuple[int, int],
    n_pings: int,
    n_depths: int,
    **_,
) -> Iterator[Cell]:
    patch_p, patch_d = patch_shape
    starts_p = list(range(0, n_pings, patch_p))
    starts_d = list(range(0, n_depths, patch_d))
    return (
        Cell(
            p,
            d,
            min(p + patch_p, n_pings),
            min(d + patch_d, n_depths),
        )
        for p, d in product(starts_p, starts_d)
    )


def _make_cells_overlap(
    patch_shape: tuple[int, int],
    n_pings: int,
    n_depths: int,
    overlap_fraction: float,
    **_,
) -> Iterator[Cell]:
    patch_p, patch_d = patch_shape
    stride_p = max(1, round(patch_p * (1 - overlap_fraction)))
    stride_d = max(1, round(patch_d * (1 - overlap_fraction)))
    starts_p = _covering_starts(n_pings, patch_p, stride_p)
    starts_d = _covering_starts(n_depths, patch_d, stride_d)
    return (
        Cell(p, d, min(p + patch_p, n_pings), min(d + patch_d, n_depths))
        for p, d in product(starts_p, starts_d)
    )


def make_scene_cells(
    *,
    sampling: Literal["cells", "fixed", "overlap"],
    **kwargs,
) -> Iterator[Cell]:
    """Tile a scene with rectangular cells.

    Parameters
    ----------
    sampling : str
        "cells", "fixed", or "overlap" sampling mode.
    **kwargs:
        Arguments of ``_make_cells_cells``, ``_make_cells_fixed``,
        and ``_make_cells_overlap``.

    Returns
    -------
    Iterator[Cell]
        A generator of Cell objects. Each containing index coordinates in the scene.
    """
    registry = {
        "cells": _make_cells_cells,
        "fixed": _make_cells_fixed,
        "overlap": _make_cells_overlap,
    }
    if sampling not in registry:
        raise ValueError(f"Invalid sampling mode {sampling}")
    try:
        cells = registry[sampling](**kwargs)
    except TypeError as e:
        raise ValueError(
            f"Failed to sample cells using {sampling} sampling."
            " Possible cause: missing kwarg."
        ) from e
    else:
        return cells


def shift_patches_in_cells(
    patches: list[Patch],
    *,
    patch_shape: tuple[int, int],
    seed: int,
    scene_index: int = 0,
) -> None:
    """Randomly place a Patch within its parent Cell.

    Seeding is done using ``np.random.SeedSequence``. The entropy depends on
    seed, cell position, and scene index.

    Parameters
    ----------
    patches : list[Patch]
        List of Patch objects. Each Patch's position will be overlooked and
        overriden.
    patch_shape: tuple[int, int]
        Patch size as ``(pings, depth samples)``.
    seed: int
        Random seed.
    scene_index: int, default 0
        Index of the scene in the parent PatchDataset
    Returns
    -------
    None
        Elements of patchs are mutated.
    """
    patch_p, patch_d = patch_shape
    for patch in patches:
        if patch.scene_index != scene_index:
            continue
        available_p = max(0, patch.cell.p_limit - patch.cell.p - patch_p)
        available_d = max(0, patch.cell.d_limit - patch.cell.d - patch_d)
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, scene_index, patch.cell.p, patch.cell.d])
        )
        patch.p = patch.cell.p + int(rng.integers(available_p + 1))
        patch.d = patch.cell.d + int(rng.integers(available_d + 1))


def _covering_starts(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    last = length - patch
    if starts[-1] != last:
        starts.append(last)
    return starts
