from pathlib import Path

import numpy as np
import torch
import xarray as xr

from ..data import (
    PatchDataset,
    split_at_time_gaps,
    split_chronologically,
    validate_input,
    validate_splits,
)
from .config import TrainingConfig


def device(name: str) -> torch.device:
    if name == "auto":
        name = (
            "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(name)


def initial_centers(dataset: PatchDataset, clusters: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    centers = np.empty((0, 2), dtype=np.float32)
    keys = np.empty(0, dtype=np.float64)
    for values in dataset.iter_all_valid_values():
        candidates = np.concatenate((centers, np.asarray(values, dtype=np.float32)))
        candidate_keys = np.concatenate((keys, rng.random(len(values))))
        take = min(clusters, len(candidates))
        chosen = np.argpartition(candidate_keys, take - 1)[:take]
        centers, keys = candidates[chosen], candidate_keys[chosen]
    if len(centers) < clusters:
        raise ValueError(
            "training data must contain at least as many valid pixels as clusters"
        )
    return torch.from_numpy(centers)


def datasets_for_training(config: TrainingConfig):
    source: xr.Dataset | None = None
    opened: list[xr.Dataset] = []
    split_metadata: dict
    try:
        if config.store:
            source = xr.open_zarr(config.store, chunks=None)
            validate_input(source, frequencies_hz=config.frequencies_hz)
            train_view, validation_view, split_metadata = split_chronologically(
                source,
                frequencies_hz=config.frequencies_hz,
                train_fraction=config.train_fraction,
                buffer_hours=config.buffer_hours,
            )
            train_parts = split_at_time_gaps(train_view, config.max_gap_seconds)
            validation_parts = split_at_time_gaps(
                validation_view, config.max_gap_seconds
            )
            split_metadata.update(
                {
                    "max_gap_seconds": config.max_gap_seconds,
                    "train_segments": len(train_parts),
                    "validation_segments": len(validation_parts),
                    "mask_policy": "finite selected Sv channels; mask_clean ignored",
                }
            )
            opened.extend([source, *train_parts, *validation_parts])
        else:
            paths = [Path(p) for p in (*config.train, *config.validation)]
            for path in paths:
                opened.append(xr.open_zarr(path, chunks=None))
            train_ds = opened[: len(config.train)]
            validation_ds = opened[len(config.train) :]
            validate_splits(
                train_ds,
                validation_ds,
                frequencies_hz=config.frequencies_hz,
            )
            train_parts = [
                part
                for ds in train_ds
                for part in split_at_time_gaps(ds, config.max_gap_seconds)
            ]
            validation_parts = [
                part
                for ds in validation_ds
                for part in split_at_time_gaps(ds, config.max_gap_seconds)
            ]
            split_metadata = {
                "mode": "explicit_stores",
                "train_stores": list(config.train),
                "validation_stores": list(config.validation),
                "max_gap_seconds": config.max_gap_seconds,
                "train_segments": len(train_parts),
                "validation_segments": len(validation_parts),
            }
        return train_parts, validation_parts, split_metadata, opened
    except Exception:
        for ds in opened:
            ds.close()
        raise
