import json
from pathlib import Path

import numpy as np
import xarray as xr

from .validate import validate_input


def split_chronologically(
    ds: xr.Dataset,
    *,
    frequencies_hz: tuple[float, ...],
    train_fraction: float = 0.8,
    buffer_hours: float = 24,
) -> tuple[xr.Dataset, xr.Dataset, dict]:
    """Split by ping order; leave the requested time buffer before validation."""
    validate_input(ds, frequencies_hz=frequencies_hz)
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
        round(buffer_hours * 3600 * 1_000_000_000), "ns"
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
        "validation_start_time": str(
            np.datetime_as_string(times[validation_index], unit="ns")
        ),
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
    return [
        ds.isel(ping_time=slice(int(start), int(stop)))
        for start, stop in zip(starts, stops, strict=True)
    ]


def validate_splits(
    train: list[xr.Dataset | str],
    validation: list[xr.Dataset | str],
    *,
    frequencies_hz: tuple[float, ...],
) -> None:
    if not train or not validation:
        raise ValueError(
            "at least one training and one validation xarray view are required"
        )
    for item in (*train, *validation):
        if not isinstance(item, (xr.Dataset, str, Path)):
            raise TypeError("splits must contain xarray datasets or Zarr paths")
    train_paths = {
        str(Path(ds).resolve()) for ds in train if isinstance(ds, (str, Path))
    }
    validation_paths = {
        str(Path(ds).resolve())
        for ds in validation
        if isinstance(ds, (str, Path))
    }
    if train_paths & validation_paths or (
        {id(ds) for ds in train if isinstance(ds, xr.Dataset)}
        & {id(ds) for ds in validation if isinstance(ds, xr.Dataset)}
    ):
        raise ValueError("the same store or dataset cannot occur in both splits")

    def open_if_needed(item):
        return (
            xr.open_zarr(item, chunks=None)
            if isinstance(item, (str, bytes, Path))
            else item
        )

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
            validate_input(ds, frequencies_hz=frequencies_hz)
        train_seeds = {
            json_seed
            for ds in train_ds
            if (json_seed := _synthetic_seed(ds)) is not None
        }
        validation_seeds = {
            json_seed
            for ds in validation_ds
            if (json_seed := _synthetic_seed(ds)) is not None
        }
        if train_seeds & validation_seeds:
            raise ValueError(
                "synthetic training and validation scenes must use different seeds"
            )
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
