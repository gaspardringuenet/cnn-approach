import numpy as np
import xarray as xr

FREQUENCY_TOLERANCE_HZ = 1.0


def resolve_channel_indices(
    ds: xr.Dataset, frequencies_hz: tuple[float, ...]
) -> tuple[int, ...]:
    """Return the index of the channel nearest each frequency, in the order given."""
    if "frequency_nominal" not in ds or ds.frequency_nominal.dims != ("channel",):
        raise ValueError("frequency_nominal must be a variable on the channel dimension")
    if ds.frequency_nominal.attrs.get("units") != "Hz":
        raise ValueError("frequency_nominal must have units of Hz")
    nominal = np.asarray(ds.frequency_nominal.values, dtype=np.float64)
    indices = []
    for frequency in frequencies_hz:
        matches = np.flatnonzero(np.abs(nominal - frequency) <= FREQUENCY_TOLERANCE_HZ)
        if len(matches) != 1:
            raise ValueError(
                f"Sv must contain exactly one channel within "
                f"{FREQUENCY_TOLERANCE_HZ:g} Hz of {frequency:g} Hz"
            )
        indices.append(int(matches[0]))
    if len(set(indices)) != len(indices):
        raise ValueError("frequencies_hz must select distinct channels")
    return tuple(indices)


def validate_input(ds: xr.Dataset, *, frequencies_hz: tuple[float, ...]) -> None:
    if "Sv" not in ds or set(ds.Sv.dims) != {"ping_time", "depth", "channel"}:
        raise ValueError("Sv must have ping_time, depth and channel dimensions")
    resolve_channel_indices(ds, frequencies_hz)
    if "valid" in ds and (
        set(ds.valid.dims) != {"ping_time", "depth"} or ds.valid.dtype != np.dtype(bool)
    ):
        raise ValueError("valid must be a boolean ping_time × depth mask")
    if not ds.sizes["ping_time"] or not ds.sizes["depth"]:
        raise ValueError("Sv must not have empty ping_time or depth dimensions")
