"""Lazy, larger-than-memory prediction of memberships with dask."""

import copy
import threading
from collections.abc import Hashable

import dask.array as da
import numpy as np
import torch
import xarray as xr

from .data import split_at_time_gaps, to_dsv
from .model import MembershipNet, resolve_device

# Pings of context the network needs on each side (two 3x3 convolutions).
_OVERLAP: int = 2


def predict(
    model: MembershipNet,
    sv: xr.DataArray,
    *,
    chunk_pings: int = 1024,
    max_gap_seconds: float = 300,
    device: str = "auto",
) -> xr.DataArray:
    """Predict cluster memberships for every pixel of an ``Sv`` array.

    Parameters
    ----------
    model : MembershipNet
        Trained model, for instance from ``load_model``.
    sv : xarray.DataArray
        Sv with ``ping_time``, ``depth`` and ``channel`` dimensions, holding the
        model's channels. Pixels with a non-finite channel are invalid.
    chunk_pings : int
        Pings given to the model at once; lower it if memory runs out.
    max_gap_seconds : float
        Pings further apart than this are predicted independently.
    device : str
        ``"auto"``, ``"cpu"``, ``"mps"`` or ``"cuda"``.

    Returns
    -------
    xarray.DataArray
        Lazy ``membership`` array on ``(cluster, ping_time, depth)``, NaN on
        invalid pixels.
    """
    sv = sv.sel(channel=list(model.channels)).transpose("channel", "ping_time", "depth")
    # A chunk must be at least as long as the context shared with its neighbours.
    chunk_pings = max(chunk_pings, _OVERLAP)
    torch_device: torch.device = resolve_device(device)
    model = copy.deepcopy(model).to(torch_device).eval()
    lock: threading.Lock = threading.Lock()

    def predict_block(block: np.ndarray) -> np.ndarray:
        dsv, valid = to_dsv(block)
        with lock, torch.inference_mode():
            membership: torch.Tensor = model(
                torch.from_numpy(dsv)[None].to(torch_device),
                torch.from_numpy(valid)[None].to(torch_device),
            )[0]
        return np.where(valid, membership.cpu().numpy(), np.nan).astype(np.float32)

    parts: list[da.Array] = []
    for segment in split_at_time_gaps(sv, max_gap_seconds):
        data: da.Array = segment.chunk(
            {"channel": -1, "ping_time": chunk_pings, "depth": -1}
        ).data
        overlap: dict[int, int] = {
            0: 0,
            1: _OVERLAP if data.numblocks[1] > 1 else 0,
            2: 0,
        }
        data = da.overlap.overlap(data, depth=overlap, boundary="none")
        output: da.Array = data.map_blocks(
            predict_block,
            chunks=((model.clusters,), data.chunks[1], data.chunks[2]),
            dtype=np.float32,
            meta=np.empty((0, 0, 0), dtype=np.float32),
        )
        parts.append(da.overlap.trim_internal(output, overlap, boundary="none"))

    coords: dict[Hashable, xr.Variable] = {
        name: coord.variable
        for name, coord in sv.coords.items()
        if set(coord.dims) <= {"ping_time", "depth"}
    }
    result: xr.DataArray = xr.DataArray(
        da.concatenate(parts, axis=1),
        dims=("cluster", "ping_time", "depth"),
        coords={"cluster": np.arange(model.clusters), **coords},
        name="membership",
    )
    # Segments leave uneven chunks, which Zarr cannot store.
    return result.chunk(
        {"cluster": -1, "ping_time": chunk_pings, "depth": -1}
    ).drop_encoding()
