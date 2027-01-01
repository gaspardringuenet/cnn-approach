"""Lazy, larger-than-memory prediction of memberships with dask."""

import copy
import threading
from collections.abc import Callable, Hashable

import dask.array as da
import numpy as np
import torch
import xarray as xr

from .data import split_at_time_gaps, to_dsv
from .model import (
    BaseMembershipNet,
    MembershipNet,
    UNetMembershipNet,
    resolve_device,
)

# Pings of context the CNN needs on each side (two 3x3 convolutions).
_CNN_OVERLAP: int = 2


def predict_cnn(
    model: MembershipNet,
    sv: xr.DataArray,
    *,
    chunk_pings: int = 1024,
    max_gap_seconds: float = 300,
    device: str = "auto",
) -> xr.DataArray:
    """Predict CNN cluster memberships for every pixel of an ``Sv`` array.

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
    # A chunk must be at least as long as the context shared with its neighbours.
    chunk_pings = max(chunk_pings, _CNN_OVERLAP)
    return _predict(
        model,
        sv,
        ping_chunks=lambda _: chunk_pings,
        overlap_pings=_CNN_OVERLAP,
        output_chunk_pings=chunk_pings,
        max_gap_seconds=max_gap_seconds,
        device=device,
    )


def predict_unet(
    model: UNetMembershipNet,
    sv: xr.DataArray,
    *,
    chunk_pings: int = 1024,
    max_gap_seconds: float = 300,
    device: str = "auto",
) -> xr.DataArray:
    """Predict UNet cluster memberships for every pixel of an ``Sv`` array.

    Same parameters and result as ``predict_cnn``. ``chunk_pings`` is rounded up
    to a multiple of ``model.stride`` and to at least ``model.context``. Each
    block also reads ``model.context`` pings on both sides, so small chunks are
    wasteful.
    """
    stride: int = model.stride
    context: int = model.context
    # Blocks must start on the pooling grid of the whole segment.
    size: int = -(-max(chunk_pings, context) // stride) * stride

    def ping_chunks(n_pings: int) -> tuple[int, ...]:
        chunks: list[int] = [size] * (n_pings // size)
        if n_pings % size:
            chunks.append(n_pings % size)
        # A short tail would make dask rechunk into misaligned blocks.
        if len(chunks) > 1 and chunks[-1] < context:
            tail: int = chunks.pop()
            chunks[-1] += tail
        return tuple(chunks)

    return _predict(
        model,
        sv,
        ping_chunks=ping_chunks,
        overlap_pings=context,
        output_chunk_pings=size,
        max_gap_seconds=max_gap_seconds,
        device=device,
    )


def _predict(
    model: BaseMembershipNet,
    sv: xr.DataArray,
    *,
    ping_chunks: Callable[[int], int | tuple[int, ...]],
    overlap_pings: int,
    output_chunk_pings: int,
    max_gap_seconds: float,
    device: str,
) -> xr.DataArray:
    sv = sv.sel(channel=list(model.channels)).transpose("channel", "ping_time", "depth")
    torch_device: torch.device = resolve_device(device)
    model = copy.deepcopy(model).to(torch_device).eval()
    lock: threading.Lock = threading.Lock()

    def predict_block(block: np.ndarray) -> np.ndarray:
        dsv, valid, reference = to_dsv(block)
        with lock, torch.inference_mode():
            membership: torch.Tensor = model(
                torch.from_numpy(dsv)[None].to(torch_device),
                torch.from_numpy(valid)[None].to(torch_device),
                torch.from_numpy(reference)[None].to(torch_device),
            )[0]
        return np.where(valid, membership.cpu().numpy(), np.nan).astype(np.float32)

    parts: list[da.Array] = []
    for segment in split_at_time_gaps(sv, max_gap_seconds):
        data: da.Array = segment.chunk(
            {
                "channel": -1,
                "ping_time": ping_chunks(segment.sizes["ping_time"]),
                "depth": -1,
            }
        ).data
        overlap: dict[int, int] = {
            0: 0,
            1: overlap_pings if data.numblocks[1] > 1 else 0,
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
        {"cluster": -1, "ping_time": output_chunk_pings, "depth": -1}
    ).drop_encoding()
