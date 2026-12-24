from __future__ import annotations

import math
from dataclasses import dataclass

import matplotlib
import matplotlib.dates as mdates
import numpy as np
import torch
import xarray as xr
from echograms import RGB, echogram
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from ..model import MembershipNet
from .data import PatchDataset


@dataclass
class InspectionPatch:
    sv: xr.DataArray
    valid: np.ndarray
    dsv: np.ndarray
    membership: np.ndarray
    scene_index: int
    ping_start: int
    depth_start: int


def predict_patch(
    dataset: PatchDataset, index: int, model: MembershipNet, device: torch.device
) -> InspectionPatch:
    """Run the same padded, normalized patch input used by validation."""
    if index < 0 or index >= len(dataset):
        raise ValueError(f"patch index {index} is outside 0..{len(dataset) - 1}")
    location = dataset.patches[index]
    scene_index, ping, depth = location.scene_index, location.p, location.d
    selection = {
        "ping_time": slice(
            ping, min(ping + dataset.patch_shape[0], location.cell.p_limit)
        ),
        "depth": slice(
            depth, min(depth + dataset.patch_shape[1], location.cell.d_limit)
        ),
    }
    sv = (
        dataset.scenes[scene_index]
        .Sv.isel(channel=list(dataset.channel_indices[scene_index]), **selection)
        .transpose("ping_time", "depth", "channel")
        .load()
    )
    n_pings, n_depths = sv.sizes["ping_time"], sv.sizes["depth"]
    if min(n_pings, n_depths) < 2:
        raise ValueError(
            f"patch {index} needs at least two pings and two depths to plot"
        )
    patch = dataset[index]
    valid = patch["valid"].numpy()[:n_pings, :n_depths]
    mask = xr.DataArray(
        valid,
        dims=("ping_time", "depth"),
        coords={"ping_time": sv.ping_time, "depth": sv.depth},
    )
    sv = sv.where(mask)
    model.eval()
    with torch.inference_mode():
        membership = model(patch["input"].unsqueeze(0).to(device))[0]
    membership = membership.cpu().numpy()[:, :n_pings, :n_depths]
    if not np.isfinite(membership).all():
        raise ValueError(f"model produced non-finite memberships for patch {index}")
    return InspectionPatch(
        sv=sv,
        valid=valid,
        dsv=patch["target"].numpy()[:, :n_pings, :n_depths],
        membership=membership,
        scene_index=scene_index,
        ping_start=ping,
        depth_start=depth,
    )


def _figure(width: float, height: float) -> Figure:
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def _axes_coordinates(ax, patch: InspectionPatch) -> None:
    ax.set_facecolor("#d9d9d9")
    units = patch.sv.depth.attrs.get("units")
    ax.set_ylabel(f"Depth [{units}]" if units else "Depth")
    ax.yaxis.set_inverted(True)
    if np.issubdtype(patch.sv.ping_time.dtype, np.datetime64):
        formatter = mdates.ConciseDateFormatter(
            ax.xaxis.get_major_locator(), show_offset=False
        )
        ax.xaxis.set_major_formatter(formatter)
        start = np.datetime_as_string(patch.sv.ping_time.values[0], unit="s").replace(
            "T", " "
        )
        ax.set_xlabel(f"Ping time (from {start})")
    else:
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Ping time")


def rgb_figure(patch: InspectionPatch, vmin: float = -90, vmax: float = -30) -> Figure:
    fig = _figure(10, 4)
    ax = fig.subplots()
    ax.set_facecolor("#d9d9d9")
    echogram(patch.sv, RGB(vmin=vmin, vmax=vmax), ax=ax)
    _axes_coordinates(ax, patch)
    ax.set_title(
        f"Sv RGB: 38 kHz red, 70 kHz green, 120 kHz blue ({vmin:g} to {vmax:g} dB)"
    )
    return fig


def soft_figure(patch: InspectionPatch) -> Figure:
    clusters = patch.membership.shape[0]
    columns = min(3, clusters)
    rows = math.ceil(clusters / columns)
    fig = _figure(4 * columns, 3 * rows)
    axes = fig.subplots(rows, columns, squeeze=False)
    cmap = matplotlib.colormaps["viridis"].with_extremes(bad="#d9d9d9")
    mesh = None
    for k, ax in enumerate(axes.flat):
        if k >= clusters:
            ax.set_visible(False)
            continue
        image = np.ma.array(patch.membership[k].T, mask=~patch.valid.T)
        mesh = ax.pcolormesh(
            patch.sv.ping_time.values,
            patch.sv.depth.values,
            image,
            shading="nearest",
            cmap=cmap,
            vmin=0,
            vmax=1,
            rasterized=True,
        )
        _axes_coordinates(ax, patch)
        ax.set_title(f"Class {k}")
    fig.colorbar(mesh, ax=list(axes.flat), label="Soft membership")
    fig.suptitle("Per-class soft memberships")
    return fig


def class_figure(
    patch: InspectionPatch, max_scatter: int = 50_000, seed: int = 0
) -> tuple[Figure, int]:
    if max_scatter < 1:
        raise ValueError("max_scatter must be positive")
    clusters = patch.membership.shape[0]
    if clusters <= 10:
        colors = np.asarray(matplotlib.colormaps["tab10"].colors[:clusters])
    elif clusters <= 20:
        colors = np.asarray(matplotlib.colormaps["tab20"].colors[:clusters])
    else:
        colors = matplotlib.colormaps["hsv"](np.arange(clusters) / clusters)
    cmap = ListedColormap(colors, bad="#d9d9d9")
    norm = BoundaryNorm(np.arange(clusters + 1) - 0.5, clusters)
    labels = patch.membership.argmax(axis=0)
    fig = _figure(12, 4.5)
    ax, scatter = fig.subplots(1, 2)
    image = np.ma.array(labels.T, mask=~patch.valid.T)
    mesh = ax.pcolormesh(
        patch.sv.ping_time.values,
        patch.sv.depth.values,
        image,
        shading="nearest",
        cmap=cmap,
        norm=norm,
        rasterized=True,
    )
    _axes_coordinates(ax, patch)
    ax.set_title("Highest-membership class")
    fig.colorbar(mesh, ax=ax, ticks=np.arange(clusters), label="Class")
    values = patch.dsv[:, patch.valid].T
    classes = labels[patch.valid]
    count = len(classes)
    if count > max_scatter:
        chosen = np.random.default_rng(seed).choice(count, max_scatter, replace=False)
        values, classes = values[chosen], classes[chosen]
    if len(classes):
        scatter.scatter(
            values[:, 0],
            values[:, 1],
            c=colors[classes],
            s=3,
            alpha=0.5,
            rasterized=True,
        )
    else:
        scatter.text(
            0.5,
            0.5,
            "No valid pixels",
            ha="center",
            va="center",
            transform=scatter.transAxes,
        )
    scatter.axhline(0, color="0.7", linewidth=0.5)
    scatter.axvline(0, color="0.7", linewidth=0.5)
    scatter.set_xlabel("Sv(70 kHz) − Sv(38 kHz) [dB]")
    scatter.set_ylabel("Sv(120 kHz) − Sv(38 kHz) [dB]")
    scatter.set_title(f"Raw dSv by class ({len(classes):,}/{count:,} pixels)")
    return fig, len(classes)
