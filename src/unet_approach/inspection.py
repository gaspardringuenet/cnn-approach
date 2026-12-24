"""Render checkpoint predictions for selected validation patches."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import numpy as np
import torch
import xarray as xr
from echograms import RGB, echogram
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from .data import CHANNELS, Normalization, PatchDataset, split_at_time_gaps
from .model import MembershipNet
from .training import _device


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
    window = dataset.windows[index]
    scene_index, ping, depth = window.scene_index, window.p, window.d
    selection = {
        "ping_time": slice(ping, min(ping + dataset.patch_shape[0], window.p_limit)),
        "depth": slice(depth, min(depth + dataset.patch_shape[1], window.d_limit)),
    }
    sv = (
        dataset.scenes[scene_index].Sv.isel(**selection)
        .sel(channel=list(dataset.channels))
        .transpose("ping_time", "depth", "channel")
        .load()
    )
    n_pings, n_depths = sv.sizes["ping_time"], sv.sizes["depth"]
    if min(n_pings, n_depths) < 2:
        raise ValueError(f"patch {index} needs at least two pings and two depths to plot")
    patch = dataset[index]
    valid = patch["valid"].numpy()[:n_pings, :n_depths]
    mask = xr.DataArray(valid, dims=("ping_time", "depth"),
                        coords={"ping_time": sv.ping_time, "depth": sv.depth})
    sv = sv.where(mask)
    model.eval()
    with torch.inference_mode():
        membership = model(patch["input"].unsqueeze(0).to(device))[0]
    membership = membership.cpu().numpy()[:, :n_pings, :n_depths]
    if not np.isfinite(membership).all():
        raise ValueError(f"model produced non-finite memberships for patch {index}")
    return InspectionPatch(
        sv=sv, valid=valid, dsv=patch["target"].numpy()[:, :n_pings, :n_depths],
        membership=membership, scene_index=scene_index, ping_start=ping, depth_start=depth,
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
        formatter = mdates.ConciseDateFormatter(ax.xaxis.get_major_locator(), show_offset=False)
        ax.xaxis.set_major_formatter(formatter)
        start = np.datetime_as_string(patch.sv.ping_time.values[0], unit="s").replace("T", " ")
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
    ax.set_title(f"Sv RGB: 38 kHz red, 70 kHz green, 120 kHz blue ({vmin:g} to {vmax:g} dB)")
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
            patch.sv.ping_time.values, patch.sv.depth.values, image,
            shading="nearest", cmap=cmap, vmin=0, vmax=1, rasterized=True,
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
        patch.sv.ping_time.values, patch.sv.depth.values, image,
        shading="nearest", cmap=cmap, norm=norm, rasterized=True,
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
        scatter.scatter(values[:, 0], values[:, 1], c=colors[classes], s=3, alpha=0.5, rasterized=True)
    else:
        scatter.text(0.5, 0.5, "No valid pixels", ha="center", va="center", transform=scatter.transAxes)
    scatter.axhline(0, color="0.7", linewidth=0.5)
    scatter.axvline(0, color="0.7", linewidth=0.5)
    scatter.set_xlabel("Sv(70 kHz) − Sv(38 kHz) [dB]")
    scatter.set_ylabel("Sv(120 kHz) − Sv(38 kHz) [dB]")
    scatter.set_title(f"Raw dSv by class ({len(classes):,}/{count:,} pixels)")
    return fig, len(classes)


def inspect_checkpoint(
    checkpoint_path: Path,
    output: Path,
    patch_indices: list[int],
    *,
    validation: list[Path] | None = None,
    device_name: str = "auto",
    vmin: float = -90,
    vmax: float = -30,
    max_scatter: int = 50_000,
    scatter_seed: int = 0,
) -> Path:
    if not patch_indices or len(set(patch_indices)) != len(patch_indices):
        raise ValueError("select at least one patch without duplicate indices")
    if not math.isfinite(vmin) or not math.isfinite(vmax) or vmin >= vmax:
        raise ValueError("RGB display limits must be finite and increasing")
    if max_scatter < 1 or scatter_seed < 0:
        raise ValueError("max_scatter must be positive and scatter_seed nonnegative")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    stats = checkpoint["normalization"]
    mean, std = np.asarray(stats["mean"]), np.asarray(stats["std"])
    if mean.shape != (2,) or std.shape != (2,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("checkpoint normalization is invalid")
    opened: list[xr.Dataset] = []
    if validation is not None:
        validation_scenes = [xr.open_zarr(path, chunks=None) for path in validation]
        opened.extend(validation_scenes)
    elif config.get("store"):
        source = xr.open_zarr(config["store"], chunks=None)
        opened.append(source)
        validation_index = checkpoint["split"]["validation_start_index"]
        validation_view = source.isel(ping_time=slice(validation_index, None))
        validation_scenes = split_at_time_gaps(validation_view, checkpoint["split"]["max_gap_seconds"])
    else:
        paths = [Path(path) for path in config["validation"]]
        validation_scenes = [xr.open_zarr(path, chunks=None) for path in paths]
        opened.extend(validation_scenes)
    device = _device(device_name)
    model = MembershipNet(config["clusters"], config["hidden_channels"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    dataset = PatchDataset(
        validation_scenes, (config["patch_pings"], config["patch_depth"]),
        channels=tuple(config.get("channels", CHANNELS)),
    )
    try:
        dataset.normalization = Normalization(tuple(mean.tolist()), tuple(std.tolist()))
        if any(index < 0 or index >= len(dataset) for index in patch_indices):
            raise ValueError(f"patch indices must be between 0 and {len(dataset) - 1}")
        for index in patch_indices:
            window = dataset.windows[index]
            scene_index, ping, depth = window.scene_index, window.p, window.d
            scene = dataset.scenes[scene_index]
            if min(window.p_limit - ping, window.d_limit - depth) < 2:
                raise ValueError(f"patch {index} needs at least two pings and two depths to plot")
        output.mkdir(parents=False, exist_ok=False)
        manifest = {
            "checkpoint": str(checkpoint_path.resolve()), "epoch": checkpoint["epoch"],
            "center_mode": config["center_mode"], "device": str(device),
            "rgb_limits_db": [vmin, vmax], "max_scatter": max_scatter,
            "scatter_seed": scatter_seed, "patches": [],
        }
        for index in patch_indices:
            patch = predict_patch(dataset, index, model, device)
            prefix = f"patch_{index:05d}"
            for kind, fig in (
                ("rgb", rgb_figure(patch, vmin, vmax)),
                ("soft", soft_figure(patch)),
            ):
                try:
                    fig.savefig(output / f"{prefix}_{kind}.png", dpi=150)
                finally:
                    fig.clear()
            fig, sampled = class_figure(patch, max_scatter=max_scatter, seed=scatter_seed + index)
            try:
                fig.savefig(output / f"{prefix}_classes.png", dpi=150)
            finally:
                fig.clear()
            manifest["patches"].append({
                "index": index,
                "scene": str(scene.attrs.get("source", config.get("store", ""))),
                "ping_start": patch.ping_start, "depth_start": patch.depth_start,
                "shape": list(patch.valid.shape), "valid_pixels": int(patch.valid.sum()),
                "scatter_points": sampled,
            })
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    finally:
        dataset.close()
        for ds in opened:
            ds.close()
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render selected validation patches from a trained checkpoint.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--patches", type=int, nargs="+", default=[0], help="zero-based validation patch indices")
    parser.add_argument("--validation", type=Path, nargs="+", help="override validation scene paths")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--vmin", type=float, default=-90)
    parser.add_argument("--vmax", type=float, default=-30)
    parser.add_argument("--max-scatter", type=int, default=50_000)
    parser.add_argument("--scatter-seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        inspect_checkpoint(
            args.checkpoint, args.output, args.patches, validation=args.validation,
            device_name=args.device, vmin=args.vmin, vmax=args.vmax,
            max_scatter=args.max_scatter, scatter_seed=args.scatter_seed,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f"Saved inspection figures to {args.output}")


if __name__ == "__main__":
    main()
