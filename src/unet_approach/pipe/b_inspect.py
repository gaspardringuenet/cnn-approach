"""Render checkpoint predictions for selected validation patches."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from ..model import MembershipNet
from ..utils.data import Normalization, PatchDataset, split_at_time_gaps
from ..utils.inspection import class_figure, predict_patch, rgb_figure, soft_figure
from ..utils.training import training
from . import FREQUENCIES_HZ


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
    if (
        mean.shape != (2,)
        or std.shape != (2,)
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std <= 0).any()
    ):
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
        validation_scenes = split_at_time_gaps(
            validation_view, checkpoint["split"]["max_gap_seconds"]
        )
    else:
        paths = [Path(path) for path in config["validation"]]
        validation_scenes = [xr.open_zarr(path, chunks=None) for path in paths]
        opened.extend(validation_scenes)
    device = training.device(device_name)
    model = MembershipNet(config["clusters"], config["hidden_channels"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    dataset = PatchDataset(
        validation_scenes,
        (config["patch_pings"], config["patch_depth"]),
        frequencies_hz=tuple(config.get("frequencies_hz", FREQUENCIES_HZ)),
    )
    try:
        dataset.normalization = Normalization(tuple(mean.tolist()), tuple(std.tolist()))
        if any(index < 0 or index >= len(dataset) for index in patch_indices):
            raise ValueError(f"patch indices must be between 0 and {len(dataset) - 1}")
        for index in patch_indices:
            location = dataset.patches[index]
            scene_index, ping, depth = location.scene_index, location.p, location.d
            scene = dataset.scenes[scene_index]
            if min(location.cell.p_limit - ping, location.cell.d_limit - depth) < 2:
                raise ValueError(
                    f"patch {index} needs at least two pings and two depths to plot"
                )
        output.mkdir(parents=False, exist_ok=False)
        manifest = {
            "checkpoint": str(checkpoint_path.resolve()),
            "epoch": checkpoint["epoch"],
            "center_mode": config["center_mode"],
            "device": str(device),
            "rgb_limits_db": [vmin, vmax],
            "max_scatter": max_scatter,
            "scatter_seed": scatter_seed,
            "patches": [],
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
            fig, sampled = class_figure(
                patch, max_scatter=max_scatter, seed=scatter_seed + index
            )
            try:
                fig.savefig(output / f"{prefix}_classes.png", dpi=150)
            finally:
                fig.clear()
            manifest["patches"].append(
                {
                    "index": index,
                    "scene": str(scene.attrs.get("source", config.get("store", ""))),
                    "ping_start": patch.ping_start,
                    "depth_start": patch.depth_start,
                    "shape": list(patch.valid.shape),
                    "valid_pixels": int(patch.valid.sum()),
                    "scatter_points": sampled,
                }
            )
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
    finally:
        dataset.close()
        for ds in opened:
            ds.close()
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Render selected validation patches from a trained checkpoint."
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, required=True, help="new output directory"
    )
    parser.add_argument(
        "--patches",
        type=int,
        nargs="+",
        default=[0],
        help="zero-based validation patch indices",
    )
    parser.add_argument(
        "--validation", type=Path, nargs="+", help="override validation scene paths"
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    parser.add_argument("--vmin", type=float, default=-90)
    parser.add_argument("--vmax", type=float, default=-30)
    parser.add_argument("--max-scatter", type=int, default=50_000)
    parser.add_argument("--scatter-seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        inspect_checkpoint(
            args.checkpoint,
            args.output,
            args.patches,
            validation=args.validation,
            device_name=args.device,
            vmin=args.vmin,
            vmax=args.vmax,
            max_scatter=args.max_scatter,
            scatter_seed=args.scatter_seed,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f"Saved inspection figures to {args.output}")


if __name__ == "__main__":
    main()
