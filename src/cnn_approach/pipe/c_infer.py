"""Overlapping, gap-aware inference and response-region extraction."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import xarray as xr
import zarr
from scipy import ndimage

from ..model import MembershipNet
from ..utils.training.training import device
from ..utils.data import (
    Normalization,
    PatchDataset,
    resolve_channel_indices,
    split_at_time_gaps,
    split_chronologically,
)
from . import FREQUENCIES_HZ


def _blend_window(height: int, width: int) -> np.ndarray:
    rows = np.sin(np.pi * (np.arange(height) + 0.5) / height) ** 2
    columns = np.sin(np.pi * (np.arange(width) + 0.5) / width) ** 2
    return np.maximum(rows[:, None] * columns[None, :], 1e-3).astype(np.float32)


def _make_arrays(
    group, ping_count: int, depth_count: int, clusters: int, chunk_pings: int
):
    chunks = (min(chunk_pings, ping_count), depth_count, clusters)
    membership = group.create_array(
        "membership",
        shape=(ping_count, depth_count, clusters),
        chunks=chunks,
        dtype="f4",
        fill_value=np.nan,
    )
    membership.attrs["_ARRAY_DIMENSIONS"] = ["ping_time", "depth", "class"]
    uncertainty = group.create_array(
        "entropy",
        shape=(ping_count, depth_count),
        chunks=chunks[:2],
        dtype="f4",
        fill_value=np.nan,
    )
    uncertainty.attrs["_ARRAY_DIMENSIONS"] = ["ping_time", "depth"]
    validity = group.create_array(
        "valid",
        shape=(ping_count, depth_count),
        chunks=chunks[:2],
        dtype="bool",
        fill_value=None,
    )
    validity.attrs["_ARRAY_DIMENSIONS"] = ["ping_time", "depth"]
    return membership, uncertainty, validity


def _infer_segment(
    dataset: PatchDataset,
    model: MembershipNet,
    device: torch.device,
    *,
    global_start: int,
    membership_array,
    entropy_array,
    valid_array,
    block_pings: int,
) -> None:
    if not len(dataset):
        return
    depth_count = dataset.scenes[0].sizes["depth"]
    cluster_count = model.layers[-1].out_channels
    patches = dataset.patches
    patch_p, patch_d = dataset.patch_shape
    blend = _blend_window(patch_p, patch_d)
    model.eval()

    for block_start in range(0, dataset.scenes[0].sizes["ping_time"], block_pings):
        block_stop = min(
            block_start + block_pings, dataset.scenes[0].sizes["ping_time"]
        )
        block_height = block_stop - block_start
        accum = np.zeros((block_height, depth_count, cluster_count), dtype=np.float32)
        weight_sum = np.zeros((block_height, depth_count), dtype=np.float32)
        for index, patch in enumerate(patches):
            if patch.p >= block_stop or patch.p + patch_p <= block_start:
                continue
            batch = dataset[index]
            with torch.inference_mode():
                prediction = model(batch["input"].unsqueeze(0).to(device))[0]
            membership = prediction.float().cpu().numpy().transpose(1, 2, 0)
            _, valid = dataset.read(index)
            actual_p = min(patch_p, patch.cell.p_limit - patch.p)
            actual_d = min(patch_d, patch.cell.d_limit - patch.d)
            overlap_start = max(block_start, patch.p)
            overlap_stop = min(block_stop, patch.p + actual_p)
            source_p = slice(overlap_start - patch.p, overlap_stop - patch.p)
            target_p = slice(overlap_start - block_start, overlap_stop - block_start)
            source_d = slice(0, actual_d)
            valid_window = valid[source_p, source_d]
            patch_weight = blend[source_p, source_d] * valid_window
            accum[target_p, patch.d : patch.d + actual_d] += (
                membership[source_p, source_d] * patch_weight[..., None]
            )
            weight_sum[target_p, patch.d : patch.d + actual_d] += patch_weight

        valid = weight_sum > 0
        block_membership = np.full(accum.shape, np.nan, dtype=np.float32)
        block_membership[valid] = accum[valid] / weight_sum[valid, None]
        totals = np.nansum(block_membership, axis=-1)
        valid &= totals > 0
        block_membership[valid] /= totals[valid, None]
        block_membership[~valid] = np.nan
        block_entropy = np.full(valid.shape, np.nan, dtype=np.float32)
        block_entropy[valid] = -np.sum(
            block_membership[valid]
            * np.log(np.maximum(block_membership[valid], 1e-12)),
            axis=-1,
        )
        destination = slice(global_start + block_start, global_start + block_stop)
        membership_array[destination, :, :] = block_membership
        entropy_array[destination, :] = block_entropy
        valid_array[destination, :] = valid


def _extract_regions(
    segments: list[xr.Dataset],
    starts: list[int],
    membership_array,
    valid_array,
    output_csv: Path,
    *,
    source_start_index: int,
    threshold: float,
    minimum_pixels: int,
) -> int:
    structure = np.ones((3, 3), dtype=bool)
    region_count = 0
    with output_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "region_id",
                "segment_index",
                "class",
                "pixel_count",
                "membership_mass",
                "ping_start",
                "ping_stop",
                "depth_start",
                "depth_stop",
                "start_time",
                "stop_time",
                "mean_dsv_70_minus_38_db",
                "std_dsv_70_minus_38_db",
                "mean_dsv_120_minus_38_db",
                "std_dsv_120_minus_38_db",
            ],
        )
        writer.writeheader()
        for segment_index, (segment, global_start) in enumerate(
            zip(segments, starts, strict=True)
        ):
            count, depth_count = segment.sizes["ping_time"], segment.sizes["depth"]
            channel_indices = list(resolve_channel_indices(segment, FREQUENCIES_HZ))
            mask_valid = np.asarray(
                valid_array[global_start : global_start + count, :], dtype=bool
            )
            times = np.asarray(segment.ping_time.values)
            for class_index in range(membership_array.shape[2]):
                memberships = np.asarray(
                    membership_array[
                        global_start : global_start + count, :, class_index
                    ],
                    dtype=np.float32,
                )
                chosen = (memberships >= threshold) & mask_valid
                labels, label_count = ndimage.label(chosen, structure=structure)
                sizes = np.bincount(labels.ravel(), minlength=label_count + 1)
                objects = ndimage.find_objects(labels, max_label=label_count)
                for label in np.flatnonzero(sizes[1:] >= minimum_pixels) + 1:
                    bounds = objects[int(label) - 1]
                    p_slice, d_slice = bounds
                    region = labels[p_slice, d_slice] == label
                    weights = memberships[p_slice, d_slice][region].astype(np.float64)
                    sv = np.asarray(
                        segment.Sv.isel(
                            channel=channel_indices, ping_time=p_slice, depth=d_slice
                        )
                        .transpose("ping_time", "depth", "channel")
                        .values,
                        dtype=np.float32,
                    )
                    dsv = sv[..., 1:] - sv[..., :1]
                    raw_values = dsv[region]
                    finite = np.isfinite(raw_values).all(axis=1)
                    weights, values = (
                        weights[finite],
                        raw_values[finite].astype(np.float64),
                    )
                    if not len(weights):
                        continue
                    weight_total = weights.sum()
                    means = (values * weights[:, None]).sum(axis=0) / weight_total
                    stds = np.sqrt(
                        (weights[:, None] * (values - means) ** 2).sum(axis=0)
                        / weight_total
                    )
                    p0, p1 = p_slice.start, p_slice.stop
                    d0, d1 = d_slice.start, d_slice.stop
                    region_count += 1
                    writer.writerow(
                        {
                            "region_id": region_count,
                            "segment_index": segment_index,
                            "class": class_index,
                            "pixel_count": int(sizes[label]),
                            "membership_mass": float(weight_total),
                            "ping_start": p0 + global_start + source_start_index,
                            "ping_stop": p1 - 1 + global_start + source_start_index,
                            "depth_start": d0,
                            "depth_stop": d1 - 1,
                            "start_time": np.datetime_as_string(times[p0], unit="ns"),
                            "stop_time": np.datetime_as_string(
                                times[p1 - 1], unit="ns"
                            ),
                            "mean_dsv_70_minus_38_db": float(means[0]),
                            "std_dsv_70_minus_38_db": float(stds[0]),
                            "mean_dsv_120_minus_38_db": float(means[1]),
                            "std_dsv_120_minus_38_db": float(stds[1]),
                        }
                    )
    return region_count


def infer_checkpoint(
    checkpoint_path: Path,
    input_store: str | Path,
    output: Path,
    *,
    device_name: str = "auto",
    block_pings: int = 256,
    overlap_fraction: float = 0.5,
    threshold: float = 0.5,
    minimum_region_pixels: int = 100,
    scope: str = "validation",
) -> Path:
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if block_pings < 1:
        raise ValueError("block_pings must be positive")
    if not 0 <= overlap_fraction < 1:
        raise ValueError("overlap_fraction must be in [0, 1)")
    if not 0 < threshold <= 1:
        raise ValueError("membership threshold must be in (0, 1]")
    if minimum_region_pixels < 1:
        raise ValueError("minimum_region_pixels must be positive")
    if scope not in ("validation", "full"):
        raise ValueError("scope must be validation or full")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not checkpoint.get("config", {}).get("store") or "split" not in checkpoint:
        raise ValueError("checkpoint does not contain real-store split metadata")
    config = checkpoint["config"]
    split = checkpoint["split"]
    source_path = Path(input_store)
    source = xr.open_zarr(source_path, chunks=None)
    datasets: list[PatchDataset] = []
    try:
        split_index = (
            int(split["validation_start_index"]) if scope == "validation" else 0
        )
        selected = source.isel(ping_time=slice(split_index, None))
        segments = split_at_time_gaps(selected, float(split["max_gap_seconds"]))
        starts = []
        cursor = 0
        for segment in segments:
            starts.append(cursor)
            cursor += segment.sizes["ping_time"]
        if not cursor:
            raise ValueError("selected survey area has no pings")
        patch_shape = (int(config["patch_pings"]), int(config["patch_depth"]))
        datasets = [
            PatchDataset(
                [segment],
                patch_shape,
                frequencies_hz=tuple(config.get("frequencies_hz", FREQUENCIES_HZ)),
                sampling="overlap",
                overlap_fraction=overlap_fraction,
            )
            for segment in segments
        ]
        stats = checkpoint["normalization"]
        normalization = Normalization(tuple(stats["mean"]), tuple(stats["std"]))
        for dataset in datasets:
            dataset.normalization = normalization
        device = _device(device_name)
        model = MembershipNet(int(config["clusters"]), int(config["hidden_channels"]))
        model.load_state_dict(checkpoint["model_state"])
        model.to(device).eval()

        output.mkdir(parents=False, exist_ok=False)
        store_path = output / (
            "validation.zarr" if scope == "validation" else "full.zarr"
        )
        group = zarr.open_group(store_path, mode="w", zarr_format=2)
        ping_times = np.asarray(selected.ping_time.values)
        depths = np.asarray(selected.depth.values)
        ping_array = group.create_array(
            "ping_time",
            data=ping_times.astype("datetime64[ns]").astype(np.int64),
            chunks=(min(block_pings, cursor),),
            fill_value=None,
        )
        ping_array.attrs["_ARRAY_DIMENSIONS"] = ["ping_time"]
        ping_array.attrs["units"] = "nanoseconds since 1970-01-01 00:00:00"
        ping_array.attrs["calendar"] = "proleptic_gregorian"
        depth_array = group.create_array(
            "depth",
            data=depths,
            chunks=(len(depths),),
            fill_value=None,
        )
        depth_array.attrs["_ARRAY_DIMENSIONS"] = ["depth"]
        depth_array.attrs.update(dict(selected.depth.attrs))
        class_array = group.create_array(
            "class",
            data=np.arange(config["clusters"], dtype=np.int32),
            fill_value=None,
        )
        class_array.attrs["_ARRAY_DIMENSIONS"] = ["class"]
        membership, entropy, validity = _make_arrays(
            group, cursor, len(depths), int(config["clusters"]), block_pings
        )
        group.attrs.update(
            {
                "checkpoint": str(checkpoint_path.resolve()),
                "source_store": str(source_path.resolve()),
                "scope": scope,
                "source_start_index": split_index,
                "validation_start_index": int(split["validation_start_index"]),
                "temporal_gap_threshold_seconds": float(split["max_gap_seconds"]),
                "membership_semantics": "soft scores; not calibrated probabilities",
                "blend": "overlap-weighted mean with separable squared-sine weights",
                "overlap_fraction": overlap_fraction,
            }
        )
        for dataset, start in zip(datasets, starts, strict=True):
            _infer_segment(
                dataset,
                model,
                device,
                global_start=start,
                membership_array=membership,
                entropy_array=entropy,
                valid_array=validity,
                block_pings=block_pings,
            )
        region_count = _extract_regions(
            segments,
            starts,
            membership,
            validity,
            output / "regions.csv",
            source_start_index=split_index,
            threshold=threshold,
            minimum_pixels=minimum_region_pixels,
        )
        manifest = {
            "checkpoint": str(checkpoint_path.resolve()),
            "source_store": str(source_path.resolve()),
            "scope": scope,
            "source_start_index": split_index,
            "validation_start_index": int(split["validation_start_index"]),
            "validation_start_time": split["validation_start_time"],
            "temporal_gap_threshold_seconds": split["max_gap_seconds"],
            "segments": [
                {
                    "index": i,
                    "start": starts[i],
                    "source_start_index": split_index + starts[i],
                    "pings": segment.sizes["ping_time"],
                    "start_time": np.datetime_as_string(
                        segment.ping_time.values[0], unit="ns"
                    ),
                    "stop_time": np.datetime_as_string(
                        segment.ping_time.values[-1], unit="ns"
                    ),
                }
                for i, segment in enumerate(segments)
            ],
            "patch_shape": list(patch_shape),
            "overlap_fraction": overlap_fraction,
            "blend": "separable squared-sine weights",
            "threshold": threshold,
            "connectivity": 8,
            "minimum_region_pixels": minimum_region_pixels,
            "region_count": region_count,
            "mask_policy": "finite selected channels; mask_clean ignored",
        }
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        return store_path
    finally:
        for dataset in datasets:
            dataset.close()
        source.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run gap-aware overlapping survey inference."
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--input-store", type=Path, help="override source store saved in checkpoint"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new directory for Zarr maps and regions.csv",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    parser.add_argument("--block-pings", type=int, default=256)
    parser.add_argument("--overlap-fraction", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--minimum-region-pixels", type=int, default=100)
    parser.add_argument(
        "--scope",
        choices=("validation", "full"),
        default="validation",
        help="predict validation only (default) or the entire survey",
    )
    args = parser.parse_args(argv)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    input_store = args.input_store or checkpoint.get("config", {}).get("store")
    if not input_store:
        parser.error("checkpoint has no real input store; use --input-store")
    try:
        infer_checkpoint(
            args.checkpoint,
            input_store,
            args.output,
            device_name=args.device,
            block_pings=args.block_pings,
            overlap_fraction=args.overlap_fraction,
            threshold=args.threshold,
            minimum_region_pixels=args.minimum_region_pixels,
            scope=args.scope,
        )
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"Saved {args.scope} products to {args.output}")


if __name__ == "__main__":
    main()
