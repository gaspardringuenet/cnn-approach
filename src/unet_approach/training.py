"""Train RFCM membership models on real or synthetic Zarr data."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from torch.utils.data import DataLoader

from .data import (
    CHANNELS,
    PatchDataset,
    fit_normalization,
    split_at_time_gaps,
    split_chronologically,
    validate_input,
    validate_splits,
)
from .model import MembershipNet
from .rfcm import RFCMLoss


@dataclass(frozen=True)
class TrainingConfig:
    output: str
    store: str | None = None
    train: tuple[str, ...] = ()
    validation: tuple[str, ...] = ()
    channels: tuple[str, ...] = CHANNELS
    train_fraction: float = 0.8
    buffer_hours: float = 24
    max_gap_seconds: float = 300
    center_mode: str = "global"
    clusters: int = 8
    hidden_channels: int = 32
    patch_pings: int = 256
    patch_depth: int = 128
    epochs: int = 20
    batch_size: int = 2
    learning_rate: float = 0.001
    fuzzifier: float = 2.0
    spatial_weight: float = 10.0
    ping_weight: float = 1.0
    depth_weight: float = 1.0
    diagonal_weight: float = 1.0
    shift_size_pct: float = 10.0
    seed: int = 0
    device: str = "auto"

    def __post_init__(self) -> None:
        if not self.output:
            raise ValueError("output directory is required")
        if bool(self.store) == bool(self.train or self.validation):
            raise ValueError("provide either one source store or explicit train and validation stores")
        if not self.store and (not self.train or not self.validation):
            raise ValueError("explicit mode requires both training and validation stores")
        if len(self.channels) != 3 or len(set(self.channels)) != 3:
            raise ValueError("exactly three distinct acoustic channels are required")
        if self.center_mode not in ("global", "patch"):
            raise ValueError("center_mode must be global or patch")
        if min(self.clusters - 1, self.hidden_channels, self.patch_pings,
               self.patch_depth, self.epochs, self.batch_size) < 1:
            raise ValueError("clusters must be at least 2 and other dimensions positive")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.shift_size_pct) or self.shift_size_pct < 0:
            raise ValueError("shift_size_pct must be finite and nonnegative")
        if self.device not in ("auto", "cpu", "mps", "cuda"):
            raise ValueError("device must be auto, cpu, mps or cuda")


def _device(name: str) -> torch.device:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(name)


def _initial_centers(dataset: PatchDataset, clusters: int, seed: int) -> torch.Tensor:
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
        raise ValueError("training data must contain at least as many valid pixels as clusters")
    return torch.from_numpy(centers)


def _run_epoch(
    model: MembershipNet,
    objective: RFCMLoss,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> dict:
    model.train(optimizer is not None)
    distance, spatial, entropy = 0.0, 0.0, 0.0
    pixels, pairs, skipped, empty_centers = 0, 0, 0, 0
    usage = np.zeros(objective.clusters, dtype=np.float64)
    separation = math.inf
    started = time.perf_counter()
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            keep = batch["valid"].flatten(1).any(dim=1)
            skipped += int((~keep).sum().item())
            if not keep.any():
                continue
            inputs = batch["input"][keep].to(device)
            target = batch["target"][keep].to(device)
            valid = batch["valid"][keep].to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            membership = model(inputs)
            result = objective(membership, target, valid)
            if not torch.isfinite(result.loss):
                raise RuntimeError("RFCM loss became non-finite")
            if optimizer is not None:
                result.loss.backward()
                for parameter in (*model.parameters(), *objective.parameters()):
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise RuntimeError("RFCM gradients became non-finite")
                optimizer.step()
                for parameter in (*model.parameters(), *objective.parameters()):
                    if not torch.isfinite(parameter).all():
                        raise RuntimeError("model or prototype parameters became non-finite")

            distance += float(result.distance_sum.detach().cpu())
            spatial += float(result.spatial_sum.detach().cpu())
            pixels += result.pixels
            pairs += result.pairs
            masked = membership.detach() * valid[:, None]
            usage += masked.sum(dim=(0, 2, 3)).cpu().numpy()
            entropy += float((-(masked * membership.detach().clamp_min(1e-12).log()).sum()).cpu())
            empty_centers += int((result.center_mass.detach() < 1e-8).sum().item())
            centers = result.centers.detach().cpu().numpy()
            distances = np.linalg.norm(centers[:, :, None] - centers[:, None, :], axis=-1)
            diagonal = np.arange(objective.clusters)
            distances[:, diagonal, diagonal] = np.inf
            separation = min(separation, float(distances.min()))
    if not pixels:
        raise ValueError("split contains no valid patches")
    seconds = time.perf_counter() - started
    distance_mean = distance / pixels
    spatial_mean = spatial / pairs if pairs else 0.0
    metrics = {
        "loss": distance_mean + objective.spatial_weight * spatial_mean,
        "distance": distance_mean,
        "spatial": spatial_mean,
        "valid_pixels": pixels,
        "valid_directed_pairs": pairs,
        "skipped_empty_patches": skipped,
        "membership_usage": (usage / pixels).tolist(),
        "mean_entropy": entropy / pixels,
        "near_empty_centers": empty_centers,
        "min_center_separation_db": separation,
        "seconds": seconds,
        "valid_pixels_per_second": pixels / seconds,
    }
    if device.type == "mps":
        metrics["mps_allocated_bytes"] = torch.mps.current_allocated_memory()
    return metrics


def _datasets_for_training(config: TrainingConfig):
    source: xr.Dataset | None = None
    opened: list[xr.Dataset] = []
    split_metadata: dict
    try:
        if config.store:
            source = xr.open_zarr(config.store, chunks=None)
            validate_input(source, config.channels)
            train_view, validation_view, split_metadata = split_chronologically(
                source, train_fraction=config.train_fraction, buffer_hours=config.buffer_hours
            )
            train_parts = split_at_time_gaps(train_view, config.max_gap_seconds)
            validation_parts = split_at_time_gaps(validation_view, config.max_gap_seconds)
            split_metadata.update({
                "max_gap_seconds": config.max_gap_seconds,
                "train_segments": len(train_parts),
                "validation_segments": len(validation_parts),
                "mask_policy": "finite selected Sv channels; mask_clean ignored",
            })
            opened.extend([source, *train_parts, *validation_parts])
        else:
            paths = [Path(p) for p in (*config.train, *config.validation)]
            for path in paths:
                opened.append(xr.open_zarr(path, chunks=None))
            train_ds = opened[:len(config.train)]
            validation_ds = opened[len(config.train):]
            validate_splits(train_ds, validation_ds, channels=config.channels)
            train_parts = [part for ds in train_ds for part in split_at_time_gaps(ds, config.max_gap_seconds)]
            validation_parts = [part for ds in validation_ds for part in split_at_time_gaps(ds, config.max_gap_seconds)]
            split_metadata = {
                "mode": "explicit_stores", "train_stores": list(config.train),
                "validation_stores": list(config.validation),
                "max_gap_seconds": config.max_gap_seconds,
                "train_segments": len(train_parts), "validation_segments": len(validation_parts),
            }
        return train_parts, validation_parts, split_metadata, opened
    except Exception:
        for ds in opened:
            ds.close()
        raise


def train(config: TrainingConfig) -> Path:
    train_parts, validation_parts, split_metadata, opened = _datasets_for_training(config)
    try:
        device = _device(config.device)
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        torch.use_deterministic_algorithms(True)
        patch_shape = (config.patch_pings, config.patch_depth)
        train_data = PatchDataset(
            train_parts, channels=config.channels, patch_shape=patch_shape,
            sampling="cells", seed=config.seed, shift_size_pct=config.shift_size_pct,
        )
        validation_data = PatchDataset(
            validation_parts, channels=config.channels, patch_shape=patch_shape,
            sampling="fixed", seed=config.seed,
        )
        try:
            normalization = fit_normalization(train_data)
            train_data.normalization = validation_data.normalization = normalization
            model = MembershipNet(config.clusters, config.hidden_channels).to(device)
            initial = _initial_centers(train_data, config.clusters, config.seed) if config.center_mode == "global" else None
            objective = RFCMLoss(
                config.clusters, config.center_mode, config.fuzzifier,
                config.spatial_weight,
                (config.ping_weight, config.depth_weight, config.diagonal_weight),
                initial,
            ).to(device)
            optimizer = torch.optim.Adam([*model.parameters(), *objective.parameters()], lr=config.learning_rate)
            loader_generator = torch.Generator().manual_seed(config.seed)
            train_loader = DataLoader(
                train_data, batch_size=config.batch_size, shuffle=True, generator=loader_generator,
            )
            validation_loader = DataLoader(validation_data, batch_size=config.batch_size, shuffle=False)
            output = Path(config.output)
            output.mkdir(parents=False, exist_ok=False)
            metadata = {
                "config": asdict(config), "normalization": asdict(normalization),
                "device": str(device), "torch_version": str(torch.__version__),
                "channels": ["70 kHz - 38 kHz", "120 kHz - 38 kHz"],
                "split": split_metadata,
                "sampler": {
                    "training": "one randomly shifted patch per non-overlapping parent cell, refreshed each epoch",
                    "validation": "fixed gap-free tiling",
                    "parent_cell_shape": [
                        config.patch_pings + math.ceil(config.patch_pings * config.shift_size_pct / 100),
                        config.patch_depth + math.ceil(config.patch_depth * config.shift_size_pct / 100),
                    ],
                    "shift_size_pct": config.shift_size_pct,
                },
            }
            (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
            with (output / "metrics.jsonl").open("w") as log:
                for epoch in range(config.epochs):
                    train_data.set_epoch(epoch)
                    train_metrics = _run_epoch(model, objective, train_loader, device, optimizer)
                    validation_metrics = _run_epoch(model, objective, validation_loader, device, None)
                    record = {"epoch": epoch + 1, "train": train_metrics, "validation": validation_metrics}
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                    torch.save({
                        **metadata, "epoch": epoch + 1,
                        "model_state": model.state_dict(),
                        "objective_state": objective.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                    }, output / "checkpoint.pt")
                    print(
                        f"epoch {epoch + 1}: train={train_metrics['loss']:.5g} "
                        f"validation={validation_metrics['loss']:.5g}"
                    )
            return output / "checkpoint.pt"
        finally:
            train_data.close()
            validation_data.close()
    finally:
        for ds in opened:
            ds.close()


def _parse_args(argv: list[str] | None = None) -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Train a masked global- or patch-center RFCM model.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-store", help="source store used for chronological train/validation split")
    source.add_argument("--train", nargs="+", help="explicit training Zarr stores")
    parser.add_argument("--validation", nargs="+", default=(), help="explicit validation stores (required with --train)")
    parser.add_argument("--output", required=True, help="new output directory")
    parser.add_argument("--channels", nargs=3, default=CHANNELS, help="reference, 70 kHz, and 120 kHz channel names")
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--buffer-hours", type=float, default=24)
    parser.add_argument("--max-gap-seconds", type=float, default=300)
    parser.add_argument("--center-mode", choices=("global", "patch"), default="global")
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--patch-pings", type=int, default=256)
    parser.add_argument("--patch-depth", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--fuzzifier", type=float, default=2)
    parser.add_argument("--spatial-weight", type=float, default=10)
    parser.add_argument("--ping-weight", type=float, default=1)
    parser.add_argument("--depth-weight", type=float, default=1)
    parser.add_argument("--diagonal-weight", type=float, default=1)
    parser.add_argument("--shift-size-pct", type=float, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = vars(parser.parse_args(argv))
    args["channels"] = tuple(args["channels"])
    args["train"] = tuple(args["train"] or ())
    args["validation"] = tuple(args["validation"] or ())
    if args["input_store"]:
        args["store"] = args.pop("input_store")
    else:
        args["store"] = None
        if not args["validation"]:
            parser.error("--validation is required with --train")
    try:
        return TrainingConfig(**args)
    except ValueError as exc:
        parser.error(str(exc))


def main(argv: list[str] | None = None) -> None:
    try:
        train(_parse_args(argv))
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
