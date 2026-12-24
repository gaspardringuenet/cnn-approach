"""Train the membership network on independent Zarr scenes."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..model import MembershipNet
from ..rfcm import RFCMLoss
from .data import PatchDataset, fit_normalization, validate_splits


@dataclass(frozen=True)
class TrainingConfig:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    output: str
    center_mode: Literal["global", "patch"] = "global"
    clusters: int = 4
    hidden_channels: int = 16
    patch_pings: int = 256
    patch_depth: int = 128
    epochs: int = 5
    batch_size: int = 2
    learning_rate: float = 0.001
    fuzzifier: float = 2.0
    spatial_weight: float = 1.0
    ping_weight: float = 1.0
    depth_weight: float = 1.0
    diagonal_weight: float = 1.0
    seed: int = 0
    device: str = "auto"

    def __post_init__(self) -> None:
        if not self.train or not self.validation:
            raise ValueError("training and validation scenes are required")
        if self.center_mode not in ("global", "patch"):
            raise ValueError("center_mode must be global or patch")
        if (
            min(
                self.clusters - 1,
                self.hidden_channels,
                self.patch_pings,
                self.patch_depth,
                self.epochs,
                self.batch_size,
            )
            < 1
        ):
            raise ValueError(
                "clusters must be at least 2 and other dimensions positive"
            )
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be finite and positive")
        if self.device not in ("auto", "cpu", "mps", "cuda"):
            raise ValueError("device must be auto, cpu, mps or cuda")


def _device(name: str) -> torch.device:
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


def _initial_centers(dataset: PatchDataset, clusters: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    centers = np.empty((0, 2), dtype=np.float32)
    keys = np.empty(0, dtype=np.float64)
    for index in range(len(dataset)):
        raw, valid = dataset.read(index)
        values = raw[:, valid].T
        if not len(values):
            continue
        candidates = np.concatenate((centers, values))
        candidate_keys = np.concatenate((keys, rng.random(len(values))))
        take = min(clusters, len(candidates))
        selected = np.argpartition(candidate_keys, take - 1)[:take]
        centers, keys = candidates[selected], candidate_keys[selected]
    if len(centers) < clusters:
        raise ValueError(
            "training data must contain at least as many valid pixels as clusters"
        )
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
    start = time.perf_counter()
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
                    if (
                        parameter.grad is not None
                        and not torch.isfinite(parameter.grad).all()
                    ):
                        raise RuntimeError("RFCM gradients became non-finite")
                optimizer.step()
                for parameter in (*model.parameters(), *objective.parameters()):
                    if not torch.isfinite(parameter).all():
                        raise RuntimeError(
                            "model or prototype parameters became non-finite"
                        )

            distance += float(result.distance_sum.detach().cpu())
            spatial += float(result.spatial_sum.detach().cpu())
            pixels += result.pixels
            pairs += result.pairs
            masked = membership.detach() * valid[:, None]
            usage += masked.sum(dim=(0, 2, 3)).cpu().numpy()
            entropy += float(
                (-(masked * membership.detach().clamp_min(1e-12).log()).sum()).cpu()
            )
            empty_centers += int((result.center_mass.detach() < 1e-8).sum().item())
            centers = result.centers.detach().cpu().numpy()
            diff = centers[:, :, None, :] - centers[:, None, :, :]
            distances = np.linalg.norm(diff, axis=-1)
            diagonal = np.arange(objective.clusters)
            distances[:, diagonal, diagonal] = np.inf
            separation = min(separation, float(distances.min()))
    if not pixels:
        raise ValueError("split contains no valid patches")
    seconds = time.perf_counter() - start
    distance_mean = distance / pixels
    spatial_mean = spatial / pairs if pairs else 0.0
    result = {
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
        result["mps_allocated_bytes"] = torch.mps.current_allocated_memory()
    return result


def train(config: TrainingConfig) -> Path:
    train_paths = [Path(path) for path in config.train]
    val_paths = [Path(path) for path in config.validation]
    validate_splits(train_paths, val_paths)
    device = _device(config.device)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    train_data = PatchDataset(train_paths, (config.patch_pings, config.patch_depth))
    try:
        val_data = PatchDataset(val_paths, (config.patch_pings, config.patch_depth))
        try:
            norm = fit_normalization(train_data)
            train_data.normalization = val_data.normalization = norm
            model = MembershipNet(config.clusters, config.hidden_channels).to(device)
            initial = (
                _initial_centers(train_data, config.clusters, config.seed)
                if config.center_mode == "global"
                else None
            )
            objective = RFCMLoss(
                config.clusters,
                config.center_mode,
                config.fuzzifier,
                config.spatial_weight,
                (config.ping_weight, config.depth_weight, config.diagonal_weight),
                initial,
            ).to(device)
            optimizer = torch.optim.Adam(
                [*model.parameters(), *objective.parameters()], lr=config.learning_rate
            )
            generator = torch.Generator().manual_seed(config.seed)
            train_loader = DataLoader(
                train_data,
                batch_size=config.batch_size,
                shuffle=True,
                generator=generator,
            )
            val_loader = DataLoader(
                val_data, batch_size=config.batch_size, shuffle=False
            )
            output = Path(config.output)
            output.mkdir(parents=False, exist_ok=False)
            metadata = {
                "config": asdict(config),
                "normalization": asdict(norm),
                "device": str(device),
                "torch_version": str(torch.__version__),
                "channels": ["70 kHz - 38 kHz", "120 kHz - 38 kHz"],
            }
            (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
            with (output / "metrics.jsonl").open("w") as log:
                for epoch in range(1, config.epochs + 1):
                    train_metrics = _run_epoch(
                        model, objective, train_loader, device, optimizer
                    )
                    validation_metrics = _run_epoch(
                        model, objective, val_loader, device, None
                    )
                    record = {
                        "epoch": epoch,
                        "train": train_metrics,
                        "validation": validation_metrics,
                    }
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                    torch.save(
                        {
                            **metadata,
                            "epoch": epoch,
                            "model_state": model.state_dict(),
                            "objective_state": objective.state_dict(),
                            "optimizer_state": optimizer.state_dict(),
                        },
                        output / "checkpoint.pt",
                    )
                    print(
                        f"epoch {epoch}: train={train_metrics['loss']:.5g} validation={validation_metrics['loss']:.5g}"
                    )
            return output / "checkpoint.pt"
        finally:
            val_data.close()
    finally:
        train_data.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train an RFCM membership network on independent Zarr scenes."
    )
    parser.add_argument(
        "--train", nargs="+", required=True, help="training scene stores"
    )
    parser.add_argument(
        "--validation",
        nargs="+",
        required=True,
        help="independent validation scene stores",
    )
    parser.add_argument("--output", required=True, help="new output directory")
    parser.add_argument("--center-mode", choices=("global", "patch"), default="global")
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--hidden-channels", type=int, default=16)
    parser.add_argument("--patch-pings", type=int, default=256)
    parser.add_argument("--patch-depth", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--fuzzifier", type=float, default=2)
    parser.add_argument("--spatial-weight", type=float, default=1)
    parser.add_argument("--ping-weight", type=float, default=1)
    parser.add_argument("--depth-weight", type=float, default=1)
    parser.add_argument("--diagonal-weight", type=float, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    args = vars(parser.parse_args(argv))
    args["train"] = tuple(args["train"])
    args["validation"] = tuple(args["validation"])
    try:
        config = TrainingConfig(**args)
        train(config)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
