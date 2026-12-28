"""Train RFCM membership models on real or synthetic Zarr data."""

from __future__ import annotations

import json
import math
import random
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.data import DataLoader

from ..model import MembershipNet
from ..rfcm import RFCMLoss
from ..utils.data import PatchDataset, fit_normalization
from ..utils.data.sampler import parent_cell_shape
from ..utils.training import console, tracking, training
from ..utils.training.config import TrainingConfig
from ..utils.training.run import run_epoch


def train(
    config: TrainingConfig,
    *,
    experiment_name: str = tracking.DEFAULT_EXPERIMENT,
    run_name: str | None = None,
) -> Path:
    output = Path(config.output)
    _check_output_available(output)
    name = run_name or output.name
    with tracking.start_run(experiment_name, name) as run:
        return _train(config, run.info.run_id)


def _check_output_available(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"parent directory does not exist: {output.parent}")


def _train(config: TrainingConfig, run_id: str) -> Path:
    train_parts, validation_parts, split_metadata, opened = (
        training.datasets_for_training(config)
    )
    with ExitStack() as stack:
        for ds in opened:
            stack.callback(ds.close)
        device = training.device(config.device)
        _seed_everything(config.seed)
        torch.use_deterministic_algorithms(True)
        train_data, validation_data = _patch_datasets(
            config, train_parts, validation_parts, stack
        )
        normalization = fit_normalization(train_data)
        train_data.normalization = validation_data.normalization = normalization
        model, objective, optimizer = _build_model(config, train_data, device)
        train_loader, validation_loader = _loaders(config, train_data, validation_data)
        output = Path(config.output)
        output.mkdir(parents=False, exist_ok=False)
        metadata = _metadata(config, run_id, device, normalization, split_metadata)
        (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        tracking.log_config(
            asdict(config),
            tags={
                "center_mode": config.center_mode,
                "device": str(device),
                "torch_version": str(torch.__version__),
                "output": str(output),
            },
        )
        print(
            console.startup_block(
                {
                    "output": output,
                    "device": f"{device} (torch {torch.__version__})",
                    "mlflow run": run_id,
                    "patches": f"train {len(train_data)}, "
                    f"validation {len(validation_data)}",
                    "segments": f"train {len(train_parts)}, "
                    f"validation {len(validation_parts)}",
                    "channels": ", ".join(channel_labels(config.frequencies_hz)),
                    "model": f"{config.center_mode} centers, "
                    f"{config.clusters} clusters, {config.hidden_channels} hidden",
                    "patch": f"{config.patch_pings} pings x {config.patch_depth} "
                    f"depths, batch {config.batch_size}",
                }
            )
        )
        print(console.EPOCH_HEADER)
        best_epoch, best_loss = _fit(
            config,
            model,
            objective,
            optimizer,
            train_loader,
            validation_loader,
            device=device,
            output=output,
            metadata=metadata,
        )
        tracking.log_model(model)
        tracking.log_artifacts(output)
        checkpoint = output / "checkpoint.pt"
        print(console.summary_block(best_epoch, best_loss, checkpoint, config.epochs))
        return checkpoint


def _patch_datasets(
    config: TrainingConfig,
    train_parts: list,
    validation_parts: list,
    stack: ExitStack,
) -> tuple[PatchDataset, PatchDataset]:
    patch_shape = (config.patch_pings, config.patch_depth)
    train_data = stack.enter_context(
        closing(
            PatchDataset(
                train_parts,
                frequencies_hz=config.frequencies_hz,
                patch_shape=patch_shape,
                sampling="cells",
                seed=config.seed,
                shift_size_pct=config.shift_size_pct,
                min_samples=config.min_samples,
            )
        )
    )
    validation_data = stack.enter_context(
        closing(
            PatchDataset(
                validation_parts,
                frequencies_hz=config.frequencies_hz,
                patch_shape=patch_shape,
                sampling="fixed",
                seed=config.seed,
                min_samples=config.min_samples,
            )
        )
    )
    return train_data, validation_data


def _build_model(
    config: TrainingConfig, train_data: PatchDataset, device: torch.device
) -> tuple[MembershipNet, RFCMLoss, torch.optim.Optimizer]:
    model = MembershipNet(config.clusters, config.hidden_channels).to(device)
    initial = (
        training.initial_centers(train_data, config.clusters, config.seed)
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
    return model, objective, optimizer


def _loaders(
    config: TrainingConfig, train_data: PatchDataset, validation_data: PatchDataset
) -> tuple[DataLoader, DataLoader]:
    loader_generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=config.num_workers,
        persistent_workers=config.num_workers > 0,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        persistent_workers=config.num_workers > 0,
    )
    return train_loader, validation_loader


def _metadata(
    config: TrainingConfig,
    run_id: str,
    device: torch.device,
    normalization,
    split_metadata: dict,
) -> dict:
    return {
        "config": asdict(config),
        "normalization": asdict(normalization),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "mlflow_run_id": run_id,
        "channels": channel_labels(config.frequencies_hz),
        "split": split_metadata,
        "sampler": {
            "training": "one randomly shifted patch per non-overlapping parent cell, drawn once at dataset creation",
            "validation": "fixed gap-free tiling",
            "parent_cell_shape": list(
                parent_cell_shape(
                    (config.patch_pings, config.patch_depth), config.shift_size_pct
                )
            ),
            "shift_size_pct": config.shift_size_pct,
        },
    }


def channel_labels(frequencies_hz: tuple[float, ...]) -> list[str]:
    reference_khz = frequencies_hz[0] / 1000
    return [f"{f / 1000:g} kHz - {reference_khz:g} kHz" for f in frequencies_hz[1:]]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _fit(
    config: TrainingConfig,
    model: MembershipNet,
    objective: RFCMLoss,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    device: torch.device,
    output: Path,
    metadata: dict,
) -> tuple[int, float]:
    best_epoch, best_loss = 0, math.inf
    with (output / "metrics.jsonl").open("w") as log:
        for epoch in range(1, config.epochs + 1):
            train_metrics = run_epoch(
                model, objective, train_loader, device, optimizer
            )
            validation_metrics = run_epoch(
                model, objective, validation_loader, device, None
            )
            record = {
                "epoch": epoch,
                "train": train_metrics,
                "validation": validation_metrics,
            }
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            tracking.log_epoch(epoch, train_metrics, validation_metrics)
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
            improved = validation_metrics["loss"] < best_loss
            if improved:
                best_epoch, best_loss = epoch, validation_metrics["loss"]
            print(
                console.epoch_row(
                    epoch, train_metrics, validation_metrics, best=improved
                )
            )
    return best_epoch, best_loss


@dataclass(frozen=True)
class RunOptions:
    experiment_name: str = tracking.DEFAULT_EXPERIMENT  # MLflow experiment for the run
    run_name: str | None = None  # MLflow run name (default: output directory name)


def _cli(config: TrainingConfig, run: RunOptions) -> None:
    train(config, experiment_name=run.experiment_name, run_name=run.run_name)


def main(argv: list[str] | None = None) -> None:
    try:
        tyro.cli(
            _cli,
            args=argv,
            prog="train-rfcm",
            description="Train a masked global- or patch-center RFCM model.",
            config=[tyro.conf.OmitArgPrefixes],
        )
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
