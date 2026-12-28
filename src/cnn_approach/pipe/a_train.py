"""Train RFCM membership models on real or synthetic Zarr data."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..model import MembershipNet
from ..rfcm import RFCMLoss
from ..utils.data import PatchDataset, fit_normalization
from ..utils.training import tracking, training
from ..utils.training.config import TrainingConfig
from ..utils.training.run import run_epoch
from . import FREQUENCIES_HZ


def train(
    config: TrainingConfig,
    *,
    experiment_name: str = tracking.DEFAULT_EXPERIMENT,
    run_name: str | None = None,
) -> Path:
    name = run_name or Path(config.output).name
    with tracking.start_run(experiment_name, name) as run:
        return _train(config, run.info.run_id)


def _train(config: TrainingConfig, run_id: str) -> Path:
    train_parts, validation_parts, split_metadata, opened = (
        training.datasets_for_training(config)
    )
    try:
        device = training.device(config.device)
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        torch.use_deterministic_algorithms(True)
        patch_shape = (config.patch_pings, config.patch_depth)
        train_data = PatchDataset(
            train_parts,
            frequencies_hz=config.frequencies_hz,
            patch_shape=patch_shape,
            sampling="cells",
            seed=config.seed,
            shift_size_pct=config.shift_size_pct,
            min_samples=config.min_samples,
        )
        validation_data = PatchDataset(
            validation_parts,
            frequencies_hz=config.frequencies_hz,
            patch_shape=patch_shape,
            sampling="fixed",
            seed=config.seed,
            min_samples=config.min_samples,
        )
        try:
            normalization = fit_normalization(train_data)
            train_data.normalization = validation_data.normalization = normalization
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
            output = Path(config.output)
            output.mkdir(parents=False, exist_ok=False)
            metadata = {
                "config": asdict(config),
                "normalization": asdict(normalization),
                "device": str(device),
                "torch_version": str(torch.__version__),
                "mlflow_run_id": run_id,
                "channels": ["70 kHz - 38 kHz", "120 kHz - 38 kHz"],
                "split": split_metadata,
                "sampler": {
                    "training": "one randomly shifted patch per non-overlapping parent cell, drawn once at dataset creation",
                    "validation": "fixed gap-free tiling",
                    "parent_cell_shape": [
                        config.patch_pings
                        + math.ceil(config.patch_pings * config.shift_size_pct / 100),
                        config.patch_depth
                        + math.ceil(config.patch_depth * config.shift_size_pct / 100),
                    ],
                    "shift_size_pct": config.shift_size_pct,
                },
            }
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
            with (output / "metrics.jsonl").open("w") as log:
                for epoch in range(config.epochs):
                    train_metrics = run_epoch(
                        model, objective, train_loader, device, optimizer
                    )
                    validation_metrics = run_epoch(
                        model, objective, validation_loader, device, None
                    )
                    record = {
                        "epoch": epoch + 1,
                        "train": train_metrics,
                        "validation": validation_metrics,
                    }
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                    tracking.log_epoch(epoch + 1, train_metrics, validation_metrics)
                    torch.save(
                        {
                            **metadata,
                            "epoch": epoch + 1,
                            "model_state": model.state_dict(),
                            "objective_state": objective.state_dict(),
                            "optimizer_state": optimizer.state_dict(),
                        },
                        output / "checkpoint.pt",
                    )
                    print(
                        f"epoch {epoch + 1}: train={train_metrics['loss']:.5g} "
                        f"validation={validation_metrics['loss']:.5g}"
                    )
            tracking.log_model(model)
            tracking.log_artifacts(output)
            return output / "checkpoint.pt"
        finally:
            train_data.close()
            validation_data.close()
    finally:
        for ds in opened:
            ds.close()


def _parse_args(
    argv: list[str] | None = None,
) -> tuple[TrainingConfig, str, str | None]:
    parser = argparse.ArgumentParser(
        description="Train a masked global- or patch-center RFCM model."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input-store",
        help="source store used for chronological train/validation split",
    )
    source.add_argument("--train", nargs="+", help="explicit training Zarr stores")
    parser.add_argument(
        "--validation",
        nargs="+",
        default=(),
        help="explicit validation stores (required with --train)",
    )
    parser.add_argument("--output", required=True, help="new output directory")
    parser.add_argument(
        "--frequencies-hz",
        nargs=3,
        type=float,
        default=FREQUENCIES_HZ,
        help="reference, second and third nominal frequencies in Hz",
    )
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--buffer-hours", type=float, default=24)
    parser.add_argument("--max-gap-seconds", type=float, default=300)
    parser.add_argument("--center-mode", choices=("global", "patch"), default="global")
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--patch-pings", type=int, default=256)
    parser.add_argument("--patch-depth", type=int, default=128)
    parser.add_argument(
        "--min-samples",
        type=int,
        default=1,
        help="drop patches with fewer valid pixels than this",
    )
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
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes for patch loading (0 loads in-process)",
    )
    parser.add_argument(
        "--experiment-name",
        default=tracking.DEFAULT_EXPERIMENT,
        help="MLflow experiment that receives the run",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="MLflow run name (default: output directory name)",
    )
    args = vars(parser.parse_args(argv))
    experiment_name = args.pop("experiment_name")
    run_name = args.pop("run_name")
    args["frequencies_hz"] = tuple(args["frequencies_hz"])
    args["train"] = tuple(args["train"] or ())
    args["validation"] = tuple(args["validation"] or ())
    args["store"] = args.pop("input_store")
    if not args["store"] and not args["validation"]:
        parser.error("--validation is required with --train")
    try:
        return TrainingConfig(**args), experiment_name, run_name
    except ValueError as exc:
        parser.error(str(exc))


def main(argv: list[str] | None = None) -> None:
    try:
        config, experiment_name, run_name = _parse_args(argv)
        train(config, experiment_name=experiment_name, run_name=run_name)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
