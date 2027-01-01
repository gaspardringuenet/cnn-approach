"""Train RFCM membership models on real or synthetic Zarr data."""

import copy
import json
import logging
import math
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import numpy as np
import torch
import tyro
import xarray as xr
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ..model import MembershipNet
from ..rfcm import RFCMLoss
from ..utils.data import PatchDataset, fit_normalization, validate_input
from ..utils.data.sampler import parent_cell_shape
from ..utils.data.split import split_at_time_gaps
from ..utils.training import training
from ..utils.training.config import TrainingConfig
from ..utils.training.run import run_epoch

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def train(
    config: TrainingConfig,
    *,
    experiment_name: str,
    run_name: str | None = None,
) -> None:

    output = Path(config.output)
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"parent directory does not exist: {output.parent}")

    # Seed random generators.
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch_randgen = torch.Generator().manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)

    device = training.device(config.device)
    logger.info(f"Training on device: {device}")

    # Track all opened datasets for reliable cleanup.
    opened: list[xr.Dataset] = []
    output_created = False

    try:
        # -------------------------- Build Dataset -------------------------- #
        logger.info("Opening & validating Zarr store")
        source = xr.open_zarr(config.store, chunks=None)
        opened.append(source)

        validate_input(
            source,
            frequencies_hz=config.frequencies_hz,
        )

        segments = split_at_time_gaps(
            source,
            config.max_gap_seconds,
        )
        opened.extend(segments)

        time_split_metadata = {
            "max_gap_seconds": config.max_gap_seconds,
            "segments": len(segments),
            "mask_policy": ("finite selected Sv channels; mask_clean ignored"),
        }

        logger.info("Building PatchDataset object")
        patch_shape = (
            config.patch_pings,
            config.patch_depth,
        )

        dataset: Dataset = PatchDataset(
            segments,
            frequencies_hz=config.frequencies_hz,
            patch_shape=patch_shape,
            sampling="cells",
            seed=config.seed,
            shift_size_pct=config.shift_size_pct,
            min_samples=config.min_samples,
        )

        logger.info("Splitting training & validation data")
        train_dataset, valid_dataset = torch.utils.data.random_split(
            dataset,
            lengths=[
                config.train_fraction,
                1 - config.train_fraction,
            ],
            generator=torch_randgen,
        )

        assert isinstance(train_dataset, PatchDataset)
        assert isinstance(valid_dataset, PatchDataset)

        logger.info("Fitting normalization")
        dataset.normalization = fit_normalization(train_dataset)

        # ------------------------ Build DataLoaders ------------------------ #
        logger.info("Building DataLoaders")

        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            generator=torch_randgen,
            num_workers=config.num_workers,
            persistent_workers=config.num_workers > 0,
        )

        valid_loader = DataLoader(
            valid_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            persistent_workers=config.num_workers > 0,
        )

        # -------------------- Build model, loss, optimizer ----------------- #
        logger.info("Building model, loss & optimizer")

        model = MembershipNet(
            config.clusters,
            config.hidden_channels,
        ).to(device)

        initial = (
            training.initial_centers(
                train_dataset,
                config.clusters,
                config.seed,
            )
            if config.center_mode == "global"
            else None
        )

        objective = RFCMLoss(
            config.clusters,
            config.center_mode,
            config.fuzzifier,
            config.spatial_weight,
            (
                config.ping_weight,
                config.depth_weight,
                config.diagonal_weight,
            ),
            initial,
        ).to(device)

        optimizer: Optimizer = torch.optim.Adam(
            [
                *model.parameters(),
                *objective.parameters(),
            ],
            lr=config.learning_rate,
        )

        # Create output only after successful dataset/model initialization.
        output.mkdir(parents=False, exist_ok=False)
        output_created = True

        # Persist configuration.
        with (output / "config.json").open("w") as file:
            json.dump(
                asdict(config),
                file,
                indent=2,
            )

        # ---------------------------- MLflow ------------------------------- #
        name = run_name or output.name
        logger.info(f"Initializing MLflow run {name} for experiment {experiment_name}")

        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name=run_name) as run:
            metadata = build_metadata(
                config,
                run.info.run_id,
                device,
                dataset.normalization,
                time_split_metadata,
            )

            logger.info("Logging config to MLflow")

            mlflow.log_params(
                {key: str(value) for key, value in asdict(config).items()}
            )

            mlflow.set_tags(
                {
                    "center_mode": config.center_mode,
                    "device": str(device),
                    "torch_version": str(torch.__version__),
                    "output": str(output),
                }
            )

            # -------------------------- Training loop ---------------------- #
            logger.info("Starting training loop")

            best_model = copy.deepcopy(model)
            best_epoch = 0
            best_loss = math.inf

            best_objective_state = copy.deepcopy(objective.state_dict())

            best_optimizer_state = copy.deepcopy(optimizer.state_dict())

            with (output / "metrics.jsonl").open("w") as log:
                for epoch in tqdm(range(1, config.epochs + 1)):
                    train_metrics = run_epoch(
                        model,
                        objective,
                        train_loader,
                        device,
                        optimizer,
                    )

                    validation_metrics = run_epoch(
                        model,
                        objective,
                        valid_loader,
                        device,
                        None,
                    )

                    validation_loss = float(validation_metrics["loss"])

                    if not math.isfinite(validation_loss):
                        raise RuntimeError(
                            "Non-finite validation loss at "
                            f"epoch {epoch}: {validation_loss}"
                        )

                    log_epoch(
                        epoch,
                        train_metrics,
                        validation_metrics,
                    )

                    record = {
                        "epoch": epoch,
                        "train": train_metrics,
                        "validation": validation_metrics,
                    }

                    log.write(
                        json.dumps(
                            record,
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    log.flush()

                    # Update best model before checkpointing.
                    improved = validation_loss < best_loss

                    if improved:
                        best_epoch = epoch
                        best_loss = validation_loss

                        best_model = copy.deepcopy(model)
                        best_objective_state = copy.deepcopy(objective.state_dict())
                        best_optimizer_state = copy.deepcopy(optimizer.state_dict())

                    # Latest checkpoint.
                    checkpoint = {
                        **metadata,
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        "objective_state": objective.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "best_epoch": best_epoch,
                        "best_loss": best_loss,
                    }

                    torch.save(
                        checkpoint,
                        output / "checkpoint.pt",
                    )

                    # Best checkpoint.
                    if improved:
                        torch.save(
                            {
                                **metadata,
                                "epoch": best_epoch,
                                "model_state": best_model.state_dict(),
                                "objective_state": best_objective_state,
                                "optimizer_state": best_optimizer_state,
                                "best_epoch": best_epoch,
                                "best_loss": best_loss,
                            },
                            output / "best_checkpoint.pt",
                        )

                    logger.info(
                        f"Epoch {epoch} |"
                        f" Train loss {train_metrics['loss']:.3f} |"
                        f" Validation loss {validation_loss:.3f} |"
                        f" Train second "
                        f"{train_metrics['seconds']:>9.1f}"
                        + (" ← Current best!" if improved else "")
                    )

            # ------------------------ Final artifacts ---------------------- #
            for artifact in (
                "config.json",
                "metrics.jsonl",
                "checkpoint.pt",
                "best_checkpoint.pt",
            ):
                mlflow.log_artifact(str(output / artifact))

            logger.info(
                f"Best validation epoch: {best_epoch} "
                f"(loss {best_loss:.5g})\n"
                f"Latest checkpoint: {output / 'checkpoint.pt'} "
                f"(epoch {config.epochs})\n"
                f"Best checkpoint: {output / 'best_checkpoint.pt'}"
            )

            logger.info("Logging models")

            mlflow.pytorch.log_model(
                model,
                name="model",
                serialization_format="pickle",
            )

            mlflow.pytorch.log_model(
                best_model,
                name="best",
                serialization_format="pickle",
            )

    except Exception:
        # Remove incomplete output directories after failed runs.
        if output_created:
            shutil.rmtree(output, ignore_errors=True)
        raise

    finally:
        # Close all opened datasets, including the original source.
        for ds in reversed(opened):
            try:
                ds.close()
            except Exception:
                logger.exception("Failed to close an xarray dataset")


def channel_labels(
    frequencies_hz: tuple[float, ...],
) -> list[str]:
    reference_khz = frequencies_hz[0] / 1000
    return [f"{f / 1000:g} kHz - {reference_khz:g} kHz" for f in frequencies_hz[1:]]


def build_metadata(
    config: TrainingConfig,
    run_id: str,
    device: torch.device,
    normalization,
    time_split_metadata: dict,
) -> dict:
    return {
        "config": asdict(config),
        "normalization": asdict(normalization),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "mlflow_run_id": run_id,
        "channels": channel_labels(config.frequencies_hz),
        "time_split": time_split_metadata,
        "sampler": {
            "training": (
                "one randomly shifted patch per non-overlapping "
                "parent cell, drawn once at dataset creation"
            ),
            "validation": (
                "one randomly shifted patch per non-overlapping "
                "parent cell, drawn once at dataset creation"
            ),
            "parent_cell_shape": list(
                parent_cell_shape(
                    (
                        config.patch_pings,
                        config.patch_depth,
                    ),
                    config.shift_size_pct,
                )
            ),
            "shift_size_pct": config.shift_size_pct,
        },
    }


def log_epoch(
    epoch: int,
    train_metrics: dict,
    validation_metrics: dict,
) -> None:
    values: dict[str, float] = {}

    for split, metrics in (
        ("train", train_metrics),
        ("validation", validation_metrics),
    ):
        for key, value in metrics.items():
            if key == "membership_usage":
                for cluster, usage in enumerate(value):
                    values[f"{split}/membership_usage_{cluster}"] = float(usage)
            else:
                values[f"{split}/{key}"] = float(value)

    mlflow.log_metrics(values, step=epoch)


@dataclass(frozen=True)
class RunOptions:
    experiment_name: str = "rfcm-training"
    run_name: str | None = None


def _cli(
    config: TrainingConfig,
    run: RunOptions,
) -> None:
    train(
        config,
        experiment_name=run.experiment_name,
        run_name=run.run_name,
    )


def main(argv: list[str] | None = None) -> None:
    try:
        tyro.cli(
            _cli,
            args=argv,
            prog="train-rfcm",
            description=("Train a masked global- or patch-center RFCM model."),
            config=[tyro.conf.OmitArgPrefixes],
        )
    except (
        ValueError,
        FileExistsError,
        FileNotFoundError,
    ) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
