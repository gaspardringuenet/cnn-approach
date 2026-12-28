"""MLflow tracking for RFCM training runs."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
from mlflow.entities import Run

DEFAULT_EXPERIMENT = "rfcm-training"
ARTIFACTS = ("config.json", "metrics.jsonl", "checkpoint.pt")


@contextmanager
def start_run(experiment_name: str, run_name: str) -> Generator[Run]:
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        yield run


def log_config(config: dict, tags: dict[str, str]) -> None:
    mlflow.log_params({key: str(value) for key, value in config.items()})
    mlflow.set_tags(tags)


def log_epoch(epoch: int, train_metrics: dict, validation_metrics: dict) -> None:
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


def log_model(model: torch.nn.Module) -> None:
    mlflow.pytorch.log_model(model, name="model", serialization_format="pickle")


def log_artifacts(output: Path) -> None:
    for name in ARTIFACTS:
        mlflow.log_artifact(str(output / name))
