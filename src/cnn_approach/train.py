"""Train an RFCM membership model on a Zarr store and track it with MLflow."""

import copy
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

import mlflow
import numpy as np
import torch
import tyro
import xarray as xr
from mlflow.entities import Experiment
from mlflow.pytorch import log_model
from torch.utils.data import DataLoader, Subset, random_split

from .data import FREQUENCIES_HZ, Item, PatchDataset, split_at_time_gaps
from .model import (
    REPO_ROOT,
    BaseMembershipNet,
    MembershipNet,
    UNetMembershipNet,
    resolve_device,
    tracking_uri,
)
from .rfcm import RFCMLoss, RFCMResult


@dataclass
class DataConfig:
    # source Zarr store
    store: str
    # nominal Hz: reference, 2nd, 3rd
    frequencies_hz: tuple[float, float, float] = FREQUENCIES_HZ
    # share of patches used for training; the rest is for validation
    train_fraction: float = 0.8
    # ping-time gap that splits the store into independent segments
    max_gap_seconds: float = 300
    # patch length along pings
    patch_pings: int = 256
    # patch length along depth samples
    patch_depth: int = 128
    # drop patches with fewer valid pixels than this
    min_samples: int = 1
    # random patch offset within its cell, % of patch size
    shift_size_pct: float = 10.0


@dataclass
class ModelConfig:
    # number of membership classes K (at least 2)
    clusters: int = 8
    # width of the hidden CNN layers, or of the first UNet level
    hidden_channels: int = 32
    # cnn sees 5x5 pixels; unet sees a much wider context
    architecture: Literal["cnn", "unet"] = "cnn"
    # number of UNet poolings (ignored by the cnn)
    levels: int = 3
    # also give the reference-channel Sv to the network (the loss only uses dSv)
    reference_input: bool = False


@dataclass
class LossConfig:
    # one shared set of centers, or one per patch
    center_mode: Literal["global", "patch"] = "global"
    # fuzzy exponent m (> 1); higher gives softer memberships
    fuzzifier: float = 2.0
    # weight of the cross-cluster neighbour penalty
    spatial_weight: float = 10.0
    # neighbour penalty weight along pings
    ping_weight: float = 1.0
    # neighbour penalty weight along depth
    depth_weight: float = 1.0
    # neighbour penalty weight for diagonal neighbours
    diagonal_weight: float = 1.0


@dataclass
class RunConfig:
    experiment_name: str = "rfcm-training"
    run_name: str | None = None
    epochs: int = 20
    # patches per optimizer step
    batch_size: int = 2
    # Adam learning rate
    learning_rate: float = 0.001
    seed: int = 0
    # compute device
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    # DataLoader workers for patch loading (0 = in-process)
    num_workers: int = 0


@dataclass
class Config:
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    run: RunConfig = field(default_factory=RunConfig)


def training_statistics(
    patches: Subset[Item] | Sequence[Item], clusters: int, seed: int
) -> tuple[tuple[float, float], tuple[float, float], torch.Tensor]:
    """dSv mean, std and ``clusters`` random pixels over the training patches."""
    rng: np.random.Generator = np.random.default_rng(seed)
    count: int = 0
    total: np.ndarray = np.zeros(2)
    total_sq: np.ndarray = np.zeros(2)
    centers: np.ndarray = np.empty((0, 2), dtype=np.float32)
    keys: np.ndarray = np.empty(0)
    for index in range(len(patches)):
        item: Item = patches[index]
        values: np.ndarray = item["target"][:, item["valid"]].numpy().T
        count += len(values)
        total += values.sum(axis=0, dtype=np.float64)
        total_sq += (values.astype(np.float64) ** 2).sum(axis=0)
        # Keeping the smallest random keys gives a uniform sample of all pixels.
        centers = np.concatenate((centers, values))
        keys = np.concatenate((keys, rng.random(len(values))))
        chosen: np.ndarray = np.argsort(keys)[:clusters]
        centers, keys = centers[chosen], keys[chosen]
    if len(centers) < clusters:
        raise ValueError("fewer valid training pixels than clusters")
    mean: np.ndarray = total / count
    std: np.ndarray = np.sqrt(np.maximum(total_sq / count - mean**2, 0))
    if not np.all(std > 1e-6):
        raise ValueError("each training dSv channel must vary")
    return (
        (float(mean[0]), float(mean[1])),
        (float(std[0]), float(std[1])),
        torch.from_numpy(centers),
    )


def reference_statistics(
    patches: Subset[Item] | Sequence[Item],
) -> tuple[float, float]:
    """Reference Sv mean and std over the valid pixels of the training patches."""
    count: int = 0
    total: float = 0.0
    total_sq: float = 0.0
    for index in range(len(patches)):
        item: Item = patches[index]
        values: np.ndarray = item["reference"][0][item["valid"]].numpy()
        values = values.astype(np.float64)
        count += len(values)
        total += float(values.sum())
        total_sq += float((values**2).sum())
    mean: float = total / count
    std: float = math.sqrt(max(total_sq / count - mean**2, 0))
    if not std > 1e-6:
        raise ValueError("the training reference Sv must vary")
    return mean, std


def build_model(
    config: ModelConfig,
    channels: tuple[str, ...],
    mean: tuple[float, float],
    std: tuple[float, float],
    reference: tuple[float, float],
) -> MembershipNet | UNetMembershipNet:
    reference_mean, reference_std = reference
    if config.architecture == "unet":
        return UNetMembershipNet(
            config.clusters,
            config.hidden_channels,
            levels=config.levels,
            channels=channels,
            mean=mean,
            std=std,
            use_reference=config.reference_input,
            reference_mean=reference_mean,
            reference_std=reference_std,
        )
    return MembershipNet(
        config.clusters,
        config.hidden_channels,
        channels=channels,
        mean=mean,
        std=std,
        use_reference=config.reference_input,
        reference_mean=reference_mean,
        reference_std=reference_std,
    )


def run_epoch(
    model: BaseMembershipNet,
    objective: RFCMLoss,
    loader: DataLoader[Item],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    """One pass over ``loader``, training if an optimizer is given."""
    model.train(optimizer is not None)
    distance: float = 0.0
    spatial: float = 0.0
    pixels: int = 0
    pairs: int = 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            target: torch.Tensor = batch["target"].to(device)
            valid: torch.Tensor = batch["valid"].to(device)
            reference: torch.Tensor = batch["reference"].to(device)
            result: RFCMResult = objective(
                model(target, valid, reference), target, valid
            )
            if not torch.isfinite(result.loss):
                raise RuntimeError("loss became non-finite")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                result.loss.backward()
                optimizer.step()
            distance += result.distance_sum.item()
            spatial += result.spatial_sum.item()
            pixels += result.pixels
            pairs += result.pairs
    distance /= pixels
    spatial = spatial / pairs if pairs else 0.0
    return {
        "loss": distance + objective.spatial_weight * spatial,
        "distance": distance,
        "spatial": spatial,
    }


def set_experiment(name: str) -> None:
    uri: str = tracking_uri()
    if uri.startswith("sqlite:"):
        (REPO_ROOT / "runs" / "mlflow").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    # MLflow would otherwise put artifacts under the current working directory.
    experiment: Experiment | None = mlflow.get_experiment_by_name(name)
    if uri.startswith("sqlite:") and experiment is None:
        mlflow.create_experiment(
            name, artifact_location=(REPO_ROOT / "mlartifacts").as_uri()
        )
    mlflow.set_experiment(name)


def train(config: Config) -> str:
    """Train, log to MLflow and return the run ID."""
    data: DataConfig = config.data
    loss: LossConfig = config.loss
    run: RunConfig = config.run
    torch.manual_seed(run.seed)
    generator: torch.Generator = torch.Generator().manual_seed(run.seed)
    device: torch.device = resolve_device(run.device)

    source: xr.Dataset = xr.open_zarr(data.store, chunks=None)
    dataset: PatchDataset = PatchDataset(
        split_at_time_gaps(source, data.max_gap_seconds),
        (data.patch_pings, data.patch_depth),
        frequencies_hz=data.frequencies_hz,
        seed=run.seed,
        shift_size_pct=data.shift_size_pct,
        min_samples=data.min_samples,
    )
    train_set: Subset[Item]
    valid_set: Subset[Item]
    train_set, valid_set = random_split(
        dataset, [data.train_fraction, 1 - data.train_fraction], generator=generator
    )
    if not len(train_set) or not len(valid_set):
        raise ValueError(f"cannot split {len(dataset)} patches into two non-empty sets")
    mean, std, centers = training_statistics(train_set, config.model.clusters, run.seed)
    train_loader: DataLoader[Item] = DataLoader(
        train_set,
        batch_size=run.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=run.num_workers,
    )
    valid_loader: DataLoader[Item] = DataLoader(
        valid_set, batch_size=run.batch_size, num_workers=run.num_workers
    )

    reference: tuple[float, float] = (
        reference_statistics(train_set) if config.model.reference_input else (0.0, 1.0)
    )
    model: BaseMembershipNet = build_model(
        config.model, dataset.channels, mean, std, reference
    ).to(device)
    objective: RFCMLoss = RFCMLoss(
        config.model.clusters,
        loss.center_mode,
        loss.fuzzifier,
        loss.spatial_weight,
        (loss.ping_weight, loss.depth_weight, loss.diagonal_weight),
        centers if loss.center_mode == "global" else None,
    ).to(device)
    optimizer: torch.optim.Optimizer = torch.optim.Adam(
        [*model.parameters(), *objective.parameters()], lr=run.learning_rate
    )

    set_experiment(run.experiment_name)
    with mlflow.start_run(run_name=run.run_name) as active:
        run_id: str = active.info.run_id
        for group in asdict(config).values():
            mlflow.log_params(group)
        mlflow.set_tag("device", str(device))
        print(
            f"Run {run_id} on {device}: "
            f"{len(train_set)} training, {len(valid_set)} validation patches"
        )

        best_loss: float = math.inf
        best_model: BaseMembershipNet = model
        for epoch in range(1, run.epochs + 1):
            metrics: dict[str, dict[str, float]] = {
                "train": run_epoch(model, objective, train_loader, device, optimizer),
                "validation": run_epoch(model, objective, valid_loader, device),
            }
            mlflow.log_metrics(
                {
                    f"{split}/{key}": value
                    for split, values in metrics.items()
                    for key, value in values.items()
                },
                step=epoch,
            )
            valid_loss: float = metrics["validation"]["loss"]
            print(
                f"Epoch {epoch}/{run.epochs} | train {metrics['train']['loss']:.4f}"
                f" | validation {valid_loss:.4f}"
            )
            if valid_loss < best_loss:
                best_loss, best_model = valid_loss, copy.deepcopy(model)

        for name, logged in (("best", best_model), ("last", model)):
            log_model(logged.cpu(), name=name, serialization_format="pickle")
    print(f"Done. Load the model with load_model({run_id!r})")
    return run_id


def main(args: list[str] | None = None) -> None:
    train(
        tyro.cli(
            Config,
            args=args,
            prog="train-rfcm",
            description="Train a global- or patch-center RFCM model.",
            config=[tyro.conf.OmitArgPrefixes],
        )
    )


if __name__ == "__main__":
    main()
