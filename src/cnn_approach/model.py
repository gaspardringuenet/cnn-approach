"""CluNet-inspired membership network and its retrieval from MLflow."""

import os
from pathlib import Path

import mlflow
import torch
from mlflow.pytorch import load_model as load_mlflow_model
from torch import nn

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


class MembershipNet(nn.Module):
    """Soft cluster memberships ``(N, K, H, W)`` from raw dSv patches.

    The normalization statistics and the training channel labels travel with the
    model, so a loaded model needs nothing else.
    """

    # Declared so that type checkers know the registered buffers are tensors.
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(
        self,
        clusters: int,
        hidden_channels: int = 16,
        *,
        channels: tuple[str, ...] = ("38 kHz", "70 kHz", "120 kHz"),
        mean: tuple[float, float] = (0.0, 0.0),
        std: tuple[float, float] = (1.0, 1.0),
    ):
        super().__init__()
        self.clusters: int = clusters
        self.channels: tuple[str, ...] = tuple(channels)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        self.layers: nn.Sequential = nn.Sequential(
            nn.Conv2d(3, hidden_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels * 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels * 2, clusters, 1),
        )

    def forward(self, dsv: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Take ``(N, 2, H, W)`` dSv in dB and an ``(N, H, W)`` boolean mask."""
        valid = valid[:, None]
        normalized: torch.Tensor = (dsv - self.mean[:, None, None]) / self.std[
            :, None, None
        ]
        normalized = torch.where(valid, normalized, 0)
        inputs: torch.Tensor = torch.cat(
            (normalized, valid.to(normalized.dtype)), dim=1
        )
        return torch.softmax(self.layers(inputs), dim=1)


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    return torch.device(name)


def tracking_uri() -> str:
    """``MLFLOW_TRACKING_URI``, or else the repository's SQLite store."""
    return os.environ.get("MLFLOW_TRACKING_URI") or (
        f"sqlite:///{REPO_ROOT / 'runs' / 'mlflow' / 'mlflow.db'}"
    )


def load_model(run_id: str, name: str = "best") -> MembershipNet:
    """Load the ``"best"`` or ``"last"`` model of a training run, on CPU."""
    mlflow.set_tracking_uri(tracking_uri())
    model: nn.Module = load_mlflow_model(f"runs:/{run_id}/{name}", map_location="cpu")
    if not isinstance(model, MembershipNet):
        raise TypeError(f"run {run_id} does not hold a MembershipNet")
    return model.eval()
