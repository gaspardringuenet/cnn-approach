"""CNN and UNet membership networks, and their retrieval from MLflow."""

import os
from pathlib import Path

import mlflow
import torch
from mlflow.pytorch import load_model as load_mlflow_model
from torch import nn

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


class BaseMembershipNet(nn.Module):
    """Soft cluster memberships ``(N, K, H, W)`` from raw dSv patches.

    The normalization statistics and the training channel labels travel with the
    model, so a loaded model needs nothing else. Subclasses define ``logits``.
    """

    # Declared so that type checkers know the registered buffers are tensors.
    mean: torch.Tensor
    std: torch.Tensor
    reference_mean: torch.Tensor
    reference_std: torch.Tensor
    # Class default, for models logged before the reference input existed.
    use_reference: bool = False

    def __init__(
        self,
        clusters: int,
        *,
        channels: tuple[str, ...] = ("38 kHz", "70 kHz", "120 kHz"),
        mean: tuple[float, float] = (0.0, 0.0),
        std: tuple[float, float] = (1.0, 1.0),
        use_reference: bool = False,
        reference_mean: float = 0.0,
        reference_std: float = 1.0,
    ):
        super().__init__()
        self.clusters: int = clusters
        self.channels: tuple[str, ...] = tuple(channels)
        self.use_reference = use_reference
        # dSv channels, validity mask and optionally the reference Sv.
        self.in_channels: int = 4 if use_reference else 3
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        self.register_buffer("reference_mean", torch.tensor(reference_mean))
        self.register_buffer("reference_std", torch.tensor(reference_std))

    def logits(self, inputs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        dsv: torch.Tensor,
        valid: torch.Tensor,
        reference: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Take ``(N, 2, H, W)`` dSv in dB and an ``(N, H, W)`` boolean mask.

        ``reference``, the ``(N, 1, H, W)`` reference-channel Sv, is required by
        models built with ``use_reference`` and ignored by the others.
        """
        valid = valid[:, None]
        normalized: torch.Tensor = (dsv - self.mean[:, None, None]) / self.std[
            :, None, None
        ]
        features: list[torch.Tensor] = [
            torch.where(valid, normalized, 0),
            valid.to(normalized.dtype),
        ]
        if self.use_reference:
            if reference is None:
                raise ValueError("this model needs the reference Sv")
            scaled: torch.Tensor = (
                reference - self.reference_mean
            ) / self.reference_std
            features.append(torch.where(valid, scaled, 0))
        return torch.softmax(self.logits(torch.cat(features, dim=1)), dim=1)


class MembershipNet(BaseMembershipNet):
    """CluNet-inspired CNN; each pixel sees a 5x5 neighbourhood."""

    def __init__(
        self,
        clusters: int,
        hidden_channels: int = 16,
        *,
        channels: tuple[str, ...] = ("38 kHz", "70 kHz", "120 kHz"),
        mean: tuple[float, float] = (0.0, 0.0),
        std: tuple[float, float] = (1.0, 1.0),
        use_reference: bool = False,
        reference_mean: float = 0.0,
        reference_std: float = 1.0,
    ):
        super().__init__(
            clusters,
            channels=channels,
            mean=mean,
            std=std,
            use_reference=use_reference,
            reference_mean=reference_mean,
            reference_std=reference_std,
        )
        self.layers: nn.Sequential = nn.Sequential(
            nn.Conv2d(self.in_channels, hidden_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels * 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels * 2, clusters, 1),
        )

    def logits(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


def _double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.ReLU(),
    )


class UNetMembershipNet(BaseMembershipNet):
    """UNet with ``levels`` 2x2 poolings, doubling the width at each one.

    It has no normalization layers, so that a prediction does not depend on the
    size of the block given to the model.
    """

    def __init__(
        self,
        clusters: int,
        hidden_channels: int = 16,
        *,
        levels: int = 3,
        channels: tuple[str, ...] = ("38 kHz", "70 kHz", "120 kHz"),
        mean: tuple[float, float] = (0.0, 0.0),
        std: tuple[float, float] = (1.0, 1.0),
        use_reference: bool = False,
        reference_mean: float = 0.0,
        reference_std: float = 1.0,
    ):
        if levels < 1:
            raise ValueError("a UNet needs at least one level")
        super().__init__(
            clusters,
            channels=channels,
            mean=mean,
            std=std,
            use_reference=use_reference,
            reference_mean=reference_mean,
            reference_std=reference_std,
        )
        self.levels: int = levels
        widths: list[int] = [hidden_channels * 2**i for i in range(levels + 1)]
        self.encoder: nn.ModuleList = nn.ModuleList(
            _double_conv(in_width, out_width)
            for in_width, out_width in zip(
                [self.in_channels, *widths[:-2]], widths[:-1]
            )
        )
        self.bottleneck: nn.Sequential = _double_conv(widths[-2], widths[-1])
        self.upsamplers: nn.ModuleList = nn.ModuleList(
            nn.ConvTranspose2d(widths[i + 1], widths[i], 2, stride=2)
            for i in reversed(range(levels))
        )
        self.decoder: nn.ModuleList = nn.ModuleList(
            _double_conv(2 * widths[i], widths[i]) for i in reversed(range(levels))
        )
        self.head: nn.Conv2d = nn.Conv2d(widths[0], clusters, 1)

    @property
    def stride(self) -> int:
        """Blocks of a larger image must start on a multiple of this."""
        return 2**self.levels

    @property
    def context(self) -> int:
        """Upper bound, in pixels, on how far a pixel sees on each side."""
        return 7 * self.stride

    def logits(self, inputs: torch.Tensor) -> torch.Tensor:
        height, width = inputs.shape[-2:]
        # Pad with invalid pixels so that every pooling divides exactly.
        x: torch.Tensor = nn.functional.pad(
            inputs, (0, -width % self.stride, 0, -height % self.stride)
        )
        skips: list[torch.Tensor] = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = nn.functional.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for upsample, block, skip in zip(
            self.upsamplers, self.decoder, reversed(skips)
        ):
            x = block(torch.cat((skip, upsample(x)), dim=1))
        return self.head(x)[..., :height, :width]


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


def load_model(run_id: str, name: str = "best") -> MembershipNet | UNetMembershipNet:
    """Load the ``"best"`` or ``"last"`` model of a training run, on CPU."""
    mlflow.set_tracking_uri(tracking_uri())
    model: nn.Module = load_mlflow_model(f"runs:/{run_id}/{name}", map_location="cpu")
    if not isinstance(model, MembershipNet | UNetMembershipNet):
        raise TypeError(f"run {run_id} does not hold a membership network")
    return model.eval()
