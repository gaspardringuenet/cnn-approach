"""Plain-text progress report for RFCM training runs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

_EPOCH_COLUMNS = (
    ("epoch", 5),
    ("train loss", 10),
    ("val loss", 10),
    ("val dist", 10),
    ("val spatial", 11),
    ("val entropy", 11),
    ("val empty", 10),
    ("train sec", 9),
)
EPOCH_HEADER = "  ".join(f"{name:>{width}}" for name, width in _EPOCH_COLUMNS)


def startup_block(fields: Mapping[str, object]) -> str:
    width = max(len(name) for name in fields)
    return "\n".join(f"{name:<{width}}  {value}" for name, value in fields.items())


def epoch_row(epoch: int, train: dict, validation: dict, *, best: bool) -> str:
    cells = (
        f"{epoch:>5d}",
        f"{train['loss']:>10.5g}",
        f"{validation['loss']:>10.5g}",
        f"{validation['distance']:>10.4g}",
        f"{validation['spatial']:>11.4g}",
        f"{validation['mean_entropy']:>11.4g}",
        f"{int(validation['near_empty_centers']):>10d}",
        f"{train['seconds']:>9.1f}",
    )
    marker = "  <- best validation loss so far" if best else ""
    return "  ".join(cells) + marker


def summary_block(best_epoch: int, best_loss: float, checkpoint: Path, epochs: int) -> str:
    return (
        f"best validation epoch: {best_epoch} (loss {best_loss:.5g})\n"
        f"checkpoint: {checkpoint} (last epoch {epochs})"
    )
