"""Plot predicted regions and class-averaged frequency responses."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib import colormaps

from .data import CHANNELS


def _read_regions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = ("class", "mean_dsv_70_minus_38_db", "mean_dsv_120_minus_38_db")
        if reader.fieldnames is None or not set(required).issubset(reader.fieldnames):
            raise ValueError(f"{path} lacks the required class and mean dSv columns")
        classes, responses = [], []
        for line, row in enumerate(reader, start=2):
            try:
                cls = int(row["class"])
                response = [float(row[required[1]]), float(row[required[2]])]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: invalid class or dSv value") from exc
            if cls < 0 or not np.isfinite(response).all():
                raise ValueError(f"{path}:{line}: class and dSv values must be valid and finite")
            classes.append(cls)
            responses.append(response)
    if not classes:
        raise ValueError(f"{path} contains no predicted regions")
    return np.asarray(classes), np.asarray(responses, dtype=np.float64)


def _frequencies(source: Path) -> np.ndarray:
    with xr.open_zarr(source, chunks=None) as ds:
        if "frequency_nominal" not in ds:
            raise ValueError("source store has no frequency_nominal variable")
        freq = ds.frequency_nominal
        if freq.dims != ("channel",):
            raise ValueError("frequency_nominal must have the channel dimension")
        if freq.attrs.get("units") != "Hz":
            raise ValueError("frequency_nominal must have units of Hz")
        names = ds.channel.values.tolist()
        if any(names.count(name) != 1 for name in CHANNELS):
            raise ValueError("source must contain each of the 38, 70 and 120 kHz channels once")
        values = np.asarray(freq.sel(channel=list(CHANNELS)).values, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values <= 0) or np.any(np.diff(values) <= 0):
        raise ValueError("selected nominal frequencies must be positive, finite and increasing")
    return values / 1000


def make_region_figures(classes: np.ndarray, responses: np.ndarray, frequencies: np.ndarray) -> tuple[Figure, Figure]:
    """Create figures; class ribbons are population std across equally weighted regions."""
    identifiers = np.unique(classes)
    colors = colormaps["tab20"](np.linspace(0, 1, len(identifiers)))
    scatter = Figure(figsize=(7, 6), layout="constrained")
    FigureCanvasAgg(scatter)
    ax = scatter.subplots()
    line = Figure(figsize=(8, 5), layout="constrained")
    FigureCanvasAgg(line)
    curve_ax = line.subplots()
    for cls, color in zip(identifiers, colors, strict=True):
        values = responses[classes == cls]
        ax.scatter(values[:, 0], values[:, 1], s=18, alpha=0.65,
                   color=color, label=f"Class {cls} (n={len(values)})")
        curves = np.column_stack((np.zeros(len(values)), values))
        mean = curves.mean(axis=0)
        std = curves.std(axis=0, ddof=0)
        curve_ax.plot(frequencies, mean, marker="o", color=color,
                      label=f"Class {cls} (n={len(values)})")
        curve_ax.fill_between(frequencies, mean - std, mean + std, color=color, alpha=0.18)
    ax.axhline(0, color="0.7", linewidth=0.7)
    ax.axvline(0, color="0.7", linewidth=0.7)
    ax.set_xlabel("Mean Sv(70 kHz) − Sv(38 kHz) [dB]")
    ax.set_ylabel("Mean Sv(120 kHz) − Sv(38 kHz) [dB]")
    ax.set_title("Mean dSv per predicted region")
    ax.legend()
    curve_ax.set_xlabel("Nominal frequency [kHz]")
    curve_ax.set_ylabel("Mean dSv relative to 38 kHz [dB]")
    curve_ax.set_xticks(frequencies)
    curve_ax.set_title("Class mean region responses (ribbon: ±1 region std)")
    curve_ax.legend()
    return scatter, line


def plot_regions(products: Path, output: Path, *, source: Path | None = None) -> Path:
    manifest = json.loads((products / "manifest.json").read_text())
    source_path = source if source is not None else Path(manifest["source_store"])
    classes, responses = _read_regions(products / "regions.csv")
    frequencies = _frequencies(source_path)
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    output.mkdir(parents=False, exist_ok=False)
    scatter, line = make_region_figures(classes, responses, frequencies)
    try:
        scatter.savefig(output / "region_scatter.png", dpi=150)
        line.savefig(output / "class_responses.png", dpi=150)
    finally:
        scatter.clear()
        line.clear()
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot predicted region responses from inference products.")
    parser.add_argument("products", type=Path, help="directory containing regions.csv and manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="new directory for figures")
    parser.add_argument("--source-store", type=Path, help="override source store recorded in manifest")
    args = parser.parse_args(argv)
    try:
        plot_regions(args.products, args.output, source=args.source_store)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"Saved region plots to {args.output}")


if __name__ == "__main__":
    main()
