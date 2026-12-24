"""Generate synthetic multifrequency Sv scenes with known dSv responses."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import xarray as xr

from .. import FREQUENCIES_HZ

_RESPONSES = {
    "38 kHz dominant": (-20.0, -20.0),
    "70 kHz dominant": (20.0, 10.0),
    "flat": (0.0, 0.0),
    "120 kHz dominant": (0.0, 20.0),
}


@dataclass(frozen=True)
class SyntheticConfig:
    """Parameters in pixels, except for the dB noise standard deviation."""

    n_pings: int = 512
    n_depths: int = 256
    seed: int = 0
    layers_38: int = 1
    layers_70: int = 1
    patches_flat: int = 1
    patches_120: int = 1
    layer_thickness: tuple[int, int] = (12, 24)
    layer_amplitude: tuple[float, float] = (4.0, 12.0)
    layer_wavelength: tuple[float, float] = (128.0, 512.0)
    flat_radius: tuple[int, int] = (30, 45)
    patch_120_radius: tuple[int, int] = (8, 15)
    noise_std_db: float = 5.0
    nan_squares: int = 1
    nan_square_size: tuple[int, int] = (50, 200)

    def __post_init__(self) -> None:
        for name in ("n_pings", "n_depths"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 2:
                raise ValueError(f"{name} must be an integer of at least 2")
        for name in (
            "seed",
            "layers_38",
            "layers_70",
            "patches_flat",
            "patches_120",
            "nan_squares",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in (
            "layer_thickness",
            "flat_radius",
            "patch_120_radius",
            "nan_square_size",
        ):
            bounds = getattr(self, name)
            if (
                len(bounds) != 2
                or any(
                    not isinstance(value, int) or isinstance(value, bool)
                    for value in bounds
                )
                or bounds[0] < 1
                or bounds[0] > bounds[1]
            ):
                raise ValueError(f"{name} must be an ordered pair of positive integers")
        for name in ("layer_amplitude", "layer_wavelength"):
            bounds = getattr(self, name)
            if (
                len(bounds) != 2
                or not all(np.isfinite(bounds))
                or bounds[0] > bounds[1]
            ):
                raise ValueError(f"{name} must be an ordered pair of finite values")
        if self.layer_amplitude[0] < 0 or self.layer_wavelength[0] <= 0:
            raise ValueError(
                "layer amplitude must be nonnegative and wavelength positive"
            )
        if self.flat_radius[0] <= self.patch_120_radius[1]:
            raise ValueError("flat patches must have larger radii than 120 kHz patches")
        if not np.isfinite(self.noise_std_db) or self.noise_std_db < 0:
            raise ValueError("noise_std_db must be finite and nonnegative")
        if self.nan_squares and self.nan_square_size[1] > min(
            self.n_pings, self.n_depths
        ):
            raise ValueError(
                "maximum NaN square size must fit within both scene dimensions"
            )


def _boundary_weights(mask: np.ndarray) -> np.ndarray:
    """Ramp from an existing scene into a shape over three interior pixels."""
    active = mask.copy()
    weights = np.zeros(mask.shape, dtype=np.float32)
    for distance in range(1, 4):
        padded = np.pad(active, 1, mode="edge")
        interior = (
            active
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
        weights[active & ~interior] = distance / 4
        active = interior
    weights[active] = 1
    return weights


def _apply_shape(
    dsv: np.ndarray,
    object_id: np.ndarray,
    blend_weight: np.ndarray,
    mask: np.ndarray,
    response: tuple[float, float],
    identifier: int,
) -> None:
    weights = _boundary_weights(mask)
    dsv[mask] = (
        dsv[mask] * (1 - weights[mask, None])
        + np.asarray(response, dtype=np.float32) * weights[mask, None]
    )
    object_id[mask] = identifier
    blend_weight[mask] = weights[mask]


def _integer_inclusive(rng: np.random.Generator, bounds: tuple[int, int]) -> int:
    return int(rng.integers(bounds[0], bounds[1] + 1))


def generate_synthetic(config: SyntheticConfig = SyntheticConfig()) -> xr.Dataset:
    """Generate an independent scene; patch extraction must follow scene splitting.

    ``Sv`` and ``dSv`` are noisy observations; their ``_clean`` counterparts
    are noise-free. All four arrays contain NaNs at the same invalid pixels.
    """
    rng = np.random.default_rng(config.seed)
    shape = (config.n_pings, config.n_depths)
    ping = np.arange(config.n_pings)[:, None]
    depth = np.arange(config.n_depths)[None, :]
    reference = np.broadcast_to(np.linspace(-50, -70, config.n_depths), shape).astype(
        np.float32
    )
    background_response = np.linspace(-20, 0, config.n_depths, dtype=np.float32)
    dsv_clean = np.empty((*shape, 2), dtype=np.float32)
    dsv_clean[..., 0] = background_response
    dsv_clean[..., 1] = background_response
    object_id = np.zeros(shape, dtype=np.int32)
    blend_weight = np.zeros(shape, dtype=np.float32)
    objects: list[dict] = []

    def add(
        mask: np.ndarray, kind: str, response: str, **geometry: float | int
    ) -> None:
        identifier = len(objects) + 1
        _apply_shape(
            dsv_clean, object_id, blend_weight, mask, _RESPONSES[response], identifier
        )
        objects.append(
            {"id": identifier, "kind": kind, "response": response, **geometry}
        )

    for response, count in (
        ("38 kHz dominant", config.layers_38),
        ("70 kHz dominant", config.layers_70),
    ):
        for _ in range(count):
            center = int(rng.integers(config.n_depths))
            thickness = _integer_inclusive(rng, config.layer_thickness)
            amplitude = float(rng.uniform(*config.layer_amplitude))
            wavelength = float(rng.uniform(*config.layer_wavelength))
            phase = float(rng.uniform(0, 2 * np.pi))
            centerline = center + amplitude * np.sin(
                2 * np.pi * ping / wavelength + phase
            )
            mask = np.abs(depth - centerline) <= thickness / 2
            add(
                mask,
                "layer",
                response,
                center_depth=center,
                thickness=thickness,
                amplitude=amplitude,
                wavelength=wavelength,
                phase=phase,
            )

    for response, count, radii in (
        ("flat", config.patches_flat, config.flat_radius),
        ("120 kHz dominant", config.patches_120, config.patch_120_radius),
    ):
        for _ in range(count):
            center_ping = int(rng.integers(config.n_pings))
            center_depth = int(rng.integers(config.n_depths))
            radius = _integer_inclusive(rng, radii)
            mask = (ping - center_ping) ** 2 + (depth - center_depth) ** 2 <= radius**2
            add(
                mask,
                "patch",
                response,
                center_ping=center_ping,
                center_depth=center_depth,
                radius=radius,
            )

    dsv = dsv_clean + rng.normal(0, config.noise_std_db, size=dsv_clean.shape).astype(
        np.float32
    )
    sv_clean = np.concatenate(
        (reference[..., None], reference[..., None] + dsv_clean), axis=-1
    )
    sv = np.concatenate((reference[..., None], reference[..., None] + dsv), axis=-1)
    valid = np.ones(shape, dtype=bool)
    squares: list[dict[str, int]] = []
    for _ in range(config.nan_squares):
        size = _integer_inclusive(rng, config.nan_square_size)
        start_ping = int(rng.integers(config.n_pings - size + 1))
        start_depth = int(rng.integers(config.n_depths - size + 1))
        valid[start_ping : start_ping + size, start_depth : start_depth + size] = False
        squares.append(
            {"start_ping": start_ping, "start_depth": start_depth, "size": size}
        )
    for array in (sv_clean, sv, dsv_clean, dsv):
        array[~valid] = np.nan

    times = np.datetime64("2000-01-01T00:00:00", "s") + np.arange(
        config.n_pings
    ).astype("timedelta64[s]")
    ds = xr.Dataset(
        data_vars={
            "Sv": (("ping_time", "depth", "channel"), sv, {"units": "dB"}),
            "Sv_clean": (("ping_time", "depth", "channel"), sv_clean, {"units": "dB"}),
            "dSv": (("ping_time", "depth", "response_channel"), dsv, {"units": "dB"}),
            "dSv_clean": (
                ("ping_time", "depth", "response_channel"),
                dsv_clean,
                {"units": "dB"},
            ),
            "valid": (("ping_time", "depth"), valid),
            "object_id": (("ping_time", "depth"), object_id),
            "blend_weight": (("ping_time", "depth"), blend_weight),
        },
        coords={
            "ping_time": times,
            "depth": (
                "depth",
                np.arange(config.n_depths, dtype=np.float32),
                {"units": "m"},
            ),
            "channel": ["38 kHz", "70 kHz", "120 kHz"],
            "frequency_nominal": (
                "channel",
                np.asarray(FREQUENCIES_HZ),
                {"units": "Hz"},
            ),
            "response_channel": ["70 kHz", "120 kHz"],
        },
        attrs={
            "description": "Synthetic acoustic scene; ping times and depths are illustrative.",
            "config": json.dumps(asdict(config), sort_keys=True),
            "objects": json.dumps(objects),
            "nan_squares": json.dumps(squares),
            "background_object_id": 0,
            "reference_channel": "38 kHz",
        },
    )
    return ds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic acoustic scene in Zarr format."
    )
    parser.add_argument(
        "output", type=Path, help="new Zarr store (existing stores are not overwritten)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-pings", type=int, default=512)
    parser.add_argument("--n-depths", type=int, default=256)
    parser.add_argument("--nan-squares", type=int, default=1)
    parser.add_argument("--nan-square-min", type=int, default=50)
    parser.add_argument("--nan-square-max", type=int, default=200)
    parser.add_argument("--noise-std-db", type=float, default=5.0)
    parser.add_argument(
        "--background-only", action="store_true", help="omit layers and patches"
    )
    args = parser.parse_args(argv)
    counts = (
        {}
        if not args.background_only
        else {
            "layers_38": 0,
            "layers_70": 0,
            "patches_flat": 0,
            "patches_120": 0,
        }
    )
    try:
        config = SyntheticConfig(
            seed=args.seed,
            n_pings=args.n_pings,
            n_depths=args.n_depths,
            nan_squares=args.nan_squares,
            nan_square_size=(args.nan_square_min, args.nan_square_max),
            noise_std_db=args.noise_std_db,
            **counts,
        )
    except ValueError as exc:
        parser.error(str(exc))
    generate_synthetic(config).to_zarr(
        args.output, mode="w-", consolidated=True, zarr_format=2
    )
    print(f"Saved synthetic scene to {args.output}")


if __name__ == "__main__":
    main()
