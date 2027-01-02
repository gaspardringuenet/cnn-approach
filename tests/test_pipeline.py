from pathlib import Path

import mlflow
import numpy as np
import pytest
import torch
import xarray as xr
from mlflow.entities import Run

from cnn_approach.data import Item, PatchDataset, split_at_time_gaps, to_dsv
from cnn_approach.model import (
    BaseMembershipNet,
    MembershipNet,
    UNetMembershipNet,
    load_model,
)
from cnn_approach.predict import predict_cnn, predict_unet
from cnn_approach.train import main, training_statistics

CHANNELS: list[str] = ["38 kHz", "70 kHz", "120 kHz"]


def make_scene(n_pings=64, n_depths=24) -> xr.Dataset:
    sv: np.ndarray = np.random.default_rng(0).normal(-70, 5, (3, n_pings, n_depths))
    seconds: np.ndarray = np.arange(n_pings)
    seconds[n_pings // 2 :] += 3600
    return xr.Dataset(
        {
            "Sv": (("channel", "ping_time", "depth"), sv.astype(np.float32)),
            "frequency_nominal": ("channel", [38e3, 70e3, 120e3]),
        },
        coords={
            "channel": CHANNELS,
            "ping_time": np.datetime64("2020-01-01", "ns")
            + seconds * np.timedelta64(1, "s"),
            "depth": np.arange(n_depths, dtype=float),
        },
    )


def test_patches_stay_within_segments_and_are_masked():
    scene: xr.Dataset = make_scene()
    scene.Sv[1, 0, 0] = np.nan
    segments: list[xr.Dataset] = split_at_time_gaps(scene, 300)
    assert [s.sizes["ping_time"] for s in segments] == [32, 32]
    dataset: PatchDataset = PatchDataset(
        segments,
        (40, 24),
        frequencies_hz=(38e3, 70e3, 120e3),
        shift_size_pct=0,
        min_samples=1,
    )
    assert len(dataset) == 2
    item: Item = dataset[0]
    assert not item["valid"][0, 0] and item["target"][:, 0, 0].eq(0).all()
    assert item["valid"][:32].sum() == 32 * 24 - 1 and not item["valid"][32:].any()
    expected: np.float32 = scene.Sv.values[1, 1, 0] - scene.Sv.values[0, 1, 0]
    assert item["target"][0, 1, 0] == pytest.approx(expected)


def test_statistics_use_only_the_given_patches():
    valid: torch.Tensor = torch.ones(2, 2, dtype=torch.bool)
    target: torch.Tensor = torch.arange(8.0).reshape(2, 2, 2)
    mean, std, centers = training_statistics(
        [{"target": target, "valid": valid}], clusters=3, seed=0
    )
    assert mean == (1.5, 5.5)
    assert std == pytest.approx([target[0].std(correction=0).item()] * 2)
    assert centers.shape == (3, 2) and len(centers.unique(dim=0)) == 3


@pytest.mark.parametrize(
    ("flags", "expected_class"),
    [
        ("--center-mode global", MembershipNet),
        ("--center-mode patch", MembershipNet),
        ("--architecture unet --levels 2 --reference-input", UNetMembershipNet),
    ],
)
def test_train_then_load_from_another_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: str,
    expected_class: type[BaseMembershipNet],
):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr("cnn_approach.train.REPO_ROOT", tmp_path)
    make_scene().to_zarr(tmp_path / "scene.zarr")
    main(
        f"--store {tmp_path / 'scene.zarr'} --frequencies-hz 38e3 70e3 120e3 "
        f"--patch-pings 8 --patch-depth 8 "
        f"--clusters 3 --hidden-channels 4 --epochs 2 --device cpu {flags}".split()
    )
    run: Run | None = mlflow.last_active_run()
    assert run is not None
    monkeypatch.chdir(tmp_path)
    for name in ("best", "last"):
        model: MembershipNet | UNetMembershipNet = load_model(run.info.run_id, name)
        assert type(model) is expected_class
        assert model.channels == tuple(CHANNELS) and not model.training
        assert model.std.ne(1).all()
        assert model.reference_std.ne(1).item() == model.use_reference


def single_pass(model: BaseMembershipNet, scene: xr.Dataset) -> np.ndarray:
    """Predict each time segment in one forward pass, without chunking."""
    expected: list[np.ndarray] = []
    for segment in split_at_time_gaps(scene, 300):
        dsv, valid, reference = to_dsv(segment.Sv.values)
        with torch.inference_mode():
            out: torch.Tensor = model(
                torch.from_numpy(dsv)[None],
                torch.from_numpy(valid)[None],
                torch.from_numpy(reference)[None],
            )[0]
        expected.append(np.where(valid, out.numpy(), np.nan))
    return np.concatenate(expected, 1)


@pytest.mark.parametrize("chunk_pings", [1, 7, 31, 1000])
def test_chunked_cnn_prediction_matches_single_pass(tmp_path: Path, chunk_pings: int):
    torch.manual_seed(0)
    model: MembershipNet = MembershipNet(3, 4, mean=(1, 2), std=(3, 4)).eval()
    scene: xr.Dataset = make_scene()
    scene.Sv[0, 5, 3] = np.nan
    scene.to_zarr(tmp_path / "scene.zarr")
    sv: xr.DataArray = xr.open_zarr(tmp_path / "scene.zarr").Sv.isel(channel=[2, 0, 1])

    result: xr.DataArray = predict_cnn(model, sv, chunk_pings=chunk_pings, device="cpu")
    result.to_zarr(tmp_path / "prediction.zarr")
    saved: xr.DataArray = xr.open_zarr(tmp_path / "prediction.zarr").membership

    np.testing.assert_allclose(saved.values, single_pass(model, scene), atol=1e-6)
    assert np.isnan(saved.values[:, 5, 3]).all()
    np.testing.assert_array_equal(saved.ping_time, scene.ping_time)


# Segments of 150 pings leave short tails for some of these chunk sizes.
@pytest.mark.parametrize("chunk_pings", [1, 36, 70, 148, 1000])
def test_chunked_unet_prediction_matches_single_pass(chunk_pings: int):
    torch.manual_seed(0)
    model: UNetMembershipNet = UNetMembershipNet(
        3,
        4,
        levels=2,
        mean=(1, 2),
        std=(3, 4),
        use_reference=True,
        reference_mean=-70,
        reference_std=5,
    ).eval()
    scene: xr.Dataset = make_scene(n_pings=300, n_depths=21)
    scene.Sv[0, 5, 3] = np.nan

    result: xr.DataArray = predict_unet(
        model, scene.Sv, chunk_pings=chunk_pings, device="cpu"
    ).compute()

    np.testing.assert_allclose(result.values, single_pass(model, scene), atol=1e-5)
