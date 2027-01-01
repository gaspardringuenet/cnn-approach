from pathlib import Path

import mlflow
import numpy as np
import pytest
import torch
import xarray as xr
from mlflow.entities import Run

from cnn_approach.data import Item, PatchDataset, split_at_time_gaps
from cnn_approach.model import MembershipNet, load_model
from cnn_approach.predict import predict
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
        segments, (40, 24), shift_size_pct=0, min_samples=1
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


@pytest.mark.parametrize("mode", ["global", "patch"])
def test_train_then_load_from_another_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr("cnn_approach.train.REPO_ROOT", tmp_path)
    make_scene().to_zarr(tmp_path / "scene.zarr")
    main(
        f"--store {tmp_path / 'scene.zarr'} --patch-pings 8 --patch-depth 8 "
        f"--clusters 3 --hidden-channels 4 --epochs 2 --device cpu "
        f"--center-mode {mode}".split()
    )
    run: Run | None = mlflow.last_active_run()
    assert run is not None
    monkeypatch.chdir(tmp_path)
    for name in ("best", "last"):
        model: MembershipNet = load_model(run.info.run_id, name)
        assert model.channels == tuple(CHANNELS) and not model.training
        assert model.std.ne(1).all()


@pytest.mark.parametrize("chunk_pings", [1, 7, 31, 1000])
def test_chunked_prediction_matches_single_pass(tmp_path: Path, chunk_pings: int):
    torch.manual_seed(0)
    model: MembershipNet = MembershipNet(3, 4, mean=(1, 2), std=(3, 4)).eval()
    scene: xr.Dataset = make_scene()
    scene.Sv[0, 5, 3] = np.nan
    scene.to_zarr(tmp_path / "scene.zarr")
    sv: xr.DataArray = xr.open_zarr(tmp_path / "scene.zarr").Sv.isel(channel=[2, 0, 1])

    result: xr.DataArray = predict(model, sv, chunk_pings=chunk_pings, device="cpu")
    result.to_zarr(tmp_path / "prediction.zarr")
    saved: xr.DataArray = xr.open_zarr(tmp_path / "prediction.zarr").membership

    expected: list[np.ndarray] = []
    for segment in split_at_time_gaps(scene, 300):
        values: np.ndarray = segment.Sv.values
        valid: np.ndarray = np.isfinite(values).all(axis=0)
        dsv: torch.Tensor = torch.from_numpy(
            np.where(valid, values[1:] - values[:1], 0)
        )
        with torch.inference_mode():
            out: torch.Tensor = model(dsv[None], torch.from_numpy(valid)[None])[0]
        expected.append(np.where(valid, out.numpy(), np.nan))
    np.testing.assert_allclose(saved.values, np.concatenate(expected, 1), atol=1e-6)
    assert np.isnan(saved.values[:, 5, 3]).all()
    np.testing.assert_array_equal(saved.ping_time, scene.ping_time)
