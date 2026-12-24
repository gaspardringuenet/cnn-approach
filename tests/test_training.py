import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

from unet_approach import SyntheticConfig, generate_synthetic
from unet_approach.data import PatchDataset, fit_normalization, validate_splits
from unet_approach.model import MembershipNet
from unet_approach.rfcm import RFCMLoss
from unet_approach.training import TrainingConfig, train


@pytest.mark.parametrize("mode", ["global", "patch"])
def test_rfcm_centers_directed_neighbors_and_gradients(mode):
    memberships = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]], requires_grad=True)
    target = torch.tensor([[[[0.0, 2.0]], [[0.0, 0.0]]]])
    valid = torch.tensor([[[True, True]]])
    initial = torch.tensor([[0.0, 0.0], [2.0, 0.0]]) if mode == "global" else None
    loss = RFCMLoss(2, mode, spatial_weight=3, initial_centers=initial)
    result = loss(memberships, target, valid)
    torch.testing.assert_close(result.centers[0], torch.tensor([[0.0, 0.0], [2.0, 0.0]]))
    assert result.pixels == 2 and result.pairs == 2
    assert result.distance_sum.item() == 0
    assert result.spatial_sum.item() == 2
    assert result.loss.item() == 3
    result.loss.backward()
    assert torch.isfinite(memberships.grad).all()
    if mode == "global":
        assert loss.centers.grad is not None
        assert torch.isfinite(loss.centers.grad).all()


def test_rfcm_ignores_invalid_values_and_handles_no_pairs_and_empty_centers():
    memberships = torch.tensor([[[[1.0, 1.0]], [[0.0, 0.0]]]], requires_grad=True)
    target = torch.tensor([[[[3.0, float("nan")]], [[4.0, float("inf")]]]])
    valid = torch.tensor([[[True, False]]])
    result = RFCMLoss(2, "patch")(memberships, target, valid)
    assert result.pixels == 1 and result.pairs == 0
    assert result.center_mass[0, 1] == 0
    assert result.loss.item() == 0
    result.loss.backward()
    assert torch.isfinite(memberships.grad).all()
    with pytest.raises(ValueError, match="valid pixels"):
        RFCMLoss(2, "patch")(memberships, target, torch.zeros_like(valid))


def test_rfcm_patch_centers_are_per_patch_and_neighbor_weights_apply():
    memberships = torch.tensor([
        [[[1.0], [0.0]], [[0.0], [1.0]]],
        [[[1.0], [0.0]], [[0.0], [1.0]]],
    ])
    target = torch.tensor([
        [[[0.0], [2.0]], [[0.0], [0.0]]],
        [[[100.0], [102.0]], [[0.0], [0.0]]],
    ])
    valid = torch.ones(2, 2, 1, dtype=torch.bool)
    objective = RFCMLoss(2, "patch", neighbor_weights=(3, 5, 7))
    result = objective(memberships, target, valid)
    torch.testing.assert_close(result.centers[:, :, 0], torch.tensor([[0.0, 2.0], [100.0, 102.0]]))
    assert result.pairs == 4
    assert result.spatial_sum.item() == 12
    assert result.loss.item() == 3


def test_model_masked_gradient_and_eight_neighbors():
    model = MembershipNet(3, 4)
    inputs = torch.randn(1, 3, 2, 2)
    memberships = model(inputs)
    torch.testing.assert_close(memberships.sum(dim=1), torch.ones(1, 2, 2))
    valid = torch.tensor([[[True, True], [True, False]]])
    result = RFCMLoss(3, "patch")(memberships, torch.randn(1, 2, 2, 2), valid)
    assert result.pairs == 6
    result.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def _scene(path: Path, seed: int) -> None:
    config = SyntheticConfig(
        n_pings=32, n_depths=24, seed=seed, nan_squares=1, nan_square_size=(5, 5)
    )
    generate_synthetic(config).to_zarr(path, zarr_format=2, consolidated=True)


def test_streamed_patches_normalization_padding_and_split_guards(tmp_path):
    train_path, val_path, copy_path = (tmp_path / name for name in ("train", "val", "copy"))
    _scene(train_path, 1)
    _scene(val_path, 2)
    _scene(copy_path, 1)
    validate_splits([train_path], [val_path])
    with pytest.raises(ValueError, match="both splits"):
        validate_splits([train_path], [train_path])
    with pytest.raises(ValueError, match="different seeds"):
        validate_splits([train_path], [copy_path])
    dataset = PatchDataset([train_path], (20, 15))
    try:
        norm = fit_normalization(dataset)
        with xr.open_zarr(train_path) as scene:
            expected = scene.dSv.values.reshape(-1, 2)
            expected = expected[np.isfinite(expected).all(axis=1)]
        np.testing.assert_allclose(norm.mean, expected.mean(axis=0), atol=1e-5)
        np.testing.assert_allclose(norm.std, expected.std(axis=0), atol=1e-5)
        dataset.normalization = norm
        patch = dataset[-1]
        assert not patch["valid"][12:, :].any()
        assert not patch["valid"][:, 9:].any()
        assert (patch["input"][:2, ~patch["valid"]] == 0).all()
        assert torch.equal(patch["input"][2].bool(), patch["valid"])
    finally:
        dataset.close()


def test_nonfinite_channels_and_explicit_validity_are_masked(tmp_path):
    scene = generate_synthetic(SyntheticConfig(
        n_pings=12, n_depths=10, nan_squares=0, seed=7,
    ))
    scene.Sv.values[0, 0, 1] = np.nan
    scene.Sv.values[1, 0, 2] = np.inf
    scene.valid.values[2, 0] = False
    path = tmp_path / "partial.zarr"
    scene.to_zarr(path, zarr_format=2, consolidated=True)
    dataset = PatchDataset([path], (12, 10))
    try:
        raw, valid = dataset.read(0)
        assert not valid[:3, 0].any()
        assert valid[3, 0]
        assert np.isfinite(raw).all()
        assert (raw[:, :3, 0] == 0).all()
    finally:
        dataset.close()


@pytest.mark.parametrize("mode", ["global", "patch"])
def test_training_both_modes_and_checkpoint(tmp_path, mode):
    torch.set_num_threads(1)
    train_path, val_path = tmp_path / "train.zarr", tmp_path / "val.zarr"
    _scene(train_path, 11)
    _scene(val_path, 12)
    config = TrainingConfig(
        train=(str(train_path),), validation=(str(val_path),), output=str(tmp_path / "out"),
        center_mode=mode, clusters=3, hidden_channels=4, patch_pings=20, patch_depth=15,
        epochs=2, batch_size=2, device="cpu", seed=3,
    )
    checkpoint_path = train(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 2
    assert checkpoint["config"]["center_mode"] == mode
    assert ("centers" in checkpoint["objective_state"]) == (mode == "global")
    restored = MembershipNet(3, 4)
    restored.load_state_dict(checkpoint["model_state"])
    torch.testing.assert_close(restored(torch.zeros(1, 3, 4, 4)).sum(dim=1), torch.ones(1, 4, 4))
    metrics = [json.loads(line) for line in (tmp_path / "out" / "metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 2
    for epoch in metrics:
        for split in ("train", "validation"):
            assert np.isfinite(epoch[split]["loss"])
            assert epoch[split]["valid_pixels"] > 0
            assert sum(epoch[split]["membership_usage"]) == pytest.approx(1, abs=1e-6)
    repeat_path = train(replace(config, output=str(tmp_path / "repeat")))
    repeat = torch.load(repeat_path, map_location="cpu", weights_only=True)
    for key in checkpoint["model_state"]:
        torch.testing.assert_close(checkpoint["model_state"][key], repeat["model_state"][key], rtol=0, atol=0)
    for key in checkpoint["objective_state"]:
        torch.testing.assert_close(checkpoint["objective_state"][key], repeat["objective_state"][key], rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        train(config)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
@pytest.mark.parametrize("mode", ["global", "patch"])
def test_training_on_mps(tmp_path, mode):
    train_path, val_path = tmp_path / "train.zarr", tmp_path / "val.zarr"
    _scene(train_path, 21)
    _scene(val_path, 22)
    checkpoint = train(TrainingConfig(
        train=(str(train_path),), validation=(str(val_path),), output=str(tmp_path / "out"),
        center_mode=mode, clusters=3, hidden_channels=4, patch_pings=20, patch_depth=15,
        epochs=1, batch_size=2, device="mps",
    ))
    assert torch.load(checkpoint, map_location="cpu", weights_only=True)["epoch"] == 1


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_default_patch_size_on_mps(tmp_path):
    paths = [tmp_path / "train.zarr", tmp_path / "val.zarr"]
    for seed, path in enumerate(paths):
        generate_synthetic(SyntheticConfig(
            n_pings=256, n_depths=128, seed=seed, nan_square_size=(50, 80),
        )).to_zarr(path, zarr_format=2, consolidated=True)
    train(TrainingConfig(
        train=(str(paths[0]),), validation=(str(paths[1]),),
        output=str(tmp_path / "out"), epochs=1, batch_size=1, device="mps",
    ))
    metrics = json.loads((tmp_path / "out" / "metrics.jsonl").read_text())
    assert metrics["train"]["valid_pixels"] > 0
    assert metrics["train"]["mps_allocated_bytes"] > 0
