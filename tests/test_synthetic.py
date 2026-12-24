import json

import numpy as np
import pytest
import xarray as xr

from unet_approach.pipe.synthetic.build import (
    SyntheticConfig,
    _apply_shape,
    _boundary_weights,
    generate_synthetic,
    main,
)


def test_background_gradient_and_coordinates():
    config = SyntheticConfig(
        n_pings=12, n_depths=21, layers_38=0, layers_70=0,
        patches_flat=0, patches_120=0, nan_squares=0, noise_std_db=0,
    )
    scene = generate_synthetic(config)

    assert scene.Sv.dims == ("ping_time", "depth", "channel")
    assert scene.dSv.dims == ("ping_time", "depth", "response_channel")
    assert scene.channel.values.tolist() == ["38 kHz", "70 kHz", "120 kHz"]
    np.testing.assert_allclose(scene.Sv_clean.isel(ping_time=0, channel=0), np.linspace(-50, -70, 21))
    np.testing.assert_allclose(scene.dSv_clean.isel(ping_time=0, depth=0), [-20, -20])
    np.testing.assert_allclose(scene.dSv_clean.isel(ping_time=0, depth=-1), [0, 0])
    np.testing.assert_allclose(scene.dSv_clean.isel(ping_time=0, depth=10), [-10, -10])


def test_three_pixel_transitions_and_shape_precedence():
    mask = np.zeros((15, 15), dtype=bool)
    mask[2:13, 2:13] = True
    weights = _boundary_weights(mask)
    np.testing.assert_array_equal(weights[2:7, 7], [0.25, 0.5, 0.75, 1, 1])
    assert np.all(_boundary_weights(np.ones((8, 8), dtype=bool)) == 1)

    dsv = np.zeros((15, 15, 2), dtype=np.float32)
    owner = np.zeros((15, 15), dtype=np.int32)
    blend = np.zeros((15, 15), dtype=np.float32)
    _apply_shape(dsv, owner, blend, mask, (20, 10), 1)
    shoal = np.zeros_like(mask)
    shoal[5:14, 5:14] = True
    _apply_shape(dsv, owner, blend, shoal, (0, 20), 2)

    np.testing.assert_allclose(dsv[5, 7], [15, 12.5])
    np.testing.assert_allclose(dsv[9, 9], [0, 20])
    assert owner[5, 7] == 2 and blend[5, 7] == 0.25
    np.testing.assert_allclose(dsv[4, 7], [15, 7.5])
    assert owner[4, 7] == 1


def test_scene_responses_noise_masks_and_reproducibility():
    config = SyntheticConfig(seed=5)
    scene = generate_synthetic(config)
    xr.testing.assert_identical(scene, generate_synthetic(config))
    assert not np.array_equal(scene.dSv.values, generate_synthetic(SyntheticConfig(seed=6)).dSv.values, equal_nan=True)
    assert scene.Sv_clean.min() >= -90
    assert scene.Sv_clean.max() <= -30

    expected = {
        "38 kHz dominant": [-20, -20],
        "70 kHz dominant": [20, 10],
        "flat": [0, 0],
        "120 kHz dominant": [0, 20],
    }
    for obj in json.loads(scene.attrs["objects"]):
        interior = (scene.object_id.values == obj["id"]) & (scene.blend_weight.values == 1) & scene.valid.values
        assert interior.any(), obj
        values = scene.dSv_clean.values[interior]
        np.testing.assert_allclose(values, np.broadcast_to(expected[obj["response"]], values.shape), atol=1e-5)

    expected_mask = np.ones(scene.valid.shape, dtype=bool)
    for square in json.loads(scene.attrs["nan_squares"]):
        p, d, size = square["start_ping"], square["start_depth"], square["size"]
        assert 50 <= size <= 200
        expected_mask[p:p + size, d:d + size] = False
    np.testing.assert_array_equal(scene.valid.values, expected_mask)
    for name in ("Sv", "Sv_clean", "dSv", "dSv_clean"):
        np.testing.assert_array_equal(np.isnan(scene[name].values).all(axis=-1), ~expected_mask)
    for sv, dsv in (("Sv", "dSv"), ("Sv_clean", "dSv_clean")):
        computed = scene[sv].values[..., 1:] - scene[sv].values[..., :1]
        np.testing.assert_allclose(computed, scene[dsv].values, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(
        scene.Sv.values[..., 0], scene.Sv_clean.values[..., 0], equal_nan=True
    )
    noise = (scene.dSv.values - scene.dSv_clean.values)[expected_mask]
    np.testing.assert_allclose(noise.mean(axis=0), [0, 0], atol=0.1)
    np.testing.assert_allclose(noise.std(axis=0), [5, 5], atol=0.1)
    assert abs(np.corrcoef(noise.T)[0, 1]) < 0.02
    assert (scene.Sv.values < -90).any() or (scene.Sv.values > -30).any()


def test_invalid_configurations():
    with pytest.raises(ValueError, match="NaN square"):
        SyntheticConfig(n_pings=100, n_depths=100)
    with pytest.raises(ValueError, match="noise_std_db"):
        SyntheticConfig(noise_std_db=-1)
    with pytest.raises(ValueError, match="larger radii"):
        SyntheticConfig(flat_radius=(10, 20))


def test_cli_zarr_round_trip_does_not_overwrite(tmp_path):
    output = tmp_path / "scene.zarr"
    args = [
        str(output), "--seed", "12", "--n-pings", "32", "--n-depths", "24",
        "--nan-square-min", "5", "--nan-square-max", "10",
        "--background-only",
    ]
    main(args)
    with xr.open_zarr(output, consolidated=True) as scene:
        assert scene.Sv.shape == (32, 24, 3)
        assert json.loads(scene.attrs["objects"]) == []
        assert json.loads(scene.attrs["config"])["seed"] == 12
        np.testing.assert_array_equal(np.isnan(scene.Sv.values).all(axis=-1), ~scene.valid.values)
    with pytest.raises((FileExistsError, ValueError)):
        main(args)
