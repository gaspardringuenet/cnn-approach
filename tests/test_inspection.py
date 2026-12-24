import json

import numpy as np
import pytest
import torch
from PIL import Image

from unet_approach.model import MembershipNet
from unet_approach.pipe.a_train import train
from unet_approach.pipe.b_inspect import inspect_checkpoint
from unet_approach.pipe.synthetic.build import SyntheticConfig, generate_synthetic
from unet_approach.utils.data import Normalization, PatchDataset
from unet_approach.utils.inspection import (
    class_figure,
    predict_patch,
    rgb_figure,
    soft_figure,
)
from unet_approach.utils.training.config import TrainingConfig


@pytest.fixture(params=["global", "patch"])
def trained_scene(tmp_path, request):
    paths = [tmp_path / "train.zarr", tmp_path / "validation.zarr"]
    for seed, path in enumerate(paths):
        scene = generate_synthetic(SyntheticConfig(
            n_pings=32, n_depths=24, seed=seed, nan_square_size=(8, 8),
        ))
        scene.Sv.values[0, 0, 1] = np.nan
        scene.valid.values[1, 1] = False
        scene.to_zarr(path, zarr_format=2, consolidated=True)
    torch.set_num_threads(1)
    checkpoint = train(TrainingConfig(
        train=(str(paths[0]),), validation=(str(paths[1]),),
        output=str(tmp_path / "training"), center_mode=request.param, clusters=3,
        hidden_channels=4, patch_pings=20, patch_depth=15,
        epochs=1, batch_size=2, device="cpu",
    ))
    return checkpoint, paths[1]


def test_plot_data_uses_checkpoint_predictions_and_masks(trained_scene):
    checkpoint_path, scene_path = trained_scene
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = MembershipNet(3, 4)
    model.load_state_dict(checkpoint["model_state"])
    dataset = PatchDataset([scene_path], (20, 15))
    try:
        stats = checkpoint["normalization"]
        dataset.normalization = Normalization(tuple(stats["mean"]), tuple(stats["std"]))
        patch = predict_patch(dataset, 0, model, torch.device("cpu"))
        with torch.inference_mode():
            expected = model(dataset[0]["input"].unsqueeze(0))[0].numpy()
        np.testing.assert_allclose(patch.membership, expected)
        assert np.isnan(patch.sv.values[~patch.valid]).all()

        rgb = rgb_figure(patch)
        rgb_data = rgb.axes[0].collections[0].get_array()
        rgb_mask = np.ma.getmaskarray(rgb_data)
        np.testing.assert_array_equal(rgb_mask[..., 0], ~patch.valid.T)
        expected_rgb = np.clip((patch.sv.values.transpose(1, 0, 2) + 90) / 60, 0, 1)
        np.testing.assert_allclose(rgb_data.data[patch.valid.T], expected_rgb[patch.valid.T])

        soft = soft_figure(patch)
        for k in range(3):
            image = soft.axes[k].collections[0].get_array()
            np.testing.assert_array_equal(np.ma.getmaskarray(image), ~patch.valid.T)
            np.testing.assert_allclose(image.data[patch.valid.T], patch.membership[k].T[patch.valid.T])

        classes, count = class_figure(patch, max_scatter=100_000)
        image = classes.axes[0].collections[0].get_array()
        labels = patch.membership.argmax(axis=0)
        np.testing.assert_array_equal(image.data[patch.valid.T], labels.T[patch.valid.T])
        np.testing.assert_array_equal(np.ma.getmaskarray(image), ~patch.valid.T)
        scatter = classes.axes[1].collections[0]
        np.testing.assert_allclose(scatter.get_offsets(), patch.dsv[:, patch.valid].T)
        mesh = classes.axes[0].collections[0]
        map_colors = mesh.cmap(mesh.norm(labels[patch.valid]))
        np.testing.assert_allclose(scatter.get_facecolors()[:, :3], map_colors[:, :3])
        assert count == patch.valid.sum()
        sampled_figure, sampled_count = class_figure(patch, max_scatter=7, seed=8)
        chosen = np.random.default_rng(8).choice(count, 7, replace=False)
        np.testing.assert_allclose(
            sampled_figure.axes[1].collections[0].get_offsets(),
            patch.dsv[:, patch.valid].T[chosen],
        )
        assert sampled_count == 7
    finally:
        dataset.close()


def test_inspection_writes_three_figures_and_patch_provenance(tmp_path, trained_scene):
    checkpoint, _ = trained_scene
    output = tmp_path / "plots"
    inspect_checkpoint(checkpoint, output, [0, 3], device_name="cpu", max_scatter=17)
    manifest = json.loads((output / "manifest.json").read_text())
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert manifest["center_mode"] == saved["config"]["center_mode"]
    assert manifest["rgb_limits_db"] == [-90, -30]
    assert [patch["index"] for patch in manifest["patches"]] == [0, 3]
    assert manifest["patches"][1]["shape"] == [12, 9]
    assert all(patch["scatter_points"] <= 17 for patch in manifest["patches"])
    for index in (0, 3):
        for kind in ("rgb", "soft", "classes"):
            with Image.open(output / f"patch_{index:05d}_{kind}.png") as image:
                assert image.format == "PNG"
                assert image.width > 0 and image.height > 0
    with pytest.raises(FileExistsError):
        inspect_checkpoint(checkpoint, output, [0], device_name="cpu")
    with pytest.raises(ValueError, match="patch indices"):
        inspect_checkpoint(checkpoint, tmp_path / "invalid", [99], device_name="cpu")
    assert not (tmp_path / "invalid").exists()
    with pytest.raises(ValueError, match="duplicate"):
        inspect_checkpoint(checkpoint, tmp_path / "duplicates", [0, 0], device_name="cpu")
    with pytest.raises(ValueError, match="display limits"):
        inspect_checkpoint(checkpoint, tmp_path / "bad-scale", [0], vmin=0, vmax=0, device_name="cpu")


def test_fully_missing_patch_renders_without_assignments(tmp_path, trained_scene):
    checkpoint_path, scene_path = trained_scene
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = MembershipNet(3, 4)
    model.load_state_dict(checkpoint["model_state"])
    dataset = PatchDataset([scene_path], (20, 15))
    try:
        stats = checkpoint["normalization"]
        dataset.normalization = Normalization(tuple(stats["mean"]), tuple(stats["std"]))
        patch = predict_patch(dataset, 0, model, torch.device("cpu"))
        patch.valid[:] = False
        patch.sv = patch.sv.where(False)
        fig, count = class_figure(patch)
        assert count == 0
        assert np.ma.getmaskarray(fig.axes[0].collections[0].get_array()).all()
        for name, figure in (("rgb", rgb_figure(patch)), ("soft", soft_figure(patch)), ("classes", fig)):
            figure.savefig(tmp_path / f"{name}.png")
    finally:
        dataset.close()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_inspection_on_mps(tmp_path, trained_scene):
    checkpoint, _ = trained_scene
    output = inspect_checkpoint(checkpoint, tmp_path / "mps", [0], device_name="mps")
    assert json.loads((output / "manifest.json").read_text())["device"] == "mps"
