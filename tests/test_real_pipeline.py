import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

from unet_approach.pipe.a_train import train
from unet_approach.pipe.c_infer import infer_checkpoint
from unet_approach.pipe.d_region_plots import _frequencies, make_region_figures, plot_regions
from unet_approach.pipe.synthetic.build import SyntheticConfig, generate_synthetic
from unet_approach.utils.data import PatchDataset, split_at_time_gaps, split_chronologically
from unet_approach.utils.training.config import TrainingConfig


def _scene(n_pings=40, n_depths=12, seed=31):
    scene = generate_synthetic(SyntheticConfig(
        n_pings=n_pings, n_depths=n_depths, seed=seed, nan_squares=0,
    ))
    times = scene.ping_time.values.copy()
    times[28:] += np.timedelta64(3600, "s")
    scene = scene.assign_coords(ping_time=times)
    return scene


def test_buffered_split_and_gap_segments():
    scene = _scene()
    train_scene, validation, metadata = split_chronologically(
        scene, train_fraction=0.5, buffer_hours=0,
    )
    assert train_scene.sizes["ping_time"] == 20
    assert validation.sizes["ping_time"] == 20
    assert metadata["validation_start_index"] == 20
    segments = split_at_time_gaps(validation, 300)
    assert [segment.sizes["ping_time"] for segment in segments] == [8, 12]


def test_cell_sampler_is_bounded_and_fixed_per_dataset():
    dataset = PatchDataset(
        [_scene(23, 17)], (8, 6), sampling="cells", seed=73, shift_size_pct=10,
    )
    assert len(dataset) == 9
    first = [(window.p, window.d) for window in dataset.windows]
    repeat = PatchDataset(
        [_scene(23, 17)], (8, 6), sampling="cells", seed=73, shift_size_pct=10,
    )
    other_seed = PatchDataset(
        [_scene(23, 17)], (8, 6), sampling="cells", seed=74, shift_size_pct=10,
    )
    assert first == [(window.p, window.d) for window in repeat.windows]
    assert first != [(window.p, window.d) for window in other_seed.windows]
    for window in dataset.windows:
        assert window.p >= window.cell_p and window.d >= window.cell_d
        assert window.p < window.p_limit and window.d < window.d_limit
        assert window.p < window.cell_p + 9 and window.d < window.cell_d + 7
    _, valid = dataset.read(len(dataset) - 1)
    assert not valid[-1, -1]


@pytest.mark.parametrize("mode", ["global", "patch"])
def test_synthetic_real_pipeline_and_gap_safe_inference(tmp_path, mode):
    torch.set_num_threads(1)
    input_path = tmp_path / "survey.zarr"
    _scene().to_zarr(input_path, zarr_format=2, consolidated=True)
    checkpoint = train(TrainingConfig(
        store=str(input_path), output=str(tmp_path / f"training-{mode}"),
        train_fraction=0.5, buffer_hours=0, max_gap_seconds=300,
        center_mode=mode, clusters=3, hidden_channels=4,
        patch_pings=8, patch_depth=8, epochs=1, batch_size=2,
        device="cpu", seed=13,
    ))
    product = infer_checkpoint(
        checkpoint, input_path, tmp_path / f"products-{mode}",
        device_name="cpu", block_pings=5, overlap_fraction=0.5,
        minimum_region_pixels=2,
    )
    with xr.open_zarr(product, consolidated=False) as result:
        assert result.membership.dims == ("ping_time", "depth", "class")
        assert result.sizes == {"ping_time": 20, "depth": 12, "class": 3}
        assert result.ping_time.values[0] == np.datetime64("2000-01-01T00:00:20")
        valid = result.valid.values
        membership = result.membership.values
        np.testing.assert_allclose(membership[valid].sum(axis=-1), 1, atol=1e-5)
        assert np.isnan(membership[~valid]).all()
        assert np.isfinite(result.entropy.values[valid]).all()
    with (product.parent / "regions.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert all(int(row["pixel_count"]) >= 2 for row in rows)
    manifest = json.loads((product.parent / "manifest.json").read_text())
    assert [item["pings"] for item in manifest["segments"]] == [8, 12]
    assert [item["source_start_index"] for item in manifest["segments"]] == [20, 28]
    assert manifest["connectivity"] == 8


def test_full_survey_inference_and_region_plots(tmp_path):
    torch.set_num_threads(1)
    scene = _scene()
    scene["frequency_nominal"] = ("channel", [38000.0, 70000.0, 120000.0], {"units": "Hz"})
    scene = scene.isel(channel=[2, 0, 1])
    path = tmp_path / "source.zarr"
    scene.to_zarr(path, zarr_format=2, consolidated=True)
    checkpoint = train(TrainingConfig(
        store=str(path), output=str(tmp_path / "training"), train_fraction=0.5,
        buffer_hours=5 / 3600, max_gap_seconds=300, center_mode="global",
        clusters=3, hidden_channels=4, patch_pings=8, patch_depth=8,
        epochs=1, batch_size=2, device="cpu",
    ))
    products = tmp_path / "products"
    store = infer_checkpoint(
        checkpoint, path, products, scope="full", device_name="cpu",
        block_pings=5, threshold=0.1, minimum_region_pixels=2,
    )
    with xr.open_zarr(store, consolidated=False) as ds:
        assert ds.sizes["ping_time"] == 40
        assert ds.ping_time.values[0] == scene.ping_time.values[0]
        assert ds.attrs["scope"] == "full"
    manifest = json.loads((products / "manifest.json").read_text())
    assert manifest["source_start_index"] == 0
    assert manifest["validation_start_index"] == 25
    assert [segment["pings"] for segment in manifest["segments"]] == [28, 12]
    with (products / "regions.csv").open(newline="") as stream:
        regions = list(csv.DictReader(stream))
    assert regions
    assert min(int(row["ping_start"]) for row in regions) == 0
    assert all(not (int(row["ping_start"]) < 28 <= int(row["ping_stop"])) for row in regions)
    np.testing.assert_array_equal(_frequencies(path), [38, 70, 120])
    plots = plot_regions(products, tmp_path / "plots")
    assert (plots / "region_scatter.png").stat().st_size > 0
    assert (plots / "class_responses.png").stat().st_size > 0

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    saved["model_state"]["layers.4.weight"].zero_()
    saved["model_state"]["layers.4.bias"][:] = torch.tensor([10.0, 0.0, 0.0])
    torch.save(saved, checkpoint)
    script = Path(__file__).resolve().parents[1] / "scripts" / "plot_full_regions.sh"
    script_output = tmp_path / "script-output"
    subprocess.run([str(script), str(checkpoint), str(script_output)], check=True, capture_output=True, text=True)
    assert (script_output / "products" / "full.zarr").is_dir()
    assert (script_output / "plots" / "class_responses.png").stat().st_size > 0


def test_region_class_plot_uses_equal_region_weights_and_population_std():
    classes = np.array([0, 0, 1])
    responses = np.array([[2, 6], [4, 10], [-1, 3]])
    scatter, curves = make_region_figures(classes, responses, np.array([38, 70, 120]))
    np.testing.assert_allclose(scatter.axes[0].collections[0].get_offsets(), responses[:2])
    np.testing.assert_allclose(curves.axes[0].lines[0].get_ydata(), [0, 3, 8])
    ribbon_vertices = curves.axes[0].collections[0].get_paths()[0].vertices
    assert any(np.allclose(vertex, [70, 2]) for vertex in ribbon_vertices)
    assert any(np.allclose(vertex, [120, 10]) for vertex in ribbon_vertices)
    np.testing.assert_allclose(curves.axes[0].lines[1].get_ydata(), [0, -1, 3])


def test_region_plots_reject_empty_and_missing_frequency(tmp_path):
    products = tmp_path / "products"
    products.mkdir()
    (products / "manifest.json").write_text(json.dumps({"source_store": "unused"}))
    (products / "regions.csv").write_text(
        "class,mean_dsv_70_minus_38_db,mean_dsv_120_minus_38_db\n"
    )
    with pytest.raises(ValueError, match="no predicted regions"):
        plot_regions(products, tmp_path / "plots")
    scene_path = tmp_path / "scene.zarr"
    _scene().to_zarr(scene_path, zarr_format=2)
    with pytest.raises(ValueError, match="frequency_nominal"):
        _frequencies(scene_path)
