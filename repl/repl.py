# %% Import
import random
import time
from collections.abc import Iterable

import echograms as eg
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import ImageGrid

from cnn_approach.utils.data import PatchDataset
from cnn_approach.utils.data.sampler import (
    Cell,
    Patch,
    make_scene_cells,
    shift_patches_in_cells,
)

# %% Hyperparams
DATA: str = "~/Data/tapioca/abracos/a1/acoustic/EI002_3pings1m/Echointegration.zarr"

DEPTH_LIMIT: float = 250.0
PATCH_SHAPE: tuple[int, int] = (256, 256)
SHIFT_SIZE_PCT: float = 10
FREQUENCIES_HZ: tuple[float, ...] = (38e3, 70e3, 120e3)

# %% Matplotlib config
mpl.rcParams["figure.figsize"] = (15, 4.5)
mpl.rcParams["figure.constrained_layout.use"] = True
mpl.rcParams["figure.dpi"] = 300


# %% Plotting utilities
# Override echogram function
def echogram(scene, enc: eg.Encoding | None = None, **kwargs) -> None:
    enc_: eg.Encoding = enc or eg.RGB()
    depth_limit: float = kwargs.pop("depth_limit", DEPTH_LIMIT)
    max_span: float = kwargs.pop("max_span", 300)
    eg.echogram(scene, enc_, max_span=max_span, **kwargs)
    ax = plt.gca()
    ax.set_xlabel("Ping Time")
    ax.set_ylabel("Depth [m]")
    ax.axhline(depth_limit, c="red", linestyle="--", label="Dataset depth limit")
    ax.legend(loc="lower left")


def draw_rect(p, d, p_limit, d_limit, ax, **kwargs) -> None:
    cell_data = scene.isel(
        ping_time=[p, p_limit],
        depth=[d, d_limit],
        channel=0,
    )
    p0, p1 = tuple(cell_data.ping_time.values)
    d0, d1 = tuple(cell_data.depth.values)
    ax.add_patch(
        Rectangle(
            xy=(p0, d0),
            width=(p1 - p0),
            height=(d1 - d0),
            **kwargs,
        )
    )


def draw_cells(cells: Iterable[Cell], **kwargs):
    ax = plt.gca()
    default_kwargs = {"edgecolor": "lightgrey", "facecolor": "none"}
    kwargs |= default_kwargs
    for i, cell in enumerate(cells):
        try:
            p, d, p_limit, d_limit = cell.p, cell.d, cell.p_limit, cell.d_limit
            draw_rect(p, d, p_limit, d_limit, ax, **kwargs)
        except IndexError as e:
            print(f"Skipped cell {i} - {e}")


def draw_patches(patches: Iterable[Patch], patch_size: tuple[int, int] = PATCH_SHAPE):
    ax = plt.gca()
    for i, patch in enumerate(patches):
        try:
            p, d = patch.p, patch.d
            p_limit, d_limit = p + patch_size[0], d + patch_size[1]
            draw_rect(p, d, p_limit, d_limit, ax, edgecolor="C0", facecolor="none")
        except IndexError as e:
            print(f"Skipped patch {i} - {e}")


def plot_one_patch(
    patch_sv,
    patch_data,
    valid,
    fig,
    rec=111,
    frequencies_hz: tuple[float, float, float] = FREQUENCIES_HZ,
):

    f0, f1, f2 = [f / 1e3 for f in frequencies_hz]

    fig.set_layout_engine("none")
    grid = ImageGrid(
        fig,
        rec,
        nrows_ncols=(1, 3),
        axes_pad=0.15,
        cbar_mode="single",
        cbar_pad=0.15,
    )

    # RGB
    ax = grid[0]
    vmin, vmax = -90, -50
    patch_sv = np.clip((patch_sv - vmin) / (vmax - vmin), 0, 1)
    patch_sv = np.nan_to_num(patch_sv)
    data = np.ma.array(patch_sv, mask=~np.stack((valid,) * 3, axis=-1)).T
    ax.imshow(data)
    ax.set_title(f"RGB = ({f0:.0f}, {f1:.0f}, {f2:.0f}) [kHz]")

    # Actual data
    vmin, vmax = patch_data.min(), patch_data.max()
    centered = min(vmin, -vmax), max(-vmin, vmax)
    kwargs = {"cmap": "managua", "vmin": centered[0], "vmax": centered[1]}
    ax = grid[1]
    data = np.ma.array(patch_data[0], mask=~valid).T
    ax.imshow(data, **kwargs)
    df_string = f"{f1:.0f} - {f0:.0f}"
    ax.set_title(r"$\Delta S_v($" + df_string + r"$\text{kHz})$ [dB]")
    ax = grid[2]
    data = np.ma.array(patch_data[1], mask=~valid).T
    im = ax.imshow(data, **kwargs)
    df_string = f"{f2:.0f} - {f0:.0f}"
    ax.set_title(r"$\Delta S_v($" + df_string + r"$\text{kHz})$ [dB]")
    ax.cax.colorbar(im)


# %% Open acoustic dataset
ds_MVBS: xr.Dataset = xr.open_zarr(DATA)

# %% Select a 24-hour scene
scene: xr.Dataset = ds_MVBS.sel(ping_time="2015-10-06")
echogram(scene.Sv)
# %% Overlay a grid
n_pings = scene.sizes["ping_time"]
n_depths = scene.sel(depth=slice(None, DEPTH_LIMIT)).sizes["depth"]

# Build grid
cells: list[Cell] = list(
    make_scene_cells(
        sampling="cells",
        patch_shape=PATCH_SHAPE,
        n_pings=n_pings,
        n_depths=n_depths,
        shift_size_pct=SHIFT_SIZE_PCT,
    )
)
# Display on top of echogram
echogram(scene.Sv)
draw_cells(cells, zorder=3)

# %% Creating shifted cells within the
patches = [
    Patch(index=-1, scene_index=0, p=cell.p, d=cell.d, cell=cell) for cell in cells
]
shift_patches_in_cells(
    patches,
    patch_shape=(256, 128),
    seed=0,
    scene_index=0,
)
echogram(scene.Sv)
draw_cells(cells, zorder=3)
draw_patches(patches)

# %% Build PatchDataset on whole dataset

# Ditch 120 kHz data below 250 m
ds_MVBS["Sv"].loc[{"channel": "120 kHz"}] = (
    ds_MVBS["Sv"].sel(channel="120 kHz").where(ds_MVBS.depth <= 250)
)

start = time.perf_counter()
# Create PatchDataset
dataset: PatchDataset = PatchDataset(
    input=[ds_MVBS],
    patch_shape=PATCH_SHAPE,
    frequencies_hz=(38e3, 70e3, 120e3),
    shift_patches=True,
    sampling="cells",
    seed=0,
    shift_size_pct=10,
)
end = time.perf_counter()
print(f"Elapsed time to build {len(dataset)} patches - {end - start:.2f} s")

# %% Display a random patch
i = random.randint(0, len(dataset))
patch_data, valid = dataset.read(i)
patch: Patch = dataset.patches[i]
patch_sv = dataset.scenes[patch.scene_index]["Sv"].isel(
    ping_time=slice(patch.p, patch.p + PATCH_SHAPE[0]),
    depth=slice(patch.d, patch.d + PATCH_SHAPE[1]),
    channel=[0, 1, 2],
)
fig = plt.figure(figsize=(12, 4))
plot_one_patch(patch_sv.values, patch_data, valid, fig)
fig.suptitle(f"Patch n°{i} - max depth: {patch_sv.depth.max().values:.0f} [m]")

# %% Fit dataset normalization
from cnn_approach.utils.data import fit_normalization

dataset.normalization = fit_normalization(dataset)

# %% Predict on patch
import torch

from cnn_approach.model import MembershipNet

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Load checkpoint
checkpoint = torch.load(
    "../output/models/checkpoint.pt",
    map_location=device,
    weights_only=True,
)

# Inspect training configuration
print("Config:", checkpoint["config"])
print("Epoch:", checkpoint["epoch"])

# Instantiate model with training configuration
model = MembershipNet(
    clusters=checkpoint["config"]["clusters"],  # Adjust key if necessary
    hidden_channels=16,
)

# Load model weights
model.load_state_dict(checkpoint["model_state"])

model.to(device)
model.eval()

# Inference
patch_input = dataset[i]["input"]

if patch_input.ndim == 3:
    patch_input = patch_input.unsqueeze(0)

with torch.inference_mode():
    preds = model(patch_input.to(device))
