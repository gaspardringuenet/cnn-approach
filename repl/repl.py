# %% Import
import random
import time

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from plot_utils import (
    draw_cells,
    draw_patches,
    echogram,
    plot_classes,
    plot_membership,
    plot_one_patch,
)

from cnn_approach.data import (
    Cell,
    Item,
    Patch,
    PatchDataset,
    make_cells,
    sample_patch,
)
from cnn_approach.model import MembershipNet, UNetMembershipNet, load_model
from cnn_approach.predict import predict_cnn, predict_unet

# %% Hyperparams
DATA: str = "~/Data/tapioca/abracos/a1/acoustic/EI002_3pings1m/Echointegration.zarr"

DEPTH_LIMIT: float = 250.0
PATCH_SHAPE: tuple[int, int] = (256, 256)
SHIFT_SIZE_PCT: float = 10
FREQUENCIES_HZ: tuple[float, ...] = (38e3, 70e3, 120e3)
RUN_ID: str = "<MLflow run ID>"  # printed by train-rfcm, also in the MLflow UI

# %% Matplotlib config
mpl.rcParams["figure.figsize"] = (15, 4.5)
mpl.rcParams["figure.constrained_layout.use"] = True
mpl.rcParams["figure.dpi"] = 300

# %% Open acoustic dataset
ds_MVBS: xr.Dataset = xr.open_zarr(DATA, chunks=None)

# %% Select a 24-hour scene
scene: xr.Dataset = ds_MVBS.sel(ping_time="2015-10-06")
echogram(scene.Sv, depth_limit=DEPTH_LIMIT)

# %% Overlay a grid
n_pings: int = scene.sizes["ping_time"]
n_depths: int = scene.sel(depth=slice(None, DEPTH_LIMIT)).sizes["depth"]

# Build grid
cells: list[Cell] = list(make_cells(n_pings, n_depths, PATCH_SHAPE, SHIFT_SIZE_PCT))
# Display on top of echogram
echogram(scene.Sv, depth_limit=DEPTH_LIMIT)
draw_cells(scene.Sv, cells, zorder=3)

# %% Creating shifted cells within the
patches: list[Patch] = [
    sample_patch(cell, (256, 128), seed=0, scene_index=0) for cell in cells
]
echogram(scene.Sv, depth_limit=DEPTH_LIMIT)
# draw_cells(scene.Sv, cells, zorder=3)
draw_patches(scene.Sv, patches, patch_shape=PATCH_SHAPE)

# %% Build PatchDataset on whole dataset

# Ditch 120 kHz data below 250 m
ds_MVBS["Sv"].loc[{"channel": "120 kHz"}] = (
    ds_MVBS["Sv"].sel(channel="120 kHz").where(ds_MVBS.depth <= 250)
)

start: float = time.perf_counter()
# Create PatchDataset
dataset: PatchDataset = PatchDataset(
    [ds_MVBS],
    PATCH_SHAPE,
    frequencies_hz=FREQUENCIES_HZ,
    seed=0,
    shift_size_pct=SHIFT_SIZE_PCT,
)
print(f"Built {len(dataset)} patches in {time.perf_counter() - start:.2f} s")

# %% Load a model from MLflow
model: MembershipNet | UNetMembershipNet = load_model(RUN_ID)

# %% Display a random patch
i: int = random.randrange(len(dataset))
item: Item = dataset[i]
patch_data: np.ndarray = item["target"].numpy()
valid: np.ndarray = item["valid"].numpy()
patch: Patch = dataset.patches[i]
patch_sv: xr.DataArray = dataset.scenes[patch.scene_index]["Sv"].isel(
    ping_time=slice(patch.p, patch.p + PATCH_SHAPE[0]),
    depth=slice(patch.d, patch.d + PATCH_SHAPE[1]),
    channel=[0, 1, 2],
)
fig: Figure = plt.figure(figsize=(12, 4))
plot_one_patch(patch_sv.values, patch_data, valid, fig)
fig.suptitle(f"Patch n°{i} - max depth: {patch_sv.depth.max().values:.0f} [m]")

# %% Predict & plot results
with torch.inference_mode():
    preds: np.ndarray = model(
        item["target"][None], item["valid"][None], item["reference"][None]
    )[0].numpy()

# %% Predict on any Sv DataArray (lazy until computed)
membership: xr.DataArray
if isinstance(model, UNetMembershipNet):
    membership = predict_unet(model, ds_MVBS["Sv"])
else:
    membership = predict_cnn(model, ds_MVBS["Sv"])
day: xr.DataArray = membership.sel(ping_time="2015-10-06").compute()

# %%
n_classes: int = preds.shape[0]
fig, axes = plt.subplots(
    3,
    4,
    figsize=(12, 6),
    sharex=True,
    sharey=True,
    layout="compressed",
)
axes = axes.flatten()
vmin, vmax = preds.min(), preds.max()
for i, ax in enumerate(axes):
    if i < n_classes:
        im: AxesImage = plot_membership(
            preds,
            valid,
            cluster=i,
            ax=ax,
            cmap="plasma",
            vmin=vmin,
            vmax=vmax,
            norm="log",
        )
        ax.set_title(f"Cluster {i}")
        if i % 4 == 3:
            fig.colorbar(im, ax=ax, label="Membership")
    elif i == n_classes:
        plot_classes(preds, valid, ax=ax)
    else:
        ax.set_visible(False)
