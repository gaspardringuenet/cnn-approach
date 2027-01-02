from collections.abc import Iterable

import echograms as eg
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import ImageGrid

from cnn_approach.data import Cell, Patch


# Override echogram function
def echogram(
    scene: xr.DataArray,
    enc: eg.Encoding | None = None,
    depth_limit: float | None = None,
    **kwargs,
) -> None:
    enc_: eg.Encoding = enc or eg.RGB()
    max_span: float = kwargs.pop("max_span", 300)
    eg.echogram(scene, enc_, max_span=max_span, **kwargs)
    ax = plt.gca()
    ax.set_xlabel("Ping Time")
    ax.set_ylabel("Depth [m]")
    if depth_limit is not None:
        ax.axhline(depth_limit, c="red", linestyle="--", label="Dataset depth limit")
        ax.legend(loc="lower left")


# Cell's & Patch'es
def draw_rect(
    scene: xr.DataArray,
    p: int,
    d: int,
    p_limit: int,
    d_limit: int,
    ax: Axes,
    **kwargs,
) -> None:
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


def draw_cells(
    scene: xr.DataArray,
    cells: Iterable[Cell],
    **kwargs,
) -> None:
    ax = plt.gca()
    default_kwargs = {"edgecolor": "lightgrey", "facecolor": "none"}
    kwargs |= default_kwargs
    for i, cell in enumerate(cells):
        try:
            p, d, p_limit, d_limit = cell.p, cell.d, cell.p_limit, cell.d_limit
            draw_rect(scene, p, d, p_limit, d_limit, ax, **kwargs)
        except IndexError as e:
            print(f"Skipped cell {i} - {e}")


def draw_patches(
    scene: xr.DataArray,
    patches: Iterable[Patch],
    patch_shape: tuple[int, int],
) -> None:
    ax = plt.gca()
    for i, patch in enumerate(patches):
        try:
            p, d = patch.p, patch.d
            p_limit, d_limit = p + patch_shape[0], d + patch_shape[1]
            draw_rect(
                scene,
                p,
                d,
                p_limit,
                d_limit,
                ax,
                edgecolor="C0",
                facecolor="none",
            )
        except IndexError as e:
            print(f"Skipped patch {i} - {e}")


def plot_one_patch(
    patch_sv,
    patch_data,
    valid,
    fig: Figure | None = None,
    rec: int = 111,
    frequencies_hz: tuple[float, float, float] = (38e3, 70e3, 120e3),
):
    fig = fig or plt.gcf()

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


def plot_membership(
    preds: np.ndarray,
    valid: np.ndarray,
    *,
    cluster: int = 0,
    ax: Axes | None = None,
    **kwargs,
) -> AxesImage:
    if not (0 <= cluster < preds.shape[0]):
        raise ValueError(f"Select a cluster in range [0, {preds.shape[0] - 1}]")
    ax = ax or plt.gca()
    data = np.ma.array(preds[cluster], mask=~valid)
    return ax.imshow(data.T, **kwargs)


def plot_classes(
    preds: np.ndarray,
    valid: np.ndarray,
    *,
    confidence: float = 0.0,
    cmap: Colormap | str = "tab10",
    add_cbar: bool = False,
    ax: Axes | None = None,
    **kwargs,
) -> AxesImage:
    if not (0 <= confidence < 1):
        raise ValueError("Select a confidence threshold [0, 1[")
    if isinstance(cmap, str):
        try:
            cmap = plt.get_cmap(cmap)
        except ValueError as e:
            raise ValueError("Invalid cmap name") from e

    ax = ax or plt.gca()

    n = preds.shape[0]
    if isinstance(cmap, ListedColormap):
        colors = [cmap(i % cmap.N) for i in range(n)]
    else:
        colors = cmap(np.linspace(0, 1, n))
    cmap = ListedColormap(["grey", *colors])

    classes = np.argmax(preds, axis=0)
    best = preds.max(axis=0)
    classes = np.where(best >= confidence, classes, -1)
    data = np.ma.array(classes + 1, mask=~valid)

    im = ax.imshow(data.T, cmap=cmap, vmin=0, vmax=n, **kwargs)

    if add_cbar:
        cbar = ax.figure.colorbar(im, ax=ax, ticks=np.arange(n + 1) + 0.5)
        cbar.ax.set_yticklabels(["Low confidence", *[str(i) for i in range(n)]])

    return im
