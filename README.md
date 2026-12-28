# Synthetic acoustic scenes

Install Python 3.12 or newer and the project, for example with `uv sync`.
Generate a scene without overwriting an existing store:

```sh
uv run generate-synthetic scene.zarr --seed 42
```

Use different seeds to generate independent scenes **before** splitting them
into patches. `--background-only` omits layers and patches; use `--help` for
scene size, noise, and missing-square options.

To generate scenes, train both RFCM variants, and inspect two validation
patches, run `scripts/synthetic.sh`. Each execution creates a fresh
`output/synthetic.*` directory without overwriting earlier runs.

The Python API provides further shape controls:

```python
import xarray as xr
from cnn_approach.pipe.synthetic.build import SyntheticConfig, generate_synthetic

scene = generate_synthetic(SyntheticConfig(seed=42, nan_squares=2))
scene.to_zarr("scene.zarr", mode="w-", consolidated=True, zarr_format=2)
observed_sv = xr.open_zarr("scene.zarr", consolidated=True)["Sv"]
```

`Sv` and `Sv_clean` have dimensions `(ping_time, depth, channel)` with 38,
70, and 120 kHz channels; `dSv` and `dSv_clean` use `response_channel` for
70 and 120 kHz relative to 38 kHz. Coordinates are illustrative: pings are
one second apart and depth samples are one metre apart. The `valid` mask marks
data missing from every Sv and dSv channel. `object_id` and `blend_weight`
describe the topmost shape, while dataset attributes record the configuration,
object geometry, and NaN squares as JSON.

The clean scene uses a -50 to -70 dB reference gradient and a continuous
background response from `[-20, -20]` to `[0, 0]`. Sinusoidal layers have
38- or 70-kHz-dominant responses; large flat and small 120-kHz-dominant round
patches override them. Shapes blend over three interior boundary pixels, so
their exact response applies only to their interiors. Independent Gaussian
noise is added to dSv, not Sv. Noisy Sv is reconstructed from the unchanged
38 kHz reference and is **not clipped**, so it can exceed the clean range of
-90 to -30 dB. These generated scenes and noise parameters are not validated
representations of measured acoustic data.

## Training

Generate separate scenes with different seeds **before** extracting patches,
then select either global learned prototypes or per-patch fuzzy means:

```sh
uv run generate-synthetic train.zarr --seed 10
uv run generate-synthetic validation.zarr --seed 11
uv run train-rfcm --train train.zarr --validation validation.zarr \
  --output run-global --center-mode global
uv run train-rfcm --train train.zarr --validation validation.zarr \
  --output run-patch --center-mode patch
```

`--help` lists K (`--clusters`), patch dimensions, epochs, batch size, seed,
learning rate, and device options. Each output directory must be new. It
contains `config.json`, epoch-by-epoch `metrics.jsonl`, and a `checkpoint.pt`
with model, objective, optimizer, normalization and configuration. Seeded CPU
runs use deterministic PyTorch operations. `--device auto` selects MPS, CUDA,
or CPU in that order; explicitly requested unavailable devices fail. The
pipeline does not enable automatic MPS-to-CPU fallback.

Progress is printed as one table row per epoch, with a `<- best validation
loss so far` marker on improving epochs and a summary at the end.
`checkpoint.pt` is overwritten every epoch, so it holds the last epoch, not
necessarily the best one. An existing output directory is rejected before an
MLflow run is started.

Each run is also recorded in MLflow. Parameters, tags, and per-epoch metrics
(`train/*` and `validation/*`, stepped by epoch) go to the tracking store, and
`config.json`, `metrics.jsonl`, and `checkpoint.pt` are attached as artifacts.
The store is a local SQLite file, `mlflow.db` in the current directory by
default, with artifacts in `mlartifacts/`; no server is needed. The job scripts
use `runs/mlflow/mlflow.db`. Set `MLFLOW_TRACKING_URI` to use another store.
Choose the experiment and run with `--experiment-name` (default
`rfcm-training`) and `--run-name` (default: the output directory name). The
checkpoint's `mlflow_run_id` links it to its run. Browse runs with
`uv run mlflow ui`.

The loader streams Zarr `Sv`, selecting the three named channels and forming
raw 70−38 and 120−38 kHz dSv in dB. Training samples one reproducibly
shifted patch from each non-overlapping parent cell; the offsets are drawn
once when the dataset is created and stay fixed across epochs. Validation
uses fixed, gap-free tiling. Non-finite
channels, false `valid` pixels and padding are excluded. The two normalized
dSv channels and a validity channel are input to a shallow CNN; the loss
uses the original dB values. Mean and standard deviation are fitted once from
every valid training pixel exactly once, independently of sampled windows.
Entirely invalid patches are counted and skipped;
a split with no valid pixels or a training channel with zero variance fails.
Training and validation paths cannot repeat, and synthetic scenes must have
different generator seeds. For real data, users must also ensure the scenes
are independent and account for spatial correlation and buffers.

Both center modes use the same fuzzy distance and cross-cluster spatial
penalty. The latter counts directed, valid eight-neighbor pairs, normalizes by
pair count, and weights ping, depth and diagonal neighbors separately
(`--ping-weight`, `--depth-weight`, `--diagonal-weight`; each defaults to 1).
Choose these weights for the physical sampling and tune `--spatial-weight`:
the distance term is in dB² and the spatial term is dimensionless. A batch
with no valid neighbor pairs has zero spatial contribution; pair counts are
reported. Patch centers use a minimum mass denominator of `1e-8`, and
near-empty centers are reported rather than silently assumed meaningful.
Metrics also record membership usage, entropy, center separation, throughput,
and current MPS allocation when applicable. Soft memberships are not
calibrated probabilities, and patch-derived channels are not guaranteed to
have consistent semantics across patches.

## Validation-patch inspection

Render selected validation patches after training:

```sh
uv run inspect-rfcm run-global/checkpoint.pt --output inspection --patches 0 1
```

For each patch, the new output directory contains an RGB echogram, a grid of
per-class soft memberships, and a figure combining the highest-membership
class map with a raw-dSv scatterplot colored by that same class. The RGB plot
uses the pinned `fancy-echograms` package, mapping 38, 70, and 120 kHz to red,
green, and blue; its fixed display limits default to -90 and -30 dB and can be
changed with `--vmin` and `--vmax`. This affects display only. Invalid pixels
and padding are excluded from displayed predictions and scatterplots; invalid
pixels within the patch are shown in grey.

Patch indices are zero-based, ordered by validation scene, then ping start,
then depth start, using the checkpoint's non-overlapping patch size. The
command uses the saved model and training normalization; it does not refit
statistics. Validation paths stored in the checkpoint are resolved relative
to the current directory; use `--validation` to supply relocated validation
stores in the original order. `manifest.json` records each scene, patch
offset, size, and display settings. The scatterplot samples at most 50,000
valid pixels reproducibly; adjust this with `--max-scatter` and `--scatter-seed`.
The argmax map is a visualization, not a calibrated probability or a claim
that classes have biological identities.

## Real single-survey workflow

`scripts/real_data.sh` is a ready-to-run example for
`~/Data/tapioca/abracos/a1/acoustic/EI002_3pings1m/Echointegration.zarr`.
It trains the global-prototype model on the first 80% of ping rows, excludes
the following 24 hours, then validates on the remaining pings. The script
uses the `38 kHz`, `70 kHz`, and `120 kHz` channels in that order and ignores
`mask_clean`; only finite selected Sv channels and an explicit `valid` mask
define usable pixels. It splits sampler blocks and connected regions at ping
gaps greater than 300 seconds. Timestamp-weighted RFCM smoothing remains a
future experiment; the current loss uses array-neighbor weights.

Training uses one reproducible, randomly shifted patch per parent cell, where
each cell is 10% larger than its patch. The offsets are fixed for the run.
Validation inference
uses 50%-overlapping patches and a squared-sine weighted blend, producing
soft memberships, normalized per-pixel memberships, entropy, and a validity
mask in `validation-products/validation.zarr`. Scores are not calibrated
probabilities. The accompanying `regions.csv` contains 8-connected
components at membership >=0.5 with at least 100 pixels; class regions may
overlap at exact ties. Region summaries are membership-weighted raw dSv,
not normalized network inputs. `manifest.json` records split, gap, blending,
and region settings. The script creates a unique output directory and fails
if the expected store is missing.

The script is intentionally **not run** as part of package validation: it
would train and infer on the specified real survey. Use synthetic fixtures
for tests; real-world model quality, spatial-weight tuning, and the
independence of the chronological split still require scientific review.

## Whole-survey region response plots

After training, run `scripts/plot_full_regions.sh path/to/checkpoint.pt
path/to/new-output-directory` to predict regions over the **entire** source
survey, including training and buffered pings, and save plots in `plots/`.
This performs inference, not retraining, and can be resource-intensive.
`products/regions.csv` and `products/full.zarr` contain the full-survey
predictions; gap handling and region settings are the inference defaults.
These results are not an independent validation of the model.

`region_scatter.png` shows each region's membership-weighted raw 70−38
versus 120−38 kHz dSv, colored by predicted class. `class_responses.png`
shows the unweighted mean of the region means for each class at the three
selected frequencies. The ribbon is ±1 population standard deviation
**across region means**, not within-region pixel spread or a confidence
interval. Frequency positions come from the source store's
`frequency_nominal` variable in Hz, displayed in kHz; the reference response
at 38 kHz is zero. To plot existing inference products without recomputing
predictions, use `uv run plot-regions path/to/products --output path/to/plots`.