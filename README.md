# cnn-approach

Spatial clustering of multifrequency acoustic data with a small CNN trained on
an RFCM loss.

```
src/cnn_approach/
  data.py     PatchDataset: randomly shifted dSv patches
  model.py    MembershipNet and load_model()
  rfcm.py     masked RFCM loss
  train.py    tyro CLI, training loop, MLflow tracking
  predict.py  chunked prediction with dask
```

The input is a Zarr store with `Sv` on `(channel, ping_time, depth)`, a
`frequency_nominal` variable in Hz and optionally a boolean `valid` mask.

## Training

```sh
uv sync
uv run train-rfcm --store path/to/store.zarr   # --help lists all options
sbatch scripts/jobs/train.sh                   # on the cluster
```

Patches are split randomly into training and validation sets, so neighbouring
patches can end up on both sides. Normalization uses training patches only.

Parameters, per-epoch metrics and two models (`best` validation loss and `last`
epoch) are logged to MLflow. Models are logged when training ends, so an
interrupted job has metrics but no model.

Runs go to `runs/mlflow/mlflow.db` and artifacts to `mlartifacts/`, both in the
repository, unless `MLFLOW_TRACKING_URI` is set. Browse them by running
`bash scripts/jobs/mlfow_server_cmd.sh` from the repository root.

## Using a trained model

The run ID is printed by `train-rfcm` and shown in the MLflow UI. Loading does
not need the server.

```python
import xarray as xr

from cnn_approach.model import load_model
from cnn_approach.predict import predict

model = load_model("<run_id>")              # or load_model("<run_id>", "last")
ds = xr.open_zarr("path/to/store.zarr")
membership = predict(model, ds.Sv)          # lazy (cluster, ping_time, depth)

membership.sel(ping_time="2015-10-06").compute()
membership.to_zarr("membership.zarr")       # whole survey, chunk by chunk
```

Pixels where any channel is not finite come out as NaN. To apply a `valid` mask,
pass `ds.Sv.where(ds.valid)`.

## Tests

```sh
uv run --extra test pytest
```
