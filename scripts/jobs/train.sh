#!/bin/bash

#SBATCH --job-name=train-rfcm
#SBATCH --output=job_%j.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -c 1

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
uv sync --extra jupyterlab

export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
curl -fsS "$MLFLOW_TRACKING_URI/health" >/dev/null || {
  echo "MLflow server not reachable at $MLFLOW_TRACKING_URI. Start it from the JupyterLab console." >&2
  exit 1
}

data="${DATA_STORE:-${HOME}/Data/These_Gaspard/tapioca/abracos/a1/acoustic/EI002_3pings1m/Echointegration.zarr}"

mkdir -p output
run_dir="$(mktemp -d output/real-data.XXXXXX)"
echo "Output directory: $run_dir"

uv run train-rfcm --input-store "$data" \
  --output "$run_dir/training" \
  --center-mode global \
  --clusters 8 \
  --hidden-channels 32 \
  --patch-pings 256 \
  --patch-depth 128 \
  --epochs 100 \
  --batch-size 32 \
  --learning-rate 0.0003 \
  --spatial-weight 10 \
  --train-fraction 0.8 \
  --buffer-hours 24 \
  --max-gap-seconds 300 \
  --shift-size-pct 10
