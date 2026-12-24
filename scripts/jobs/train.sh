#!/bin/bash

#SBATCH --job-name=train-rfcm     # Job name
#SBATCH --output=job_%j.out       # Standard output and error log
#SBATCH --partition=gpu           # GPU partition (cpu partition's QOS allows no GPUs)
#SBATCH --gres=gpu:1              # Number of GPUs
#SBATCH --mem=16G                 # Memory allocation (provisional; tune with reportseff)
#SBATCH -c 1                      # Number of CPU cores

set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

uv sync --extra jupyterlab

export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
if ! curl -fsS "$MLFLOW_TRACKING_URI/health" >/dev/null; then
  printf 'MLflow server not reachable at %s. Start it from a JupyterLab terminal: mlflow server --backend-store-uri runs/mlflow --host 127.0.0.1 --port 5000\n' "$MLFLOW_TRACKING_URI" >&2
  exit 1
fi

data="${DATA_STORE:-${HOME}/Data/These_Gaspard/tapioca/abracos/a1/acoustic/EI002_3pings1m/Echointegration.zarr}"
if [[ ! -d "$data" ]]; then
  printf 'Input Zarr store not found: %s\n' "$data" >&2
  exit 1
fi

mkdir -p "$root/output"
run_dir="$(mktemp -d "$root/output/real-data.XXXXXX")"
printf 'Output directory: %s\n' "$run_dir"

uv run train-rfcm --input-store "$data" \
  --output "$run_dir/training" \
  --center-mode global \
  --clusters 8 \
  --hidden-channels 32 \
  --patch-pings 256 \
  --patch-depth 128 \
  --epochs 10 \
  --batch-size 16 \
  --learning-rate 0.0003 \
  --spatial-weight 1 \
  --train-fraction 0.8 \
  --buffer-hours 24 \
  --max-gap-seconds 300 \
  --shift-size-pct 10
