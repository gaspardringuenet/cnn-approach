#!/usr/bin/env bash

#SBATCH --job-name=train-rfcm     # Job name
#SBATCH --output=job_%j.out       # Standard output and error log
#SBATCH --gres=gpu:1              # Number of GPUs
#SBATCH --mem=4G                  # Memory allocation (4 GB)
#SBATCH -c 1                      # Number of CPU cores

set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
if ! curl -fsS "$MLFLOW_TRACKING_URI/health" >/dev/null; then
  printf 'MLflow server not reachable at %s. Start it from a JupyterLab terminal: mlflow server --backend-store-uri runs/mlflow --host 127.0.0.1 --port 5000\n' "$MLFLOW_TRACKING_URI" >&2
  exit 1
fi

mkdir -p "$root/output"
run_dir="$(mktemp -d "$root/output/synthetic.XXXXXX")"
printf 'Output directory: %s\n' "$run_dir"
mkdir "$run_dir/data"

uv run generate-synthetic "$run_dir/data/train.zarr" --seed 10
uv run generate-synthetic "$run_dir/data/validation.zarr" --seed 11

for mode in global patch; do
  mkdir "$run_dir/run-$mode"
  uv run train-rfcm --train "$run_dir/data/train.zarr" \
    --validation "$run_dir/data/validation.zarr" \
    --output "$run_dir/run-$mode/training" --center-mode "$mode"
  uv run inspect-rfcm "$run_dir/run-$mode/training/checkpoint.pt" \
    --output "$run_dir/run-$mode/inspection" --patches 0 1
done

printf 'Completed: %s\n' "$run_dir"
