#!/bin/bash

#SBATCH --job-name=train-rfcm
#SBATCH --output=output/jobs/job_%j.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -c 1

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
uv sync --extra jupyterlab

data="${DATA_STORE:-${HOME}/Data/These_Gaspard/tapioca/abracos/a1/acoustic/EI002_3pings1m/Echointegration.zarr}"

uv run train-rfcm --store "$data" \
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
  --max-gap-seconds 300 \
  --shift-size-pct 10 \
  "$@"
