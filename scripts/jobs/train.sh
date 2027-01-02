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

data="${DATA_STORE:-${HOME}/Data/These_Gaspard/tapioca/abracos/a1/acoustic/EI002_3pings1m/120kHz250m/Echointegration.zarr}"

# loss, model and training settings; comments must stay outside the continued command
uv run train-rfcm --store "$data" \
  --frequencies-hz 38e3 70e3 120e3 \
  --patch-pings 256 \
  --patch-depth 256 \
  --train-fraction 0.8 \
  --max-gap-seconds 300 \
  --shift-size-pct 10 \
  --center-mode global \
  --spatial-weight 100 \
  --clusters 8 \
  --hidden-channels 32 \
  --epochs 200 \
  --batch-size 32 \
  --learning-rate 0.001 \
  "$@"
