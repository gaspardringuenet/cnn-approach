#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

data="${HOME}/Data/tapioca/abracos/a1/acoustic/EI002_3pings1m/Echointegration.zarr"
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

uv run infer-rfcm "$run_dir/training/checkpoint.pt" \
  --input-store "$data" \
  --output "$run_dir/validation-products" \
  --overlap-fraction 0.5 \
  --threshold 0.5 \
  --minimum-region-pixels 100

uv run inspect-rfcm "$run_dir/training/checkpoint.pt" \
  --output "$run_dir/validation-inspection" \
  --patches 0 1

printf 'Completed: %s\n' "$run_dir"
