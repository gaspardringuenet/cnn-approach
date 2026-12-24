#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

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
