#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  printf 'Usage: %s CHECKPOINT NEW_OUTPUT_DIRECTORY\n' "$0" >&2
  exit 2
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
checkpoint="$(cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")"
output="$2"
mkdir -- "$output"
output="$(cd -- "$output" && pwd)"
cd "$root"

uv run infer-rfcm "$checkpoint" --scope full --output "$output/products"
uv run plot-regions "$output/products" --output "$output/plots"
