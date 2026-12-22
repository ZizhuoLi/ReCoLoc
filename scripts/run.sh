#!/usr/bin/env bash
# Run the full pipeline on a dataset: scripts/run.sh {7scenes,12scenes,cambridge} [scene ...]
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -eq 0 ]; then
  echo "usage: scripts/run.sh {7scenes,12scenes,cambridge} [scene ...]" >&2
  exit 1
fi
config=configs/$1.yaml
scenes=(${@:2})
options=(--config "$config" ${scenes[@]:+--scenes "${scenes[@]}"})
python reconstruct.py "${options[@]}"
python build_map.py "${options[@]}"
for variant in "" "--tiny"; do
  python localize.py "${options[@]}" $variant
  if [ "$1" != cambridge ]; then python refine.py "${options[@]}" $variant; fi
done
python summarize.py "${options[@]}"
