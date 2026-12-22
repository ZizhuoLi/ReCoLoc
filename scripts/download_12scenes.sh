#!/usr/bin/env bash
# Download 12-Scenes and the SfM pseudo ground truth of Brachmann et al. (ICCV 2021).
set -euo pipefail
cd "$(dirname "$0")/.."
root=datasets/12scenes
mkdir -p "$root"
for group in apt1 apt2 office1 office2; do
  wget -c -P "$root" "http://graphics.stanford.edu/projects/reloc/data/$group.zip"
  # Some versions of unzip reject the header of office1.zip.
  python -m zipfile -e "$root/$group.zip" "$root"
done
gdown 1u5du-cYp3J3-BfybZVkhvgv0PPua8tud -O "$root/12scenes_reference_models.zip"
unzip -q -n "$root/12scenes_reference_models.zip" -d "$root"
