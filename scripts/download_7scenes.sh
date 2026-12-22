#!/usr/bin/env bash
# Download 7-Scenes and the SfM pseudo ground truth of Brachmann et al. (ICCV 2021).
set -euo pipefail
cd "$(dirname "$0")/.."
root=datasets/7scenes
mkdir -p "$root"
for scene in chess fire heads office pumpkin redkitchen stairs; do
  wget -c -P "$root" "http://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/$scene.zip"
  unzip -q -n "$root/$scene.zip" -d "$root"
  for sequence in "$root/$scene"/*.zip; do unzip -q -n "$sequence" -d "$root/$scene"; done
done
gdown 1ATijcGCgK84NKB4Mho4_T-P7x8LSL80m -O "$root/7scenes_reference_models.zip"
unzip -q -n "$root/7scenes_reference_models.zip" -d "$root"
