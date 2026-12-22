#!/usr/bin/env bash
# Download the pretrained SuperPoint and EDM weights.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p weights
wget -c -O weights/superpoint_v1.pth \
  https://github.com/magicleap/SuperPointPretrainedNetwork/raw/master/superpoint_v1.pth
wget -c -O weights/edm_outdoor.ckpt \
  https://huggingface.co/spaces/xi-li/EDM/resolve/main/weights/edm_outdoor.ckpt
sha256sum --check <<'SUMS'
52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e  weights/superpoint_v1.pth
f686bebdd9705bf6918621a1a83695f83d698cbd8c3eed932847fe3678d13a97  weights/edm_outdoor.ckpt
SUMS
