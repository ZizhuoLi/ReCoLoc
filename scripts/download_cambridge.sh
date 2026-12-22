#!/usr/bin/env bash
# Download Cambridge Landmarks and prepare it. Requires Mask2Former, see README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
root=datasets/cambridge
mkdir -p "$root" weights
wget -c -O weights/mask2former_swin_large_coco_panoptic.pkl \
  https://dl.fbaipublicfiles.com/maskformer/mask2former/coco/panoptic/maskformer2_swin_large_IN21k_384_bs16_100ep/model_final_f07440.pkl
echo "402e8d701a5405655bc80f406a1f541ef108b9800c8c50c0ea411eadca9e37eb  weights/mask2former_swin_large_coco_panoptic.pkl" | sha256sum --check
api=https://api.repository.cam.ac.uk/server/api/core/bitstreams
while read -r scene id md5; do
  wget -c -O "$root/$scene.zip" "$api/$id/content"
  echo "$md5  $root/$scene.zip" | md5sum --check
  unzip -q -n "$root/$scene.zip" -d "$root"
  python tools/nvm_to_colmap.py "$root/$scene"
  python tools/preprocess_cambridge.py "$root/$scene" < /dev/null
done <<'SCENES'
GreatCourt bceda7ac-e51c-40ca-b9d7-d758d40cdcf4 95c35929d9194baed37a5adb5e5f40d1
KingsCollege 1cd2b04b-ada9-4841-8023-8207f1f3519b 6639105c5edb2de826b29fa87975c305
OldHospital ae577bfb-bdce-488c-8ce6-3765eabe420e 882ecbf7a89d4c0c72d21fe744b74f63
ShopFacade 4e5c67dd-9497-4a1d-add4-fd0e00bcb8cb c786c0c12a83a439ae430d68cc18b0dc
StMarysChurch 2559ba20-c4d1-4295-b77f-183f580dbc56 69c896779a7f909638ff5e519e2d2a7a
SCENES
