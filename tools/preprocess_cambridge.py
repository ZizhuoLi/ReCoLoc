"""Preprocess a Cambridge Landmarks scene, following STDLoc (Huang et al., 2025).

Images are contrast equalized and undistorted, and Mask2Former provides masks of dynamic
objects and sky. Requires OpenCV, detectron2 and Mask2Former, see README.md.
"""
import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
MASK2FORMER = ROOT / "third_party/Mask2Former"
sys.path[:0] = [str(ROOT), str(MASK2FORMER)]
from detectron2.config import get_cfg  # noqa: E402
from detectron2.engine import DefaultPredictor  # noqa: E402
from detectron2.projects.deeplab import add_deeplab_config  # noqa: E402
from mask2former import add_maskformer2_config  # noqa: E402

from recoloc import colmap  # noqa: E402

SKY = 119  # category of the COCO panoptic model


def load_predictor():
    config = get_cfg()
    add_deeplab_config(config)
    add_maskformer2_config(config)
    config.merge_from_file(str(
        MASK2FORMER / "configs/coco/panoptic-segmentation/swin/maskformer2_swin_large_IN21k_384_bs16_100ep.yaml"))
    config.MODEL.WEIGHTS = str(ROOT / "weights/mask2former_swin_large_coco_panoptic.pkl")
    config.MODEL.MASK_FORMER.TEST.SEMANTIC_ON = False
    config.MODEL.MASK_FORMER.TEST.INSTANCE_ON = False
    config.MODEL.MASK_FORMER.TEST.PANOPTIC_ON = True
    return DefaultPredictor(config)


def segment(predictor, image):
    """Masks of static content and of non-sky pixels of a BGR image."""
    segments, infos = predictor(image)["panoptic_seg"]
    static = torch.ones_like(segments, dtype=torch.bool)
    not_sky = torch.ones_like(static)
    for info in infos:
        if info["isthing"]:
            static[segments == info["id"]] = False
        if info["category_id"] == SKY:
            not_sky[segments == info["id"]] = False
    return static.cpu(), not_sky.cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="scene directory with the images and sparse/0")
    parser.add_argument("--longest_edge", type=int, default=640, help="resolution of the masks")
    args = parser.parse_args()
    cameras = colmap.read_cameras(args.scene / "sparse/0/cameras.bin")
    images = colmap.read_images(args.scene / "sparse/0/images.bin")
    predictor = load_predictor()
    equalizer = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    masks = {}
    for entry in tqdm(images, desc=args.scene.name):
        focal, cx, cy, radial = cameras[entry.camera_id].params
        intrinsics = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]], dtype=np.float32)
        image = cv2.imread(str(args.scene / entry.name))
        image = cv2.merge([equalizer.apply(channel) for channel in cv2.split(image)])
        image = cv2.undistort(image, intrinsics, np.array([radial, 0, 0, 0], dtype=np.float32))
        output = args.scene / "processed" / entry.name
        output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output), image)

        height, width = image.shape[:2]
        factor = args.longest_edge / max(height, width)
        size = (int(height * factor), int(width * factor))
        pixels = torch.from_numpy(image).permute(2, 0, 1)[None].float()
        inside = (pixels.amax(1, keepdim=True) > 0).float()
        pixels = F.interpolate(pixels, size=size, mode="bilinear", align_corners=False)[0]
        inside = F.interpolate(inside, size=size, mode="bilinear", align_corners=False)[0, 0] > 0.5
        masks[entry.name] = (*segment(predictor, pixels.permute(1, 2, 0).numpy()), inside)
    with open(args.scene / "processed/masks.pkl", "wb") as f:
        pickle.dump(masks, f)


if __name__ == "__main__":
    main()
