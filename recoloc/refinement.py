"""Pose refinement by matching the query to a rendering with EDM (Section 3.5)."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from .pose import solve_pnp

ROOT = Path(__file__).resolve().parents[1]
EDM = ROOT / "third_party/EDM"
EDM_WEIGHTS = ROOT / "weights/edm_outdoor.ckpt"


def load_edm(weights=EDM_WEIGHTS):
    """EDM with its official settings for indoor images at 640 x 480."""
    if not (EDM / "src").exists():
        raise FileNotFoundError("EDM is missing, run: git submodule update --init third_party/EDM")
    if not Path(weights).exists():
        raise FileNotFoundError(f"{weights} is missing, run scripts/download_weights.sh")
    sys.path.insert(0, str(EDM))
    from src.config.default import get_cfg_defaults
    from src.edm.edm import EDM as Matcher

    def lower(node):
        return {key.lower(): lower(value) for key, value in node.items()} if isinstance(node, dict) else node

    config = get_cfg_defaults()
    config.merge_from_file(str(EDM / "configs/edm/indoor/edm_base.py"))
    config.merge_from_file(str(EDM / "configs/data/scannet_test_1500.py"))
    matcher = Matcher(lower(config)["edm"])
    matcher.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False)["state_dict"])
    return matcher.cuda().eval()


class Refiner:
    def __init__(self, gaussians, matcher, config, background):
        self.gaussians, self.matcher, self.config = gaussians, matcher, config
        self.background = torch.full((3,), background, device="cuda")
        self.luminance = torch.tensor([0.299, 0.587, 0.114], device="cuda").view(3, 1, 1)

    def resize(self, image):
        size = (self.config.height, self.config.width)
        if image.shape[-2:] == size:
            return image
        return F.interpolate(image[None], size=size, mode="bilinear", align_corners=False, antialias=True)[0]

    def _gray(self, image):
        return (image * self.luminance).sum(0)[None, None]

    @torch.no_grad()
    def step(self, image, intrinsics, pose):
        """Refine a pose [4, 4] once; returns the input pose if too few inliers support an update."""
        width, height = self.config.width, self.config.height
        w2c, camera = torch.from_numpy(pose).cuda(), torch.from_numpy(intrinsics).cuda()
        rendered, depth = self.gaussians.render(w2c, camera, width, height, self.background)
        data = dict(image0=self._gray(image), image1=self._gray(rendered.clamp(0, 1)))
        self.matcher(data)
        query, reference = data["mkpts0_f"], data["mkpts1_f"]

        size = query.new_tensor([width, height])
        keep = ((query >= 0) & (query < size) & (reference >= 0) & (reference < size)).all(-1)
        query, reference = query[keep], reference[keep]
        column, row = reference.long().unbind(-1)
        distance = depth[row, column]
        keep = torch.isfinite(distance) & (distance > 0)
        query, reference, distance = query[keep], reference[keep], distance[keep]

        # Lift the rendered match locations to world points with their expected depth.
        rays = torch.cat([reference + 0.5, torch.ones_like(reference[:, :1])], -1)
        points = (torch.linalg.inv(camera) @ rays.T) * distance
        points = (torch.linalg.inv(w2c) @ torch.cat([points, torch.ones_like(points[:1])], 0)).T[:, :3]
        keep = torch.isfinite(points).all(-1)
        pixels = (query[keep] + 0.5).cpu().numpy()
        refined, inliers = solve_pnp(pixels, points[keep].cpu().numpy(), intrinsics, self.config)
        return refined if inliers >= self.config.min_inliers else pose

    def refine(self, image, intrinsics, pose):
        image = self.resize(image)
        for _ in range(self.config.iterations):
            pose = self.step(image, intrinsics, pose)
        return pose
