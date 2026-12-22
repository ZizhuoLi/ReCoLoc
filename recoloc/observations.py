"""Ray-guided observation construction from the mapping views (Section 3.2)."""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


@dataclass
class Observations:
    """Keypoints of all mapping views and their associations with Gaussian regions."""

    descriptors: torch.Tensor   # [K, D], unit descriptors, memory-mapped
    pixels: torch.Tensor        # [K, 2], keypoint positions
    view: torch.Tensor          # [K], mapping view of each keypoint
    region: torch.Tensor        # [E], Gaussian index of each association
    keypoint: torch.Tensor      # [E], keypoint index of each association
    coordinate: torch.Tensor    # [E, 3], local coordinate xi in the Gaussian frame
    weight: torch.Tensor        # [E], rendering contribution w
    w2c: torch.Tensor           # [V, 4, 4]
    intrinsics: torch.Tensor    # [V, 3, 3]

    @property
    def num_views(self):
        return len(self.w2c)


def max_density_coordinates(pixels, view_w2c, center, intrinsics, means, scales, rotations):
    """Point of maximum Gaussian density on each keypoint ray, in local coordinates (Eq. 3)."""
    homogeneous = torch.cat([pixels, torch.ones_like(pixels[:, :1])], dim=-1)
    bearings = F.normalize(torch.linalg.solve(intrinsics, homogeneous.T).T, dim=-1) @ view_w2c[:3, :3]
    origin = torch.einsum("ni,nij->nj", center - means, rotations) / scales
    direction = torch.einsum("ni,nij->nj", bearings, rotations) / scales
    distance = -(origin * direction).sum(-1) / direction.square().sum(-1).clamp_min(1e-12)
    return origin + distance[:, None] * direction


@torch.no_grad()
def collect_observations(scene, gaussians, extractor, config, cache_path):
    """Associate mapping keypoints with the Gaussians that render their pixels.

    Descriptors are written to ``cache_path`` because large scenes do not fit in memory.
    """
    capacity = len(scene.mapping) * config.num_keypoints
    descriptors = np.lib.format.open_memmap(
        cache_path, mode="w+", dtype=np.float32, shape=(capacity, extractor.dim))
    fields = {name: [] for name in ("pixels", "view", "region", "keypoint", "coordinate", "weight")}
    total = 0
    for index, view in enumerate(tqdm(scene.mapping, desc="Observations")):
        keypoints, features = extractor(scene.image(view))
        w2c, intrinsics = torch.from_numpy(view.w2c).cuda(), torch.from_numpy(view.intrinsics()).cuda()
        region, keypoint, weight = gaussians.contributions(w2c, intrinsics, view.width, view.height, keypoints)
        keep = weight >= config.min_contribution
        region, keypoint, weight = region[keep], keypoint[keep], weight[keep]

        pixels = keypoints + 0.5
        means, scales = gaussians.means[region], gaussians.scales[region].clamp_min(1e-8)
        # Camera center computed as in 3DGS, whose rounding the published maps share.
        center = torch.linalg.inv(torch.from_numpy(view.w2c.T))[3, :3].cuda()
        local = max_density_coordinates(
            pixels[keypoint], w2c, center, intrinsics, means, scales, gaussians.rotations[region])
        world = means + torch.einsum("ni,nji->nj", local * scales, gaussians.rotations[region])
        depth = (world @ w2c[:3, :3].T + w2c[:3, 3])[:, 2]
        coordinate = local.gather(1, gaussians.axes[region])
        keep = torch.isfinite(coordinate).all(-1) & (depth > 0) & (coordinate.norm(dim=-1) <= config.radius)

        descriptors[total:total + len(features)] = features.cpu().numpy()
        fields["pixels"].append(pixels.cpu())
        fields["view"].append(torch.full((len(features),), index))
        fields["region"].append(region[keep].cpu())
        fields["keypoint"].append(keypoint[keep].cpu() + total)
        fields["coordinate"].append(coordinate[keep].cpu())
        fields["weight"].append(weight[keep].cpu())
        total += len(features)
    descriptors.flush()
    return Observations(
        descriptors=torch.from_numpy(descriptors)[:total],
        w2c=torch.from_numpy(np.stack([view.w2c for view in scene.mapping])),
        intrinsics=torch.from_numpy(np.stack([view.intrinsics() for view in scene.mapping])),
        **{name: torch.cat(parts) for name, parts in fields.items()})
