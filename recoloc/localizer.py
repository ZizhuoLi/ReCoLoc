"""Direct 2D-3D matching and pose estimation (Section 3.5)."""
import torch

from .mapping import decode
from .pose import solve_pnp

try:
    from .tiny_kernel import TinyKernel
except ImportError:  # Triton is optional, see _match_tiny
    TinyKernel = None


class Localizer:
    """Localize images in a full or tiny ReCoLoc map."""

    def __init__(self, landmark_map, extractor, config, radius):
        self.map = {name: tensor.cuda() for name, tensor in landmark_map.items()}
        self.extractor, self.config, self.radius = extractor, config, radius
        self.tiny = "projection" in self.map
        self.kernel = None
        if self.tiny:
            self.map["projection"] = self.map["projection"].float()
            if TinyKernel is not None:
                self.kernel = TinyKernel(self.map, config.min_similarity, radius)
        else:
            self.map["decoder"] = self.map["decoder"].float()

    @torch.no_grad()
    def match(self, descriptors):
        """Retrieve a region and predict a 3D point for each unit descriptor [K, D].

        Returns landmark rows [K], a validity mask [K] and 3D points [K, 3].
        """
        if self.tiny:
            landmark, keep, points = self._match_tiny(descriptors @ self.map["projection"])
        else:
            similarity, landmark = (descriptors @ self.map["identity"].T).max(-1)
            points = decode(self.map, landmark, descriptors, self.radius)
            keep = similarity > self.config.min_similarity
        return landmark, keep & self.map["valid"][landmark], points

    def _match_tiny(self, query):
        if self.kernel is not None:
            return self.kernel(query)
        # Reference implementation of the fused kernel (Eq. 10).
        similarity, landmark = (query.half().float() @ self.map["identity"].T.float()).max(-1)
        slope = self.map["slope"][landmark].float() * self.map["scale"][landmark].float()
        local = self.map["bias"][landmark].float() + torch.einsum("nr,nrk->nk", query, slope)
        local = local * (self.radius / local.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.0)
        points = self.map["means"][landmark] + torch.einsum("nij,nj->ni", self.map["bases"][landmark], local)
        return landmark, similarity > self.config.min_similarity, points

    def localize(self, image, intrinsics):
        """Estimate the world-to-camera pose of an image [3, H, W] with values in [0, 1]."""
        keypoints, descriptors = self.extractor(image)
        _, keep, points = self.match(descriptors)
        pixels = (keypoints[keep] + 0.5).cpu().numpy()
        pose, inliers = solve_pnp(pixels, points[keep].cpu().numpy(), intrinsics, self.config)
        return dict(pose=pose, inliers=inliers, matches=len(pixels))
