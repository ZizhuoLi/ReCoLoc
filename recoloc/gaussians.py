"""Trained RGB 3DGS scenes: loading, rendering and per-pixel contributions."""
import torch
import torch.nn.functional as F
import numpy as np
from gsplat import rasterization, rasterize_to_indices_in_range
from plyfile import PlyData


def quaternion_to_matrix(quaternions):
    """Convert quaternions with the real part first to rotation matrices, as in PyTorch3D."""
    r, i, j, k = quaternions.unbind(-1)
    s = 2.0 / (quaternions * quaternions).sum(-1)
    return torch.stack([
        1 - s * (j * j + k * k), s * (i * j - k * r), s * (i * k + j * r),
        s * (i * j + k * r), 1 - s * (i * i + k * k), s * (j * k - i * r),
        s * (i * k - j * r), s * (j * k + i * r), 1 - s * (i * i + j * j)], dim=-1).reshape(-1, 3, 3)


class Gaussians:
    """Gaussian primitives with activated parameters.

    ``bases`` holds the scaled principal axes H = R diag(s), longest axis first, so that
    a local coordinate xi maps to the world point mean + H xi.
    """

    def __init__(self, ply_path, device="cuda"):
        vertex = PlyData.read(str(ply_path))["vertex"]
        names = [p.name for p in vertex.properties]

        def read(prefix):
            fields = sorted((n for n in names if n.startswith(prefix)), key=lambda n: int(n.split("_")[-1]))
            return tensor(fields)

        def tensor(fields):
            return torch.tensor(np.stack([vertex[f] for f in fields], -1), dtype=torch.float32, device=device)

        self.means = tensor(["x", "y", "z"])
        self.scales = read("scale_").exp()
        self.quaternions = F.normalize(read("rot_"), dim=-1)
        self.opacities = tensor(["opacity"])[:, 0].sigmoid()
        self.harmonics = read("f_dc_")[:, None]
        if any(name.startswith("f_rest_") for name in names):
            rest = read("f_rest_").reshape(len(self.means), 3, -1).transpose(1, 2)
            self.harmonics = torch.cat([self.harmonics, rest], dim=1).contiguous()
        self.sh_degree = int(self.harmonics.shape[1] ** 0.5) - 1

        self.rotations = quaternion_to_matrix(self.quaternions)
        self.axes = self.scales.argsort(-1, descending=True)
        axes = self.axes[:, None].expand(-1, 3, -1)
        self.bases = self.rotations.gather(2, axes) * self.scales.gather(1, self.axes)[:, None]

    def __len__(self):
        return len(self.means)

    @torch.no_grad()
    def render(self, w2c, intrinsics, width, height, background):
        """Render RGB [3, H, W] and expected depth [H, W] in a camera."""
        output, _, _ = rasterization(
            self.means, self.quaternions, self.scales, self.opacities, self.harmonics,
            w2c[None], intrinsics[None], width, height, near_plane=0.01, far_plane=10000,
            sh_degree=self.sh_degree, packed=False, backgrounds=background[None],
            render_mode="RGB+ED", rasterize_mode="antialiased")
        return output[0, ..., :3].permute(2, 0, 1), output[0, ..., 3]

    @torch.no_grad()
    def contributions(self, w2c, intrinsics, width, height, keypoints):
        """Rendering contributions of all Gaussians at the pixels of the keypoints (Eq. 2).

        Returns Gaussian indices, keypoint indices and weights w = alpha * transmittance.
        """
        _, _, info = rasterization(
            self.means, self.quaternions, self.scales, self.opacities, self.means.new_ones(len(self), 1),
            w2c[None], intrinsics[None], width, height, packed=False)
        means2d, conics = info["means2d"].reshape(-1, 2), info["conics"].reshape(-1, 3)
        opacities, depths = info["opacities"].reshape(-1), info["depths"].reshape(-1)

        xy = keypoints.floor().long()
        keypoint_pixels = xy[:, 1] * width + xy[:, 0]
        keypoint_at = torch.full((height * width,), -1, dtype=torch.long, device=keypoints.device)
        keypoint_at[keypoint_pixels] = torch.arange(len(keypoints), device=keypoints.device)
        # Pixels without transmittance are skipped, which restricts the search to keypoints.
        active = torch.zeros(1, height, width, device=keypoints.device)
        active.view(-1)[keypoint_pixels] = 1.0
        ids, pixels, _ = rasterize_to_indices_in_range(
            0, 1_000_000_000, active, info["means2d"], info["conics"], info["opacities"], width, height,
            info["tile_size"], info["isect_offsets"], info["flatten_ids"])

        # Sort the intersections by pixel, then front to back.
        order = torch.argsort(depths[ids], stable=True)
        order = order[torch.argsort(pixels[order], stable=True)]
        ids, pixels = ids[order], pixels[order]

        centers = torch.stack([pixels % width, torch.div(pixels, width, rounding_mode="floor")], -1) + 0.5
        delta, conic = centers - means2d[ids], conics[ids]
        exponent = (0.5 * (conic[:, 0] * delta[:, 0].square() + conic[:, 2] * delta[:, 1].square())
                    + conic[:, 1] * delta[:, 0] * delta[:, 1])
        alpha = (opacities[ids] * torch.exp(-exponent.clamp_min(0.0))).clamp(0.0, 0.999).double()

        # Transmittance is a product over the preceding Gaussians of the same pixel. It is
        # accumulated in double precision as one running sum of logarithms over all pixels.
        log_survival = torch.cat([alpha.new_zeros(1), torch.log1p(-alpha).cumsum(0)])
        position = torch.arange(len(pixels), device=pixels.device)
        is_first = torch.ones_like(pixels, dtype=torch.bool)
        is_first[1:] = pixels[1:] != pixels[:-1]
        first = torch.cummax(torch.where(is_first, position, 0), dim=0).values
        weights = alpha * torch.exp(log_survival[position] - log_survival[first])
        return ids, keypoint_at[pixels], weights.float()
