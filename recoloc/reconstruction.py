#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
"""RGB 3DGS reconstruction (Appendix A.1).

Optimization and density control follow 3D Gaussian Splatting (Kerbl et al., 2023),
rendering uses gsplat, and the handling of masks follows STDLoc (Huang et al., 2025).
"""
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from tqdm import tqdm

from . import colmap
from .gaussians import quaternion_to_matrix

SH_C0 = 0.28209479177387814


def ssim(x, y, window_size=11, sigma=1.5):
    offsets = torch.arange(window_size, device=x.device) - window_size // 2
    kernel = torch.exp(-offsets.square() / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    window = (kernel[:, None] * kernel[None]).expand(3, 1, window_size, window_size)

    def blur(image):
        return F.conv2d(image[None], window, padding=window_size // 2, groups=3)

    mean_x, mean_y = blur(x), blur(y)
    var_x, var_y = blur(x * x) - mean_x**2, blur(y * y) - mean_y**2
    covariance = blur(x * y) - mean_x * mean_y
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mean_x * mean_y + c1) * (2 * covariance + c2))
            / ((mean_x**2 + mean_y**2 + c1) * (var_x + var_y + c2))).mean()


class TrainableGaussians:
    def __init__(self, xyz, rgb, extent, config):
        self.config, self.extent = config, extent
        neighbors = cKDTree(xyz).query(xyz, k=4)[0][:, 1:]
        spacing = np.sqrt(np.maximum((neighbors**2).mean(-1), 1e-7))
        count, num_rest = len(xyz), (config.sh_degree + 1) ** 2 - 1

        def tensor(value):
            return torch.tensor(value, dtype=torch.float32, device="cuda")

        rates = dict(xyz=config.position_lr_init * extent, f_dc=config.feature_lr, f_rest=config.feature_lr / 20,
                     opacity=config.opacity_lr, scale=config.scaling_lr, rot=config.rotation_lr)
        values = dict(
            xyz=tensor(xyz), f_dc=tensor((rgb / 255.0 - 0.5) / SH_C0)[:, None],
            f_rest=torch.zeros(count, num_rest, 3, device="cuda"),
            opacity=torch.full((count, 1), 0.1, device="cuda").logit(),
            scale=tensor(np.log(spacing))[:, None].repeat(1, 3),
            rot=tensor([1.0, 0.0, 0.0, 0.0]).repeat(count, 1))
        self.params = {name: torch.nn.Parameter(value) for name, value in values.items()}
        self.optimizer = torch.optim.Adam(
            [dict(params=[self.params[name]], lr=rates[name], name=name) for name in rates], lr=0.0, eps=1e-15)
        self.reset_statistics()

    def __len__(self):
        return len(self.params["xyz"])

    def reset_statistics(self):
        self.gradient_sum = torch.zeros(len(self), device="cuda")
        self.gradient_count = torch.zeros(len(self), device="cuda")

    def update_position_lr(self, iteration):
        progress = iteration / self.config.iterations
        start, end = np.log(self.config.position_lr_init), np.log(self.config.position_lr_final)
        self.optimizer.param_groups[0]["lr"] = np.exp(start + progress * (end - start)) * self.extent

    def render(self, view, longest_edge, sh_degree, background):
        factor = min(1.0, longest_edge / max(view.width, view.height))
        width, height = int(view.width * factor), int(view.height * factor)
        p = self.params
        image, _, info = rasterization(
            p["xyz"], F.normalize(p["rot"], dim=-1), p["scale"].exp(), p["opacity"][:, 0].sigmoid(),
            torch.cat([p["f_dc"], p["f_rest"]], dim=1), torch.from_numpy(view.w2c).cuda()[None],
            torch.from_numpy(view.intrinsics(width, height)).cuda()[None], width, height,
            near_plane=0.01, far_plane=10000, sh_degree=sh_degree, packed=False,
            backgrounds=background[None], rasterize_mode="antialiased")
        info["means2d"].retain_grad()
        return image[0].permute(2, 0, 1), info

    @torch.no_grad()
    def accumulate(self, info):
        """Accumulate the screen-space position gradients of visible Gaussians."""
        gradient = info["means2d"].grad[0] * info["means2d"].new_tensor([info["width"], info["height"]]) * 0.5
        visible = info["radii"].reshape(len(self), -1)[:, 0] > 0
        self.gradient_sum[visible] += gradient[visible].norm(dim=-1)
        self.gradient_count[visible] += 1

    def _replace(self, transform, names=None):
        """Apply ``transform(name, value, is_state)`` to parameters and their Adam moments."""
        for group in self.optimizer.param_groups:
            name, old = group["name"], group["params"][0]
            if names is not None and name not in names:
                continue
            state = self.optimizer.state.pop(old, None)
            new = torch.nn.Parameter(transform(name, old.data, False))
            if state is not None:
                for key in ("exp_avg", "exp_avg_sq"):
                    state[key] = transform(name, state[key], True)
                self.optimizer.state[new] = state
            group["params"][0] = self.params[name] = new

    def _append(self, new):
        self._replace(lambda name, value, is_state: torch.cat(
            [value, torch.zeros_like(new[name]) if is_state else new[name]]))

    @torch.no_grad()
    def densify_and_prune(self, prune_large):
        gradient = torch.nan_to_num(self.gradient_sum / self.gradient_count, nan=0.0)
        threshold, size = self.config.densify_grad_threshold, self.config.percent_dense * self.extent

        # Clone small Gaussians in under-reconstructed regions.
        clone = (gradient >= threshold) & (self.params["scale"].exp().amax(1) <= size)
        self._append({name: value[clone] for name, value in self.params.items()})

        # Split large Gaussians into two samples of themselves.
        gradient = torch.cat([gradient, gradient.new_zeros(int(clone.sum()))])
        split = (gradient >= threshold) & (self.params["scale"].exp().amax(1) > size)
        new = {name: torch.cat([value[split]] * 2) for name, value in self.params.items()}
        scale = new["scale"].exp()
        offset = torch.normal(torch.zeros_like(scale), scale)
        rotation = quaternion_to_matrix(F.normalize(new["rot"], dim=-1))
        new["xyz"] = new["xyz"] + torch.einsum("nij,nj->ni", rotation, offset)
        new["scale"] = (scale / 1.6).log()
        self._append(new)

        remove = torch.cat([split, split.new_zeros(len(self) - len(split))])
        remove |= self.params["opacity"][:, 0].sigmoid() < self.config.min_opacity
        if prune_large:
            remove |= self.params["scale"].exp().amax(1) > 0.1 * self.extent
        self._replace(lambda name, value, is_state: value[~remove])
        self.reset_statistics()

    @torch.no_grad()
    def reset_opacity(self):
        def transform(name, value, is_state):
            return torch.zeros_like(value) if is_state else value.sigmoid().clamp(max=0.01).logit()

        self._replace(transform, names=["opacity"])

    def save(self, path):
        """Write the scene in the PLY format of 3DGS."""
        p = {name: value.detach().cpu().numpy() for name, value in self.params.items()}
        columns = dict(zip("xyz", p["xyz"].T), nx=0, ny=0, nz=0)
        columns.update({f"f_dc_{i}": c for i, c in enumerate(p["f_dc"][:, 0].T)})
        rest = p["f_rest"].transpose(0, 2, 1).reshape(len(self), -1)
        columns.update({f"f_rest_{i}": c for i, c in enumerate(rest.T)}, opacity=p["opacity"][:, 0])
        columns.update({f"scale_{i}": c for i, c in enumerate(p["scale"].T)})
        columns.update({f"rot_{i}": c for i, c in enumerate(p["rot"].T)})
        vertex = np.zeros(len(self), dtype=[(name, "f4") for name in columns])
        for name, column in columns.items():
            vertex[name] = column
        PlyData([PlyElement.describe(vertex, "vertex")]).write(str(path))


def reconstruct(scene, config, path):
    """Train an RGB 3DGS on the mapping views and save it to ``path``."""
    centers = np.stack([view.center for view in scene.mapping])
    extent = 1.1 * float(np.linalg.norm(centers - centers.mean(0), axis=1).max())
    gaussians = TrainableGaussians(*colmap.read_points(scene.sfm / "points3D.bin"), extent, config)
    print(f"Training on {len(scene.mapping)} views from {len(gaussians)} points")
    with ThreadPoolExecutor(8) as pool:
        images = list(tqdm(pool.map(lambda view: view.load(), scene.mapping), "Images", len(scene.mapping)))
    background = torch.full((3,), float(config.white_background), device="cuda")

    queue = []
    progress = tqdm(range(1, config.iterations + 1), desc="3DGS")
    for iteration in progress:
        gaussians.update_position_lr(iteration)
        if not queue:
            queue = random.sample(range(len(images)), len(images))
        index = queue.pop()
        view = scene.mapping[index]
        sh_degree = min(iteration // 1000, config.sh_degree)
        rendered, info = gaussians.render(view, config.longest_edge, sh_degree, background)

        target = images[index].cuda() / 255.0
        if target.shape != rendered.shape:
            target = F.interpolate(target[None], size=rendered.shape[1:], mode="bilinear", align_corners=False)[0]
        if scene.masks is not None:
            static, not_sky = scene.masks_for(view, rendered.shape[1:])
            rendered, target = rendered * static, target * static
            target = torch.where(not_sky, target, float(config.white_background))
        loss = ((1 - config.lambda_dssim) * (rendered - target).abs().mean()
                + config.lambda_dssim * (1 - ssim(rendered, target)))
        loss.backward()

        if iteration < config.densify_until:
            gaussians.accumulate(info)
            if iteration > config.densify_from and iteration % config.densify_interval == 0:
                gaussians.densify_and_prune(prune_large=iteration > config.opacity_reset_interval)
            if iteration % config.opacity_reset_interval == 0 or (
                    config.white_background and iteration == config.densify_from):
                gaussians.reset_opacity()
        gaussians.optimizer.step()
        gaussians.optimizer.zero_grad(set_to_none=True)
        if iteration % 100 == 0:
            progress.set_postfix(loss=f"{loss.item():.4f}", gaussians=len(gaussians))
    gaussians.save(path)
