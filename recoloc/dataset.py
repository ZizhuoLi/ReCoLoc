"""Posed images of one scene, split into mapping and query views."""
import io
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import colmap


@dataclass
class View:
    name: str
    path: Path
    width: int
    height: int
    fx: float
    fy: float
    w2c: np.ndarray  # [4, 4], world to camera

    def intrinsics(self, width=None, height=None):
        """Pinhole matrix with a centered principal point, optionally for a resized image."""
        width, height = width or self.width, height or self.height
        return np.array([[self.fx * width / self.width, 0, width / 2],
                         [0, self.fy * height / self.height, height / 2],
                         [0, 0, 1]], dtype=np.float32)

    @property
    def center(self):
        return -self.w2c[:3, :3].T @ self.w2c[:3, 3]

    def load(self):
        """Read the RGB image as an uint8 tensor [3, H, W]."""
        with Image.open(self.path) as image:
            pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
        assert pixels.shape[1:] == (self.height, self.width), f"{self.path} does not match its camera"
        return pixels.contiguous()


class _CPUUnpickler(pickle.Unpickler):
    """Load tensors on the CPU regardless of the device they were saved from."""

    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda data: torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


class SceneData:
    def __init__(self, config, scene):
        paths = {key: Path(value.format(scene=scene)) for key, value in config.paths.items()}
        self.output = paths["output"]
        self.sfm = paths["sfm"]
        cameras = colmap.read_cameras(self.sfm / "cameras.bin")
        images = colmap.read_images(self.sfm / "images.bin")
        lines = paths["test_list"].read_text().splitlines()
        test_names = {line.split()[0] for line in lines if line.strip() and not line.startswith("#")}

        self.mapping, self.query = [], []
        for image in sorted(images, key=lambda image: image.name):
            camera = cameras[image.camera_id]
            fx = camera.params[0]
            fy = fx if camera.model.startswith("SIMPLE_") else camera.params[1]
            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :3] = colmap.qvec_to_rotation(image.qvec)
            w2c[:3, 3] = image.tvec
            view = View(image.name, paths["images"] / image.name, camera.width, camera.height, fx, fy, w2c)
            (self.query if image.name in test_names else self.mapping).append(view)

        self.masks = None
        if "masks" in paths:
            with open(paths["masks"], "rb") as f:
                self.masks = _CPUUnpickler(f).load()

    def masks_for(self, view, size, device="cuda"):
        """Boolean masks [H, W] of static content and of non-sky pixels."""
        static, not_sky, inside = self.masks[view.name]
        masks = torch.stack([static, not_sky, inside]).float()[None]
        if masks.shape[-2:] != tuple(size):
            masks = F.interpolate(masks, size=size, mode="nearest")
        static, not_sky, inside = masks[0].bool().to(device)
        return static & inside, not_sky

    def image(self, view, device="cuda"):
        """Image [3, H, W] in [0, 1] with dynamic objects, borders and sky set to zero."""
        image = (view.load() / 255.0).to(device)
        if self.masks is not None:
            static, not_sky = self.masks_for(view, image.shape[-2:], device)
            image = image * (static & not_sky)
        return image
