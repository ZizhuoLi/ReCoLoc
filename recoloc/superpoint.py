"""SuperPoint keypoints and descriptors (DeTone et al., 2018).

Suppression, score decoding and descriptor sampling follow the PyTorch version of
Pautrat and Sarlin, https://github.com/rpautrat/SuperPoint (MIT License).
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import rgb_to_grayscale

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/superpoint_v1.pth"


def non_maximum_suppression(scores, radius):
    def max_pool(x):
        return F.max_pool2d(x, kernel_size=2 * radius + 1, stride=1, padding=radius)

    zeros = torch.zeros_like(scores)
    keep = scores == max_pool(scores)
    for _ in range(2):
        suppressed = max_pool(keep.float()) > 0
        remaining = torch.where(suppressed, zeros, scores)
        keep = keep | ((remaining == max_pool(remaining)) & ~suppressed)
    return torch.where(keep, scores, zeros)


class SuperPoint(nn.Module):
    dim = 256

    def __init__(self, num_keypoints, nms_radius=4, border=4, weights=WEIGHTS):
        super().__init__()
        self.num_keypoints, self.nms_radius, self.border = num_keypoints, nms_radius, border

        def conv(channels_in, channels_out, kernel=3):
            return nn.Conv2d(channels_in, channels_out, kernel, padding=kernel // 2)

        self.conv1a, self.conv1b = conv(1, 64), conv(64, 64)
        self.conv2a, self.conv2b = conv(64, 64), conv(64, 64)
        self.conv3a, self.conv3b = conv(64, 128), conv(128, 128)
        self.conv4a, self.conv4b = conv(128, 128), conv(128, 128)
        self.convPa, self.convPb = conv(128, 256), conv(256, 65, kernel=1)
        self.convDa, self.convDb = conv(128, 256), conv(256, self.dim, kernel=1)
        if not Path(weights).exists():
            raise FileNotFoundError(f"{weights} is missing, run scripts/download_weights.sh")
        self.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))

    @torch.no_grad()
    def forward(self, image):
        """Detect keypoints in one RGB image [3, H, W] with values in [0, 1].

        Returns pixel indices (x, y) as floats [K, 2] and unit descriptors [K, 256].
        The center of the pixel with index (x, y) is (x + 0.5, y + 0.5).
        """
        x = rgb_to_grayscale(image[None])
        for level in "1234":
            x = F.relu(getattr(self, f"conv{level}a")(x))
            x = F.relu(getattr(self, f"conv{level}b")(x))
            if level != "4":
                x = F.max_pool2d(x, 2)

        scores = F.softmax(self.convPb(F.relu(self.convPa(x))), dim=1)[:, :-1]
        _, _, h, w = scores.shape
        scores = scores.permute(0, 2, 3, 1).reshape(1, h, w, 8, 8)
        scores = scores.permute(0, 1, 3, 2, 4).reshape(1, 8 * h, 8 * w)
        scores = non_maximum_suppression(scores, self.nms_radius)[0]
        border = self.border
        scores[:border] = scores[-border:] = -1
        scores[:, :border] = scores[:, -border:] = -1

        rows, columns = torch.where(scores > 0)
        keypoints = torch.stack([columns, rows], dim=-1).float()
        if len(keypoints) > self.num_keypoints:
            keypoints = keypoints[scores[rows, columns].topk(self.num_keypoints).indices]

        dense = F.normalize(self.convDb(F.relu(self.convDa(x))), dim=1)
        grid = (keypoints + 0.5) / keypoints.new_tensor([8 * w, 8 * h]) * 2 - 1
        descriptors = F.grid_sample(dense, grid[None, None], mode="bilinear", align_corners=False)
        descriptors = F.normalize(descriptors[0, :, 0], dim=0).T
        return keypoints, F.normalize(descriptors, dim=-1)
