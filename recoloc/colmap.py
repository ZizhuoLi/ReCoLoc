"""Minimal reader and writer for COLMAP binary models (cameras, poses, points)."""
import struct
from collections import namedtuple

import numpy as np

Camera = namedtuple("Camera", ["model", "width", "height", "params"])
Image = namedtuple("Image", ["name", "camera_id", "qvec", "tvec"])

# model id -> (name, number of parameters)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
}
MODEL_IDS = {name: model_id for model_id, (name, _) in CAMERA_MODELS.items()}


def _read(stream, fmt):
    return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))


def read_cameras(path):
    cameras = {}
    with open(path, "rb") as f:
        for _ in range(_read(f, "Q")[0]):
            camera_id, model_id, width, height = _read(f, "iiQQ")
            name, num_params = CAMERA_MODELS[model_id]
            cameras[camera_id] = Camera(name, width, height, _read(f, "d" * num_params))
    return cameras


def read_images(path):
    images = []
    with open(path, "rb") as f:
        for _ in range(_read(f, "Q")[0]):
            values = _read(f, "idddddddi")
            name = bytearray()
            while (char := f.read(1)) != b"\x00":
                name += char
            f.seek(24 * _read(f, "Q")[0], 1)  # skip the 2D points
            images.append(Image(name.decode(), values[8], np.array(values[1:5]), np.array(values[5:8])))
    return images


def read_points(path):
    """Return the positions [N, 3] and 8-bit colors [N, 3] of all 3D points."""
    xyz, rgb = [], []
    with open(path, "rb") as f:
        for _ in range(_read(f, "Q")[0]):
            values = _read(f, "QdddBBBd")
            f.seek(8 * _read(f, "Q")[0], 1)  # skip the track
            xyz.append(values[1:4])
            rgb.append(values[4:7])
    return np.array(xyz, dtype=np.float64), np.array(rgb, dtype=np.uint8)


def write_cameras(path, cameras):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cameras)))
        for camera_id, camera in cameras.items():
            f.write(struct.pack("<iiQQ", camera_id, MODEL_IDS[camera.model], camera.width, camera.height))
            f.write(struct.pack("<" + "d" * len(camera.params), *camera.params))


def write_images(path, images):
    """Write image poses without 2D points; ``images`` maps ids to images."""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for image_id, image in images.items():
            f.write(struct.pack("<idddddddi", image_id, *image.qvec, *image.tvec, image.camera_id))
            f.write(image.name.encode() + b"\x00" + struct.pack("<Q", 0))


def write_points(path, xyz, rgb):
    """Write 3D points without tracks."""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(xyz)))
        for i, (position, color) in enumerate(zip(xyz, rgb)):
            f.write(struct.pack("<QdddBBBdQ", i, *position, *(int(c) for c in color), 1.0, 0))


def qvec_to_rotation(qvec):
    w, x, y, z = qvec
    return np.array([
        [1 - 2 * y**2 - 2 * z**2, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x**2 - 2 * z**2, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x**2 - 2 * y**2]])
