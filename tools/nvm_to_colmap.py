"""Convert the VisualSFM reconstruction of a Cambridge Landmarks scene to a COLMAP model.

Only cameras, image poses and 3D points are written, which is all ReCoLoc needs.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recoloc import colmap  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="scene directory with reconstruction.nvm")
    args = parser.parse_args()
    width, height = 1920, 1080

    with open(args.scene / "reconstruction.nvm") as f:
        lines = (line.split() for line in f if line.strip())
        assert next(lines)[0] == "NVM_V3"
        cameras, images = {}, {}
        for i in range(int(next(lines)[0])):
            name, *values = next(lines)
            focal, qw, qx, qy, qz, cx, cy, cz, radial = map(float, values[:9])
            qvec = np.array([qw, qx, qy, qz])
            tvec = -colmap.qvec_to_rotation(qvec / np.linalg.norm(qvec)) @ np.array([cx, cy, cz])
            if tvec.max() > 1e4:
                print("Skipping outlier", name)
                continue
            # VisualSFM and COLMAP use opposite signs for the radial distortion.
            cameras[i] = colmap.Camera("SIMPLE_RADIAL", width, height, (focal, width / 2, height / 2, -radial))
            images[i] = colmap.Image(name.replace(".jpg", ".png"), i, qvec, tvec)
        points = np.array([next(lines)[:6] for _ in range(int(next(lines)[0]))], dtype=np.float64)

    output = args.scene / "sparse/0"
    output.mkdir(parents=True, exist_ok=True)
    colmap.write_cameras(output / "cameras.bin", cameras)
    colmap.write_images(output / "images.bin", images)
    colmap.write_points(output / "points3D.bin", points[:, :3], points[:, 3:])
    print(f"{output}: {len(images)} images, {len(points)} points")


if __name__ == "__main__":
    main()
