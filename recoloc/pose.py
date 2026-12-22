"""Absolute pose estimation and pose metrics."""
import numpy as np
import poselib


def solve_pnp(pixels, points, intrinsics, config):
    """RANSAC-PnP on 2D-3D correspondences.

    Returns the world-to-camera pose [4, 4] and the number of inliers; the pose is the
    identity when no solution is found.
    """
    pose = np.eye(4, dtype=np.float32)
    if len(pixels) < 4:
        return pose, 0
    fx, fy, cx, cy = intrinsics[[0, 1, 0, 1], [0, 1, 2, 2]]
    camera = dict(model="PINHOLE", width=int(2 * cx), height=int(2 * cy), params=[fx, fy, cx, cy])
    ransac = dict(max_iterations=config.max_iterations, min_iterations=config.min_iterations,
                  max_reproj_error=config.max_reproj_error, success_prob=config.confidence)
    estimate, info = poselib.estimate_absolute_pose(pixels, points, camera, ransac, dict(verbose=False))
    if info["num_inliers"] > 0:
        pose[:3] = estimate.Rt
    return pose, int(info["num_inliers"])


def pose_error(estimate, reference):
    """Translation error in cm and rotation error in degrees of world-to-camera poses."""
    estimate, reference = np.asarray(estimate, np.float64), np.asarray(reference, np.float64)
    center, target = (np.linalg.inv(pose)[:3, 3] for pose in (estimate, reference))
    chord = np.linalg.norm(estimate[:3, :3] - reference[:3, :3])
    angle = 2 * np.arcsin(min(1.0, chord / np.sqrt(8)))
    return 100 * np.linalg.norm(center - target), np.rad2deg(angle)


def summarize(errors, thresholds):
    """Median errors and recall in percent at (cm, degree) thresholds."""
    errors = np.asarray(errors)
    recall = [100 * np.mean((errors[:, 0] <= t) & (errors[:, 1] <= r)) for t, r in thresholds]
    return dict(median_cm=float(np.median(errors[:, 0])), median_deg=float(np.median(errors[:, 1])),
                recall={f"{t}cm/{r}deg": float(value) for (t, r), value in zip(thresholds, recall)})
