"""Point-cloud metrics for frozen depth maps under shared cameras."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial import cKDTree

from .geometry_conventions import backproject_camera_z


DEFAULT_THRESHOLDS_M = (0.02, 0.05, 0.10)


def depths_to_camera_points(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Return Nx3 camera-space points for valid camera-z pixels."""

    if depth.shape != valid.shape:
        raise ValueError("depth and valid shapes must match")
    points = backproject_camera_z(depth.astype(np.float64), intrinsic)
    mask = (
        valid.astype(bool)
        & np.isfinite(depth)
        & (depth > 0)
        & np.isfinite(points).all(axis=-1)
    )
    return points[mask].astype(np.float64)


def transform_camera_to_world(
    points_cam: np.ndarray,
    camera_to_world: np.ndarray,
) -> np.ndarray:
    """Apply a 4x4 camera-to-world rigid transform to Nx3 points."""

    if camera_to_world.shape != (4, 4):
        raise ValueError("camera_to_world must be 4x4")
    if points_cam.ndim != 2 or points_cam.shape[1] != 3:
        raise ValueError("points_cam must have shape (N,3)")
    rotation = camera_to_world[:3, :3]
    translation = camera_to_world[:3, 3]
    return points_cam @ rotation.T + translation


def gather_world_points(
    depths: Sequence[np.ndarray],
    validity: Sequence[np.ndarray],
    intrinsics: np.ndarray,
    camera_to_world: np.ndarray,
    *,
    evaluation_scale: float = 1.0,
) -> np.ndarray:
    """Unproject and concatenate all views into one world-frame cloud."""

    if not (
        len(depths)
        == len(validity)
        == len(intrinsics)
        == len(camera_to_world)
    ):
        raise ValueError("depth, validity, intrinsics, and poses must align")
    if evaluation_scale <= 0 or not np.isfinite(evaluation_scale):
        raise ValueError("evaluation_scale must be finite and positive")
    clouds = []
    for depth, valid, intrinsic, pose in zip(
        depths, validity, intrinsics, camera_to_world
    ):
        scaled = evaluation_scale * depth.astype(np.float64)
        camera_points = depths_to_camera_points(scaled, intrinsic, valid)
        if camera_points.size:
            clouds.append(transform_camera_to_world(camera_points, pose))
    if not clouds:
        return np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(clouds, axis=0)


def subsample_points(
    points: np.ndarray,
    *,
    max_points: int | None,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic subsample without replacement when over budget."""

    if max_points is None or len(points) <= max_points:
        return points
    rng = np.random.default_rng(seed)
    index = rng.choice(len(points), size=max_points, replace=False)
    index.sort()
    return points[index]


def nearest_neighbor_distances(
    source: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Return distance from each source point to its nearest target point."""

    if source.size == 0:
        return np.zeros(0, dtype=np.float64)
    if target.size == 0:
        return np.full(len(source), np.inf, dtype=np.float64)
    tree = cKDTree(target)
    distances, _ = tree.query(source, k=1, workers=-1)
    return np.asarray(distances, dtype=np.float64)


def point_cloud_metrics(
    predicted: np.ndarray,
    reference: np.ndarray,
    *,
    thresholds_m: Sequence[float] = DEFAULT_THRESHOLDS_M,
    max_points: int | None = 200_000,
    seed: int = 0,
) -> dict:
    """Accuracy / completeness / precision / recall / F-score / Chamfer."""

    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1, 3)
    reference = np.asarray(reference, dtype=np.float64).reshape(-1, 3)
    predicted = subsample_points(predicted, max_points=max_points, seed=seed)
    reference = subsample_points(
        reference, max_points=max_points, seed=seed + 1
    )
    pred_to_ref = nearest_neighbor_distances(predicted, reference)
    ref_to_pred = nearest_neighbor_distances(reference, predicted)
    accuracy = float(pred_to_ref.mean()) if pred_to_ref.size else float("nan")
    completeness = float(ref_to_pred.mean()) if ref_to_pred.size else float("nan")
    chamfer = (
        0.5 * (accuracy + completeness)
        if np.isfinite(accuracy) and np.isfinite(completeness)
        else float("nan")
    )
    threshold_rows = {}
    for threshold in thresholds_m:
        precision = (
            float(np.mean(pred_to_ref <= threshold))
            if pred_to_ref.size
            else float("nan")
        )
        recall = (
            float(np.mean(ref_to_pred <= threshold))
            if ref_to_pred.size
            else float("nan")
        )
        if (
            np.isfinite(precision)
            and np.isfinite(recall)
            and (precision + recall) > 0
        ):
            fscore = 2 * precision * recall / (precision + recall)
        else:
            fscore = float("nan")
        key = f"{threshold:.2f}m"
        threshold_rows[key] = {
            "threshold_m": float(threshold),
            "precision": precision,
            "recall": recall,
            "fscore": float(fscore),
        }
    primary = threshold_rows.get("0.05m", next(iter(threshold_rows.values())))
    return {
        "predicted_point_count": int(len(predicted)),
        "reference_point_count": int(len(reference)),
        "accuracy_m": accuracy,
        "completeness_m": completeness,
        "chamfer_m": chamfer,
        "thresholds": threshold_rows,
        "primary_threshold_m": float(primary["threshold_m"]),
        "fscore_primary": float(primary["fscore"]),
        "precision_primary": float(primary["precision"]),
        "recall_primary": float(primary["recall"]),
    }
