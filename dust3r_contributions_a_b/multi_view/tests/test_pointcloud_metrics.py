"""Point-cloud metric identity and offset checks."""

from __future__ import annotations

import numpy as np

from multi_view.monocular_prior.pointcloud_evaluation import (
    gather_world_points,
    point_cloud_metrics,
)


def test_identical_clouds_have_perfect_fscore() -> None:
    cloud = np.array(
        [[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.0, 0.1, 1.2], [0.2, 0.2, 0.9]]
    )
    metrics = point_cloud_metrics(
        cloud, cloud, thresholds_m=(0.02, 0.05, 0.10), max_points=None
    )
    assert metrics["accuracy_m"] == 0.0
    assert metrics["completeness_m"] == 0.0
    assert metrics["chamfer_m"] == 0.0
    assert metrics["fscore_primary"] == 1.0
    assert metrics["precision_primary"] == 1.0
    assert metrics["recall_primary"] == 1.0


def test_constant_offset_sets_accuracy_to_offset() -> None:
    reference = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    predicted = reference + np.array([0.03, 0.0, 0.0])
    metrics = point_cloud_metrics(
        predicted, reference, thresholds_m=(0.02, 0.05), max_points=None
    )
    np.testing.assert_allclose(metrics["accuracy_m"], 0.03, atol=1e-9)
    np.testing.assert_allclose(metrics["completeness_m"], 0.03, atol=1e-9)
    assert metrics["thresholds"]["0.02m"]["precision"] == 0.0
    assert metrics["thresholds"]["0.05m"]["precision"] == 1.0


def test_gather_world_points_scales_and_transforms() -> None:
    depth = [np.array([[2.0, 2.0], [2.0, 2.0]], dtype=np.float32)]
    valid = [np.ones((2, 2), dtype=bool)]
    intrinsic = np.array([[[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]])
    pose = np.eye(4)[None]
    pose[0, :3, 3] = [1.0, 2.0, 3.0]
    points = gather_world_points(
        depth, valid, intrinsic, pose, evaluation_scale=0.5
    )
    assert points.shape == (4, 3)
    np.testing.assert_allclose(points[:, 2], 1.0 + 3.0)
