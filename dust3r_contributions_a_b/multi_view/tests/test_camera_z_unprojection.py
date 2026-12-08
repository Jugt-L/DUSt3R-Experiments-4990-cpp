"""Camera-z unprojection and camera-to-world transform tests."""

from __future__ import annotations

import numpy as np

from multi_view.monocular_prior.geometry_conventions import backproject_camera_z
from multi_view.monocular_prior.pointcloud_evaluation import (
    depths_to_camera_points,
    transform_camera_to_world,
)


def test_pixel_center_unprojection_matches_pinhole_formula() -> None:
    depth = np.array([[2.0, 4.0], [6.0, 8.0]], dtype=np.float64)
    intrinsic = np.array(
        [[10.0, 0.0, 0.5], [0.0, 10.0, 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    points = backproject_camera_z(depth, intrinsic)
    # Integer pixel (0,0) with principal point 0.5 → ray offset -0.5/f
    expected_x00 = (0.0 - 0.5) * 2.0 / 10.0
    expected_y00 = (0.0 - 0.5) * 2.0 / 10.0
    np.testing.assert_allclose(points[0, 0], [expected_x00, expected_y00, 2.0])
    np.testing.assert_array_equal(points[..., 2], depth)


def test_depths_to_camera_points_respects_validity_mask() -> None:
    depth = np.array([[1.0, 2.0], [3.0, 4.0]])
    valid = np.array([[True, False], [True, False]])
    intrinsic = np.eye(3)
    points = depths_to_camera_points(depth, intrinsic, valid)
    assert points.shape == (2, 3)
    np.testing.assert_allclose(points[:, 2], [1.0, 3.0])


def test_camera_to_world_applies_rotation_then_translation() -> None:
    points = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    pose = np.eye(4)
    pose[:3, :3] = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    pose[:3, 3] = [10.0, 20.0, 30.0]
    world = transform_camera_to_world(points, pose)
    np.testing.assert_allclose(world[0], [10.0, 21.0, 30.0])
    np.testing.assert_allclose(world[1], [8.0, 20.0, 30.0])
