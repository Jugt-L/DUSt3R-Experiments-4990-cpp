"""Mechanics tests for monocular-prior conventions and diagnostics."""

from __future__ import annotations

import numpy as np

from multi_view.monocular_prior.alignment import (
    local_log_scale_alignment,
    robust_log_scale,
)
from multi_view.monocular_prior.geometry_conventions import (
    backproject_camera_z,
    resize_crop_intrinsics_like_dust3r,
)
from multi_view.monocular_prior.interface import PriorPrediction


def test_robust_log_scale_recovers_known_scale_without_ground_truth() -> None:
    moving = [np.array([[1.0, 2.0], [4.0, 8.0]])]
    reference = [3.5 * moving[0]]
    scale = robust_log_scale(
        reference, moving, [np.ones((2, 2), dtype=bool)]
    )
    assert np.isclose(scale, 3.5)


def test_local_log_scale_alignment_recovers_constant_scale() -> None:
    moving = np.tile(np.linspace(1, 2, 30), (20, 1)).astype(np.float32)
    reference = 2.5 * moving
    aligned, log_scale = local_log_scale_alignment(
        reference,
        moving,
        np.ones(moving.shape, dtype=bool),
        sigma_pixels=3,
    )
    np.testing.assert_allclose(aligned, reference, rtol=2e-6)
    np.testing.assert_allclose(log_scale, np.log(2.5), rtol=2e-6)


def test_camera_z_backprojection_preserves_z_coordinate() -> None:
    depth = np.array([[2.0, 3.0], [4.0, 5.0]])
    intrinsic = np.array([[2.0, 0, 0.5], [0, 2.0, 0.5], [0, 0, 1]])
    points = backproject_camera_z(depth, intrinsic)
    np.testing.assert_array_equal(points[..., 2], depth)


def test_tum_intrinsics_follow_640_to_512_resize_without_crop() -> None:
    intrinsic = np.array(
        [[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1]]
    )
    processed = resize_crop_intrinsics_like_dust3r(
        intrinsic, 640, 480
    )
    np.testing.assert_allclose(
        processed,
        np.array([[400.0, 0, 256.0], [0, 400.0, 192.0], [0, 0, 1]]),
    )


def test_prior_prediction_rejects_nonboolean_validity() -> None:
    try:
        PriorPrediction(
            depth=np.ones((2, 2)),
            valid=np.ones((2, 2), dtype=np.uint8),
        )
    except ValueError as error:
        assert "boolean" in str(error)
    else:
        raise AssertionError("nonboolean validity was accepted")
