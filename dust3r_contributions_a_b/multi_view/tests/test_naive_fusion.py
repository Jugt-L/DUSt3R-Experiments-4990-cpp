"""Identity, bounds, and invalid-mask tests for direct fusion baselines."""

from __future__ import annotations

import numpy as np

from multi_view.monocular_prior.naive_fusion import (
    blend_depths,
    confidence_rank_monocular_weight,
)


def test_zero_weight_is_exact_dust3r_identity() -> None:
    dust3r = np.array([[1, 2], [3, 4]], dtype=np.float32)
    prior = np.full((2, 2), 10, dtype=np.float32)
    output = blend_depths(
        dust3r, prior, np.ones((2, 2), dtype=bool), 0
    )
    np.testing.assert_array_equal(output, dust3r)


def test_invalid_prior_pixel_is_unchanged() -> None:
    dust3r = np.array([[1, 2]], dtype=np.float32)
    output = blend_depths(
        dust3r,
        np.array([[10, 20]], dtype=np.float32),
        np.array([[True, False]]),
        1,
    )
    np.testing.assert_array_equal(output, np.array([[10, 2]], np.float32))


def test_confidence_rank_weight_is_bounded_and_decreasing() -> None:
    weight = confidence_rank_monocular_weight(
        np.array([[1.0, 2.0, 3.0]])
    )
    assert np.all((0 <= weight) & (weight <= 1))
    assert weight[0, 0] > weight[0, 1] > weight[0, 2]
