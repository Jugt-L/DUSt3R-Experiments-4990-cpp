"""Simple direct-depth fusion baselines used before gated geometry transfer."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def blend_depths(
    dust3r_depth: np.ndarray,
    monocular_depth: np.ndarray,
    monocular_valid: np.ndarray,
    monocular_weight: np.ndarray | float,
) -> np.ndarray:
    """Blend camera-z maps, preserving DUSt3R wherever the prior is invalid."""

    if not (
        dust3r_depth.shape
        == monocular_depth.shape
        == monocular_valid.shape
    ):
        raise ValueError("depth and validity shapes must match")
    weight = np.broadcast_to(
        np.asarray(monocular_weight, dtype=np.float64),
        dust3r_depth.shape,
    )
    if np.any((weight < 0) | (weight > 1) | ~np.isfinite(weight)):
        raise ValueError("monocular weights must be finite in [0,1]")
    usable = (
        monocular_valid
        & np.isfinite(monocular_depth)
        & (monocular_depth > 0)
    )
    effective = np.where(usable, weight, 0)
    return (
        (1 - effective) * dust3r_depth + effective * monocular_depth
    ).astype(np.float32)


def confidence_rank_monocular_weight(confidence: np.ndarray) -> np.ndarray:
    """Baseline gate: trust the prior more at low DUSt3R confidence.

    This intentionally simple monotonic baseline is tested, not assumed valid.
    """

    finite = np.isfinite(confidence)
    weight = np.zeros(confidence.shape, dtype=np.float32)
    if finite.any():
        dust3r_reliability = (
            rankdata(confidence[finite], method="average")
            / finite.sum()
        )
        weight[finite] = 1 - dust3r_reliability
    return weight
