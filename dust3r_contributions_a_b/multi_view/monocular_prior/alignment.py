"""Prediction-only alignment between monocular and DUSt3R depth."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter


def robust_log_scale(
    reference_depth: Sequence[np.ndarray],
    moving_depth: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
) -> float:
    """Return the median scale aligning ``moving_depth`` to ``reference_depth``.

    The estimator uses predictions and a caller-provided prediction-only mask;
    it never accesses ground truth.
    """

    residuals: list[np.ndarray] = []
    if not (
        len(reference_depth) == len(moving_depth) == len(valid)
    ):
        raise ValueError("depth and validity sequences must have equal length")
    for reference, moving, mask in zip(
        reference_depth, moving_depth, valid
    ):
        if reference.shape != moving.shape or reference.shape != mask.shape:
            raise ValueError("all depth and mask shapes must match")
        usable = (
            mask
            & np.isfinite(reference)
            & np.isfinite(moving)
            & (reference > 0)
            & (moving > 0)
        )
        residuals.append(np.log(reference[usable]) - np.log(moving[usable]))
    values = np.concatenate(residuals) if residuals else np.empty(0)
    if not values.size:
        raise ValueError("no valid pixels for prediction-only scale alignment")
    scale = float(np.exp(np.median(values)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("estimated scale is invalid")
    return scale


def high_confidence_anchor_masks(
    confidence: Sequence[np.ndarray],
    reference_depth: Sequence[np.ndarray],
    moving_depth: Sequence[np.ndarray],
    moving_valid: Sequence[np.ndarray],
    *,
    quantile: float,
) -> list[np.ndarray]:
    """Build alignment masks solely from predicted confidence/geometry."""

    if not 0 <= quantile < 1:
        raise ValueError("quantile must be in [0,1)")
    masks = []
    for conf, reference, moving, valid in zip(
        confidence, reference_depth, moving_depth, moving_valid
    ):
        if not (
            conf.shape == reference.shape == moving.shape == valid.shape
        ):
            raise ValueError("confidence, depth, and valid shapes must match")
        candidate = (
            valid
            & np.isfinite(conf)
            & np.isfinite(reference)
            & np.isfinite(moving)
            & (reference > 0)
            & (moving > 0)
        )
        if not candidate.any():
            masks.append(candidate)
            continue
        threshold = np.quantile(conf[candidate], quantile)
        masks.append(candidate & (conf >= threshold))
    return masks


def local_log_scale_alignment(
    reference_depth: np.ndarray,
    moving_depth: np.ndarray,
    anchor_mask: np.ndarray,
    *,
    sigma_pixels: float = 32.0,
    fallback_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Align low-frequency scale by normalized Gaussian anchor residuals.

    High-frequency log-depth structure of ``moving_depth`` is retained because
    only a smooth additive log-scale field is applied.
    """

    if not (
        reference_depth.shape
        == moving_depth.shape
        == anchor_mask.shape
    ):
        raise ValueError("depths and anchor mask must have matching shapes")
    if sigma_pixels <= 0:
        raise ValueError("sigma_pixels must be positive")
    valid = (
        anchor_mask
        & np.isfinite(reference_depth)
        & np.isfinite(moving_depth)
        & (reference_depth > 0)
        & (moving_depth > 0)
    )
    if not valid.any():
        raise ValueError("no valid local alignment anchors")
    residual = np.zeros(reference_depth.shape, dtype=np.float64)
    residual[valid] = (
        np.log(reference_depth[valid]) - np.log(moving_depth[valid])
    )
    numerator = gaussian_filter(
        residual, sigma=sigma_pixels, mode="reflect"
    )
    denominator = gaussian_filter(
        valid.astype(np.float64), sigma=sigma_pixels, mode="reflect"
    )
    if fallback_scale is None:
        fallback_log_scale = float(np.median(residual[valid]))
    else:
        if not np.isfinite(fallback_scale) or fallback_scale <= 0:
            raise ValueError("fallback_scale must be finite and positive")
        fallback_log_scale = float(np.log(fallback_scale))
    log_scale = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, fallback_log_scale),
        where=denominator > 1e-6,
    )
    aligned = moving_depth * np.exp(log_scale)
    return aligned.astype(np.float32), log_scale.astype(np.float32)
