"""Small model-independent interface for frozen monocular geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class PriorPrediction:
    """One prediction in the processed image coordinate system.

    ``depth`` is camera-z depth. Points and normals, when present, use OpenCV
    camera coordinates: x right, y down, z forward.
    """

    depth: np.ndarray
    valid: np.ndarray
    intrinsics_normalized: np.ndarray | None = None
    points: np.ndarray | None = None
    normals: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.depth.ndim != 2:
            raise ValueError("depth must have shape (H,W)")
        if self.valid.shape != self.depth.shape:
            raise ValueError("validity and depth shapes must match")
        if self.valid.dtype != np.bool_:
            raise ValueError("valid must be boolean")
        if self.points is not None and self.points.shape != (*self.depth.shape, 3):
            raise ValueError("points must have shape (H,W,3)")
        if self.normals is not None and self.normals.shape != (*self.depth.shape, 3):
            raise ValueError("normals must have shape (H,W,3)")


class MonocularGeometryPrior(Protocol):
    """Protocol implemented by independent frozen geometry models."""

    model_id: str

    def predict(
        self,
        image_rgb_01: np.ndarray,
        *,
        horizontal_fov_degrees: float | None = None,
    ) -> PriorPrediction:
        """Predict geometry for an ``H×W×3`` RGB float image in ``[0,1]``."""
