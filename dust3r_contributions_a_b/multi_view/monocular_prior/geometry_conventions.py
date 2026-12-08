"""Camera-z and processed-intrinsic conventions shared by the pilot."""

from __future__ import annotations

import math

import numpy as np


def resize_crop_intrinsics_like_dust3r(
    intrinsic: np.ndarray,
    original_width: int,
    original_height: int,
    *,
    image_size: int = 512,
    patch_size: int = 16,
    square_ok: bool = False,
) -> np.ndarray:
    """Apply the exact 512-mode resize/crop geometry from ``load_images``."""

    if intrinsic.shape != (3, 3):
        raise ValueError("intrinsic must have shape (3,3)")
    scale = image_size / max(original_width, original_height)
    width = int(round(original_width * scale))
    height = int(round(original_height * scale))
    result = intrinsic.astype(np.float64).copy()
    result[0] *= width / original_width
    result[1] *= height / original_height
    center_x, center_y = width // 2, height // 2
    half_width = ((2 * center_x) // patch_size) * patch_size / 2
    half_height = ((2 * center_y) // patch_size) * patch_size / 2
    if not square_ok and width == height:
        half_height = 3 * half_width / 4
    result[0, 2] -= int(center_x - half_width)
    result[1, 2] -= int(center_y - half_height)
    return result


def horizontal_fov_degrees(intrinsic: np.ndarray, width: int) -> float:
    if intrinsic.shape != (3, 3) or intrinsic[0, 0] <= 0 or width < 1:
        raise ValueError("invalid intrinsic or image width")
    return math.degrees(2 * math.atan(width / (2 * intrinsic[0, 0])))


def backproject_camera_z(
    depth: np.ndarray,
    intrinsic: np.ndarray,
) -> np.ndarray:
    """Backproject camera-z depth into OpenCV camera coordinates."""

    if depth.ndim != 2 or intrinsic.shape != (3, 3):
        raise ValueError("expected depth (H,W) and intrinsic (3,3)")
    height, width = depth.shape
    y, x = np.mgrid[:height, :width]
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    rays = pixels @ np.linalg.inv(intrinsic).T
    rays /= rays[..., 2:3]
    return rays * depth[..., None]
