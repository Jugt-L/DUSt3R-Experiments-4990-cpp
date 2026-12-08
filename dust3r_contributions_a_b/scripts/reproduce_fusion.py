#!/usr/bin/env python3
"""Recreate Contribution B on cached depth maps.

Applies the frozen method:
  1. one global prediction-only median-log scale aligning MoGe to DUSt3R,
     with anchors at the top 50% of DUSt3R confidence among mutually valid
     pixels (or all mutually valid pixels when confidence is absent);
  2. fixed 50/50 camera-z blending, preserving DUSt3R wherever MoGe is invalid.

Input ``.npz`` keys (N frames, fixed H x W):
  dust3r_depth : (N,H,W) float
  moge_depth   : (N,H,W) float
  moge_valid   : (N,H,W) bool
  confidence   : (N,H,W) float, optional

Example:
  python scripts/reproduce_fusion.py --input depths.npz --output fused.npz

No ground truth is read or used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multi_view.monocular_prior.alignment import (
    high_confidence_anchor_masks,
    robust_log_scale,
)
from multi_view.monocular_prior.naive_fusion import blend_depths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchor-quantile", type=float, default=0.5)
    parser.add_argument(
        "--blend-weight",
        type=float,
        default=0.5,
        help="Frozen at 0.5; exposed only for ablation, not the contribution.",
    )
    return parser.parse_args()


def _float_frames(data, key: str) -> list[np.ndarray]:
    if key not in data:
        raise KeyError(f"missing required key {key!r}")
    value = data[key]
    if value.dtype == object:
        return [np.asarray(item, dtype=np.float32) for item in value]
    return [np.asarray(value[index], dtype=np.float32) for index in range(len(value))]


def _bool_frames(data, key: str) -> list[np.ndarray]:
    if key not in data:
        raise KeyError(f"missing required key {key!r}")
    value = data[key]
    if value.dtype == object:
        return [np.asarray(item, dtype=bool) for item in value]
    return [np.asarray(value[index], dtype=bool) for index in range(len(value))]


def main() -> None:
    args = parse_args()
    if not 0 <= args.anchor_quantile < 1:
        raise ValueError("anchor_quantile must be in [0,1)")
    if not 0 <= args.blend_weight <= 1:
        raise ValueError("blend_weight must be in [0,1]")

    data = np.load(args.input, allow_pickle=True)
    dust3r = _float_frames(data, "dust3r_depth")
    moge = _float_frames(data, "moge_depth")
    valid = _bool_frames(data, "moge_valid")
    if not (len(dust3r) == len(moge) == len(valid)):
        raise ValueError("dust3r_depth, moge_depth, and moge_valid lengths differ")
    for index, (first, second, mask) in enumerate(zip(dust3r, moge, valid)):
        if first.shape != second.shape or first.shape != mask.shape:
            raise ValueError(f"frame {index}: depth and validity shapes differ")
    shapes = {frame.shape for frame in dust3r}
    if len(shapes) != 1:
        raise ValueError("all frames must share one H x W shape for stacked output")

    if "confidence" in data:
        confidence = _float_frames(data, "confidence")
        if len(confidence) != len(dust3r):
            raise ValueError("confidence length differs from depth length")
        anchors = high_confidence_anchor_masks(
            confidence,
            dust3r,
            moge,
            valid,
            quantile=args.anchor_quantile,
        )
    else:
        anchors = [
            mask & np.isfinite(depth) & (depth > 0)
            for mask, depth in zip(valid, moge)
        ]

    scale = robust_log_scale(dust3r, moge, anchors)
    aligned = [scale * depth for depth in moge]
    fused = [
        blend_depths(reference, moving, mask, args.blend_weight)
        for reference, moving, mask in zip(dust3r, aligned, valid)
    ]

    # Self-checks: unsupported MoGe pixels are exactly DUSt3R, and supported
    # pixels equal the declared convex blend.
    usable = [
        mask & np.isfinite(depth) & (depth > 0)
        for mask, depth in zip(valid, aligned)
    ]
    invalid_delta = max(
        float(np.max(np.abs(output[~mask] - reference[~mask])))
        if (~mask).any()
        else 0.0
        for output, reference, mask in zip(fused, dust3r, usable)
    )
    blend_delta = max(
        float(
            np.max(
                np.abs(
                    output[mask]
                    - (
                        (1.0 - args.blend_weight) * reference[mask]
                        + args.blend_weight * moving[mask]
                    )
                )
            )
        )
        if mask.any()
        else 0.0
        for output, reference, moving, mask in zip(
            fused, dust3r, aligned, usable
        )
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        fused_depth=np.stack(fused),
        aligned_moge_depth=np.stack(aligned),
        scale=np.float64(scale),
        anchor_masks=np.stack(anchors),
    )
    payload = {
        "contribution": "B",
        "frames": len(fused),
        "prediction_only_scale": scale,
        "anchor_quantile": args.anchor_quantile,
        "blend_weight": args.blend_weight,
        "per_frame": [
            {
                "moge_supported_fraction": float(mask.mean()),
                "anchor_fraction": float(anchor.mean()),
            }
            for mask, anchor in zip(usable, anchors)
        ],
        "checks": {
            "max_invalid_pixel_duplicate_error": invalid_delta,
            "max_blend_formula_error": blend_delta,
        },
        "output": str(args.output),
        "ground_truth_used": False,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
