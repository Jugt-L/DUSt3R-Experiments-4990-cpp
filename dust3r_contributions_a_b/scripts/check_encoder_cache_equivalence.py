#!/usr/bin/env python3
"""Compare official and cached inference numerically on real images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dust3r.image_pairs import make_pairs
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.image import load_images
from multi_view.encoder_cache import inference_with_encoder_cache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--scene-graph", default="complete")
    parser.add_argument(
        "--model", default="naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = AsymmetricCroCo3DStereo.from_pretrained(args.model).to(args.device).eval()
    images = load_images(
        args.images,
        size=512,
        patch_size=model.patch_size,
        square_ok=getattr(model, "square_ok", False),
        verbose=False,
    )
    pairs = make_pairs(
        images, scene_graph=args.scene_graph, prefilter=None, symmetrize=True
    )
    start = perf_counter()
    official = inference(
        pairs, model, args.device, batch_size=1, verbose=False
    )
    official_seconds = perf_counter() - start
    cached, stats = inference_with_encoder_cache(pairs, model, args.device)

    comparisons = {}
    for branch, key in (
        ("pred1", "pts3d"),
        ("pred1", "conf"),
        ("pred2", "pts3d_in_other_view"),
        ("pred2", "conf"),
    ):
        reference = official[branch][key]
        candidate = cached[branch][key]
        delta = (reference - candidate).abs()
        name = f"{branch}.{key}"
        comparisons[name] = {
            "max_absolute_error": float(delta.max()),
            "mean_absolute_error": float(delta.mean()),
            "allclose_rtol_1e-5_atol_1e-6": bool(
                torch.allclose(reference, candidate, rtol=1e-5, atol=1e-6)
            ),
        }
    print(
        json.dumps(
            {
                "pair_count": len(pairs),
                "official_seconds": official_seconds,
                "cached": stats.__dict__,
                "comparisons": comparisons,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
