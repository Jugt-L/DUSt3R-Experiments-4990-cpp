#!/usr/bin/env python3
"""Recreate Contribution A: exact encoder cache equivalence and speedup.

Runs the official DUSt3R inference twice on the same image set -- once with the
stock ``inference`` path and once with ``inference_with_encoder_cache`` -- then
optionally runs both full reconstruction paths (pairwise inference + global
alignment) and reports the measured speedups.

Requires the official DUSt3R repository and checkpoint. Example:

    python scripts/benchmark_encoder_cache_e2e.py \
        /path/to/DSC_0250.JPG /path/to/DSC_0251.JPG /path/to/DSC_0252.JPG \
        --scene-graph complete --device cuda

The reference measurements on the original workstation were 1.92x for
pairwise inference and 1.44x for the full standalone DUSt3R reconstruction.
Ratios depend on hardware and image count; equivalence is exact regardless.
"""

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

from multi_view.config import BaselineBenchmarkConfig
from multi_view.encoder_cache import inference_with_encoder_cache
from multi_view.reconstruction_pipeline import (
    run_cached_official_reconstruction,
    run_official_reconstruction,
)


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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alignment-iterations", type=int, default=300)
    parser.add_argument(
        "--skip-reconstruction",
        action="store_true",
        help="Only compare pairwise inference, not the full reconstruction.",
    )
    return parser.parse_args()


def _compare_pairwise(official: dict, cached: dict) -> dict:
    comparisons = {}
    exact = True
    for branch, key in (
        ("pred1", "pts3d"),
        ("pred1", "conf"),
        ("pred2", "pts3d_in_other_view"),
        ("pred2", "conf"),
    ):
        reference = official[branch][key]
        candidate = cached[branch][key]
        delta = (reference - candidate).abs()
        is_exact = bool(torch.equal(reference, candidate))
        exact = exact and is_exact
        comparisons[f"{branch}.{key}"] = {
            "bitwise_identical": is_exact,
            "max_absolute_error": float(delta.max()),
            "mean_absolute_error": float(delta.mean()),
            "allclose_rtol_1e-5_atol_1e-6": bool(
                torch.allclose(reference, candidate, rtol=1e-5, atol=1e-6)
            ),
        }
    return {"all_outputs_bitwise_identical": exact, "fields": comparisons}


def _compare_depthmaps(official_result, cached_result) -> dict:
    official_depth = [
        value.detach().cpu() for value in official_result.optimizer.get_depthmaps()
    ]
    cached_depth = [
        value.detach().cpu() for value in cached_result.optimizer.get_depthmaps()
    ]
    if len(official_depth) != len(cached_depth):
        raise ValueError("reconstruction depthmap counts differ")
    fields = {}
    exact = True
    for index, (reference, candidate) in enumerate(
        zip(official_depth, cached_depth)
    ):
        delta = (reference - candidate).abs()
        is_exact = bool(torch.equal(reference, candidate))
        exact = exact and is_exact
        fields[str(index)] = {
            "bitwise_identical": is_exact,
            "max_absolute_error": float(delta.max()),
            "mean_absolute_error": float(delta.mean()),
        }
    return {"all_depthmaps_bitwise_identical": exact, "frames": fields}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    model = (
        AsymmetricCroCo3DStereo.from_pretrained(args.model)
        .to(args.device)
        .eval()
    )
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
    official_output = inference(
        pairs, model, args.device, batch_size=1, verbose=False
    )
    official_pairwise_seconds = perf_counter() - start

    cached_output, cache_stats = inference_with_encoder_cache(
        pairs, model, args.device
    )
    comparison = _compare_pairwise(official_output, cached_output)
    pairwise_speedup = official_pairwise_seconds / cache_stats.total_seconds

    payload = {
        "contribution": "A",
        "model": args.model,
        "device": args.device,
        "scene_graph": args.scene_graph,
        "image_count": len(images),
        "directed_pair_count": len(pairs),
        "pairwise": {
            "official_seconds": official_pairwise_seconds,
            "cached_seconds": cache_stats.total_seconds,
            "speedup": pairwise_speedup,
            "cache_stats": cache_stats.__dict__,
            "equivalence": comparison,
        },
    }

    if not args.skip_reconstruction:
        config = BaselineBenchmarkConfig(
            alignment_iterations=args.alignment_iterations,
            seed=args.seed,
        )
        official_result = run_official_reconstruction(
            images, model, args.device, args.scene_graph, config
        )
        cached_result = run_cached_official_reconstruction(
            images, model, args.device, args.scene_graph, config
        )
        payload["reconstruction"] = {
            "official_seconds": official_result.timings.total,
            "cached_seconds": cached_result.timings.total,
            "speedup": official_result.timings.total
            / cached_result.timings.total,
            "official_timings": official_result.timings.__dict__,
            "cached_timings": cached_result.timings.__dict__,
            "depthmap_equivalence": _compare_depthmaps(
                official_result, cached_result
            ),
        }

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
