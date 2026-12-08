"""Thin, measured wrapper around unchanged official DUSt3R APIs."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import torch

from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
from dust3r.image_pairs import make_pairs
from dust3r.inference import inference

from .config import BaselineBenchmarkConfig
from .encoder_cache import EncoderCacheStats, inference_with_encoder_cache
from .graph_connectivity import is_connected, unordered_edge


@dataclass(frozen=True)
class ReconstructionTimings:
    """Wall-clock runtime split for one graph reconstruction."""

    pair_construction: float
    pairwise_inference: float
    optimizer_construction: float
    global_alignment: float
    total: float


@dataclass(frozen=True)
class ReconstructionResult:
    """Official optimizer and exact graph/runtime accounting."""

    optimizer: Any
    scene_graph: str
    unordered_edges: tuple[tuple[int, int], ...]
    directed_pair_evaluations: int
    alignment_loss: float
    timings: ReconstructionTimings
    encoder_cache_stats: EncoderCacheStats | None = None


def align_cached_output(
    output: dict,
    device: str,
    config: BaselineBenchmarkConfig | None = None,
    *,
    verbose: bool = False,
) -> tuple[Any, float, float, float]:
    """Construct and optimize an official scene from cached predictions.

    Returns ``(optimizer, final_loss, construction_seconds,
    alignment_seconds)``.
    """

    config = config or BaselineBenchmarkConfig()
    # Optimizer parameters are randomly initialized. Reapply the declared seed
    # here so inference implementation and timing do not perturb reconstruction.
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    start = perf_counter()
    optimizer = global_aligner(
        output,
        device=device,
        mode=GlobalAlignerMode.PointCloudOptimizer,
        verbose=verbose,
    )
    construction = perf_counter() - start
    start = perf_counter()
    alignment_loss = optimizer.compute_global_alignment(
        init="mst",
        niter=config.alignment_iterations,
        schedule=config.alignment_schedule,
        lr=config.alignment_learning_rate,
    )
    alignment = perf_counter() - start
    return optimizer, float(alignment_loss), construction, alignment


def run_official_reconstruction(
    images: list[dict],
    model: Any,
    device: str,
    scene_graph: str,
    config: BaselineBenchmarkConfig | None = None,
) -> ReconstructionResult:
    """Run one official graph without changing DUSt3R source or predictions."""

    start = perf_counter()
    pairs = make_pairs(
        images,
        scene_graph=scene_graph,
        prefilter=None,
        symmetrize=True,
    )
    pair_construction = perf_counter() - start
    return _run_pairs(
        images, pairs, model, device, scene_graph, config, pair_construction
    )


def run_reconstruction_for_edges(
    images: list[dict],
    model: Any,
    device: str,
    unordered_edges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    config: BaselineBenchmarkConfig | None = None,
    *,
    method_name: str = "explicit_edges",
) -> ReconstructionResult:
    """Run official inference/alignment for an explicitly selected graph."""

    start = perf_counter()
    canonical = tuple(sorted({unordered_edge(*edge) for edge in unordered_edges}))
    pairs = [(images[first], images[second]) for first, second in canonical]
    pairs += [(second, first) for first, second in pairs]
    pair_construction = perf_counter() - start
    return _run_pairs(
        images, pairs, model, device, method_name, config, pair_construction
    )


def run_cached_official_reconstruction(
    images: list[dict],
    model: Any,
    device: str,
    scene_graph: str,
    config: BaselineBenchmarkConfig | None = None,
) -> ReconstructionResult:
    """Run an official graph with one frozen encoding per unique image."""

    config = config or BaselineBenchmarkConfig()
    total_start = perf_counter()
    start = perf_counter()
    pairs = make_pairs(
        images,
        scene_graph=scene_graph,
        prefilter=None,
        symmetrize=True,
    )
    pair_construction = perf_counter() - start
    unordered_edges = tuple(
        sorted(
            {
                unordered_edge(int(first["idx"]), int(second["idx"]))
                for first, second in pairs
            }
        )
    )
    if not is_connected(len(images), list(unordered_edges)):
        raise ValueError(f"scene graph {scene_graph!r} is disconnected")

    output, cache_stats = inference_with_encoder_cache(pairs, model, device)
    (
        optimizer,
        alignment_loss,
        optimizer_construction,
        global_alignment,
    ) = align_cached_output(output, device, config)
    timings = ReconstructionTimings(
        pair_construction=pair_construction,
        pairwise_inference=cache_stats.total_seconds,
        optimizer_construction=optimizer_construction,
        global_alignment=global_alignment,
        total=perf_counter() - total_start,
    )
    return ReconstructionResult(
        optimizer=optimizer,
        scene_graph=scene_graph,
        unordered_edges=unordered_edges,
        directed_pair_evaluations=len(pairs),
        alignment_loss=alignment_loss,
        timings=timings,
        encoder_cache_stats=cache_stats,
    )


def _run_pairs(
    images: list[dict],
    pairs: list[tuple[dict, dict]],
    model: Any,
    device: str,
    scene_graph: str,
    config: BaselineBenchmarkConfig | None,
    pair_construction: float,
) -> ReconstructionResult:
    """Shared measured execution after pair construction."""

    config = config or BaselineBenchmarkConfig()
    total_start = perf_counter()
    unordered_edges = tuple(
        sorted(
            {
                unordered_edge(int(first["idx"]), int(second["idx"]))
                for first, second in pairs
            }
        )
    )
    if not is_connected(len(images), list(unordered_edges)):
        raise ValueError(f"scene graph {scene_graph!r} is disconnected")
    if len(pairs) != 2 * len(unordered_edges):
        raise ValueError("official symmetrized graph did not contain two directions per edge")

    start = perf_counter()
    output = inference(
        pairs,
        model,
        device,
        batch_size=config.inference_batch_size,
        verbose=False,
    )
    pairwise_inference = perf_counter() - start

    (
        optimizer,
        alignment_loss,
        optimizer_construction,
        global_alignment,
    ) = align_cached_output(output, device, config)
    timings = ReconstructionTimings(
        pair_construction=pair_construction,
        pairwise_inference=pairwise_inference,
        optimizer_construction=optimizer_construction,
        global_alignment=global_alignment,
        total=pair_construction + perf_counter() - total_start,
    )
    return ReconstructionResult(
        optimizer=optimizer,
        scene_graph=scene_graph,
        unordered_edges=unordered_edges,
        directed_pair_evaluations=len(pairs),
        alignment_loss=alignment_loss,
        timings=timings,
    )
