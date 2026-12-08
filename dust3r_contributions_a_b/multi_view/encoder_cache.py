"""Frozen DUSt3R encoder caching with unchanged decoder and heads."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import torch

from dust3r.inference import check_if_same_size
from dust3r.utils.device import collate_with_cat, to_cpu


@dataclass(frozen=True)
class EncoderCacheStats:
    """Measured work and resident feature size for cached inference."""

    unique_images_encoded: int
    directed_pairs_decoded: int
    encoder_seconds: float
    decoder_seconds: float
    feature_cache_bytes: int
    total_seconds: float


def _image_index(view: dict) -> int:
    index = view["idx"]
    if isinstance(index, torch.Tensor):
        return int(index.reshape(-1)[0])
    if isinstance(index, (list, tuple)):
        return int(index[0])
    return int(index)


def _true_shape(view: dict) -> torch.Tensor:
    if "true_shape" in view:
        shape = torch.as_tensor(view["true_shape"])
        return shape[None] if shape.ndim == 1 else shape
    image = view["img"]
    return torch.tensor(image.shape[-2:])[None]


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


@torch.no_grad()
def inference_with_encoder_cache(
    pairs: list[tuple[dict, dict]],
    model: Any,
    device: str,
) -> tuple[dict, EncoderCacheStats]:
    """Infer directed pairs while encoding each indexed image exactly once.

    Pair-specific decoder/head computation is unchanged. Inputs must use a
    stable unique ``idx`` for each processed image.
    """

    if not pairs:
        raise ValueError("at least one pair is required")
    total_start = perf_counter()
    images: dict[int, dict] = {}
    for pair in pairs:
        for view in pair:
            index = _image_index(view)
            previous = images.setdefault(index, view)
            if previous["img"].shape != view["img"].shape:
                raise ValueError(f"image index {index} has inconsistent tensor shapes")

    # Encode together only images with identical processed tensor dimensions.
    # There are no batch-dependent encoder layers, so this preserves the
    # per-image function while reducing launch and Python overhead.
    grouped: dict[tuple[int, int], list[tuple[int, dict]]] = {}
    for index, view in sorted(images.items()):
        grouped.setdefault(tuple(view["img"].shape[-2:]), []).append((index, view))

    start = perf_counter()
    cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    with torch.cuda.amp.autocast(enabled=False):
        for group in grouped.values():
            image_batch = torch.cat(
                [view["img"] for _, view in group], dim=0
            ).to(device)
            shape_batch = torch.cat(
                [_true_shape(view) for _, view in group], dim=0
            )
            features, positions, _ = model._encode_image(image_batch, shape_batch)
            for offset, (index, _) in enumerate(group):
                cache[index] = (
                    features[offset : offset + 1],
                    positions[offset : offset + 1],
                    shape_batch[offset : offset + 1],
                )
    encoder_seconds = perf_counter() - start
    feature_cache_bytes = sum(
        _tensor_bytes(features) + _tensor_bytes(positions)
        for features, positions, _ in cache.values()
    )

    start = perf_counter()
    records = []
    with torch.cuda.amp.autocast(enabled=False):
        for first_view, second_view in pairs:
            first = _image_index(first_view)
            second = _image_index(second_view)
            features_first, positions_first, shape_first = cache[first]
            features_second, positions_second, shape_second = cache[second]
            decoded_first, decoded_second = model._decoder(
                features_first,
                positions_first,
                features_second,
                positions_second,
            )
            prediction_first = model._downstream_head(
                1,
                [token.float() for token in decoded_first],
                shape_first,
            )
            prediction_second = model._downstream_head(
                2,
                [token.float() for token in decoded_second],
                shape_second,
            )
            prediction_second["pts3d_in_other_view"] = prediction_second.pop("pts3d")
            records.append(
                to_cpu(
                    {
                        "view1": collate_with_cat([first_view]),
                        "view2": collate_with_cat([second_view]),
                        "pred1": prediction_first,
                        "pred2": prediction_second,
                        "loss": None,
                    }
                )
            )
    decoder_seconds = perf_counter() - start
    multiple_shapes = not check_if_same_size(pairs)
    output = collate_with_cat(records, lists=multiple_shapes)
    stats = EncoderCacheStats(
        unique_images_encoded=len(cache),
        directed_pairs_decoded=len(pairs),
        encoder_seconds=encoder_seconds,
        decoder_seconds=decoder_seconds,
        feature_cache_bytes=feature_cache_bytes,
        total_seconds=perf_counter() - total_start,
    )
    return output, stats
