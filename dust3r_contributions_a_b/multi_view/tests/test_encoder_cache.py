"""Checkpoint-free encoder-cache behavior tests."""

from __future__ import annotations

import pytest
import torch

from multi_view.encoder_cache import inference_with_encoder_cache


def test_encoder_cache_rejects_empty_pairs() -> None:
    with pytest.raises(ValueError, match="at least one pair"):
        inference_with_encoder_cache([], object(), "cpu")


def test_encoder_cache_rejects_reused_index_with_different_shape() -> None:
    first = {"idx": 0, "img": torch.zeros((1, 3, 8, 8))}
    conflicting = {"idx": 0, "img": torch.zeros((1, 3, 8, 16))}
    second = {"idx": 1, "img": torch.zeros((1, 3, 8, 8))}
    with pytest.raises(ValueError, match="inconsistent"):
        inference_with_encoder_cache(
            [(first, second), (conflicting, second)], object(), "cpu"
        )
