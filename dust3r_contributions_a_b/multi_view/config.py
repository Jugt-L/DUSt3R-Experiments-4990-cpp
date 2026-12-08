"""Frozen configuration for the DUSt3R encoder-cache benchmark."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BaselineBenchmarkConfig:
    """Frozen settings shared by official graph baselines."""

    alignment_iterations: int = 300
    alignment_schedule: str = "cosine"
    alignment_learning_rate: float = 0.01
    inference_batch_size: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        if self.alignment_iterations < 1:
            raise ValueError("alignment_iterations must be positive")
        if self.alignment_schedule not in {"linear", "cosine"}:
            raise ValueError("alignment_schedule must be linear or cosine")
        if self.alignment_learning_rate <= 0:
            raise ValueError("alignment_learning_rate must be positive")
        if self.inference_batch_size < 1:
            raise ValueError("inference_batch_size must be positive")
