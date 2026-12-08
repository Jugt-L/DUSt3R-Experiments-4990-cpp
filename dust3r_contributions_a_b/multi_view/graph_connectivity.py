"""Canonical edge accounting and connectivity checks."""

from __future__ import annotations

from collections import deque


def unordered_edge(first: int, second: int) -> tuple[int, int]:
    """Return a canonical non-self unordered edge."""

    if first == second:
        raise ValueError("self edges are not valid image pairs")
    return (first, second) if first < second else (second, first)


def is_connected(
    image_count: int,
    edges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
) -> bool:
    """Return whether every indexed image belongs to one graph component."""

    if image_count < 1:
        raise ValueError("image_count must be positive")
    adjacency = [set() for _ in range(image_count)]
    for first, second in edges:
        if not (0 <= first < image_count and 0 <= second < image_count):
            raise ValueError("edge endpoint is outside the image range")
        first, second = unordered_edge(first, second)
        adjacency[first].add(second)
        adjacency[second].add(first)
    visited = {0}
    queue = deque([0])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency[node] - visited:
            visited.add(neighbor)
            queue.append(neighbor)
    return len(visited) == image_count
