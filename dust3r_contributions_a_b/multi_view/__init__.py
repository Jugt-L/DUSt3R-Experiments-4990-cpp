"""Source package for Contributions A and B.

A: exact per-image DUSt3R encoder cache.
B: prediction-only MoGe scale alignment plus fixed 50/50 camera-z fusion.

This ``__init__`` intentionally re-exports nothing so that the fusion modules
(Contribution B) can be imported without the DUSt3R runtime installed.
"""
