# Contributions A and B — source package

This archive contains only the source code for the two validated contributions:

- **A — exact DUSt3R encoder cache.** Each unique image is encoded once; all
  directed pairs are decoded from the cached encoder tokens. Predictions are
  bitwise identical to the stock `dust3r.inference` path.
- **B — frozen DUSt3R + MoGe-2 fusion.** One global prediction-only median-log
  scale aligns MoGe camera-z depth to DUSt3R, followed by a fixed 50/50
  camera-z blend that preserves DUSt3R wherever MoGe is invalid.

No datasets, prediction caches, result files, figures, or other contributions
are included.

## Layout

```
multi_view/
  encoder_cache.py                 # A: cached inference implementation
  reconstruction_pipeline.py       # A: official reconstruction with/without cache
  config.py                        # frozen benchmark settings
  graph_connectivity.py            # graph/edge helpers used by A
  monocular_prior/
    alignment.py                   # B: prediction-only median-log scale
    naive_fusion.py                # B: camera-z blend
    geometry_conventions.py        # B: camera-z backprojection / intrinsics
    pointcloud_evaluation.py       # B: camera-z point-cloud helpers
    interface.py                   # B: prior protocol dataclasses
  tests/                           # unit and no-GT-leakage tests
scripts/
  check_encoder_cache_equivalence.py   # A: pairwise equivalence + timing
  benchmark_encoder_cache_e2e.py       # A: pairwise + full reconstruction timing
  reproduce_fusion.py                  # B: apply alignment + 50/50 blend to cached depths
```

## Requirements

- Python 3.10+
- NumPy, SciPy, pytest
- For Contribution A only: the official DUSt3R repository at commit
  `4c24a6ebf04809f2cfe59915e51779c8984aaa40` and the checkpoint
  `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt`.
- PyTorch with a working CPU or CUDA device.

Place this package's `multi_view/` and `scripts/` directories at the root of the
DUSt3R checkout (or add this archive root to `PYTHONPATH`). Contribution B's
modules themselves require only NumPy and SciPy; the top-level
`multi_view/__init__.py` intentionally re-exports nothing so they can be
imported without the DUSt3R runtime.

## Contribution A — exact encoder cache

Method: encode every indexed image once with `model._encode_image`, store the
encoder features/positions, then run the unchanged decoder and downstream heads
for every directed pair. No model weights, decoder math, or heads are modified.

Verify bitwise equivalence and pairwise speedup on real images:

```bash
python scripts/check_encoder_cache_equivalence.py \
  /path/to/image_0.jpg /path/to/image_1.jpg /path/to/image_2.jpg \
  --scene-graph complete --device cuda
```

Measure pairwise and full-reconstruction speedups:

```bash
python scripts/benchmark_encoder_cache_e2e.py \
  /path/to/image_0.jpg /path/to/image_1.jpg /path/to/image_2.jpg \
  --scene-graph complete --device cuda
```

The script reports, for every output tensor, `bitwise_identical`,
`max_absolute_error`, and the pairwise/e2e speedups. Reference measurements on
the original workstation were **1.92x** pairwise and **1.44x** end-to-end
(standalone DUSt3R, 300 alignment iterations). Speedup ratios are
hardware-dependent; equivalence is exact.

## Contribution B — prediction-only MoGe scale + fixed 50/50 fusion

Method, for each scene:

1. Build anchors from mutually valid pixels, keeping the top 50% of DUSt3R
   confidence (`high_confidence_anchor_masks`, quantile 0.5).
2. Estimate one global positive scale
   `s = median(log D_dust3r - log D_moge)` over anchors (`robust_log_scale`).
   No additive shift and no ground truth.
3. Align `D_moge <- s * D_moge`.
4. Fuse with `blend_depths(..., weight=0.5)`:
   `D = 0.5*D_dust3r + 0.5*D_moge_aligned` where MoGe is valid; otherwise keep
   `D_dust3r` exactly.

Apply it to cached depth maps:

```bash
python scripts/reproduce_fusion.py --input depths.npz --output fused.npz
```

Input `.npz` keys (N frames, fixed H x W):

| Key | Shape | Meaning |
|---|---|---|
| `dust3r_depth` | `(N,H,W)` float | DUSt3R camera-z depth |
| `moge_depth` | `(N,H,W)` float | MoGe camera-z depth |
| `moge_valid` | `(N,H,W)` bool | MoGe validity mask |
| `confidence` | `(N,H,W)` float, optional | DUSt3R confidence for anchors |

Output `.npz` keys: `fused_depth`, `aligned_moge_depth`, `scale`,
`anchor_masks`. The script also checks that unsupported pixels are exactly
DUSt3R and that supported pixels follow the declared blend.

Reference held-out outcomes under the frozen protocol (datasets not included):

| Scene | DUSt3R AbsRel | MoGe AbsRel | 50/50 AbsRel | DUSt3R F@5cm | 50/50 F@5cm |
|---|---:|---:|---:|---:|---:|
| TUM600 | 0.06170 | 0.04494 | **0.04399** | 0.8875 | **0.9572** |
| ETH3D office | 0.03572 | 0.03580 | **0.02535** | 0.7489 | **0.9139** |

Chamfer (m): TUM600 0.02427 -> **0.01766**; ETH3D 0.03774 -> **0.02543**.
Poses and intrinsics are unchanged by fusion.

## Tests

```bash
pytest multi_view/tests/test_encoder_cache.py \
       multi_view/tests/test_naive_fusion.py \
       multi_view/tests/test_monocular_prior.py \
       multi_view/tests/test_camera_z_unprojection.py \
       multi_view/tests/test_pointcloud_metrics.py \
       multi_view/tests/test_geometry_eval_no_gt_leakage.py -q
```

The encoder-cache test imports DUSt3R, so run the full command from a DUSt3R
checkout (or with the checkout on `PYTHONPATH`). The fusion tests need only
NumPy/SciPy and can be run alone. `test_geometry_eval_no_gt_leakage.py`
statically checks that the fusion modules never reference ground-truth symbols.

## Notes

- The cache is exact because encoder layers are per-image and batch-independent;
  the package groups images only by identical processed tensor shape.
- Contribution B is deliberately fixed at weight 0.5 and anchor quantile 0.5;
  the `--blend-weight` flag exists only for ablation and is not the validated
  setting.
- No ground truth enters alignment, fusion, or any inference path.
