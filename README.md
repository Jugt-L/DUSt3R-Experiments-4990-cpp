# Improving DUSt3R Without Retraining: Encoder Caching, Monocular Depth Fusion, and Memory-Efficient Global Alignment

ECE 4990 — Giovanni Zamora, Luis Rodriguez, Armando Rodriguez

This project evaluates three modifications to frozen DUSt3R: **A**, reuse encoder features across directed image pairs; **B**, prediction-only scale alignment and fixed 50/50 fusion with MoGe-2 camera-z depth; and **C**, detached chunked global alignment with the original objective and one Adam update per step. No model retraining is required.

## 1. Setup

Use Linux or Windows with WSL2, Git, Python 3.11 and Conda. CPU execution is supported; CUDA is optional for the encoder-cache scripts. The included C runner and MoGe input-preparation script run on CPU. A small number of overlapping photographs is recommended. Install compatible PyTorch and torchvision builds from https://pytorch.org/get-started/locally/; the GPU must support the selected CUDA build. Internet access is needed for dependencies and initial model downloads.

Run these commands in a Bash terminal from a directory in which both repositories can be created:

```bash
git clone https://github.com/Jugt-L/DUSt3R-Experiments-4990-cpp.git
git clone --recursive https://github.com/naver/dust3r.git
cd dust3r
git checkout 4c24a6ebf04809f2cfe59915e51779c8984aaa40
git submodule update --init --recursive
conda create -n dust3r4990 python=3.11 cmake=3.14.0 -y
conda activate dust3r4990
```

After installing the appropriate PyTorch and torchvision build, run:

```bash
python -m pip install -r requirements.txt
python -m pip install -r ../DUSt3R-Experiments-4990-cpp/requirements-extra.txt
cp -R ../DUSt3R-Experiments-4990-cpp/multi_view .
cp -R ../DUSt3R-Experiments-4990-cpp/scripts .
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

These steps overlay only the project modules and scripts onto the pinned upstream checkout. The original pretrained DUSt3R 512-DPT model is loaded automatically by the scripts from Hugging Face: https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt. For offline or reproducible use, download the revision recorded in `docs/detached_independent_manifest.md` and pass its local checkpoint path. The official upstream installation guide is https://github.com/naver/dust3r. Optional compiled CUDA kernels are not required for the basic CPU workflow.

## 2. Run the experiments

Run from the DUSt3R checkout root. Replace `/data/view0.jpg`, `/data/view1.jpg`, `/data/view2.jpg` with three overlapping RGB images in the desired order. Use the same images in every comparison.

### A — encoder cache

```bash
python scripts/check_encoder_cache_equivalence.py /data/view0.jpg /data/view1.jpg /data/view2.jpg --scene-graph complete --device cpu
python scripts/benchmark_encoder_cache_e2e.py /data/view0.jpg /data/view1.jpg /data/view2.jpg --scene-graph complete --device cpu
```

Use `--device cuda` on a supported NVIDIA GPU. The archive implementation groups equal-shaped images during encoding; numerical equality is tested, not guaranteed on CUDA. The full benchmark uses 300 alignment iterations by default. JSON results are printed to the terminal.

### C — dense versus detached global alignment (CPU)

Generate a trusted local pair-prediction cache once, then run both methods on that identical cache. Output directories and the cache filename must not already exist.

```bash
python scripts/reproduce_detached_alignment.py --images /data/view0.jpg /data/view1.jpg /data/view2.jpg --write-pair-cache pairs.pt --method dense --output initial_run
python scripts/reproduce_detached_alignment.py --pair-cache pairs.pt --method dense --output dense_run
python scripts/reproduce_detached_alignment.py --pair-cache pairs.pt --method detached --output detached_run
```

Both arms use the original 300-step cosine schedule and Adam. `summary.json` reports alignment time, loss and Linux peak RSS. `geometry.pt` contains depths, confidence, intrinsics and poses. Equal-sized processed images also produce `depth_inputs_for_fusion.npz`. Do not load pair caches from untrusted sources.

### B — MoGe-2 fusion (CPU)

If you already have a trusted `.npz` with `dust3r_depth`, `moge_depth`, `moge_valid` and optionally `confidence`, all shaped `(N,H,W)`, run:

```bash
python scripts/reproduce_fusion.py --input depths.npz --output fused.npz
```

To prepare the MoGe inputs from photographs, install the pinned upstream MoGe revision from the DUSt3R checkout root:

```bash
git clone https://github.com/microsoft/MoGe.git ../MoGe
git -C ../MoGe checkout 74fbce054ebed49800de42d0ad0e83495065719a
python -m pip install -r ../MoGe/requirements.txt
```

Set `FOV0`, `FOV1` and `FOV2` to the actual calibrated horizontal fields of view in degrees for the processed image grids (do not guess them). Use the same ordered images as the dense run. Then:

```bash
python scripts/prepare_fusion_inputs.py --images /data/view0.jpg /data/view1.jpg /data/view2.jpg --fov-degrees "$FOV0" "$FOV1" "$FOV2" --dust3r-depths dense_run/depth_inputs_for_fusion.npz --moge-source ../MoGe --output depths.npz
python scripts/reproduce_fusion.py --input depths.npz --output fused.npz
```

The MoGe-2 checkpoint is https://huggingface.co/Ruicheng/moge-2-vitb-normal. The output contains aligned prior depth, fused depth, scale and anchor masks. The multiplier is `exp(median(log(D) - log(M)))`; blending defaults to 0.5 and invalid prior values preserve DUSt3R. The `--blend-weight` option permits sensitivity experiments without changing the frozen default.

## 3. Tests

```bash
python -m pytest -q multi_view/tests
```

For a quick test without pretrained weights or upstream model dependencies, install NumPy, SciPy and pytest and run this from the project repository root:

```bash
python -m pytest -q multi_view/tests/test_naive_fusion.py multi_view/tests/test_monocular_prior.py multi_view/tests/test_camera_z_unprojection.py multi_view/tests/test_pointcloud_metrics.py multi_view/tests/test_geometry_eval_no_gt_leakage.py multi_view/tests/test_safe_fallback.py
```

## 4. Datasets and recorded results

- TUM RGB-D: https://cvg.cit.tum.de/data/datasets/rgbd-dataset
- ETH3D: https://www.eth3d.net/datasets
- Redwood RGB-D (Open3D sample): https://www.open3d.org/docs/latest/python_api/open3d.data.SampleRedwoodRGBDImages.html

Download the appropriate data directly from the publishers. The archived C protocol records TUM `fr2/desk`, ETH3D `courtyard` and `relief_2`, exact view-selection rules, calibration, masks, and scoring in `docs/detached_independent_manifest.md`. See `docs/source_package.md` for the archived A/B results, expected fusion input formats and detailed reproduction notes. The original reported CPU measurements include 1.92x pair-inference speedup (A), scene-specific AbsRel reductions on TUM600 and ETH3D office (B), and lower alignment time and peak RSS in the validated CPU C experiments.

## 5. Scope and reproducibility

This release contains the supplied A/B/C source modules, five runnable experiment/preparation entry points, tests, and CPU protocol descriptions. It does **not** include pretrained weights, raw datasets, raw result arrays, the later GPU `lab.py` implementation, the original full benchmark-scoring orchestrator, or a verified full-density modified GLB exporter. The above commands exercise the included methods; they do not by themselves reproduce every figure and table in the paper. Original benchmark reproduction and the updated GPU configuration require their corresponding source, inputs, manifests and evaluators. The official DUSt3R demo can export GLB from the unmodified baseline using `python demo.py --model_name DUSt3R_ViTLarge_BaseDecoder_512_dpt --image_size 512 --device cpu`; this is not the combined modified pipeline.

## 6. Attribution

- Wang et al., *DUSt3R: Geometric 3D Vision Made Easy*, CVPR 2024: https://github.com/naver/dust3r
- Wang et al., *MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details*, 2025: https://github.com/microsoft/MoGe

Respect the original DUSt3R CC BY-NC-SA 4.0 license and notices, MoGe's license and checkpoint/data terms. The team must confirm and include appropriate licensing for its own source before public distribution. No model weights or datasets are redistributed here.
