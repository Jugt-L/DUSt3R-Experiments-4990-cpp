"""Ensure production fusion helpers remain free of ground-truth inputs."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FUSION_MODULES = (
    ROOT / "multi_view/monocular_prior/naive_fusion.py",
    ROOT / "multi_view/monocular_prior/alignment.py",
)


# Names that would indicate GT loaders / GT depth entering the fusion path.
# ``reference_depth`` in alignment.py means the DUSt3R prediction used as the
# alignment target, not ground truth.
FORBIDDEN_NAMES = {
    "ground_truth",
    "gt_depth",
    "load_tum_depth",
    "load_eth3d_camera_z_depth",
    "shared_median_scale",
}


def _names_used(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def test_fusion_modules_do_not_reference_ground_truth_symbols() -> None:
    for path in FUSION_MODULES:
        used = _names_used(path)
        leaked = FORBIDDEN_NAMES & used
        assert not leaked, f"{path.name} references {sorted(leaked)}"


def test_blend_depths_signature_has_no_ground_truth_parameter() -> None:
    from multi_view.monocular_prior.naive_fusion import blend_depths
    import inspect

    params = set(inspect.signature(blend_depths).parameters)
    assert "reference" not in params
    assert "ground_truth" not in params
    assert "gt" not in params
