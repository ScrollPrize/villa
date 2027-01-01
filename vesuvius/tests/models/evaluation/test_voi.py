"""Offline unit tests for VOI union-dilution and GT-support merge diagnostics."""

from __future__ import annotations

import importlib
import math
import sys
from types import ModuleType

import numpy as np
import pytest
import torch
from scipy.ndimage import generate_binary_structure
from scipy.ndimage import label as ndi_label

BASE_KEYS = {"voi_total", "voi_split", "voi_merge", "voi_score"}
DIAGNOSTIC_KEYS = {
    "voi_gt_only_split",
    "voi_gt_only_merge",
    "union_dilution_ratio",
    "n_merged_gt_components",
    "merged_gt_voxel_fraction",
}


def _scipy_label_components(mask, *, connectivity, threads=0, out=None):
    """Fallback matching vc_reader.geometry.label_components when native module is absent."""
    arr = np.asarray(mask) != 0
    if arr.ndim == 2:
        rank = 1 if connectivity in (4, 6) else 2
    elif arr.ndim == 3:
        rank = {6: 1, 18: 2, 26: 3}[connectivity]
    else:
        raise ValueError(f"Unsupported mask ndim: {arr.ndim}")
    labels, count = ndi_label(arr, structure=generate_binary_structure(arr.ndim, rank))
    return labels.astype(np.int32, copy=False), int(count)


def _load_voi_module():
    try:
        import vc_reader.geometry  # noqa: F401
    except ModuleNotFoundError:
        replacements = {}
        for name in ("vc_reader", "vc_reader.geometry"):
            replacements[name] = sys.modules.get(name)
        vc_pkg = ModuleType("vc_reader")
        vc_pkg.__path__ = []
        vc_geom = ModuleType("vc_reader.geometry")
        vc_geom.label_components = _scipy_label_components
        sys.modules["vc_reader"] = vc_pkg
        sys.modules["vc_reader.geometry"] = vc_geom
        try:
            sys.modules.pop("vesuvius.models.evaluation.voi", None)
            return importlib.import_module("vesuvius.models.evaluation.voi")
        finally:
            for name, previous in reversed(list(replacements.items())):
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous
    return importlib.import_module("vesuvius.models.evaluation.voi")


voi = _load_voi_module()


def _to_5d(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.uint8))[None, None, ...]


def _make_parallel_sheets_1x96x96() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct a singleton-depth 1x96x96 four-sheet cross-section matching the
    Paper 18 union-dilution regime:
      - gt: 4 horizontal sheets (4 px thick, separated by 8 px gaps)
      - pred_merged: gt plus a 2 px bridge joining sheets 0 and 1
      - pred_diluted: pred_merged plus a disjoint background false-positive block
    """
    gt = np.zeros((1, 96, 96), dtype=np.uint8)
    row_ranges = [(8, 12), (20, 24), (32, 36), (44, 48)]
    for r0, r1 in row_ranges:
        gt[0, r0:r1, 8:88] = 1

    pred_merged = gt.copy()
    pred_merged[0, 12:20, 46:48] = 1

    pred_diluted = pred_merged.copy()
    pred_diluted[0, 62:90, 8:88] = 1
    return gt, pred_merged, pred_diluted


def test_default_return_keys_backward_compatible():
    gt, pred_merged, _ = _make_parallel_sheets_1x96x96()
    gt_t = _to_5d(gt)
    pred_t = _to_5d(pred_merged)

    direct = voi.compute_voi(pred_t, gt_t)
    assert set(direct.keys()) == BASE_KEYS
    for v in direct.values():
        assert isinstance(v, float)
        assert math.isfinite(v)

    metric = voi.VOIMetric()
    res = metric.update(pred_t, gt_t)
    assert set(res.keys()) == BASE_KEYS
    agg = metric.aggregate()
    assert set(agg.keys()) == BASE_KEYS
    for k in BASE_KEYS:
        assert float(agg[k]) == pytest.approx(direct[k])


def test_include_diagnostics_and_base_metric_aggregate():
    gt, pred_merged, pred_diluted = _make_parallel_sheets_1x96x96()
    gt_t = _to_5d(gt)
    merged_t = _to_5d(pred_merged)
    diluted_t = _to_5d(pred_diluted)

    base_only = voi.compute_voi(merged_t, gt_t)
    with_diag = voi.compute_voi(merged_t, gt_t, include_diagnostics=True)
    assert set(with_diag.keys()) == BASE_KEYS | DIAGNOSTIC_KEYS
    for k in BASE_KEYS:
        assert with_diag[k] == pytest.approx(base_only[k])
    for v in with_diag.values():
        assert isinstance(v, float)
        assert math.isfinite(v)

    metric_default = voi.VOIMetric()
    override_res = metric_default.compute(merged_t, gt_t, include_diagnostics=True)
    assert set(override_res.keys()) == BASE_KEYS | DIAGNOSTIC_KEYS
    assert set(metric_default.compute(merged_t, gt_t).keys()) == BASE_KEYS

    metric = voi.VOIMetric(include_diagnostics=True)
    r1 = metric.update(merged_t, gt_t)
    r2 = metric.update(diluted_t, gt_t)
    agg = metric.aggregate()
    assert set(agg.keys()) == BASE_KEYS | DIAGNOSTIC_KEYS
    for k in BASE_KEYS | DIAGNOSTIC_KEYS:
        assert math.isfinite(float(agg[k]))
        assert float(agg[k]) == pytest.approx(0.5 * (r1[k] + r2[k]))

    # Helper matches compute_voi diagnostics on 3D numpy arrays and 5D tensors.
    helper_3d = voi.diagnose_voi_merges(pred_merged.astype(bool), gt.astype(np.uint16))
    helper_5d = voi.diagnose_voi_merges(merged_t, gt_t)
    assert set(helper_3d.keys()) == DIAGNOSTIC_KEYS
    assert set(helper_5d.keys()) == DIAGNOSTIC_KEYS
    for k in DIAGNOSTIC_KEYS:
        assert helper_3d[k] == pytest.approx(with_diag[k])
        assert helper_5d[k] == pytest.approx(with_diag[k])


def test_synthetic_1x96x96_union_dilution_exposes_merged_sheets():
    gt, pred_merged, pred_diluted = _make_parallel_sheets_1x96x96()
    gt_t = _to_5d(gt)
    merged_t = _to_5d(pred_merged)
    diluted_t = _to_5d(pred_diluted)

    res_merged = voi.compute_voi(merged_t, gt_t, include_diagnostics=True)
    res_diluted = voi.compute_voi(diluted_t, gt_t, include_diagnostics=True)

    gt_count = int(gt.sum())
    merged_union = int((gt | pred_merged).sum())
    diluted_union = int((gt | pred_diluted).sum())

    # Adding disjoint false background strictly lowers union voi_merge and raises voi_score.
    assert res_diluted["voi_merge"] < res_merged["voi_merge"]
    assert res_diluted["voi_score"] > res_merged["voi_score"]

    # Dilution ratio tracks |GT U PR| / max(1, |GT|) exactly.
    assert res_merged["union_dilution_ratio"] == pytest.approx(merged_union / gt_count)
    assert res_diluted["union_dilution_ratio"] == pytest.approx(diluted_union / gt_count)
    assert res_diluted["union_dilution_ratio"] > res_merged["union_dilution_ratio"] > 1.0
    assert res_diluted["union_dilution_ratio"] > 2.0

    # GT-support VOI and merge attribution remain completely invariant to false background.
    assert res_diluted["voi_gt_only_merge"] == pytest.approx(res_merged["voi_gt_only_merge"])
    assert res_diluted["voi_gt_only_split"] == pytest.approx(res_merged["voi_gt_only_split"])
    assert res_diluted["voi_gt_only_merge"] > res_diluted["voi_merge"]
    assert res_merged["voi_gt_only_merge"] > 0.0
    assert res_merged["voi_gt_only_split"] == pytest.approx(0.0)
    assert res_merged["n_merged_gt_components"] == pytest.approx(2.0)
    assert res_diluted["n_merged_gt_components"] == pytest.approx(2.0)
    assert res_merged["merged_gt_voxel_fraction"] == pytest.approx(0.5)
    assert res_diluted["merged_gt_voxel_fraction"] == pytest.approx(0.5)


def test_component_attribution_edge_cases_and_masking():
    # Chain merge across 3 of 4 unequal GT components: g1(20), g2(20), g3(20), g4(40).
    gt = np.zeros((1, 32, 32), dtype=np.uint8)
    gt[0, 2:4, 2:12] = 1   # 20 px
    gt[0, 8:10, 2:12] = 1  # 20 px
    gt[0, 14:16, 2:12] = 1  # 20 px
    gt[0, 22:26, 2:12] = 1  # 40 px
    pred = np.zeros_like(gt)
    pred[0, 2:10, 4:6] = 1   # bridges g1 & g2
    pred[0, 8:16, 8:10] = 1  # bridges g2 & g3
    pred[0, 22:26, 2:12] = 1
    diag = voi.diagnose_voi_merges(pred, gt)
    assert diag["n_merged_gt_components"] == pytest.approx(3.0)
    assert diag["merged_gt_voxel_fraction"] == pytest.approx(60.0 / 100.0)

    # Pure split of one GT component produces zero merged GT components.
    pred_split = gt.copy()
    pred_split[0, 2:4, 6:8] = 0
    diag_split = voi.diagnose_voi_merges(pred_split, gt)
    assert diag_split["voi_gt_only_split"] > 0.0
    assert diag_split["voi_gt_only_merge"] == pytest.approx(0.0)
    assert diag_split["n_merged_gt_components"] == pytest.approx(0.0)
    assert diag_split["merged_gt_voxel_fraction"] == pytest.approx(0.0)

    # Empty prediction on multi-sheet GT: background must not count as a merged PR component.
    diag_empty_pr = voi.diagnose_voi_merges(np.zeros_like(gt), gt)
    assert diag_empty_pr["voi_gt_only_merge"] > 0.0
    assert diag_empty_pr["union_dilution_ratio"] == pytest.approx(1.0)
    assert diag_empty_pr["n_merged_gt_components"] == pytest.approx(0.0)
    assert diag_empty_pr["merged_gt_voxel_fraction"] == pytest.approx(0.0)

    # Empty GT with non-empty prediction uses max(1, |GT|) = 1 and stays finite.
    pr_only = np.zeros((1, 8, 8), dtype=np.uint8)
    pr_only[0, 1:3, 1:4] = 1
    diag_empty_gt = voi.diagnose_voi_merges(pr_only, np.zeros_like(pr_only))
    assert diag_empty_gt["voi_gt_only_split"] == pytest.approx(0.0)
    assert diag_empty_gt["voi_gt_only_merge"] == pytest.approx(0.0)
    assert diag_empty_gt["union_dilution_ratio"] == pytest.approx(6.0)
    assert diag_empty_gt["n_merged_gt_components"] == pytest.approx(0.0)
    assert diag_empty_gt["merged_gt_voxel_fraction"] == pytest.approx(0.0)

    # Both empty short-circuits cleanly.
    zeros = _to_5d(np.zeros((1, 8, 8), dtype=np.uint8))
    res_both_empty = voi.compute_voi(zeros, zeros, include_diagnostics=True)
    assert res_both_empty["voi_score"] == pytest.approx(1.0)
    for k in DIAGNOSTIC_KEYS:
        assert res_both_empty[k] == pytest.approx(0.0)

    # Valid mask and ignore_index exclude the bridge region cleanly.
    valid_mask = np.ones_like(gt, dtype=bool)
    valid_mask[0, 4:8, :] = False
    valid_mask[0, 10:14, :] = False
    diag_masked = voi.diagnose_voi_merges(pred, gt, mask=valid_mask)
    assert diag_masked["n_merged_gt_components"] == pytest.approx(0.0)
    assert diag_masked["merged_gt_voxel_fraction"] == pytest.approx(0.0)

    gt_ign = gt.copy()
    gt_ign[0, 4:8, :] = 255
    gt_ign[0, 10:14, :] = 255
    diag_ign = voi.diagnose_voi_merges(pred, gt_ign, ignore_index=255)
    assert diag_ign["n_merged_gt_components"] == pytest.approx(0.0)
    assert diag_ign["merged_gt_voxel_fraction"] == pytest.approx(0.0)

    # 3D connectivity distinguishes a diagonal bridge (6 vs 26).
    gt_3d = np.zeros((3, 8, 8), dtype=np.uint8)
    gt_3d[0, 1:3, 1:3] = 1
    gt_3d[2, 3:5, 3:5] = 1
    pred_diag = gt_3d.copy()
    pred_diag[1, 2, 2] = 1
    d6 = voi.diagnose_voi_merges(pred_diag, gt_3d, connectivity=6)
    d26 = voi.diagnose_voi_merges(pred_diag, gt_3d, connectivity=26)
    assert d6["n_merged_gt_components"] == pytest.approx(0.0)
    assert d26["n_merged_gt_components"] == pytest.approx(2.0)
    assert d26["merged_gt_voxel_fraction"] == pytest.approx(1.0)


def test_bfloat16_and_multichannel_batch():
    gt, pred_merged, pred_diluted = _make_parallel_sheets_1x96x96()
    gt_batch = torch.from_numpy(np.stack([gt, gt])[:, None, ...]).to(torch.bfloat16)
    pred_fg = torch.from_numpy(np.stack([pred_merged, pred_diluted])[:, None, ...]).to(torch.float32)
    pred_logits = torch.cat([1.0 - pred_fg, pred_fg], dim=1)

    res = voi.compute_voi(pred_logits, gt_batch, include_diagnostics=True)
    assert set(res.keys()) == BASE_KEYS | DIAGNOSTIC_KEYS
    for v in res.values():
        assert math.isfinite(v)
    assert res["n_merged_gt_components"] == pytest.approx(2.0)
    assert res["merged_gt_voxel_fraction"] == pytest.approx(0.5)
