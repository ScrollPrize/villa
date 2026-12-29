"""Component-consistent whole-object DT targets and cosine DT warmup."""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

if str(os.environ.get("MPLBACKEND", "")).startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pytest
import torch

from config import Config
from dt_targets import (
    compute_patch_dt_target_cache,
    extract_patch_winding_constraints,
    snap_component_patch_targets,
)
from fit_spiral import (
    get_dt_loss_eligibility,
    get_dt_warmup_scale,
)
from spiral_helpers import SequenceChain
from theta_crossing_map import ThetaCrossingMap


class _IdentityTransform:
    def __call__(self, points):
        return points

    def inv(self, points):
        return points


def _spiral_zyx(theta: float, continuous_winding: float, dr: float, z: float = 0.0) -> torch.Tensor:
    radius = (continuous_winding + theta / (2.0 * math.pi)) * dr
    return torch.tensor(
        [z, math.sin(theta) * radius, math.cos(theta) * radius],
        dtype=torch.float32,
    )


def _build_multi_patch_topology(
    patch_specs: list[dict],
    pcl_specs: list[dict],
    dr: float = 12.0,
    device: str = "cpu",
):
    """Build ThetaCrossingMap, patch atlas, and cross_patch_pcls for synthetic patches."""
    patches_dict = {}
    patches_list = []
    sample_zyxs_per_patch = []

    for idx, spec in enumerate(patch_specs):
        pid = spec["id"]
        thetas = list(spec["thetas"])
        windings = list(spec["windings"])
        k = len(thetas)
        zyxs = torch.stack([
            _spiral_zyx(t, w, dr, z=float(idx * 10))
            for t, w in zip(thetas, windings)
        ])
        sample_zyxs_per_patch.append(zyxs)
        patch = SimpleNamespace(
            id=pid,
            name=pid,
            area=float(spec.get("area", k * 100.0)),
            _sampling_area=float(spec.get("area", k * 100.0)),
            _sampling_valid_quad_mask_np=np.ones((1, k), dtype=bool),
            _dt_target_ijs=np.stack(
                [np.full(k, 0.5, dtype=np.float32), np.arange(k, dtype=np.float32) + 0.5],
                axis=-1,
            ),
            _dt_target_block_rc=np.stack(
                [np.zeros(k, dtype=np.int32), np.arange(k, dtype=np.int32)],
                axis=-1,
            ),
            _dt_target_block_shape=(1, k),
        )
        patches_dict[pid] = patch
        patches_list.append(patch)

    class _TestAtlas:
        def __init__(self):
            self.id_to_idx = {spec["id"]: i for i, spec in enumerate(patch_specs)}
            self.device = torch.device(device)
            self.node_offsets = []

        def register_topology(self, cmap: ThetaCrossingMap):
            for _p_idx, zyxs in enumerate(sample_zyxs_per_patch):
                k = zyxs.shape[0]
                start = cmap.register_nodes(k, lambda lo, hi, v=zyxs: v[lo:hi])
                self.node_offsets.append(start)
                nodes = start + np.arange(k, dtype=np.int64)
                if k > 1:
                    cmap.register_edges(np.stack([nodes[:-1], nodes[1:]], axis=1))
                cmap.register_unwrap_tree(
                    nodes,
                    np.arange(-1, k - 1, dtype=np.int64),
                )

        def theta_node_ids(self, patch_indices, ijs):
            patch_indices = np.asarray(patch_indices, dtype=np.int64)
            cols = np.clip(np.floor(np.asarray(ijs)[..., 1]).astype(np.int64), 0, None)
            out = np.empty(patch_indices.shape, dtype=np.int64)
            for idx in range(patch_indices.size):
                p = int(patch_indices.flat[idx])
                c = min(int(cols.flat[idx]), sample_zyxs_per_patch[p].shape[0] - 1)
                out.flat[idx] = self.node_offsets[p] + c
            return out

        def lookup(self, patch_indices, ijs):
            p_np = patch_indices.detach().cpu().numpy().astype(np.int64)
            c_np = np.floor(ijs.detach().cpu().numpy()[..., 1]).astype(np.int64)
            rows = []
            for p, c in zip(p_np.reshape(-1), c_np.reshape(-1)):
                c_clamped = min(max(int(c), 0), sample_zyxs_per_patch[int(p)].shape[0] - 1)
                rows.append(sample_zyxs_per_patch[int(p)][c_clamped])
            return torch.stack(rows, dim=0).reshape(*p_np.shape, 3).to(device)

    atlas = _TestAtlas()
    cmap = ThetaCrossingMap(device=device, update_interval=100)
    atlas.register_topology(cmap)

    cross_patch_pcls = []
    all_pcl_points = []
    for pcl_idx, pspec in enumerate(pcl_specs):
        pts_dict = {}
        points_by_patch = {}
        for pt_idx, pt_info in enumerate(pspec["points"]):
            zyx = _spiral_zyx(pt_info["theta"], pt_info["winding"], dr, z=0.0).numpy()
            pt = {
                "id": pt_idx,
                "zyx": zyx,
                "winding_annotation": float(pt_info.get("annotation", 0.0)),
            }
            pid = pt_info.get("patch")
            if pid is not None:
                col = int(pt_info.get("col", 0))
                pt["on_patch"] = {"id": pid, "ij": [0.5, float(col) + 0.5]}
                points_by_patch.setdefault(pid, []).append(pt)
            pts_dict[pt_idx] = pt
            all_pcl_points.append(pt)

        pcl_entry = {
            "id": f"pcl_{pcl_idx}",
            "name": pspec.get("name", f"pcl_{pcl_idx}"),
            "sampling_group": pspec.get("sampling_group", "relative_windings"),
            "metadata": {"winding_is_absolute": bool(pspec.get("absolute", False))},
            "points": pts_dict,
            "points_by_patch": points_by_patch,
        }
        pcl_entry["chain"] = SequenceChain(pcl_entry)
        cross_patch_pcls.append(pcl_entry)

    if all_pcl_points:
        pcl_zyxs = torch.as_tensor(
            np.stack([p["zyx"] for p in all_pcl_points]).astype(np.float32),
            device=device,
        )
        start = cmap.register_nodes(len(all_pcl_points), lambda lo, hi, v=pcl_zyxs: v[lo:hi])
        for local_i, p in enumerate(all_pcl_points):
            p["_theta_node_id"] = start + local_i
        for pcl in cross_patch_pcls:
            chain_pts = list(pcl["chain"].iter_chain())
            if len(chain_pts) > 1:
                ids = np.array([p["_theta_node_id"] for p in chain_pts], dtype=np.int64)
                cmap.register_edges(np.stack([ids[:-1], ids[1:]], axis=1))

    cmap.force_refresh(_IdentityTransform())
    return patches_dict, patches_list, atlas, cmap, cross_patch_pcls


@pytest.mark.parametrize(
    "global_drift,floating_threshold",
    [(0.49, 0.50), (-0.49, 0.50), (0.24, 0.25), (1.33, 0.25)],
)
def test_baseline_tears_linked_components_while_component_snap_has_zero_tears(
    global_drift, floating_threshold
):
    dr = 12.0
    true_windings = [30, 30, 31, 31, 32, 33, 33, 34, 35, 35, 36, 37]
    local_jitter = [-0.05, +0.05, -0.04, +0.06, -0.05, +0.04, -0.06, +0.05, -0.04, +0.05, -0.05, +0.04]
    if abs(global_drift - 1.33) < 1e-6:
        local_jitter = [-0.09, +0.02, -0.09, +0.03, -0.08, +0.02, -0.09, +0.01, -0.09, +0.02, -0.08, +0.03]

    patch_specs = []
    for i, (w_true, jit) in enumerate(zip(true_windings, local_jitter)):
        w_cur = float(w_true) + global_drift + jit
        patch_specs.append({
            "id": f"patch_{i:02d}",
            "thetas": [0.6, 0.8, 1.0, 1.2],
            "windings": [w_cur - 0.005, w_cur, w_cur + 0.005, w_cur],
            "area": 400.0 + 50.0 * (i % 3),
        })

    pcl_specs = []
    for i in range(len(true_windings) - 1):
        w_a = float(true_windings[i]) + global_drift + local_jitter[i]
        w_b = float(true_windings[i + 1]) + global_drift + local_jitter[i + 1]
        ann_diff = true_windings[i + 1] - true_windings[i]
        pcl_specs.append({
            "name": f"link_{i}_{i+1}",
            "sampling_group": "same_windings" if ann_diff == 0 else "relative_windings",
            "points": [
                {"patch": f"patch_{i:02d}", "col": 1, "theta": 0.8, "winding": w_a, "annotation": 0.0},
                {"patch": f"patch_{i+1:02d}", "col": 1, "theta": 0.8, "winding": w_b, "annotation": float(ann_diff)},
            ],
        })

    patches_dict, patches_list, atlas, cmap, cross_patch_pcls = _build_multi_patch_topology(
        patch_specs, pcl_specs, dr=dr
    )
    dr_t = torch.tensor(dr, dtype=torch.float32)

    baseline_cache = compute_patch_dt_target_cache(
        _IdentityTransform(), dr_t, patches_list, atlas, cmap,
        floating_threshold=floating_threshold,
        component_snap_enabled=False,
    )
    base_targets = baseline_cache["target_relative"].cpu().numpy()
    baseline_tears = sum(
        1 for i in range(len(true_windings) - 1)
        if (base_targets[i + 1] - base_targets[i]) != (true_windings[i + 1] - true_windings[i])
    )
    assert baseline_tears >= 6

    comp_cache = compute_patch_dt_target_cache(
        _IdentityTransform(), dr_t, patches_list, atlas, cmap,
        floating_threshold=floating_threshold,
        cross_patch_pcls=cross_patch_pcls,
        patches_dict=patches_dict,
        component_snap_enabled=True,
    )
    comp_targets = comp_cache["target_relative"].cpu().numpy()
    stats = comp_cache["component_stats"]
    assert stats["num_multi_patch_components"] == 1
    assert stats["num_linked_patches"] == 12
    assert stats["intra_component_tears"] == 0

    for i in range(len(true_windings) - 1):
        expected_step = true_windings[i + 1] - true_windings[i]
        actual_step = int(comp_targets[i + 1] - comp_targets[i])
        assert actual_step == expected_step


def test_area_weighted_component_snap_prevents_small_fragments_pulling_large_sheet():
    dr = 10.0
    patch_specs = [
        {"id": "large_sheet", "thetas": [1.0, 1.2, 1.4], "windings": [40.12, 40.12, 40.12], "area": 5000.0},
        {"id": "tiny_frag_1", "thetas": [1.0, 1.2], "windings": [40.53, 40.53], "area": 40.0},
        {"id": "tiny_frag_2", "thetas": [1.0, 1.2], "windings": [40.54, 40.54], "area": 40.0},
        {"id": "tiny_frag_3", "thetas": [1.0, 1.2], "windings": [40.55, 40.55], "area": 40.0},
    ]
    pcl_specs = [
        {
            "name": f"same_wind_{k}",
            "sampling_group": "same_windings",
            "points": [
                {"patch": "large_sheet", "col": 0, "theta": 1.0, "winding": 40.12, "annotation": 0.0},
                {"patch": f"tiny_frag_{k}", "col": 0, "theta": 1.0, "winding": 40.53, "annotation": 0.0},
            ],
        }
        for k in (1, 2, 3)
    ]
    patches_dict, patches_list, atlas, cmap, cross_patch_pcls = _build_multi_patch_topology(
        patch_specs, pcl_specs, dr=dr
    )
    dr_t = torch.tensor(dr, dtype=torch.float32)

    base_cache = compute_patch_dt_target_cache(
        _IdentityTransform(), dr_t, patches_list, atlas, cmap, 0.5, component_snap_enabled=False
    )
    assert base_cache["target_relative"].tolist() == [40, 41, 41, 41]

    comp_cache = compute_patch_dt_target_cache(
        _IdentityTransform(), dr_t, patches_list, atlas, cmap, 0.5,
        cross_patch_pcls=cross_patch_pcls,
        patches_dict=patches_dict,
        component_snap_enabled=True,
        edge_max_residual=0.45,
    )
    assert comp_cache["target_relative"].tolist() == [40, 40, 40, 40]
    assert comp_cache["component_stats"]["intra_component_tears"] == 0


def test_outlier_ambiguous_and_cycle_contradictory_edges_are_gated():
    medians = np.array([20.00, 20.30, 20.60, 20.05, 20.20], dtype=np.float64)
    dists = np.abs(medians - np.round(medians))
    weights = np.array([1000.0, 200.0, 100.0, 300.0, 300.0], dtype=np.float64)
    valid = np.ones(5, dtype=bool)
    edges = [
        (0, 1, 0),
        (1, 2, 0),
        (0, 2, 1),   # cycle contradiction with higher residual 0.40 > 0.30
        (0, 3, 3),   # annotation outlier (residual 2.95)
        (0, 4, 0),   # 50/50 parallel conflict with next line
        (0, 4, 1),
    ]
    targets, stats = snap_component_patch_targets(
        medians, dists, weights, valid, edges,
        floating_threshold=0.5,
        edge_max_residual=0.45,
        min_edge_agreement=0.67,
    )
    assert stats["num_gated_residual"] == 1
    assert stats["num_gated_ambiguous"] == 1
    assert stats["num_gated_cycle"] == 1
    assert stats["num_accepted_edges"] == 2
    assert stats["intra_component_tears"] == 0
    assert targets[:3].tolist() == [20, 20, 20]


def test_cross_patch_seam_crossing_at_theta_zero_preserves_continuous_sheet():
    dr = 14.0
    patch_specs = [
        {
            "id": "before_seam",
            "thetas": [2.0 * math.pi - 0.25, 2.0 * math.pi - 0.12],
            "windings": [25.49, 25.49],
            "area": 800.0,
        },
        {
            "id": "after_seam",
            "thetas": [0.12, 0.25],
            "windings": [26.52, 26.52],
            "area": 600.0,
        },
    ]
    pcl_specs = [
        {
            "name": "seam_bridge",
            "sampling_group": "same_windings",
            "points": [
                {"patch": "before_seam", "col": 1, "theta": 2.0 * math.pi - 0.12, "winding": 25.49, "annotation": 0.0},
                {"patch": None, "theta": 2.0 * math.pi - 0.03, "winding": 25.50, "annotation": 0.0},
                {"patch": None, "theta": 0.03, "winding": 26.51, "annotation": 0.0},
                {"patch": "after_seam", "col": 0, "theta": 0.12, "winding": 26.52, "annotation": 0.0},
            ],
        }
    ]
    patches_dict, patches_list, atlas, cmap, cross_patch_pcls = _build_multi_patch_topology(
        patch_specs, pcl_specs, dr=dr
    )
    dr_t = torch.tensor(dr, dtype=torch.float32)

    edges, _ = extract_patch_winding_constraints(
        patches_list, atlas, cmap, cross_patch_pcls, patches_dict=patches_dict
    )
    assert edges == [(0, 1, 1)]

    base_cache = compute_patch_dt_target_cache(
        _IdentityTransform(), dr_t, patches_list, atlas, cmap, 0.5, component_snap_enabled=False
    )
    assert base_cache["target_relative"].tolist() == [25, 27]

    comp_cache = compute_patch_dt_target_cache(
        _IdentityTransform(), dr_t, patches_list, atlas, cmap, 0.5,
        cross_patch_pcls=cross_patch_pcls,
        patches_dict=patches_dict,
        component_snap_enabled=True,
    )
    comp_targets = comp_cache["target_relative"].tolist()
    assert comp_targets[1] - comp_targets[0] == 1
    assert comp_cache["component_stats"]["intra_component_tears"] == 0


def test_cosine_dt_warmup_schedule_and_coupled_drift_optimization():
    cfg = Config({
        "dt_warmup_start_step": 10000,
        "loss_start_patch_dt": 25000,
        "dt_target_mode": "whole_object_quantile",
    }).as_dict()

    assert get_dt_loss_eligibility(cfg, 10000)["verified_patch"] is False
    assert get_dt_loss_eligibility(cfg, 10001)["verified_patch"] is True
    assert get_dt_warmup_scale(cfg, 10000, 25000) == pytest.approx(0.0)
    assert get_dt_warmup_scale(cfg, 17500, 25000) == pytest.approx(0.5, abs=1e-6)
    assert get_dt_warmup_scale(cfg, 25000, 25000) == pytest.approx(1.0)
    assert get_dt_warmup_scale(cfg, 28000, 25000) == pytest.approx(1.0)

    gt = np.array([30.0, 30.0, 31.0, 32.0, 32.0, 33.0, 34.0, 34.0], dtype=np.float64)
    train_edges = [
        (0, 1, 0),
        (1, 2, 1),
        (3, 4, 0),
        (4, 5, 1),
        (6, 7, 0),
    ]
    heldout_edges = [
        (2, 3, 1),
        (5, 6, 1),
        (0, 7, 4),
    ]
    drift_bias = torch.tensor([0.46, 0.47, 0.48, 0.55, 0.56, 0.57, 0.46, 0.47], dtype=torch.float64)
    weights = np.full(8, 500.0, dtype=np.float64)
    valid = np.ones(8, dtype=bool)

    def _run_sim(*, component_snap: bool):
        torch.manual_seed(7)
        u = torch.nn.Parameter(torch.tensor(gt, dtype=torch.float64))
        opt = torch.optim.SGD([u], lr=0.03)
        run_cfg = Config({
            "loss_start_patch_dt": 250,
            "dt_warmup_start_step": 60 if component_snap else None,
            "dt_component_snap_enabled": component_snap,
        }).as_dict()
        cached_targets = None
        for step in range(1, 451):
            opt.zero_grad()
            loss = 1.6 * ((u - (torch.tensor(gt) + drift_bias)) ** 2).mean()
            for a, b, d in train_edges:
                loss = loss + 8.0 * (((u[b] - u[a]) - float(d)) ** 2)

            elig = get_dt_loss_eligibility(run_cfg, step)["verified_patch"]
            if elig:
                if cached_targets is None or step % 10 == 0:
                    u_np = u.detach().numpy()
                    dists_np = np.abs(u_np - np.round(u_np))
                    if component_snap:
                        snapped, _ = snap_component_patch_targets(
                            u_np, dists_np, weights, valid, train_edges,
                            floating_threshold=0.5,
                        )
                    else:
                        snapped = np.floor(u_np + 0.5).astype(np.int64)
                    cached_targets = torch.tensor(snapped, dtype=torch.float64)
                dt_scale = get_dt_warmup_scale(run_cfg, step, 250)
                loss = loss + (12.0 * dt_scale) * ((u - cached_targets) ** 2).mean()

            loss.backward()
            opt.step()

        final_u = u.detach().numpy()
        heldout_satisfied = sum(
            1 for a, b, d in heldout_edges
            if abs((final_u[b] - final_u[a]) - d) < 0.15
        ) / float(len(heldout_edges))
        exact_gt = np.all(np.round(final_u) == gt)
        return final_u, heldout_satisfied, exact_gt

    _base_u, base_sat, base_exact = _run_sim(component_snap=False)
    _fitted_u, snapped_sat, snapped_exact = _run_sim(component_snap=True)

    assert base_sat < 0.5
    assert not base_exact
    assert snapped_sat == 1.0
    assert snapped_exact
