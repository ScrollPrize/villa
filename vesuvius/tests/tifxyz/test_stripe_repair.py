"""Automated unit tests for tifxyz stripe repair."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from vesuvius.tifxyz.stripe_repair import (
    RepairConfig,
    compute_surface_normals,
    repair_tifxyz_arrays,
    repair_tifxyz_dir,
    valid_mask_from_xyz,
)


def _make_cylinder_mesh(
    H: int = 32,
    W: int = 64,
    radius: float = 400.0,
    step: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic circular cylinder with exact arc-length spacing step."""
    dtheta = step / radius
    theta = np.arange(W, dtype=np.float64) * dtheta
    v = np.arange(H, dtype=np.float64) * step
    tt, vv = np.meshgrid(theta, v)
    x = (radius * np.cos(tt)).astype(np.float32)
    y = (radius * np.sin(tt)).astype(np.float32)
    z = vv.astype(np.float32)
    return x, y, z


def test_hermite_beats_linear_by_over_9x_on_curved_cylinder():
    """On a curved cylinder with an 8-column stripe, C1 Hermite dramatically reduces sagitta & normal error."""
    x_gt, y_gt, z_gt = _make_cylinder_mesh(H=40, W=60, radius=300.0, step=20.0)
    x_m, y_m, z_m = x_gt.copy(), y_gt.copy(), z_gt.copy()
    s, e = 25, 33
    x_m[:, s:e] = -1.0
    y_m[:, s:e] = -1.0
    z_m[:, s:e] = -1.0

    xl, yl, zl, st_lin = repair_tifxyz_arrays(x_m, y_m, z_m, RepairConfig(method="linear", expected_step=20.0))
    xh, yh, zh, st_her = repair_tifxyz_arrays(x_m, y_m, z_m, RepairConfig(method="hermite", expected_step=20.0))

    assert st_lin.repaired_vertices == 40 * 8
    assert st_her.repaired_vertices == 40 * 8
    assert st_her.gaps_hermite_used == 40
    assert st_her.final_invalid_vertices == 0

    gt = np.stack([x_gt, y_gt, z_gt], axis=-1).astype(np.float64)
    lin = np.stack([xl, yl, zl], axis=-1).astype(np.float64)
    her = np.stack([xh, yh, zh], axis=-1).astype(np.float64)

    err_lin = np.linalg.norm(lin[:, s:e] - gt[:, s:e], axis=-1).mean()
    err_her = np.linalg.norm(her[:, s:e] - gt[:, s:e], axis=-1).mean()
    assert err_lin > 8.0, f"Expected substantial linear sagitta error, got {err_lin}"
    assert err_her < 1.1, f"Expected ~1.0 vx Hermite error on R=300 cylinder, got {err_her}"
    assert err_lin / err_her > 9.0

    n_gt = compute_surface_normals(gt[:, s - 2 : e + 2])
    n_lin = compute_surface_normals(lin[:, s - 2 : e + 2])
    n_her = compute_surface_normals(her[:, s - 2 : e + 2])
    ang_lin = np.degrees(np.arccos(np.clip(np.sum(n_gt * n_lin, axis=-1), -1.0, 1.0))).mean()
    ang_her = np.degrees(np.arccos(np.clip(np.sum(n_gt * n_her, axis=-1), -1.0, 1.0))).mean()
    assert ang_her < 0.8
    assert ang_lin > 5.0


def test_quadratic_surface_recovery():
    """C1 Cubic Hermite recovers a curved quadratic surface far more accurately than linear."""
    H, W = 16, 40
    u = np.arange(W, dtype=np.float64)
    v = np.arange(H, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    x_gt = (20.0 * uu).astype(np.float32)
    y_gt = (0.04 * (uu - 20.0) ** 2).astype(np.float32)
    z_gt = (20.0 * vv).astype(np.float32)

    x_m, y_m, z_m = x_gt.copy(), y_gt.copy(), z_gt.copy()
    x_m[:, 15:23] = -1.0
    y_m[:, 15:23] = -1.0
    z_m[:, 15:23] = -1.0

    xh, yh, zh, stats = repair_tifxyz_arrays(x_m, y_m, z_m, RepairConfig(method="hermite"))
    assert stats.final_invalid_vertices == 0
    err_her = np.max(np.abs(yh[:, 15:23] - y_gt[:, 15:23]))
    xl, yl, zl, _ = repair_tifxyz_arrays(x_m, y_m, z_m, RepairConfig(method="linear"))
    err_lin = np.max(np.abs(yl[:, 15:23] - y_gt[:, 15:23]))
    assert err_her < err_lin * 0.35


def test_rejects_sheet_jump_and_sharp_fold():
    """Safety gates must NOT bridge a sheet jump (discontinuity) or a U-turn fold."""
    x_gt, y_gt, z_gt = _make_cylinder_mesh(H=20, W=50, radius=500.0, step=20.0)
    # Out-of-plane sheet jump (+300 vx in z) -> rejected by chord-ratio gate
    x1, y1, z1 = x_gt.copy(), y_gt.copy(), z_gt.copy()
    x1[:, 20:28] = -1.0
    y1[:, 20:28] = -1.0
    z1[:, 20:28] = -1.0
    z1[:, 28:] += 300.0

    xo, _, _, st1 = repair_tifxyz_arrays(x1, y1, z1, RepairConfig(method="hermite", expected_step=20.0))
    assert st1.gaps_repaired == 0
    assert st1.gaps_rejected_chord_ratio == 20
    assert np.all(xo[:, 20:28] == -1.0)

    # Sharp fold / tangent reversal (U-turn) -> rejected by tangent-angle gate
    u = np.arange(50, dtype=np.float32)
    x2 = np.broadcast_to(u[None, :] * 20.0, (20, 50)).copy()
    y2 = np.zeros((20, 50), dtype=np.float32)
    z2 = np.broadcast_to(np.arange(20, dtype=np.float32)[:, None] * 20.0, (20, 50)).copy()
    x2[:, 29:] = x2[:, 28:29] - (u[29:] - 28.0)[None, :] * 20.0
    x2[:, 20:28] = -1.0
    y2[:, 20:28] = -1.0
    z2[:, 20:28] = -1.0
    xo2, _, _, st2 = repair_tifxyz_arrays(x2, y2, z2, RepairConfig(method="hermite", expected_step=20.0))
    assert st2.gaps_repaired == 0
    assert st2.gaps_rejected_tangent_angle == 20
    assert np.all(xo2[:, 20:28] == -1.0)


def test_preserves_valid_vertices_and_outer_borders_exactly():
    """Valid vertices and border invalid regions (touching col 0 or W-1) must be untouched."""
    x_gt, y_gt, z_gt = _make_cylinder_mesh(H=16, W=40, radius=400.0, step=20.0)
    x_m, y_m, z_m = x_gt.copy(), y_gt.copy(), z_gt.copy()
    x_m[:, :3] = -1.0
    x_m[:, -3:] = -1.0
    x_m[:, 18:22] = -1.0

    xo, yo, zo, stats = repair_tifxyz_arrays(x_m, y_m, z_m, RepairConfig(method="hermite"))
    assert stats.gaps_repaired == 16
    assert np.all(xo[:, :3] == -1.0)
    assert np.all(xo[:, -3:] == -1.0)
    orig_valid = valid_mask_from_xyz(x_m, y_m, z_m)
    assert np.array_equal(xo[orig_valid], x_m[orig_valid])
    assert np.array_equal(yo[orig_valid], y_m[orig_valid])
    assert np.array_equal(zo[orig_valid], z_m[orig_valid])


def test_single_neighbor_falls_back_gracefully_to_linear():
    """When gap starts at col 1 (no col -1 for FD1 tangent), gracefully falls back to linear."""
    x_gt, y_gt, z_gt = _make_cylinder_mesh(H=10, W=20, radius=500.0, step=20.0)
    x_m, y_m, z_m = x_gt.copy(), y_gt.copy(), z_gt.copy()
    x_m[:, 1:4] = -1.0
    xo, _, _, stats = repair_tifxyz_arrays(x_m, y_m, z_m, RepairConfig(method="hermite"))
    assert stats.gaps_repaired == 10
    assert stats.gaps_linear_fallback == 10
    assert stats.gaps_hermite_used == 0
    assert stats.final_invalid_vertices == 0


def test_repair_columns_option_bridges_horizontal_stripes():
    """repair_columns=True bridges horizontal invalid stripes across rows."""
    x_gt, y_gt, z_gt = _make_cylinder_mesh(H=30, W=20, radius=400.0, step=20.0)
    x_m, y_m, z_m = x_gt.copy(), y_gt.copy(), z_gt.copy()
    x_m[10:15, :] = -1.0
    xo, yo, zo, stats = repair_tifxyz_arrays(
        x_m, y_m, z_m, RepairConfig(method="hermite", repair_columns=True)
    )
    assert stats.final_invalid_vertices == 0
    assert np.max(np.abs(zo[10:15, :] - z_gt[10:15, :])) < 1e-3


def test_directory_io_roundtrip_with_meta_and_mask(tmp_path: Path):
    """repair_tifxyz_dir reads/writes tifxyz files, respects meta.json scale, and updates mask.tif."""
    in_dir = tmp_path / "in.tifxyz"
    out_dir = tmp_path / "out.tifxyz"
    in_dir.mkdir()

    x_gt, y_gt, z_gt = _make_cylinder_mesh(H=20, W=36, radius=400.0, step=20.0)
    x_m, y_m, z_m = x_gt.copy(), y_gt.copy(), z_gt.copy()
    x_m[:, 14:22] = -1.0
    y_m[:, 14:22] = -1.0
    z_m[:, 14:22] = -1.0

    tifffile.imwrite(in_dir / "x.tif", x_m)
    tifffile.imwrite(in_dir / "y.tif", y_m)
    tifffile.imwrite(in_dir / "z.tif", z_m)
    mask_in = np.where(x_m != -1.0, np.uint8(255), np.uint8(0))
    tifffile.imwrite(in_dir / "mask.tif", mask_in)
    (in_dir / "meta.json").write_text(json.dumps({"format": "tifxyz", "scale": [0.05, 0.05]}))

    stats = repair_tifxyz_dir(in_dir, out_dir, RepairConfig(method="hermite"))
    assert stats.expected_step_vx == pytest.approx(20.0)
    assert stats.final_invalid_vertices == 0
    assert (out_dir / "x.tif").exists()
    assert (out_dir / "meta.json").exists()
    mask_out = tifffile.imread(out_dir / "mask.tif")
    assert np.all(mask_out == 255)
    meta_out = json.loads((out_dir / "meta.json").read_text())
    assert meta_out["stripe_repair"]["repaired_vertices"] == 20 * 8


def test_deterministic_and_idempotent():
    """Running repair twice yields bit-identical output and zero additional edits."""
    x_gt, y_gt, z_gt = _make_cylinder_mesh(H=20, W=40, radius=350.0, step=20.0)
    x_m, y_m, z_m = x_gt.copy(), y_gt.copy(), z_gt.copy()
    x_m[:, 15:23] = -1.0
    x1, y1, z1, s1 = repair_tifxyz_arrays(x_m, y_m, z_m, RepairConfig(method="hermite"))
    x2, y2, z2, s2 = repair_tifxyz_arrays(x1, y1, z1, RepairConfig(method="hermite"))
    assert s1.repaired_vertices == 20 * 8
    assert s2.repaired_vertices == 0
    assert np.array_equal(x1, x2) and np.array_equal(y1, y2) and np.array_equal(z1, z2)
