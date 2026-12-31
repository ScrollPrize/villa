"""Tests for residue-aware 2D phase unwrapping and WSM winding / UV geometry QA."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from vesuvius.neural_tracing.winding_models.wsm.winding_qa import (
    PhaseUnwrapDiagnostics,
    UVNonCrossingAudit,
    WindingIntegralityAudit,
    audit_uv_non_crossing,
    audit_winding_integrality,
    detect_phase_residues,
    unwrap_phase_branch_cut,
)


def _wrap_turns(phi: np.ndarray) -> np.ndarray:
    return ((phi + 0.5) % 1.0) - 0.5


def _wrap_radians(phi: np.ndarray) -> np.ndarray:
    return ((phi + np.pi) % (2.0 * np.pi)) - np.pi


# ---------------------------------------------------------------------------
# Import hygiene (zero torch / mandatory C++ extensions at import time)
# ---------------------------------------------------------------------------


def test_import_hygiene_no_torch_at_import_time() -> None:
    code = (
        "import sys; "
        "import vesuvius.neural_tracing.winding_models.wsm.winding_qa as wqa; "
        "assert 'torch' not in sys.modules, 'torch imported at module import time'; "
        "assert hasattr(wqa, 'unwrap_phase_branch_cut')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Import hygiene check failed:\n{res.stderr}"


# ---------------------------------------------------------------------------
# 1) Goldstein residue detection & dipole branch-cut phase unwrapping
# ---------------------------------------------------------------------------


def test_detect_phase_residues_smooth_and_half_turn_tie() -> None:
    yy, xx = np.mgrid[0:24, 0:24].astype(np.float64)
    true_turns = 0.09 * xx + 0.07 * yy - 1.3
    res_t = detect_phase_residues(_wrap_turns(true_turns))
    assert res_t.shape == (23, 23)
    assert res_t.dtype == np.int8
    assert int(np.count_nonzero(res_t)) == 0

    res_r = detect_phase_residues(_wrap_radians(true_turns * 2.0 * np.pi))
    assert int(np.count_nonzero(res_r)) == 0

    # Exact half-period tie (-0.5 -> 0.0) must not create spurious residues
    tie = np.array([[-0.5, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    assert int(np.count_nonzero(detect_phase_residues(tie, unit="turns"))) == 0


def test_detect_phase_residues_vortex_dipole_and_mask() -> None:
    yy, xx = np.mgrid[0:20, 0:24].astype(np.float64)
    vortex_pos = np.arctan2(yy - 8.5, xx - 7.5)
    vortex_neg = -np.arctan2(yy - 8.5, xx - 15.5)
    wrapped_rad = _wrap_radians(vortex_pos + vortex_neg)

    res = detect_phase_residues(wrapped_rad)
    assert int(res[8, 7]) == 1
    assert int(res[8, 15]) == -1
    assert int(np.sum(res)) == 0
    assert int(np.count_nonzero(res)) == 2

    # Masking out one vortex core zeroes its valid-plaquette residue
    mask = np.ones_like(wrapped_rad, dtype=bool)
    mask[8, 7] = False
    res_masked = detect_phase_residues(wrapped_rad, mask=mask)
    assert int(res_masked[8, 7]) == 0
    assert int(res_masked[8, 15]) == -1


def test_unwrap_phase_branch_cut_prevents_axial_unwrap_tear_stripe() -> None:
    """A localized crack tear causes global stripe errors in 1D np.unwrap,
    whereas unwrap_phase_branch_cut pairs the dipole and recovers clean phase."""
    h, w = 36, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    # Smooth multi-turn scroll ramp + localized dipole tear across rows 14..21 at col 18
    true_turns = 0.08 * xx + 0.03 * yy
    dipole_rad = np.arctan2(yy - 13.5, xx - 17.5) - np.arctan2(yy - 21.5, xx - 17.5)
    wrapped_turns = _wrap_turns(true_turns + dipole_rad / (2.0 * np.pi))

    # Naive 1D axial unwrap (along columns x, axis=1) propagates a 1-turn tear stripe to x=W-1
    naive_rad = np.unwrap(wrapped_turns * (2.0 * np.pi), axis=1)
    naive_turns = naive_rad / (2.0 * np.pi)
    audit_naive = audit_winding_integrality(naive_turns)

    unwrapped, diag = unwrap_phase_branch_cut(
        wrapped_turns, max_radius=16, return_diagnostics=True
    )
    assert isinstance(diag, PhaseUnwrapDiagnostics)
    assert diag.unit == "turns"
    assert diag.n_positive_residues == 1
    assert diag.n_negative_residues == 1
    assert diag.n_dipole_pairs == 1
    assert diag.n_border_ties == 0
    assert diag.n_branch_cuts == 1
    assert diag.coverage == pytest.approx(1.0)

    # Check dict-like mapping protocol on frozen diagnostics
    assert diag["n_dipole_pairs"] == 1
    assert diag.get("n_branch_cuts") == 1
    assert diag.get("nonexistent", "fallback") == "fallback"
    assert "coverage" in diag.as_dict()
    with pytest.raises(KeyError):
        _ = diag["nonexistent"]

    audit_after = audit_winding_integrality(unwrapped)
    # Naive 1D unwrap tears all plaquettes along rows 13 & 21 from col 18..46 (~58 plaquettes),
    # while dipole branch-cut confines the jump strictly to the 8-pixel tear between the poles.
    assert audit_naive.n_violating_plaquettes > 3 * audit_after.n_violating_plaquettes

    # Downstream intact region (cols 24..47) must have zero vertical tear walls after branch-cut
    downstream_naive = audit_winding_integrality(naive_turns[:, 24:])
    downstream_after = audit_winding_integrality(unwrapped[:, 24:])
    assert downstream_naive.n_tear_edges >= 20
    assert downstream_after.n_tear_edges == 0
    assert downstream_after.is_consistent


def test_unwrap_phase_branch_cut_masked_vortex_hole_cohomology_and_multiplicity() -> None:
    """When a mask excludes a double-charge (+2) vortex core as an interior hole,
    the hole's net perimeter winding charge (+2) is still discharged to the exterior
    so unblocked paths encircling the hole remain 100% holonomy-free."""
    yy, xx = np.mgrid[0:24, 0:24].astype(np.float64)
    # Double-winding vortex (+2) at center (11.5, 11.5) and (-2) near (11.5, 17.5)
    phase_rad = _wrap_radians(
        2.0 * np.arctan2(yy - 11.5, xx - 11.5) - 2.0 * np.arctan2(yy - 11.5, xx - 17.5)
    )
    mask = np.ones((24, 24), dtype=bool)
    mask[11:13, 11:13] = False  # interior hole masking out the +2 singularity
    mask[11:13, 17:19] = False  # interior hole masking out the -2 singularity

    unwrapped, diag = unwrap_phase_branch_cut(
        phase_rad, mask=mask, max_radius=12, unit="radians", return_diagnostics=True
    )
    assert diag.unit == "radians"
    assert diag.n_dipole_pairs == 2
    assert np.all(np.isnan(unwrapped[~mask]))
    assert np.all(np.isfinite(unwrapped[mask]))

    # Also test discharging an isolated masked +2 hole to the exterior border (max_radius=0)
    single_double_vortex = _wrap_radians(2.0 * np.arctan2(yy - 11.5, xx - 11.5))
    mask_single = np.ones((24, 24), dtype=bool)
    mask_single[11:13, 11:13] = False
    unw_border, diag_border = unwrap_phase_branch_cut(
        single_double_vortex, mask=mask_single, max_radius=0, return_diagnostics=True
    )
    assert diag_border.n_border_ties == 2
    assert np.all(np.isfinite(unw_border[mask_single]))


def test_unwrap_phase_branch_cut_cost_bias_and_empty_domain() -> None:
    yy, xx = np.mgrid[0:16, 0:20].astype(np.float64)
    # One +1 residue at (7, 9), two equidistant -1 residues at (7, 4) and (7, 14)
    p_rad = _wrap_radians(
        np.arctan2(yy - 7.5, xx - 9.5)
        - np.arctan2(yy - 7.5, xx - 4.5)
        - np.arctan2(yy - 7.5, xx - 14.5)
    )
    cost = np.zeros((15, 19), dtype=np.float64)
    cost[:, :10] = 50.0  # penalize cutting left toward (7, 4); prefer right toward (7, 14)

    unw, diag = unwrap_phase_branch_cut(
        p_rad, max_radius=10, cost=cost, return_diagnostics=True
    )
    assert diag.n_dipole_pairs == 1
    assert diag.n_border_ties == 1
    assert bool(diag.branch_cut_mask[7, 12])  # cut went right
    assert np.all(np.isfinite(unw))

    # Default return (return_diagnostics=False) on regular & all-masked inputs
    unw_plain = unwrap_phase_branch_cut(p_rad, max_radius=10)
    assert isinstance(unw_plain, np.ndarray)
    np.testing.assert_allclose(unw_plain[:6, :], unw[:6, :], atol=1e-12)

    empty_mask = np.zeros_like(p_rad, dtype=bool)
    empty_out = unwrap_phase_branch_cut(p_rad, mask=empty_mask)
    assert np.all(np.isnan(empty_out))
    empty_out2, empty_diag = unwrap_phase_branch_cut(
        p_rad, mask=empty_mask, return_diagnostics=True
    )
    assert np.all(np.isnan(empty_out2))
    assert empty_diag.n_valid_pixels == 0
    assert empty_diag.coverage == 0.0


def test_phase_unwrap_input_validation() -> None:
    with pytest.raises(ValueError, match="2D array"):
        detect_phase_residues(np.zeros(8))
    with pytest.raises(ValueError, match="2D array"):
        detect_phase_residues(np.zeros((1, 8)))
    with pytest.raises(ValueError, match="mask shape"):
        detect_phase_residues(np.zeros((4, 4)), mask=np.ones((4, 5), dtype=bool))
    with pytest.raises(ValueError, match="unit must be"):
        detect_phase_residues(np.zeros((4, 4)), unit="degrees")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_radius"):
        unwrap_phase_branch_cut(np.zeros((4, 4)), max_radius=-1)
    with pytest.raises(ValueError, match="max_radius"):
        unwrap_phase_branch_cut(np.zeros((4, 4)), max_radius=True)
    with pytest.raises(ValueError, match="cost must have shape"):
        unwrap_phase_branch_cut(np.zeros((4, 4)), cost=np.zeros((4, 4)))
    with pytest.raises(ValueError, match="non-negative"):
        unwrap_phase_branch_cut(np.zeros((4, 4)), cost=np.full((3, 3), -0.1))


# ---------------------------------------------------------------------------
# 2) 2D / 3D WSM winding integrality & closed-plaquette holonomy audit
# ---------------------------------------------------------------------------


def test_audit_winding_integrality_2d_and_3d_clean_and_defects() -> None:
    zz, yy, xx = np.mgrid[0:10, 0:12, 0:14].astype(np.float64)
    phi_3d = 0.08 * xx + 0.05 * yy + 0.02 * zz - 2.0

    clean_3d = audit_winding_integrality(phi_3d)
    assert isinstance(clean_3d, WindingIntegralityAudit)
    assert clean_3d.ndim == 3
    assert clean_3d.is_consistent
    assert clean_3d.violation_rate == 0.0
    assert clean_3d.holonomy_violation_rate == 0.0
    assert clean_3d.n_tear_edges == 0

    # Radians unit conversion produces identical zero violations
    clean_rad = audit_winding_integrality(phi_3d * 2.0 * np.pi, unit="radians")
    assert clean_rad.is_consistent
    assert clean_rad.violation_rate == 0.0

    # 1) Integer +1.0 turn tile-stitching offset slip across x >= 7
    int_slip = phi_3d.copy()
    int_slip[:, :, 7:] += 1.0
    rep_int = audit_winding_integrality(int_slip, tol=0.25)
    assert not rep_int.is_consistent
    assert rep_int.n_integer_jump_edges > 0
    assert rep_int.n_fractional_tear_edges == 0

    # 2) Fractional +0.5 turn seam-blend tear across x >= 7
    half_slip = phi_3d.copy()
    half_slip[:, :, 7:] += 0.5
    rep_half = audit_winding_integrality(half_slip, tol=0.25)
    assert not rep_half.is_consistent
    assert rep_half.n_fractional_tear_edges > 0
    assert rep_half.fractional_tear_rate > 0.0

    # 3) Screw dislocation / vortex filament in 3D (nonzero closed-plaquette holonomy)
    vortex_3d = _wrap_turns(phi_3d + np.arctan2(yy - 5.5, xx - 6.5) / (2.0 * np.pi))
    rep_hol = audit_winding_integrality(vortex_3d)
    assert rep_hol.n_holonomy_plaquettes == 10  # 1 vortex plaquette per Z slice across 10 slices
    assert rep_hol.holonomy_violation_rate > 0.0

    # 4) Discrete integer sheet-ridge mask check + tol sensitivity
    sheet_mask = np.abs(phi_3d - np.rint(phi_3d)) <= 0.10
    rep_sheet = audit_winding_integrality(phi_3d, mask=sheet_mask, tol=0.15)
    assert rep_sheet.voxel_integrality_violation_rate == 0.0
    assert rep_sheet.median_integer_deviation <= 0.10

    # Empty mask handling
    rep_empty = audit_winding_integrality(
        phi_3d[0], mask=np.zeros(phi_3d[0].shape, dtype=bool)
    )
    assert rep_empty.n_valid_samples == 0
    assert rep_empty.n_plaquettes == 0
    assert not rep_empty.is_consistent


def test_audit_winding_integrality_validation() -> None:
    with pytest.raises(ValueError, match="2D or 3D"):
        audit_winding_integrality(np.zeros(5))
    with pytest.raises(ValueError, match="2D or 3D"):
        audit_winding_integrality(np.zeros((2, 2, 2, 2)))
    with pytest.raises(ValueError, match="tol must be"):
        audit_winding_integrality(np.zeros((4, 4)), tol=0.6)
    with pytest.raises(ValueError, match="tol must be"):
        audit_winding_integrality(np.zeros((4, 4)), tol=False)
    with pytest.raises(ValueError, match="unit must be"):
        audit_winding_integrality(np.zeros((4, 4)), unit="auto")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mask shape"):
        audit_winding_integrality(np.zeros((4, 4)), mask=np.ones((4, 3), dtype=bool))


# ---------------------------------------------------------------------------
# 3) Signed 2D UV Jacobian injectivity & multi-wrap sheet ordering audit
# ---------------------------------------------------------------------------


def test_audit_uv_non_crossing_curved_360_cylinder_and_folds() -> None:
    # Full 360-degree cylindrical scroll wrap (smoothly rotating 3D normal, zero UV folds)
    h, w = 16, 64
    zz = np.linspace(0.0, 45.0, h)[:, None]
    theta = np.linspace(0.0, 2.0 * np.pi, w)[None, :]
    rad = 40.0
    cyl = np.stack(
        [
            np.broadcast_to(zz, (h, w)),
            rad * np.sin(theta) * np.ones((h, 1)),
            rad * np.cos(theta) * np.ones((h, 1)),
        ],
        axis=-1,
    )
    rep_cyl = audit_uv_non_crossing(cyl)
    assert isinstance(rep_cyl, UVNonCrossingAudit)
    assert rep_cyl.n_sheets == 1
    assert rep_cyl.uv_injective
    assert rep_cyl.n_flipped_quads == 0
    assert rep_cyl.n_degenerate_quads == 0
    assert rep_cyl.min_signed_jacobian > 0.0
    assert rep_cyl.is_valid
    assert not rep_cyl.sheet_ordering_available

    # Disconnected island on a full 360-deg curved cylinder (main_n_norm ~ 0)
    mask_cyl_islands = np.ones((h, w), dtype=bool)
    mask_cyl_islands[:, 54:56] = False
    rep_cyl_isl = audit_uv_non_crossing(cyl, valid_mask=mask_cyl_islands)
    assert rep_cyl_isl.uv_injective

    # Planar sheet with folded right flap + degenerate collapsed row
    rr, cc = np.mgrid[0:12, 0:16].astype(np.float64)
    folded = np.stack([np.zeros_like(rr), rr * 2.0, cc * 2.0], axis=-1)
    # Fold columns 12..15 back across column 11
    folded[:, 12:, 2] = 22.0 - (cc[:, 12:] - 11.0) * 2.0
    rep_fold = audit_uv_non_crossing(folded)
    assert not rep_fold.uv_injective
    assert rep_fold.n_flipped_quads > 0
    assert rep_fold.n_fold_creases > 0
    assert rep_fold.min_signed_jacobian < 0.0
    assert not rep_fold.is_valid

    # Disconnected planar patch with inverted orientation + degenerate collapsed quad
    planar = np.stack([np.zeros_like(rr), rr * 2.0, cc * 2.0], axis=-1)
    planar[:, 12:, 2] = -cc[:, 12:] * 2.0  # inverted right island
    planar[0, 0] = planar[0, 1]  # collapse one quad corner triangle
    p_mask = np.ones((12, 16), dtype=bool)
    p_mask[:, 10:12] = False  # disconnect inverted island from main patch
    rep_disc = audit_uv_non_crossing(planar, valid_mask=p_mask)
    assert rep_disc.n_flipped_quads > 0
    assert rep_disc.n_degenerate_quads >= 1
    assert not rep_disc.is_valid


def test_audit_uv_non_crossing_multi_sheet_ordering_crossings_and_abstentions() -> None:
    h, w = 14, 24
    zz = np.linspace(0.0, 40.0, h)[:, None]
    theta = np.linspace(0.0, 1.5 * np.pi, w)[None, :]

    # 3 concentric curved scroll wraps in XYZ .tifxyz convention (R = 30, 42, 54)
    sheets = []
    for rad in (30.0, 42.0, 54.0):
        sheets.append(
            np.stack(
                [
                    rad * np.cos(theta) * np.ones((h, 1)),
                    rad * np.sin(theta) * np.ones((h, 1)),
                    np.broadcast_to(zz, (h, w)),
                ],
                axis=-1,
            )
        )
    stack = np.stack(sheets, axis=0)

    rep_ok = audit_uv_non_crossing(stack, clearance_tol=5.0)
    assert rep_ok.n_sheets == 3
    assert rep_ok.uv_injective
    assert rep_ok.sheet_ordering_available
    assert rep_ok.n_sheet_crossings == 0
    assert rep_ok.sheet_crossing_rate == 0.0
    assert rep_ok.min_sheet_clearance == pytest.approx(12.0, rel=1e-2)
    assert rep_ok.is_valid

    # Swapping wrap 1 and wrap 2 (R = 30, 54, 42) triggers non-crossing violation on pair (1, 2)
    swapped = stack[[0, 2, 1]].copy()
    rep_swap = audit_uv_non_crossing(swapped)
    assert rep_swap.n_sheet_crossings == h * w
    assert rep_swap.sheet_crossing_rate == pytest.approx(0.5)
    assert rep_swap.min_sheet_clearance is not None and rep_swap.min_sheet_clearance < 0.0
    assert not rep_swap.is_valid

    # Explicit expected_sign="positive" and "negative"
    same_sign = "positive" if rep_ok.stack_orientation_sign == 1 else "negative"
    assert audit_uv_non_crossing(stack, expected_sign=same_sign).is_valid  # type: ignore[arg-type]
    opposite_sign = "negative" if rep_ok.stack_orientation_sign == 1 else "positive"
    rep_opp = audit_uv_non_crossing(stack, expected_sign=opposite_sign)  # type: ignore[arg-type]
    assert rep_opp.n_sheet_crossings == 2 * h * w
    assert not rep_opp.is_valid

    # .tifxyz (-1, -1, -1) sentinel padding & 1D cross-strip fallback vertex normals
    # (on a 1-px '+' cross, only the intersection center (4, 4) has both u and v tangents)
    padded = np.full((2, 8, 8, 3), -1.0, dtype=np.float64)
    rr, cc = np.mgrid[0:8, 0:8].astype(np.float64)
    cross_mask = (rr == 4) | (cc == 4)  # 1-px cross touches zero full 2x2 quads!
    for s_idx, z_val in enumerate((10.0, 22.0)):
        pts_s = np.stack([np.full_like(rr, z_val), rr * 2.0, cc * 2.0], axis=-1)
        padded[s_idx][cross_mask] = pts_s[cross_mask]

    rep_cross = audit_uv_non_crossing(padded)  # auto-masks (-1, -1, -1) sentinels
    assert rep_cross.n_valid_quads == 0
    assert rep_cross.sheet_ordering_available
    assert rep_cross.n_supported_sheet_pairs == 1
    assert rep_cross.n_abstained_sheet_pairs == 63
    assert rep_cross.n_sheet_crossings == 0

    # Broadcast 2D valid_mask on 4D stack + 100%-abstained stack
    rep_bcast = audit_uv_non_crossing(stack, valid_mask=np.ones((h, w), dtype=bool))
    assert rep_bcast.is_valid

    disjoint_mask = np.zeros((2, h, w), dtype=bool)
    disjoint_mask[0, :4, :4] = True
    disjoint_mask[1, 8:, 8:] = True
    rep_abst = audit_uv_non_crossing(stack[:2], valid_mask=disjoint_mask)
    assert not rep_abst.sheet_ordering_available
    assert rep_abst.n_supported_sheet_pairs == 0
    assert rep_abst.n_abstained_sheet_pairs == h * w
    assert not rep_abst.is_valid


def test_audit_uv_non_crossing_validation() -> None:
    with pytest.raises(ValueError, match="must have shape"):
        audit_uv_non_crossing(np.zeros((4, 4)))
    with pytest.raises(ValueError, match="Expected"):
        audit_uv_non_crossing(np.zeros((4, 4, 2)))
    with pytest.raises(ValueError, match="clearance_tol"):
        audit_uv_non_crossing(np.zeros((4, 4, 3)), clearance_tol=-0.5)
    with pytest.raises(ValueError, match="clearance_tol"):
        audit_uv_non_crossing(np.zeros((4, 4, 3)), clearance_tol=True)
    with pytest.raises(ValueError, match="expected_sign"):
        audit_uv_non_crossing(np.zeros((4, 4, 3)), expected_sign="inward")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="valid_mask shape"):
        audit_uv_non_crossing(
            np.zeros((2, 4, 4, 3)), valid_mask=np.ones((3, 4, 4), dtype=bool)
        )
