"""Residue-aware 2D phase unwrapping and winding / UV geometry QA for WSM.

Pure NumPy + SciPy quality-assurance and phase-unwrapping utilities for
winding-surface models (WSM), with zero mandatory C++ bindings or PyTorch
imports at module import time:

1. ``detect_phase_residues`` and ``unwrap_phase_branch_cut`` — Goldstein / InSAR
   closed-plaquette residue detection and dipole branch-cut flood-fill 2D phase
   unwrapping for wrapped phase fields in turns ``[-0.5, 0.5)`` or radians
   ``[-pi, pi)``. Prevents global tear-propagation stripes caused by naive 1D
   ``np.unwrap`` across papyrus cracks, voids, and delamination tips.
2. ``audit_winding_integrality`` — closed-plaquette loop-closure / holonomy and
   integer-turn step consistency diagnostic for 2D ``(H, W)`` and 3D
   ``(D, H, W)`` WSM winding predictions.
3. ``audit_uv_non_crossing`` — signed 2D UV Jacobian injectivity and multi-wrap
   sheet ordering / non-crossing diagnostic for ``.tifxyz`` surfaces of shape
   ``(H, W, 3)`` or ``(N_sheets, H, W, 3)``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields
from typing import Any, Literal

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

__all__ = [
    "PhaseUnwrapDiagnostics",
    "WindingIntegralityAudit",
    "UVNonCrossingAudit",
    "detect_phase_residues",
    "unwrap_phase_branch_cut",
    "audit_winding_integrality",
    "audit_uv_non_crossing",
]

TWO_PI = 2.0 * np.pi
_AUTO_TURNS_BOUND = 0.5 + 1e-4
_JACOBIAN_AREA_EPS = 1e-9


class _AuditMappingMixin:
    """Provide lightweight read-only dict-like access on frozen audit dataclasses."""

    def as_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}  # type: ignore[arg-type]

    def keys(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self))  # type: ignore[arg-type]

    def __getitem__(self, key: str) -> Any:
        if key not in self.keys():
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default) if key in self.keys() else default


@dataclass(frozen=True)
class PhaseUnwrapDiagnostics(_AuditMappingMixin):
    """Telemetry from Goldstein residue-aware dipole branch-cut phase unwrapping."""

    unit: str
    period: float
    residues: np.ndarray
    branch_cut_mask: np.ndarray
    n_residues: int
    n_positive_residues: int
    n_negative_residues: int
    n_dipole_pairs: int
    n_border_ties: int
    n_branch_cuts: int
    cut_plaquette_count: int
    n_components: int
    n_valid_pixels: int
    n_unwrapped_pixels: int
    coverage: float


@dataclass(frozen=True)
class WindingIntegralityAudit(_AuditMappingMixin):
    """Closed-plaquette holonomy and integer-turn consistency summary."""

    ndim: int
    shape: tuple[int, ...]
    tol: float
    unit: str
    n_valid_samples: int
    n_plaquettes: int
    n_holonomy_plaquettes: int
    holonomy_violation_rate: float
    n_violating_plaquettes: int
    violation_rate: float
    n_edges: int
    n_tear_edges: int
    n_integer_jump_edges: int
    n_fractional_tear_edges: int
    tear_edge_rate: float
    fractional_tear_rate: float
    mean_integer_deviation: float
    median_integer_deviation: float
    voxel_integrality_violation_rate: float
    is_consistent: bool


@dataclass(frozen=True)
class UVNonCrossingAudit(_AuditMappingMixin):
    """Signed 2D UV Jacobian injectivity and multi-sheet non-crossing summary."""

    n_sheets: int
    grid_shape: tuple[int, int]
    n_valid_vertices: int
    n_valid_quads: int
    n_flipped_quads: int
    n_degenerate_quads: int
    n_fold_creases: int
    uv_flip_rate: float
    min_signed_jacobian: float
    uv_injective: bool
    sheet_ordering_available: bool
    stack_orientation_sign: int
    n_possible_sheet_pairs: int
    n_supported_sheet_pairs: int
    n_abstained_sheet_pairs: int
    sheet_pair_coverage: float | None
    n_sheet_crossings: int
    sheet_crossing_rate: float
    min_sheet_clearance: float | None
    is_valid: bool


# ---------------------------------------------------------------------------
# Phase wrapping & dual-grid path helpers
# ---------------------------------------------------------------------------


def _resolve_period(
    values: np.ndarray,
    unit: Literal["auto", "turns", "radians"],
) -> tuple[str, float]:
    if unit == "turns":
        return "turns", 1.0
    if unit == "radians":
        return "radians", TWO_PI
    if unit != "auto":
        raise ValueError(f"unit must be 'auto', 'turns', or 'radians', got {unit!r}")
    finite = values[np.isfinite(values)]
    if finite.size == 0 or float(np.max(np.abs(finite))) <= _AUTO_TURNS_BOUND:
        return "turns", 1.0
    return "radians", TWO_PI


def _wrap_period(delta: np.ndarray, period: float) -> np.ndarray:
    """Wrap scalar/array phase differences into ``(-period/2, period/2]``."""
    half = 0.5 * period
    return half - np.mod(half - delta, period)


def _validate_2d_phase_and_mask(
    wrapped_phase: Any,
    mask: Any | None,
) -> tuple[np.ndarray, np.ndarray]:
    phase = np.asarray(wrapped_phase, dtype=np.float64)
    if phase.ndim != 2 or phase.shape[0] < 2 or phase.shape[1] < 2:
        raise ValueError(
            f"wrapped_phase must be a 2D array with shape >= (2, 2), got {phase.shape}"
        )
    valid = np.isfinite(phase)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != phase.shape:
            raise ValueError(
                f"mask shape {m.shape} does not match wrapped_phase shape {phase.shape}"
            )
        valid = valid & m
    return phase, valid


def _dual_4conn_path(r0: int, c0: int, r1: int, c1: int) -> list[tuple[int, int]]:
    """Deterministic 4-connected dual staircase path from ``(r0, c0)`` to ``(r1, c1)``."""
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    r, c = r0, c0
    ix = 0
    iy = 0
    pts = [(r, c)]
    for _ in range(dr + dc):
        if ix < dr and (iy == dc or (2 * ix + 1) * dc <= (2 * iy + 1) * dr):
            r += sr
            ix += 1
        else:
            c += sc
            iy += 1
        pts.append((r, c))
    return pts


def _apply_dual_cut_path(
    pts: list[tuple[int, int]],
    cut_plaq: np.ndarray,
    cut_dx: np.ndarray,
    cut_dy: np.ndarray,
) -> None:
    """Mark cut plaquettes and crossed primal edges along a 4-connected dual path."""
    hc, wc = cut_plaq.shape
    for (ra, ca), (rb, cb) in zip(pts[:-1], pts[1:]):
        if 0 <= ra < hc and 0 <= ca < wc:
            cut_plaq[ra, ca] = True
        if 0 <= rb < hc and 0 <= cb < wc:
            cut_plaq[rb, cb] = True
        if ca == cb:
            cut_dx[max(ra, rb), ca] = True
        else:
            cut_dy[ra, max(ca, cb)] = True


def _build_grid_csr(pass_h: np.ndarray, pass_v: np.ndarray) -> sparse.csr_matrix:
    """Build a symmetric 2D 4-neighbor grid CSR matrix without COO sorting."""
    h, w = pass_h.shape[0], pass_v.shape[1]
    n_nodes = h * w
    nb = np.zeros((h, w, 4), dtype=bool)
    nb[1:, :, 0] = pass_v
    nb[:, 1:, 1] = pass_h
    nb[:, :-1, 2] = pass_h
    nb[:-1, :, 3] = pass_v
    nb_flat = nb.reshape(n_nodes, 4)
    deg = nb_flat.sum(axis=1, dtype=np.int32)
    offs = np.array([-w, -1, 1, w], dtype=np.int32)
    indices = (np.arange(n_nodes, dtype=np.int32)[:, None] + offs[None, :])[nb_flat]
    indptr = np.empty(n_nodes + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(deg, out=indptr[1:])
    data = np.ones(len(indices), dtype=np.uint8)
    return sparse.csr_matrix((data, indices, indptr), shape=(n_nodes, n_nodes), copy=False)


# ---------------------------------------------------------------------------
# 1) Goldstein / InSAR residue detection & dipole branch-cut 2D unwrapping
# ---------------------------------------------------------------------------


def detect_phase_residues(
    wrapped_phase: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    unit: Literal["auto", "turns", "radians"] = "auto",
) -> np.ndarray:
    """Compute integer ``{-1, 0, +1}`` Goldstein phase residues on ``2x2`` plaquettes.

    Parameters
    ----------
    wrapped_phase:
        2D wrapped phase array ``(H, W)`` in turns ``[-0.5, 0.5)`` or radians
        ``[-pi, pi)``.
    mask:
        Optional boolean validity mask ``(H, W)``. Plaquettes touching any
        invalid or non-finite corner receive charge ``0``.
    unit:
        ``"auto"`` (default: turns when ``max(|phase|) <= 0.5``, else radians),
        ``"turns"``, or ``"radians"``.

    Returns
    -------
    np.ndarray
        ``(H - 1, W - 1)`` ``int8`` array of plaquette circulation charges around
        ``(i, j) -> (i, j+1) -> (i+1, j+1) -> (i+1, j) -> (i, j)``.
    """
    phase, valid = _validate_2d_phase_and_mask(wrapped_phase, mask)
    _, period = _resolve_period(phase[valid] if valid.any() else phase, unit)
    safe = np.where(valid, phase, 0.0)
    dx = _wrap_period(safe[:, 1:] - safe[:, :-1], period)
    dy = _wrap_period(safe[1:, :] - safe[:-1, :], period)
    valid_plaq = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, 1:] & valid[1:, :-1]
    circ = dx[:-1, :] + dy[:, 1:] - dx[1:, :] - dy[:, :-1]
    return np.where(valid_plaq, np.rint(circ / period).astype(np.int8), np.int8(0))


def unwrap_phase_branch_cut(
    wrapped_phase: np.ndarray,
    mask: np.ndarray | None = None,
    max_radius: float = 16,
    *,
    unit: Literal["auto", "turns", "radians"] = "auto",
    cost: np.ndarray | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, PhaseUnwrapDiagnostics]:
    """Unwrap a 2D phase field via Goldstein dipole branch cuts and BFS flood-fill.

    Opposite-charge ``+1 / -1`` phase residues (including net topological winding
    charges enclosed by masked interior holes/cracks) within ``max_radius``
    plaquettes are paired shortest-dipole-first via ``cKDTree`` and connected on
    the dual lattice; any remaining unbalanced charges are discharged to the
    nearest exterior-connected mask boundary or image border so every unblocked
    primal loop has zero net holonomy.

    Parameters
    ----------
    wrapped_phase:
        2D wrapped phase ``(H, W)`` in turns ``[-0.5, 0.5)`` or radians ``[-pi, pi)``.
    mask:
        Optional boolean validity mask ``(H, W)``. Masked or non-finite pixels
        output ``np.nan``.
    max_radius:
        Maximum Euclidean search radius (in plaquettes) for pairing opposite-sign
        residue dipoles before discharging leftover charges to the nearest
        exterior boundary. Must be finite and ``>= 0``.
    unit:
        ``"auto"``, ``"turns"``, or ``"radians"``.
    cost:
        Optional non-negative ``(H - 1, W - 1)`` cut-cost weight array biasing
        dipole partner selection toward low-coherence tears.
    return_diagnostics:
        If ``True``, return ``(unwrapped, PhaseUnwrapDiagnostics)``.

    Returns
    -------
    np.ndarray or tuple[np.ndarray, PhaseUnwrapDiagnostics]
        Unwrapped ``float64`` phase array ``(H, W)`` in the same units as input.
    """
    phase, valid = _validate_2d_phase_and_mask(wrapped_phase, mask)
    if isinstance(max_radius, bool) or not np.isfinite(float(max_radius)) or float(max_radius) < 0.0:
        raise ValueError(f"max_radius must be a finite number >= 0, got {max_radius!r}")
    radius = float(max_radius)

    h, w = phase.shape
    hc, wc = h - 1, w - 1
    if cost is not None:
        cost_arr = np.asarray(cost, dtype=np.float64)
        if cost_arr.shape != (hc, wc):
            raise ValueError(f"cost must have shape {(hc, wc)}, got {cost_arr.shape}")
        if not np.all(np.isfinite(cost_arr)) or float(np.min(cost_arr)) < 0.0:
            raise ValueError("cost must be finite and non-negative everywhere")
    else:
        cost_arr = None

    resolved_unit, period = _resolve_period(phase[valid] if valid.any() else phase, unit)
    safe = np.where(valid, phase, 0.0)
    dx = _wrap_period(safe[:, 1:] - safe[:, :-1], period)
    dy = _wrap_period(safe[1:, :] - safe[:-1, :], period)
    valid_plaq = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, 1:] & valid[1:, :-1]
    res_full = np.rint((dx[:-1, :] + dy[:, 1:] - dx[1:, :] - dy[:, :-1]) / period).astype(np.int8)
    residues = np.where(valid_plaq, res_full, np.int8(0))

    # Account for multiply-connected masks: collapse each isolated interior hole of
    # ~valid_plaq to its net perimeter winding charge so valid paths encircling a
    # masked vortex core also receive a branch cut, while grounding exterior regions.
    eff_res = residues.astype(np.int32)
    padded_inv = np.ones((hc + 2, wc + 2), dtype=bool)
    padded_inv[1:-1, 1:-1] = ~valid_plaq
    inv_labels, n_inv = ndi.label(padded_inv)
    ext_label = int(inv_labels[0, 0])
    if n_inv > 1:
        inner_labels = inv_labels[1:-1, 1:-1].ravel()
        hole_sums = np.bincount(
            inner_labels, weights=res_full.ravel(), minlength=n_inv + 1
        )
        hole_sums[0] = 0.0
        hole_sums[ext_label] = 0.0
        hole_charges = np.rint(hole_sums).astype(np.int32)
        charged_holes = np.flatnonzero(hole_charges != 0)
        if charged_holes.size:
            uniq_lbls, first_idx = np.unique(inner_labels, return_index=True)
            first_map = dict(zip(uniq_lbls.tolist(), first_idx.tolist()))
            for hl in charged_holes.tolist():
                fi = first_map[hl]
                eff_res[fi // wc, fi % wc] += int(hole_charges[hl])

    pos_rc = np.argwhere(eff_res > 0)
    neg_rc = np.argwhere(eff_res < 0)
    if pos_rc.size and np.any(eff_res[pos_rc[:, 0], pos_rc[:, 1]] > 1):
        pos_rc = np.repeat(pos_rc, eff_res[pos_rc[:, 0], pos_rc[:, 1]], axis=0)
    if neg_rc.size and np.any(eff_res[neg_rc[:, 0], neg_rc[:, 1]] < -1):
        neg_rc = np.repeat(neg_rc, -eff_res[neg_rc[:, 0], neg_rc[:, 1]], axis=0)

    n_pos = int(np.sum(residues[residues > 0]))
    n_neg = int(-np.sum(residues[residues < 0]))

    cut_plaq = np.zeros((hc, wc), dtype=bool)
    cut_dx = np.zeros((h, w - 1), dtype=bool)
    cut_dy = np.zeros((h - 1, w), dtype=bool)

    used_p = np.zeros(len(pos_rc), dtype=bool)
    used_n = np.zeros(len(neg_rc), dtype=bool)
    n_dipole_pairs = 0

    if len(pos_rc) > 0 and len(neg_rc) > 0 and radius > 0.0:
        tree = cKDTree(neg_rc)
        hits = tree.query_ball_point(pos_rc, r=radius)
        candidates: list[tuple[float, int, int, list[tuple[int, int]] | None]] = []
        for pi, nlist in enumerate(hits):
            pr, pc = int(pos_rc[pi, 0]), int(pos_rc[pi, 1])
            for ni in nlist:
                nr, nc = int(neg_rc[ni, 0]), int(neg_rc[ni, 1])
                dr = pr - nr
                dc = pc - nc
                if cost_arr is None:
                    candidates.append((float(dr * dr + dc * dc), pi, ni, None))
                else:
                    pts = _dual_4conn_path(pr, pc, nr, nc)
                    mean_c = float(np.mean([cost_arr[r, c] for r, c in pts]))
                    metric = float(np.hypot(dr, dc)) * (1.0 + mean_c)
                    candidates.append((metric, pi, ni, pts))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        for _, pi, ni, cached_pts in candidates:
            if used_p[pi] or used_n[ni]:
                continue
            used_p[pi] = True
            used_n[ni] = True
            n_dipole_pairs += 1
            pts = (
                cached_pts
                if cached_pts is not None
                else _dual_4conn_path(
                    int(pos_rc[pi, 0]),
                    int(pos_rc[pi, 1]),
                    int(neg_rc[ni, 0]),
                    int(neg_rc[ni, 1]),
                )
            )
            _apply_dual_cut_path(pts, cut_plaq, cut_dx, cut_dy)

    leftovers = np.concatenate([pos_rc[~used_p], neg_rc[~used_n]], axis=0)
    n_border_ties = int(len(leftovers))
    if n_border_ties > 0:
        not_exterior = inv_labels != ext_label
        _, nearest_idx = ndi.distance_transform_edt(not_exterior, return_indices=True)
        for r0_raw, c0_raw in leftovers:
            r0, c0 = int(r0_raw), int(c0_raw)
            cut_plaq[r0, c0] = True
            tr = int(nearest_idx[0, r0 + 1, c0 + 1]) - 1
            tc = int(nearest_idx[1, r0 + 1, c0 + 1]) - 1
            pts = _dual_4conn_path(r0, c0, tr, tc)
            _apply_dual_cut_path(pts, cut_plaq, cut_dx, cut_dy)

    n_total = h * w
    valid_flat = valid.ravel()
    n_valid_pixels = int(np.count_nonzero(valid_flat))
    phi_flat = np.full(n_total, np.nan, dtype=np.float64)

    if n_valid_pixels == 0:
        unwrapped = phi_flat.reshape(h, w)
        if not return_diagnostics:
            return unwrapped
        diag = PhaseUnwrapDiagnostics(
            unit=resolved_unit,
            period=period,
            residues=residues,
            branch_cut_mask=cut_plaq,
            n_residues=0,
            n_positive_residues=0,
            n_negative_residues=0,
            n_dipole_pairs=0,
            n_border_ties=0,
            n_branch_cuts=0,
            cut_plaquette_count=0,
            n_components=0,
            n_valid_pixels=0,
            n_unwrapped_pixels=0,
            coverage=0.0,
        )
        return unwrapped, diag

    pass_h = valid[:, :-1] & valid[:, 1:] & ~cut_dx
    pass_v = valid[:-1, :] & valid[1:, :] & ~cut_dy
    adj = _build_grid_csr(pass_h, pass_v)
    _, labels = csgraph.connected_components(adj, directed=False)
    valid_indices = np.flatnonzero(valid_flat)
    _, first_pos = np.unique(labels[valid_indices], return_index=True)
    seeds = valid_indices[np.sort(first_pos)].astype(np.int32)
    n_components = int(len(seeds))

    # Append a single directed super-root row N -> seeds onto the symmetric CSR graph
    root = n_total
    aug_indices = np.concatenate([adj.indices, seeds])
    aug_indptr = np.empty(n_total + 2, dtype=np.int32)
    aug_indptr[:-1] = adj.indptr
    aug_indptr[-1] = adj.indptr[-1] + n_components
    aug_data = np.ones(len(aug_indices), dtype=np.uint8)
    adj_aug = sparse.csr_matrix(
        (aug_data, aug_indices, aug_indptr),
        shape=(n_total + 1, n_total + 1),
        copy=False,
    )
    order, pred = csgraph.breadth_first_order(
        adj_aug, root, directed=True, return_predecessors=True
    )

    grid_ids = np.arange(n_total, dtype=np.int32).reshape(h, w)
    safe_flat = safe.ravel()
    dx_flat = np.zeros(n_total, dtype=np.float64)
    dx_flat[grid_ids[:, :-1].ravel()] = dx.ravel()
    dy_flat = np.zeros(n_total, dtype=np.float64)
    dy_flat[grid_ids[:-1, :].ravel()] = dy.ravel()

    ord_nodes = order[1:]
    par_nodes = pred[ord_nodes]
    is_seed = par_nodes == root
    safe_par = np.where(is_seed, 0, par_nodes)
    diff_idx = ord_nodes - safe_par

    step_delta = np.where(
        is_seed,
        safe_flat[ord_nodes],
        np.where(
            diff_idx == 1,
            dx_flat[safe_par],
            np.where(
                diff_idx == -1,
                -dx_flat[ord_nodes],
                np.where(diff_idx == w, dy_flat[safe_par], -dy_flat[ord_nodes]),
            ),
        ),
    )

    acc = np.zeros(n_total + 1, dtype=np.float64)
    for u, p, d in zip(ord_nodes.tolist(), par_nodes.tolist(), step_delta.tolist()):
        acc[u] = acc[p] + d
    phi_flat[ord_nodes] = acc[ord_nodes]

    unwrapped = phi_flat.reshape(h, w)
    if not return_diagnostics:
        return unwrapped

    n_unwrapped = int(np.count_nonzero(np.isfinite(unwrapped) & valid))
    diag = PhaseUnwrapDiagnostics(
        unit=resolved_unit,
        period=period,
        residues=residues,
        branch_cut_mask=cut_plaq,
        n_residues=n_pos + n_neg,
        n_positive_residues=n_pos,
        n_negative_residues=n_neg,
        n_dipole_pairs=n_dipole_pairs,
        n_border_ties=n_border_ties,
        n_branch_cuts=n_dipole_pairs + n_border_ties,
        cut_plaquette_count=int(np.count_nonzero(cut_plaq)),
        n_components=n_components,
        n_valid_pixels=n_valid_pixels,
        n_unwrapped_pixels=n_unwrapped,
        coverage=float(n_unwrapped / n_valid_pixels),
    )
    return unwrapped, diag


# ---------------------------------------------------------------------------
# 2) 2D / 3D WSM winding loop-closure (holonomy) & integrality diagnostic
# ---------------------------------------------------------------------------


def _audit_2d_plane_plaquettes(
    phi_2d: np.ndarray,
    valid_2d: np.ndarray,
    tol: float,
) -> tuple[int, int, int]:
    """Return ``(n_plaq, n_holonomy, n_violating)`` across all 2D ``(R, C)`` slices.

    ``phi_2d`` and ``valid_2d`` have shape ``(B, R, C)`` (with ``B == 1`` for 2D inputs).
    """
    v_plaq = (
        valid_2d[:, :-1, :-1]
        & valid_2d[:, :-1, 1:]
        & valid_2d[:, 1:, 1:]
        & valid_2d[:, 1:, :-1]
    )
    n_plaq = int(np.count_nonzero(v_plaq))
    if n_plaq == 0:
        return 0, 0, 0

    safe = np.where(valid_2d, phi_2d, 0.0)
    raw_dx = safe[:, :, 1:] - safe[:, :, :-1]
    raw_dy = safe[:, 1:, :] - safe[:, :-1, :]
    w_dx = _wrap_period(raw_dx, 1.0)
    w_dy = _wrap_period(raw_dy, 1.0)

    circ = w_dx[:, :-1, :] + w_dy[:, :, 1:] - w_dx[:, 1:, :] - w_dy[:, :, :-1]
    holonomy = np.rint(circ).astype(np.int8) != 0

    e_top = np.abs(raw_dx[:, :-1, :])
    e_bot = np.abs(raw_dx[:, 1:, :])
    e_left = np.abs(raw_dy[:, :, :-1])
    e_right = np.abs(raw_dy[:, :, 1:])
    jump_defect = np.maximum(np.maximum(e_top, e_bot), np.maximum(e_left, e_right)) >= 0.5

    f_top = np.abs(raw_dx[:, :-1, :] - np.rint(raw_dx[:, :-1, :]))
    f_bot = np.abs(raw_dx[:, 1:, :] - np.rint(raw_dx[:, 1:, :]))
    f_left = np.abs(raw_dy[:, :, :-1] - np.rint(raw_dy[:, :, :-1]))
    f_right = np.abs(raw_dy[:, :, 1:] - np.rint(raw_dy[:, :, 1:]))
    frac_defect = np.maximum(np.maximum(f_top, f_bot), np.maximum(f_left, f_right)) > tol

    hol_v = holonomy & v_plaq
    viol_v = (holonomy | jump_defect | frac_defect) & v_plaq
    return n_plaq, int(np.count_nonzero(hol_v)), int(np.count_nonzero(viol_v))


def audit_winding_integrality(
    winding_field: np.ndarray,
    mask: np.ndarray | None = None,
    tol: float = 0.25,
    *,
    unit: Literal["turns", "radians"] = "turns",
) -> WindingIntegralityAudit:
    """Audit closed-plaquette holonomy and integer-turn consistency of a 2D/3D winding field.

    Evaluates elementary ``2x2`` coordinate plaquettes (1 plane in 2D ``(H, W)``;
    all 3 orthogonal ``zy``, ``zx``, ``yx`` planes in 3D ``(D, H, W)``) and
    adjacent lattice edges for:

    - **Wrapped holonomy**: non-zero closed-loop circulation charge around a
      ``2x2`` plaquette, indicating an unguarded phase vortex / dislocation.
    - **Wrap-jump tears**: single-edge jumps ``|dphi| >= 0.5`` turns, split into
      integer wrap-offset jumps (``|dphi - round(dphi)| <= tol``) and fractional
      tears (``|dphi - round(dphi)| > tol``, e.g. half-turn tile seam blends).
    - **Sample integrality residual**: ``|phi - round(phi)|`` summary statistics
      for discrete sheet-ridge masks.
    """
    arr = np.asarray(winding_field, dtype=np.float64)
    if arr.ndim not in (2, 3) or any(s < 2 for s in arr.shape):
        raise ValueError(
            f"winding_field must be a 2D or 3D array with all axes >= 2, got {arr.shape}"
        )
    if isinstance(tol, bool) or not np.isfinite(float(tol)) or not (0.0 <= float(tol) <= 0.5):
        raise ValueError(f"tol must be finite and in [0.0, 0.5], got {tol!r}")
    tol_f = float(tol)

    if unit == "turns":
        phi = arr
    elif unit == "radians":
        phi = arr / TWO_PI
    else:
        raise ValueError(f"unit must be 'turns' or 'radians', got {unit!r}")

    valid = np.isfinite(phi)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != phi.shape:
            raise ValueError(
                f"mask shape {m.shape} does not match winding_field shape {phi.shape}"
            )
        valid = valid & m

    n_valid = int(np.count_nonzero(valid))

    # Edge-level jump & fractional-turn consistency across all axes
    n_edges = 0
    n_tear_edges = 0
    n_int_jumps = 0
    n_frac_tears = 0
    safe = np.where(valid, phi, 0.0)
    for ax in range(phi.ndim):
        sl_lo = [slice(None)] * phi.ndim
        sl_hi = [slice(None)] * phi.ndim
        sl_lo[ax] = slice(None, -1)
        sl_hi[ax] = slice(1, None)
        e_valid = valid[tuple(sl_lo)] & valid[tuple(sl_hi)]
        if not np.any(e_valid):
            continue
        diffs = (safe[tuple(sl_hi)] - safe[tuple(sl_lo)])[e_valid]
        abs_d = np.abs(diffs)
        frac_d = np.abs(diffs - np.rint(diffs))
        tears = abs_d >= 0.5
        n_edges += int(diffs.size)
        n_tear_edges += int(np.count_nonzero(tears))
        n_int_jumps += int(np.count_nonzero(tears & (frac_d <= tol_f)))
        n_frac_tears += int(np.count_nonzero(frac_d > tol_f))

    # Plaquette-level closed-loop holonomy & tear audit
    if phi.ndim == 2:
        n_plaq, n_hol, n_viol = _audit_2d_plane_plaquettes(phi[None], valid[None], tol_f)
    else:
        p_yx, h_yx, v_yx = _audit_2d_plane_plaquettes(phi, valid, tol_f)
        p_zx, h_zx, v_zx = _audit_2d_plane_plaquettes(
            np.swapaxes(phi, 0, 1), np.swapaxes(valid, 0, 1), tol_f
        )
        p_zy, h_zy, v_zy = _audit_2d_plane_plaquettes(
            np.moveaxis(phi, 2, 0), np.moveaxis(valid, 2, 0), tol_f
        )
        n_plaq = p_yx + p_zx + p_zy
        n_hol = h_yx + h_zx + h_zy
        n_viol = v_yx + v_zx + v_zy

    if n_valid > 0:
        vals = phi[valid]
        int_dev = np.abs(vals - np.rint(vals))
        mean_int_dev = float(np.mean(int_dev))
        med_int_dev = float(np.median(int_dev))
        vox_viol_rate = float(np.mean(int_dev > tol_f))
    else:
        mean_int_dev = 0.0
        med_int_dev = 0.0
        vox_viol_rate = 0.0

    hol_rate = float(n_hol / n_plaq) if n_plaq > 0 else 0.0
    viol_rate = float(n_viol / n_plaq) if n_plaq > 0 else 0.0
    tear_rate = float(n_tear_edges / n_edges) if n_edges > 0 else 0.0
    frac_rate = float(n_frac_tears / n_edges) if n_edges > 0 else 0.0

    return WindingIntegralityAudit(
        ndim=phi.ndim,
        shape=tuple(int(s) for s in phi.shape),
        tol=tol_f,
        unit=unit,
        n_valid_samples=n_valid,
        n_plaquettes=n_plaq,
        n_holonomy_plaquettes=n_hol,
        holonomy_violation_rate=hol_rate,
        n_violating_plaquettes=n_viol,
        violation_rate=viol_rate,
        n_edges=n_edges,
        n_tear_edges=n_tear_edges,
        n_integer_jump_edges=n_int_jumps,
        n_fractional_tear_edges=n_frac_tears,
        tear_edge_rate=tear_rate,
        fractional_tear_rate=frac_rate,
        mean_integer_deviation=mean_int_dev,
        median_integer_deviation=med_int_dev,
        voxel_integrality_violation_rate=vox_viol_rate,
        is_consistent=(n_plaq > 0 and n_viol == 0),
    )


# ---------------------------------------------------------------------------
# 3) Signed 2D UV Jacobian injectivity & multi-wrap sheet non-crossing audit
# ---------------------------------------------------------------------------


def _orient_sheet_quads(
    pts_s: np.ndarray,
    valid_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Audit UV quads on one ``(H, W, 3)`` sheet and return oriented vertex normals.

    Returns
    -------
    q_valid : (H-1, W-1) bool
    q_degen : (H-1, W-1) bool
    q_flipped : (H-1, W-1) bool
    signed_jac : (H-1, W-1) float64  (signed quad UV area, 0 where invalid/degenerate)
    vert_normals : (H, W, 3) float64 (smoothly oriented unit vertex normals)
    n_creases : int
    """
    h, w, _ = pts_s.shape
    hc, wc = h - 1, w - 1
    q_valid = valid_s[:-1, :-1] & valid_s[:-1, 1:] & valid_s[1:, :-1] & valid_s[1:, 1:]
    safe_pts = np.where(valid_s[..., None], pts_s, 0.0)

    p00 = safe_pts[:-1, :-1]
    p01 = safe_pts[:-1, 1:]
    p10 = safe_pts[1:, :-1]
    p11 = safe_pts[1:, 1:]

    # Consistent right-handed UV orientation on both corner triangles of each quad
    n_a = np.cross(p01 - p00, p10 - p00)
    n_b = np.cross(p11 - p10, p11 - p01)
    n_q = 0.5 * (n_a + n_b)

    norm_a = np.linalg.norm(n_a, axis=-1)
    norm_b = np.linalg.norm(n_b, axis=-1)
    norm_q = np.linalg.norm(n_q, axis=-1)

    q_degen = q_valid & (
        (norm_a <= _JACOBIAN_AREA_EPS)
        | (norm_b <= _JACOBIAN_AREA_EPS)
        | (norm_q <= _JACOBIAN_AREA_EPS)
    )
    q_live = q_valid & ~q_degen
    unit_q = np.zeros_like(n_q)
    unit_q[q_live] = n_q[q_live] / norm_q[q_live, None]

    intra_fold = q_live & ((n_a * n_b).sum(axis=-1) <= 0.0)

    # Smooth adjacent-quad orientation transport (handles full 360-deg curved scroll sheets
    # without false positives while flagging >90-deg UV fold-overs and inverted flaps).
    pair_h = q_live[:, :-1] & q_live[:, 1:]
    dot_h = (unit_q[:, :-1] * unit_q[:, 1:]).sum(axis=-1)
    smooth_h = pair_h & (dot_h > 0.0)
    crease_h = pair_h & (dot_h <= 0.0)

    pair_v = q_live[:-1, :] & q_live[1:, :]
    dot_v = (unit_q[:-1, :] * unit_q[1:, :]).sum(axis=-1)
    smooth_v = pair_v & (dot_v > 0.0)
    crease_v = pair_v & (dot_v <= 0.0)

    n_creases = int(np.count_nonzero(crease_h) + np.count_nonzero(crease_v))
    polarity = np.ones((hc, wc), dtype=np.float64)

    if np.any(q_live):
        adj = _build_grid_csr(smooth_h, smooth_v)
        n_comp, comp_labels = csgraph.connected_components(adj, directed=False)
        comp_2d = comp_labels.reshape(hc, wc)
        live_labels = comp_labels[q_live.ravel()]
        counts = np.bincount(live_labels, minlength=n_comp)
        main_comp = int(np.argmax(counts))

        # Build component-level crease graph to propagate opposite polarity across folds
        comp_neighbors: dict[int, set[int]] = {}
        for ca_arr, cb_arr in (
            (comp_2d[:, :-1][crease_h], comp_2d[:, 1:][crease_h]),
            (comp_2d[:-1, :][crease_v], comp_2d[1:, :][crease_v]),
        ):
            for ca, cb in zip(ca_arr.tolist(), cb_arr.tolist()):
                if ca != cb:
                    comp_neighbors.setdefault(ca, set()).add(cb)
                    comp_neighbors.setdefault(cb, set()).add(ca)

        comp_sign: dict[int, float] = {main_comp: 1.0}
        dq = deque([main_comp])
        while dq:
            cur = dq.popleft()
            cur_s = comp_sign[cur]
            for nxt in sorted(comp_neighbors.get(cur, ())):
                if nxt not in comp_sign:
                    comp_sign[nxt] = -cur_s
                    dq.append(nxt)

        # For disconnected valid patches with no crease border to main_comp, align with
        # main_comp's mean normal when the main patch is predominantly hemispheric.
        main_mask = q_live & (comp_2d == main_comp)
        main_mean_n = unit_q[main_mask].mean(axis=0)
        main_n_norm = float(np.linalg.norm(main_mean_n))

        for cid in np.flatnonzero(counts > 0).tolist():
            if cid not in comp_sign:
                if main_n_norm > 0.5:
                    c_mean_n = unit_q[q_live & (comp_2d == cid)].mean(axis=0)
                    comp_sign[cid] = -1.0 if float(np.dot(c_mean_n, main_mean_n)) < 0.0 else 1.0
                else:
                    comp_sign[cid] = 1.0

        sign_lut = np.ones(n_comp, dtype=np.float64)
        for cid, sgn in comp_sign.items():
            sign_lut[cid] = sgn
        polarity = sign_lut[comp_2d]

    q_flipped = q_live & ((polarity < 0.0) | intra_fold)
    signed_jac = np.where(
        q_live,
        np.where(q_flipped, -np.abs(0.5 * norm_q), 0.5 * norm_q),
        0.0,
    )

    # Accumulate rectifying (fold-unflipped) quad normals onto vertices for inter-sheet ordering
    rect_q = unit_q * polarity[..., None]
    rect_q[~q_live] = 0.0
    v_nrm = np.zeros((h, w, 3), dtype=np.float64)
    v_nrm[:-1, :-1] += rect_q
    v_nrm[:-1, 1:] += rect_q
    v_nrm[1:, :-1] += rect_q
    v_nrm[1:, 1:] += rect_q

    # Fallback central/one-sided tangent cross product for valid vertices touching no full quad
    v_norm_len = np.linalg.norm(v_nrm, axis=-1)
    need_fb = valid_s & (v_norm_len <= 1e-8)
    if np.any(need_fb):
        du = np.zeros_like(safe_pts)
        dv = np.zeros_like(safe_pts)
        has_u = np.zeros((h, w), dtype=bool)
        has_v = np.zeros((h, w), dtype=bool)

        u_fwd = valid_s[:, :-1] & valid_s[:, 1:]
        du[:, :-1][u_fwd] = safe_pts[:, 1:][u_fwd] - safe_pts[:, :-1][u_fwd]
        has_u[:, :-1] |= u_fwd
        u_bwd = ~has_u[:, 1:] & u_fwd
        du[:, 1:][u_bwd] = safe_pts[:, 1:][u_bwd] - safe_pts[:, :-1][u_bwd]
        has_u[:, 1:] |= u_bwd

        v_fwd = valid_s[:-1, :] & valid_s[1:, :]
        dv[:-1, :][v_fwd] = safe_pts[1:, :][v_fwd] - safe_pts[:-1, :][v_fwd]
        has_v[:-1, :] |= v_fwd
        v_bwd = ~has_v[1:, :] & v_fwd
        dv[1:, :][v_bwd] = safe_pts[1:, :][v_bwd] - safe_pts[:-1, :][v_bwd]
        has_v[1:, :] |= v_bwd

        fb_ok = need_fb & has_u & has_v
        if np.any(fb_ok):
            v_nrm[fb_ok] = np.cross(du[fb_ok], dv[fb_ok])
            v_norm_len = np.linalg.norm(v_nrm, axis=-1)

    good_v = v_norm_len > 1e-8
    v_nrm[good_v] /= v_norm_len[good_v, None]
    v_nrm[~good_v] = 0.0
    return q_valid, q_degen, q_flipped, signed_jac, v_nrm, n_creases


def audit_uv_non_crossing(
    zyx_grid_or_sheets: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    clearance_tol: float = 0.0,
    expected_sign: Literal["auto", "positive", "negative"] = "auto",
    sentinel: float | None = -1.0,
) -> UVNonCrossingAudit:
    """Audit signed 2D UV Jacobian injectivity and multi-wrap sheet ordering.

    Parameters
    ----------
    zyx_grid_or_sheets:
        ``.tifxyz`` coordinate grid of shape ``(H, W, 3)`` (single surface) or
        ``(N_sheets, H, W, 3)`` (consecutive papyrus wraps on a shared UV grid).
    valid_mask:
        Optional boolean mask of shape ``(H, W)`` or ``(N_sheets, H, W)``. When
        ``None``, finite vertices not equal to ``(sentinel, sentinel, sentinel)``
        are treated as valid.
    clearance_tol:
        Minimum strictly required normal-projected spacing (in voxels) between
        consecutive sheets ``k`` and ``k + 1``. Pairs with
        ``signed_clearance <= clearance_tol`` are counted as crossings.
    expected_sign:
        ``"auto"`` (infer global inward/outward wrap normal polarity from the
        median normal gap across the stack), ``"positive"``, or ``"negative"``.
    sentinel:
        Coordinate value marking padded ``.tifxyz`` cells when ``valid_mask`` is
        ``None`` (default ``-1.0``). Pass ``None`` to disable sentinel masking.
    """
    raw = np.asarray(zyx_grid_or_sheets, dtype=np.float64)
    if raw.ndim == 3:
        pts = raw[None, ...]
    elif raw.ndim == 4:
        pts = raw
    else:
        raise ValueError(
            f"zyx_grid_or_sheets must have shape (H, W, 3) or (N_sheets, H, W, 3), got {raw.shape}"
        )

    n_sheets, h, w, ch = pts.shape
    if n_sheets < 1 or h < 2 or w < 2 or ch != 3:
        raise ValueError(
            f"Expected (..., H>=2, W>=2, 3) with N_sheets>=1, got {raw.shape}"
        )
    if (
        isinstance(clearance_tol, bool)
        or not np.isfinite(float(clearance_tol))
        or float(clearance_tol) < 0.0
    ):
        raise ValueError(f"clearance_tol must be finite and >= 0, got {clearance_tol!r}")
    tol = float(clearance_tol)
    if expected_sign not in ("auto", "positive", "negative"):
        raise ValueError(
            f"expected_sign must be 'auto', 'positive', or 'negative', got {expected_sign!r}"
        )

    finite = np.isfinite(pts).all(axis=-1)
    if valid_mask is None:
        valid = finite
        if sentinel is not None:
            valid = valid & ~np.all(pts == float(sentinel), axis=-1)
    else:
        vm = np.asarray(valid_mask, dtype=bool)
        if raw.ndim == 3 and vm.shape == (h, w):
            vm = vm[None, :, :]
        elif raw.ndim == 4 and vm.shape == (h, w):
            vm = np.broadcast_to(vm[None, :, :], (n_sheets, h, w))
        elif vm.shape != (n_sheets, h, w):
            raise ValueError(
                f"valid_mask shape {vm.shape} is incompatible with input shape {raw.shape}"
            )
        valid = finite & vm

    total_valid_verts = int(np.count_nonzero(valid))
    total_valid_quads = 0
    total_flipped_quads = 0
    total_degen_quads = 0
    total_creases = 0
    min_jac_list: list[float] = []
    vert_normals = np.zeros((n_sheets, h, w, 3), dtype=np.float64)

    for s in range(n_sheets):
        qv, qd, qf, sjac, vn, nc = _orient_sheet_quads(pts[s], valid[s])
        n_qv = int(np.count_nonzero(qv))
        total_valid_quads += n_qv
        total_degen_quads += int(np.count_nonzero(qd))
        total_flipped_quads += int(np.count_nonzero(qf))
        total_creases += nc
        vert_normals[s] = vn
        if n_qv > 0:
            min_jac_list.append(float(np.min(sjac[qv])))

    min_signed_jac = min(min_jac_list) if min_jac_list else 0.0
    uv_flip_rate = (
        float(total_flipped_quads / total_valid_quads) if total_valid_quads > 0 else 0.0
    )
    uv_injective = (
        total_valid_quads > 0 and total_flipped_quads == 0 and total_degen_quads == 0
    )

    n_possible_pairs = max(n_sheets - 1, 0) * h * w
    if n_sheets < 2:
        return UVNonCrossingAudit(
            n_sheets=n_sheets,
            grid_shape=(h, w),
            n_valid_vertices=total_valid_verts,
            n_valid_quads=total_valid_quads,
            n_flipped_quads=total_flipped_quads,
            n_degenerate_quads=total_degen_quads,
            n_fold_creases=total_creases,
            uv_flip_rate=uv_flip_rate,
            min_signed_jacobian=min_signed_jac,
            uv_injective=uv_injective,
            sheet_ordering_available=False,
            stack_orientation_sign=0,
            n_possible_sheet_pairs=0,
            n_supported_sheet_pairs=0,
            n_abstained_sheet_pairs=0,
            sheet_pair_coverage=None,
            n_sheet_crossings=0,
            sheet_crossing_rate=0.0,
            min_sheet_clearance=None,
            is_valid=uv_injective,
        )

    nrm_lo = vert_normals[:-1]
    nrm_hi = vert_normals[1:]
    has_nrm_lo = np.linalg.norm(nrm_lo, axis=-1) > 0.5
    has_nrm_hi = np.linalg.norm(nrm_hi, axis=-1) > 0.5
    pair_present = valid[:-1] & valid[1:] & (has_nrm_lo | has_nrm_hi)

    n_supported = int(np.count_nonzero(pair_present))
    n_abstained = n_possible_pairs - n_supported
    pair_cov = float(n_supported / n_possible_pairs) if n_possible_pairs > 0 else None

    if n_supported == 0:
        return UVNonCrossingAudit(
            n_sheets=n_sheets,
            grid_shape=(h, w),
            n_valid_vertices=total_valid_verts,
            n_valid_quads=total_valid_quads,
            n_flipped_quads=total_flipped_quads,
            n_degenerate_quads=total_degen_quads,
            n_fold_creases=total_creases,
            uv_flip_rate=uv_flip_rate,
            min_signed_jacobian=min_signed_jac,
            uv_injective=uv_injective,
            sheet_ordering_available=False,
            stack_orientation_sign=0,
            n_possible_sheet_pairs=n_possible_pairs,
            n_supported_sheet_pairs=0,
            n_abstained_sheet_pairs=n_abstained,
            sheet_pair_coverage=pair_cov,
            n_sheet_crossings=0,
            sheet_crossing_rate=0.0,
            min_sheet_clearance=None,
            is_valid=False,
        )

    # Align upper normal to lower normal when both exist so antiparallel sheet parameterizations
    # do not cancel out (n_lo + n_hi == 0), then project inter-sheet 3D displacement.
    n_lo_p = nrm_lo[pair_present]
    n_hi_p = nrm_hi[pair_present]
    dot_lh = (n_lo_p * n_hi_p).sum(axis=-1, keepdims=True)
    n_hi_aligned = np.where(dot_lh < 0.0, -n_hi_p, n_hi_p)
    n_avg = n_lo_p + n_hi_aligned
    n_avg_len = np.linalg.norm(n_avg, axis=-1, keepdims=True)
    n_pair = np.where(n_avg_len > 1e-8, n_avg / np.maximum(n_avg_len, 1e-8), n_lo_p)

    delta_pts = pts[1:][pair_present] - pts[:-1][pair_present]
    raw_gap = (delta_pts * n_pair).sum(axis=-1)

    if expected_sign == "positive":
        stack_sign = 1
    elif expected_sign == "negative":
        stack_sign = -1
    else:
        stack_sign = 1 if float(np.median(raw_gap)) >= 0.0 else -1

    signed_clearance = stack_sign * raw_gap
    crossings = signed_clearance <= tol
    n_crossings = int(np.count_nonzero(crossings))
    crossing_rate = float(n_crossings / n_supported)
    min_clearance = float(np.min(signed_clearance))

    return UVNonCrossingAudit(
        n_sheets=n_sheets,
        grid_shape=(h, w),
        n_valid_vertices=total_valid_verts,
        n_valid_quads=total_valid_quads,
        n_flipped_quads=total_flipped_quads,
        n_degenerate_quads=total_degen_quads,
        n_fold_creases=total_creases,
        uv_flip_rate=uv_flip_rate,
        min_signed_jacobian=min_signed_jac,
        uv_injective=uv_injective,
        sheet_ordering_available=True,
        stack_orientation_sign=stack_sign,
        n_possible_sheet_pairs=n_possible_pairs,
        n_supported_sheet_pairs=n_supported,
        n_abstained_sheet_pairs=n_abstained,
        sheet_pair_coverage=pair_cov,
        n_sheet_crossings=n_crossings,
        sheet_crossing_rate=crossing_rate,
        min_sheet_clearance=min_clearance,
        is_valid=(uv_injective and n_crossings == 0),
    )
