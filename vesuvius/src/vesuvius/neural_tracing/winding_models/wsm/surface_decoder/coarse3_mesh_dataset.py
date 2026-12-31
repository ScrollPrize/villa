"""Dataset for 3-Sheet (k in {-1, 0, +1}) Coarse-Only Self-Continuing Mesh Decoding.

Samples center sheet `k = 0` strictly from large `atlas30k` surfaces (`is_large == True`),
and automatically discovers directly adjacent GT wraps `k = -1` (behind along -n0, dphi ~ -1)
and `k = +1` (in front along +n0, dphi ~ +1) from `mesh_sidecar_3sheet_{train,val}.pt`.
"""
from __future__ import annotations

import json
import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from vesuvius.neural_tracing.winding_models.wsm.augmentation.coarse_mesh import (
    _apply_flip_3d_coarse,
    _augment_coarse_fields,
    apply_flip_3d_q,
    build_continuation_prompt,
)
from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.common import (
    CUBE_SIDE_VX,
    GRID_HALF,
    GRID_SIZE,
    GRID_STEP_VX,
    canonical_frame_from_normal,
    normal_from_coarse_grad,
    resample_gt_sheet_canonical,
)


def _sample_phi_24(phi_24: torch.Tensor, pts_zyx: np.ndarray) -> np.ndarray:
    """Trilinearly sample `phi_24 [1, 24, 24, 24]` at `[..., 3]` cube-local ZYX coords."""
    orig_shape = pts_zyx.shape[:-1]
    p = pts_zyx.reshape(-1, 3)
    xyz_norm = (2.0 * torch.from_numpy(p[:, [2, 1, 0]].astype(np.float32)) / CUBE_SIDE_VX) - 1.0
    out = F.grid_sample(
        phi_24[None].float(),
        xyz_norm.view(1, 1, 1, -1, 3),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).view(-1).numpy()
    return out.reshape(orig_shape)


def _find_adjacent_gt_sheet(
    meshes: list[dict],
    center_idx: int,
    p0: np.ndarray,           # [3] ZYX
    n0: np.ndarray,           # [3] unit ZYX oriented along +grad_phi
    phi_24: torch.Tensor,     # [1, 24, 24, 24]
    phi0: float,
    flip_axes: tuple[bool, bool, bool],
    direction: int,           # -1 or +1
) -> tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray] | None:
    """Find directly adjacent GT sheet along `direction * n0` with `dphi ≈ direction` (avoids ±2 wrap confusion!)."""
    best = None
    best_score = 1e9
    for j, m in enumerate(meshes):
        if j == center_idx:
            continue
        pts = m["pts_zyx"].numpy().astype(np.float32)
        nrm = m["nrm_zyx"].numpy().astype(np.float32)
        val = m["valid"].numpy().astype(np.bool_)
        for ax, fl in enumerate(flip_axes):
            if fl:
                pts = pts.copy()
                nrm = nrm.copy()
                pts[..., ax] = CUBE_SIDE_VX - pts[..., ax]
                nrm[..., ax] = -nrm[..., ax]
        H, W = val.shape
        if H < 4 or W < 4:
            continue
        # Only consider interior vertices with full 3x3 valid neighborhood
        ok3 = (
            val[1:-1, 1:-1]
            & val[:-2, :-2] & val[:-2, 1:-1] & val[:-2, 2:]
            & val[1:-1, :-2] & val[1:-1, 2:]
            & val[2:, :-2] & val[2:, 1:-1] & val[2:, 2:]
        )
        if not ok3.any():
            continue
        p_in = pts[1:-1, 1:-1]
        diff = p_in - p0[None, None, :]
        t_n = (diff * n0[None, None, :]).sum(axis=-1)  # signed normal distance along +n0
        lat = np.linalg.norm(diff - t_n[..., None] * n0[None, None, :], axis=-1)
        # No arbitrary upper spacing cap! Allow arbitrarily wide delamination air gaps;
        # the coarse winding check `0.42 <= dphi * direction <= 1.62` below enforces exact +-1 wrap identity.
        lat_lim = np.maximum(20.0, 0.35 * np.abs(t_n))
        cand = ok3 & (lat <= lat_lim) & ((t_n * direction) >= 2.5)
        if not cand.any():
            continue
        # Pick point closest to the normal ray
        score_grid = np.where(cand, lat + 0.25 * np.abs(t_n), 1e9)
        ri, ci = np.unravel_index(int(np.argmin(score_grid)), score_grid.shape)
        r_j, c_j = int(ri) + 1, int(ci) + 1
        # Check normal alignment
        if abs(float(np.dot(nrm[r_j, c_j], n0))) < 0.78:
            continue
        # Verify coarse phase difference is ~ +-1 wrap (rejects +-2 wrap when +-1 is unlabeled!)
        p_j = pts[r_j, c_j]
        dphi = float(_sample_phi_24(phi_24, p_j) - phi0)
        if not (0.42 <= dphi * direction <= 1.62):
            continue
        sc = float(abs(t_n[ri, ci])) + 0.5 * float(lat[ri, ci])
        if sc < best_score:
            best_score = sc
            best = (j, r_j, c_j, pts, nrm, val)
    return best


MAX_FIBER_PTS = 32


def _composite_real_coarse_seam(
    phi_a: torch.Tensor,          # [1, 24^3 or 48^3]
    grad_a: torch.Tensor,         # [3, 24^3 or 48^3]
    cfeat_a: torch.Tensor,        # [256, 24, 24, 24]
    ori_a: np.ndarray,            # [3] int64 world ZYX (multiple of 16)
    phi_b: torch.Tensor,          # [1, 24^3 or 48^3]
    grad_b: torch.Tensor,         # [3, 24^3 or 48^3]
    cfeat_b: torch.Tensor,        # [256, 24, 24, 24]
    ori_b: np.ndarray,            # [3] int64 world ZYX (multiple of 16)
    seed_world_local: np.ndarray, # [3] unflipped cube-local ZYX
    rng: np.random.Generator,
    *,
    allow_unaligned: bool = True,
    q_a: torch.Tensor | None = None,
    q_b: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, bool]:
    """Composite a REAL independent overlapping 384³ coarse tile B across a seam plane inside tile A.

    Supports both `24³` and `48³` `phi/grad/Q` grids seamlessly (Q is sign-invariant across seams!).
    """
    diff = (ori_b - ori_a).astype(np.int64)
    if (diff % 16 != 0).any():
        return phi_a, grad_a, cfeat_a, q_a, False
    dc = (diff // 16).tolist()
    sl_a = tuple(slice(max(0, d), min(24, 24 + d)) for d in dc)
    sl_b = tuple(slice(max(0, -d), min(24, 24 - d)) for d in dc)
    if any(s.stop - s.start < 4 for s in sl_a):
        return phi_a, grad_a, cfeat_a, q_a, False

    gs = int(phi_a.shape[-1]) // 24
    sl_a_hi = tuple(slice(s.start * gs, s.stop * gs) for s in sl_a)
    sl_b_hi = tuple(slice(s.start * gs, s.stop * gs) for s in sl_b)

    pa_ov = phi_a[0][sl_a_hi].float()
    pb_ov = phi_b[0][sl_b_hi].float()
    # Fit exact (s in {+1, -1}, c) gauge alignment between real tile B and real tile A on their overlap
    best_s, best_c, best_l1 = 1.0, 0.0, 1e9
    for s_cand in (1.0, -1.0):
        d_raw = pa_ov - s_cand * pb_ov
        c_cand = float(torch.median(d_raw).item())
        l1 = float((d_raw - c_cand).abs().mean().item())
        if l1 < best_l1:
            best_s, best_c, best_l1 = s_cand, c_cand, l1

    # Choose seam axis (largest shift axis) and seam cut inside sl_a so seed stays on tile A's side
    ax_seam = int(np.argmax(np.abs(dc)))
    lo_ax, hi_ax = sl_a[ax_seam].start, sl_a[ax_seam].stop
    seed_cell = float(seed_world_local[ax_seam]) / 16.0
    b_on_high = (dc[ax_seam] > 0)
    if b_on_high:
        cut_lo = max(lo_ax + 1, int(math.ceil(seed_cell + 1.5)))
        cut_hi = hi_ax - 2
    else:
        cut_lo = lo_ax + 2
        cut_hi = min(hi_ax - 1, int(math.floor(seed_cell - 1.5)))
    if cut_lo > cut_hi:
        placed = False
        for ax_try in (0, 1, 2):
            l_a, h_a = sl_a[ax_try].start, sl_a[ax_try].stop
            sc_a = float(seed_world_local[ax_try]) / 16.0
            if int(math.ceil(sc_a + 2.0)) <= h_a - 2:
                ax_seam, b_on_high = ax_try, True
                cut_lo, cut_hi = max(l_a + 1, int(math.ceil(sc_a + 2.0))), h_a - 2
                placed = True
                break
            if l_a + 2 <= int(math.floor(sc_a - 2.0)):
                ax_seam, b_on_high = ax_try, False
                cut_lo, cut_hi = l_a + 2, min(h_a - 1, int(math.floor(sc_a - 2.0)))
                placed = True
                break
        if not placed:
            return phi_a, grad_a, cfeat_a, q_a, False

    cut = int(rng.integers(cut_lo, cut_hi + 1)) if cut_hi > cut_lo else cut_lo

    sl_a_l = list(sl_a)
    sl_b_l = list(sl_b)
    if b_on_high:
        shift_b = cut - sl_a[ax_seam].start
        sl_a_l[ax_seam] = slice(cut, sl_a[ax_seam].stop)
        sl_b_l[ax_seam] = slice(sl_b[ax_seam].start + shift_b, sl_b[ax_seam].stop)
    else:
        keep_n = cut - sl_a[ax_seam].start
        sl_a_l[ax_seam] = slice(sl_a[ax_seam].start, cut)
        sl_b_l[ax_seam] = slice(sl_b[ax_seam].start, sl_b[ax_seam].start + keep_n)
    ta, tb = tuple(sl_a_l), tuple(sl_b_l)
    ta_hi = tuple(slice(s.start * gs, s.stop * gs) for s in ta)
    tb_hi = tuple(slice(s.start * gs, s.stop * gs) for s in tb)

    use_s, use_c = best_s, best_c
    if allow_unaligned and rng.random() < 0.30:
        if rng.random() < 0.40:
            use_s = -use_s
        use_c = use_c + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 2.5))

    p_out = phi_a.clone()
    g_out = grad_a.clone()
    cf_out = cfeat_a.clone()
    p_out[(slice(None),) + ta_hi] = (use_s * phi_b[(slice(None),) + tb_hi].float() + use_c).to(phi_a.dtype)
    g_out[(slice(None),) + ta_hi] = (use_s * grad_b[(slice(None),) + tb_hi].float()).to(grad_a.dtype)
    cf_out[(slice(None),) + ta] = cfeat_b[(slice(None),) + tb].to(cfeat_a.dtype)
    q_out = q_a
    if q_a is not None and q_b is not None:
        qs = int(q_a.shape[-1]) // 24
        ta_q = tuple(slice(s.start * qs, s.stop * qs) for s in ta)
        tb_q = tuple(slice(s.start * qs, s.stop * qs) for s in tb)
        q_out = q_a.clone()
        q_out[(slice(None),) + ta_q] = q_b[(slice(None),) + tb_q].to(q_a.dtype)
    return p_out, g_out, cf_out, q_out, True


def _find_real_hfiber_on_raw_sheet(
    fibers: list[np.ndarray],  # list of [M, 3] cube-local ZYX polylines (unflipped)
    pts_a: np.ndarray,         # [H, W, 3] already flipped by flip_axes
    nrm_a: np.ndarray,         # [H, W, 3] already flipped by flip_axes
    ok3_full: np.ndarray,      # [H, W] bool interior valid vertices
    flip_axes: tuple[bool, bool, bool],
    rng: np.random.Generator,
    *,
    prefer_center: bool = False,
) -> tuple[np.ndarray, np.ndarray, int, int, np.ndarray] | None:
    """Find ONE real atlas30k horizontal fiber lying on sheet `pts_a` and return its exact
    re-centered interior anchor `(r_mid, c_mid)` so `gt_pts[20, 20]` is centered ON the fiber!"""
    if not fibers or not ok3_full.any():
        return None
    v_rs, v_cs = np.nonzero(ok3_full)
    sheet_pts = pts_a[v_rs, v_cs]
    sheet_nrm = nrm_a[v_rs, v_cs]
    bmin = sheet_pts.min(axis=0) - 8.0
    bmax = sheet_pts.max(axis=0) + 8.0

    order = np.arange(len(fibers)) if prefer_center else rng.permutation(len(fibers))
    best_res = None
    best_dist = 1e9
    for fi in order[:64]:
        f = fibers[int(fi)].astype(np.float32).copy()
        for ax, fl in enumerate(flip_axes):
            if fl:
                f[:, ax] = CUBE_SIDE_VX - f[:, ax]
        if not ((f.max(axis=0) >= bmin).all() and (f.min(axis=0) <= bmax).all()):
            continue
        d2 = ((f[:, None, :] - sheet_pts[None, :, :]) ** 2).sum(axis=-1)
        nn = d2.argmin(axis=1)
        d_euc = np.sqrt(d2[np.arange(len(f)), nn])
        diff = f - sheet_pts[nn]
        d_norm = np.abs((diff * sheet_nrm[nn]).sum(axis=-1))
        on_sheet = (d_euc <= 10.0) & (d_norm <= 3.5)
        if int(on_sheet.sum()) < 6:
            continue
        f_ok = f[on_sheet]
        if float(np.linalg.norm(f_ok[-1] - f_ok[0])) < 24.0:
            continue
        mid_idx = len(f_ok) // 2
        f_mid = f_ok[mid_idx]
        if not ((f_mid >= 24.0).all() and (f_mid <= CUBE_SIDE_VX - 24.0).all()):
            continue
        nn_mid = int(nn[on_sheet][mid_idx])
        r_mid, c_mid = int(v_rs[nn_mid]), int(v_cs[nn_mid])

        f_pack = f_ok
        if len(f_pack) > MAX_FIBER_PTS:
            idx_s = np.linspace(0, len(f_pack) - 1, MAX_FIBER_PTS).round().astype(np.int64)
            f_pack = f_pack[idx_s]
        f_pad = np.zeros((MAX_FIBER_PTS, 3), dtype=np.float32)
        f_val = np.zeros((MAX_FIBER_PTS,), dtype=np.bool_)
        f_pad[: len(f_pack)] = f_pack
        f_val[: len(f_pack)] = True
        if not prefer_center:
            return f_pad, f_val, r_mid, c_mid, f_mid.copy()
        d_cen = float(np.linalg.norm(f_mid - 192.0))
        if d_cen < best_dist:
            best_dist = d_cen
            best_res = (f_pad, f_val, r_mid, c_mid, f_mid.copy())
    return best_res


def _project_fiber_onto_grid(
    f_pad: np.ndarray,      # [MAX_FIBER_PTS, 3]
    f_val: np.ndarray,      # [MAX_FIBER_PTS] bool
    gt0_pts: np.ndarray,    # [41, 41, 3]
    gt0_val: np.ndarray,    # [41, 41] bool
) -> tuple[np.ndarray, np.ndarray]:
    """Project valid real fiber polyline points onto their nearest cells of the 41x41 center grid."""
    hit_pts = gt0_pts.copy()
    hit_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.bool_)
    if not f_val.any() or not gt0_val.any():
        return hit_pts, hit_mask
    v_rs, v_cs = np.nonzero(gt0_val)
    sheet_pts = gt0_pts[v_rs, v_cs]
    f_ok = f_pad[f_val]
    d2 = ((f_ok[:, None, :] - sheet_pts[None, :, :]) ** 2).sum(axis=-1)
    nn = d2.argmin(axis=1)
    d_euc = np.sqrt(d2[np.arange(len(f_ok)), nn])
    for pi in range(len(f_ok)):
        if d_euc[pi] <= 10.0:
            rr, cc = int(v_rs[nn[pi]]), int(v_cs[nn[pi]])
            hit_pts[rr, cc] = f_ok[pi]
            hit_mask[rr, cc] = True
    return hit_pts, hit_mask


def _match_real_hfiber_on_sheet(
    fibers: list[np.ndarray],  # list of [M, 3] fp16/fp32 cube-local ZYX polylines
    gt0_pts: np.ndarray,       # [41, 41, 3]
    gt0_nrm: np.ndarray,       # [41, 41, 3]
    gt0_val: np.ndarray,       # [41, 41] bool
    flip_axes: tuple[bool, bool, bool],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Select ONE real atlas30k horizontal fiber lying strictly on the center GT sheet `k = 0`.

    NEVER synthesizes fake fibers — returns None if no real atlas30k H-fiber matches this sheet.
    Returns `(fiber_pts [32, 3], fiber_valid [32], hit_grid_pts [41, 41, 3], hit_grid_mask [41, 41])`.
    """
    if not fibers or not gt0_val.any():
        return None

    v_rs, v_cs = np.nonzero(gt0_val)
    sheet_pts = gt0_pts[v_rs, v_cs]  # [N, 3]
    sheet_nrm = gt0_nrm[v_rs, v_cs]  # [N, 3]
    # Fast bbox prefilter
    bmin = sheet_pts.min(axis=0) - 8.0
    bmax = sheet_pts.max(axis=0) + 8.0

    # Shuffle fiber order so we sample uniformly among all matching real H-fibers on this sheet
    order = rng.permutation(len(fibers))
    for fi in order[:64]:
        f = fibers[int(fi)].astype(np.float32).copy()
        for ax, fl in enumerate(flip_axes):
            if fl:
                f[:, ax] = CUBE_SIDE_VX - f[:, ax]
        # Quick bbox check
        if not ((f.max(axis=0) >= bmin).all() and (f.min(axis=0) <= bmax).all()):
            continue
        # Nearest GT sheet vertex for each fiber point
        d2 = ((f[:, None, :] - sheet_pts[None, :, :]) ** 2).sum(axis=-1)  # [M, N]
        nn = d2.argmin(axis=1)
        d_euc = np.sqrt(d2[np.arange(len(f)), nn])
        diff = f - sheet_pts[nn]
        d_norm = np.abs((diff * sheet_nrm[nn]).sum(axis=-1))
        on_sheet = (d_euc <= 10.0) & (d_norm <= 3.5)
        if int(on_sheet.sum()) < 6:
            continue
        f_ok = f[on_sheet]
        span = float(np.linalg.norm(f_ok[-1] - f_ok[0]))
        if span < 24.0:
            continue

        # Pack into fixed [MAX_FIBER_PTS, 3] + bool mask
        if len(f_ok) > MAX_FIBER_PTS:
            idx = np.linspace(0, len(f_ok) - 1, MAX_FIBER_PTS).round().astype(np.int64)
            f_ok = f_ok[idx]
        f_pad = np.zeros((MAX_FIBER_PTS, 3), dtype=np.float32)
        f_val = np.zeros((MAX_FIBER_PTS,), dtype=np.bool_)
        f_pad[: len(f_ok)] = f_ok
        f_val[: len(f_ok)] = True

        # Project real fiber points onto the nearest (r, c) cells of the 41x41 center grid
        hit_pts = gt0_pts.copy()
        hit_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.bool_)
        nn_ok = nn[on_sheet]
        for pi, n_idx in enumerate(nn_ok):
            rr, cc = int(v_rs[n_idx]), int(v_cs[n_idx])
            hit_pts[rr, cc] = f[on_sheet][pi]
            hit_mask[rr, cc] = True
        return f_pad, f_val, hit_pts, hit_mask
    return None


class PromptedMeshCoarse3Dataset(Dataset):
    """Samples 3-sheet stacks `(k=-1, k=0, k=+1)` on coarse-only 384^3 cubes with continuation prompts."""

    def __init__(
        self,
        cache_dir: Path,
        split: str = "train",
        *,
        augment: bool = True,
        defer_gpu_aug: bool = False,
        val_prompt_mode: str = "single",
        seed_jitter_vx: float = 1.2,
        samples_per_val_cube: int = 2,
    ):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.split_dir = self.cache_dir / split
        self.augment = augment
        self.defer_gpu_aug = bool(defer_gpu_aug and augment)
        self.val_prompt_mode = val_prompt_mode
        self.seed_jitter_vx = seed_jitter_vx if augment else 0.0

        sc3 = self.cache_dir / f"mesh_sidecar_3sheet_{split}.pt"
        self.sidecar_path = sc3 if sc3.is_file() else (self.cache_dir / f"mesh_sidecar_{split}.pt")
        if not self.sidecar_path.is_file():
            raise FileNotFoundError(f"Missing sidecar {self.sidecar_path}")
        sidecar: dict[str, list[dict]] = torch.load(self.sidecar_path, map_location="cpu", weights_only=False)
        hf_p = self.cache_dir / f"hfiber_sidecar_{split}.pt"
        self.hfiber_path = hf_p if hf_p.is_file() else None
        pf_p = self.cache_dir / "atlas30k_patch_hfibers.pkl"
        self.patch_hfiber_path = pf_p if pf_p.is_file() else None
        self.cube_files = sorted(
            f for f in sidecar.keys()
            if (self.split_dir / f).is_file() and any(m.get("is_large", True) for m in sidecar[f])
        )
        if not self.cube_files:
            raise RuntimeError(f"No valid coarse cubes with large GT meshes found in {self.split_dir}")

        self.val_items: list[tuple[int, int, int]] = []
        if split != "train":
            for ci, fname in enumerate(self.cube_files):
                lg_idxs = [i for i, m in enumerate(sidecar[fname]) if m.get("is_large", True)]
                for si in lg_idxs[:samples_per_val_cube]:
                    self.val_items.append((ci, si, ci * 31 + si * 7))
        self._sidecar: dict[str, list[dict]] | None = None
        self._hfibers: dict[str, list[np.ndarray]] | None = None
        self._patch_hfibers: dict[str, list[np.ndarray]] | None = None

        # Pre-index REAL overlapping 384³ coarse cubes from the same scroll (for cross-coarse-tile seam training & val!)
        self.cube_origins: dict[str, np.ndarray] = {}
        self.overlap_neighbors: dict[str, list[str]] = {}
        man_p = self.cache_dir / "manifest.json"
        if man_p.is_file():
            man = json.loads(man_p.read_text())
            by_scr: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
            valid_set = set(self.cube_files)
            for idx_m, it_m in enumerate(man.get(split, [])):
                fn = f"cube_{idx_m:05d}.pt"
                if fn not in valid_set:
                    continue
                ori = np.asarray(it_m["origin_zyx"], dtype=np.int64)
                self.cube_origins[fn] = ori
                by_scr[str(it_m["scroll"])].append((fn, ori))
            for scr_lst in by_scr.values():
                for i_a, (fn_a, o_a) in enumerate(scr_lst):
                    nbs: list[str] = []
                    for i_b, (fn_b, o_b) in enumerate(scr_lst):
                        if i_a == i_b:
                            continue
                        d = np.abs(o_a - o_b)
                        if (d < 320).all() and (d.max() >= 48) and ((o_b - o_a) % 16 == 0).all():
                            nbs.append(fn_b)
                    if nbs:
                        self.overlap_neighbors[fn_a] = nbs

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_sidecar"] = None
        st["_hfibers"] = None
        st["_patch_hfibers"] = None
        return st

    @property
    def sidecar(self) -> dict[str, list[dict]]:
        if self._sidecar is None:
            self._sidecar = torch.load(self.sidecar_path, map_location="cpu", weights_only=False)
        return self._sidecar

    @property
    def hfibers(self) -> dict[str, list[np.ndarray]]:
        if self._hfibers is None:
            if self.hfiber_path is not None and self.hfiber_path.is_file():
                self._hfibers = torch.load(self.hfiber_path, map_location="cpu", weights_only=False)
            else:
                self._hfibers = {}
        return self._hfibers

    @property
    def patch_hfibers(self) -> dict[str, list[np.ndarray]]:
        if self._patch_hfibers is None:
            if self.patch_hfiber_path is not None and self.patch_hfiber_path.is_file():
                self._patch_hfibers = pickle.loads(self.patch_hfiber_path.read_bytes())
            else:
                self._patch_hfibers = {}
        return self._patch_hfibers

    def __len__(self) -> int:
        return len(self.cube_files) if self.split == "train" else len(self.val_items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.split == "train":
            rng = np.random.default_rng()
            ci = index % len(self.cube_files)
            fname = self.cube_files[ci]
            meshes = self.sidecar[fname]
        else:
            ci, fixed_si, val_seed = self.val_items[index]
            rng = np.random.default_rng(val_seed)
            fname = self.cube_files[ci]
            meshes = self.sidecar[fname]

        cube = torch.load(self.split_dir / fname, map_location="cpu", weights_only=False)
        ct_192 = cube["ct_192"]
        fg_48 = cube["fg_48"]
        phi_24 = cube["phi_24"]
        grad_24 = cube["grad_24"]
        cfeat_24 = cube["cfeat_24"]
        q_48 = cube.get("q_48")
        if q_48 is None:
            q_48 = torch.zeros((5, 48, 48, 48), dtype=torch.float16)
        meta = dict(cube.get("meta", {}))

        flip_axes = (
            (bool(rng.random() < 0.5), bool(rng.random() < 0.5), bool(rng.random() < 0.5))
            if self.augment
            else (False, False, False)
        )

        lg_indices = [i for i, m in enumerate(meshes) if m.get("is_large", True)]
        if not lg_indices:
            return self.__getitem__((index + 1) % len(self))

        chosen = None
        for attempt in range(12):
            if self.split == "train":
                w = np.array([math.sqrt(max(1, meshes[i]["n_in_cube"])) for i in lg_indices], dtype=np.float64)
                si = int(rng.choice(lg_indices, p=w / w.sum()))
            else:
                si = lg_indices[(lg_indices.index(fixed_si) + attempt) % len(lg_indices)] if fixed_si in lg_indices else lg_indices[attempt % len(lg_indices)]

            m = meshes[si]
            pts = m["pts_zyx"].numpy().astype(np.float32)
            nrm = m["nrm_zyx"].numpy().astype(np.float32)
            val = m["valid"].numpy().astype(np.bool_)

            if self.defer_gpu_aug:
                _, _, phi_a, grad_a, _, pts_a, nrm_a = _apply_flip_3d_coarse(
                    None, None, phi_24, grad_24, None, pts, nrm, flip_axes
                )
                ct_a, fg_a, cf_a, q_a = ct_192, fg_48, cfeat_24, q_48
            else:
                ct_a, fg_a, phi_a, grad_a, cf_a, pts_a, nrm_a = _apply_flip_3d_coarse(
                    ct_192, fg_48, phi_24, grad_24, cfeat_24, pts, nrm, flip_axes
                )
                q_a = apply_flip_3d_q(q_48, flip_axes)

            H, W = val.shape
            if H < 4 or W < 4:
                continue
            ok3_full = np.zeros((H, W), dtype=np.bool_)
            ok3_full[1:-1, 1:-1] = (
                val[1:-1, 1:-1]
                & val[:-2, :-2] & val[:-2, 1:-1] & val[:-2, 2:]
                & val[1:-1, :-2] & val[1:-1, 2:]
                & val[2:, :-2] & val[2:, 1:-1] & val[2:, 2:]
            )
            in_core = ((pts_a >= 28.0) & (pts_a <= CUBE_SIDE_VX - 28.0)).all(axis=-1)
            cand_rs, cand_cs = np.nonzero(ok3_full & in_core)
            if len(cand_rs) == 0:
                cand_rs, cand_cs = np.nonzero(ok3_full)
                if len(cand_rs) == 0:
                    continue

            # Gather REAL atlas30k horizontal fibers for this patch_id + cube BEFORE picking (r0, c0)
            # so fiber-only prompts & val H-fiber evaluation are EXACTLY centered on the real fiber midpoint!
            cand_fibs: list[np.ndarray] = []
            pid_cur = m.get("patch_id", "")
            ori_zyx = np.asarray(meta.get("origin_zyx", [0, 0, 0]), dtype=np.float32)
            if pid_cur in self.patch_hfibers:
                for pf_w in self.patch_hfibers[pid_cur]:
                    pl = pf_w.astype(np.float32) - ori_zyx[None, :]
                    in_c = ((pl >= 2.0) & (pl <= CUBE_SIDE_VX - 2.0)).all(axis=-1)
                    if int(in_c.sum()) >= 6:
                        cand_fibs.append(pl[in_c])
            if fname in self.hfibers:
                cand_fibs.extend(self.hfibers[fname])

            fiber_only_match = None
            val_fiber_match = None
            use_fiber_draw = float(rng.random()) if (self.split == "train" and cand_fibs) else 1.0
            if self.split == "train":
                if use_fiber_draw < 0.25 and cand_fibs:
                    fiber_only_match = _find_real_hfiber_on_raw_sheet(
                        cand_fibs, pts_a, nrm_a, ok3_full, flip_axes, rng, prefer_center=False
                    )
                if fiber_only_match is not None:
                    r0, c0 = fiber_only_match[2], fiber_only_match[3]
                else:
                    pick = int(rng.integers(0, len(cand_rs)))
                    r0, c0 = int(cand_rs[pick]), int(cand_cs[pick])
            else:
                if cand_fibs:
                    val_fiber_match = _find_real_hfiber_on_raw_sheet(
                        cand_fibs, pts_a, nrm_a, ok3_full, flip_axes, rng, prefer_center=True
                    )
                if val_fiber_match is not None:
                    r0, c0 = val_fiber_match[2], val_fiber_match[3]
                else:
                    d2 = ((pts_a[cand_rs, cand_cs] - 192.0) ** 2).sum(axis=-1)
                    pick = int(np.argmin(d2))
                    r0, c0 = int(cand_rs[pick]), int(cand_cs[pick])

            p0_exact = pts_a[r0, c0].copy()
            n0_gt = nrm_a[r0, c0].copy()
            # Unflipped seed coord for real cross-coarse-tile seam placement
            p0_unflipped = p0_exact.copy()
            for ax_f, fl_f in enumerate(flip_axes):
                if fl_f:
                    p0_unflipped[ax_f] = CUBE_SIDE_VX - p0_unflipped[ax_f]

            # Real cross-coarse-tile seam compositing (35% of train samples with a real overlapping neighbor!)
            # First keep clean phi_clean for exact +-1 GT sheet discovery, then composite tile B across a seam!
            phi_clean = phi_a.clone()
            grad_clean = grad_a.clone()
            used_seam = False
            nbs = self.overlap_neighbors.get(fname, [])
            if self.split == "train" and self.augment and nbs and rng.random() < 0.35:
                nb_fn = nbs[int(rng.integers(0, len(nbs)))]
                nb_cube = torch.load(self.split_dir / nb_fn, map_location="cpu", weights_only=False)
                p_s, g_s, cf_s, q_s, used_seam = _composite_real_coarse_seam(
                    phi_24, grad_24, cfeat_24, self.cube_origins[fname],
                    nb_cube["phi_24"], nb_cube["grad_24"], nb_cube["cfeat_24"], self.cube_origins[nb_fn],
                    p0_unflipped, rng, allow_unaligned=True, q_a=q_48, q_b=nb_cube.get("q_48"),
                )
                if used_seam:
                    if self.defer_gpu_aug:
                        _, _, phi_a, grad_a, _, _, _ = _apply_flip_3d_coarse(
                            None, None, p_s, g_s, None, pts, nrm, flip_axes
                        )
                        cf_a = cf_s
                        if q_s is not None:
                            q_a = q_s
                    else:
                        _, _, phi_a, grad_a, cf_a, _, _ = _apply_flip_3d_coarse(
                            ct_192, fg_48, p_s, g_s, cf_s, pts, nrm, flip_axes
                        )
                        if q_s is not None:
                            q_a = apply_flip_3d_q(q_s, flip_axes)

            if self.augment:
                if self.defer_gpu_aug:
                    _, phi_a, grad_a, _ = _augment_coarse_fields(None, phi_a, grad_a, None, rng)
                else:
                    ct_a, phi_a, grad_a, cf_a = _augment_coarse_fields(ct_a, phi_a, grad_a, cf_a, rng)
                    # Mild Q dropout (8%) so model stays robust to weak-Q regions
                    if rng.random() < 0.08:
                        q_a = q_a * 0.0
                # Keep sign of phi_clean/grad_clean synced with global Z2 flip applied to phi_a at seed!
                mid_g = grad_a.shape[-1] // 2
                if float((grad_a[:, mid_g, mid_g, mid_g].float() * grad_clean[:, mid_g, mid_g, mid_g].float()).sum()) < 0.0:
                    phi_clean = -phi_clean
                    grad_clean = -grad_clean

            # n0 is ALWAYS oriented along +grad_a at seed so +n0 -> +1 wrap, -n0 -> -1 wrap!
            n0 = normal_from_coarse_grad(grad_a, p0_exact, fallback_nrm=n0_gt)
            e_u, e_v, n0 = canonical_frame_from_normal(n0)
            res0 = resample_gt_sheet_canonical(pts_a, nrm_a, val, r0, c0, e_u, e_v, n0)
            if res0 is None:
                continue
            gt0_pts, gt0_nrm, gt0_val = res0

            # Discover directly adjacent -1 (slot 0) and +1 (slot 2) GT wraps using clean un-seamed phi!
            phi0_clean = float(_sample_phi_24(phi_clean, p0_exact))
            gt_pts_3 = np.zeros((3, GRID_SIZE, GRID_SIZE, 3), dtype=np.float32)
            gt_nrm_3 = np.zeros((3, GRID_SIZE, GRID_SIZE, 3), dtype=np.float32)
            gt_val_3 = np.zeros((3, GRID_SIZE, GRID_SIZE), dtype=np.bool_)
            gt_has_3 = np.array([False, True, False], dtype=np.bool_)

            gt_pts_3[1] = gt0_pts
            gt_nrm_3[1] = gt0_nrm
            gt_val_3[1] = gt0_val

            for slot, direction in ((0, -1), (2, +1)):
                adj = _find_adjacent_gt_sheet(meshes, si, p0_exact, n0, phi_clean, phi0_clean, flip_axes, direction)
                if adj is not None:
                    _, rj, cj, pts_j, nrm_j, val_j = adj
                    res_k = resample_gt_sheet_canonical(pts_j, nrm_j, val_j, rj, cj, e_u, e_v, n0)
                    if res_k is not None:
                        gt_pts_3[slot], gt_nrm_3[slot], gt_val_3[slot] = res_k
                        gt_has_3[slot] = True
                if not gt_has_3[slot]:
                    # Safe finite placeholder shifted by +-12 vx (masked out of vertex loss via gt_val_3=False!)
                    gt_pts_3[slot] = gt0_pts + float(direction * 12.0) * gt0_nrm
                    gt_nrm_3[slot] = gt0_nrm

            seed_zyx = p0_exact.copy()
            if self.seed_jitter_vx > 0.0:
                # Realistic sloppy-click jitter: +-2.0 vx normal (strictly < half a wrap) + +-3.0 vx tangential
                dn_j = float(np.clip(rng.normal(0.0, 1.0), -2.2, 2.2))
                du_j = float(np.clip(rng.normal(0.0, 1.5), -3.0, 3.0))
                dv_j = float(np.clip(rng.normal(0.0, 1.5), -3.0, 3.0))
                seed_zyx = np.clip(seed_zyx + dn_j * n0 + du_j * e_u + dv_j * e_v, 4.0, CUBE_SIDE_VX - 4.0).astype(np.float32)

            prompt_mode = "random" if self.split == "train" else self.val_prompt_mode
            prev_pts_0, prev_mask_0, mode_id = build_continuation_prompt(
                gt0_pts, gt0_nrm, gt0_val, rng, mode=prompt_mode, add_noise=(self.split == "train")
            )
            if mode_id == 0:
                prev_pts_0[GRID_HALF, GRID_HALF] = seed_zyx

            prev_pts_3 = gt_pts_3.copy()
            prev_mask_3 = np.zeros((3, GRID_SIZE, GRID_SIZE), dtype=np.bool_)
            prev_pts_3[1] = prev_pts_0
            prev_mask_3[1] = prev_mask_0
            if mode_id > 0 and self.split == "train" and rng.random() < 0.55:
                for slot in (0, 2):
                    if gt_has_3[slot]:
                        m_s = prev_mask_0 & gt_val_3[slot]
                        if int(m_s.sum()) >= 20:
                            p_s, _, _ = build_continuation_prompt(
                                gt_pts_3[slot], gt_nrm_3[slot], gt_val_3[slot], rng, mode="strip", add_noise=True
                            )
                            prev_pts_3[slot] = p_s
                            prev_mask_3[slot] = m_s

            # Real atlas30k horizontal-fiber prompt ONLY (NEVER synthesized!)
            fiber_pts = np.zeros((MAX_FIBER_PTS, 3), dtype=np.float32)
            fiber_valid = np.zeros((MAX_FIBER_PTS,), dtype=np.bool_)
            val_fiber_pts = np.zeros((MAX_FIBER_PTS, 3), dtype=np.float32)
            val_fiber_valid = np.zeros((MAX_FIBER_PTS,), dtype=np.bool_)
            val_fiber_hit_pts = gt0_pts.copy()
            val_fiber_hit_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.bool_)

            if self.split == "train":
                if fiber_only_match is not None:
                    fiber_pts, fiber_valid, _, _, f_mid = fiber_only_match
                    f_hit_pts, f_hit_mask = _project_fiber_onto_grid(fiber_pts, fiber_valid, gt0_pts, gt0_val)
                    # Pick the real fiber point nearest to gt0_pts[20, 20] as the origin so grid (20, 20) aligns tightly
                    f_ok_t = fiber_pts[fiber_valid]
                    seed_zyx = f_ok_t[int(np.argmin(((f_ok_t - gt0_pts[GRID_HALF, GRID_HALF]) ** 2).sum(axis=-1)))].copy()
                    prev_pts_3 = gt_pts_3.copy()
                    prev_mask_3 = np.zeros((3, GRID_SIZE, GRID_SIZE), dtype=np.bool_)
                    prev_pts_3[1] = f_hit_pts
                    prev_mask_3[1] = f_hit_mask
                    prev_mask_3[1, GRID_HALF, GRID_HALF] = True
                    prev_pts_3[1, GRID_HALF, GRID_HALF] = seed_zyx
                    mode_id = 4
                elif 0.25 <= use_fiber_draw < 0.40 and cand_fibs:
                    matched = _match_real_hfiber_on_sheet(cand_fibs, gt0_pts, gt0_nrm, gt0_val, flip_axes, rng)
                    if matched is not None:
                        fiber_pts, fiber_valid, f_hit_pts, f_hit_mask = matched
                        prev_pts_3[1] = np.where(f_hit_mask[..., None], f_hit_pts, prev_pts_3[1])
                        prev_mask_3[1] |= f_hit_mask
            elif val_fiber_match is not None:
                val_fiber_pts, val_fiber_valid, _, _, _ = val_fiber_match
                val_fiber_hit_pts, val_fiber_hit_mask = _project_fiber_onto_grid(
                    val_fiber_pts, val_fiber_valid, gt0_pts, gt0_val
                )

            frame_uvn = np.stack([e_u, e_v, n0], axis=0).astype(np.float32)
            meta["patch_id"] = pid_cur or "?"
            meta["cube_file"] = fname
            meta["used_seam"] = bool(used_seam)
            chosen = {
                "ct_192": ct_a,
                "fg_48": fg_a,
                "phi_24": phi_a,
                "grad_24": grad_a,
                "cfeat_24": cf_a,
                "q_48": q_a,
                "seed_zyx": torch.from_numpy(seed_zyx),
                "frame_uvn": torch.from_numpy(frame_uvn),
                "gt_pts": torch.from_numpy(gt_pts_3),         # [3, 41, 41, 3]
                "gt_nrm": torch.from_numpy(gt_nrm_3),         # [3, 41, 41, 3]
                "gt_valid": torch.from_numpy(gt_val_3),       # [3, 41, 41] bool
                "gt_has_sheet": torch.from_numpy(gt_has_3),   # [3] bool
                "prev_pts": torch.from_numpy(prev_pts_3),     # [3, 41, 41, 3]
                "prev_mask": torch.from_numpy(prev_mask_3),   # [3, 41, 41] bool
                "fiber_pts": torch.from_numpy(fiber_pts),     # [32, 3]
                "fiber_valid": torch.from_numpy(fiber_valid), # [32] bool
                "val_fiber_pts": torch.from_numpy(val_fiber_pts),
                "val_fiber_valid": torch.from_numpy(val_fiber_valid),
                "val_fiber_hit_pts": torch.from_numpy(val_fiber_hit_pts),
                "val_fiber_hit_mask": torch.from_numpy(val_fiber_hit_mask),
                "mode_id": mode_id,
                "meta": meta,
            }
            if self.defer_gpu_aug:
                chosen["aug_flip_axes"] = torch.tensor(flip_axes, dtype=torch.bool)
                chosen["aug_seed"] = torch.tensor(int(rng.integers(0, (1 << 63) - 1)), dtype=torch.int64)
            if self.split != "train":
                # Build real cross-coarse-tile seam val fields on val cubes with a real overlapping neighbor!
                val_has_seam = False
                vs_phi, vs_grad, vs_cf, vs_q = phi_a, grad_a, cf_a, q_a
                if nbs:
                    nb_fn = nbs[0]
                    nb_cube = torch.load(self.split_dir / nb_fn, map_location="cpu", weights_only=False)
                    vs_phi, vs_grad, vs_cf, vs_q_out, val_has_seam = _composite_real_coarse_seam(
                        phi_a, grad_a, cf_a, self.cube_origins[fname],
                        nb_cube["phi_24"], nb_cube["grad_24"], nb_cube["cfeat_24"], self.cube_origins[nb_fn],
                        p0_exact, np.random.default_rng(val_seed + 101), allow_unaligned=False,
                        q_a=q_a, q_b=nb_cube.get("q_48"),
                    )
                    if vs_q_out is not None:
                        vs_q = vs_q_out
                chosen["val_has_seam"] = torch.tensor(val_has_seam, dtype=torch.bool)
                chosen["val_seam_phi_24"] = vs_phi
                chosen["val_seam_grad_24"] = vs_grad
                chosen["val_seam_cfeat_24"] = vs_cf
                chosen["val_seam_q_48"] = vs_q
            break

        if chosen is None:
            return self.__getitem__((index + 1) % len(self))
        return chosen
