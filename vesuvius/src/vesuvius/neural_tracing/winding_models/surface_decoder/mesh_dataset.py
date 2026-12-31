"""Dataset & canonical tangent-frame geodesic mesh resampling for Point-Prompted Mesh Decoding.

Reuses the precomputed frozen winding-model feature cache (`preds_96`, `y24_48`, `y96_48`)
paired with `mesh_sidecar_<split>.pt` (exact 8-vx `atlas30k` `tifxyz` quad meshes).

On every __getitem__:
  1. Loads one 384³ frozen-feature cube + its GT 8-vx sheet meshes.
  2. Applies exact 3D axis-flip equivariant augmentations (Z/Y/X) + global phase gauge shift
     + synthetic localized phase-defect / feature-dropout augmentations (train only).
  3. Samples a seed point `p0` on a GT sheet (with small train jitter so inference clicks
     don't require sub-voxel precision).
  4. Computes the deterministic canonical tangent frame `(e_u, e_v, n_0)` at `p0` directly
     from the frozen winding model's `∇φ` / `Q` (so train and inference frames match identically).
  5. Resamples the GT `tifxyz` sheet geodesically along its intrinsic `(r, c)` grid into a
     canonical `41 × 41` isotropic `8 vx` quad mesh (`320 × 320 vx²`) anchored at `p0`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


GRID_SIZE = 41
GRID_HALF = GRID_SIZE // 2  # 20
GRID_STEP_VX = 8.0
CUBE_SIDE_VX = 384.0


def sample_preds_at_point(preds_96: torch.Tensor, p_zyx: torch.Tensor) -> torch.Tensor:
    """Trilinearly sample `preds_96` (`[13, 96, 96, 96]`) at cube-local `p_zyx` (`[3]`)."""
    xyz_norm = (2.0 * p_zyx[[2, 1, 0]].float() / CUBE_SIDE_VX) - 1.0
    grid = xyz_norm.view(1, 1, 1, 1, 3)
    out = F.grid_sample(
        preds_96[None].float(), grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    return out.view(-1)  # [13]


def canonical_frame_from_normal(n0_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic right-handed orthonormal frame `(e_u, e_v, n0)` in ZYX coordinates.

    `e_v` aligns with the scroll Z-axis `[1, 0, 0]` projected onto the tangent plane;
    `e_u = e_v × n0` runs circumferentially along the wrap.
    """
    n0 = np.asarray(n0_zyx, dtype=np.float64)
    n_norm = float(np.linalg.norm(n0))
    if n_norm < 1e-6:
        n0 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        n0 = n0 / n_norm

    up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(up, n0))) > 0.90:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_v = up - float(np.dot(up, n0)) * n0
    e_v = e_v / max(float(np.linalg.norm(e_v)), 1e-8)
    e_u = np.cross(e_v, n0)
    e_u = e_u / max(float(np.linalg.norm(e_u)), 1e-8)
    return e_u.astype(np.float32), e_v.astype(np.float32), n0.astype(np.float32)


def normal_from_frozen_preds(preds_96: torch.Tensor, p_zyx: np.ndarray, fallback_nrm: np.ndarray | None = None) -> np.ndarray:
    """Extract unit normal `n0` (ZYX) at `p_zyx` from frozen `preds_96` (`s∇φ`, fallback to `Q` / `fallback_nrm`)."""
    v = sample_preds_at_point(preds_96, torch.from_numpy(p_zyx.astype(np.float32))).numpy()
    g = v[3:6].astype(np.float64)
    gn = float(np.linalg.norm(g))
    if gn > 1e-3:
        return (g / gn).astype(np.float32)
    # Fallback to principal eigenvector of traceless symmetric Q[5]
    q0, q1, q2, q3, q4 = [float(x) for x in v[7:12]]
    qzz, qyy = q0, q1
    qxx = -(q0 + q1)
    Q = np.array([[qzz, q2, q3], [q2, qyy, q4], [q3, q4, qxx]], dtype=np.float64)
    evals, evecs = np.linalg.eigh(Q)
    n_q = evecs[:, -1]
    if fallback_nrm is not None and float(np.dot(n_q, fallback_nrm)) < 0.0:
        n_q = -n_q
    if float(np.linalg.norm(n_q)) > 1e-5:
        return (n_q / np.linalg.norm(n_q)).astype(np.float32)
    if fallback_nrm is not None and float(np.linalg.norm(fallback_nrm)) > 1e-5:
        return (fallback_nrm / np.linalg.norm(fallback_nrm)).astype(np.float32)
    return np.array([0.0, 1.0, 0.0], dtype=np.float32)


def resample_gt_sheet_canonical(
    pts_zyx: np.ndarray,   # [H, W, 3] float32 cube-local
    nrm_zyx: np.ndarray,   # [H, W, 3] float32 unit normals
    valid: np.ndarray,     # [H, W] bool
    r0: int,
    c0: int,
    e_u: np.ndarray,       # [3]
    e_v: np.ndarray,       # [3]
    n0: np.ndarray,        # [3]
    *,
    grid_size: int = GRID_SIZE,
    step_vx: float = GRID_STEP_VX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Resample GT 8-vx mesh by true geodesic RK2 marching on the GT `tifxyz` `(r, c)` surface.

    Marches the center row along `±e_u` and all columns in parallel along `±proj(e_v)` with exact
    local-Jacobian `step_vx` arc-length steps, matching the model's canonical geodesic coordinates
    even when the source `tifxyz` `(r, c)` grid is non-uniformly stretched or sheared.
    """
    H, W = valid.shape
    if r0 < 1 or r0 >= H - 1 or c0 < 1 or c0 >= W - 1:
        return None
    if not valid[r0 - 1 : r0 + 2, c0 - 1 : c0 + 2].all():
        return None

    def _eval_pt_jac(rf: np.ndarray, cf: np.ndarray):
        in_d = (rf >= 0.0) & (rf <= H - 1.0001) & (cf >= 0.0) & (cf <= W - 1.0001)
        r_lo = np.clip(np.floor(rf).astype(np.int64), 0, H - 2)
        c_lo = np.clip(np.floor(cf).astype(np.int64), 0, W - 2)
        wr = (rf - r_lo)[..., None]
        wc = (cf - c_lo)[..., None]
        ok = in_d & valid[r_lo, c_lo] & valid[r_lo, c_lo + 1] & valid[r_lo + 1, c_lo] & valid[r_lo + 1, c_lo + 1]
        p00 = pts_zyx[r_lo, c_lo].astype(np.float64)
        p01 = pts_zyx[r_lo, c_lo + 1].astype(np.float64)
        p10 = pts_zyx[r_lo + 1, c_lo].astype(np.float64)
        p11 = pts_zyx[r_lo + 1, c_lo + 1].astype(np.float64)
        p = (1.0 - wr) * (1.0 - wc) * p00 + (1.0 - wr) * wc * p01 + wr * (1.0 - wc) * p10 + wr * wc * p11
        dp_dr = (1.0 - wc) * (p10 - p00) + wc * (p11 - p01)
        dp_dc = (1.0 - wr) * (p01 - p00) + wr * (p11 - p10)
        n = np.cross(dp_dr, dp_dc)
        nn = np.linalg.norm(n, axis=-1, keepdims=True)
        ok = ok & (nn[..., 0] > 1e-4)
        n = n / np.maximum(nn, 1e-8)
        return p, dp_dr, dp_dc, n, ok

    def _solve_rc(dp_dr: np.ndarray, dp_dc: np.ndarray, vec: np.ndarray):
        a11 = (dp_dr * dp_dr).sum(axis=-1) + 1e-6
        a22 = (dp_dc * dp_dc).sum(axis=-1) + 1e-6
        a12 = (dp_dr * dp_dc).sum(axis=-1)
        b1 = (dp_dr * vec).sum(axis=-1)
        b2 = (dp_dc * vec).sum(axis=-1)
        det = a11 * a22 - a12 * a12
        good = det > 1e-4
        inv_det = np.where(good, 1.0 / np.maximum(det, 1e-8), 0.0)
        dr = (a22 * b1 - a12 * b2) * inv_det
        dc = (-a12 * b1 + a11 * b2) * inv_det
        good = good & ((dr * dr + dc * dc) <= 9.0)
        return dr, dc, good

    def _step_geo(rf: np.ndarray, cf: np.ndarray, t: np.ndarray, ok: np.ndarray, sign: float):
        p_cur, dr0, dc0, n_cur, ok0 = _eval_pt_jac(rf, cf)
        ok = ok & ok0
        t0 = t - (t * n_cur).sum(axis=-1, keepdims=True) * n_cur
        t0 = t0 / np.maximum(np.linalg.norm(t0, axis=-1, keepdims=True), 1e-8)
        d_r1, d_c1, g1 = _solve_rc(dr0, dc0, (0.5 * sign * step_vx) * t0)
        ok = ok & g1
        rf_m = np.where(ok, rf + d_r1, rf)
        cf_m = np.where(ok, cf + d_c1, cf)
        _, drm, dcm, nm, okm = _eval_pt_jac(rf_m, cf_m)
        ok = ok & okm
        tm = t0 - (t0 * nm).sum(axis=-1, keepdims=True) * nm
        tm = tm / np.maximum(np.linalg.norm(tm, axis=-1, keepdims=True), 1e-8)
        d_r2, d_c2, g2 = _solve_rc(drm, dcm, (sign * step_vx) * tm)
        ok = ok & g2
        rf_n = np.where(ok, rf + d_r2, rf)
        cf_n = np.where(ok, cf + d_c2, cf)
        p_n, _, _, nn, okn = _eval_pt_jac(rf_n, cf_n)
        ok = ok & okn
        chord = np.linalg.norm(p_n - p_cur, axis=-1)
        ok = ok & (chord > 0.5 * step_vx) & (chord < 1.5 * step_vx)
        tn = tm - (tm * nn).sum(axis=-1, keepdims=True) * nn
        tn = tn / np.maximum(np.linalg.norm(tn, axis=-1, keepdims=True), 1e-8)
        return rf_n, cf_n, p_n, nn, tn, ok

    half = grid_size // 2
    rf0 = np.array([float(r0)], dtype=np.float64)
    cf0 = np.array([float(c0)], dtype=np.float64)
    p_c0, _, _, n_c0, ok_c0 = _eval_pt_jac(rf0, cf0)
    if not ok_c0[0] or abs(float(np.dot(n_c0[0], n0))) < 0.70:
        return None
    tu0 = e_u.astype(np.float64)[None]

    # 1. March center row (iv = 0) outward along +e_u and -e_u
    r_pos, c_pos, p_pos, n_pos, ok_pos = [rf0], [cf0], [p_c0], [n_c0], [ok_c0]
    rc, cc, tc, okc = rf0, cf0, tu0, ok_c0
    for _ in range(half):
        rc, cc, pc, nc, tc, okc = _step_geo(rc, cc, tc, okc, +1.0)
        r_pos.append(rc); c_pos.append(cc); p_pos.append(pc); n_pos.append(nc); ok_pos.append(okc)

    r_neg, c_neg, p_neg, n_neg, ok_neg = [], [], [], [], []
    rc, cc, tc, okc = rf0, cf0, tu0, ok_c0
    for _ in range(half):
        rc, cc, pc, nc, tc, okc = _step_geo(rc, cc, tc, okc, -1.0)
        r_neg.append(rc); c_neg.append(cc); p_neg.append(pc); n_neg.append(nc); ok_neg.append(okc)
    r_neg.reverse(); c_neg.reverse(); p_neg.reverse(); n_neg.reverse(); ok_neg.reverse()

    row_r = np.concatenate(r_neg + r_pos, axis=0)   # [G]
    row_c = np.concatenate(c_neg + c_pos, axis=0)   # [G]
    row_p = np.concatenate(p_neg + p_pos, axis=0)   # [G, 3]
    row_n = np.concatenate(n_neg + n_pos, axis=0)   # [G, 3]
    row_ok = np.concatenate(ok_neg + ok_pos, axis=0)

    # 2. March all G columns in parallel outward along +e_v and -e_v
    tv0 = np.broadcast_to(e_v.astype(np.float64)[None], (grid_size, 3)).copy()
    tv0 = tv0 - (tv0 * row_n).sum(axis=-1, keepdims=True) * row_n
    tv0 = tv0 / np.maximum(np.linalg.norm(tv0, axis=-1, keepdims=True), 1e-8)

    p_cols_pos, n_cols_pos, ok_cols_pos = [row_p], [row_n], [row_ok]
    rc, cc, tc, okc = row_r, row_c, tv0, row_ok
    for _ in range(half):
        rc, cc, pc, nc, tc, okc = _step_geo(rc, cc, tc, okc, +1.0)
        p_cols_pos.append(pc); n_cols_pos.append(nc); ok_cols_pos.append(okc)

    p_cols_neg, n_cols_neg, ok_cols_neg = [], [], []
    rc, cc, tc, okc = row_r, row_c, tv0, row_ok
    for _ in range(half):
        rc, cc, pc, nc, tc, okc = _step_geo(rc, cc, tc, okc, -1.0)
        p_cols_neg.append(pc); n_cols_neg.append(nc); ok_cols_neg.append(okc)
    p_cols_neg.reverse(); n_cols_neg.reverse(); ok_cols_neg.reverse()

    p_out = np.stack(p_cols_neg + p_cols_pos, axis=0).astype(np.float32)  # [G, G, 3]
    n_out = np.stack(n_cols_neg + n_cols_pos, axis=0).astype(np.float32)  # [G, G, 3]
    v_out = np.stack(ok_cols_neg + ok_cols_pos, axis=0)                   # [G, G]

    # Orient GT normals consistently with n0 at the seed
    if float(np.dot(n_out[half, half], n0)) < 0.0:
        n_out = -n_out

    # Restrict valid to points inside the 384³ cube
    in_cube = ((p_out >= 0.0) & (p_out <= CUBE_SIDE_VX)).all(axis=-1)
    v_out = v_out & in_cube
    if int(v_out.sum()) < 48 or not v_out[half, half]:
        return None

    # Fill invalid entries with tangent-plane continuation (safe finite values)
    offs = np.arange(-half, half + 1, dtype=np.float64)
    iv, iu = np.meshgrid(offs, offs, indexing="ij")
    p0 = pts_zyx[r0, c0]
    plane = (
        p0[None, None, :]
        + (iv[..., None] * step_vx * e_v[None, None, :])
        + (iu[..., None] * step_vx * e_u[None, None, :])
    ).astype(np.float32)
    p_out = np.where(v_out[..., None], p_out, plane)
    n_out = np.where(v_out[..., None], n_out, n0[None, None, :])
    return p_out, n_out, v_out


def _apply_flip_3d(
    preds_96: torch.Tensor,
    y24_48: torch.Tensor,
    y96_48: torch.Tensor,
    pts_zyx: np.ndarray,
    nrm_zyx: np.ndarray,
    axes: tuple[bool, bool, bool],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Exact 3D axis-flip equivariance on frozen features + GT mesh coords/normals."""
    fz, fy, fx = axes
    flip_dims = [d for d, fl in zip((1, 2, 3), (fz, fy, fx)) if fl]
    if not flip_dims:
        return preds_96, y24_48, y96_48, pts_zyx, nrm_zyx

    preds_96 = preds_96.flip(flip_dims).clone()
    y24_48 = y24_48.flip(flip_dims)
    y96_48 = y96_48.flip(flip_dims)

    # Flip vector/tensor signs in preds_96:
    #   3..5: grad_phi (z,y,x)
    #   7..11: Q (qzz, qyy, qzy, qzx, qyx)
    if fz:
        preds_96[3].neg_()
        preds_96[9].neg_()   # qzy
        preds_96[10].neg_()  # qzx
    if fy:
        preds_96[4].neg_()
        preds_96[9].neg_()   # qzy
        preds_96[11].neg_()  # qyx
    if fx:
        preds_96[5].neg_()
        preds_96[10].neg_()  # qzx
        preds_96[11].neg_()  # qyx

    pts = pts_zyx.copy()
    nrm = nrm_zyx.copy()
    for ax, fl in enumerate((fz, fy, fx)):
        if fl:
            pts[..., ax] = CUBE_SIDE_VX - pts[..., ax]
            nrm[..., ax] = -nrm[..., ax]
    return preds_96, y24_48, y96_48, pts, nrm


def _augment_phase_defects(
    preds_96: torch.Tensor,
    y24_48: torch.Tensor,
    y96_48: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gauge-invariant phase rotation + sign flip + synthetic localized phase defects / dropout."""
    p = preds_96.float().clone()

    # 1. Exact global phase gauge shift & Z₂ sign flip (teaches invariance to phase gauge!)
    alpha = float(rng.uniform(0.0, 2.0 * math.pi))
    ca, sa = math.cos(alpha), math.sin(alpha)
    c0, s0 = p[0].clone(), p[1].clone()
    p[0] = c0 * ca - s0 * sa
    p[1] = s0 * ca + c0 * sa
    if rng.random() < 0.5:
        p[1].neg_()
        p[3:6].neg_()

    # 2. Localized synthetic phase defect blob (forces mesh head to bridge phase slips/holes!)
    if rng.random() < 0.35:
        n_blobs = int(rng.integers(1, 3))
        for _ in range(n_blobs):
            rad = int(rng.integers(5, 13))
            cz, cy, cx = [int(rng.integers(rad, 96 - rad)) for _ in range(3)]
            zz = slice(cz - rad, cz + rad)
            yy = slice(cy - rad, cy + rad)
            xx = slice(cx - rad, cx + rad)
            if rng.random() < 0.5:
                # Corrupted/noisy phase + low coherence
                p[0:2, zz, yy, xx] = 0.0
                p[2, zz, yy, xx] *= float(rng.uniform(0.05, 0.3))
                p[3:6, zz, yy, xx] *= float(rng.uniform(0.1, 0.4))
            else:
                # Local phase slip (half-turn shift!)
                p[0:2, zz, yy, xx].neg_()
                p[2, zz, yy, xx] *= float(rng.uniform(0.2, 0.5))

    # 3. Mild feature dropout so head uses BOTH phase preds and internal features
    if rng.random() < 0.15:
        y24_48 = y24_48 * 0.0
    if rng.random() < 0.15:
        y96_48 = y96_48 * 0.0

    return p.to(torch.float16), y24_48, y96_48


class PromptedMeshDataset(Dataset):
    """Samples `(frozen 384³ features, prompt seed + frame, canonical 41×41 GT quad mesh)`."""

    def __init__(
        self,
        cache_dir: Path,
        split: str = "train",
        *,
        augment: bool = True,
        frontier_prob: float = 0.30,
        seed_jitter_vx: float = 1.2,
        samples_per_val_cube: int = 2,
    ):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.split_dir = self.cache_dir / split
        self.augment = augment
        self.frontier_prob = frontier_prob if augment else 0.0
        self.seed_jitter_vx = seed_jitter_vx if augment else 0.0

        self.sidecar_path = self.cache_dir / f"mesh_sidecar_{split}.pt"
        if not self.sidecar_path.is_file():
            raise FileNotFoundError(f"Missing mesh sidecar {self.sidecar_path}; run build_mesh_sidecar.py first")
        sidecar: dict[str, list[dict]] = torch.load(self.sidecar_path, map_location="cpu", weights_only=False)
        self.cube_files = sorted(
            f for f in sidecar.keys() if (self.split_dir / f).is_file() and len(sidecar[f]) > 0
        )
        if not self.cube_files:
            raise RuntimeError(f"No valid cached cubes with GT meshes found in {self.split_dir}")

        # For deterministic validation, pre-assign (cube_idx, sheet_idx, seed_id) tuples
        self.val_items: list[tuple[int, int, int]] = []
        if split != "train":
            for ci, fname in enumerate(self.cube_files):
                n_sh = len(sidecar[fname])
                for si in range(min(samples_per_val_cube, n_sh)):
                    self.val_items.append((ci, si, ci * 31 + si * 7))
        # Lazy-load per worker so forkserver never pickles 15k+ torch tensor storages over FDs
        self._sidecar: dict[str, list[dict]] | None = None

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_sidecar"] = None
        return st

    @property
    def sidecar(self) -> dict[str, list[dict]]:
        if self._sidecar is None:
            self._sidecar = torch.load(self.sidecar_path, map_location="cpu", weights_only=False)
        return self._sidecar

    def __len__(self) -> int:
        return len(self.cube_files) if self.split == "train" else len(self.val_items)

    def _build_seed_mask(self, valid_gt: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Single center click (70%) OR known boundary frontier strip (30%) for autoregressive growth."""
        G = valid_gt.shape[0]
        half = G // 2
        mask = np.zeros((G, G), dtype=np.bool_)
        mask[half, half] = True
        if rng.random() < self.frontier_prob:
            # Reveal a 5-row or 5-col strip along one edge (simulating tile-to-tile continuation!)
            side = int(rng.integers(0, 4))
            strip = np.zeros((G, G), dtype=np.bool_)
            if side == 0:
                strip[:5, :] = True
            elif side == 1:
                strip[-5:, :] = True
            elif side == 2:
                strip[:, :5] = True
            else:
                strip[:, -5:] = True
            strip &= valid_gt
            if int(strip.sum()) >= 20:
                mask |= strip
        return mask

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
        preds_96 = cube["preds_96"]   # fp16 [13, 96, 96, 96]
        y24_48 = cube["y24_48"]       # fp16 [256, 48, 48, 48]
        y96_48 = cube["y96_48"]       # fp16 [128, 48, 48, 48]
        meta = dict(cube.get("meta", {}))

        flip_axes = (
            (bool(rng.random() < 0.5), bool(rng.random() < 0.5), bool(rng.random() < 0.5))
            if self.augment
            else (False, False, False)
        )

        # Try up to 12 candidate (sheet, seed) draws to get a well-conditioned canonical mesh
        chosen = None
        for attempt in range(12):
            if self.split == "train":
                # Sample sheet proportional to sqrt(n_in_cube)
                w = np.array([math.sqrt(max(1, m["n_in_cube"])) for m in meshes], dtype=np.float64)
                si = int(rng.choice(len(meshes), p=w / w.sum()))
            else:
                si = (fixed_si + attempt) % len(meshes)

            m = meshes[si]
            pts = m["pts_zyx"].numpy().astype(np.float32)
            nrm = m["nrm_zyx"].numpy().astype(np.float32)
            val = m["valid"].numpy().astype(np.bool_)

            p96_a, y24_a, y96_a, pts_a, nrm_a = _apply_flip_3d(preds_96, y24_48, y96_48, pts, nrm, flip_axes)

            # Interior valid seeds (all 3x3 neighbors valid and inside [32..352]³)
            H, W = val.shape
            if H < 4 or W < 4:
                continue
            ok3 = (
                val[1:-1, 1:-1]
                & val[:-2, :-2] & val[:-2, 1:-1] & val[:-2, 2:]
                & val[1:-1, :-2] & val[1:-1, 2:]
                & val[2:, :-2] & val[2:, 1:-1] & val[2:, 2:]
            )
            in_core = ((pts_a[1:-1, 1:-1] >= 28.0) & (pts_a[1:-1, 1:-1] <= CUBE_SIDE_VX - 28.0)).all(axis=-1)
            cand_rs, cand_cs = np.nonzero(ok3 & in_core)
            if len(cand_rs) == 0:
                cand_rs, cand_cs = np.nonzero(ok3)
                if len(cand_rs) == 0:
                    continue
            cand_rs = cand_rs + 1
            cand_cs = cand_cs + 1

            if self.split == "train":
                pick = int(rng.integers(0, len(cand_rs)))
            else:
                # Pick point closest to cube center (192, 192, 192) for clean deterministic val!
                d2 = ((pts_a[cand_rs, cand_cs] - 192.0) ** 2).sum(axis=-1)
                pick = int(np.argmin(d2))

            r0, c0 = int(cand_rs[pick]), int(cand_cs[pick])
            p0_exact = pts_a[r0, c0].copy()
            n0_gt = nrm_a[r0, c0].copy()

            # Apply phase-defect augs AFTER choosing exact seed coords, BEFORE computing prompt normal
            if self.augment:
                p96_a, y24_a, y96_a = _augment_phase_defects(p96_a, y24_a, y96_a, rng)

            # Small prompt jitter during training so real clicks don't need sub-voxel precision
            if self.seed_jitter_vx > 0.0:
                jit = np.clip(rng.normal(0.0, self.seed_jitter_vx, size=3), -2.5, 2.5).astype(np.float32)
                p0_prompt = np.clip(p0_exact + jit, 4.0, CUBE_SIDE_VX - 4.0)
            else:
                p0_prompt = p0_exact.copy()

            n0 = normal_from_frozen_preds(p96_a, p0_prompt, fallback_nrm=n0_gt)
            e_u, e_v, n0 = canonical_frame_from_normal(n0)
            res = resample_gt_sheet_canonical(pts_a, nrm_a, val, r0, c0, e_u, e_v, n0)
            if res is None:
                continue
            gt_pts, gt_nrm, gt_val = res
            seed_mask = self._build_seed_mask(gt_val, rng)
            chosen = (p96_a, y24_a, y96_a, p0_prompt, e_u, e_v, n0, gt_pts, gt_nrm, gt_val, seed_mask, m.get("patch_id", "?"))
            break

        if chosen is None:
            # Extremely rare fallback: pick another cube
            return self[(index + 1) % len(self)]

        p96_a, y24_a, y96_a, p0_prompt, e_u, e_v, n0, gt_pts, gt_nrm, gt_val, seed_mask, patch_id = chosen
        frame_uvn = np.stack([e_u, e_v, n0], axis=0).astype(np.float32)  # [3, 3]
        meta["patch_id"] = patch_id
        meta["cube_file"] = fname

        return {
            "preds_96": p96_a,                            # fp16 [13, 96, 96, 96]
            "y24_48": y24_a,                              # fp16 [256, 48, 48, 48]
            "y96_48": y96_a,                              # fp16 [128, 48, 48, 48]
            "seed_zyx": torch.from_numpy(p0_prompt),      # fp32 [3]
            "frame_uvn": torch.from_numpy(frame_uvn),     # fp32 [3, 3] (e_u, e_v, n0)
            "gt_pts": torch.from_numpy(gt_pts),           # fp32 [41, 41, 3]
            "gt_nrm": torch.from_numpy(gt_nrm),           # fp32 [41, 41, 3]
            "gt_valid": torch.from_numpy(gt_val),         # bool [41, 41]
            "seed_mask": torch.from_numpy(seed_mask),     # bool [41, 41]
            "meta": meta,
        }


def collate_mesh_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "preds_96": torch.stack([it["preds_96"] for it in items], dim=0),
        "y24_48": torch.stack([it["y24_48"] for it in items], dim=0),
        "y96_48": torch.stack([it["y96_48"] for it in items], dim=0),
        "seed_zyx": torch.stack([it["seed_zyx"] for it in items], dim=0),
        "frame_uvn": torch.stack([it["frame_uvn"] for it in items], dim=0),
        "gt_pts": torch.stack([it["gt_pts"] for it in items], dim=0),
        "gt_nrm": torch.stack([it["gt_nrm"] for it in items], dim=0),
        "gt_valid": torch.stack([it["gt_valid"] for it in items], dim=0),
        "seed_mask": torch.stack([it["seed_mask"] for it in items], dim=0),
        "meta": [it["meta"] for it in items],
    }
