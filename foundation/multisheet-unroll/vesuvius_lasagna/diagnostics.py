"""Diagnostic 2x2 visualization board for exported VC3D `.tifxyz` surfaces."""
from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
import numpy as np

from .volume_sampler import VolumeSampler


def plot_diagnostic_board(
    img_recto: np.ndarray,
    val_r: np.ndarray,
    img_verso: np.ndarray,
    val_v: np.ndarray,
    H_lo: np.ndarray,
    H_hi: np.ndarray,
    lisible: np.ndarray,
    phys_cls: np.ndarray,
    centre_xyz: np.ndarray,
    base_UVN: np.ndarray,
    origine_v_u: tuple[int, int],
    vol_natif: np.ndarray,
    origine_vol_xyz: np.ndarray,
    meta: dict,
    out_path: Path,
    *,
    sampler=None,
) -> None:
    """Render CT intensities, estimated face traces and solver classes on a diagnostic board."""
    fig = Figure(figsize=(18, 12))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    ga = meta["geometry_audit"]

    vr = img_recto[val_r]
    vmin_r, vmax_r = (float(np.percentile(vr, 2)), float(np.percentile(vr, 98))) if vr.size else (40.0, 180.0)
    if vmax_r <= vmin_r + 1.0:
        vmax_r = vmin_r + 10.0
    axes[0, 0].imshow(np.where(val_r, img_recto, np.nan), cmap="gray", vmin=vmin_r, vmax=vmax_r, origin="lower")
    axes[0, 0].set_facecolor("#111111")
    axes[0, 0].set_title(
        "Flattened CT intensity at the estimated lower face (H_lo)\n"
        f"Area = {meta['area_mm2']} mm² ({meta['area_cm2']} cm²) · "
        f"{ga['flipped_triangles']} flipped triangles · {ga['overlap_pixels']} overlapping pixels",
        fontsize=10,
    )

    vv_pix = img_verso[val_v]
    vmin_v, vmax_v = (float(np.percentile(vv_pix, 2)), float(np.percentile(vv_pix, 98))) if vv_pix.size else (40.0, 180.0)
    if vmax_v <= vmin_v + 1.0:
        vmax_v = vmin_v + 10.0
    axes[0, 1].imshow(np.where(val_v, img_verso, np.nan), cmap="gray", vmin=vmin_v, vmax=vmax_v, origin="lower")
    axes[0, 1].set_facecolor("#111111")
    axes[0, 1].set_title(
        "Flattened CT intensity at the estimated upper face (H_hi)\n"
        f"Thickness {ga['thickness_median_vox']} med / {ga['thickness_max_vox']} max vox · "
        f"ARAP length distortion p95 {ga['distortion_p95_pct']}% / max {ga['distortion_max_pct']}%",
        fontsize=10,
    )

    vmid = int(np.argmax(lisible.sum(axis=1)))
    u_valid = np.flatnonzero(lisible[vmid])
    if len(u_valid) > 10:
        u_lo, u_hi = int(u_valid.min()), int(u_valid.max())
        h_mid = float(np.median(H_lo[vmid, u_valid]))
        n_arr = np.arange(h_mid - 45, h_mid + 46, dtype=np.float32)
        u_arr = np.arange(u_lo, u_hi + 1, dtype=np.float32)
        Ub, Vb, Nb = base_UVN[0], base_UVN[1], base_UVN[2]
        v0, u0 = origine_v_u
        section_u = u_arr + float(u0)
        pts = (
            centre_xyz[None, None, :]
            + section_u[None, :, None] * Ub[None, None, :]
            + float(v0 + vmid) * Vb[None, None, :]
            + n_arr[:, None, None] * Nb[None, None, :]
            - origine_vol_xyz[None, None, :]
        ).reshape(-1, 3).astype(np.float32)

        lim = np.array([vol_natif.shape[2] - 1, vol_natif.shape[1] - 1, vol_natif.shape[0] - 1], dtype=np.float32)
        inb = ((pts >= 0.0) & (pts <= lim)).all(1)
        ct_flat = np.full(len(pts), np.nan, dtype=np.float32)
        if inb.any():
            if sampler is None:
                sampler = VolumeSampler(backend="cpp_cpu")
            ct_flat[inb] = sampler.interp(vol_natif, pts[inb])
        ct_slice = ct_flat.reshape(len(n_arr), len(u_arr))
        ct_ok = ct_slice[np.isfinite(ct_slice)]
        ct_lo, ct_hi = (float(np.percentile(ct_ok, 2)), float(np.percentile(ct_ok, 98))) if ct_ok.size else (20.0, 200.0)

        axes[1, 0].imshow(
            ct_slice, cmap="gray", vmin=ct_lo, vmax=ct_hi, origin="lower", aspect="auto",
            extent=[section_u[0] - 0.5, section_u[-1] + 0.5, n_arr[0] - 0.5, n_arr[-1] + 0.5],
        )
        axes[1, 0].set_facecolor("#111111")
        h_lo_row = np.where(lisible[vmid, u_lo : u_hi + 1], H_lo[vmid, u_lo : u_hi + 1], np.nan)
        h_hi_row = np.where(lisible[vmid, u_lo : u_hi + 1], H_hi[vmid, u_lo : u_hi + 1], np.nan)
        axes[1, 0].plot(section_u, h_lo_row, color="#2ecc71", lw=1.3, label="Lower face H_lo")
        axes[1, 0].plot(section_u, h_hi_row, color="#3498db", lw=1.1, alpha=0.9, label="Upper face H_hi")
        ref_u = int(u_valid[len(u_valid) // 2])
        ref_h = H_lo[vmid, ref_u]
        ref_xyz = centre_xyz + (u0 + ref_u) * Ub + (v0 + vmid) * Vb + ref_h * Nb
        xyz_label = ", ".join(f"{coord:.1f}" for coord in ref_xyz)
        axes[1, 0].plot(u0 + ref_u, ref_h, marker="+", color="white", ms=8, label="Native XYZ landmark")
        axes[1, 0].legend(loc="upper right", fontsize=8)
        axes[1, 0].set_title(
            f"Native CT at V = {v0 + vmid} vox · outside the crop shown in black\n"
            f"Marked lower-face sample in native XYZ = ({xyz_label}) vox",
            fontsize=10,
        )
        axes[1, 0].set_xlabel("Local tangent coordinate U (voxels)")
        axes[1, 0].set_ylabel("Local normal coordinate N (voxels)")
    else:
        axes[1, 0].set_axis_off()
        axes[1, 0].text(0.5, 0.5, "Too few readable columns for a CT section", ha="center",
                        transform=axes[1, 0].transAxes)

    cmap_cls = ListedColormap(["#111111", "#2ecc71", "#3498db", "#f39c12", "#e74c3c", "#9b59b6"])
    axes[1, 1].imshow(phys_cls, cmap=cmap_cls, vmin=0, vmax=5, origin="lower", interpolation="nearest")
    axes[1, 1].set_title(
        "Solver classes on the local sheet grid\n"
        "Black=excluded · Green=air-separated · Blue=one anchored face · Orange=resolved contact\n"
        "Red=ambiguous · Purple=mineral flag",
        fontsize=10,
    )

    fig.suptitle(f"VC3D tifxyz · {meta['name']} · {meta['area_mm2']} mm² ({meta['voxel_um']} µm/vox)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
