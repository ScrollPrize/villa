"""Build lightweight GT 8-vx structured quad-mesh sidecars for existing cached 384³ cubes.

Reuses the 121 GB frozen winding-model feature cache (`preds_96`, `y24_48`, `y96_48`) at
`/mnt/raid_nvme/atlas_surface_decoder_cache` with zero re-inference!

For each cached `<split>/cube_XXXXX.pt`, resamples every intersecting large `atlas30k`
`tifxyz` surface onto an exact 8.0-vx isotropic 2D quad grid `(pts_zyx, nrm_zyx, valid)`
in cube-local coordinates `[0..384]`, saving `<cache_dir>/mesh_sidecar_<split>.pt`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch

from vc_reader import tifxyz as vc_tifxyz

from vesuvius.neural_tracing.winding_models.surface_decoder.build_cache import _is_large_atlas_patch


def _extract_local_mesh(
    surf: vc_tifxyz.TifxyzSurface,
    oz: int,
    oy: int,
    ox: int,
    *,
    step_vx: float = 8.0,
    pad_vx: float = 24.0,
    min_valid_in_cube: int = 80,
) -> dict | None:
    """Resample `surf` inside `[ox-pad..ox+384+pad]` onto an exact `step_vx` 2D quad grid."""
    xyz = surf.xyz
    valid = surf.valid
    if not valid.any():
        return None

    c0_xyz = np.array([ox, oy, oz], dtype=np.float32)
    c1_xyz = c0_xyz + 384.0
    lo = c0_xyz - pad_vx
    hi = c1_xyz + pad_vx

    in_box = valid & ((xyz >= lo[None, None, :]) & (xyz <= hi[None, None, :])).all(axis=-1)
    if int(in_box.sum()) < 6:
        return None

    rs, cs = np.nonzero(in_box)
    r0, r1 = max(0, int(rs.min()) - 2), min(valid.shape[0] - 1, int(rs.max()) + 2)
    c0, c1 = max(0, int(cs.min()) - 2), min(valid.shape[1] - 1, int(cs.max()) + 2)
    if r1 - r0 < 2 or c1 - c0 < 2:
        return None

    sx, sy = float(surf.scale[0]), float(surf.scale[1])
    step_r = 1.0 / max(sy, 1e-4)
    step_c = 1.0 / max(sx, 1e-4)
    out_h = max(4, int(round((r1 - r0) * step_r / step_vx)) + 1)
    out_w = max(4, int(round((c1 - c0) * step_c / step_vx)) + 1)
    if out_h > 160 or out_w > 160:
        scale_down = min(160.0 / out_h, 160.0 / out_w)
        out_h = max(4, int(out_h * scale_down))
        out_w = max(4, int(out_w * scale_down))

    step_r_cell = float(r1 - r0) / float(max(1, out_h - 1))
    step_c_cell = float(c1 - c0) / float(max(1, out_w - 1))
    pts_xyz, m_sub, nrm_xyz = surf.resample(
        (float(r0), float(c0)),
        (step_r_cell, step_c_cell),
        (out_h, out_w),
        interpolation="linear",
        normals=True,
    )
    # Cube-local ZYX coordinates
    pts_zyx = np.stack(
        [pts_xyz[..., 2] - oz, pts_xyz[..., 1] - oy, pts_xyz[..., 0] - ox], axis=-1
    ).astype(np.float32)
    nrm_zyx = np.stack(
        [nrm_xyz[..., 2], nrm_xyz[..., 1], nrm_xyz[..., 0]], axis=-1
    ).astype(np.float32)
    n_mag = np.linalg.norm(nrm_zyx, axis=-1, keepdims=True)
    ok_n = n_mag[..., 0] > 1e-4
    nrm_zyx = np.where(ok_n[..., None], nrm_zyx / np.maximum(n_mag, 1e-6), 0.0).astype(np.float16)

    valid_grid = m_sub & ok_n & np.isfinite(pts_zyx).all(axis=-1)
    in_cube = valid_grid & ((pts_zyx >= 0.0) & (pts_zyx <= 384.0)).all(axis=-1)
    n_in = int(in_cube.sum())
    if n_in < min_valid_in_cube:
        return None

    # Trim empty outer border rows/cols around valid_grid
    vrs, vcs = np.nonzero(valid_grid)
    vr0, vr1 = int(vrs.min()), int(vrs.max()) + 1
    vc0, vc1 = int(vcs.min()), int(vcs.max()) + 1
    if (vr1 - vr0) < 6 or (vc1 - vc0) < 6:
        return None

    pts_zyx = np.where(valid_grid[..., None], pts_zyx, 0.0)[vr0:vr1, vc0:vc1].copy()
    nrm_zyx = np.where(valid_grid[..., None], nrm_zyx, 0.0)[vr0:vr1, vc0:vc1].copy()
    valid_grid = valid_grid[vr0:vr1, vc0:vc1].copy()

    return {
        "pts_zyx": torch.from_numpy(pts_zyx),      # float32 [H, W, 3], cube-local [0..384]
        "nrm_zyx": torch.from_numpy(nrm_zyx),      # float16 [H, W, 3], unit ZYX normal
        "valid": torch.from_numpy(valid_grid),     # bool [H, W]
        "n_in_cube": n_in,
        "step_vx": float(step_vx),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("/mnt/raid_nvme/atlas_surface_decoder_cache"))
    ap.add_argument("--step-vx", type=float, default=8.0)
    ap.add_argument("--splits", nargs="*", default=["val", "train"])
    ap.add_argument("--include-neighbors", action="store_true", help="Also include non-large atlas30k patches (marked is_large=False) as +-1 neighbor supervision targets")
    ap.add_argument("--out-prefix", type=str, default="mesh_sidecar")
    args = ap.parse_args()

    manifest = json.loads((args.cache_dir / "manifest.json").read_text())
    idx = json.loads(Path(manifest["index_path"]).read_text())
    scrolls = idx["scrolls"]
    min_span = float(manifest.get("min_span_vx", 384.0))
    min_area = float(manifest.get("min_area_vx2", 120_000.0))

    surf_cache: OrderedDict[str, vc_tifxyz.TifxyzSurface] = OrderedDict()

    def get_surf(path: str) -> vc_tifxyz.TifxyzSurface:
        if path in surf_cache:
            surf_cache.move_to_end(path)
            return surf_cache[path]
        s = vc_tifxyz.read(path)
        surf_cache[path] = s
        if len(surf_cache) > 400:
            surf_cache.popitem(last=False)
        return s

    t0 = time.monotonic()
    for split in args.splits:
        entries = manifest[split]
        split_dir = args.cache_dir / split
        by_scroll: dict[int, list[tuple[int, dict]]] = defaultdict(list)
        for idx_i, ent in enumerate(entries):
            if (split_dir / f"cube_{idx_i:05d}.pt").is_file():
                by_scroll[ent["scroll_idx"]].append((idx_i, ent))

        sidecar: dict[str, list[dict]] = {}
        tot_meshes = 0
        tot_cubes = 0
        for si in sorted(by_scroll.keys()):
            sc_info = scrolls[si]
            if args.include_neighbors:
                cand_patches = list(sc_info.get("patches", []))
            else:
                cand_patches = [
                    p for p in sc_info.get("patches", [])
                    if _is_large_atlas_patch(p, min_span_vx=min_span, min_area_vx2=min_area)
                ]
            for idx_i, ent in by_scroll[si]:
                fname = f"cube_{idx_i:05d}.pt"
                oz, oy, ox = ent["origin_zyx"]
                c0_xyz = np.array([ox, oy, oz], dtype=np.float32)
                c1_xyz = c0_xyz + 384.0
                meshes = []
                for p in cand_patches:
                    if split == "train" and p.get("held_out", False):
                        continue
                    if not ((np.asarray(p["bbox_max"]) > c0_xyz) & (np.asarray(p["bbox_min"]) < c1_xyz)).all():
                        continue
                    is_lg = _is_large_atlas_patch(p, min_span_vx=min_span, min_area_vx2=min_area)
                    try:
                        s_obj = get_surf(p["path"])
                        m = _extract_local_mesh(
                            s_obj, oz, oy, ox,
                            step_vx=args.step_vx,
                            min_valid_in_cube=(80 if is_lg else 48),
                        )
                        if m is not None:
                            m["patch_id"] = Path(p["path"]).name
                            m["is_large"] = bool(is_lg)
                            meshes.append(m)
                    except Exception:
                        continue
                if meshes:
                    meshes.sort(key=lambda d: (d.get("is_large", True), d["n_in_cube"]), reverse=True)
                    sidecar[fname] = meshes
                    tot_meshes += len(meshes)
                    tot_cubes += 1
        out_path = args.cache_dir / f"{args.out_prefix}_{split}.pt"
        tmp = out_path.with_suffix(".tmp.pt")
        torch.save(sidecar, tmp)
        tmp.replace(out_path)
        mb = out_path.stat().st_size / (1024 * 1024)
        print(
            f"[{split}] Extracted {tot_meshes} GT 8-vx quad meshes across {tot_cubes} cubes "
            f"(avg {tot_meshes / max(1, tot_cubes):.1f}/cube, {mb:.1f} MB) in {time.monotonic() - t0:.1f}s -> {out_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
