"""The mask container that a full-resolution run reads with `--reference_volume MASK.zarr --reference_scale 1`.

A mask made on a binned preview of a scan (bin B, e.g. 8) is written so that vc_tomography's ReferenceMask
(include/vc_tomography/reference.hpp, the reader behind --reference_volume) places it on the full-resolution grid of
the same scan. It lives next to that reader so that the two agree: `verify` checks a written container against it.

Layout: a Zarr v2 / OME-NGFF 0.4 group of two levels.
  0/  metadata alone (.zarray, no chunks): the exact full-resolution grid (hi_s - lo_s, N_s, N_s), uint8. ReferenceMask
      checks the reconstruction's shape against it and takes the placement of level 1 relative to it.
  1/  the mask on the preview's grid, every binned slice, uint8 1 = keep, 0 = masked out; chunks (1, N_b, N_b), zlib.
      NGFF scale B v and translation (tz v, txy v, txy v), v the full-resolution voxel (um).
ReferenceMask gives each full-resolution voxel the level-1 voxel nearest to it (clamped at the ends); masking is
applied to the uint8 output only (zero outside), the reconstruction itself is not masked. The container has exactly
the full grid's number of slices: ReferenceMask's branch for a reference with up to 2 % other slices is not taken.

Placement (`geom`): binned view height h_b covers the full view heights B h_b .. B h_b + B - 1, centred at
B h_b + (B - 1) / 2, and full-resolution slice z is view height lo_s + z, so tz = B lo_b + (B - 1) / 2 - lo_s. Both grids
are centred on the axis, X = (N_s - 1) / 2 + B (i - (N_b - 1) / 2), so txy = (N_s - 1) / 2 - B (N_b - 1) / 2. lo / hi are
the manifests' doable_view_heights, N their provenance.reconstructor.grid_size. Both offsets are multiples of 1/2.

    g = mask_container.geom(full_manifest, preview_manifest)     # manifest.json paths or dicts
    fin, stats = mask_container.smooth(mask_b8, close_r=2, dil=2) # closing, per-slice hole filling, dilation (scipy)
    mask_container.write(out_path, fin, g, provenance={...})       # provenance -> .zattrs vc_mask
    report = mask_container.verify(out_path, fin, g)               # AssertionError on any mismatch with ReferenceMask
"""
from __future__ import annotations

import json
import os
import shutil
import zlib

import numpy as np

from . import ReferenceMask, to_uint8


def _load(m):
    if isinstance(m, (str, os.PathLike)):
        with open(m) as f:
            return json.load(f)
    return m


def geom(full_manifest, preview_manifest, B=None):
    """The placement of the preview's grid on the full-resolution one, from the manifests of the two runs."""
    f, b = _load(full_manifest), _load(preview_manifest)
    lo_s, hi_s = f["doable_view_heights"]
    lo_b, hi_b = b["doable_view_heights"]
    n_s = f["provenance"]["reconstructor"]["grid_size"]
    n_b = b["provenance"]["reconstructor"]["grid_size"]
    v_um = f["provenance"]["pixel_size_m"] * 1e6
    ratio = b["provenance"]["pixel_size_m"] * 1e6 / v_um
    if B is None:
        B = int(round(ratio))
    assert abs(ratio - B) < 1e-6, f"preview pixel is {ratio} x the full-res one, not an integer bin"
    return dict(B=B, lo_s=lo_s, hi_s=hi_s, n_s=n_s, lo_b=lo_b, hi_b=hi_b, n_b=n_b, v_um=v_um,
                tz=B * lo_b + (B - 1) / 2 - lo_s, txy=(n_s - 1) / 2 - B * (n_b - 1) / 2,
                rot_s=f["provenance"].get("resolved_rot_center"), rot_b=b["provenance"].get("resolved_rot_center"),
                # the geometry's identity is the sha256 of its file as read (a preview made with --set geometry=FILE
                # records the full run's); calibration.fingerprint is the intensity calibration's, which a binned
                # preview makes from its own darks and flats
                fp_s=f["provenance"].get("geometry", {}).get("sha256"), fp_b=b["provenance"].get("geometry", {}).get("sha256"),
                ifp_s=f.get("calibration", {}).get("fingerprint"), ifp_b=b.get("calibration", {}).get("fingerprint"))


def binned_shape(g):
    return (g["hi_b"] - g["lo_b"], g["n_b"], g["n_b"])


def smooth(mask_b8, close_r=2, dil=2, z_edge="replicate"):
    """3D closing (ball close_r) -> per-slice fill_holes -> 3D ball dilation dil (binned px; exact EDT balls).
    z_edge 'replicate' treats the scan ends as open (the mask continues), 'zero' as closed."""
    from scipy import ndimage as ndi   # (only here: geom / write / verify need numpy alone)

    m = np.asarray(mask_b8).astype(bool)
    P = close_r + dil + 2
    mp = np.pad(m, ((P, P), (0, 0), (0, 0)), mode="edge" if z_edge == "replicate" else "constant")
    mp = np.pad(mp, ((0, 0), (P, P), (P, P)))
    clo = ndi.distance_transform_edt(ndi.distance_transform_edt(~mp) <= close_r) > close_r
    clo |= mp
    clo = np.stack([ndi.binary_fill_holes(s) for s in clo])
    fin = (ndi.distance_transform_edt(~clo) <= dil)[P:-P, P:-P, P:-P]
    assert fin.shape == m.shape and fin[m].all()
    stats = {"in_voxels": int(m.sum()), "after_closing_voxels": int(clo[P:-P, P:-P, P:-P].sum()),
             "final_voxels": int(fin.sum()), "final_frac_of_volume": float(fin.mean()),
             "empty_slices": int((fin.sum((1, 2)) == 0).sum()), "close_r": close_r, "dil": dil, "z_edge": z_edge}
    return fin, stats


def _dump(obj, path, indent=None):
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, default=float)


def write(out, fin, g, provenance=None):
    """Write the container (replacing anything at `out`); returns its .zattrs."""
    fin = np.asarray(fin)
    assert fin.shape == binned_shape(g), (fin.shape, binned_shape(g))
    if g.get("fp_s") and g.get("fp_b") and g["fp_s"] != g["fp_b"]:
        # the placement holds only for one geometry: a mask from a preview of another one lands in the wrong place
        raise ValueError(f"the preview was reconstructed with geometry {g['fp_b']}, the full run with {g['fp_s']}")
    B, v = g["B"], g["v_um"]
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(f"{out}/0")
    os.makedirs(f"{out}/1")
    full_shape = [g["hi_s"] - g["lo_s"], g["n_s"], g["n_s"]]

    def arr(shape, chunks, comp):
        return {"zarr_format": 2, "shape": shape, "chunks": chunks, "dtype": "|u1", "compressor": comp, "fill_value": 0,
                "order": "C", "filters": None, "dimension_separator": "/"}

    _dump({"zarr_format": 2}, f"{out}/.zgroup")
    _dump(arr(full_shape, [128, 128, 128], None), f"{out}/0/.zarray", indent=1)
    _dump(arr(list(fin.shape), [1, g["n_b"], g["n_b"]], {"id": "zlib", "level": 6}), f"{out}/1/.zarray", indent=1)
    u8 = (fin != 0).astype(np.uint8)
    for k in range(u8.shape[0]):
        os.makedirs(f"{out}/1/{k}/0", exist_ok=True)
        with open(f"{out}/1/{k}/0/0", "wb") as f:
            f.write(zlib.compress(u8[k].tobytes(), 6))
    s1, tr1 = [B * v] * 3, [g["tz"] * v, g["txy"] * v, g["txy"] * v]
    attrs = {"multiscales": [{
        "version": "0.4", "name": "mask",
        "axes": [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"],
        "datasets": [
            {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [v] * 3},
                                                        {"type": "translation", "translation": [0.0, 0.0, 0.0]}]},
            {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": s1},
                                                        {"type": "translation", "translation": tr1}]}]}],
        "vc_mask": {"full_shape": full_shape, "doable_view_heights_full": [g["lo_s"], g["hi_s"]],
                    "doable_view_heights_binned": [g["lo_b"], g["hi_b"]], "grid_full": g["n_s"], "grid_binned": g["n_b"],
                    "bin": B, "z_step_binned": 1,
                    "level1_placement_full_voxels": {"scale": [B] * 3, "offset_zyx": [g["tz"], g["txy"], g["txy"]],
                                                     "rule": f"level-1 voxel (k,i,j) centred at full-res "
                                                             f"({B}k+{g['tz']}, {B}i+{g['txy']}, {B}j+{g['txy']})"},
                    "semantics": "nearest (every binned slice stored)", "values": "uint8 1 = keep, 0 = masked out",
                    "geometry_fingerprint_full": g.get("fp_s"), "geometry_fingerprint_preview": g.get("fp_b"),
                    "intensity_fingerprint_full": g.get("ifp_s"), "intensity_fingerprint_preview": g.get("ifp_b"),
                    "kept_voxels_binned": int(u8.sum()), **(provenance or {})}}
    _dump(attrs, f"{out}/.zattrs", indent=1)
    return attrs


def intended_index(p, g, shape):
    """The level-1 voxel meant for full-resolution voxel(s) p (..., 3) (z, y, x): the nearest one, ties to the lower
    index, clamped to `shape` (the level's)."""
    C0 = np.array([g["tz"], g["txy"], g["txy"]])
    return np.clip(np.ceil((np.asarray(p, float) - C0) / g["B"] - 0.5).astype(int), 0, np.array(shape) - 1)


def verify(path, fin, g, n_random=1000, seed=7):
    """Compare ReferenceMask (the slabs' C++ reader) with the intended nearest binned voxel (intended_index): random
    voxels, voxels jittered around the mask's boundary, axis ends, and 4 blocks. Raises AssertionError on any mismatch;
    returns a report."""
    fin = np.asarray(fin) != 0
    B, n = g["B"], fin.shape
    FULL = (g["hi_s"] - g["lo_s"], g["n_s"], g["n_s"])
    C0 = np.array([g["tz"], g["txy"], g["txy"]])
    ref = ReferenceMask(str(path), 1, list(FULL))
    res = {"location": str(path), "factors": list(ref.factors), "level_shape": list(ref.level_shape),
           "slice_ratio": float(ref.slice_ratio)}
    assert tuple(ref.factors) == (B, B, B) and ref.slice_ratio == 1 and tuple(ref.level_shape) == n, res

    def lookup(z0, z1, roi):  # roi = (x0, x1, y0, y1)
        m = ref.read(z0, z1, list(roi))
        ones = np.ones((z1 - z0, roi[3] - roi[2], roi[1] - roi[0]), np.float32)
        return to_uint8(ones, 0.0, 1.0, mask=m) != 0

    rng = np.random.default_rng(seed)
    hi = np.array(FULL) - 1
    pts = np.stack([rng.integers(0, s, n_random) for s in FULL], 1)
    bnd = np.argwhere(fin[:, 1:, :] != fin[:, :-1, :])
    if len(bnd):
        sel = bnd[rng.integers(0, len(bnd), n_random)]
        near = np.clip(np.round(sel * B + C0 + rng.uniform(-B, B, (n_random, 3))).astype(int), 0, hi)
        pts = np.concatenate([pts, near])
    Z1, N1, c = FULL[0] - 1, FULL[1] - 1, FULL[1] // 2
    ends = np.array([[0, 0, 0], [Z1, N1, N1], [0, c, c], [Z1, c, c], [1, 1, 1], [8, 8, 9], [9, 9, 10], [max(Z1 - 18, 0), N1, N1]])
    pts = np.concatenate([pts, np.minimum(ends, hi)])
    want = fin[tuple(intended_index(pts, g, n).T)]
    mism = sum(int(lookup(z, z + 1, (x, x + 1, y, y + 1))[0, 0, 0] != w) for (z, y, x), w in zip(pts.tolist(), want))
    res["single_voxel_checks"] = len(pts)
    res["single_voxel_mismatches"] = mism
    zm, N = FULL[0] // 2, FULL[1]
    blocks = []
    for (z0, z1, roi) in [(0, 40, (0, 300, 0, 200)), (zm, zm + 40, (c - 600, c, c - 200, c + 200)),
                          (FULL[0] - 51, FULL[0], (N - 467, N, N - 367, N)), (zm // 2, zm // 2 + 32, (0, N, c - 32, c + 32))]:
        # (clipped to the grid, for a small one)
        z0, z1 = max(z0, 0), min(z1, FULL[0])
        roi = (max(roi[0], 0), min(roi[1], N), max(roi[2], 0), min(roi[3], N))
        if z1 <= z0 or roi[1] <= roi[0] or roi[3] <= roi[2]:
            continue
        got = lookup(z0, z1, roi)
        zz, yy, xx = np.meshgrid(np.arange(z0, z1), np.arange(roi[2], roi[3]), np.arange(roi[0], roi[1]), indexing="ij")
        k = intended_index(np.stack([zz, yy, xx], -1), g, n)
        want = fin[k[..., 0], k[..., 1], k[..., 2]]
        blocks.append({"z": [z0, z1], "roi_x0x1y0y1": list(roi), "voxels": int(want.size), "mismatches": int((got != want).sum())})
    res["blocks"] = blocks
    assert mism == 0 and all(b["mismatches"] == 0 for b in blocks), res
    return res
