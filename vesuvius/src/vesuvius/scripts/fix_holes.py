#!/usr/bin/env python3
"""
Fix holes in label volumes using a hole_mask produced by detect_holes.py.

Default method: 2D hole fill per Z slice, applied only where hole_mask is true.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from vc_reader import images
import vc_reader.transforms as A
from vc_reader.geometry import fill_holes, label_components
from scipy import ndimage as ndi
from tqdm import tqdm

try:
    import alphashape
    from shapely.geometry import Polygon, MultiPolygon
    _HAS_ALPHASHAPE = True
except Exception:
    alphashape = None
    Polygon = None
    MultiPolygon = None
    _HAS_ALPHASHAPE = False
try:
    import cv2
    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False

TIFF_EXTS = {".tif", ".tiff"}

# Voxels 26-adjacent to (or in) a mask: dilation by the full 3x3x3 neighbourhood.
_TOUCHING = A.Morphology("dilate", radius=1, footprint="cube")


def _find_label_file(folder: Path, pattern: str) -> Optional[Path]:
    matches = sorted(folder.glob(pattern))
    if not matches:
        return None
    if len(matches) > 1:
        print(f"[WARN] Multiple label matches in {folder}: {matches}. Using {matches[0].name}")
    return matches[0]


def _fix_2d_hole_fill(
    label: np.ndarray,
    hole_mask: np.ndarray,
    *,
    fg_value: int,
    ignore_value: Optional[int],
    mask_dilate: int,
) -> np.ndarray:
    if label.ndim != 3:
        raise ValueError(f"Expected 3D label, got shape {label.shape}")
    if hole_mask.shape != label.shape:
        raise ValueError(f"hole_mask shape {hole_mask.shape} does not match label {label.shape}")

    ignore_mask = (label == ignore_value) if ignore_value is not None else np.zeros(label.shape, dtype=bool)
    label_mask = (label == fg_value) & (~ignore_mask)
    hole_mask = hole_mask.astype(bool)
    if mask_dilate and mask_dilate > 0:
        hole_mask = A.Morphology("dilate", radius=int(mask_dilate), footprint="cross")(hole_mask[None])[0]

    filled = np.zeros_like(label_mask, dtype=bool)
    for z in range(label_mask.shape[0]):
        filled[z] = fill_holes(label_mask[z])

    to_add = filled & hole_mask & (~ignore_mask)

    out = label.copy()
    out[to_add] = fg_value
    # Restore ignore label explicitly to avoid any accidental overwrites.
    if ignore_value is not None:
        out[ignore_mask] = ignore_value
    return out


def _fix_morph_close(
    label: np.ndarray,
    hole_mask: np.ndarray,
    *,
    fg_value: int,
    ignore_value: Optional[int],
    kernel: int,
    mask_dilate: int,
) -> np.ndarray:
    if label.ndim != 3:
        raise ValueError(f"Expected 3D label, got shape {label.shape}")
    if hole_mask.shape != label.shape:
        raise ValueError(f"hole_mask shape {hole_mask.shape} does not match label {label.shape}")
    if kernel < 1:
        raise ValueError("--closing-kernel must be >= 1")


    ignore_mask = (label == ignore_value) if ignore_value is not None else np.zeros(label.shape, dtype=bool)
    label_mask = (label == fg_value) & (~ignore_mask)
    hole_mask = hole_mask.astype(bool)
    if mask_dilate and mask_dilate > 0:
        hole_mask = A.Morphology("dilate", radius=int(mask_dilate), footprint="cross")(hole_mask[None])[0]
    # The six-connected cross iterated `kernel` times.
    closing = A.Morphology("close", radius=kernel, footprint="cross")

    labels_cc, n_cc = label_components(label_mask, connectivity=26)
    if n_cc == 0:
        return label.copy()
    slices = ndi.find_objects(labels_cc)

    out = label.copy()

    for comp_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        comp = (labels_cc[slc] == comp_id)
        if not comp.any():
            continue

        region = hole_mask[slc] & (~ignore_mask[slc])
        if not region.any():
            continue

        closed = closing(comp[None])[0]
        # Only add voxels (do not remove original component)
        proposed = comp | (closed & region)
        added = proposed & (~comp)

        if not added.any():
            continue

        # Skip if this would merge with other components (26-neighborhood adjacency).
        others = label_mask[slc] & (~comp)
        if others.any():
            if np.any(added & _TOUCHING(others[None])[0]):
                print(f"[WARN] Skipping close on component {comp_id}: would merge with neighbor")
                continue

        # Skip if closing would change component connectivity (should remain 1).
        _, n_after = label_components(proposed, connectivity=26)
        if n_after != 1:
            print(f"[WARN] Skipping close on component {comp_id}: connectivity {n_after}")
            continue

        out_slice = out[slc]
        out_slice[added] = fg_value
        out[slc] = out_slice

    if ignore_value is not None:
        out[ignore_mask] = ignore_value
    return out


def _alpha_shape_fill_mask(
    points: np.ndarray,
    shape: Tuple[int, int],
    *,
    alpha: float,
) -> Optional[np.ndarray]:
    if not _HAS_ALPHASHAPE:
        raise ImportError("alphashape is required for alpha-wrap. Install with: pip install alphashape shapely")
    if not _HAS_CV2:
        raise ImportError("opencv-python is required for alpha-wrap rasterization. Install with: pip install opencv-python")
    if points.shape[0] < 4:
        return None
    # Avoid Qhull errors on degenerate (colinear) point sets.
    if np.linalg.matrix_rank(points - points[0]) < 2:
        return None
    try:
        alpha_shape = alphashape.alphashape(points, alpha)
    except Exception as exc:
        print(f"[WARN] Alpha shape computation failed: {exc}")
        return None
    if alpha_shape is None or alpha_shape.is_empty:
        return None

    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)

    def _clip_coords(coords: np.ndarray) -> np.ndarray:
        coords[:, 0] = np.clip(coords[:, 0], 0, w - 1)
        coords[:, 1] = np.clip(coords[:, 1], 0, h - 1)
        return coords.astype(np.int32)

    def _fill_polygon(geom: Polygon) -> None:
        exterior_coords = _clip_coords(np.array(geom.exterior.coords))
        cv2.fillPoly(mask, [exterior_coords], 1)
        for interior in geom.interiors:
            interior_coords = _clip_coords(np.array(interior.coords))
            cv2.fillPoly(mask, [interior_coords], 0)

    if isinstance(alpha_shape, Polygon):
        _fill_polygon(alpha_shape)
    elif isinstance(alpha_shape, MultiPolygon):
        for poly in alpha_shape.geoms:
            _fill_polygon(poly)
    else:
        print(f"[WARN] Unexpected alpha shape geometry: {type(alpha_shape)}")
        return None

    return mask.astype(bool)


def _fix_alpha_wrap(
    label: np.ndarray,
    hole_mask: np.ndarray,
    *,
    fg_value: int,
    ignore_value: Optional[int],
    alpha: float,
    mask_dilate: int,
) -> np.ndarray:
    if label.ndim != 3:
        raise ValueError(f"Expected 3D label, got shape {label.shape}")
    if hole_mask.shape != label.shape:
        raise ValueError(f"hole_mask shape {hole_mask.shape} does not match label {label.shape}")
    if alpha <= 0:
        raise ValueError("--alpha must be > 0")

    ignore_mask = (label == ignore_value) if ignore_value is not None else np.zeros(label.shape, dtype=bool)
    label_mask = (label == fg_value) & (~ignore_mask)
    hole_mask = hole_mask.astype(bool)
    if mask_dilate and mask_dilate > 0:
        hole_mask = A.Morphology("dilate", radius=int(mask_dilate), footprint="cross")(hole_mask[None])[0]

    labels_cc, n_cc = label_components(label_mask, connectivity=26)
    if n_cc == 0:
        return label.copy()
    slices = ndi.find_objects(labels_cc)

    out = label.copy()

    for comp_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        comp = (labels_cc[slc] == comp_id)
        if not comp.any():
            continue

        region = hole_mask[slc] & (~ignore_mask[slc])
        if not np.any(comp & region):
            continue

        added = np.zeros_like(comp, dtype=bool)
        for z in range(comp.shape[0]):
            comp_slice = comp[z]
            if not comp_slice.any():
                continue
            region_slice = region[z]
            points_mask = comp_slice & region_slice
            if points_mask.sum() < 4:
                continue
            y_coords, x_coords = np.where(points_mask)
            points = np.column_stack([x_coords, y_coords])
            alpha_mask = _alpha_shape_fill_mask(points, comp_slice.shape, alpha=alpha)
            if alpha_mask is None:
                continue
            add_slice = alpha_mask & region_slice & (~comp_slice)
            if add_slice.any():
                added[z] = add_slice

        if not added.any():
            continue

        proposed = comp | added

        # Skip if this would merge with other components (26-neighborhood adjacency).
        others = label_mask[slc] & (~comp)
        if others.any():
            if np.any(added & _TOUCHING(others[None])[0]):
                print(f"[WARN] Skipping alpha wrap on component {comp_id}: would merge with neighbor")
                continue

        # Skip if alpha wrap would change component connectivity (should remain 1).
        _, n_after = label_components(proposed, connectivity=26)
        if n_after != 1:
            print(f"[WARN] Skipping alpha wrap on component {comp_id}: connectivity {n_after}")
            continue

        out_slice = out[slc]
        out_slice[added] = fg_value
        out[slc] = out_slice

    if ignore_value is not None:
        out[ignore_mask] = ignore_value
    return out


def _count_components_26(
    label: np.ndarray,
    *,
    fg_value: int,
    ignore_value: Optional[int],
) -> int:
    label_cc = label.copy()
    if ignore_value is not None:
        label_cc[label_cc == ignore_value] = 0
    mask = (label_cc == fg_value).astype(np.uint8)
    _labels, n = label_components(mask, connectivity=26)
    return int(n)


def _list_subfolders(root: Path) -> List[Path]:
    return sorted([p for p in root.iterdir() if p.is_dir()])


def _load_veto(path: Optional[Path]) -> dict:
    """Holes to leave open -> {crop: [(z, y, x), ...]}.

    ``path`` is either a ``crop,center_zyx`` list of holes to keep, or a file with a
    ``verdict`` column (review_holes.py's ``verdicts.csv``) or a ``human_verdict`` column
    (the audit's ``errata.csv``), whose CUT rows only are used. A ``veto.csv`` written by
    review_holes.py must hold the same CUTs as the ``verdicts.csv`` beside it, so a review
    session killed between its two writes stops the repair instead of filling a CUT.
    """
    import csv, json

    def read(p: Path) -> Tuple[set, bool]:
        with open(p, newline="") as f:
            rows = csv.DictReader(f)
            fields = rows.fieldnames or []
            col = "verdict" if "verdict" in fields else ("human_verdict" if "human_verdict" in fields else None)
            cuts = {(r["crop"], tuple(json.loads(r["center_zyx"]))) for r in rows
                    if col is None or r[col].strip().upper() == "CUT"}
        return cuts, col is not None

    out: dict = {}
    if path is None:
        return out
    cuts, has_verdict = read(path)
    sibling = path.parent / "verdicts.csv"
    if not has_verdict and path.name == "veto.csv" and sibling.exists():
        expected, sibling_has_verdict = read(sibling)
        if sibling_has_verdict and expected != cuts:
            raise SystemExit(f"{path} does not match the CUT rows of {sibling} (a review session stopped "
                             f"between its two writes?): pass --veto {sibling} or rerun review_holes.py")
    for crop, center in sorted(cuts):
        out.setdefault(crop, []).append(center)
    return out


def label_holes(hole_mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """26-connected components of a hole mask: (labels, count)."""
    return ndi.label(hole_mask.astype(bool), structure=np.ones((3, 3, 3), bool))


def nearest_components(lbl: np.ndarray, n: int, centers, max_dist: float = 8.0) -> List[int]:
    """For each centre, the id of the component in ``lbl`` whose centre of mass is nearest,
    or 0 when none lies within ``max_dist`` voxels. Shared by the veto here and by
    review_holes.py, which applies one verdict to one hole."""
    if n == 0:
        return [0] * len(centers)
    cents = np.asarray(ndi.center_of_mass(np.ones(lbl.shape, bool), lbl, range(1, n + 1)))
    ids = []
    for c in centers:
        d = np.linalg.norm(cents - np.asarray(c, dtype=float), axis=1)
        k = int(np.argmin(d))
        ids.append(k + 1 if d[k] <= max_dist else 0)
    return ids


def _apply_veto(hole_mask: np.ndarray, centers, max_dist: float = 8.0) -> Tuple[np.ndarray, np.ndarray, int, list]:
    """Split off the 26-connected hole-mask component nearest each vetoed centre (within max_dist voxels).

    Returns (kept_mask, protected_mask, n_vetoed, missed_centres). The protected mask holds the vetoed
    components; the caller must keep those voxels unchanged. Centres with no component within max_dist
    are returned in missed_centres so the caller can report them instead of skipping them silently.
    """
    hole_mask = hole_mask.astype(bool)
    protected = np.zeros_like(hole_mask)
    if not centers:
        return hole_mask, protected, 0, []
    lbl, n = label_holes(hole_mask)
    ids = nearest_components(lbl, n, centers, max_dist)
    drop = sorted({i for i in ids if i})
    missed = [tuple(c) for c, i in zip(centers, ids) if not i]
    if drop:
        protected = np.isin(lbl, drop)
    return hole_mask & ~protected, protected, len(drop), missed


def _process_folder(
    folder: Path,
    *,
    hole_mask_name: str,
    label_glob: str,
    fg_value: int,
    ignore_value: Optional[int],
    suffix: str,
    methods: List[str],
    closing_kernel: int,
    alpha: float,
    iters: int,
    mask_dilate: int,
    veto_centers=None,
) -> Tuple[bool, str]:
    hole_path = folder / hole_mask_name
    if not hole_path.exists():
        return False, f"[WARN] Missing hole mask in {folder}"

    label_path = _find_label_file(folder, label_glob)
    if label_path is None or label_path.suffix.lower() not in TIFF_EXTS:
        return False, f"[WARN] Missing label in {folder} (glob={label_glob})"

    label = images.read(str(label_path))
    hole_mask = images.read(str(hole_path))

    if label.shape != hole_mask.shape:
        return False, f"[WARN] Shape mismatch in {folder}: label {label.shape} vs hole_mask {hole_mask.shape}"

    hole_mask, protected, n_veto, missed = _apply_veto(hole_mask, veto_centers or [])
    # Dilate here, once, so the vetoed voxels can be cut out of the dilated mask; the methods then get
    # mask_dilate=0. Each method dilates the same input mask on every iteration, so this is equivalent.
    if mask_dilate and mask_dilate > 0:
        hole_mask = A.Morphology("dilate", radius=int(mask_dilate), footprint="cross")(hole_mask[None])[0]
    hole_mask = hole_mask & ~protected

    before_n = _count_components_26(
        label,
        fg_value=int(fg_value),
        ignore_value=None if ignore_value is None else int(ignore_value),
    )

    fixed = label
    for _ in range(max(1, int(iters))):
        for method in methods:
            if method == "2d_hole_fill":
                fixed = _fix_2d_hole_fill(
                    fixed,
                    hole_mask,
                    fg_value=int(fg_value),
                    ignore_value=None if ignore_value is None else int(ignore_value),
                    mask_dilate=0,
                )
            elif method == "close":
                fixed = _fix_morph_close(
                    fixed,
                    hole_mask,
                    fg_value=int(fg_value),
                    ignore_value=None if ignore_value is None else int(ignore_value),
                    kernel=int(closing_kernel),
                    mask_dilate=0,
                )
            elif method == "alpha_wrap":
                fixed = _fix_alpha_wrap(
                    fixed,
                    hole_mask,
                    fg_value=int(fg_value),
                    ignore_value=None if ignore_value is None else int(ignore_value),
                    alpha=float(alpha),
                    mask_dilate=0,
                )
            else:
                return False, f"[WARN] Unknown method '{method}' in {folder}"

    if not np.array_equal(fixed[protected], label[protected]):
        return False, f"[ERROR] Vetoed voxels changed in {folder.name}; nothing written"

    after_n = _count_components_26(
        fixed,
        fg_value=int(fg_value),
        ignore_value=None if ignore_value is None else int(ignore_value),
    )

    msg = ""
    if before_n != after_n:
        msg = f"[WARN] Component count changed in {folder.name}: {before_n} -> {after_n}"

    out_name = f"{label_path.stem}_{suffix}{label_path.suffix}"
    out_path = folder / out_name
    images.write_tiff(str(out_path), fixed.astype(label.dtype))
    ok_msg = f"[OK] Wrote {out_path}"
    if n_veto:
        ok_msg = f"[VETO] {n_veto} hole(s) left open in {folder.name} | " + ok_msg
    if missed:
        ok_msg = f"[WARN] {len(missed)} veto centre(s) in {folder.name} matched no hole within 8 voxels: {missed} | " + ok_msg
    if msg:
        ok_msg = msg + " | " + ok_msg
    return True, ok_msg


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Fix holes in label volumes using hole_mask.tif in each subfolder."
    )
    ap.add_argument("--in-dir", type=Path, required=True,
                    help="Root folder containing per-sample subfolders.")
    ap.add_argument("--hole-mask-name", type=str, default="hole_mask.tif",
                    help="Filename of the hole mask inside each subfolder.")
    ap.add_argument("--label-glob", type=str, default="*_surf.tif",
                    help="Glob for label file inside each subfolder (default: *_surf.tif).")
    ap.add_argument("--fg-value", type=int, default=1,
                    help="Foreground label value to fill (default: 1).")
    ap.add_argument("--ignore-value", type=int, default=None,
                    help="Label value to ignore (never filled).")
    ap.add_argument("--method", type=str, action="append", default=None,
                    help=("Fix method(s). Repeatable and order-preserving. "
                          "Choices: 2d_hole_fill, close, alpha_wrap. "
                          "You can also pass a comma-separated list."))
    ap.add_argument("--closing-kernel", type=int, default=2,
                    help="Kernel radius for morphological closing (method=close).")
    ap.add_argument("--alpha", type=float, default=0.005,
                    help="Alpha parameter for alpha shape (method=alpha_wrap).")
    ap.add_argument("--mask-dilate", type=int, default=0,
                    help="Dilate hole_mask by this many iterations before applying fixes.")
    ap.add_argument("--iters", type=int, default=1,
                    help="Number of iterations of the selected method (default: 1).")
    ap.add_argument("--suffix", type=str, default=None,
                    help="Suffix for output file (default depends on method).")
    ap.add_argument("--veto", type=Path, default=None,
                    help="holes to leave open: a crop,center_zyx CSV listing only such holes, or a CSV with a "
                         "verdict or human_verdict column (review_holes.py's verdicts.csv, the audit's errata.csv), "
                         "of which only the CUT rows are used. The hole-mask component nearest each centre, within 8 voxels, "
                         "is protected: its voxels stay unchanged through --mask-dilate, every method and every "
                         "iteration. Centres with no hole within 8 voxels are reported.")
    ap.add_argument("--workers", type=int, default=0,
                    help="Number of parallel workers (0=sequential).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    root = args.in_dir
    if not root.exists():
        raise FileNotFoundError(root)

    subfolders = _list_subfolders(root)
    if not subfolders:
        print(f"No subfolders found under {root}")
        return

    allowed_methods = {"2d_hole_fill", "close", "alpha_wrap"}
    raw_methods = args.method if args.method is not None else ["2d_hole_fill"]
    methods: List[str] = []
    for entry in raw_methods:
        parts = [p.strip() for p in str(entry).split(",") if p.strip()]
        methods.extend(parts)
    if not methods:
        raise ValueError("No methods provided. Use --method 2d_hole_fill (or repeat --method).")
    invalid = sorted({m for m in methods if m not in allowed_methods})
    if invalid:
        raise ValueError(f"Unknown method(s): {', '.join(invalid)}")

    suffix = args.suffix
    if suffix is None:
        tags: List[str] = []
        for method in methods:
            if method == "close":
                tags.append(f"closed_k{int(args.closing_kernel)}")
            elif method == "alpha_wrap":
                alpha_tag = str(args.alpha).replace(".", "p")
                tags.append(f"alpha_wrap_a{alpha_tag}")
            else:
                tags.append("2d_hole_fill")
        suffix = "_".join(tags)
        if int(args.mask_dilate) > 0:
            suffix = f"{suffix}_md{int(args.mask_dilate)}"
        if int(args.iters) > 1:
            suffix = f"{suffix}_x{int(args.iters)}"

    veto = _load_veto(args.veto)

    if args.workers and args.workers > 0:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [
                ex.submit(
                    _process_folder,
                    folder,
                    hole_mask_name=str(args.hole_mask_name),
                    label_glob=str(args.label_glob),
                    fg_value=int(args.fg_value),
                    ignore_value=None if args.ignore_value is None else int(args.ignore_value),
                    suffix=str(suffix),
                    methods=list(methods),
                    closing_kernel=int(args.closing_kernel),
                    alpha=float(args.alpha),
                    iters=int(args.iters),
                    mask_dilate=int(args.mask_dilate),
                    veto_centers=veto.get(folder.name),
                )
                for folder in subfolders
            ]
            for fut in tqdm(futures, total=len(futures), desc="Fixing"):
                ok, msg = fut.result()
                if msg:
                    print(msg)
    else:
        for folder in tqdm(subfolders, desc="Fixing"):
            ok, msg = _process_folder(
                folder,
                hole_mask_name=str(args.hole_mask_name),
                label_glob=str(args.label_glob),
                fg_value=int(args.fg_value),
                ignore_value=None if args.ignore_value is None else int(args.ignore_value),
                suffix=str(suffix),
                methods=list(methods),
                closing_kernel=int(args.closing_kernel),
                alpha=float(args.alpha),
                iters=int(args.iters),
                mask_dilate=int(args.mask_dilate),
                veto_centers=veto.get(folder.name),
            )
            if msg:
                print(msg)


if __name__ == "__main__":
    main()
