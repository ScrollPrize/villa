"""Held-out surface benchmark for 3D ink models: PHerc0841 at 2.403 um and at 9.366 um.

The organisers' human ink labels for PHerc0841 cover one patch through three overlapping segments, drawn on the
2.403 um canvas. No released reader lists PHerc0841 in its training data, and the scroll is not one of the 3D Ink
Detection Prize's reserved scrolls, so it can score a 3D model on a scroll it has not seen, in both scans of that
scroll:

* Evaluation points are the 2.403 um mesh grid points (one per 48 um) where both the supervision and the validation
  masks are set (inkbench's ``p0841`` ``human_strict_exact`` region); the class is the ink label there.
* Each point is carried to the segment's 9.366 um mesh with inkbench's canvas map (``canvasmap.py``; the rule is by
  C. Thomas and S. Chicoineau): the two meshes share a source through a half-cell grid resample, and each render
  centres its canvas on the grid. The 9.366 um point is bilinear in that mesh grid, so both scans are scored on the
  same physical points, up to the residual of the scan-to-scan registration.
* A 3D model reads ink in CT voxels, while a 2D reader sees a stack of layers around the surface. The model is
  therefore read at the mesh point and at offsets along the mesh normal (about 0.4 of the ~90 um sheet spacing either
  side), and the band maximum is scored as well as the point. No labels are used to choose an offset.
* AUC is computed per segment, and the mean over the three segments is reported (as inkbench does). The segments
  overlap, so they are three meshes of one patch rather than three independent samples.

By default the points are restricted to six 5 mm tiles (104 x 104 mesh cells, ``DEFAULT_TILES``: 60,213 strict
points; the model's windows read about 12 GB of the 2.403 um scan and 1.2 GB of the 9.366 um scan); ``--tiles all``
scores every strict point of the three segments (about 26 GB and 2.2 GB), and ``--tiles PATH`` reads a JSON
``{"<segment>": [[y, x], ...]}``. ``--reference-dir`` adds a 2D reader's prediction images (one ``<segment>.tif`` per
segment on its 9.366 um render canvas) to the same table.

    python -m vesuvius.ink_detection.stos.surface_benchmark --checkpoint stos-25.57m-linear-fs4.pt --out scores.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841"
SCANS = {
    "2.403um": ("20260319124803", f"{BUCKET}/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr"),
    "9.366um": ("20250821151531", f"{BUCKET}/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr"),
}
SEGMENTS = (
    "20260220213127-w00",
    "20260220214732-auto_grown_20260220144552896",
    "20260221022814-auto_grown_20260220174252405",
)
LABELS = "ink-labels/2.403um-volume-20260319124803/20260918"
OFFSETS = {"2.403um": tuple(range(-16, 17, 4)), "9.366um": tuple(range(-4, 5))}
TILE = 104
# Six non-overlapping 5 mm tiles (top-left mesh index) with >= 70 % strict points and an ink fraction of 0.12-0.45.
DEFAULT_TILES = {
    "20260220213127-w00": [[312, 624], [416, 624], [520, 520]],
    "20260220214732-auto_grown_20260220144552896": [[520, 312], [156, 416]],
    "20260221022814-auto_grown_20260220174252405": [[208, 468]],
}


def _download(url: str, dest: Path) -> Path:
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url) as response, open(tmp, "wb") as f:
            f.write(response.read())
        tmp.replace(dest)
    return dest


def fetch_mesh(segment: str, scan: str, cache_dir: Path) -> Path:
    """Download a segment's published mesh on one scan (a few MB) and return its local directory."""
    stamp = segment.split("-")[0]
    volume_id = SCANS[scan][0]
    out = cache_dir / segment / f"mesh_{scan}.tifxyz"
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        _download(f"{BUCKET}/segments/{segment}/mesh/{stamp}-on-{volume_id}-{scan}.tifxyz/{name}", out / name)
    return out


def read_mesh(location: str | Path) -> tuple[np.ndarray, float]:
    """Mesh grid as (H, W, 3) xyz in the scan's level-0 voxels, NaN where undefined, and its grid scale."""
    from vc_reader import tifxyz

    surface = tifxyz.read(str(location), mask=False)
    xyz_HW3 = np.asarray(surface.xyz, dtype=np.float64).copy()
    xyz_HW3[~np.asarray(surface.valid, dtype=bool)] = np.nan
    return xyz_HW3, float(surface.scale[0])


def bilinear(grid_HWC: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    """Sample a grid at fractional (fy, fx); NaN outside it or where any of the four neighbours is NaN."""
    H, W = grid_HWC.shape[:2]
    y0 = np.floor(fy).astype(np.int64)
    x0 = np.floor(fx).astype(np.int64)
    inside = (y0 >= 0) & (x0 >= 0) & (y0 + 1 < H) & (x0 + 1 < W)
    y0 = np.clip(y0, 0, H - 2)
    x0 = np.clip(x0, 0, W - 2)
    wy = (fy - y0)[..., None]
    wx = (fx - x0)[..., None]
    out = (
        grid_HWC[y0, x0] * (1 - wy) * (1 - wx)
        + grid_HWC[y0 + 1, x0] * wy * (1 - wx)
        + grid_HWC[y0, x0 + 1] * (1 - wy) * wx
        + grid_HWC[y0 + 1, x0 + 1] * wy * wx
    )
    out[~inside] = np.nan
    return out


def normals(xyz_HW3: np.ndarray) -> np.ndarray:
    """Unit normals of a mesh grid from central differences along its two axes; NaN next to undefined points."""
    n_HW3 = np.cross(np.gradient(xyz_HW3, axis=1), np.gradient(xyz_HW3, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return n_HW3 / np.linalg.norm(n_HW3, axis=-1, keepdims=True)


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney ROC AUC with ties counted as one half."""
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    values = np.concatenate([pos, neg])
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


@dataclass
class SegmentPoints:
    segment: str
    xyz: dict[str, np.ndarray]  # scan -> (H, W, 3) xyz in that scan's level-0 voxels, NaN where undefined
    ink: np.ndarray  # (H, W) bool
    strict: np.ndarray  # (H, W) bool: supervision and validation, defined on both scans
    render_yx: np.ndarray  # (H, W, 2) position on the 9.366 um render canvas


def segment_points(segment: str, cache_dir: Path, labels: dict[str, np.ndarray] | None = None) -> SegmentPoints:
    """Evaluation points of one labelled segment on both scans."""
    xyz24, scale24 = read_mesh(fetch_mesh(segment, "2.403um", cache_dir))
    xyz9, scale9 = read_mesh(fetch_mesh(segment, "9.366um", cache_dir))
    if labels is None:
        from vc_reader.reader import open_node

        labels = {
            k: np.asarray(open_node(f"{BUCKET}/segments/{segment}/{LABELS}/{k}.zarr/0")[:]) > 0
            for k in ("inklabels", "supervision", "validation")
        }
    Hc, Wc = labels["inklabels"].shape
    H, W = xyz24.shape[:2]
    H9, W9 = xyz9.shape[:2]
    iy, ix = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    cy = np.clip(np.rint(iy / scale24).astype(np.int64), 0, Hc - 1)
    cx = np.clip(np.rint(ix / scale24).astype(np.int64), 0, Wc - 1)
    # The meshes share a source through a half-cell grid resample, and renders centre the canvas on the grid
    # (inkbench canvasmap.py); plain index scaling lands ~8 px off on the 9.366 um canvas.
    g9y, g9x = (iy + 0.5) * (H9 / H) - 0.5, (ix + 0.5) * (W9 / W) - 0.5
    c9y = (g9y - H9 / 2) / scale9 + round(H9 / scale9) / 2 - 0.5
    c9x = (g9x - W9 / 2) / scale9 + round(W9 / scale9) / 2 - 0.5
    xyz9_on24 = bilinear(xyz9, g9y, g9x)
    defined = np.isfinite(xyz24).all(-1) & np.isfinite(xyz9_on24).all(-1)
    strict = labels["supervision"][cy, cx] & labels["validation"][cy, cx] & defined
    return SegmentPoints(
        segment=segment,
        xyz={"2.403um": xyz24, "9.366um": xyz9_on24},
        ink=labels["inklabels"][cy, cx],
        strict=strict,
        render_yx=np.stack([c9y, c9x], axis=-1),
    )


def tile_mask(shape: tuple[int, int], tiles: list[tuple[int, int]]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for y, x in tiles:
        mask[y : y + TILE, x : x + TILE] = True
    return mask


def predict_band(
    model,
    volume,
    xyz_HW3: np.ndarray,
    normal_HW3: np.ndarray,
    points_HW: np.ndarray,
    offsets: tuple[int, ...],
    *,
    batch_size: int,
    step: int,
    device: torch.device,
    use_autocast: bool,
    workdir: Path,
) -> np.ndarray:
    """The model's ink probability at each point shifted by each offset (voxels) along the normal: (O, H, W)."""
    from vc_reader import tifxyz

    from vesuvius.ink_detection.stos.infer import infer_surface

    out = []
    for offset in offsets:
        shifted_HW3 = np.where(points_HW[..., None], xyz_HW3 + offset * normal_HW3, -1.0).astype(np.float32)
        surf_dir = workdir / f"offset{offset:+03d}.tifxyz"
        tifxyz.write(str(surf_dir), tifxyz.Surface(shifted_HW3, scale=(1.0, 1.0)), overwrite=True, mask=False)
        out.append(
            infer_surface(
                model,
                volume,
                surf_dir,
                scale=1.0,
                batch_size=batch_size,
                step=step,
                device=device,
                use_autocast=use_autocast,
            )
        )
    return np.stack(out)


def score_segment(
    ink_HW: np.ndarray, points_HW: np.ndarray, predictions: dict[str, np.ndarray]
) -> dict[str, float | int]:
    """AUC of each (H, W) prediction on the points every prediction defines."""
    ok = points_HW.copy()
    for pred in predictions.values():
        ok &= np.isfinite(pred)
    row: dict[str, float | int] = {
        "points": int(ok.sum()),
        "ink_fraction": float(ink_HW[ok].mean()) if ok.any() else 0.0,
    }
    for name, pred in predictions.items():
        row[name] = roc_auc(pred[ok & ink_HW], pred[ok & ~ink_HW])
    return row


def _open(location: str, cache_dir: str | None, cache_max_gb: float | None):
    from vesuvius.ink_detection.stos.data import try_open_raw_zarr
    from vesuvius.ink_detection.volume_io import open_volume

    volume = try_open_raw_zarr(location, 0)
    if volume is None:
        volume = open_volume(location, 0, cache_dir=cache_dir, cache_max_gb=cache_max_gb)
    return volume


def _check_classes(what: str, points_HW: np.ndarray, ink_HW: np.ndarray) -> None:
    n_points, n_ink = int(points_HW.sum()), int((points_HW & ink_HW).sum())
    if n_ink == 0 or n_ink == n_points:
        raise ValueError(f"{what}: {n_points} points, {n_ink} ink; AUC needs both classes")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--weights", choices=("teacher", "student"), default="teacher")
    p.add_argument("--out", type=Path, required=True, help="JSON scores")
    p.add_argument("--segments", nargs="+", default=list(SEGMENTS))
    p.add_argument("--scans", nargs="+", choices=tuple(SCANS), default=list(SCANS))
    p.add_argument("--tiles", default="default", help='"default", "all", or a JSON {"<segment>": [[y, x], ...]}')
    p.add_argument("--volume", action="append", default=[], metavar="SCAN=PATH", help="local copy of a scan")
    p.add_argument("--reference-dir", type=Path, default=None, help="<segment>.tif 2D predictions, 9.366 um canvas")
    p.add_argument("--reference-name", default="reference")
    p.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "stos_surface_benchmark")
    p.add_argument("--volume-cache-dir", type=str, default=None)
    p.add_argument("--volume-cache-max-gb", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    from vesuvius.ink_detection.stos.model import load_checkpoint

    args = parse_args(argv)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.checkpoint, weights=args.weights, device=device)
    model.eval()
    step = model.config.view_side // 2 if args.step is None else int(args.step)
    use_autocast = device.type == "cuda" and args.precision == "bfloat16"
    locations = {scan: url for scan, (_, url) in SCANS.items()}
    for item in args.volume:
        scan, _, path = item.partition("=")
        if scan not in SCANS or not path:
            raise ValueError(f"--volume {item}: expected one of {tuple(SCANS)}=PATH")
        locations[scan] = path
    volumes = {scan: _open(locations[scan], args.volume_cache_dir, args.volume_cache_max_gb) for scan in args.scans}
    if args.tiles == "default":
        tiles = DEFAULT_TILES
    elif args.tiles == "all":
        tiles = None
    else:
        tiles = json.loads(Path(args.tiles).read_text())

    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        for segment in args.segments:
            pts = segment_points(segment, args.cache_dir)
            points = pts.strict
            if tiles is not None:
                points = points & tile_mask(points.shape, [tuple(t) for t in tiles.get(segment, [])])
            _check_classes(segment, points, pts.ink)
            predictions: dict[str, np.ndarray] = {}
            per_offset: dict[str, dict[int, np.ndarray]] = {}
            for scan in args.scans:
                xyz = pts.xyz[scan]
                normal = normals(xyz)
                scan_points = points & np.isfinite(normal).all(-1)
                band = predict_band(
                    model,
                    volumes[scan],
                    xyz,
                    normal,
                    scan_points,
                    OFFSETS[scan],
                    batch_size=args.batch_size,
                    step=step,
                    device=device,
                    use_autocast=use_autocast,
                    workdir=Path(tmp),
                )
                predictions[f"{scan} at point"] = band[OFFSETS[scan].index(0)]
                predictions[f"{scan} band max"] = band.max(axis=0)
                per_offset[scan] = dict(zip(OFFSETS[scan], band))
            if args.reference_dir is not None:
                import tifffile

                ref = tifffile.imread(args.reference_dir / f"{segment}.tif").astype(np.float32)
                ry = np.clip(np.rint(pts.render_yx[..., 0]).astype(np.int64), 0, ref.shape[0] - 1)
                rx = np.clip(np.rint(pts.render_yx[..., 1]).astype(np.int64), 0, ref.shape[1] - 1)
                sampled = ref[ry, rx]
                predictions[args.reference_name] = np.where(sampled >= 0, sampled, np.nan)
            row = score_segment(pts.ink, points, predictions)
            ok = points.copy()
            for pred in predictions.values():
                ok &= np.isfinite(pred)
            _check_classes(f"{segment} (points every prediction defines)", ok, pts.ink)
            row["per_offset"] = {
                scan: {str(o): roc_auc(p[ok & pts.ink], p[ok & ~pts.ink]) for o, p in band_maps.items()}
                for scan, band_maps in per_offset.items()
            }
            rows[segment] = row
            shown = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "per_offset"}
            print(segment, shown)

    names = [k for k in next(iter(rows.values())) if k not in ("points", "ink_fraction", "per_offset")]
    mean = {name: float(np.mean([r[name] for r in rows.values()])) for name in names}
    result = {
        "checkpoint": {"path": str(args.checkpoint), "sha256": _sha256(args.checkpoint), "weights": args.weights},
        "offsets_voxels": {scan: list(OFFSETS[scan]) for scan in args.scans},
        "tiles": tiles,
        "segments": rows,
        "mean_over_segments": mean,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, allow_nan=False))
    print("mean over segments:", {k: round(v, 3) for k, v in mean.items()})


if __name__ == "__main__":
    main()
