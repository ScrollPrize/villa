"""3D leakage check for segment-level train/test splits within one scroll.

Two different segments of the same scroll can cover the same papyrus in 3D (neighbouring windings that touch,
auto-grown surfaces that run over several windings). A split "by segment" is then not held out.
This tool measures, for every training patch, the smallest 3D distance (scan voxels) to any test surface,
and for every test segment the share of its surface that lies close to training patches.

    python -m vesuvius.ink_detection.reconstruction_check.leakage \
        --scroll PHerc0172 --volume 20241024131838 --train @train.txt --test @test.txt --out leak/

Inputs: tifxyz meshes (x.tif, y.tif, z.tif, meta.json with "scale"), either from the public open-data bucket
(<scroll>/segments/<segment>/mesh/<id>-on-<volume>-*.tifxyz/) or local (--local-meshes DIR/<segment>/, optional mask.tif).
When a segment has several meshes on that volume (e.g. a "-t2" variant), pick one with --mesh-tag.
--train / --test: segment names, comma-separated or @file with one name per line.
Optional --train-tiles / --test-regions: JSON list of {"seg", "y0", "x0", "size"} (or size_y/size_x) in
surface-volume pixels (= mesh grid / scale) to check only the tiles you train on / the areas you evaluate.
Outputs: train_patches.csv, train_per_segment.csv, test_per_segment.csv, summary.json.
Thresholds: S1 = patch size (neighbourhood), S2 = 20 voxels (a +-10-layer stack shares voxels).
Accuracy: meshes are sampled bilinearly every --step-train / --step-test pixels (distance error <= ~0.7 x step).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"


def _get(url: str, tries: int = 6) -> bytes:
    err = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(min(2 ** i, 30))
    raise RuntimeError(f"{url}: {err}")


def _imread(data_or_path):
    import tifffile
    return tifffile.imread(io.BytesIO(data_or_path) if isinstance(data_or_path, bytes) else data_or_path)


def mesh_url(scroll: str, seg: str, volume: str, tag: str | None = None) -> str:
    pre = f"{scroll}/segments/{seg}/mesh/"
    xml = _get(f"{BUCKET}?list-type=2&prefix={pre}&delimiter=/").decode()
    cands = [p for p in re.findall(r"<Prefix>([^<]+)</Prefix>", xml) if p != pre and f"-on-{volume}-" in p]
    if tag:
        cands = [p for p in cands if tag in p]
    if len(cands) != 1:
        raise RuntimeError(f"{seg}: expected 1 tifxyz on volume {volume}" + (f" matching {tag!r}" if tag else "")
                           + f", found {cands}; use --mesh-tag to pick one")
    return BUCKET + cands[0]


def _finish(p: np.ndarray, meta: dict):
    """Invalid vertices (negative or non-finite, as vc_reader's tifxyz) -> -1; scale (x, y in meta.json) -> (y, x)."""
    p = p.astype(np.float32)
    p[~(np.isfinite(p) & (p >= 0)).all(-1)] = -1
    sx, sy = meta["scale"]
    return p, (float(sy), float(sx))


def load_mesh(scroll: str, seg: str, volume: str, cache: Path, local: Path | None, tag: str | None = None):
    if local is not None:
        d = local / seg
        p = np.stack([_imread(d / f"{k}.tif") for k in "xyz"], -1)
        if (d / "mask.tif").exists():
            m = _imread(d / "mask.tif")
            m = m[0] if m.ndim == 3 else m
            (h, w), (fy, fx) = p.shape[:2], (m.shape[0] // p.shape[0], m.shape[1] // p.shape[1])
            if m.shape != (h * fy, w * fx):
                raise ValueError(f"{d / 'mask.tif'}: shape {m.shape} does not match the coordinate grid {(h, w)}")
            p = np.where((m.reshape(h, fy, w, fx) != 0).all((1, 3))[..., None], p, -1)
        return _finish(p, json.loads((d / "meta.json").read_text()))
    f = cache / (re.sub(r"[^\w.-]", "_", "_".join([scroll, seg, volume, tag or ""])) + ".npz")
    if f.exists():
        a = np.load(f)
        return a["p"], tuple(float(v) for v in a["scale"])
    base = mesh_url(scroll, seg, volume, tag)
    p, scale = _finish(np.stack([_imread(_get(base + f"{k}.tif")) for k in "xyz"], -1), json.loads(_get(base + "meta.json")))
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(f, p=p, scale=scale)
    return p, scale


def extent(m: np.ndarray, scale) -> tuple[int, int]:
    sy, sx = np.broadcast_to(scale, 2)
    return int(m.shape[0] / sy), int(m.shape[1] / sx)


def sample(m: np.ndarray, scale, valid: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Surface-volume pixels -> 3D points (bilinear); a point is dropped if any grid neighbour is invalid."""
    sy, sx = np.broadcast_to(scale, 2)
    gy, gx = ys * sy, xs * sx
    valid = ndimage.map_coordinates(valid, [gy, gx], order=1, cval=0) > 0.999
    p = np.stack([ndimage.map_coordinates(m[..., k], [gy, gx], order=1, mode="nearest") for k in range(3)], -1)
    return p[valid]


def grid(y0, y1, x0, x1, step):
    yy, xx = np.meshgrid(np.clip(np.arange(y0, y1, step) + step / 2, y0, y1 - 1),
                         np.clip(np.arange(x0, x1, step) + step / 2, x0, x1 - 1), indexing="ij")
    return yy.ravel(), xx.ravel()


def names(v: str) -> list[str]:
    return [l.strip() for l in open(v[1:]) if l.strip()] if v.startswith("@") else [s for s in v.split(",") if s]


def _write_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["empty"])
        w.writeheader(); w.writerows(rows)


def check(meshes: dict, train: list[str], test: list[str], patch: int = 128, s1: float | None = None, s2: float = 20.0,
          step_train: int = 5, step_test: int = 10, train_tiles=None, test_regions=None):
    """Core check on loaded meshes {name: (points HxWx3 in xyz voxels, scale)}. Returns (patch_rows, train_rows, test_rows, summary)."""
    s1 = s1 or patch
    if set(train) & set(test):
        raise ValueError(f"segments in both train and test: {sorted(set(train) & set(test))}")
    meshes = {s: (m, sc, (m >= 0).all(-1).astype(np.float32)) for s, (m, sc) in meshes.items()}
    tp, empty = [], []
    for s in test:
        m, sc, v = meshes[s]
        boxes = ([(r["y0"], r["x0"], r.get("size_y", r.get("size")), r.get("size_x", r.get("size"))) for r in test_regions if r["seg"] == s]
                 if test_regions is not None else [(0, 0, *extent(m, sc))])
        step = step_train if test_regions is not None else step_test
        pts = [sample(m, sc, v, *grid(y0, y0 + hy, x0, x0 + hx, step)) for (y0, x0, hy, hx) in boxes]
        empty += [dict(seg=s, y0=b[0], x0=b[1], size_y=b[2], size_x=b[3]) for b, p in zip(boxes, pts) if not len(p)]
        tp.append(np.concatenate(pts or [np.empty((0, 3), np.float32)]))
    if not any(len(p) for p in tp):
        raise ValueError("no valid test mesh samples" + (" in --test-regions" if test_regions is not None else "")
                         + "; nothing to measure")
    tl = np.concatenate([np.full(len(p), j) for j, p in enumerate(tp)])
    tree = cKDTree(np.concatenate(tp))
    if train_tiles is None:
        train_tiles = []
        for s in train:
            m, sc, _ = meshes[s]
            hy, hx = extent(m, sc)
            train_tiles.append(dict(seg=s, y0=0, x0=0, size_y=hy, size_x=hx))
    prow, trp = [], []
    for t in train_tiles:
        m, sc, v = meshes[t["seg"]]
        hy, hx = t.get("size_y", t.get("size")), t.get("size_x", t.get("size"))
        for y0 in range(t["y0"], t["y0"] + hy - patch + 1, patch):
            for x0 in range(t["x0"], t["x0"] + hx - patch + 1, patch):
                p = sample(m, sc, v, *grid(y0, y0 + patch, x0, x0 + patch, step_train))
                if not len(p):
                    continue
                d, k = tree.query(p, distance_upper_bound=4 * s1)
                i = int(np.argmin(d))
                prow.append(dict(seg=t["seg"], y0=y0, x0=x0, points=len(p), min_dist=float(d[i]),
                                 nearest_test=test[tl[k[i]]] if np.isfinite(d[i]) else ""))
                trp.append(p)
    per = {}
    for r in prow:
        e = per.setdefault(r["seg"], dict(seg=r["seg"], patches=0, below_S1=0, below_S2=0, min_dist=np.inf))
        e["patches"] += 1; e["below_S1"] += r["min_dist"] < s1; e["below_S2"] += r["min_dist"] < s2
        e["min_dist"] = min(e["min_dist"], r["min_dist"])
    trows = []
    for e in per.values():
        e["share_S1"], e["share_S2"] = e["below_S1"] / e["patches"], e["below_S2"] / e["patches"]
        trows.append(e)
    rtree = cKDTree(np.concatenate(trp)) if trp else None
    test_rows = []
    for s, pts in zip(test, tp):
        if not len(pts) or rtree is None:
            test_rows.append(dict(seg=s, points=len(pts), share_S1=np.nan, share_S2=np.nan, min_dist=np.nan)); continue
        d = rtree.query(pts, distance_upper_bound=4 * s1)[0]
        test_rows.append(dict(seg=s, points=len(d), share_S1=float((d < s1).mean()), share_S2=float((d < s2).mean()), min_dist=float(d.min())))
    n = len(prow)
    summary = dict(patch=patch, S1=s1, S2=s2, train=len(train), test=len(test),
                   test_scope="regions" if test_regions is not None else "whole segments", patches=n,
                   below_S1=sum(r["min_dist"] < s1 for r in prow), below_S2=sum(r["min_dist"] < s2 for r in prow))
    summary["share_S1"] = summary["below_S1"] / n if n else None
    summary["share_S2"] = summary["below_S2"] / n if n else None
    summary["max_test_share_S2"] = max((r["share_S2"] for r in test_rows if not np.isnan(r["share_S2"])), default=None)
    summary["test_without_samples"] = [r["seg"] for r in test_rows if not r["points"]]
    summary["empty_test_areas"] = empty
    return prow, trows, test_rows, summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scroll", required=True)
    ap.add_argument("--volume", required=True, help="volume id in the mesh name (...-on-<volume>-...)")
    ap.add_argument("--train", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--train-tiles"); ap.add_argument("--test-regions")
    ap.add_argument("--patch", type=int, default=128); ap.add_argument("--s1", type=float); ap.add_argument("--s2", type=float, default=20)
    ap.add_argument("--step-train", type=int, default=5); ap.add_argument("--step-test", type=int, default=10)
    ap.add_argument("--mesh-tag", help="substring to pick one mesh when several exist for the volume, e.g. '9.362um.tifxyz'")
    ap.add_argument("--local-meshes", type=Path); ap.add_argument("--cache", type=Path, default=Path("mesh_cache"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    train, test = names(a.train), names(a.test)
    meshes = {s: load_mesh(a.scroll, s, a.volume, a.cache, a.local_meshes, a.mesh_tag) for s in train + test}
    prow, trows, test_rows, summary = check(
        meshes, train, test, a.patch, a.s1, a.s2, a.step_train, a.step_test,
        json.load(open(a.train_tiles)) if a.train_tiles else None, json.load(open(a.test_regions)) if a.test_regions else None)
    summary.update(scroll=a.scroll, volume=a.volume)
    _write_csv(a.out / "train_patches.csv", prow); _write_csv(a.out / "train_per_segment.csv", trows)
    _write_csv(a.out / "test_per_segment.csv", test_rows)
    json.dump(summary, open(a.out / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))
    for r in test_rows:
        print(f"test {r['seg']}: {r['share_S2']:.1%} of its surface within {a.s2:g} voxels of training data (min {r['min_dist']:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
