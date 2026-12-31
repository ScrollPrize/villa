"""Which reconstruction should I run my ink model on? Paired per-segment comparison of two prediction maps.

Run the SAME ink model on the SAME segment surfaces rendered from two reconstructions of one scroll
(e.g. the old reconstruction and the new vctomo one) with the normal villa ink inference, then:

    python -m vesuvius.ink_detection.reconstruction_check.compare --pairs pairs.csv --out report/

pairs.csv columns: segment, a, b [, labels] [, valid]
    a, b    prediction maps (2D TIFF, uint8 0-255 or float 0-1) of the same model on the same surface,
            a = reference reconstruction (e.g. old), b = candidate (e.g. vctomo). Same pixel grid.
    labels  optional: labels or a probability map on the same grid, TIFF or .npy, 0-1 or 0-255 (> 1 is read as 0-255).
            ink = label >= --ink-thr, background = label <= --bg-thr; label value 0 means "ignore" by default,
            so encode e.g. 255 = ink, 1 = background, 0 = unlabeled. For plain binary labels (0 = background) pass
            --zero-is-background. AUC per map is reported.
    valid   optional: mask of pixels to use (> 0). Without it, pixels where either map is 0 are left out
            (villa inference writes 0 outside the surface, but also for probabilities < 1/255).
Maps: 2D TIFF or .npy; uint8 0-255 or float 0-1. Paths are relative to the CSV (../other_dir/x.tif and absolute paths work).
Memory: about 20 bytes per pixel of the largest segment (a 200 Mpx segment needs ~4 GB).

Per segment it reports
    sep_a, sep_b  consensus separation (no labels needed): 4x4-pixel block means; "ink" blocks are in the top 5 %
                  of BOTH maps, "background" blocks in the bottom 50 % of BOTH maps; separation =
                  (mean ink - mean background) / pooled standard deviation, computed on each map.
    auc_a, auc_b  ROC-AUC against the labels (only with labels).
Paired summary over segments: delta = (b - a) / a; verdict "b better" / "a better" only if a two-sided sign test gives
p < --p (default 0.01) AND |median delta| >= --min-change (default 0.05); "insufficient data" if fewer segments
have a usable value than a verdict needs; otherwise "no clear difference" (inconclusive, not evidence of equality).
Fix the thresholds before you look at the numbers.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def read_map(path: str | Path) -> np.ndarray:
    path = str(path)
    if path.endswith(".npy"):
        a = np.load(path)
    else:
        try:
            import tifffile
            a = tifffile.imread(path)
        except ImportError:  # pragma: no cover - models extra has OpenCV
            import cv2
            a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"{path}: expected a 2D map, got shape {a.shape}")
    return a


def to_unit(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return a / np.float32(255.0) if a.max(initial=0) > 1.0 else a


def to_levels(a: np.ndarray) -> np.ndarray:
    """Scores as integer levels for the histogram AUC: uint8 maps unchanged (exact), float 0-1 maps -> 0..65535."""
    if a.dtype == np.uint8:
        return a
    u = to_unit(a)
    return np.clip(np.rint(u * 65535), 0, 65535).astype(np.uint16)


def blocks4(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[0] // 4 * 4, a.shape[1] // 4 * 4
    return a[:h, :w].reshape(h // 4, 4, w // 4, 4)


def consensus_separation(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """Separation of consensus ink vs consensus background blocks, on map a and on map b."""
    va, vb = blocks4(a), blocks4(b)  # raw values: separation is scale-invariant (a and b come from the same model)
    if valid is None:
        ok = (va > 0).all(axis=(1, 3)) & (vb > 0).all(axis=(1, 3))
    else:
        ok = blocks4(valid > 0).all(axis=(1, 3))
    out = dict(blocks=int(ok.sum()), ink_blocks=0, bg_blocks=0, sep_a=math.nan, sep_b=math.nan)
    if ok.sum() < 40:
        return out
    ma, mb = va.mean(axis=(1, 3), dtype=np.float64), vb.mean(axis=(1, 3), dtype=np.float64)
    ink = ok & (ma >= np.percentile(ma[ok], 95)) & (mb >= np.percentile(mb[ok], 95))
    bg = ok & (ma <= np.percentile(ma[ok], 50)) & (mb <= np.percentile(mb[ok], 50))
    out.update(ink_blocks=int(ink.sum()), bg_blocks=int(bg.sum()))
    for tag, m in (("a", ma), ("b", mb)):
        x, y = m[ink], m[bg]
        if len(x) < 2 or len(y) < 2:
            continue
        sp = math.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
        out[f"sep_{tag}"] = float((x.mean() - y.mean()) / sp) if sp > 0 else math.nan
    return out


def auc_levels(levels: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> float:
    """ROC-AUC on integer score levels via histograms (ties count half); exact for integer scores, low memory."""
    n = int(levels.max(initial=0)) + 1
    hp = np.bincount(levels[positive].ravel(), minlength=n).astype(np.float64)
    hn = np.bincount(levels[negative].ravel(), minlength=n).astype(np.float64)
    if hp.sum() == 0 or hn.sum() == 0:
        return math.nan
    below = np.cumsum(hn) - hn
    return float((hp * (below + 0.5 * hn)).sum() / (hp.sum() * hn.sum()))


def auc(score: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> float:
    """ROC-AUC with ties counted half (rank-sum on the exact values; reference implementation for small inputs)."""
    s = np.concatenate([score[positive], score[negative]]).astype(np.float64)
    y = np.concatenate([np.ones(int(positive.sum()), bool), np.zeros(int(negative.sum()), bool)])
    if y.all() or not y.any():
        return math.nan
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    # average ranks for ties
    edges = np.flatnonzero(np.diff(ss)) + 1
    starts = np.concatenate([[0], edges]); ends = np.concatenate([edges, [len(ss)]])
    for i, j in zip(starts, ends):
        ranks[order[i:j]] = (i + j - 1) / 2 + 1
    npos, nneg = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def sign_test(n_better: int, n_worse: int) -> float:
    n = n_better + n_worse
    if n == 0:
        return 1.0
    k = min(n_better, n_worse)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def min_segments(p_max: float) -> int:
    return next(n for n in range(1, 60) if sign_test(n, 0) < p_max)


def verdict(deltas: list[float], p_max: float, min_change: float) -> dict:
    d = np.array([x for x in deltas if not math.isnan(x)])
    nb, nw = int((d > 0).sum()), int((d < 0).sum())
    p = sign_test(nb, nw)
    med = float(np.median(d)) if len(d) else None
    if len(d) < min_segments(p_max):
        v = "insufficient data"
    elif p < p_max and med >= min_change:
        v = "b better"
    elif p < p_max and med <= -min_change:
        v = "a better"
    else:
        v = "no clear difference"
    return dict(segments=int(len(d)), b_better=nb, b_worse=nw, p=p, median_change=med, verdict=v)


def grid_of(path: Path):
    """Pixel grid of a villa ink inference ROI output (its .roi.json sidecar), None for a map without one."""
    p = Path(str(path) + ".roi.json")
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    return str(m.get("input_resolution")), tuple(m.get("parent_shape_yx") or ()), tuple(m["roi_row_start_stop_col_start_stop"])


def rel(a: float, b: float) -> float:
    return (b - a) / a if a and not math.isnan(a) and not math.isnan(b) else math.nan


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ink-thr", type=float, default=0.5)
    ap.add_argument("--bg-thr", type=float, default=0.3)
    ap.add_argument("--p", type=float, default=0.01)
    ap.add_argument("--min-change", type=float, default=0.05)
    ap.add_argument("--zero-is-background", action="store_true", help="label value 0 = background (default: 0 = ignore)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    base = a.pairs.parent
    rows = []
    with open(a.pairs, newline="") as f:
        for r in csv.DictReader(f):
            pa, pb = read_map(base / r["a"]), read_map(base / r["b"])
            lab = read_map(base / r["labels"]) if r.get("labels") else None
            val = read_map(base / r["valid"]) if r.get("valid") else None
            shapes = [x.shape for x in (pa, pb, lab, val) if x is not None]
            grids = [grid_of(base / r[k]) for k in ("a", "b", "labels", "valid") if r.get(k)]
            if len(set(shapes)) > 1 or grids[0] != grids[1] or len({g for g in grids if g is not None}) > 1:
                raise ValueError(f"{r['segment']}: maps are not on the same pixel grid (shapes {shapes}, ROI grids {grids})")
            lab = None if lab is None else to_unit(lab)
            if lab is not None and a.zero_is_background:
                lab = np.where(lab == 0, np.float32(min(a.bg_thr, 1e-6)) if a.bg_thr > 0 else np.float32(0), lab)
            row = dict(segment=r["segment"], **consensus_separation(pa, pb, val))
            if lab is not None:
                use = (lab > 0) & ((pa > 0) & (pb > 0) if val is None else val > 0)
                pos, neg = use & (lab >= a.ink_thr), use & (lab <= a.bg_thr)
                if not pos.any() or not neg.any():
                    print(f"WARNING: {r['segment']}: {int(pos.sum())} ink / {int(neg.sum())} background label pixels - AUC undefined. "
                          "Check the label encoding (0 = ignore unless --zero-is-background).")
                row.update(label_ink_px=int(pos.sum()), label_bg_px=int(neg.sum()),
                           auc_a=auc_levels(to_levels(pa), pos, neg), auc_b=auc_levels(to_levels(pb), pos, neg))
            row["delta_sep"] = rel(row["sep_a"], row["sep_b"])
            if "auc_a" in row:
                row["delta_auc"] = rel(row["auc_a"], row["auc_b"])
            rows.append(row)
            print(f"{r['segment']}: sep a {row['sep_a']:.3f} b {row['sep_b']:.3f}"
                  + (f", AUC a {row['auc_a']:.4f} b {row['auc_b']:.4f}" if "auc_a" in row else ""), flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "segment", k))
    with open(a.out / "segments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    n_min = min_segments(a.p)
    if len(rows) < n_min:
        print(f"WARNING: {len(rows)} segments; with p < {a.p} a verdict needs at least {n_min} segments that all agree, "
              "so the result will always be 'insufficient data'.")
    summary = dict(pairs=str(a.pairs), p_max=a.p, min_change=a.min_change, min_segments_for_verdict=n_min,
                   separation=verdict([r["delta_sep"] for r in rows], a.p, a.min_change))
    if any("delta_auc" in r for r in rows):
        summary["auc"] = verdict([r.get("delta_auc", math.nan) for r in rows], a.p, a.min_change)
        for k in ("auc_a", "auc_b"):
            v = [r[k] for r in rows if not math.isnan(r.get(k, math.nan))]
            summary["auc"][f"mean_{k}"] = float(np.mean(v)) if v else None
    json.dump(summary, open(a.out / "summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
