"""Which reconstruction should I run my ink model on? Paired per-segment comparison of two prediction maps.

Run the SAME ink model on the SAME segment surfaces rendered from two reconstructions of one scroll
(e.g. the old reconstruction and the new vctomo one) with the normal villa ink inference, then:

    python -m vesuvius.ink_detection.reconstruction_check.compare --pairs pairs.csv --out report/

pairs.csv columns: segment, a, b [, labels] [, valid]
    a, b    prediction maps (2D TIFF, uint8 0-255 or float 0-1) of the same model on the same surface,
            a = reference reconstruction (e.g. old), b = candidate (e.g. vctomo). Same pixel grid.
    labels  optional: ink labels or a probability map on the same grid (> 1 is read as 0-255).
            With labels, ink = labels >= --ink-thr, background = labels <= --bg-thr; AUC per map is reported.
    valid   optional: mask of pixels to use (> 0).

Per segment it reports
    sep_a, sep_b  consensus separation (no labels needed): 4x4-pixel block means; "ink" blocks are in the top 5 %
                  of BOTH maps, "background" blocks in the bottom 50 % of BOTH maps; separation =
                  (mean ink - mean background) / pooled standard deviation, computed on each map.
    auc_a, auc_b  ROC-AUC against the labels (only with labels).
Paired summary over segments: delta = (b - a) / a; verdict "b better" / "a better" only if a two-sided sign test gives
p < --p (default 0.01) AND |median delta| >= --min-change (default 0.05); otherwise "no clear difference".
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
    a = a.astype(np.float64)
    return a / 255.0 if a.max(initial=0) > 1.0 else a


def blocks4(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[0] // 4 * 4, a.shape[1] // 4 * 4
    return a[:h, :w].reshape(h // 4, 4, w // 4, 4)


def consensus_separation(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """Separation of consensus ink vs consensus background blocks, on map a and on map b."""
    va, vb = blocks4(to_unit(a)), blocks4(to_unit(b))
    ok = (va > 0).all(axis=(1, 3)) & (vb > 0).all(axis=(1, 3))
    if valid is not None:
        ok &= blocks4(valid > 0).all(axis=(1, 3))
    out = dict(blocks=int(ok.sum()), ink_blocks=0, bg_blocks=0, sep_a=math.nan, sep_b=math.nan)
    if ok.sum() < 40:
        return out
    ma, mb = va.mean(axis=(1, 3)), vb.mean(axis=(1, 3))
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


def auc(score: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> float:
    """ROC-AUC with ties counted half (rank-sum)."""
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


def verdict(deltas: list[float], p_max: float, min_change: float) -> dict:
    d = np.array([x for x in deltas if not math.isnan(x)])
    nb, nw = int((d > 0).sum()), int((d < 0).sum())
    p = sign_test(nb, nw)
    med = float(np.median(d)) if len(d) else math.nan
    if p < p_max and med >= min_change:
        v = "b better"
    elif p < p_max and med <= -min_change:
        v = "a better"
    else:
        v = "no clear difference"
    return dict(segments=int(len(d)), b_better=nb, b_worse=nw, p=p, median_change=med, verdict=v)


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
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    base = a.pairs.parent
    rows = []
    with open(a.pairs, newline="") as f:
        for r in csv.DictReader(f):
            pa, pb = read_map(base / r["a"]), read_map(base / r["b"])
            lab = read_map(base / r["labels"]) if r.get("labels") else None
            val = read_map(base / r["valid"]) if r.get("valid") else None
            h = min(x.shape[0] for x in (pa, pb, lab, val) if x is not None)
            w = min(x.shape[1] for x in (pa, pb, lab, val) if x is not None)
            if (pa.shape != pb.shape):
                print(f"warning: {r['segment']}: map shapes differ {pa.shape} vs {pb.shape}, cropping to {h}x{w}")
            pa, pb = pa[:h, :w], pb[:h, :w]
            lab = None if lab is None else to_unit(lab[:h, :w]); val = None if val is None else val[:h, :w]
            row = dict(segment=r["segment"], **consensus_separation(pa, pb, val))
            if lab is not None:
                use = (pa > 0) & (pb > 0) & (lab > 0) if val is None else (pa > 0) & (pb > 0) & (val > 0)
                pos, neg = use & (lab >= a.ink_thr), use & (lab <= a.bg_thr)
                row.update(label_ink_px=int(pos.sum()), label_bg_px=int(neg.sum()),
                           auc_a=auc(to_unit(pa), pos, neg), auc_b=auc(to_unit(pb), pos, neg))
            row["delta_sep"] = rel(row["sep_a"], row["sep_b"])
            if "auc_a" in row:
                row["delta_auc"] = rel(row["auc_a"], row["auc_b"])
            rows.append(row)
            print(f"{r['segment']}: sep a {row['sep_a']:.3f} b {row['sep_b']:.3f}"
                  + (f", AUC a {row['auc_a']:.4f} b {row['auc_b']:.4f}" if "auc_a" in row else ""), flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "segment", k))
    with open(a.out / "segments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    summary = dict(pairs=str(a.pairs), p_max=a.p, min_change=a.min_change,
                   separation=verdict([r["delta_sep"] for r in rows], a.p, a.min_change))
    if any("delta_auc" in r for r in rows):
        summary["auc"] = verdict([r.get("delta_auc", math.nan) for r in rows], a.p, a.min_change)
        summary["auc"]["mean_auc_a"] = float(np.nanmean([r.get("auc_a", math.nan) for r in rows]))
        summary["auc"]["mean_auc_b"] = float(np.nanmean([r.get("auc_b", math.nan) for r in rows]))
    json.dump(summary, open(a.out / "summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
