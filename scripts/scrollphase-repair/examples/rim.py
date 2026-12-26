"""Exploratory test following the locked PHerc. 1447 results. No ink-informed fitting."""

import argparse
from pathlib import Path

import numpy as np
from ink_score import FULL, LABELS, checked_records, labels, logits, score, table
from scipy.ndimage import gaussian_filter


def transform(x):
    half = np.abs(np.arange(384) - 191.5)
    radius = np.maximum(half[:, None], half[None, :])
    ref = x[(radius < 168) & (radius >= 144)].astype("d")
    if ref.shape != (336**2 - 288**2,) or not np.isfinite(ref).all():
        raise ValueError("bad reference")
    a, b = np.percentile(ref, [10, 50])
    shifted = (x.astype("d") - b) / max(0.05, b - a)
    order = np.sort(ref)
    rank = (np.searchsorted(order, x, "left") + np.searchsorted(order, x, "right")) / (
        2 * len(order)
    )
    return shifted, rank


def trial(layers, base, dest):
    checked_records(layers, FULL)
    report = []
    for case in LABELS:
        ink, valid = labels(base, case)
        for key in FULL:
            original = gaussian_filter(logits(layers, case, key), 4)
            adjusted = np.zeros_like(original, "d")
            rank = np.zeros_like(adjusted)
            for j, k in np.ndindex(3, 4):
                sl = np.s_[384 * j : 384 * (j + 1), 384 * k : 384 * (k + 1)]
                adjusted[sl], rank[sl] = transform(original[sl])
            for label, values in [
                ("as_measured", original),
                ("lower_spread", adjusted),
                ("rim_rank", rank),
            ]:
                m = score(values[valid], ink[valid])
                report.append(dict(case=case, method=key, scale=label, **m))
                print(
                    case,
                    key,
                    label,
                    m["hits"],
                    m["false"],
                    round(m["recall"], 5),
                    round(m["ap"], 5),
                    flush=True,
                )
    table(dest / "rim.csv", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["layers", "benchmark", "output"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    trial(a.layers, a.benchmark, a.output)
