"""Recount calls from the frozen binary maps using only the two public labels.

Requires the separate study records listed in INK.md. --fetch downloads labels only.
"""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from benchmark import benchmark, checked
from ink_score import (
    FULL,
    LABELS,
    checked_records,
    gap,
    labels,
    logits,
    sha,
    write_once,
)
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1] / "results" / "ink"


def rows(name):
    rec = json.loads((ROOT / "ink-receipt.json").read_bytes())
    if sha(ROOT / name) != rec["files"][name]:
        raise ValueError("changed table")
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def pack(source, destination):
    if checked_records(source, FULL) != sha(ROOT / "measured.json"):
        raise ValueError("only original frozen logits")
    summary = rows("ink-summary.csv")
    bits = {}
    for row in summary:
        case = row["case"]
        if case == "both":
            continue
        method = row["method"]
        a = gaussian_filter(logits(source, case, method), 4)
        mask = np.stack([a[gap(i)] >= float(row["threshold"]) for i in range(12)])
        bits[case + "_" + method] = np.packbits(mask, axis=-1)
    f = io.BytesIO()
    np.savez_compressed(f, **bits)
    write_once(destination, f.getvalue())


def agree(a, b):
    for k, v in b.items():
        if int(a[k]) != v:
            raise ValueError(f"{k} changed, expected {a[k]}, got {v}")


def verify(path, fetch=False):
    summary = rows("ink-summary.csv")
    parts = rows("ink-by-gap.csv")
    details = {(v["case"], v["method"], int(v["gap"])): v for v in parts}
    both = {(v["case"], v["method"]): v for v in summary}
    if (
        len(details) != len(parts)
        or len(parts) != 216
        or len(both) != len(summary)
        or len(both) != 27
    ):
        raise ValueError("incomplete results")
    for case, sig in LABELS.items():
        checked(path, benchmark, f"examples/{case}/labels.npz", sig, fetch)
    package = ROOT / "calls.npz"
    if (
        sha(package)
        != "8d5efb54a0e4b541e2a38ca9b7057c0e3d59012206e590281066fb81cd6a7b1e"
    ):
        raise ValueError("changed threshold maps")
    pooled = {name: dict(ink=0, background=0, hits=0, false=0) for name in FULL}
    with np.load(package, allow_pickle=False) as z:
        if set(z.files) != {c + "_" + name for c in LABELS for name in FULL}:
            raise ValueError("missing method")
        for c in LABELS:
            ink, valid = labels(path, c)
            for name in FULL:
                raw = z[c + "_" + name]
                if raw.shape != (12, 256, 32) or raw.dtype != np.uint8:
                    raise ValueError("invalid bit map")
                mask = np.unpackbits(raw, axis=-1).astype(bool)
                total = {k: 0 for k in pooled[name]}
                for i in range(12):
                    sl = gap(i)
                    marks = mask[i] & valid[sl]
                    pos = valid[sl] & ink[sl]
                    neg = valid[sl] & ~ink[sl]
                    v = dict(
                        ink=int(pos.sum()),
                        background=int(neg.sum()),
                        hits=int((marks & pos).sum()),
                        false=int((marks & neg).sum()),
                    )
                    agree(details[c, name, i + 1], v)
                    for k, x in v.items():
                        total[k] += x
                        pooled[name][k] += x
                if total["false"] * 20 > total["background"]:
                    raise ValueError("false-positive budget")
                agree(both[c, name], total)
    for name, row in pooled.items():
        agree(both["both", name], row)
        recall = row["hits"] / row["ink"]
        if recall != float(both["both", name]["recall"]):
            raise ValueError("recall")
        print(f"{name:>10}   {row['hits']:6}  {row['false']:5}  {recall:.6f}")
    print("Verified 216 gap rows and 27 summary counts.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    if not (ROOT / "ink-receipt.json").is_file():
        p.error("recount requires separate study records in results/ink (see INK.md)")
    verify(a.inputs, a.fetch)
