"""Score frozen PHerc. 1447 detector tiles with the public benchmark convention.

Coordinates are level-zero render pixels. Input arrays are unsmoothed logits.
This stage does not change the fitted surfaces or run any model.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

LABELS = {
    "w058": "65da1641d03c068bd2afa12f21578bdda092ade4081acbe358580b2c7beb2704",
    "w060": "9f5a57801380d17c09dc94a96faa847a72ed0722b0c84a43395d5ecf54195972",
}
PRIMARY = ("villa", "guided", "published", "transport")
FULL = (
    "harmonic",
    "villa",
    "guided",
    "published",
    "plate",
    "collar",
    "transport",
    "motion",
    "ridge",
)
SHAPE = (1152, 1536)


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
        return h.hexdigest()


def write_once(path, blob):
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError(f"Different result already exists at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(blob)


def table(path, records):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    write_once(path, f.getvalue().encode())


def score(values, truth):
    """Use only whole tied groups at or under the false-positive budget."""
    if values.ndim != 1 or truth.shape != values.shape or not np.isfinite(values).all():
        raise ValueError("Expected finite aligned vectors")
    if truth.dtype != np.bool_:
        raise ValueError("Expected a binary label mask")
    positives = int(truth.sum())
    negatives = len(truth) - positives
    cells = dict(
        ink=positives,
        background=negatives,
        hits=None,
        false=None,
        recall=None,
        ap=None,
        threshold=None,
    )
    if min(positives, negatives) == 0:
        return cells
    order = np.argsort(-values, kind="stable")
    s = values[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    tp = truth[order].cumsum()[ends]
    fp = ends + 1 - tp
    good = np.flatnonzero(20 * fp <= negatives)
    k = good[-1] if len(good) else None
    hits = int(tp[k]) if k is not None else 0
    false = int(fp[k]) if k is not None else 0
    ap = float((np.diff(np.r_[0, tp]) * (tp / (ends + 1))).sum() / positives)
    cells.update(
        hits=hits,
        false=false,
        recall=hits / positives,
        ap=ap,
        threshold=float(s[ends[k]]) if k is not None else None,
    )
    return cells


def gap(i):
    if i < 0 or i >= 12:
        raise ValueError("gap ID")
    y, x = divmod(i, 4)
    return np.s_[y * 384 + 64 : y * 384 + 320, x * 384 + 64 : x * 384 + 320]


def labels(root, case):
    path = root / "examples" / case / "labels.npz"
    if sha(path) != LABELS[case]:
        raise ValueError("Reference files do not match the published version")
    with np.load(path, allow_pickle=False) as z:
        ink = z["ink"].astype(bool)
        valid = z["certainty"].astype(bool)
    if ink.shape != SHAPE or valid.shape != SHAPE:
        raise ValueError("Unexpected labels")
    region = np.zeros(SHAPE, dtype=bool)
    for i in range(12):
        region[gap(i)] = True
    return ink, valid & region


def checked_records(root, methods):
    path = root / "measured.json"
    receipt = json.loads(path.read_bytes())
    records = receipt["records"]
    if set(records) != {f"{g}-{i:02d}" for g in LABELS for i in range(12)}:
        raise ValueError("Expected all 24 cases before accessing labels")
    if (
        receipt["reader"]
        != "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"
    ):
        raise ValueError("Unexpected Reader V3 weights")
    for tag, digest in records.items():
        p = root / tag / "tile.json"
        if sha(p) != digest:
            raise ValueError("Changed tile receipt")
        d = json.loads(p.read_bytes())
        if (
            f"{d['case']}-{d['i']:02d}" != tag
            or d["reader"] != receipt["reader"]
            or d["locked"] != receipt["seal"]
        ):
            raise ValueError(tag)
        for method in methods:
            q = root / tag / (method + ".npz")
            if sha(q) != d["models"][method]["sha"]:
                raise ValueError(f"Changed {tag} {method}")
    return sha(path)


def logits(root, case, method):
    a = np.empty(SHAPE, "f4")
    for i in range(12):
        y, x = divmod(i, 4)
        p = root / f"{case}-{i:02d}" / (method + ".npz")
        with np.load(p, allow_pickle=False) as z:
            t = z["logits"]
        if t.shape != (384, 384) or t.dtype != a.dtype or not np.isfinite(t).all():
            raise ValueError(f"Unexpected tile at {p}")
        a[384 * y : 384 * (y + 1), 384 * x : 384 * (x + 1)] = t
    return a


def evaluate(root, examples, out, methods=PRIMARY):
    measured = checked_records(root, methods)
    results = []
    details = []
    for case in LABELS:
        ink, valid = labels(examples, case)
        for method in methods:
            z = gaussian_filter(logits(root, case, method), 4)
            metrics = score(z[valid], ink[valid])
            results.append(dict(case=case, method=method, **metrics))
            cutoff = metrics["threshold"]
            for i in range(12):
                s = gap(i)
                values = z[s][valid[s]]
                truth = ink[s][valid[s]]
                local = score(values, truth)
                marked = (
                    values >= cutoff
                    if cutoff is not None
                    else np.zeros(len(values), bool)
                )
                details.append(
                    dict(
                        case=case,
                        gap=i + 1,
                        method=method,
                        ink=local["ink"],
                        background=local["background"],
                        ap=local["ap"],
                        hits=int((marked & truth).sum()),
                        false=int((marked & ~truth).sum()),
                    )
                )
            for k in ("hits", "false", "ink", "background"):
                if sum(r[k] for r in details[-12:]) != metrics[k]:
                    raise ValueError(f"Accounting mismatch in {case} {method}")
    for method in methods:
        values = {
            k: sum(
                a[k] for a in results if a["method"] == method and a["case"] in LABELS
            )
            for k in ("ink", "background", "hits", "false")
        }
        results.append(
            dict(
                case="both",
                method=method,
                **values,
                recall=values["hits"] / values["ink"],
                ap=None,
                threshold=None,
            )
        )
    table(out / "ink-summary.csv", results)
    table(out / "ink-by-gap.csv", details)
    receipt = dict(
        reader="Reader V3",
        measured=measured,
        labels=LABELS,
        files={p: sha(out / p) for p in ("ink-summary.csv", "ink-by-gap.csv")},
    )
    write_once(
        out / "ink-receipt.json",
        (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode(),
    )
    return results, details


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("layers", type=Path)
    p.add_argument("benchmark", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--full", action="store_true", help="Include the five internal diagnostic fits"
    )
    a = p.parse_args()
    results, _ = evaluate(a.layers, a.benchmark, a.output, FULL if a.full else PRIMARY)
    for r in results:
        print(r["case"], r["method"], r["hits"], r["false"], r["recall"], r["ap"])
