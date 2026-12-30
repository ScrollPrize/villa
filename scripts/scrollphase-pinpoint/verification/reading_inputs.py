"""Recount binary calls against public annotations or verify stored float32 logits.

Uses the source and range reader in replay.py. No PyTorch dependency.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import replay
import reading as audit
import numpy as np
from scipy.ndimage import gaussian_filter
import tifffile

from reading import ROOT, COHORT, ORDER, check, sha, rows, pack


def load(name):
    return json.loads((ROOT / name).read_bytes())


def digest(a):
    return sha(np.ascontiguousarray(a).tobytes())


def gap(i):
    r, c = divmod(i, 4)
    return np.s_[384 * r + 64 : 384 * r + 320, 384 * c + 64 : 384 * c + 320]


def tile(blob, x, y):
    """Read only the touched 1024-pixel TIFF tiles in a large strip label."""
    out = np.zeros((256, 256), dtype=np.uint8)
    with tifffile.TiffFile(io.BytesIO(blob)) as t:
        page = t.pages[0]
        h, w = page.shape
        check(
            page.dtype == np.uint8
            and page.tilewidth == page.tilelength == 1024
            and 0 <= x <= w - 256
            and 0 <= y <= h - 256,
            "unexpected strip mask dimensions",
        )
        for i in range(y // 1024, (y + 255) // 1024 + 1):
            for j in range(x // 1024, (x + 255) // 1024 + 1):
                idx = i * ((w + 1023) // 1024) + j
                start, n = page.dataoffsets[idx], page.databytecounts[idx]
                part = page.decode(blob[start : start + n], idx)[0].reshape(1024, 1024)
                a, b = max(1024 * i, y), max(1024 * j, x)
                c, d = min(1024 * (i + 1), y + 256), min(1024 * (j + 1), x + 256)
                out[a - y : c - y, b - x : d - x] = part[
                    a - i * 1024 : c - i * 1024, b - j * 1024 : d - j * 1024
                ]
    return out > 0


def annotations(inputs, source):
    """Centrally cropped labels. Registration, inclusion and overlap are checked."""
    result = {}
    for group, keys in COHORT.items():
        s, w = group.split("-")
        if s == "PHerc1447":
            raw = inputs.get(f"annotations/{w}.npz", source["annotations"][w], 1 << 20)
            with np.load(io.BytesIO(raw), allow_pickle=False) as a:
                truth = a["ink"].astype(bool)
                valid = a["certainty"].astype(bool)
            check(truth.shape == valid.shape == (1152, 1536), "public label extent")
            for i, k in enumerate(keys):
                result[k] = truth[gap(i)], valid[gap(i)]
            continue
        info = source["annotations"][s]
        blobs = None
        placed = []
        for key in keys:
            site = source["sites"][key]
            crop = inputs.path("annotations/" + key + "-truth.npz")
            if crop.is_file():
                with np.load(crop, allow_pickle=False) as q:
                    ink, keep = q["ink"], q["valid"]
                check(
                    ink.shape == keep.shape == (256, 256)
                    and ink.dtype == keep.dtype == bool
                    and digest(ink) == site["label"]
                    and digest(keep) == site["support"],
                    "saved strip labels " + key,
                )
                result[key] = ink, keep
                placed.append((*site["strip_origin"], keep))
                continue
            if blobs is None:
                blobs = {
                    name: inputs.get(f"annotations/{s}/{name}", spec, 8 << 20)
                    for name, spec in info.items()
                }
                boxes = {
                    int(b["id"]): b
                    for b in json.loads(blobs["boxes"])["boxes"]
                    if b["cls"] == "char"
                }
            box = boxes[int(key[-3:])]
            check(
                box["strip_box"] == site["box"] and box["winding"] == w,
                "strip registration",
            )
            x, y = site["strip_origin"]
            x1, y1, x2, y2 = site["box"]
            iy, ix = np.ogrid[y : y + 256, x : x + 256]
            ink = tile(blobs["ink"], x, y)
            keep = (
                tile(blobs["valid"], x, y)
                & (iy >= y1)
                & (iy < y2)
                & (ix >= x1)
                & (ix < x2)
            )
            for u, v, support in placed:
                a, b = max(x, u), max(y, v)
                c, d = min(x + 256, u + 256), min(y + 256, v + 256)
                if a < c and b < d:
                    keep[b - y : d - y, a - x : c - x] &= ~support[
                        b - v : d - v, a - u : c - u
                    ]
            check(
                digest(ink) == site["label"] and digest(keep) == site["support"],
                "strip data drift " + key,
            )
            placed.append((x, y, keep))
            result[key] = (ink, keep)
    return result


def check_logits(src, info, key):
    with np.load(src / (key + ".npz"), allow_pickle=False) as bundle:
        check(set(bundle.files) == set(ORDER), "method inventory " + key)
        out = {}
        for m in ORDER:
            arr = bundle[m]
            check(
                arr.shape == (384, 384)
                and arr.dtype == np.float32
                and np.isfinite(arr).all(),
                "invalid logits",
            )
            check(
                digest(arr) == info[key]["readers"][m]["logits"],
                "logits SHA-256 " + key + " " + m,
            )
            out[m] = arr
        return out


def score(inputs, logits=None):
    source = load("sources.json")
    labels = annotations(inputs, source)
    wind = rows(ROOT / "winding.csv", "winding")
    local = rows(ROOT / "regions.csv", "case")
    predictions = load("readers.json")
    with (
        np.load(ROOT / "joint.npz", allow_pickle=False) as expected,
        np.load(ROOT / "calls.npz", allow_pickle=False) as data,
    ):
        for key, q in audit.overlap(data, labels).items():
            check(np.array_equal(q, expected[key]), "changed joint call counts " + key)
    with (
        np.load(ROOT / "calls.npz", allow_pickle=False) as calls,
        np.load(ROOT / "ranks.npz", allow_pickle=False) as ranks,
    ):
        for group, keys in COHORT.items():
            if logits is not None:
                raw = [check_logits(logits, predictions, k) for k in keys]
            for m in ORDER:
                if logits is not None:
                    if group.startswith("PHerc1447"):
                        mosaic = np.vstack(
                            [
                                np.hstack([x[m] for x in raw[j : j + 4]])
                                for j in range(0, 12, 4)
                            ]
                        )
                        smooth = gaussian_filter(mosaic, 4)
                        parts = [smooth[gap(i)] for i in range(12)]
                    else:
                        parts = [gaussian_filter(x[m], 4)[64:320, 64:320] for x in raw]
                    threshold = float(wind[group, m]["threshold"])
                    values = []
                    targets = []
                for i, k in enumerate(keys):
                    item = k + "__" + m
                    mask = np.unpackbits(calls[item], axis=1).astype(bool)
                    y, valid = labels[k]
                    a, b = y[valid], mask[valid]
                    hits, fp = int((a & b).sum()), int((~a & b).sum())
                    count = [int(a.sum()), int((~a).sum()), hits, fp]
                    check(
                        count == [int(local[k, m][f]) for f in audit.COUNTS],
                        "label recount " + item,
                    )
                    if logits is not None:
                        v = parts[i][valid]
                        check(
                            np.array_equal(parts[i] >= threshold, mask),
                            "threshold mask " + item,
                        )
                        check(
                            np.array_equal(pack(v, a), ranks[item]),
                            "local ranks " + item,
                        )
                        values.append(v)
                        targets.append(a)
                if logits is not None:
                    x = np.concatenate(values)
                    truth = np.concatenate(targets)
                    check(
                        np.array_equal(pack(x, truth), ranks[group + "__" + m]),
                        "winding ranks " + group + " " + m,
                    )
                    count = int(wind[group, m]["hits"]) + int(wind[group, m]["false"])
                    check(
                        count > 0 and float(np.sort(x)[-count]) == threshold,
                        "operating point " + group + " " + m,
                    )
    print("PASS    public label recount on 216 binary call maps")
    if logits is not None:
        print("PASS    216 raw logits, 252 rank streams and 36 numeric cutoffs")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path("pinpoint-inputs"))
    cli.add_argument(
        "--fetch", action="store_true", help="retrieve missing public labels only"
    )
    cli.add_argument(
        "--logits",
        type=Path,
        help="also check all 36 raw output files from reading_ct.py",
    )
    args = cli.parse_args()
    audit.verify()
    score(replay.Inputs(args.cache, args.fetch, {}), args.logits)


if __name__ == "__main__":
    main()
