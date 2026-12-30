"""Offline check of all 36 × 6 reading results. No model, scan or network required."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import re
import zipfile

import numpy as np
from reading_plot import render

ROOT = Path(__file__).resolve().parents[1] / "evidence" / "reading"
ORDER = ("guided", "repair", "auto", "bit", "pin", "reference")
CONTROL = ("guided", "repair", "reference")
COHORT = {
    f"PHerc1447-w{w}": [f"dev-w{w}-{k:02}" for k in range(1, 13)]
    for w in ["058", "060"]
}
COHORT.update(
    {
        "PHerc0814-T041": ["PHerc0814-013", "PHerc0814-017"],
        "PHerc0814-T042": ["PHerc0814-009", "PHerc0814-011"],
        "PHerc0841-T031": ["PHerc0841-072", "PHerc0841-080", "PHerc0841-108"],
        "PHerc0841-T036": [
            "PHerc0841-131",
            "PHerc0841-132",
            "PHerc0841-135",
            "PHerc0841-143",
            "PHerc0841-148",
        ],
    }
)
COUNTS = ("ink", "background", "hits", "false")


def check(test, detail):
    if not test:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows(src, index):
    with src.open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    pairs = {(r[index], r["method"]): r for r in data}
    check(len(pairs) == len(data), "duplicate row in " + src.name)
    return pairs


def summarize(x, y, lookup, keys):
    diff = {k: int(lookup[k, x]["hits"]) - int(lookup[k, y]["hits"]) for k in keys}
    delta = sum(diff.values())
    strongest = max(diff, key=lambda k: abs(diff[k]))
    return dict(
        delta=delta,
        false_delta=sum(
            int(lookup[k, x]["false"]) - int(lookup[k, y]["false"]) for k in keys
        ),
        wins=sum(a > 0 for a in diff.values()),
        ties=sum(a == 0 for a in diff.values()),
        losses=sum(a < 0 for a in diff.values()),
        largest_absolute=strongest,
        signed_effect=diff[strongest],
        drop_min=delta - max(diff.values()),
        drop_max=delta - min(diff.values()),
    )


def codes(calls, key):
    """Encode all six decisions per position. The first role is the low bit."""
    code = np.zeros((256, 256), np.uint8)
    for i, m in enumerate(ORDER):
        arr = calls[key + "__" + m]
        check(arr.shape == (256, 32) and arr.dtype == np.uint8, "binary calls")
        code |= np.unpackbits(arr, axis=1) << i
    return code


def overlap(calls, labels):
    """Count all 64 call patterns by class, without storing label coordinates."""
    result = {}
    for cases in COHORT.values():
        for key in cases:
            y, ok = labels[key]
            code = codes(calls, key)
            result[key] = np.stack(
                [
                    np.bincount(code[mask], minlength=64)
                    for mask in (ok & y, ok & ~y, ~ok)
                ]
            ).astype("<i4")
    return result


def movement(a, b, joined, keys):
    """Count labeled pixels selected only by a, or only by b, at fixed thresholds."""
    total = sum(joined[k] for k in keys)
    bins = np.arange(64)
    yes = (bins & (1 << ORDER.index(a))) != 0
    before = (bins & (1 << ORDER.index(b))) != 0
    new = total[:, yes & ~before].sum(axis=1)
    lost = total[:, before & ~yes].sum(axis=1)
    return dict(
        gained_hits=int(new[0]),
        lost_hits=int(lost[0]),
        added_false=int(new[1]),
        removed_false=int(lost[1]),
    )


def aggregate(wind, local, joined):
    cases = [k for group in COHORT.values() for k in group]
    totals = []
    for group in ("all", "PHerc1447", "PHerc0814", "PHerc0841", "814+841"):
        winds = [
            s
            for s in COHORT
            if group == "all"
            or s.startswith(group)
            or (group == "814+841" and not s.startswith("PHerc1447"))
        ]
        for m in ORDER:
            row = {k: sum(int(wind[s, m][k]) for s in winds) for k in COUNTS}
            ap = [
                float(local[r, m]["ap"])
                for s in winds
                for r in COHORT[s]
                if local[r, m]["ap"] != ""
            ]
            totals.append(
                dict(
                    group=group,
                    method=m,
                    **row,
                    recall=row["hits"] / row["ink"],
                    mean_region_ap=math.fsum(ap) / len(ap),
                    ap_regions=len(ap),
                )
            )
    paired = []
    detail = []
    for y, x in itertools.combinations(ORDER, 2):
        for scale, lookup, keys in (
            ("winding", wind, list(COHORT)),
            ("region", local, cases),
        ):
            paired.append(
                dict(
                    method=x,
                    baseline=y,
                    unit=scale,
                    **summarize(x, y, lookup, keys),
                    **movement(x, y, joined, cases),
                )
            )
            for key in keys:
                a, b = lookup[key, x], lookup[key, y]
                detail.append(
                    dict(
                        method=x,
                        baseline=y,
                        unit=scale,
                        item=key,
                        delta=int(a["hits"]) - int(b["hits"]),
                        false_delta=int(a["false"]) - int(b["false"]),
                        **movement(
                            x, y, joined, COHORT[key] if scale == "winding" else [key]
                        ),
                        ap_delta=""
                        if a["ap"] == ""
                        else float(a["ap"]) - float(b["ap"]),
                    )
                )
    return {"pooled.csv": totals, "pairs.csv": paired, "differences.csv": detail}


def as_csv(items):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(items[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    return text.getvalue().encode()


def pack(scores, labels):
    """Two bits per labelled sample in descending score order, MSB first."""
    check(
        scores.ndim == 1
        and labels.shape == scores.shape
        and labels.dtype == bool
        and np.isfinite(scores).all(),
        "score shape",
    )
    ids = np.argsort(-scores, kind="stable")
    ordered = scores[ids]
    last = np.ones(labels.shape, bool)
    last[:-1] = ordered[:-1] != ordered[1:]
    return np.packbits(np.stack([labels[ids], last]), axis=1)


def rank_check(row, packed, global_cut):
    """Replay tied score groups in descending order from anonymous rank events."""
    counts = [int(row[k]) for k in COUNTS]
    positives, negatives, hits, false = counts
    n = positives + negatives
    check(
        0 <= hits <= positives
        and 0 <= false <= negatives
        and n <= (12 if global_cut else 1) * 65536,
        "bad counts",
    )
    check(
        packed.dtype == np.uint8 and packed.shape == (2, (n + 7) // 8),
        "rank stream size",
    )
    bits = np.unpackbits(packed, axis=1)
    check(not bits[:, n:].any(), "nonzero padding")
    truth, last = bits[:, :n]
    check(int(truth.sum()) == positives and (n == 0 or last[-1]), "rank total")
    ends = np.flatnonzero(last)
    tp = truth.cumsum(dtype=np.int64)[ends]
    fp = ends + 1 - tp
    if global_cut:
        good = np.flatnonzero(20 * fp <= negatives)
        actual = int(ends[good[-1]] + 1) if len(good) else 0
        check(
            actual == hits + false, "threshold did not use the maximal whole-tie budget"
        )
        check(abs(float(row["recall"]) - hits / positives) < 1e-12, "changed recall")
        check(np.isfinite(float(row["threshold"])), "threshold")
    take = hits + false
    check(
        (not take or last[take - 1]) and int(truth[:take].sum()) == hits,
        "changed cut counts",
    )
    check(positives * negatives != 0 or row["ap"] == "", "undefined AP")
    if positives and negatives:
        ap = float(np.sum(np.diff(np.r_[0, tp]) * (tp / (ends + 1))) / positives)
        check(abs(float(row["ap"]) - ap) < 1e-12, "changed average precision")


def verify(root=ROOT):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    expected = {
        "readers.json",
        "regions.csv",
        "winding.csv",
        "windings.svg",
        "pairs.csv",
        "pooled.csv",
        "differences.csv",
        "ranks.npz",
        "controls.json",
        "calls.npz",
        "joint.npz",
        "roster.json",
        "sources.json",
    }
    check(set(manifest["files"]) == expected, "file inventory")
    for name in expected:
        check(
            sha((root / name).read_bytes()) == manifest["files"][name],
            "digest mismatch " + name,
        )
    reader = json.loads((root / "readers.json").read_bytes())
    controls = json.loads((root / "controls.json").read_bytes())
    geometry = {
        item["case"]: item
        for cohort in ("dev", "new")
        for item in json.loads((ROOT.parent / cohort / "locked.json").read_bytes())
    }
    catalog = json.loads(
        (ROOT.parents[1] / "verification" / "sources" / "catalog.json").read_bytes()
    )
    wind = rows(root / "winding.csv", "winding")
    local = rows(root / "regions.csv", "case")
    all_cases = {k: s for s, keys in COHORT.items() for k in keys}
    check(set(reader) == set(all_cases) == set(controls), "case register")
    check(set(wind) == set(itertools.product(COHORT, ORDER)), "winding roster")
    check(set(local) == set(itertools.product(all_cases, ORDER)), "case roster")
    checked = 0
    expected_keys = {s + "__" + m for s, m in list(wind) + list(local)}
    with (
        np.load(root / "calls.npz", allow_pickle=False) as calls,
        np.load(root / "joint.npz", allow_pickle=False) as src,
    ):
        check(set(calls.files) == {s + "__" + m for s, m in local}, "call inventory")
        check(set(src.files) == set(all_cases), "joint call inventory")
        joined = {k: src[k] for k in all_cases}
        for k, q in joined.items():
            check(
                q.dtype == np.dtype("<i4") and q.shape == (3, 64) and (q >= 0).all(),
                "joint call counts",
            )
            counts = np.bincount(codes(calls, k).ravel(), minlength=64)
            check(np.array_equal(counts, q.sum(axis=0)), "changed decision patterns")
            for i, m in enumerate(ORDER):
                both = q[:2].sum(axis=1)
                selected = q[:2, (np.arange(64) & (1 << i)) != 0].sum(axis=1)
                check(
                    [int(local[k, m][f]) for f in COUNTS]
                    == list(both) + list(selected),
                    "joint totals",
                )
    with zipfile.ZipFile(root / "ranks.npz") as z:
        check(
            len(z.infolist()) == len(expected_keys)
            and all(x.file_size < 210000 for x in z.infolist()),
            "unexpected rank archive",
        )
    with np.load(root / "ranks.npz", allow_pickle=False) as ranks:
        check(set(ranks.files) == expected_keys, "rank inventory")
        for case, group in all_cases.items():
            rec = reader[case]
            lock = geometry[case]
            site = ("dev/" if case.startswith("dev-") else "new/") + case
            linked = {
                "guided": lock["guided"],
                "repair": lock["baseline"],
                "auto": lock["proposal"],
                "reference": catalog["sites"][site]["sha256"],
            }
            check(
                rec["case"] == case and rec["scroll"] + "-" + rec["winding"] == group,
                "identity",
            )
            check(
                set(rec["readers"]) == set(ORDER)
                and set(controls[case]) == set(CONTROL),
                "methods",
            )
            for method in ORDER:
                snap = rec["readers"][method]
                if method in linked:
                    check(
                        snap["geometry"] == linked[method],
                        "reader geometry drift " + case + " " + method,
                    )
                for key in ("stack", "geometry", "logits"):
                    check(re.fullmatch("[a-f0-9]{64}", snap[key]), "malformed digest")
                check(
                    len(snap["normalization"]) == 4
                    and np.isfinite(snap["normalization"]).all(),
                    "scales",
                )
                row = local[case, method]
                check(
                    row["winding"] == group
                    and all(
                        row[t] == local[case, "repair"][t]
                        for t in ("ink", "background")
                    ),
                    "support drift",
                )
                rank_check(row, ranks[case + "__" + method], False)
                if method in CONTROL:
                    frozen = controls[case][method]
                    check(
                        all(snap[f] == frozen[f] for f in ("stack", "logits")),
                        "historical stack or prediction changed",
                    )
                    check(
                        all(int(row[f]) == frozen[f] for f in COUNTS),
                        "historical call counts changed",
                    )
                    check(
                        (row["ap"] == "" and frozen["ap"] is None)
                        or (
                            row["ap"] != ""
                            and frozen["ap"] is not None
                            and abs(float(row["ap"]) - frozen["ap"]) < 1e-12
                        ),
                        "historical regional AP changed",
                    )
                checked += 1
        for (s, m), row in wind.items():
            rank_check(row, ranks[s + "__" + m], True)
            for k in COUNTS:
                check(
                    sum(int(local[c, m][k]) for c in COHORT[s]) == int(row[k]),
                    "regional totals changed",
                )
    summary = aggregate(wind, local, joined)
    check(
        render(wind, COHORT) == (root / "windings.svg").read_bytes(), "figure mismatch"
    )
    for name, items in summary.items():
        check(as_csv(items) == (root / name).read_bytes(), "summary mismatch " + name)
    print(
        f"PASS    {checked} region rows    {len(wind)} winding rows    108 original controls"
    )
    print("Method        hits      ink    false  background   recall")
    for row in summary["pooled.csv"]:
        if row["group"] == "all":
            print(
                f"{row['method']:<10} {row['hits']:>7}  {row['ink']:>7}  {row['false']:>7}  "
                f"{row['background']:>10}   {row['recall']:.2%}"
            )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=ROOT)
    verify(cli.parse_args().folder)
