"""Run the full 48-condition paired-sheet simulation for the new inspection rule."""

from itertools import product
from pathlib import Path
import argparse
import numpy as np

from growpatch_retrace_order import compare
from growpatch_witness import policy
from growpatch_witness.return_path import EXT, RING, square
from order.experiment import write
from order.simulate import phantom


def classify(chart, mid, rival, missing):
    if chart is None:
        raise ValueError("missing synthetic surface")
    ok = chart.valid[EXT] & RING
    x, y, z = chart.xyz[EXT][ok].astype(float).T
    row = np.rint(z).astype(int)
    col = np.rint(x).astype(int)
    if (not np.allclose(row, z) or not np.allclose(col, x) or
            not np.array_equal(np.argwhere(ok) * 2 - 4, np.column_stack((row, col)))):
        raise ValueError("synthetic frame")
    good = (~missing[row, col]) & (abs(y - mid[row, col]) <= 2)
    wrong = abs(y - rival[row, col]) <= 2
    if np.any(wrong & good):
        raise ValueError("ambiguous analytic assignment")
    code = np.zeros_like(RING, int)
    code[ok] = np.where(wrong, 2, np.where(good, 3, 1))
    return code


def example(seed, reverse, spacing, condition):
    ct, mid, rival, absent = phantom(seed, reverse, spacing, condition)
    pair = compare(ct, [60]*3, [0, -1 if reverse else 1, 0],
                   tangent=[1, 0, 0], guide=[0, 0, 1])
    left, right = pair.charts["ct"], pair.charts["order"]
    first, second = policy.review(ct, [0]*3, left, right)
    row = dict(seed=seed, reverse=int(reverse), spacing=spacing, condition=condition)
    row["choice"] = policy.recommend(first, second)
    base = classify(left, mid, rival, absent)
    for k, code in (("ct", base), ("order", classify(right, mid, rival, absent))):
        for i, kind in enumerate(("missing", "other_depth", "wrong", "right")):
            row[k+"_"+kind] = int(((code == i) & RING).sum())
    for m in policy.METHODS:
        in_panel = square(first.decisions[m].view) & first.measurements.valid
        row[m+"_seen"] = int(in_panel.sum())
        row[m+"_wrong"] = int((in_panel & (base == 2)).sum())
    return row


def run(dest):
    roster = product((144, 217), (False, True), (7, 9, 15), ("intact", "thin", "gap", "cut"))
    rows = []
    for case in roster:
        row = example(*case)
        rows.append(row)
        print(len(rows), *case, "wrong", row["ct_wrong"], row["order_wrong"], flush=True)
    print(write(Path(dest), rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
