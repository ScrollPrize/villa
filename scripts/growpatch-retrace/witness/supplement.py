"""Verify orientation, wider-chart carry-over, and simulation with standard Python."""

from collections import Counter
from itertools import product
from pathlib import Path
import argparse
import json
from . import audit as a


def wider():
    bank, assigned, scores, _ = a.study()
    locked = a.old.read(a.EVIDENCE / "forecast.csv.gz")
    picks = a.verify_forecasts(locked, bank, assigned)
    columns = ("total", "accepted", "other", "right", "unknown", "ambiguous", "strict")
    for mode, tri in (("96_vertex", 0), ("96_triangle", 1)):
        for method in a.GROWTH:
            selected = [scores[k, picks[k].get(method, method), 96, tri] for k in assigned]
            tab = a.old.total(selected, columns)
            missing = tab["total"] - tab["accepted"]
            detached = tab["right"] - tab["strict"]
            a.require(missing >= 0 and detached >= 0 and
                      tab["right"] + tab["unknown"] + tab["other"] + tab["ambiguous"]
                      == tab["accepted"], "invalid wider denominator")
            yield dict(mode=mode, method=method, missing=missing, detached=detached,
                       **{k: v for k, v in tab.items() if k != "right"})


def registered():
    rows = a.old.read(a.EVIDENCE / "alignment.csv")
    names = sorted(json.loads((a.old.ROOT / "study/inputs.json").read_text()))
    a.require([(r["case"], int(r["half"])) for r in rows] ==
              list(product(names, (0, 1))), "alignment roster")
    for r in rows:
        first, second, margin = (float(r[k]) for k in ("best", "runner", "margin"))
        direct, clear = (int(r[k]) for k in ("direct", "clear"))
        a.require(1 >= first >= second >= -1 and abs(first-second-margin) < 2e-9,
                  "correlations")
        a.require(direct in (0, 1) and clear == int(direct and first >= .3 and margin >= .15),
                  "alignment decision")
    print("Orientation halves", a.old.total(rows, ("direct", "clear")))
    print("Minimum correlation and margin", min(float(r["best"]) for r in rows),
          min(float(r["margin"]) for r in rows))


def simulation():
    rows = a.old.read(a.EVIDENCE / "simulation.csv")
    choices = ("intact", "thin", "gap", "cut")
    roster = list(product((144, 217), (0, 1), (7, 9, 15), choices))
    a.require([(int(r["seed"]), int(r["reverse"]), int(r["spacing"]), r["condition"])
               for r in rows] == roster, "synthetic inventory")
    for r in rows:
        a.require(r["choice"] in ("ct", "order"), "decision")
        for k in ("ct", "order"):
            v = [int(r[k+"_"+name]) for name in ("missing", "other_depth", "wrong", "right")]
            a.require(sum(v) == 3096 and min(v) >= 0, "synthetic totals")
        for k in a.METHODS:
            n, count = int(r[k+"_seen"]), int(r[k+"_wrong"])
            a.require(0 <= count <= n <= 81 and count <= int(r["ct_wrong"]), "analytic screen")
    for label in ("all", *choices):
        group = [r for r in rows if label == "all" or r["condition"] == label]
        out = dict(condition=label, attempts=len(group),
                   affected=sum(int(r["ct_wrong"]) > 0 for r in group))
        for k in ("ct", "order", "choice"):
            for col in ("wrong", "right", "missing", "other_depth"):
                out[k+"_"+col] = sum(int(r[(r["choice"] if k == "choice" else k)+"_"+col])
                                     for r in group)
        for k in a.METHODS:
            panel = [int(r[k+"_wrong"]) for r in group]
            out[k+"_panel"] = sum(panel)
            out[k+"_starts"] = sum(x > 0 for x in panel)
        yield out


def main(output=None):
    registered()
    if output:
        a.require(not output.resolve().is_relative_to(a.HERE.parent), "external outputs")
        output.mkdir(parents=True)
    for name, data in (("wider.csv", list(wider())), ("synthetic.csv", list(simulation()))):
        raw = a.old.table(data)
        if output is None:
            a.require(raw == (a.EVIDENCE / name).read_bytes(), name)
        else:
            (output / name).write_bytes(raw)
        print(name, len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    main(p.parse_args().output)
