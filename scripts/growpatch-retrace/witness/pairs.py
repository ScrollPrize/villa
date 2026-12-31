"""Compare starts for the three prespecified model-to-model comparisons."""

import argparse
from pathlib import Path
from . import audit as a


def resources():
    _, keys, scores, fixed = a.study()
    rows = a.old.read(a.EVIDENCE / "scores.csv.gz")
    values = a.verify_panels(rows, keys, scores, fixed)
    return keys, scores, fixed, values


def counts(keys, scores, fixed, values):
    pairs = (("return", "warning"), ("matched", "warning"), ("return", "matched"))
    splits = {
        "all": keys,
        "quiet": [k for k in keys if not fixed[k]["reviewed"]],
        "flagged": [k for k in keys if fixed[k]["reviewed"]],
    }
    for group, cases in splits.items():
        at_risk = [k for k in cases if scores[k, "ct", 64, 0]["other"]]
        for budget in a.BUDGETS:
            for model, prior in pairs:
                rows = [(values[k, model, budget], values[k, prior, budget]) for k in at_risk]
                both = sum(x["hits"] and y["hits"] for x, y in rows)
                gain = sum(x["hits"] and not y["hits"] for x, y in rows)
                loss = sum(y["hits"] and not x["hits"] for x, y in rows)
                neither = sum(not (x["hits"] or y["hits"]) for x, y in rows)
                diffs = [x["other"] - y["other"] for x, y in rows]
                a.require(both + gain + loss + neither == len(at_risk), "nonexclusive counts")
                a.require(gain - loss == sum(x["hits"] - y["hits"] for x, y in rows), "hit balance")
                yield dict(group=group, budget=budget, method=model, control=prior,
                           starts=len(cases), affected=len(at_risk), both=both, gained=gain,
                           lost=loss, neither=neither, more=sum(d > 0 for d in diffs),
                           fewer=sum(d < 0 for d in diffs), tied=diffs.count(0),
                           added=sum(d for d in diffs if d > 0),
                           lost_count=-sum(d for d in diffs if d < 0), delta=sum(diffs))


def main(output=None):
    data = list(counts(*resources()))
    a.require(len(data) == 27, "incomplete contrasts")
    raw = a.old.table(data)
    if output:
        a.require(not output.resolve().is_relative_to(a.HERE.parent), "external results only")
        with output.open("xb") as f:
            f.write(raw)
    else:
        a.require(raw == (a.EVIDENCE / "pairs.csv").read_bytes(), "paired transitions")
    for row in data[:3]:
        print(row["method"], "vs", row["control"], "starts gained", row["gained"],
              "lost", row["lost"], "both", row["both"], "neither", row["neither"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    main(parser.parse_args().output)
