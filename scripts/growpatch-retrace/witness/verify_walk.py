"""Verify the six top lists in memory on the eight installed-operator examples."""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np
from growpatch_witness import cli, policy, viewer
from order import experiment as exp
from study.sources import Cache, array
from . import trial, walk, audit


def verify_lists(page, meta, first):
    html, table = walk.render(page, meta)
    checks = list(csv.DictReader(io.StringIO(table.decode("utf8"))))
    counts = trial.selections(first)
    k = min(32, meta["eligible"])
    trial.require(len(checks) == k * 6, "length")
    for name in walk.METHODS:
        rows = [r for r in checks if r["method"] == name]
        indexes = [(int(r["row"]) - 32) * 65 + int(r["column"]) - 32 for r in rows]
        trial.require(np.array_equal(indexes, counts[name, "top32"]), "priority mismatch")
        trial.require([int(r["rank"]) for r in rows] == list(range(1, k + 1)), "rank")
        trial.require([int(r["warning"]) for r in rows] ==
                      first.measurements.conflict.ravel()[indexes].astype(int).tolist(), "flags")
    return len(checks), walk.digest(table), walk.digest(html)


def run(output, get):
    known = audit.old.read(audit.EVIDENCE / "installed.csv")
    name = "external_01"
    bank = exp.population()
    entry = bank[name]
    origin = np.asarray(entry["origin_xyz"])
    old = exp.load_lock(exp.RECEIPT, bank)[name]
    a = array(get, name, "ct", entry["ct"], origin)
    report = []
    for case, prior, installed in zip(exp.CORNERS, old, known, strict=True):
        key = name, case
        record, (point, _, run) = exp.attempt(a, origin, name, case)
        trial.require(record == prior and audit.key(installed) == key, "historical example")
        base, other = run.charts["ct"], run.charts["order"]
        first, second = policy.review(a, origin, base, other)
        trial.require(trial.decision_hash((first, second)) == installed["digest"], "operator change")
        meta = cli.report(first, second, installed["comparison"], 7.91)
        meta["simulation"] = False
        page = viewer.document(meta, a, origin, point, base, other, first)
        count, sites, viewer_hash = verify_lists(page, meta, first)
        report.append(dict(case=name, corner=case, checked=count, sites_sha256=sites,
                           page_sha256=viewer_hash))
        print(case, count, "list entries reconciled", flush=True)
    if output:
        trial.require(not output.resolve().is_relative_to(audit.HERE.parent), "external destination")
        print(exp.write(output, report))
    else:
        trial.require(audit.old.table(report) == (audit.EVIDENCE / "walk.csv").read_bytes(),
                      "export change")
    print(sum(r["checked"] for r in report), "entries")


def main(get=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--cache", type=Path, required=get is None)
    args = p.parse_args()
    run(args.output, Cache(args.cache) if get is None else get)


if __name__ == "__main__":
    main()
