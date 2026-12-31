"""Offline, CPU-only review and export for one patch at a time."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from . import __version__
from ._repair import mesh
from ._repair.volume import Volume
from .case import apply, inspect_case, replay, separate
from .scan import load_any, nearby, voids


def cli():
    root = argparse.ArgumentParser(prog="scrollphase-pinpoint", description=__doc__)
    root.add_argument("--version", action="version", version=__version__)
    cmds = root.add_subparsers(required=True, dest="op")
    sample = cmds.add_parser(
        "demo", help="create a synthetic bridge and working review"
    )
    sample.add_argument("destination", type=Path)
    for op, about in [
        ("scan", "check a fully populated region for weak CT support"),
        ("review", "build an offline page and a replayable proposal"),
        ("verify", "recompute the review on the original inputs"),
        ("apply", "validate a saved decision and export a new chart"),
    ]:
        c = cmds.add_parser(op, help=about)
        c.add_argument(
            "source", type=Path, help="directory containing meta.json and x/y/z.tif"
        )
        if op != "scan":
            c.add_argument("m7", type=Path, help="local level-zero prediction array")
        c.add_argument("ct", type=Path, help="matched local level-zero CT array")
        if op in ("scan", "review"):
            c.add_argument(
                "--threshold", type=float, help="fixed display cutoff from 0 to 255"
            )
            g = c.add_mutually_exclusive_group(required=True)
            g.add_argument("--box", metavar=("ROW", "COL", "H", "W"), type=int, nargs=4)
            if op == "scan":
                g.add_argument("--xyz", metavar=("X", "Y", "Z"), type=float, nargs=3)
                c.add_argument(
                    "--width", type=int, default=21, help="width in knots around XYZ"
                )
            else:
                c.add_argument("--pin", metavar=("ROW", "COL"), type=int, nargs=2)
        if op in ("verify", "apply"):
            c.add_argument("session", type=Path)
        if op == "apply":
            c.add_argument("decision", type=Path)
        if op != "verify":
            c.add_argument("destination", type=Path)
    return root


def run(a):
    if a.op == "demo":
        from .demo import make

        r = make(a.destination)
        print("Synthetic example", a.destination / "session/review.html", r.key)
    elif a.op == "scan":
        out = separate(a.destination, a.source, a.ct)
        q, meta = load_any(a.source)
        box, distance = (a.box, None) if a.box else nearby(q, a.xyz, a.width)
        flags, _, _ = voids(q, box, Volume(a.ct), threshold=a.threshold)
        flags.update(
            scale=meta["scale"],
            input=mesh.receipt(q, meta),
            search=a.xyz,
            distance=distance,
        )
        mesh.write(out, mesh.encode(flags))
        print(
            "Low CT support",
            flags["low_support"],
            "of",
            flags["native_knots"],
            "knots in",
            box,
            "at cutoff",
            round(flags["threshold"], 3),
        )
    elif a.op == "review":
        r = inspect_case(a.source, a.m7, a.ct, a.destination, a.box, a.pin, a.threshold)
        print("Open", a.destination / "review.html")
        print(
            "Suggested check",
            r.record["selected"],
            "minimum below cutoff",
            r.limits.minimum,
        )
    elif a.op == "verify":
        r = replay(a.source, a.m7, a.ct, a.session)
        print("Verified", r.key)
    elif a.op == "apply":
        receipt = apply(a.source, a.m7, a.ct, a.session, a.decision, a.destination)
        print(
            receipt["changed"],
            "knots changed,",
            receipt["exterior"],
            "outside knots preserved,",
            receipt["unresolved"],
            "left open",
        )
        print("Output", a.destination, receipt["result"]["vertices"])


def main():
    parser = cli()
    a = parser.parse_args()
    try:
        run(a)
    except (
        ArithmeticError,
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
    ) as exc:
        print("Refused:", exc, file=sys.stderr)
        return 2
    return 0
