"""Command-line tools for independent, reviewable gap repairs."""

from __future__ import annotations

import argparse
import json

from . import __version__
from .pipeline import apply, propose, verify


def parser():
    p = argparse.ArgumentParser(
        prog="scrollphase-repair",
        description="Recover local surface gaps in a new tifxyz segment.",
    )
    p.add_argument("--version", action="version", version="%(prog)s " + __version__)
    subs = p.add_subparsers(dest="mode", required=True)
    t = subs.add_parser(
        "propose", help="Create a proposal for each isolated interior gap."
    )
    t.add_argument("mesh")
    t.add_argument("m7", help="Level-0 uint8 volume, local Zarr v2 or NPY")
    t.add_argument("output")
    t.add_argument(
        "--replace",
        nargs=4,
        metavar=("ROW", "COL", "HEIGHT", "WIDTH"),
        action="append",
        type=int,
        help="Replace a rectangle in vertex coordinates. May be repeated. Disables automatic hole selection.",
    )
    t = subs.add_parser(
        "check",
        help="Check mesh provenance and edit scope, optionally replay every proposal.",
    )
    t.add_argument("mesh")
    t.add_argument("result")
    t.add_argument("--m7", help="Refit from this volume and compare exactly")
    t = subs.add_parser(
        "review", help="Make an offline HTML view of local cross-sections."
    )
    t.add_argument("mesh")
    t.add_argument("result")
    t.add_argument("output")
    t.add_argument("--ct", help="Optional local level-0 uint8 CT")
    t.add_argument("--ids", nargs="+", type=int, help="Show selected proposal IDs")
    t = subs.add_parser(
        "apply", help="Copy selected proposals onto a new copy of the input mesh."
    )
    t.add_argument("mesh")
    t.add_argument("result")
    t.add_argument("output")
    a = t.add_mutually_exclusive_group(required=True)
    a.add_argument(
        "--ids", nargs="+", type=int, help="Use 1-based region IDs in report.json"
    )
    a.add_argument("--review", help="JSON decision file from review")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.mode == "propose":
            d = propose(args.mesh, args.m7, args.output, args.replace)
            doc = dict(
                proposed=d["proposals"],
                skipped=len(d["regions"]) - d["proposals"],
                mesh=d["proposal"]["vertices"],
            )
        elif args.mode == "check":
            _, _, _, r, d = verify(args.mesh, args.result, args.m7)
            doc = dict(
                checked=True,
                proposed=len(r),
                replayed=bool(args.m7),
                mesh=d["proposal"]["vertices"],
            )
        elif args.mode == "review":
            from .review import review

            doc = review(args.mesh, args.result, args.output, args.ct, args.ids)
        else:
            doc = apply(
                args.mesh, args.result, args.output, ids=args.ids, review=args.review
            )
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        IndexError,
    ) as error:
        p.exit(2, f"{p.prog} failed. {error}\n")
    print(json.dumps(doc, sort_keys=True))


if __name__ == "__main__":
    main()
