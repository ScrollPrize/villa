"""Recreate an editable 72-by-72 tifxyz crop from the pinned PHerc. 1447 fixture.
This utility never edits the source chart. Use a fresh, empty cache for the example.
"""

from pathlib import Path
import argparse
from replay import SOURCES, EVIDENCE, Inputs, require, example, digest
from support import doc
from scrollphase_pinpoint import case
from scrollphase_pinpoint._repair import mesh


def rebuild(cache, fetch, dest):
    keys = doc(SOURCES / "catalog.json")
    inputs = Inputs(cache, fetch, keys)
    site = keys["example"]["site"]
    region = site.split("/")[1]
    lock = next(x for x in doc(EVIDENCE / "new" / "locked.json") if x["case"] == region)
    ref, _, _ = example(keys["example"], lock)
    require(digest(ref) == keys["sites"][site]["sha256"], "reference")
    ct = doc(EVIDENCE / "support/ct.json")
    m7 = keys["m7"]["PHerc1447"]
    extra = doc(EVIDENCE.parent / "examples/ct-blocks.json")
    for folder, source, sha, limit in (
        ("ct/PHerc1447/0", ct, extra, 128**3),
        ("m7/PHerc1447", m7, keys["example"]["used"], 2 * 192**3 + 65536),
    ):
        for key, hash_value in {".zarray": source["sha256"][".zarray"], **sha}.items():
            inputs.get(
                folder + "/" + key,
                dict(url=source["url"] + key, sha256=hash_value),
                limit,
            )
    dest = case.separate(dest, cache)
    dest.mkdir()
    original = dest / "w058.tifxyz"
    mesh.save(
        original,
        ref,
        dict(voxel_size_um=8.64, scale=[0.25, 0.25], target_volume="20250521151220"),
    )
    paths = [original, inputs.path("m7/PHerc1447"), inputs.path("ct/PHerc1447/0")]
    r = case.inspect_case(*paths, dest / "session", [4, 4, 64, 64])
    require(all(lock[k] == v for k, v in r.plan.receipt().items()), "plan differs")
    require(
        r.limits.minimum == 262 and int(r.limits.impossible.sum()) == 13,
        "bound differs",
    )
    print("Review", dest / "session" / "review.html")
    print(
        "Input crop begins at row 160, column 640. Selected full-chart knot 209, 676."
    )
    return r, paths


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--cache", type=Path, default=Path("pinpoint-inputs"))
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument(
        "--test-export",
        action="store_true",
        help="explicitly exercise the reopen action on a disposable new crop",
    )
    args = ap.parse_args()
    r, paths = rebuild(args.cache, args.fetch, args.destination)
    if args.test_export:
        decision = args.destination / "test-choice.json"
        mesh.write(decision, mesh.encode(r.decision("reopen")))
        out = args.destination / "reopened.tifxyz"
        report = case.apply(*paths, args.destination / "session", decision, out)
        require(report["changed"] == report["unresolved"] == 13, "changed count")
        q, _ = mesh.load(out)
        m = r.limits.impossible
        require(digest(q[~m]) == digest(r.original[~m]), "changed another point")
        print("PASS   13 example knots reopened   5,171 retained exactly")
        print("This tests a new copy. No sheet identity or correction is established.")


if __name__ == "__main__":
    main()
