"""Generate an offline paired review at a previously scored starting site.

The viewer receives an intensity cube and the two proposals. It never requests
a hand label. Grounded score totals for this example are in the study files.
"""

import argparse
from pathlib import Path
import tempfile
import json
from .experiment import CORNERS, RECEIPT, ROOT, load_lock, population
from .installed import cli
from . import viewer
from study.north import CENTERS
from study.sources import Cache, verify
from growpatch_retrace import mesh


def run(get, name, corner, output):
    if (
        output.suffix.lower() != ".html"
        or output.exists()
        or output.is_symlink()
        or output.resolve().is_relative_to(ROOT.parents[1])
    ):
        raise ValueError("choose a new .html outside the source repository")
    roster = population()
    bank = load_lock(RECEIPT, roster)
    if corner not in CORNERS:
        raise ValueError("unknown corner")
    r = roster[name]
    prior = bank[name][corner - 1]
    if prior["failure"] or len(prior["ct"]) != 64 or len(prior["order"]) != 64:
        raise ValueError("this example requires two available charts")
    if int(prior["corner"]) != corner:
        raise ValueError("unexpected roster")
    origin = r["origin_xyz"]
    raw = verify(get(name, "ct", r["ct"]), r["ct"])
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        source = Path(work) / "input.nrrd"
        result = Path(work) / "paired"
        source.write_bytes(raw)
        info = cli(
            "grow",
            source,
            result,
            "--origin",
            *origin,
            "--nrrd-axes",
            "zyx",
            "--volume-id",
            r["ct"]["url"].split("/")[-2],
            "--voxel-um",
            7.91,
            "--auto",
            "--center",
            *CENTERS[corner],
        )
        sig = info["comparison_sha256"]
        if info["xyz"] != {m: prior[m] for m in ("ct", "order")}:
            raise ValueError("positions differ from frozen forecast")
        if mesh.fingerprint(mesh.channel(result / "review.tif")) != prior["flags"]:
            raise ValueError("flag map differs from frozen forecast")
        data = viewer.replay(result, sig, source, origin=origin, nrrd_axes="zyx")
        if len(data["marks"]) != info["marked"]:
            raise ValueError("flag inventory")
    return dict(
        case=name,
        corner=corner,
        ct_sha256=r["ct"]["sha256"],
        **viewer.save(data, output),
    )


def main(get=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=get is None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--case", default="blind_01", choices=population())
    parser.add_argument("--corner", type=int, choices=CORNERS, default=6)
    q = parser.parse_args()
    if get is None:
        get = Cache(q.cache, q.download)
    print(json.dumps(run(get, q.case, q.corner, q.output), sort_keys=True))


if __name__ == "__main__":
    main()
