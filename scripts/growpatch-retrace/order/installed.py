"""Exercise the installed CLI on a complete cube, one start at a time.

Keep output and any downloaded source outside the repository. If output of
the three commands is needed for inspection, pass --keep with a new folder.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import tempfile
import subprocess
import sys
import time
from contextlib import nullcontext
from growpatch_retrace import mesh
from study.sources import Cache, DIR, verify
from study.north import CENTERS
from .experiment import CORNERS, population, load_lock, write, RECEIPT


def cli(*args):
    p = subprocess.run(
        [sys.executable, "-B", "-m", "growpatch_retrace_order", *map(str, args)],
        text=True,
        capture_output=True,
    )
    if p.returncode:
        raise ValueError(p.stderr)
    return json.loads(p.stdout)


def perform(get, case, lock, keep=None):
    bank = population()
    item = bank[case]
    rows = []
    raw = verify(get(case, "ct", item["ct"]), item["ct"])
    if keep is not None:
        if keep.resolve().is_relative_to(DIR.parent):
            raise ValueError("write outside source")
        keep.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "source.nrrd"
        path.write_bytes(raw)
        inp = ["--nrrd-axes", "zyx", "--origin", *item["origin_xyz"]]
        vid = item["ct"]["url"].split("/")[-2]
        for j, q in zip(CORNERS, lock, strict=True):
            if (
                q["case"] != case
                or q["corner"] != str(j)
                or q["failure"]
                or len(q["ct"]) != 64
            ):
                raise ValueError(
                    "example requires a supported base chart at every start"
                )
            with (
                nullcontext(keep) if keep is not None else tempfile.TemporaryDirectory()
            ) as td:
                dest = Path(td) / ("corner-" + str(j))
                start = time.perf_counter()
                data = cli(
                    "grow",
                    path,
                    dest,
                    *inp,
                    "--volume-id",
                    vid,
                    "--voxel-um",
                    7.91,
                    "--auto",
                    "--center",
                    *CENTERS[j],
                )
                seconds = time.perf_counter() - start
                sig = data["comparison_sha256"]
                stored = cli("verify", dest, "--expected", sig)
                replay = cli("replay", dest, path, *inp, "--expected", sig)
                if stored != data or replay != dict(data, replayed=True):
                    raise ValueError("replay differs")
                mark = mesh.fingerprint(mesh.channel(dest / "review.tif"))
                if mark != q["flags"]:
                    raise ValueError("flag mismatch")
                for name in ("ct", "order"):
                    if data["xyz"].get(name) != q[name]:
                        raise ValueError("chart mismatch")
                rows.append(
                    dict(
                        case=case,
                        corner=j,
                        comparison_sha256=sig,
                        ct=q["ct"],
                        order=q["order"],
                        flags=mark,
                        marked=data["marked"],
                        accepted=data["baseline_sites"],
                        wall_seconds=round(seconds, 5),
                    )
                )
                print(
                    case,
                    j,
                    rows[-1]["wall_seconds"],
                    data["marked"],
                    "replayed",
                    flush=True,
                )
    return rows


def main(get=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--case", default="blind_01")
    parser.add_argument("--lock", type=Path, default=RECEIPT)
    parser.add_argument("--cache", type=Path, required=get is None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--keep", type=Path)
    opt = parser.parse_args()
    if get is None:
        get = Cache(opt.cache, opt.download)
    forecasts = load_lock(opt.lock, population())[opt.case]
    rows = perform(get, opt.case, forecasts, opt.keep)
    print(write(opt.csv, rows))


if __name__ == "__main__":
    main()
