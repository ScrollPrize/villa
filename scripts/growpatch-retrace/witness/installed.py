"""Exercise all eight growth and review commands on one real CT cube. No label access."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import subprocess
import sys
import tempfile

from growpatch_retrace import mesh
from growpatch_witness import cli, policy
from order import experiment as exp, installed as earlier
from study.sources import DIR, Cache, verify
from study.north import CENTERS
from .trial import decision_hash, require


def run(dest, name, get, keep=None):
    bank = exp.population()
    entry = bank[name]
    prior = exp.load_lock(exp.RECEIPT, bank)[name]
    options = ["--nrrd-axes", "zyx", "--origin", *map(str, entry["origin_xyz"])]
    volume_id = entry["ct"]["url"].split("/")[-2]
    rows = []
    if keep is not None:
        if keep.resolve().is_relative_to(DIR.parent):
            raise ValueError("keep CT outside source")
        keep.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "scan.nrrd"
        path.write_bytes(verify(get(name, "ct", entry["ct"]), entry["ct"]))
        a, origin = cli.volume(path, None, entry["origin_xyz"], nrrd_axes="zyx")
        for n, row in zip(exp.CORNERS, prior, strict=True):
            if not row["ct"] or row["failure"]:
                raise ValueError("example requires eight complete starts")
            here = (keep or root) / str(n)
            here.mkdir()
            pair, view = here / "pair", here / "view"
            comparison = earlier.cli(
                "grow", path, pair, *options, "--volume-id", volume_id, "--voxel-um", "7.91",
                "--auto", "--center", *CENTERS[n],
            )
            for k in ("ct", "order"):
                require(comparison["xyz"][k] == row[k], "historic " + k)
            signature = comparison["comparison_sha256"]
            require(mesh.fingerprint(mesh.channel(pair / "review.tif")) == row["flags"],
                    "historic flags")
            r = subprocess.run([sys.executable, "-B", "-m", "growpatch_witness", str(path),
                                str(pair), str(view), *options, "--expected", signature],
                               text=True, check=True, capture_output=True)
            checked = json.loads(r.stdout)
            require(mesh.file_hash(view / "review.json") == checked["review_sha256"], "receipt")
            report = json.loads((view / "review.json").read_bytes())
            require(report["comparison_sha256"] == signature, "review source")
            for filename, digest in report["files"].items():
                require(mesh.file_hash(view / filename) == digest, "review file")
            base, ref = cli.trace(pair / "ct")
            alt = cli.trace(pair / "order")[0]
            first, second = policy.review(a, origin, base, alt)
            summary = cli.report(first, second, signature, ref["voxel_um"])
            require(all(report[k] == v for k, v in summary.items()), "review selections")
            rows.append(dict(case=name, corner=n, comparison=signature,
                             review=checked["review_sha256"], digest=decision_hash((first, second)),
                             pick=report["experimental_choice"], ablation=report["matched_choice"],
                             eligible=report["eligible"], flags=report["flagged"]))
            print(name, n, "paired CT and review verified", flush=True)
    print(exp.write(dest, rows))


def main(get=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--case", default="external_01")
    p.add_argument("--cache", type=Path, required=get is None)
    p.add_argument("--download", action="store_true")
    p.add_argument("--keep", type=Path)
    args = p.parse_args()
    run(args.output, args.case, Cache(args.cache, args.download) if get is None else get,
        args.keep)


if __name__ == "__main__":
    main()
