"""Exercise the installed CLI on a real named GrowPatch control.

Reformat a public stock mesh as a tifxyz directory without changing its XYZ
coordinates. Use one complete quad for a new trace. Verify and keep the new
surface only. No access to instance labels. Run from the retrace project root.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

from growpatch_retrace.mesh import fingerprint, save_plane, canonical, verify, read_xyz
from growpatch_retrace.geometry import Unsupported
from study.predict import existing
from study.sources import Cache, DIR, read, stock


def prepare(cache, name, folder):
    control = read(DIR / "controls.json")[name]
    site = read(DIR / "inputs.json")[name]
    base = stock(cache, name, "stock_1", control["stock_1"])
    point, axes, quad = existing(base, site["seed_xyz"])
    volume_id = "PHercParis4-7.91um"
    folder.mkdir(exist_ok=False)
    for k, v in enumerate("xyz"):
        save_plane(folder / (v + ".tif"), base[..., k])
    meta = dict(
        format="tifxyz",
        type="seg",
        name=folder.name,
        uuid=folder.name,
        scale=[0.125, 0.125],
        target_volume=volume_id,
    )
    (folder / "meta.json").write_bytes(canonical(meta))
    if not np.array_equal(read_xyz(folder), base):
        raise ValueError("control changed")
    return site, quad, volume_id


def exercise(cache, name, folder, nrrd, output, exact=True):
    source = folder / "control"
    try:
        site, quad, volume_id = prepare(cache, name, source)
    except Unsupported as e:
        if exact:
            saved = read(DIR.parent / "evidence/forecasts.json")[name]["methods"][
                "patch"
            ]
            if saved.get("failure") != str(e):
                raise ValueError("unexpected abstention") from e
        return {"case": name, "abstention": str(e)}
    cmd = [sys.executable, "-B", "-m", "growpatch_retrace"]

    def invoke(args):
        ret = subprocess.run([*cmd, *map(str, args)], capture_output=True, text=True)
        if ret.returncode:
            raise RuntimeError(ret.stderr)
        return json.loads(ret.stdout)

    resp = invoke(
        [
            "grow",
            nrrd,
            output,
            "--mesh",
            source,
            "--quad",
            quad["row"],
            quad["col"],
            "--volume-id",
            volume_id,
            "--voxel-um",
            "7.91",
            "--nrrd-axes",
            "zyx",
            "--origin",
            *site["origin_xyz"],
        ]
    )
    trace = resp["trace_sha256"]
    geom = invoke(["verify", output, "--expected", trace])
    r = verify(output, trace)
    if exact:
        saved = read(DIR.parent / "evidence/forecasts.json")[name]["methods"]["patch"]
        if saved.get("xyz") != r["xyz_sha256"]:
            raise ValueError("different numerical trace")
    if r["anchor"]["xyz_sha256"] != fingerprint(read_xyz(source)):
        raise ValueError("starting control changed")
    if r["geometry"] != geom or resp["geometry"] != geom:
        raise ValueError("different geometry")
    return dict(
        case=name,
        row=quad["row"],
        column=quad["col"],
        trace_sha256=trace,
        xyz_sha256=r["xyz_sha256"],
        **geom,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=sorted(read(DIR / "controls.json")))
    p.add_argument("output", type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument(
        "--portable",
        action="store_true",
        help="check receipt and geometry only without exact cross-machine XYZ agreement",
    )
    arg = p.parse_args()
    cache = Cache(arg.cache, arg.download)
    arg.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=arg.output.parent) as folder:
        folder = Path(folder)
        nrrd = folder / "scan.nrrd"
        site = read(DIR / "inputs.json")[arg.name]
        nrrd.write_bytes(cache(arg.name, "ct", site["ct"]))
        print(
            json.dumps(
                exercise(cache, arg.name, folder, nrrd, arg.output, not arg.portable),
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
