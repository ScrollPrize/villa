"""Local sparse-surface editor. The review step can be run without CT."""

import argparse, json
from pathlib import Path
from .operator import METHODS, Local, reconstruct, verify, write


def main(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fill", "verify", "replay"):
        a = sub.add_parser(name)
        a.add_argument("destination", type=Path)
        if name != "verify":
            a.add_argument("survey", type=Path, help="sparse tifxyz anchors directory")
            a.add_argument(
                "scan", type=Path, help="8-bit ZYX NPY or local Zarr v2 level"
            )
            a.add_argument(
                "--origin",
                type=int,
                nargs=3,
                default=[0, 0, 0],
                metavar=("X", "Y", "Z"),
            )
            a.add_argument("--volume-id", required=True)
            a.add_argument("--voxel-um", required=True, type=float)
            a.add_argument("--step", type=int, default=32)
            a.add_argument("--method", choices=METHODS, default="transport")
    par = p.parse_args(args)
    try:
        if par.cmd == "verify":
            got = verify(par.destination)
        else:
            for source in (par.survey, par.scan):
                if par.destination.resolve().is_relative_to(source.resolve()):
                    raise ValueError("use a separate directory outside the input")
            if par.cmd == "fill" and (
                par.destination.exists() or par.destination.is_symlink()
            ):
                raise FileExistsError(par.destination)
            res = reconstruct(
                par.survey,
                Local(par.scan, par.origin),
                par.volume_id,
                par.voxel_um,
                par.step,
                par.method,
            )
            if par.cmd == "fill":
                got = write(par.destination, *res)
            else:
                got = verify(par.destination)
                expected = dict(got)
                del expected["files"]
                meta = json.loads((par.destination / "surface/meta.json").read_text())
                # Verify old registered proposals by their original method and inputs.
                if expected["version"] == "0.1.0":
                    expected["version"] = res[2]["version"]
                if res[2] != expected or res[1] != meta:
                    raise ValueError("proposal or CT profile differs on replay")
    except (OSError, KeyError, TypeError, ValueError, IndexError, RuntimeError) as e:
        p.error(str(e))
    print(
        json.dumps(
            dict(
                ok=True,
                command=par.cmd,
                method=got["method"],
                anchors=got["anchors"],
                quads=got["geometry"]["quads"],
                xyz_sha256=got["geometry"]["xyz_sha256"],
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
