"""Commands for VC3D users. Inputs and previous runs remain unchanged."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from . import retrace, __version__
from .volume import volume
from .seed import propose
from .mesh import from_quad, write, verify


def parser():
    p = argparse.ArgumentParser(
        prog="growpatch-retrace",
        description="Recover a local papyrus surface around a surveyed point or an accepted GrowPatch quad.",
    )
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(dest="action", required=True)
    g = commands.add_parser("grow", help="produce a new local tifxyz proposal")
    g.add_argument(
        "volume", type=Path, help="local .npy, attached .nrrd or Zarr v2 array level"
    )
    g.add_argument("output", type=Path, help="new output directory")
    group = g.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--mesh", type=Path, help="existing tifxyz folder in world coordinates"
    )
    group.add_argument("--seed", nargs=3, type=float, metavar=("X", "Y", "Z"))
    group.add_argument(
        "--auto",
        action="store_true",
        help="propose one CT ridge near the crop center. The ridge may lie on any sheet",
    )
    g.add_argument(
        "--quad",
        nargs=2,
        type=int,
        metavar=("ROW", "COLUMN"),
        help="zero-based upper left corner of a trusted mesh cell",
    )
    g.add_argument("--normal", nargs=3, type=float, metavar=("NX", "NY", "NZ"))
    g.add_argument(
        "--tangent", nargs=3, type=float, help="direction of increasing columns (XYZ)"
    )
    g.add_argument(
        "--guide", nargs=3, type=float, help="direction of increasing rows (XYZ)"
    )
    g.add_argument(
        "--nrrd-axes", choices=("xyz", "zyx"), help="order of NRRD sizes, fastest first"
    )
    g.add_argument(
        "--origin",
        nargs=3,
        type=int,
        metavar=("X", "Y", "Z"),
        help="origin of input array before cropping",
    )
    g.add_argument(
        "--box",
        nargs=6,
        type=int,
        metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"),
        help="half-open ZYX crop",
    )
    g.add_argument("--kind", choices=("ct", "midpoints"), default="ct")
    g.add_argument(
        "--extent", type=int, default=128, help="even half-width, 16..128 voxels"
    )
    g.add_argument("--volume-id", required=True)
    g.add_argument("--voxel-um", type=float, required=True)
    v = commands.add_parser(
        "verify", help="check the files and geometry of a saved result"
    )
    v.add_argument("result", type=Path)
    v.add_argument(
        "--expected", help="SHA-256 of trace.json from an independent record"
    )
    return p


def execute(opt):
    if opt.action == "verify":
        return verify(opt.result, opt.expected)["geometry"]
    if opt.output.exists() or opt.output.is_symlink():
        raise FileExistsError(opt.output)
    for source in (opt.volume, opt.mesh):
        if source is not None and opt.output.resolve().is_relative_to(source.resolve()):
            raise ValueError("place the output outside the source")
    anchor = None
    if opt.auto:
        if opt.kind != "ct" or any(
            v is not None for v in (opt.quad, opt.normal, opt.tangent, opt.guide)
        ):
            raise ValueError("--auto uses CT and accepts no survey or mesh options")
    elif opt.mesh is not None:
        if opt.quad is None or any(
            a is not None for a in (opt.normal, opt.tangent, opt.guide)
        ):
            raise ValueError("use --quad with --mesh only, without direction flags")
        point, f, anchor = from_quad(opt.mesh, *opt.quad, opt.volume_id)
        tangent, guide, normal = f
    else:
        if opt.quad is not None or opt.normal is None:
            raise ValueError("a surveyed --seed requires --normal and excludes --quad")
        point, normal, tangent, guide = opt.seed, opt.normal, opt.tangent, opt.guide
    a, origin = volume(opt.volume, opt.box, opt.origin, nrrd_axes=opt.nrrd_axes)
    if opt.auto:
        point, f, details = propose(a, origin)
        tangent, guide, normal = f
        anchor = {"auto": details}
    trace = retrace(
        a,
        point,
        normal,
        tangent=tangent,
        guide=guide,
        origin=origin,
        kind=opt.kind,
        extent=opt.extent,
    )
    sig = write(
        opt.output,
        trace,
        a,
        point,
        origin,
        opt.kind,
        opt.volume_id,
        opt.voxel_um,
        anchor=anchor,
    )
    return dict(
        trace_sha256=sig, geometry=trace.geometry, output=str(opt.output / "surface")
    )


def main(argv=None):
    p = parser()
    try:
        report = execute(p.parse_args(argv))
    except (ValueError, TypeError, KeyError, OSError, ImportError, IndexError) as e:
        p.error(str(e))
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
