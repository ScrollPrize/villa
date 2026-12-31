"""Register a 256³ NRRD against level-zero CT, then optionally grow a surface.

The target reference must be a local ZYX .npy volume or a Zarr v2 array
with a known zero origin on the same grid. No network, labels or raw export.
"""

import argparse, json
from pathlib import Path

import numpy as np
from . import retrace, propose
from .mesh import fingerprint, from_quad, sha, write
from .volume import nrrd, volume
from .orient import align, points


def regions(o, wide):
    """The two disjoint 32³ probes, or wider sampling inside a separate chunk."""
    center = (o + 128) // 128
    if wide:
        offset = center * 128 - o
        for side in range(2):
            indices = np.random.default_rng(12037 + side).choice(
                64 * 128 * 128, 65536, replace=False
            )
            coords = np.array(np.unravel_index(indices, (64, 128, 128)))
            coords[0] += 64 * side
            yield coords + offset[:, None]
    else:
        mid = center * 128 + 64 - o
        other = np.where(o % 128 <= 64, (128 - o % 128) // 2, 256 - (o % 128) // 2)
        for k in (0, 2):
            where = mid.copy()
            where[k] = other[k]
            yield points(where)


def reference(path, absolute):
    lower = absolute.min(axis=1)
    upper = absolute.max(axis=1) + 1
    # For wide probes read the full enclosing chunk, even at an extreme sample.
    size = upper - lower
    if np.any(size < 32):
        raise ValueError("reference region too small")
    box = list(map(int, np.r_[lower, upper]))
    patch, origin = volume(path, box=box)
    if tuple(origin) != tuple(lower[::-1]):
        raise ValueError("unexpected reference origin")
    return patch[tuple(absolute - lower[:, None])]


def registered(source, origin, query, *, wide=False):
    """Read raw NRRD bytes. Query receives absolute ZYX coordinates."""
    o = np.asarray(origin)
    if (
        o.shape != (3,)
        or o.dtype.kind not in "iu"
        or (o < 0).any()
        or np.max(o) > 2**18 - 256
    ):
        raise ValueError("XYZ origin must be a nonnegative integer triplet")
    o = o.astype(int)
    a, header = nrrd(source, "zyx")
    if a.shape != (256, 256, 256):
        raise ValueError("historical 256-cube required")
    if header is not None and tuple(header) not in (tuple(o), tuple(o[::-1])):
        raise ValueError("header conflicts with both origin conventions")
    cases = []
    receipts = []
    for coords in regions(o[::-1], wide):
        pos = coords + o[::-1, None]
        values = query(pos)
        cases.append((coords, values))
        receipts.append(
            dict(
                n=pos.shape[1],
                lower_zyx=pos.min(1).tolist(),
                upper_inclusive_zyx=pos.max(1).tolist(),
                positions_sha256=fingerprint(pos.astype("<i8")),
                reference_sha256=fingerprint(values),
            )
        )
    spec = align(a, *cases)
    oriented = spec.apply(a)
    report = dict(
        nrrd_sha256=sha(source),
        header_read_as_zyx=header,
        origin_xyz=o.tolist(),
        array_sha256=fingerprint(oriented),
        layout_from_zyx=spec.info(),
        reference_probes=receipts,
        mode="wide" if wide else "off-center",
    )
    return oriented, report


def execute(opt):
    if opt.cube.stat().st_size > 40 * 1024**2:
        raise ValueError("oversize cube")
    if opt.reference.is_file() and opt.reference.suffix.lower() != ".npy":
        raise ValueError("supply the full Zarr level or .npy reference")
    if opt.action == "grow":
        if opt.output.exists() or opt.output.is_symlink():
            raise FileExistsError(opt.output)
        for path in (opt.reference, opt.cube, opt.mesh):
            if path is not None and opt.output.resolve().is_relative_to(path.resolve()):
                raise ValueError("write outside source directories")
    a, report = registered(
        opt.cube.read_bytes(),
        opt.origin,
        lambda p: reference(opt.reference, p),
        wide=opt.wide,
    )
    if opt.action == "check":
        return report
    if opt.auto:
        if opt.normal or opt.quad or opt.tangent or opt.guide:
            raise ValueError("--auto takes no other start options")
        p, axes, details = propose(a, opt.origin)
        u, v, n = axes
        anchor = {"auto": details}
    elif opt.mesh:
        if not opt.quad or opt.normal or opt.tangent or opt.guide:
            raise ValueError("supply --mesh and --quad only")
        p, axes, anchor = from_quad(opt.mesh, *opt.quad, opt.volume_id)
        u, v, n = axes
    else:
        if not opt.normal or opt.quad:
            raise ValueError("supply --seed and --normal without --quad")
        p, u, v, n = opt.seed, opt.tangent, opt.guide, opt.normal
        anchor = {}
    trace = retrace(a, p, n, origin=opt.origin, tangent=u, guide=v, extent=opt.extent)
    key = write(
        opt.output,
        trace,
        a,
        p,
        opt.origin,
        "ct",
        opt.volume_id,
        opt.voxel_um,
        anchor=dict(registration=report, start=anchor),
    )
    return dict(
        trace_sha256=key,
        geometry=trace.geometry,
        output=str(opt.output / "surface"),
        registration=report,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    inspect = actions.add_parser(
        "check", help="print the registration without writing a volume"
    )
    grow = actions.add_parser(
        "grow", help="register, grow in world coordinates and save a new tifxyz"
    )
    for c in (inspect, grow):
        c.add_argument("cube", type=Path, help="attached NRRD file")
        c.add_argument(
            "--origin", type=int, nargs=3, required=True, metavar=("X", "Y", "Z")
        )
        c.add_argument(
            "--reference", type=Path, required=True, help="full CT level, XYZ origin 0"
        )
        c.add_argument(
            "--wide", action="store_true", help="use the wider center-chunk samples"
        )
    grow.add_argument("output", type=Path)
    g = grow.add_mutually_exclusive_group(required=True)
    g.add_argument("--seed", nargs=3, type=float)
    g.add_argument("--mesh", type=Path)
    g.add_argument("--auto", action="store_true")
    grow.add_argument("--quad", nargs=2, type=int)
    for name in ("normal", "tangent", "guide"):
        grow.add_argument("--" + name, nargs=3, type=float)
    grow.add_argument("--volume-id", required=True)
    grow.add_argument("--voxel-um", required=True, type=float)
    grow.add_argument("--extent", type=int, default=128)
    return p


def main():
    p = parser()
    try:
        print(json.dumps(execute(p.parse_args()), sort_keys=True, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, IndexError, ImportError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
