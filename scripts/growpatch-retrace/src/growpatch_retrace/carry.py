"""CLI for a one-seed strip across a shared cube face."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from . import __version__
from .geometry import triple, unit
from . import mesh, ribbon
from .volume import volume


def checked_meta(a, info):
    o = triple(info["origin"], "origin")
    axis = info["axis"]
    sign = info["sign"]
    if (
        type(axis) != int
        or axis not in (0, 1, 2)
        or type(sign) != int
        or sign not in (1, -1)
    ):
        raise ValueError("travel direction")
    dims = np.array([256, 256, 256])
    dims[axis] = 512
    if (
        not np.array_equal(o, o.astype(int))
        or o.min() < 0
        or o.max() + 512 > 2**18
        or not np.array_equal(dims[::-1], info["shape"])
    ):
        raise ValueError("two-tile geometry")
    p = triple(info["seed"], "anchor")
    delta = p - o - np.eye(3)[axis] * (0 if sign == 1 else 256)
    if np.any(delta < 4) or np.any(delta > 251):
        raise ValueError("departure position")
    n = unit(triple(info["normal"], "normal"))
    if abs(n[axis]) > 0.80:
        raise ValueError("steep")
    f = ribbon.frame(axis, sign, n)
    if not np.allclose(info["frame"], f, rtol=0.0, atol=1.0e-10):
        raise ValueError("basis")
    actual = ribbon.inspect_strip(a, p, np.array(info["frame"]), info["shape"], o)
    if set(actual) != set(info["geometry"]) or not all(
        np.isclose(v, info["geometry"][k], rtol=1.0e-10, atol=1.0e-10)
        for k, v in actual.items()
    ):
        raise ValueError("geometry metrics")
    if type(info["profiles"]) != int or info["profiles"] not in (1, 2, 3):
        raise ValueError("profile count")
    good = a[(a >= 0).all(-1)]
    depth = sign * (good[:, axis].astype(float) - o[axis] - 255.5)
    return dict(
        receiving_vertices=int((depth > 0).sum()),
        maximum_reach_voxels=float(depth.max(initial=0.0)),
    )


def verify(path, expected=None):
    path = Path(path)
    raw = mesh.safe(path / "strip.json").read_bytes()
    if expected is not None and mesh.sha(raw) != expected:
        raise ValueError("strip digest differs")
    r = json.loads(raw)
    if r.get("version") != __version__ or mesh.canonical(r) != raw:
        raise ValueError("receipt")
    folder = path / "surface"
    if folder.is_symlink() or set(r["files"]) != {
        "x.tif",
        "y.tif",
        "z.tif",
        "meta.json",
    }:
        raise ValueError("surface inventory")
    for k, h in r["files"].items():
        if mesh.file_hash(mesh.safe(folder / k)) != h:
            raise ValueError("modified " + k)
    xyz = mesh.read_xyz(folder)
    if mesh.fingerprint(xyz) != r["xyz_sha256"]:
        raise ValueError("coordinate digest differs")
    depths = [np.dtype(t["dtype"]).itemsize for t in r["tiles"]]
    if (
        len(depths) != 2
        or set(depths) - {1, 2}
        or r.get("alignment")
        != ("native" if depths[0] == depths[1] else "uint8 times 256")
    ):
        raise ValueError("tile alignment record")
    if checked_meta(xyz, r) != r["travel"]:
        raise ValueError("incorrect reach")
    if json.loads((folder / "meta.json").read_text()) != mesh.describe(
        xyz, r["geometry"], r["volume_id"], r["voxel_um"]
    ):
        raise ValueError("metadata difference")
    return r


def write(path, tiles, xyz, info, volume_id, um, anchor=None):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    ribbon.inputs(tiles, info["origin"], info["axis"], info["sign"])
    reach = checked_meta(xyz, info)
    source = [dict(sha256=mesh.fingerprint(t), dtype=t.dtype.str) for t in tiles]
    meta = mesh.describe(xyz, info["geometry"], volume_id, um)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".ribbon-") as td:
        root = Path(td) / "result"
        surface = root / "surface"
        surface.mkdir(parents=True)
        for j, k in enumerate("xyz"):
            mesh.save_plane(surface / (k + ".tif"), xyz[..., j])
        (surface / "meta.json").write_bytes(mesh.canonical(meta))
        receipt = dict(
            version=__version__,
            **info,
            volume_id=volume_id,
            voxel_um=float(um),
            tiles=source,
            xyz_sha256=mesh.fingerprint(xyz),
            anchor=anchor,
            travel=reach,
            files={f.name: mesh.file_hash(f) for f in sorted(surface.iterdir())},
        )
        (root / "strip.json").write_bytes(mesh.canonical(receipt))
        digest = mesh.file_hash(root / "strip.json")
        verify(root, digest)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        os.rename(root, path)
    return digest


def parser():
    p = argparse.ArgumentParser(
        prog="python -m growpatch_retrace.carry",
        description="Propose a strip across the face between adjacent 256³ cubes",
    )
    group = p.add_subparsers(dest="action", required=True)
    verify = group.add_parser("verify")
    verify.add_argument("output", type=Path)
    verify.add_argument("--expected")
    g = group.add_parser("grow")
    g.add_argument("output", type=Path)
    raw = g.add_mutually_exclusive_group(required=True)
    raw.add_argument(
        "--tiles",
        nargs=2,
        type=Path,
        metavar=("LOW", "HIGH"),
        help="two adjacent local cubes ordered by increasing coordinate",
    )
    raw.add_argument(
        "--level",
        type=Path,
        help="one shared ZYX array at level zero, based at world origin",
    )
    g.add_argument("--nrrd-axes", choices=("xyz", "zyx"))
    g.add_argument(
        "--origin",
        nargs=3,
        type=int,
        required=True,
        metavar=("X", "Y", "Z"),
        help="XYZ origin of lower cube",
    )
    g.add_argument("--axis", choices=list("xyz"), required=True)
    g.add_argument("--reverse", action="store_true", help="depart the higher cube")
    g.add_argument("--volume-id", required=True)
    g.add_argument("--voxel-um", required=True, type=float)
    source = g.add_mutually_exclusive_group(required=True)
    source.add_argument("--auto", action="store_true")
    source.add_argument("--seed", nargs=3, type=float)
    source.add_argument("--mesh", type=Path)
    g.add_argument("--quad", nargs=2, type=int)
    g.add_argument("--normal", nargs=3, type=float)
    return p


def execute(opt):
    path = opt.output
    if opt.action == "verify":
        r = verify(path, opt.expected)
        return {"geometry": r["geometry"], "travel": r["travel"]}
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    for s in [*(opt.tiles or []), opt.level, opt.mesh]:
        if s is not None and path.resolve().is_relative_to(s.resolve()):
            raise ValueError("write outside all sources")
    if (opt.mesh is None) != (opt.quad is None) or (opt.seed is None) != (
        opt.normal is None
    ):
        raise ValueError("pair --mesh with --quad, or --seed with --normal")
    point = opt.seed
    normal = opt.normal
    anchor = None
    if opt.mesh:
        point, axes, anchor = mesh.from_quad(opt.mesh, *opt.quad, opt.volume_id)
        normal = axes[2]
    axis = "xyz".index(opt.axis)
    starts = [
        tuple(opt.origin),
        tuple(int(k) + (256 if i == axis else 0) for i, k in enumerate(opt.origin)),
    ]
    tiles = []
    if opt.level and opt.nrrd_axes is not None:
        raise ValueError("use --nrrd-axes only with two NRRD inputs")
    for j, start in enumerate(starts):
        if opt.tiles:
            a, base = volume(opt.tiles[j], origin=start, nrrd_axes=opt.nrrd_axes)
        else:
            box = start[::-1] + tuple(q + 256 for q in start[::-1])
            a, base = volume(opt.level, box=box)
        if base != start:
            raise ValueError("tile order or origin")
        tiles.append(a)
    xyz, info = ribbon.strip(
        tiles, opt.origin, axis, -1 if opt.reverse else 1, point=point, normal=normal
    )
    digest = write(path, tiles, xyz, info, opt.volume_id, opt.voxel_um, anchor)
    return dict(
        strip_sha256=digest,
        output=str(path / "surface"),
        geometry=info["geometry"],
        travel=checked_meta(xyz, info),
    )


def main(args=None):
    p = parser()
    try:
        result = execute(p.parse_args(args))
    except (OSError, ValueError, TypeError, IndexError, KeyError, ImportError) as e:
        p.error(str(e))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
