"""Create and verify two separate tifxyz proposals from a local scan."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import numpy as np
from growpatch_retrace import mesh, propose, Unsupported
from growpatch_retrace.volume import volume
from . import __version__, compare, flags


def vector(v):
    return None if v is None else np.asarray(v, dtype=float).tolist()


def automatic(a, o, center):
    if center is None:
        return propose(a, o)
    lo = np.asarray(center) - 64
    if (lo < 0).any() or (lo + 128 > np.asarray(a.shape)).any():
        raise ValueError("automatic center requires a full 128-cubed box")
    return propose(a[tuple(slice(i, i + 128) for i in lo)], np.asarray(o) + lo[::-1])


def survey(opt, a, o):
    directions = (opt.normal, opt.tangent, opt.guide)
    if opt.auto:
        if opt.quad is not None or any(d is not None for d in directions):
            raise ValueError("automatic placement takes no directions or cell")
        p, f, info = automatic(a, o, opt.center)
        anchor = dict(auto=info, center_zyx=opt.center)
    elif opt.mesh is not None:
        if (
            opt.quad is None
            or opt.center is not None
            or any(d is not None for d in directions)
        ):
            raise ValueError("supply one --quad for the mesh and no directions")
        p, f, anchor = mesh.from_quad(opt.mesh, *opt.quad, opt.volume_id)
    else:
        if opt.normal is None or opt.quad is not None or opt.center is not None:
            raise ValueError(
                "a surveyed point needs --normal and no automatic or mesh options"
            )
        p = opt.seed
        f = (opt.tangent, opt.guide, opt.normal)
        anchor = None
    return dict(
        point=vector(p),
        normal=vector(f[2]),
        tangent=vector(f[0]),
        guide=vector(f[1]),
        extent=opt.extent,
    ), anchor


def build(opt):
    dest = opt.output
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    for source in (opt.volume, opt.mesh):
        if source is not None and dest.resolve().is_relative_to(source.resolve()):
            raise ValueError("output must be outside the source")
    a, o = volume(opt.volume, opt.box, opt.origin, nrrd_axes=opt.nrrd_axes)
    survey_record, anchor = survey(opt, a, o)
    run = compare(a, origin=o, **survey_record)
    ct, alternative = (run.charts[k] for k in ("ct", "order"))
    if ct is None:
        raise Unsupported("no ordinary chart to review")
    mark = flags(ct, alternative).astype("u1")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".compare-") as d:
        root = Path(d) / "result"
        root.mkdir()
        entries = {}
        for name, r in run.charts.items():
            if r is None:
                continue
            entries[name] = mesh.write(
                root / name,
                r,
                a,
                survey_record["point"],
                o,
                "ct",
                opt.volume_id,
                opt.voxel_um,
                anchor=dict(source=anchor, operator=name),
            )
        mesh.save_plane(root / "review.tif", mark)
        record = dict(
            version=__version__,
            survey=survey_record,
            traces=entries,
            profiles=run.profiles,
            abstentions=run.unavailable,
            marked=int(mark.sum()),
            baseline_sites=int(ct.valid.sum()),
            review_file=mesh.file_hash(root / "review.tif"),
            review_array=mesh.fingerprint(mark),
        )
        path = root / "comparison.json"
        path.write_bytes(mesh.canonical(record))
        digest = mesh.file_hash(path)
        summary = verify(root, digest)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        os.rename(root, dest)
    return summary


def verify(path, expected=None, *, scan=None):
    root = Path(path)
    if root.is_symlink():
        raise ValueError("symlink as result")
    raw = mesh.safe(root / "comparison.json").read_bytes()
    digest = mesh.sha(raw)
    if expected is not None and expected != digest:
        raise ValueError("comparison digest differs")
    record = json.loads(raw)
    if record.get("version") != __version__ or mesh.canonical(record) != raw:
        raise ValueError("invalid comparison format")
    traces = record["traces"]
    keys = set(traces)
    if (
        keys not in ({"ct"}, {"ct", "order"})
        or set(record["abstentions"]) != {"ct", "order"} - keys
    ):
        raise ValueError("invalid chart inventory")
    if {x.name for x in root.iterdir()} != {"comparison.json", "review.tif", *keys}:
        raise ValueError("unexpected output")
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("symlink in output")
    refs = {}
    shapes = {}
    for k in traces:
        q = root / k
        r = refs[k] = mesh.verify(q, traces[k])
        if (
            r["anchor"]["operator"] != k
            or r["kind"] != "ct"
            or r["seed"] != record["survey"]["point"]
        ):
            raise ValueError("different anchor or operator")
        xyz = mesh.read_xyz(q / "surface")
        if len(xyz) != 1 + record["survey"]["extent"]:
            raise ValueError("wrong chart extent")
        shapes[k] = SimpleNamespace(
            xyz=xyz, valid=(xyz >= 0).all(-1), axes=np.asarray(r["frame"])
        )
    ct = refs["ct"]
    for field in (
        "seed",
        "frame",
        "origin",
        "shape",
        "volume_id",
        "voxel_um",
        "input_sha256",
        "input_dtype",
    ):
        if any(r[field] != ct[field] for r in refs.values()):
            raise ValueError("different " + field)
    if any(r["anchor"]["source"] != ct["anchor"]["source"] for r in refs.values()):
        raise ValueError("different starting references")
    mark = mesh.channel(root / "review.tif")
    if mark.dtype != np.dtype("u1") or not np.array_equal(
        mark, flags(shapes["ct"], shapes.get("order"))
    ):
        raise ValueError("review map differs from the exported surfaces")
    if (
        int(mark.sum()) != record["marked"]
        or record["baseline_sites"] != int(shapes["ct"].valid.sum())
        or record["review_array"] != mesh.fingerprint(mark)
        or record["review_file"] != mesh.file_hash(root / "review.tif")
    ):
        raise ValueError("review digest or counts")
    if scan is not None:
        a, o = scan
        if (
            ct["input_dtype"] != a.dtype.str
            or ct["shape"] != list(a.shape)
            or not np.array_equal(o, ct["origin"])
            or ct["input_sha256"] != mesh.fingerprint(a)
        ):
            raise ValueError("different CT")
        run = compare(a, origin=o, **record["survey"])
        if (
            list(run.profiles) != record["profiles"]
            or run.unavailable != record["abstentions"]
        ):
            raise ValueError("different competition record")
        for k in keys:
            r = run.charts[k]
            if (
                r is None
                or not np.array_equal(r.axes, shapes[k].axes)
                or not np.array_equal(r.xyz, shapes[k].xyz)
            ):
                raise ValueError("different coordinates " + k)
            for key in ("agreement", "measured", "heights", "support", "spread"):
                if not np.array_equal(
                    getattr(r, key),
                    mesh.channel(root / k / "diagnostics" / (key + ".tif")),
                ):
                    raise ValueError("different diagnostics " + key)
    return dict(
        comparison_sha256=digest,
        marked=record["marked"],
        baseline_sites=record["baseline_sites"],
        ordered="order" in keys,
        xyz={k: refs[k]["xyz_sha256"] for k in keys},
        replayed=scan is not None,
    )


def input_options(p):
    p.add_argument(
        "volume", type=Path, help="local .npy, attached .nrrd or Zarr v2 array level"
    )
    p.add_argument(
        "--origin", type=int, nargs=3, metavar=("X", "Y", "Z"), help="before any crop"
    )
    p.add_argument(
        "--box", type=int, nargs=6, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1")
    )
    p.add_argument("--nrrd-axes", choices=("xyz", "zyx"))


def parser():
    p = argparse.ArgumentParser(prog="growpatch-retrace-order", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(dest="mode", required=True)
    g = commands.add_parser("grow", help="make a paired proposal and review map")
    input_options(g)
    g.add_argument("output", type=Path)
    source = g.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed", nargs=3, type=float, metavar=("X", "Y", "Z"))
    source.add_argument("--mesh", type=Path)
    source.add_argument("--auto", action="store_true")
    g.add_argument("--quad", nargs=2, type=int, metavar=("ROW", "COLUMN"))
    g.add_argument(
        "--center",
        nargs=3,
        type=int,
        metavar=("Z", "Y", "X"),
        help="optional CT search center in cropped indices",
    )
    for v in ("normal", "tangent", "guide"):
        g.add_argument("--" + v, nargs=3, type=float, metavar=("X", "Y", "Z"))
    g.add_argument("--extent", type=int, default=128)
    g.add_argument("--volume-id", required=True)
    g.add_argument("--voxel-um", required=True, type=float)
    for name, desc in (
        ("verify", "check both outputs and review map"),
        ("replay", "also reconstruct from the recorded survey on the supplied scan"),
    ):
        q = commands.add_parser(name, help=desc)
        q.add_argument("result", type=Path)
        q.add_argument(
            "--expected", help="SHA-256 of comparison.json from an independent record"
        )
        if name == "replay":
            input_options(q)
    return p


def main(argv=None):
    p = parser()
    opt = p.parse_args(argv)
    try:
        if opt.mode == "grow":
            summary = build(opt)
        else:
            scan = (
                volume(opt.volume, opt.box, opt.origin, nrrd_axes=opt.nrrd_axes)
                if opt.mode == "replay"
                else None
            )
            summary = verify(opt.result, opt.expected, scan=scan)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        ImportError,
        AttributeError,
        RuntimeError,
    ) as exc:
        p.error(str(exc))
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
