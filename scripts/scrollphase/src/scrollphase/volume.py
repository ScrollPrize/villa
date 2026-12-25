"""Trace papyrus in a local volume, replay a reconstruction and challenge a link."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import tifffile

from . import refine
from .atlas import charts, export, rays
from .io import area, digest
from .margins import Margins
from .partition import density, paint, partition, restore
from .sampling import read_tif
from .spread import spread
from .voxel_io import load_volume, origin_xyz, read_nrrd, write_nrrd


def checksum(file):
    h = hashlib.sha256()
    with Path(file).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


@contextmanager
def output_dir(path):
    """Commit a complete new directory. Never merge files into existing results."""
    path = Path(path)
    if not path.name or path.exists() or path.is_symlink():
        raise FileExistsError("output must be new")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".scrollphase-") as temp:
        target = Path(temp) / "result"
        target.mkdir()
        yield target
        if path.exists() or path.is_symlink():
            raise FileExistsError("output appeared while computing")
        target.rename(path)


def contents(root):
    return {
        str(f.relative_to(root).as_posix()): checksum(f)
        for f in sorted(root.rglob("*"))
        if f.is_file() and f != root / "run.json"
    }


def load_values(spec, source):
    args = dict(box=spec["box"], origin=spec["origin"], axes=spec["axes"])
    vol, corner, kind = load_volume(source, **args)
    if not 8 <= min(vol.shape) or vol.size > 512**3:
        raise ValueError("volume bounds")
    origin_xyz([int(x + n - 1) for x, n in zip(corner, vol.shape[::-1])])
    return vol, corner, kind


def profiles(folder, vol, origin, radius):
    try:
        arr, valid = rays(folder, vol, origin, radius=radius)
    except ValueError as exc:
        if str(exc) != "no complete rays within the volume":
            raise
        return dict(count=0, reason=str(exc))
    profile = folder.parent.parent / "profiles"
    profile.mkdir(exist_ok=True)
    tifffile.imwrite(
        profile / (folder.name + ".tif"),
        arr,
        photometric="minisblack",
        metadata={"axes": "ZYX"},
        compression="deflate",
    )
    tifffile.imwrite(
        profile / (folder.name + "-valid.tif"),
        valid.astype("u1"),
        photometric="minisblack",
        metadata=None,
        compression="deflate",
    )
    check = tifffile.imread(profile / (folder.name + ".tif"))
    mask = tifffile.imread(profile / (folder.name + "-valid.tif"))
    if not np.array_equal(check, arr) or not np.array_equal(mask, valid):
        raise OSError("CT TIFF round trip")
    return dict(
        count=int(valid.sum()),
        mask=digest(valid),
        ct=digest(arr),
        shape=list(arr.shape),
        radius=radius,
    )


def unwrap(root, labels, amb, vol, corner, settings):
    output = []
    omitted = []
    if not settings["mesh"]:
        return output, omitted
    folder = root / "meshes"
    folder.mkdir()
    for code, axis, xyz, cells in charts(
        labels,
        corner,
        amb,
        face=settings["face"],
        step=settings["grid"],
        limit=settings["limit"],
        minimum=settings["minimum"],
    ):
        name = f"sheet-{code:05d}"
        try:
            row = export(
                folder / name,
                xyz,
                cells,
                settings["voxel_um"],
                settings["volume_id"],
                pitch=settings["grid"],
                minimum=settings["minimum"],
            )
        except ValueError as exc:
            if (folder / name).exists() or str(exc) not in (
                "invalid flattening",
                "increasing distortion",
                "empty mesh",
                "degenerate face",
                "mesh shape",
                "zero direction",
                "shape or empty sheet",
            ):
                raise
            omitted.append(dict(code=code, reason=str(exc)))
            continue
        row.update(code=code, projection_axis="zyx"[axis], face=settings["face"])
        if settings["radius"] is not None:
            row.update(
                profiles=profiles(folder / name, vol, corner, settings["radius"])
            )
        output.append(row)
    used = {e["code"] for e in output + omitted}
    for v in np.unique(labels):
        if v and int(v) not in used:
            omitted.append(
                dict(code=int(v), reason="below chart size or support limit")
            )
    return output, omitted


def settings_check(m):
    if (
        m["face"] not in ("low", "mid", "high")
        or not 1 <= m["grid"] <= 16
        or not 1 <= m["limit"] <= 2048
        or m["minimum"] < 4
        or (m["radius"] is not None and not 0 <= m["radius"] <= 64)
    ):
        raise ValueError("chart settings")
    if m["mesh"] and (
        not m["volume_id"]
        or not m["voxel_um"]
        or not math.isfinite(m["voxel_um"])
        or m["voxel_um"] <= 0
    ):
        raise ValueError("mesh export needs --volume-id and --voxel-um")


def trace(args):
    settings = dict(
        mesh=not args.no_mesh,
        face=args.face,
        grid=args.grid,
        minimum=args.minimum,
        limit=args.limit,
        voxel_um=args.voxel_um,
        volume_id=args.volume_id,
        radius=None if args.no_profiles else args.radius,
    )
    settings_check(settings)
    if args.refine_paris4 and (args.step != 4 or args.pitch != 17.0):
        raise ValueError("calibrated regions require step 4 and pitch 17")
    if (
        (args.refine_paris4 or args.material == "paris4")
        and args.voxel_um is not None
        and not math.isclose(args.voxel_um, 7.91, abs_tol=1e-5)
    ):
        raise ValueError("Paris 4 calibration requires 7.91 micrometers per voxel")
    spec = dict(box=args.box, origin=args.origin, axes=args.axes)
    tic = perf_counter()
    with output_dir(args.out) as root:
        vol, corner, kind = load_values(spec, args.input)
        stamp = digest(vol)
        fit = partition(vol, step=args.step, pitch=args.pitch, material=args.material)
        labels = fit.render()
        amb = fit.ambiguity()
        certificate = root / "surface.npz"
        fit.certificate(certificate, corner, stamp)
        data = restore(certificate)
        if (
            data["energy"] != fit.stats["energy"]
            or data["labels"] != digest(labels)
            or data["origin"] != corner
        ):
            raise OSError("certificate round trip")
        correction = None
        if args.refine_paris4:
            write_nrrd(root / "initial.nrrd", labels, corner)
            stamp2 = root / "regions.npz"
            correction, labels = refine.save(
                stamp2, data, vol, fit.nearest, fit.foreground
            )
            data = refine.read(stamp2, data)
            if data["energy"] != correction["energy"] or data["labels"] != digest(
                labels
            ):
                raise OSError("regional certificate round trip")
            amb = fit.foreground & (fit.nearest >= 0) & refine.tied(data)[fit.nearest]
        tied_count = int(refine.tied(data).sum())
        base = data["base"]
        del data
        write_nrrd(root / "labels.nrrd", labels, corner)
        write_nrrd(root / "ties.nrrd", amb.astype("u1"), corner)
        outputs, omitted = unwrap(root, labels, amb, vol, corner, settings)
        summary = dict(
            format="scrollphase/volume/1",
            input=dict(
                spec,
                kind=kind,
                shape_zyx=list(vol.shape),
                origin_xyz=list(corner),
                dtype=vol.dtype.name,
                sha256=stamp,
            ),
            settings=settings,
            stats=fit.stats,
            base=base,
            refinement=correction,
            labels=digest(labels),
            ties=digest(amb),
            meshes=outputs,
            omitted=omitted,
            area_cm2=sum(m["area_cm2"] for m in outputs),
            files=contents(root),
            seconds=perf_counter() - tic,
        )
        write_json(root / "run.json", summary)
    return dict(
        nodes=fit.stats["nodes"],
        edges=fit.stats["edges"],
        cost=fit.stats["energy"],
        regional_cost=correction["energy"] if correction else None,
        tied_observations=tied_count,
        tied_voxels=int(amb.sum()),
        meshes=len(outputs),
        area_cm2=summary["area_cm2"],
        seconds=summary["seconds"],
        result=str(args.out),
    )


def read_run(path):
    root = Path(path)
    record = json.loads((root / "run.json").read_text(encoding="utf-8"))
    if record.get("format") != "scrollphase/volume/1":
        raise ValueError("not a volume result")
    if record["files"] != contents(root):
        raise ValueError("changed or missing result file")
    settings_check(record["settings"])
    data = restore(root / "surface.npz")
    spec = record["input"]
    if data["energy"] != record["stats"]["energy"]:
        raise ValueError("different geometric cost")
    if record["refinement"] is not None:
        original, corner = read_nrrd(root / "initial.nrrd")
        if (
            digest(original) != data["labels"]
            or corner != data["origin"]
            or original.shape != data["shape"]
        ):
            raise ValueError("changed initial labels")
        data = refine.read(root / "regions.npz", data)
        if data["energy"] != record["refinement"]["energy"]:
            raise ValueError("different region cost")
    if (
        list(data["shape"]) != spec["shape_zyx"]
        or list(data["origin"]) != spec["origin_xyz"]
        or data["ct"] != spec["sha256"]
        or data["base"] != record["base"]
        or data["labels"] != record["labels"]
        or data["pitch"] != record["stats"]["pitch"]
    ):
        raise ValueError("inconsistent volume metadata")
    labels, o = read_nrrd(root / "labels.nrrd")
    amb, c = read_nrrd(root / "ties.nrrd")
    if not (
        labels.shape == amb.shape == data["shape"]
        and c == o == data["origin"]
        and digest(labels) == data["labels"]
        and digest(amb) == record["ties"]
        and np.max(amb) <= 1
    ):
        raise ValueError("inconsistent labels")
    return record, data, labels, amb.astype(bool)


def verify_input(record, data, source):
    vol, corner, _ = load_values(record["input"], source)
    if (
        corner != data["origin"]
        or vol.shape != data["shape"]
        or digest(vol) != data["ct"]
        or vol.dtype.name != record["input"]["dtype"]
    ):
        raise ValueError("different CT input")
    stat = record["stats"]
    from .observations import measure

    a, v, x = measure(vol, stat["step"], blur=1.25, ratio=0.84, fill=True)
    for observed, stored in [(a, data["cloud"]), (v, data["frame"])]:
        for k, val in vars(observed).items():
            if not np.array_equal(val, getattr(stored, k)):
                raise ValueError(f"different CT observations in {k}")
    if stat["material"] == "relative":
        fg = x > 0.5
    elif stat["material"] == "paris4":
        fg = density(vol) > 0
    else:
        raise ValueError("material")
    idx, dist = spread(vol.shape, v, a, k=1.3)
    del x, dist
    if "parent" in data:
        parent = data["parent"]
        if digest(paint(idx, fg, parent["rank"], parent["base"])) != parent["labels"]:
            raise ValueError("different geometric prediction")
        refine.replay(data, vol)
    if (
        digest(paint(idx, fg, refine.lift(data, data["rank"]), data["base"]))
        != data["labels"]
    ):
        raise ValueError("different voxel assignment")
    ties = fg & (idx >= 0) & refine.tied(data)[idx]
    if digest(ties) != record["ties"]:
        raise ValueError("different tie footprint")
    return vol, idx


def check(args):
    root = Path(args.run)
    record, data, labels, amb = read_run(root)
    vol = verify_input(record, data, args.input)[0] if args.input else None
    seen = set()
    total = 0.0
    count = 0
    for mesh in record["meshes"]:
        code = int(mesh["code"])
        name = f"sheet-{code:05d}"
        if code in seen or mesh["name"] != name or code <= 0 or code > 65535:
            raise ValueError("mesh identity")
        path = root / "meshes" / name
        seen.add(code)
        xyz, mask, pitch = read_tif(path)
        area2, n = area(xyz, mask)
        rec = json.loads((path / "meta.json").read_text())
        amount = area2 * (record["settings"]["voxel_um"] / 1.0e4) ** 2
        if (
            digest(xyz) != mesh["xyz_sha256"]
            or n != mesh["quads"]
            or pitch != mesh["pitch"]
            or rec["target_volume"] != record["settings"]["volume_id"]
            or not math.isclose(amount, mesh["area_cm2"], rel_tol=1.0e-10)
        ):
            raise ValueError("mesh check")
        total += amount
        q = mesh.get("profiles")
        if vol is not None and q is not None:
            try:
                arr, valid = rays(
                    path, vol, data["origin"], radius=record["settings"]["radius"]
                )
            except ValueError as exc:
                if q["count"] == 0 and str(exc) == "no complete rays within the volume":
                    continue
                raise
            if (
                q["count"] != int(valid.sum())
                or q["ct"] != digest(arr)
                or q["mask"] != digest(valid)
            ):
                raise ValueError("new profile")
            if not np.array_equal(
                tifffile.imread(root / "profiles" / (name + ".tif")), arr
            ) or not np.array_equal(
                tifffile.imread(root / "profiles" / (name + "-valid.tif")), valid
            ):
                raise ValueError("profile data")
            count += q["count"]
    if not math.isclose(total, record["area_cm2"], rel_tol=1.0e-10):
        raise ValueError("total mesh area")
    return dict(
        cost=record["stats"]["energy"],
        regional_cost=data["energy"] if "parent" in data else None,
        envelopes=True,
        tied_observations=int(refine.tied(data).sum()),
        tied_voxels=int(amb.sum()),
        meshes=len(seen),
        area_cm2=total,
        ct_checked=bool(vol is not None),
        profiles_replayed=count,
    )


def find_point(data, point, xyz, max_distance):
    if point is None and xyz is None:
        return None
    v = data["frame"].points[:, ::-1]
    if point is not None:
        if not 0 <= point < len(v):
            raise ValueError("unknown observation")
        return point
    if (
        not math.isfinite(max_distance)
        or max_distance < 0
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("invalid coordinates or search radius")
    q = np.asarray(xyz, dtype="d") - data["origin"]
    dist = ((v - q) ** 2).sum(1)
    dist[data["extrapolated"]] = np.inf
    k = int(np.argmin(dist))
    if dist[k] > max_distance * max_distance:
        raise ValueError("no observation within search radius")
    return k


def point_info(data, point):
    if point is None:
        return None
    at = refine.index(data, point)
    return dict(
        point=point,
        graph_node=at,
        extrapolated=bool(data["extrapolated"][point]),
        xyz=(data["frame"].points[point, ::-1].astype("d") + data["origin"]).tolist(),
        rank=int(data["rank"][at]),
        code=int(data["rank"][at]) - data["base"],
        low=int(data["low"][at]),
        high=int(data["high"][at]),
    )


def query(args):
    rec, data, labels, _ = read_run(args.run)
    point = find_point(data, args.point, args.xyz, args.max_distance)
    other = find_point(data, args.relative_to, args.relative_xyz, args.max_distance)
    if other == point:
        raise ValueError("choose two different observations")
    index = Margins(data["problem"], data["rank"], data["flow"])
    meta = dict(
        point=point_info(data, point),
        relative=point_info(data, other),
        step=args.change,
        base_cost=index.base,
    )
    alt = index.query(refine.index(data, point), args.change, refine.index(data, other))
    if alt is None:
        return dict(meta, feasible=False)
    meta.update(
        feasible=True,
        cost_change=alt.delta,
        moved=int(refine.lift(data, alt.changed).sum()),
        changed_graph_nodes=alt.affected,
        shift=alt.direction,
        labels=rec["labels"],
    )
    if args.out:
        with output_dir(args.out) as root:
            np.savez_compressed(
                root / "proposal.npz",
                assignment=refine.lift(data, alt.assignment),
                changed=refine.lift(data, alt.changed),
            )
            meta.update(proposal=checksum(root / "proposal.npz"))
            if args.input:
                vol, idx = verify_input(rec, data, args.input)
                y = paint(
                    idx, labels > 0, refine.lift(data, alt.assignment), data["base"]
                )
                write_nrrd(root / "proposal.nrrd", y, data["origin"])
                meta.update(
                    proposed_labels=digest(y), moved_voxels=int((y != labels).sum())
                )
            write_json(root / "proposal.json", meta)
    elif args.input:
        raise ValueError("--input is used with --out to render the proposal")
    return meta


def build_parser():
    p = ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="command", required=True)
    fit = modes.add_parser(
        "trace", help="measure walls, assign sheets and export surfaces"
    )
    fit.add_argument(
        "input", type=Path, help="local Zarr v2 level, ZYX NumPy file or attached NRRD"
    )
    fit.add_argument("out", type=Path, help="new output directory")
    fit.add_argument(
        "--box",
        nargs=6,
        type=int,
        metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"),
        help="half-open, local array indices",
    )
    fit.add_argument(
        "--origin",
        nargs=3,
        type=int,
        metavar=("X", "Y", "Z"),
        help="global XYZ at source [0,0,0], before any crop",
    )
    fit.add_argument(
        "--axes",
        choices=["xyz", "zyx"],
        default="xyz",
        help="fastest to slowest input NRRD axis. Legacy Paris 4 uses zyx",
    )
    fit.add_argument("--volume-id", help="scan identifier in exported mesh metadata")
    fit.add_argument(
        "--voxel-um", type=float, help="isotropic voxel edge in micrometers"
    )
    fit.add_argument(
        "--step", type=int, default=4, help="sparse measurement stride in voxels"
    )
    fit.add_argument(
        "--pitch", type=float, default=17.0, help="approximate sheet spacing in voxels"
    )
    fit.add_argument("--material", choices=["relative", "paris4"], default="relative")
    fit.add_argument(
        "--no-mesh", action="store_true", help="only the 3D result and certificate"
    )
    fit.add_argument(
        "--face",
        choices=["mid", "low", "high"],
        default="mid",
        help="center or boundary along the selected projection axis",
    )
    fit.add_argument("--grid", type=int, default=3, help="mesh pitch in voxels")
    fit.add_argument(
        "--limit", type=int, default=32, help="maximum number of sheet IDs to project"
    )
    fit.add_argument(
        "--minimum",
        type=int,
        default=20,
        help="minimum edge-connected projection cells",
    )
    fit.add_argument("--no-profiles", action="store_true")
    fit.add_argument(
        "--radius", type=int, default=5, help="profile half-width in voxels"
    )
    fit.add_argument(
        "--refine-paris4",
        action="store_true",
        help="optional learned grouping for Paris 4 at 7.91 micrometers",
    )
    fit.set_defaults(fn=trace)
    audit = modes.add_parser(
        "check", help="check files and proof, optionally replay the input CT"
    )
    audit.add_argument("run", type=Path)
    audit.add_argument(
        "--input",
        type=Path,
        help="original CT path for full observation, labeling and profile replay",
    )
    audit.set_defaults(fn=check)
    alt = modes.add_parser(
        "alternative", help="cheapest change to a point's rank or a difference of ranks"
    )
    alt.add_argument("run", type=Path)
    select = alt.add_mutually_exclusive_group(required=True)
    select.add_argument("--point", type=int, help="zero-based observation")
    select.add_argument(
        "--xyz", nargs=3, type=float, help="nearest observation to global scan XYZ"
    )
    compare = alt.add_mutually_exclusive_group()
    compare.add_argument(
        "--relative-to",
        type=int,
        help="reference observation, default is the fixed anchor",
    )
    compare.add_argument("--relative-xyz", nargs=3, type=float)
    alt.add_argument("--change", type=int, required=True, choices=[-1, 1])
    alt.add_argument(
        "--max-distance",
        type=float,
        default=8.0,
        help="largest allowed distance to a picked XYZ",
    )
    alt.add_argument("--out", type=Path, help="write proposal to a new folder")
    alt.add_argument(
        "--input", type=Path, help="also render the proposed label map from original CT"
    )
    alt.set_defaults(fn=query)
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    try:
        result = args.fn(args)
    except (ValueError, OSError, KeyError, RuntimeError) as e:
        p.error(str(e))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
