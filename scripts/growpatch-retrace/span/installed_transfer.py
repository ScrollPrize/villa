"""Reconstruct from the installed 0.2.0 wheel and verify exact forecast coordinates."""

import argparse, json, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from growpatch_retrace import mesh as io
from growpatch_retrace_span import operator as op
from . import transfer as tx
from . import reference as ref
from .surface import interpolate
from .demo import make_grid
from study.compare import write_csv

FORECAST = tx.HERE.parent / "evidence/transfer/forecasts"


def clipped_survey(a, field):
    """Smallest complete six-by-six area that fits inside the loaded CT chunks."""

    def options():
        for i, j in np.ndindex(a.shape[0] - 5, a.shape[1] - 5):
            crop = a[i : i + 6, j : j + 6]
            q, n = interpolate(crop, 32)
            wanted = field.plan(q, n)
            if wanted.issubset(field.data):
                yield len(wanted), i, j, sorted(wanted)

    chosen = min(options(), key=lambda v: v[:3], default=None)
    if chosen is None:
        raise ValueError("no 6x6 chart supported by the downloaded chunk set")
    _, i, j, wanted = chosen
    return i, j, wanted


def exercise(temp, cur, a, field, vid):
    import numcodecs, shutil

    i, j, wanted = clipped_survey(a, field)
    pick = a[i : i + 6, j : j + 6]
    grid = temp / "six"
    scan = temp / "ct.zarr"
    scan.mkdir()
    make_grid(grid, pick, vid)
    keys = np.asarray(wanted)
    low = keys.min(0)
    lo = low * 128
    shape = ((keys.max(0) - low + 1) * 128).tolist()
    codec = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=0)
    (scan / ".zarray").write_text(
        json.dumps(
            dict(
                zarr_format=2,
                order="C",
                compressor=codec.get_config(),
                dtype="|u1",
                shape=shape,
                chunks=[128] * 3,
                fill_value=0,
                filters=None,
            )
        )
    )
    checks = {}
    for k in wanted:
        v = field.data[k]
        data = codec.encode(v)
        if len(data) + 1_500_000 > shutil.disk_usage(temp).free:
            raise OSError("insufficient CLI space")
        name = ".".join(map(str, np.array(k) - low))
        (scan / name).write_bytes(data)
        checks[name] = io.fingerprint(v)
    ctrl = op.reconstruct(grid, field, vid, 7.91, 32, "balance")
    area = temp / "candidate"
    args = [
        str(area),
        str(grid),
        str(scan),
        "--origin",
        *map(str, lo[::-1]),
        "--volume-id",
        vid,
        "--voxel-um",
        "7.91",
        "--method",
        "balance",
    ]

    def invoke(cmd, params):
        r = subprocess.run(
            [sys.executable, "-B", "-m", "growpatch_retrace_span", cmd, *params],
            text=True,
            capture_output=True,
        )
        if r.returncode:
            raise RuntimeError(r.stderr)
        info = json.loads(r.stdout)
        if not info["ok"] or info["xyz_sha256"] != ctrl[2]["geometry"]["xyz_sha256"]:
            raise ValueError("crop replay differs")
        return info

    first = invoke("fill", args)
    invoke("verify", [str(area)])
    invoke("replay", args)
    if io.read_xyz(area / "surface").tobytes() != ctrl[0].tobytes():
        raise ValueError("CLI differs from global coordinates")
    return dict(
        key=cur,
        subgrid=[int(i), int(j)],
        origin_xyz=lo[::-1].tolist(),
        shape_zyx=shape,
        chunks=checks,
        cli=first,
    )


def main(local=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cases", nargs="+", choices=sorted(tx.ROSTER))
    p.add_argument("--download", action="store_true", required=True)
    p.add_argument(
        "--save-local",
        type=Path,
        help="new folder outside source checkout for derived tifxyz",
    )
    p.add_argument(
        "--cli",
        action="store_true",
        help="also test the local Zarr command on the first supplied region",
    )
    a = p.parse_args()
    if op.VERSION != "0.2.0":
        p.error("install the 0.2.0 wheel")
    if a.save_local:
        if a.save_local.resolve().is_relative_to(tx.HERE.parents[1]):
            p.error("choose an outside location")
        a.save_local.mkdir(parents=True)
    a.output.mkdir(parents=True, exist_ok=True)
    source = local or tx.fetch
    for index, cur in enumerate(a.cases or sorted(tx.ROSTER)):
        dest = a.output / (cur + ".csv")
        if dest.exists():
            raise FileExistsError(dest)
        spec = tx.ROSTER[cur]
        frozen = json.loads((FORECAST / (cur + ".json")).read_bytes())
        chart, shape, md = tx.metadata(spec, cur, source)
        if md != frozen["metadata"]:
            raise ValueError("source metadata")
        win = ref.Window(cur, cur, tuple(spec["origin"]), tuple(spec["span"]))
        anchors = ref.sample(chart, win, 64).astype("<f4")
        del chart
        field = tx.Volume(spec, shape, source, frozen["chunks"])
        q, n = interpolate(anchors, 32)
        field.load(field.plan(q, n))
        if field.receipts != frozen["chunks"]:
            raise ValueError("CT inputs")
        if tx.digest(anchors) != frozen["survey"]:
            raise ValueError("anchor digest")
        vid = spec["volume"]
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            base = a.save_local / cur if a.save_local else Path(tmp)
            grid = base / "survey"
            make_grid(grid, anchors, vid)
            for method in tx.METHODS5:
                with tempfile.TemporaryDirectory() as output:
                    root = base / method if a.save_local else Path(output) / "result"
                    start = time.process_time()
                    xyz, meta, receipt = op.reconstruct(
                        grid, field, vid, 7.91, 32, method
                    )
                    compute = time.process_time() - start
                    op.write(root, xyz, meta, receipt)
                    proof = op.verify(root)
                    point = io.read_xyz(root / "surface")
                    if (
                        proof["geometry"] != frozen["results"][method]
                        or proof["rays_sha256"] != frozen["ct_rays"]
                        or point.tobytes() != xyz.tobytes()
                        or point[::32, ::32].tobytes() != anchors.tobytes()
                    ):
                        raise ValueError("wheel differs " + cur + " " + method)
                    results.append(
                        dict(
                            key=cur,
                            method=method,
                            version=op.VERSION,
                            xyz_sha256=io.fingerprint(point),
                            rays_sha256=proof["rays_sha256"],
                            scan=vid,
                            anchors=proof["anchors"],
                            quads=proof["geometry"]["quads"],
                            cpu=compute,
                            with_files=time.process_time() - start,
                            receipt_sha256=io.file_hash(root / "span.json"),
                        )
                    )
                    print("matched", cur, method, flush=True)
            if a.cli and not index:
                check = exercise(Path(tmp), cur, anchors, field, vid)
                with (a.output / "cli.json").open("x") as f:
                    json.dump(check, f, sort_keys=True, indent=2)
                    f.write("\n")
                print("CLI crop", check["shape_zyx"], flush=True)
        write_csv(dest, results)
        del field, anchors, xyz, q, n


if __name__ == "__main__":
    main()
