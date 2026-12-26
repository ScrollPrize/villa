"""Separate transfer forecasts from scoring on Scrolls 2 and 3."""

import argparse, json, gc, time
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from . import reference as ref
from .base import sha, digest
from .archive import Field, ROOT
from .study import fit
from .balance import balance, matched
from .proposal import METHODS, propose
from .measure import compare_geometry, by_cell
from study.compare import write_csv
from study.run import canonical

HERE = Path(__file__).resolve().parent
ROSTER = json.loads((HERE / "transfer.json").read_text())
REMOTE = "https://dl.ash2txt.org/full-scrolls/"
METHODS5 = (*METHODS, "half", "balance")


def fetch(url, limit):
    if not url.startswith(REMOTE):
        raise ValueError("unexpected data URL")
    with urlopen(url, timeout=90) as f:
        if not f.geturl().startswith(REMOTE):
            raise ValueError("redirect")
        raw = f.read(limit + 1)
    if not 0 < len(raw) <= limit:
        raise ValueError("source size")
    return raw


def metadata(spec, key, source):
    root = spec["root"]
    path = root + "paths/" + key + "/"
    meta = source(path + "meta.json", 12000)
    if json.loads(meta)["volume"] != spec["volume"]:
        raise ValueError("chart uses another volume")
    volume = source(root + "volumes/" + spec["volume"] + "/meta.json", 12000)
    v = json.loads(volume)
    if v["uuid"] != spec["volume"] or v["voxelsize"] != 7.91:
        raise ValueError("wrong volume geometry")
    size = [v["slices"], v["height"], v["width"]]
    data = source(path + key + ".obj", spec["bytes"])
    ref.MESHES[key] = (spec["bytes"], spec["sha256"], *spec["scale"])
    mesh = ref.parse(data, key)
    return mesh, size, dict(chart=sha(meta), volume=sha(volume), surface=sha(data))


class Volume(Field):
    """Reuse the locked chunk reader for a different, explicitly checked archive."""

    def __init__(self, spec, shape, source, prior):
        prefix = spec["root"] + "volumes_zarr_standardized/" + spec["level"] + "/0/"

        def obtain(url, size):
            if not url.startswith(ROOT):
                raise ValueError("chunk path")
            return source(prefix + url[len(ROOT) :], size)

        self.fetch = obtain
        b = source(prefix + ".zarray", 2500)
        cfg = json.loads(b)
        if not (
            cfg["chunks"] == [128] * 3
            and cfg["shape"] == shape
            and cfg["dtype"] == "|u1"
            and cfg["compressor"]["id"] == "blosc"
            and cfg["order"] == "C"
            and cfg["zarr_format"] == 2
            and cfg["dimension_separator"] == "/"
            and cfg["filters"] is None
        ):
            raise ValueError("different CT source")
        self.receipts = {".zarray": sha(b)}
        self.known = prior
        self.bytes = 0
        self.data = {}


def extra(out, q, n, ct, a, times):
    step = 32
    base = out["transport"]
    start = time.process_time()
    out["half"] = matched(q, n, ct, step, a, base)
    times["half_extra"] = time.process_time() - start
    start = time.process_time()
    out["balance"] = balance(q, n, ct, step, a, base)
    times["balance_extra"] = time.process_time() - start


def simulate():
    from .synthetic import case

    for key in ("bend", "contact", "shadow", "flat", "wider", "contrast"):
        q, n, ct, step, a, t = case(key)
        out = {m: propose(q, n, ct, step, a, m) for m in METHODS}
        extra(out, q, n, ct, a, {})
        for m, d in out.items():
            stats, _ = compare_geometry(d.xyz, t, n, m, step)
            print(
                json.dumps(
                    dict(scenario=key, gain=d.report.get("gain"), **stats),
                    sort_keys=True,
                )
            )


def run(key, folder, source, lock, render=None, save=None):
    spec = ROSTER[key]
    win = ref.Window(key, key, tuple(spec["origin"]), tuple(spec["span"]))
    mesh, shape, metadata_sha = metadata(spec, key, source)
    a = ref.sample(mesh, win, 64).astype("<f4")
    frozen = json.loads((lock / (key + ".json")).read_text()) if lock else None
    field = Volume(spec, shape, source, frozen["chunks"] if lock else None)
    out, q, n, ct, times = fit(field, a)
    if len(field.data) != spec["planned_chunks"]:
        raise ValueError("unexpected extent")
    extra(out, q, n, ct, a, times)
    forecast = dict(
        key=key,
        scroll=spec["scroll"],
        chunks=field.receipts,
        metadata=metadata_sha,
        ct_rays=digest(ct),
        survey=digest(a),
        shape=list(a.shape[:2]),
        low=a.min((0, 1)).tolist(),
        high=a.max((0, 1)).tolist(),
        results={m: d.report for m, d in out.items()},
    )
    for prop in out.values():
        if prop.xyz[::32, ::32].tobytes() != a.tobytes():
            raise ValueError("anchor drift")
    if frozen and canonical(forecast) != canonical(frozen):
        raise ValueError("forecast mismatch " + key)
    if save:
        save(key, spec, a, field, out)
    if frozen:
        t = ref.sample(mesh, win, 2)
        data = []
        for m, d in out.items():
            metrics, _ = compare_geometry(d.xyz, t, n, m, 32)
            data.append(dict(key=key, scroll=spec["scroll"], **metrics))
        cells = by_cell(t, n, out, 32)
        print(key, "MAE", [round(j["mean_abs_voxels"], 5) for j in data])
        write_csv(folder / (key + ".geometry.csv"), data)
        write_csv(folder / (key + ".cells.csv"), [dict(key=key, **j) for j in cells])
        if render:
            render(folder, spec, win, a, q, n, ct, out, field, t)
    write_csv(folder / (key + ".cpu.csv"), [dict(key=key, **times)])
    with (folder / (key + ".json")).open("xb") as f:
        f.write(canonical(forecast))
    print(
        "locked",
        key,
        "gain",
        round(out["balance"].report["gain"], 4),
        "bytes",
        field.bytes,
        flush=True,
    )


def main(private=None, save=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--download", action="store_true")
    p.add_argument("--cases", nargs="+", choices=sorted(ROSTER))
    p.add_argument("--verify", type=Path)
    p.add_argument("--figures", action="store_true")
    a = p.parse_args()
    if a.simulate:
        simulate()
        return
    if not a.folder or not a.download:
        p.error("choose a local destination and authorize --download")
    if a.figures:
        if not a.verify:
            p.error("figures require --verify")
        from .multiview import render
    else:
        render = None
    a.folder.mkdir(parents=True, exist_ok=True)
    for key in a.cases or sorted(ROSTER):
        if any(a.folder.glob(key + ".*")):
            raise ValueError("choose another folder or omit completed cases")
        run(key, a.folder, private or fetch, a.verify, render, save)
        gc.collect()


if __name__ == "__main__":
    main()
