"""Forecast a short continuation from one position, local chord and registered CT."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from hashlib import sha256
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import io
import json
import re
import time
from urllib.request import Request, urlopen
from urllib.parse import urlparse
from urllib.error import HTTPError, URLError

import numpy as np
from growpatch_retrace import geometry, mesh
from growpatch_retrace_order import compare

BASE = "https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/"
SRC = BASE + "slice_lines/PHerc0332_vcslices.volpkg.json/"
CT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/"
META = {
    BASE
    + "README.md": "ea9cebcb8c2a00edf2f4ff06f8134fd08a783f60123a294f1b1400ae7c2c7678",
    BASE
    + "spiral-scroll.json": "88d1d2cb5e0c7413991c40dcf06e76eee847d95d16505de713694bb6fa23236e",
    CT + ".zattrs": "97e968dbbf11cc856dc57648aaaa9e6cade5e6575472dcfdeac7cfa50f546dd9",
    CT
    + "2/.zarray": "137ad00be5dc421832de948655f492809f5886eaea4f13481275e6b834b5389f",
}
SHAPE = np.array([8398, 3941, 3941])
OPERATORS = ("ct", "order", "band", "reentry")
ALL = (*OPERATORS, "plane")
DISTANCES = np.r_[-64:-14:2, 16:65:2]
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RECEIPT = HERE / "forecasts.jsonl"
NAMES = list(range(1, 52))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(b):
    return sha256(b).hexdigest()


def encoded(row):
    return (
        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def save(path, data):
    with path.open("xb") as f:
        f.write(data)


def get(url, limit):
    hosts = {urlparse(x).netloc for x in [CT, BASE]}
    for t in range(4):
        try:
            require(url.startswith((CT, BASE)), "unknown input")
            r = Request(url, headers={"User-Agent": "Vesuvius local surface study / 1"})
            with urlopen(r, timeout=65) as res:
                dest = urlparse(res.geturl())
                require(dest.scheme == "https" and dest.netloc in hosts, "source host")
                val = res.read(limit + 1)
                require(0 < len(val) <= limit, "input length")
                return val
        except (OSError, URLError, HTTPError) as e:
            if t >= 3 or (isinstance(e, HTTPError) and e.code in (401, 403, 404, 410)):
                raise
            time.sleep(2**t)
    raise RuntimeError("no input")


def inventory():
    for url, sig in META.items():
        b = get(url, 2_000_000)
        require(digest(b) == sig, "source description changed " + url)
    content = get(SRC, 500_000).decode()
    names = re.findall(r'href="(dj_[0-9]+T[0-9]+_[0-9]{6}\.json)"', content)
    result = {int(v[-11:-5]) - 1000: v for v in names}
    require(len(names) == 51 and sorted(result) == NAMES, "line inventory")
    return result


def decode(raw):
    parsed = json.loads(raw)
    line = (
        np.asarray(
            [
                p["position"] if isinstance(p, dict) else p
                for p in parsed["line_points"]
            ],
            dtype="d",
        )
        / 4.0
    )
    require(
        line.ndim == 2
        and line.shape[1] == 3
        and len(line) > 10
        and np.isfinite(line).all(),
        "points",
    )
    require(np.all(line >= 0) and np.all(line < SHAPE[::-1]), "level-2 bounds")
    arc = np.r_[0.0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
    require(np.all(np.diff(arc) >= 0) and arc[-1] > 0, "length")
    return line, arc


def at(line, arc, dist):
    d = np.asarray(dist)
    require(d.min() >= 0 and d.max() <= arc[-1], "insufficient line")
    return np.stack([np.interp(d, arc, v) for v in line.T], -1)


def place(index, half, size):
    b = sha256(f"growpatch-332/{index}/{half}".encode("ascii")).digest()
    return int((0.15 + 0.5 * half + 0.20 * int.from_bytes(b[:4], "big") / 2**32) * size)


def survey(index, half, line, arc):
    i = place(index, half, len(line))
    p = line[i].copy()
    ends = at(line, arc, arc[i] + np.array([-6, 6]))
    u = ends[1] - ends[0]
    vertical = np.array([0.0, 0.0, 1.0])
    f = geometry.basis(np.cross(u, vertical), u, vertical)
    block = np.clip(np.floor(p[::-1] / 128 + 0.5).astype(int), 1, SHAPE // 128 - 1)
    return i, p, f, 128 * (block - 1)


@lru_cache(maxsize=20)
def samples(k):
    url = CT + "2/" + "/".join(map(str, k))
    b = get(url, 128**3)
    require(len(b) == 128**3, "incomplete CT chunk " + str(k))
    return np.frombuffer(b, "u1").reshape((128,) * 3), digest(b)


def volume(origin_zyx):
    a = np.empty((256, 256, 256), "u1")
    receipts = {}
    start = origin_zyx // 128
    for local in product((0, 1), repeat=3):
        k = tuple(map(int, start + local))
        item, sig = samples(k)
        a[tuple(slice(128 * q, 128 * q + 128) for q in local)] = item
        receipts["/".join(map(str, k))] = sig
    return a, receipts


def interpolate(xyz, grid):
    output = np.full((len(grid), 3), -1.0, dtype="d")
    if xyz is None:
        return output
    require(xyz.shape == (129, 129, 3) and np.isfinite(xyz).all(), "vertices")
    require(np.all((grid >= 0) & (grid <= 128)), "query outside chart")
    j, i = np.minimum(np.floor(grid).astype(int), 127).T
    u, v = (grid - np.c_[j, i]).T
    q = np.stack(
        (xyz[i, j], xyz[i, j + 1], xyz[i + 1, j], xyz[i + 1, j + 1]), 1
    ).astype("d")
    support = np.all(q >= 0, axis=(1, 2))
    weights = np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], axis=1)
    output[support] = (q[support] * weights[support, :, None]).sum(1)
    return output


def sample_outputs(models, chart, held, p):
    grid = (held - p) @ chart[:2].T / 2.0 + 64
    require(grid.shape == (50, 2) and np.isfinite(grid).all(), "held query")
    pred = [interpolate(models.get(name), grid) for name in OPERATORS]
    pred.append((grid - 64) @ chart[:2] * 2 + p)
    return np.stack(pred).astype("<f8")


def forecast(num, half, name, raw, line, arc):
    i = place(num, half, len(line))
    row = dict(
        line=num,
        half=half,
        name=name,
        index=i,
        points=len(line),
        source=digest(raw),
        survey="",
        blocks={},
        volume="",
        charts={m: "" for m in OPERATORS},
        failure={},
    )
    out = np.full((len(ALL), 50, 3), -1.0, dtype="<f8")
    try:
        _, p, f, org = survey(num, half, line, arc)
    except geometry.Unsupported as e:
        row["failure"]["survey"] = str(e)
    else:
        row["survey"] = mesh.fingerprint(np.vstack((p, f)).astype("<f8"))
        a, blocks = volume(org)
        row["blocks"] = blocks
        row["volume"] = mesh.fingerprint(a)
        models = {}
        try:
            run = compare(
                a,
                p,
                f[2],
                tangent=f[0],
                guide=f[1],
                origin=org[::-1],
                extent=128,
                controls=True,
            )
        except geometry.Unsupported as e:
            row["failure"]["ct_run"] = str(e)
        else:
            row["failure"] = run.unavailable
            for m in OPERATORS:
                r = run.charts[m]
                if r is None:
                    continue
                require(np.allclose(r.axes, f, rtol=0, atol=1e-10), "frame drift")
                models[m] = r.xyz
                row["charts"][m] = mesh.fingerprint(r.xyz)
        # Held queries are only exposed after all full outputs have been frozen.
        held = at(line, arc, arc[i] + DISTANCES)
        out = sample_outputs(models, f, held, p)
    row["samples"] = digest(out.tobytes())
    return row, out


def load_pair(folder, number):
    path = folder / f"part-{number:02}.npz"
    with np.load(path, allow_pickle=False) as fs:
        rows = json.loads(fs["record"].tobytes())
        counts = fs["values"]
    require(
        counts.shape == (2, 5, 50, 3)
        and counts.dtype == np.dtype("<f8")
        and np.isfinite(counts).all(),
        "snapshot",
    )
    require(len(rows) == 2 and [r["half"] for r in rows] == [0, 1], "half roster")
    for row, a in zip(rows, counts, strict=True):
        require(
            row["line"] == number and row["samples"] == digest(a.tobytes()),
            "sample hash",
        )
    return rows, counts


def one(folder, number, name, resume):
    path = folder / f"part-{number:02}.npz"
    if not (resume and path.is_file()):
        raw = get(SRC + name, 64000000)
        line, arc = decode(raw)
        records, arr = zip(*(forecast(number, h, name, raw, line, arc) for h in (0, 1)))
        temp = io.BytesIO()
        np.savez_compressed(
            temp, record=np.frombuffer(encoded(records), "u1"), values=np.stack(arr)
        )
        save(path, temp.getvalue())
    r, _ = load_pair(folder, number)
    require(all(v["name"] == name for v in r), "name change")
    return r


def code():
    held = HERE / "FIXED.sha256"
    for row in held.read_text().splitlines():
        sig, path = row.split("  ", 1)
        file = HERE.parents[1] / path
        require(
            file.is_file()
            and not file.is_symlink()
            and digest(file.read_bytes()) == sig,
            path,
        )
    return digest(held.read_bytes())


def run(folder, jobs, resume=False, only=None):
    require(
        1 <= jobs <= 6 and not folder.resolve().is_relative_to(REPO),
        "external destination and 1..6 workers",
    )
    sign = code()
    folder.mkdir(parents=True, exist_ok=resume)
    if resume:
        require(
            (folder / "code.sha256").read_bytes() == sign.encode(), "source changed"
        )
    else:
        save(folder / "code.sha256", sign.encode())
    names = inventory()
    full = NAMES if only is None else [only]
    record = {}
    errors = []
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        tasks = {pool.submit(one, folder, num, names[num], resume): num for num in full}
        for job in as_completed(tasks):
            k = tasks[job]
            try:
                record[k] = job.result()
            except Exception as exc:
                print("FAILED", k, repr(exc), flush=True)
                errors.append(k)
            else:
                print("Saved", k, len(record), "of", len(full), flush=True)
    require(not errors, ("incomplete", errors))
    out = b"".join(encoded(r) for k in full for r in record[k])
    save(folder / "forecasts.jsonl", out)
    print("Prediction record", digest(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", type=int, choices=NAMES)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--download",
        action="store_true",
        required=True,
        help="retrieve public CT and trace sources",
    )
    a = ap.parse_args()
    run(a.folder, a.workers, a.resume, a.only)
