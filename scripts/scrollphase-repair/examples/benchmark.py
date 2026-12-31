"""Replay the public PHerc. 1447 two-winding geometry comparison from byte-checked inputs."""

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from scrollphase_repair.fit import normal
from scrollphase_repair.mesh import inspect, load, write
from scrollphase_repair.pipeline import propose, verify
from scrollphase_repair.volume import digest

revision = "bae01dea0e894d54e7e5ff9cf4f21455c4dad67d"
benchmark = (
    "https://raw.githubusercontent.com/salasana7/papyrus-repair/" + revision + "/"
)
surface = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2.zarr/"
sums = "ba6968ad1448cefa83e814412b07a621442f2c00a5a7f5bca7653ff7c3065488"
cases = ["w058", "w060"]
expected = [
    "f2a02e3ed15d9f6420f052237172fe8d6cf0fdf2003858cd51cc36081b12601e",
    "138f856c10c4acd01ed4ea73bc1078a58b6d7ae9ebdf8ad46bcff12652375e0d",
]


def checked(root, url, key, signature, network):
    path = root / key
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError("unexpected path")
    if path.exists():
        b = path.read_bytes()
    elif network:
        with urlopen(url + key, timeout=60) as f:
            if not f.url.startswith("https://"):
                raise ValueError("source must use HTTPS")
            b = f.read(16 * 1024**2 + 1)
        if len(b) > 16 * 1024**2:
            raise ValueError(key)
    else:
        raise FileNotFoundError(path)
    if hashlib.sha256(b).hexdigest() != signature:
        raise ValueError("hash mismatch " + key)
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        write(path, b)
    return b


def sources(folder, volume, network, kind):
    blob = checked(folder, benchmark, "checksums.sha256", sums, network)
    sums_by_key = {t[66:]: t[:64] for t in blob.decode().splitlines()}

    def read(key):
        return checked(folder, benchmark, key, sums_by_key[key], network)

    if kind == "fit":
        keys = json.loads(read("data/m7-hashes.json"))
        for i, (k, signature) in enumerate(sorted(keys.items())):
            if k not in (".zgroup", ".zattrs", "0/.zarray") and not re.fullmatch(
                r"0/\d+/\d+/\d+", k
            ):
                raise ValueError("bad volume key")
            checked(volume, surface, k, signature, network)
            if (i + 1) % 50 == 0:
                print(i + 1, "M7 objects checked", flush=True)
    methods = (
        ["masked"] if kind == "fit" else ["masked", "published", "villa", "guided"]
    )
    for w in cases:
        for method in methods:
            for file in ["meta.json", "x.tif", "y.tif", "z.tif"]:
                read(f"examples/{w}/{method}/{file}")


def fit(folder, volume, result):
    for i, w in enumerate(cases):
        src = folder / "examples" / w / "masked"
        p = result / w
        if not p.exists():
            propose(src, volume / "0", p)
        _, _, q, regions, _ = verify(src, p, volume / "0")
        if len(regions) != 12:
            raise ValueError("incomplete")
        h = digest(q)
        print(
            w,
            h,
            "matches reported output"
            if h == expected[i]
            else "array differs from reported output, see METHOD.md",
            flush=True,
        )


def table(name, model, d, n):
    return dict(
        case=name,
        method=model,
        points=len(d),
        within3=int(np.sum(d <= 3)),
        over10=int(np.sum(d > 10)),
        median=float(np.median(d)),
        p95=float(np.percentile(d, 95)),
        euclidean3=int(np.sum(n <= 3)),
    )


def score(folder, result):
    local = []
    global_ = []
    aggregate = {}
    for w in cases:
        root = folder / "examples" / w
        original, _, prediction, regions, _ = verify(root / "masked", result / w)
        mask = inspect(original)
        if mask.sum() != 49152 or len(regions) != 12:
            raise ValueError(w)
        target = load(root / "published")[0].astype("d")
        n = normal(target)
        for model in ["villa", "guided", "repair"]:
            proposed = prediction if model == "repair" else load(root / model)[0]
            if inspect(proposed).any():
                raise ValueError("incomplete")
            delta = proposed - target
            a = np.abs(np.sum(delta * n, axis=2))
            b = np.linalg.norm(delta, axis=-1)
            for i, (sl, m, row) in regions.items():
                local.append(dict(id=i, **table(w, model, a[sl][m], b[sl][m])))
            global_.append(table(w, model, a[mask], b[mask]))
            aggregate.setdefault(model, []).append((a[mask], b[mask]))
    for model, values in aggregate.items():
        global_.append(table("both", model, *map(np.concatenate, zip(*values))))
    for name, entries in [("per-region", local), ("summary", global_)]:
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
        p = result / (name + ".csv")
        contents = stream.getvalue().encode()
        if not p.exists():
            write(p, contents)
        if p.read_bytes() != contents:
            raise ValueError("existing results differ")
        if name == "summary":
            print(stream.getvalue().strip())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "score"])
    p.add_argument("input", type=Path, help="Benchmark repository or cache")
    p.add_argument("result", type=Path, help="Results outside the source directory")
    p.add_argument("--m7", type=Path, help="Zarr group containing the 0 array")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download required missing public files over HTTPS",
    )
    a = p.parse_args()
    if a.action == "fit" and a.m7 is None:
        p.error("provide --m7 for fitting")
    if a.result.resolve().is_relative_to(a.input.resolve()) or (
        a.m7 and a.result.resolve().is_relative_to(a.m7.resolve())
    ):
        p.error("keep results separate")
    sources(a.input, a.m7, a.fetch, a.action)
    if a.action == "fit":
        fit(a.input, a.m7, a.result)
    else:
        score(a.input, a.result)
