"""Replay matched PHerc. 1447 CT sampling and CPU Reader V3 inference.

Requires benchmark.py's verified fits and the separate study records listed in INK.md.
"""

import argparse
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
from benchmark import benchmark, cases, checked, sources, sums
from ink_score import FULL, PRIMARY, checked_records, write_once
from ink_score import sha as file_sha
from reader import WEIGHTS, Reader
from scipy.ndimage import map_coordinates
from scrollphase_repair.fit import normal, unit
from scrollphase_repair.mesh import load
from scrollphase_repair.pipeline import verify
from scrollphase_repair.volume import digest, sha

REFERENCE = Path(__file__).resolve().parents[1] / "results/ink"
TAGS = [f"{case}-{i:02d}" for case in cases for i in range(12)]
CT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/"
RECORDED = "4372c6274fe75166c610abe1e9c277b65e8203eaf2555f5528c7106cb8dcff70"
depth = np.arange(20, 3, -1) - 11.5
xy = 0.5
size = 128


def encode(doc):
    return (json.dumps(doc, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()


def registered():
    raw = (REFERENCE / "measured.json").read_bytes()
    if sha(raw) != RECORDED:
        raise ValueError("Unexpected measurement register")
    receipt = json.loads(raw)
    locks = json.loads((REFERENCE / "tile-locks.json").read_bytes())
    if (
        receipt["reader"] != WEIGHTS
        or receipt["depth"] != list(depth)
        or receipt["xy"] != xy
    ):
        raise ValueError("wrong protocol")
    if sha((REFERENCE / "geometry-lock.json").read_bytes()) != receipt["seal"]:
        raise ValueError("geometry selection changed")
    if (
        set(locks) != set(TAGS)
        or len(receipt["ct"]) != 627
        or set(locks) != set(receipt["records"])
    ):
        raise ValueError("incomplete")
    for tag, descriptor in locks.items():
        if sha(encode(descriptor)) != receipt["records"][tag]:
            raise ValueError(tag)
        if set(descriptor["models"]) != set(FULL):
            raise ValueError("method list")
    return receipt, locks


def retrieve(key, sig, cache, fetch):
    if not re.fullmatch(r"0/\d+/\d+/\d+", key):
        raise ValueError("bad CT key")
    path = cache / key if cache else None
    if path and (
        path.is_symlink() or not path.resolve().is_relative_to(cache.resolve())
    ):
        raise ValueError("unexpected cache path")
    if path and path.exists():
        b = path.read_bytes()
    elif fetch:
        for trial in range(5):
            try:
                with urlopen(CT + key, timeout=60) as f:
                    if not f.url.startswith("https://"):
                        raise ValueError("untrusted connection")
                    b = f.read(size**3 + 1)
                break
            except (HTTPError, URLError, TimeoutError) as e:
                if trial == 4 or getattr(e, "code", None) not in (
                    None,
                    408,
                    429,
                    500,
                    502,
                    503,
                    504,
                ):
                    raise
                time.sleep(2**trial)
    else:
        raise FileNotFoundError(key)
    if len(b) != size**3 or sha(b) != sig:
        raise ValueError("unexpected CT data " + key)
    if path:
        write_once(path, b)
    return np.frombuffer(b, "u1").reshape((size,) * 3)


def bounds(stacks, sl, extra=11):
    low = []
    high = []
    for q in stacks.values():
        row, col = sl
        t = q[row.start : row.stop + 1, col.start : col.stop + 1].reshape(-1, 3)
        low.append(t.min(0))
        high.append(t.max(0))
    a = np.floor(np.min(low, 0) - extra).astype(int)[::-1] // size
    b = np.ceil(np.max(high, 0) + extra).astype(int)[::-1] // size
    return a, b


def region(a, b, ct, block):
    shape = (b - a + 1) * size
    if np.prod(shape) > 650 * 1024**2:
        raise ArithmeticError(("large", shape))
    indexes = list(product(*(range(idx, h + 1) for idx, h in zip(a, b))))
    volume = np.zeros(shape, dtype="u1")
    known = np.zeros(b - a + 1, bool)

    def fetch(t):
        k = "0/%d/%d/%d" % t
        if k not in ct:
            return False
        sl = tuple(slice(j * size, (j + 1) * size) for j in np.array(t) - a)
        volume[sl] = block(k)
        return True

    ok = []
    with ThreadPoolExecutor(4) as workers:
        for t, p in zip(indexes, workers.map(fetch, indexes)):
            if p:
                ok.append("0/%d/%d/%d" % t)
                known[tuple(np.array(t) - a)] = True
    return volume, (a * size)[::-1], known, ok


def grid(x, sl, shift=xy):
    u, v = sl
    yy, xx = np.meshgrid(
        *[(np.arange(4 * p.start, 4 * p.stop) + shift) * 0.25 for p in (u, v)],
        indexing="ij",
    )
    return np.stack(
        [
            map_coordinates(x[..., j], [yy, xx], order=1, mode="constant", cval=np.nan)
            for j in range(3)
        ],
        -1,
    )


def sample(q, n, sl, data, origin, inside):
    pts = grid(q.astype("d"), sl) - origin
    d = grid(n, sl)
    live = np.isfinite(pts).all(2)
    pts[~live] = 0
    d[~live] = [0.0, 0.0, 1.0]
    d = unit(d)
    if not np.isfinite(d).all():
        raise ValueError("invalid normals")
    layers = np.empty((len(depth), 384, 384), np.uint8)
    all_good = inside.all()
    # A bounding box may include unrequested blocks. No valid ray is allowed to read them.
    for idx, g in enumerate(depth):
        t = pts + g * d
        t[~live] = 0
        loc = t[..., ::-1]
        if np.any(loc < 0) or np.any(loc >= np.array(data.shape) - 1):
            raise ValueError("bounds")
        if not all_good:
            base = loc.astype("i4")
            lo = base // size
            hi = (base + 1) // size
            z = inside[lo[:, :, 0], lo[:, :, 1], lo[:, :, 2]]
            if not z[live].all():
                raise ValueError(
                    ("unregistered primary CT", idx, int((live & ~z).sum()))
                )
            cross = live & (lo != hi).any(2)
            if cross.any():
                lower = lo[cross]
                upper = hi[cross]
                for corner in product((lower, upper), repeat=3):
                    addresses = tuple(p[:, j] for j, p in enumerate(corner))
                    if not inside[addresses].all():
                        raise ValueError("unregistered boundary")
        v = map_coordinates(
            data,
            loc.transpose(2, 0, 1),
            order=1,
            prefilter=False,
            output="d",
            mode="constant",
        )
        v[~live] = 0
        layers[idx] = np.rint(v).astype("u1")
    return layers, live


def infer(net, a):
    if a.dtype != np.uint8 or a.shape != (17, 384, 384):
        raise ValueError("CT")
    lo, hi = np.percentile(a, [1, 99])
    u = np.clip(a.astype("f"), lo, hi)
    med = np.median(u)
    spread = 1.4826 * np.median(np.abs(u - med))
    div = spread if spread else (a.std() or 1)
    tensor = net.torch.from_numpy(np.ascontiguousarray((u - med) / div, dtype="f"))
    with net.torch.inference_mode():
        pred = net.model(tensor[None, None])["ink"]
        if isinstance(pred, (list, tuple)):
            pred = pred[0]
        z = pred[0, 0].float().numpy().copy()
    if z.shape != (384, 384) or not np.isfinite(z).all():
        raise ArithmeticError("model")
    return z, [float(x) for x in (lo, hi, med, div)]


def fields(inputs, fits, c, methods):
    folder = inputs / "examples" / c
    original, _, prediction, regions, _ = verify(folder / "masked", fits / c)
    if len(regions) != 12:
        raise ValueError("fit required for every gap")
    missing = (original == -1).all(2)
    geo = {"transport": prediction}
    for name in ("published", "villa", "guided", "harmonic"):
        if name in methods:
            geo[name] = load(folder / name)[0]
    if "ridge" in methods:
        with np.load(fits / (c + "-alternatives.npz"), allow_pickle=False) as z:
            for k in ("ridge", "motion", "plate", "collar"):
                geo[k] = z[k]
    for name, q in geo.items():
        if (
            q.shape != (288, 384, 3)
            or q.dtype != np.float32
            or not np.isfinite(q).all()
            or np.any(q < 0)
            or not np.array_equal(original[~missing], q[~missing])
        ):
            raise ValueError(f"bad mesh {name}")
    return {k: geo[k] for k in methods}


def examples(inputs, fetch, full):
    sources(inputs, None, fetch, "score")
    if full:
        manifest = checked(inputs, benchmark, "checksums.sha256", sums, fetch)
        pins = {idx[66:]: idx[:64] for idx in manifest.decode().splitlines()}
        for c in cases:
            for k in ("meta.json", "x.tif", "y.tif", "z.tif"):
                path = f"examples/{c}/harmonic/{k}"
                checked(inputs, benchmark, path, pins[path], fetch)


def materialize(receipt, locks, methods, folder):
    status = {}
    for tag, d in locks.items():
        p = folder / tag / "tile.json"
        if not p.exists():
            return False
        actual = json.loads(p.read_bytes())
        if set(actual["models"]) != set(methods):
            raise ValueError("inconsistent replay")
        if (
            actual["case"] != d["case"]
            or actual["i"] != d["i"]
            or actual["reader"] != WEIGHTS
            or actual["locked"] != receipt["seal"]
        ):
            raise ValueError(tag)
        for k in methods:
            q = p.parent / (k + ".npz")
            if file_sha(q) != actual["models"][k]["sha"]:
                raise ValueError("changed output")
            for field in ("mesh", "layer12", "stack", "valid"):
                if actual["models"][k][field] != d["models"][k][field]:
                    raise ValueError("changed input " + tag)
        status[tag] = file_sha(p)
    write_once(folder / "measured.json", encode(dict(receipt, records=status)))
    checked_records(folder, methods)
    return True


def replay(a):
    receipt, locks = registered()
    examples(a.inputs, a.fetch, a.full)
    methods = FULL if a.full else PRIMARY

    section_lock = REFERENCE / "sections.json"
    if (
        file_sha(section_lock)
        != "5ebd33dfa663670cdca204e8e22d049351b95dec438fe4c55dc1485e0232009e"
    ):
        raise ValueError("changed sections register")
    ct_sources = {**receipt["ct"], **json.loads(section_lock.read_bytes())["extra"]}

    @lru_cache(216)
    def block(key):
        return retrieve(key, ct_sources[key], a.ct_cache, a.fetch)

    net = None
    if not a.geometry_only:
        net = Reader(a.vendor, a.weights)
    for c in cases:
        meshes = fields(a.inputs, a.fits, c, methods)
        norms = {k: normal(x.astype("d")) for k, x in meshes.items()}
        for i in range(12):
            tag = f"{c}-{i:02d}"
            record = locks[tag]
            target = a.output / tag
            for k, q in meshes.items():
                if digest(q) != record["models"][k]["mesh"]:
                    raise ValueError(f"geometry changed {c} {k}")
            if a.geometry_only or (a.only and tag != a.only):
                continue
            if (target / "tile.json").exists():
                continue
            y, x = divmod(i, 4)
            sl = np.s_[y * 96 : y * 96 + 96, x * 96 : x * 96 + 96]
            lo, hi = bounds(meshes, sl)
            volume, origin, inside, keys = region(lo, hi, receipt["ct"], block)
            records = {}
            start = time.monotonic()
            for k, q in meshes.items():
                stack, valid = sample(q, norms[k], sl, volume, origin, inside)
                if not valid[64:-64, 64:-64].all():
                    raise ValueError("incomplete support")
                source = record["models"][k]
                if (
                    digest(stack) != source["stack"]
                    or digest(stack[8]) != source["layer12"]
                ):
                    raise ValueError(f"changed stack {tag} {k}")
                logits, scale = infer(net, stack)
                buf = io.BytesIO()
                np.savez_compressed(buf, logits=logits, layer12=stack[8])
                b = buf.getvalue()
                write_once(target / (k + ".npz"), b)
                records[k] = dict(
                    source,
                    scale=scale,
                    logits=digest(logits),
                    sha=sha(b),
                    valid=int(valid.sum()),
                )
                print(
                    tag,
                    k,
                    "exact logits"
                    if digest(logits) == source["logits"]
                    else "different logits",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            if a.sections:
                sections(a.output, tag, meshes, norms, sl, ct_sources, block)
            write_once(
                target / "tile.json",
                encode(
                    dict(
                        record,
                        models=records,
                        blocks=keys,
                        code=file_sha(Path(__file__)),
                    )
                ),
            )
        print(c, "all meshes match the original geometry", flush=True)
    if (
        not a.geometry_only
        and not a.only
        and not materialize(receipt, locks, methods, a.output)
    ):
        raise ValueError("incomplete replay")


def section(vol, orig, inside, xyz, side=384):
    z = int(np.rint(xyz[2]))
    xy = np.rint(xyz[:2]).astype(int) - side // 2
    offset = xy - orig[:2]
    p = np.arange(side)
    x = offset[0] + p
    y = offset[1] + p
    good = (
        (x[None, :] >= 0)
        & (y[:, None] >= 0)
        & (x[None, :] < vol.shape[2])
        & (y[:, None] < vol.shape[1])
    )
    j = z - orig[2]
    if not 0 <= j < len(vol):
        raise ValueError("axial")
    x = x.clip(0, vol.shape[2] - 1)
    y = y.clip(0, vol.shape[1] - 1)
    ok = good & inside[j // 128, (y // 128)[:, None], (x // 128)[None, :]]
    return np.where(ok, vol[j, y[:, None], x[None, :]], 0), ok, [*map(int, xy), z]


def fiber(q, n, sl, vol, orig, inside, depth=0.5):
    xyz = grid(q.astype("d"), sl) - orig
    d = grid(n, sl)
    live = np.isfinite(xyz).all(2) & np.isfinite(d).all(2)
    d[~live] = [0, 0, 1]
    d = unit(d)
    h = xyz + depth * d
    h[~live] = 0
    t = h[..., ::-1]
    if np.any(t < 0) or np.any(t >= np.array(vol.shape) - 1):
        raise ValueError("bounds")
    for corner in np.ndindex(2, 2, 2):
        z, y, x = ((t.astype("i4") + corner) // 128).transpose(2, 0, 1)
        if np.any(live & ~inside[z, y, x]):
            raise ValueError("missing sample")
    vals = map_coordinates(
        vol, t.transpose(2, 0, 1), output="f", order=1, mode="constant"
    )
    return np.where(live, np.rint(vals).clip(0, 255), 0).astype("u1"), live


def sections(output, tag, meshes, normals, sl, ct, block):
    geom = {k: meshes[k] for k in ("villa", "guided", "transport", "published")}
    low, high = bounds(geom, sl, 12)
    vol, o, inside, keys = region(low, high, ct, block)
    p = geom["published"][sl][16:-16, 16:-16].reshape(-1, 3)
    store = {}
    cuts = []
    for j, z in enumerate(np.percentile(p[:, 2], [22, 50, 78])):
        close = p[abs(p[:, 2] - z) < 3]
        ctr = np.median(close if len(close) else p, axis=0)
        ctr[2] = z
        a, v, start = section(vol, o, inside, ctr)
        store[f"xy{j}"] = a
        store[f"seen{j}"] = np.packbits(v)
        cuts.append(dict(origin=start, supported=int(v.sum())))
    for k, q in geom.items():
        plane, v = fiber(q, normals[k], sl, vol, o, inside)
        store[k] = plane
        store[k + "_valid"] = np.packbits(v)
    buf = io.BytesIO()
    np.savez_compressed(buf, **store)
    expected = json.loads((REFERENCE / "sections.json").read_bytes())["plates"][tag]
    if cuts != expected["cuts"]:
        raise ValueError("mismatched CT intersections")
    dst = output / "plates"
    write_once(dst / (tag + ".npz"), buf.getvalue())
    write_once(
        dst / (tag + ".json"),
        encode(
            dict(
                key=tag,
                cuts=cuts,
                blocks={k: ct[k] for k in keys},
                hash=sha(buf.getvalue()),
                direction=0.5,
                inputs={k: digest(q) for k, q in geom.items()},
            )
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "fits", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--vendor", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--ct-cache", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--full",
        action="store_true",
        help="include experimental comparisons from alternatives.py",
    )
    p.add_argument("--geometry-only", action="store_true")
    p.add_argument("--sections", action="store_true")
    p.add_argument("--only", choices=TAGS)
    args = p.parse_args()
    if not (REFERENCE / "measured.json").is_file():
        p.error("replay requires separate study records in results/ink (see INK.md)")
    if not args.geometry_only and (not args.vendor or not args.weights):
        p.error("provide --vendor and --weights")
    replay(args)
