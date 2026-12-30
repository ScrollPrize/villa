"""Replay the geometry locks, simulated interactions, and per-method counts.

Default is an offline replay on a compact, derived example. Use --native to
replay Repair and Pinpoint on public inputs without the external comparator.
"""

from __future__ import annotations

import argparse
import ast
import csv
from functools import lru_cache
import io
import itertools
import json
import os
from pathlib import Path
import struct
import sys
import time
from urllib.request import Request, urlopen
import zlib

# Match the reference arithmetic. Set these before NumPy is imported.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.ndimage import map_coordinates
import tifffile

from scrollphase_pinpoint._repair import fit, volume
from scrollphase_pinpoint._repair.volume import digest, sha
from scrollphase_pinpoint.model import hidden, interior
from trial import Region, forecast, judge, write_csv


HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources"
EVIDENCE = HERE.parent / "evidence"
URL = "https://raw.githubusercontent.com/salasana7/papyrus-repair/bae01dea0e894d54e7e5ff9cf4f21455c4dad67d/fill.py"
SOURCE_SHA = "b7bf07a94b5152917954d551d6e1b6b06ed6bd30007638b59c4a8b6d6d0869a8"


def require(test, message):
    if not test:
        raise ValueError(message)


def download(url, limit, member=None):
    """Read a bounded public HTTPS object or one pinned range from a ZIP."""
    require(
        url.startswith(
            (
                "https://huggingface.co/datasets/",
                "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/",
                "https://raw.githubusercontent.com/salasana7/papyrus-repair/",
            )
        ),
        "unknown input source",
    )
    headers = {"Accept-Encoding": "identity"}
    if member:
        start = member["pos"]
        end = min(start + member["compressed"] + 4096, member["archive_size"])
        require(
            0 < end - start <= limit and 0 < member["length"] <= limit,
            "oversize member",
        )
        limit = end - start
        headers["Range"] = f"bytes={start}-{end - 1}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as r:
                require(r.url.startswith("https://"), "insecure redirect")
                if member:
                    expect = f"bytes {start}-{end - 1}/{member['archive_size']}"
                    require(
                        r.status == 206 and r.headers.get("Content-Range") == expect,
                        "incorrect ZIP range",
                    )
                else:
                    require(r.status == 200, "unexpected response status")
                raw = r.read(limit + 1)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    require(len(raw) <= limit, "oversize fetch")
    if not member:
        return raw
    require(len(raw) == limit and raw[:4] == b"PK\x03\x04", "truncated ZIP range")
    name_len, extra = struct.unpack_from("<HH", raw, 26)
    require(
        struct.unpack_from("<H", raw, 8)[0] == 8
        and raw[30 : 30 + name_len].decode() == member["path"],
        "wrong ZIP member",
    )
    k = 30 + name_len + extra
    src = raw[k : k + member["compressed"]]
    codec = zlib.decompressobj(-15)
    raw = codec.decompress(src, member["length"] + 1)
    require(
        len(src) == member["compressed"]
        and len(raw) == member["length"]
        and codec.eof
        and not codec.unused_data
        and zlib.crc32(raw) == member["crc"],
        "corrupt ZIP member",
    )
    return raw


class Inputs:
    def __init__(self, cache, fetch, catalog):
        self.root = cache.resolve()
        self.fetch = fetch
        self.data = catalog

    def path(self, name):
        p = (self.root / name).resolve()
        require(p.is_relative_to(self.root), "input escaped cache directory")
        return p

    def get(self, name, info, limit):
        p = self.path(name)
        if p.is_file():
            require(p.stat().st_size <= limit, "oversize input " + str(p))
            data = p.read_bytes()
        else:
            require(self.fetch, f"missing {p}, see REPLAY.md for opt-in download")
            data = download(info["url"], limit, info.get("member"))
        require(sha(data) == info["sha256"], "SHA-256 mismatch on " + str(p))
        if not p.exists():
            p.parent.mkdir(exist_ok=True, parents=True)
            with p.open("xb") as f:
                f.write(data)
        return data

    @lru_cache(maxsize=1)
    def chart(self, name):
        files = self.data["charts"][name]
        planes = []
        for axis in "xyz":
            raw = self.get(f"charts/{name}/{axis}.tif", files[axis], 128 << 20)
            planes.append(tifffile.imread(io.BytesIO(raw)))
        return np.stack(planes, axis=-1)

    def reference(self, key):
        # A reviewer can also supply a checked 72 x 72 XYZ crop.
        p = self.path("regions/" + key + ".f32")
        if p.is_file():
            require(p.stat().st_size == 72 * 72 * 12, "wrong crop size")
            return np.fromfile(p, "<f4").reshape(72, 72, 3)
        site = self.data["sites"][key]
        chart = self.chart(site["chart"])
        r, c = site["row"], site["col"]
        return chart[r : r + 72, c : c + 72].copy()

    @lru_cache(maxsize=3)
    def m7(self, scroll):
        return PinnedVolume(self, scroll)


class PinnedVolume(volume.Volume):
    def __init__(self, inputs, scroll):
        self.inputs = inputs
        self.prefix = "m7/" + scroll + "/"
        self.pins = inputs.data["m7"][scroll]
        self.obtain(".zarray", 1 << 20)
        super().__init__(inputs.path(self.prefix))

    def obtain(self, key, limit):
        spec = {"url": self.pins["url"] + key, "sha256": self.pins["sha256"][key]}
        return self.inputs.get(self.prefix + key, spec, limit)

    @lru_cache(maxsize=10)
    def chunk(self, key):
        if key not in self.pins["sha256"]:
            # Volume.planes and GuidedGrid separately enforce interpolation support.
            return None
        raw = self.obtain(key, 2 * 192**3 + 65536)
        self.reads[key] = sha(raw)
        decoded = self.codec.decode(raw) if self.codec else raw
        return np.frombuffer(decoded, np.uint8).reshape(self.chunks)


class GuidedGrid:
    """Track the exact support of the comparator's trilinear volume queries."""

    def __init__(self, v):
        self.v = v
        self.shape = v.shape
        self.crop = None
        self.checked = False

    def __getitem__(self, sl):
        low = np.array([part.start for part in sl])
        high = np.array([part.stop for part in sl])
        self.crop, self.valid = self.v.read(low, high)
        self.checked = False
        return self.crop

    def sample(self, field, locations, **kwargs):
        if field is self.crop:
            require(kwargs["order"] == 1, "comparator interpolation changed")
            if self.valid is not None:
                w = map_coordinates(self.valid, locations, order=1, output="d")
                require(
                    w.min() >= 1.0 - 1e-10,
                    "missing a comparator interpolation neighbor",
                )
            self.checked = True
        return map_coordinates(field, locations, **kwargs)


def is_published(key):
    return key.startswith(("dev/dev-w058-", "dev/dev-w060-"))


@lru_cache(maxsize=1)
def published_chart(inputs, winding):
    planes = []
    for axis, info in sorted(inputs.data["published_guided"][winding].items()):
        data = inputs.get(f"examples/{winding}/guided/{axis}.tif", info, 1 << 20)
        planes.append(tifffile.imread(io.BytesIO(data)))
    a = np.stack(planes, axis=-1)
    require(a.shape == (288, 384, 3) and a.dtype == np.float32, "published chart")
    return a


def published_guided(inputs, key):
    """Use the archived benchmark grid, including its original float32 rounding."""
    require(is_published(key), "expected a PHerc. 1447 development site")
    winding = inputs.data["sites"][key]["chart"]
    i = int(key.rsplit("-", 1)[1]) - 1
    require(0 <= i < 12, "development hole index")
    r, c = 12 + 96 * (i // 4), 12 + 96 * (i % 4)
    return published_chart(inputs, winding)[r : r + 72, c : c + 72].copy()


def comparator(inputs):
    """Use only five functions and SciPy imports from the reviewed revision."""
    raw = inputs.get("fill.py", {"url": URL, "sha256": SOURCE_SHA}, 1 << 20)
    chosen = ["solve", "harmonic", "sample", "guided", "repair"]
    tree = ast.parse(raw, filename=URL)
    body = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in chosen)
        or (
            isinstance(n, ast.ImportFrom) and n.module in ("scipy.ndimage", "scipy.fft")
        )
    ]
    require(
        [n.name for n in body if isinstance(n, ast.FunctionDef)] == chosen,
        "upstream methods changed",
    )
    functions = compile(ast.Module(body=body, type_ignores=[]), URL, "exec")

    def guided(x, v):
        grid = GuidedGrid(v)
        env = {"np": np}
        exec(functions, env)
        env["mc"] = grid.sample
        g, _, reports = env["repair"](x.copy(), grid)
        require(
            len(reports) == 1 and reports[0]["status"] == "proposed" and grid.checked,
            f"comparator failure {reports}",
        )
        return g

    return guided


class FrozenRays:
    """Return the stored M7 profiles only for the same origins and directions."""

    def __init__(self, meta, profiles, shape):
        self.meta = meta
        self.profiles = profiles
        self.shape = shape

    def sample(self, origins, normals, radius):
        require(
            radius == 68
            and digest(origins) == self.meta["origin_sha256"]
            and digest(normals) == self.meta["normal_sha256"],
            "sample lines changed",
        )
        require(
            digest(self.profiles) == self.meta["profiles_sha256"],
            "profile data changed",
        )
        return self.profiles


def example(meta, lock):
    raw = (SOURCES / (lock["case"] + ".npz")).read_bytes()
    require(sha(raw) == meta["sha256"], "offline sample digest")
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        return (
            arrays["reference"],
            FrozenRays(meta, arrays["profiles"], tuple(lock["scope"])),
            arrays["guided"],
        )


def replay(key, lock, expected, inputs, guided):
    if guided is None:
        ref, v, g = example(inputs.data["example"], lock)
    else:
        ref = inputs.reference(key)
        v = inputs.m7(lock["scroll"])
    require(
        digest(ref) == inputs.data["sites"][key]["sha256"], "reference crop changed"
    )
    x = hidden(ref)
    mask = interior(x.shape[:2])
    require(digest(x) == lock["hidden"], "masked input changed")
    b, p, c, _ = fit.offsets(x, mask, v)
    if guided == "native":
        # The frozen trial requires a fourth array even when the comparator
        # is omitted. Duplicate Repair in that unused slot only. Its existing
        # locked hash remains mandatory. Discard the duplicate before checking
        # scores and never emit it. No on-disk record is changed.
        g = b
        lock = {**lock, "guided": lock["baseline"]}
    elif guided == "local":
        path = inputs.path("guided/" + key + ".f32")
        require(path.stat().st_size == 72 * 72 * 12, "wrong guided grid size")
        g = np.fromfile(path, "<f4").reshape(72, 72, 3)
    elif guided is not None and is_published(key):
        g = published_guided(inputs, key)
    elif guided is not None:
        g = guided(x, v)
    r = Region(
        lock["case"],
        lock["cohort"],
        lock["scroll"],
        lock["winding"],
        x,
        b,
        g,
        p,
        c,
        v.shape,
    )
    # judge verifies the forecast lock before it computes any simulated measurement.
    try:
        rows = judge(r, ref, locked=lock)
    except ValueError:
        _, _, rec = forecast(r)
        diff = [k for k in set(rec) | set(lock) if rec.get(k) != lock.get(k)]
        if diff:
            raise ValueError(f"forecast lock drift in {sorted(diff)}") from None
        raise
    require(len(rows) == len(expected) == 15, "expected 15 methods")
    if guided == "native":
        require(
            rows[0]["method"] == expected[0]["method"] == "guided"
            and rows[0]["output"] == rows[1]["output"]
            and rows[1]["method"] == "repair",
            "expected the unused comparator slot to duplicate Repair",
        )
        rows, expected = rows[1:], expected[1:]
    for actual, wanted in zip(rows, expected):
        differences = [
            k for k, v in actual.items() if ("" if v is None else str(v)) != wanted[k]
        ]
        require(not differences, f"CSV drift for {actual['method']} in {differences}")
    return rows


def suitable(patch):
    p = patch.astype("d")
    if p.shape != (72, 72, 3) or not np.isfinite(p).all() or p.min() < 0:
        return "support"
    for axis in (0, 1):
        distance = np.linalg.norm(np.diff(p, axis=axis), axis=-1)
        if distance.min() < 1 or distance.max() > 10:
            return "spacing"
    dy, dx = np.gradient(p, axis=(0, 1))
    if np.linalg.norm(np.cross(dx, dy), axis=-1).min() <= 1:
        return "area"
    return "eligible"


def support(chart, keys):
    """Query the presence mask at the exact trilinear locations used for M7."""
    mask = interior(chart.shape[:2])
    _, a, n = fit.geometry(hidden(chart), mask)
    q = a[3:-3, 3:-3]
    n = n[3:-3, 3:-3]
    d = 68 * abs(n)
    first = np.floor((q - d).min((0, 1))).astype(int)
    end = np.floor((q + d).max((0, 1))).astype(int) + 2
    missing = []
    for k in itertools.product(
        *(range(i // 192, (j - 1) // 192 + 1) for i, j in zip(first, end))
    ):
        if "/".join(map(str, k[::-1])) in keys:
            continue
        p = np.array(k) * 192
        if not ((q + d > p - 1) & (q - d < p + 192)).all(2).any():
            continue
        # Endpoints and zero are members of the 137-point stencil.
        if any(
            ((x >= p) & (x <= p + 191)).all(2).any()
            for x in (q, q + n * 68, q - n * 68)
        ):
            return "absent"
        missing.append(p)
    if missing:
        grid = np.ones(end - first, "u1")
        for p in missing:
            grid[
                volume.segment(
                    np.maximum(p - first, 0), np.minimum(p + 192, end) - first
                )
            ] = 0
        locations = (q - first)[..., None, :] + n[..., None, :] * np.arange(-68, 69)[
            :, None
        ]
        w = map_coordinates(grid, np.moveaxis(locations, -1, 0), order=1, output="d")
        if w.min() < 1.0 - 1e-10:
            return "absent"
    return "covered"


def selection(inputs, controls=False):
    """Derive the chart coordinates without opening lock or score records."""
    sites = inputs.data["sites"]
    selected = set()

    def match(key, name, chart, r, c):
        spec = dict(
            chart=name, row=r, col=c, sha256=digest(chart[r : r + 72, c : c + 72])
        )
        require(spec == sites[key] and key not in selected, "site differs " + key)
        selected.add(key)

    if controls:
        with (SOURCES / "control-coverage.csv").open(newline="") as f:
            records = list(csv.DictReader(f))
        require(len(records) == 31, "control roster changed")
        for item in records:
            name = item["chart"]
            chart = inputs.chart(name)
            r, c = int(item["row"]), int(item["col"])
            status = suitable(chart[r : r + 72, c : c + 72])
            require(status == item["status"], "control eligibility changed")
            if status == "eligible":
                match("new/" + item["case"], name, chart, r, c)
        require(len(selected) == 12, "control selection changed")
        print("PASS  12 of 31 prior boxes eligible for the geometry control")
        return

    with (SOURCES / "primary-coverage.csv").open(newline="") as f:
        roster = {
            (d["chart"], int(d["row"]), int(d["col"])): d["status"]
            for d in csv.DictReader(f)
        }
    rectangles = {"w058": (768, 408), "w060": (168, 648)}
    pins = inputs.data["m7"]["PHerc1447"]["sha256"]
    omitted = json.loads((EVIDENCE / "extension" / "excluded.json").read_bytes())
    absent = {item["case"] for item in omitted}
    require(
        len(omitted) == len(absent) == 77
        and all(
            item["reason"] == "a required volume chunk is missing" for item in omitted
        ),
        "extension exclusion list differs",
    )
    for name in ("w058", "w060", "w062", "PHerc0814", "PHerc0841"):
        chart = inputs.chart(name)
        if name in rectangles:
            top, left = rectangles[name]
            for i in range(12):
                r = top + 12 + 96 * (i // 4)
                c = left + 12 + 96 * (i % 4)
                match(f"dev/dev-{name}-{i + 1:02d}", name, chart, r, c)
        order = []
        for r in range(0, len(chart) - 71, 80):
            for c in range(0, chart.shape[1] - 71, 80):
                if suitable(chart[r : r + 72, c : c + 72]) == "eligible":
                    order.append((sha(f"{name}/{r}/{c}".encode()), r, c))
        kept = 0
        missing = 0
        for i, (_, r, c) in enumerate(sorted(order), 1):
            if name.startswith("w"):
                if (
                    name in rectangles
                    and r + 72 > top
                    and c + 72 > left
                    and r < top + 288
                    and c < left + 384
                ):
                    status = "overlap"
                else:
                    status = support(chart[r : r + 72, c : c + 72], pins)
                require(
                    status == roster.pop((name, r, c)),
                    f"eligibility changed at {name}/{r}/{c}",
                )
                if status != "covered":
                    continue
                key = f"new/{name}-{r}-{c}"
            else:
                key = (
                    f"dev/dev-{name}-{i:02d}"
                    if i <= 12
                    else f"extension/{name}-{i:03d}"
                )
                if i > 12:
                    condition = support(
                        chart[r : r + 72, c : c + 72],
                        inputs.data["m7"][name]["sha256"],
                    )
                    case = key.split("/", 1)[1]
                    require(
                        (condition == "absent") == (case in absent),
                        "extension availability changed " + key,
                    )
                    if case in absent:
                        missing += 1
                        absent.remove(case)
            match(key, name, chart, r, c)
            kept += 1
        print(
            f"{name}   {kept - missing} of {len(order)} suitable lattice windows scored",
            flush=True,
        )
    require(
        not absent
        and not roster
        and selected == {k for k in sites if not k.startswith("new/PHerc")},
        "unmatched candidate records",
    )
    print(
        f"PASS  {len(selected)} development, primary and additional definitions, including {len(omitted)} M7 exclusions"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", help="qualified site, e.g. new/w058-160-640")
    ap.add_argument(
        "--group",
        choices=("dev", "new", "extension", "all"),
        help="replay a complete group",
    )
    ap.add_argument("--cache", type=Path, default=Path("pinpoint-inputs"))
    ap.add_argument(
        "--fetch", action="store_true", help="allow downloading missing public inputs"
    )
    ap.add_argument(
        "--upstream",
        action="store_true",
        help="use original M7, published grids and the pinned external comparator",
    )
    ap.add_argument(
        "--native",
        action="store_true",
        help="rerun 14 methods on original M7 with no external comparator",
    )
    ap.add_argument(
        "--local-guided",
        action="store_true",
        help="offline M7 replay with previously saved guided XYZ crops",
    )
    ap.add_argument(
        "--selection",
        action="store_true",
        help="recompute eligibility on the five lattice charts",
    )
    ap.add_argument(
        "--controls",
        action="store_true",
        help="check eligibility of all 31 prior control boxes",
    )
    ap.add_argument("--out", type=Path, help="write verified rows to a fresh CSV path")
    args = ap.parse_args()
    if args.selection or args.controls:
        if (
            args.case
            or args.group
            or args.local_guided
            or args.upstream
            or args.native
            or args.out
            or (args.controls and args.selection)
        ):
            ap.error(
                "select a single eligibility audit and optional --cache and --fetch"
            )
        data = json.loads((SOURCES / "catalog.json").read_bytes())
        return selection(Inputs(args.cache, args.fetch, data), args.controls)
    if args.case and args.group:
        ap.error("select one --case or --group")
    if sum((args.native, args.upstream, args.local_guided)) > 1:
        ap.error("choose just one of --native, --upstream and --local-guided")
    if args.local_guided and args.fetch:
        ap.error("--local-guided runs offline with previously saved guided grids")
    if (
        not args.upstream
        and not args.local_guided
        and not args.native
        and (args.case or args.group or args.fetch)
    ):
        ap.error("select --native, --upstream or --local-guided, see REPLAY.md")
    catalog = json.loads((SOURCES / "catalog.json").read_bytes())
    inputs = Inputs(args.cache, args.fetch, catalog)
    site = None if args.group else args.case or catalog["example"]["site"]
    if site and site not in catalog["sites"]:
        ap.error("unknown site, see sources/catalog.json")
    groups = (
        ("dev", "new", "extension")
        if args.group == "all"
        else [args.group or site.split("/")[0]]
    )
    solve = None
    if args.upstream:
        solve = comparator(inputs)
    elif args.local_guided:
        solve = "local"
    elif args.native:
        solve = "native"
    rows = []
    n = 0
    for folder in groups:
        d = EVIDENCE / folder
        locks = json.loads((d / "locked.json").read_bytes())
        recorded = {}
        with (d / "counts.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                recorded.setdefault(row["case"], []).append(row)
        require(
            len(recorded) == len(locks) == len({r["case"] for r in locks}),
            "case list differs",
        )
        candidates = {key for key in catalog["sites"] if key.startswith(folder + "/")}
        if folder == "extension":
            exclusions = json.loads((d / "excluded.json").read_bytes())
            for item in exclusions:
                omitted = folder + "/" + item["case"]
                require(omitted in candidates, "unexpected or duplicate omission")
                candidates.remove(omitted)
                require(omitted != site, f"{omitted} excluded, {item['reason']}")
            print(
                f"{len(exclusions)} extension candidates excluded for missing input data"
            )
        require(
            {folder + "/" + name for name in recorded} == candidates,
            "incomplete scored roster",
        )
        for lock in locks:
            name = lock["case"]
            key = folder + "/" + name
            if site and key != site:
                continue
            try:
                here = replay(key, lock, recorded[name], inputs, solve)
            except (ValueError, OSError, KeyError) as exc:
                raise ValueError(f"{key} failed, {exc}") from exc
            n += 1
            rows.extend(here)
            if site:
                print("method             within3  over10   euclidean3")
                for r in here:
                    print(
                        f"{r['method']:<18}{r['within3']:8d}{r['over10']:8d}{r['euclidean3']:12d}"
                    )
            elif n % 10 == 0:
                print(f"Verified {n} regions through {key}", flush=True)
    require(n > 0, "no scored sites matched")
    if args.out:
        write_csv(args.out, rows)
    mode = (
        "original inputs, guided comparator explicitly omitted"
        if args.native
        else "local M7 + saved guided grids"
        if args.local_guided
        else "original inputs + published benchmark grids or upstream solve"
        if solve
        else "bundled profiles + saved guided grid"
    )
    print(
        f"PASS  {n} forecast(s), {len(rows)} exact rows including output hashes ({mode})"
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"FAIL  {e}")
