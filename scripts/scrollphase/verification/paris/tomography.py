"""Rebuild the 20 opposed cases directly from public CT and the installed release."""

import argparse
import hashlib
import io
import json
import lzma
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import requests
from numcodecs import blosc
from scrollphase import partition as pt, refine, reconnect, voxel_io
from scrollphase.io import digest

here = Path(__file__).resolve().parent
base = "https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/"
zarr = base + "volumes_zarr_standardized/54keV_7.91um_Scroll1A.zarr/0/"
nrrd = base + "volumetric-instance-labels/instance-labels-harmonized/"
manifest = "7e868140267beaa9e7843ba4aea4dc1ebea2b2451ca9f7a7e9ec9f22da126751"
middle = "857864969b82fbcb40e774e3fce4f7d52a6e97b6df389a5d6aa0afe27f86b5c5"
boundary = "107ee73e8b2e102d90e06866b75cc48555bd3ffd058bb5166aa1233540deeb24"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(entry):
    return (
        json.dumps(entry, allow_nan=False, indent=1, sort_keys=True) + "\n"
    ).encode()


def read(p, s):
    b = p.read_bytes()
    check(sha(b) == s, p.name)
    return json.loads(b)


def save(p, b):
    if p.exists():
        check(
            p.is_file() and not p.is_symlink() and p.read_bytes() == b,
            "receipt " + p.name,
        )
    else:
        with p.open("xb") as f:
            f.write(b)


def get(url, maximum, expected):
    for trial in range(12):
        try:
            with requests.get(url, stream=True, timeout=(15, 70)) as r:
                r.raise_for_status()
                check(r.url.startswith("https://"), "HTTPS")
                buf = io.BytesIO()
                for part in r.iter_content(131072):
                    check(buf.tell() + len(part) <= maximum, "too large")
                    buf.write(part)
                b = buf.getvalue()
                check(sha(b) == expected, "source changed " + url)
                return b
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            if status not in (None, 408, 429, 500, 502, 503, 504) or trial == 11:
                raise
            print("CT host retry", status, trial + 1, flush=True)
            time.sleep(min(90, 3 * 2**trial))


def segment(a):
    """Recreate the Paris 4 neighbor prediction without any reference labels."""
    fitted = pt.partition(a)
    d = dict(
        cloud=fitted.cloud,
        frame=fitted.frame,
        rank=fitted.rank,
        anchor=fitted.anchor,
        problem=fitted.problem,
    )
    proc, _ = refine.regroup(d, a)
    q = refine.lift(proc, proc["rank"])
    b = pt.paint(fitted.nearest, pt.density(a) > 0, q, int(q.min()) - 2)
    return b


class Reader:
    def __init__(self, release):
        self.register = read(here / "centers.json", middle)
        self.tiles = read(here / "sides.json", boundary)
        self.study = read(release / "verification/paths/index.json", manifest)["study"]
        self.release = release
        self.prefixes = set()
        self.blocks = set()
        self.sides = set()
        self.labels = {}
        self.plans = {}
        src = release / "src/scrollphase"
        for row in (release / "SCROLLPHASE.sha256").read_text().splitlines():
            key, rel = row.split(maxsplit=1)
            if rel.startswith("src/scrollphase/") and rel.endswith(
                (".py", ".json")
            ):
                check(
                    sha((Path(pt.__file__).parent / Path(rel).name).read_bytes())
                    == key
                    == sha((src / Path(rel).name).read_bytes()),
                    "installed " + rel,
                )
        for name, meta in self.study.items():
            record = meta["record"]
            run = record["run"]
            tag = name[:-2]
            original = self.register["cubes"][tag]
            check(
                original["origin"] == run["origin"]
                and original["ct"] == run["ct"]
                and record["tool"] == sha(Path(reconnect.__file__).read_bytes()),
                "training record",
            )
            ks = self.keys(tag)
            self.blocks.update(ks)
            self.prefixes.add(tag)
            for assignment in run["assignments"]:
                k = assignment["name"]
                check(
                    assignment["origin"] == self.tiles[k]["origin"], "neighbor origin"
                )
                self.sides.add(k)
            self.plans[name] = dict(
                scan=middle,
                neighbors=boundary,
                index=manifest,
                run=sha(encode(run)),
                code=record["tool"],
                ct=run["ct"],
                labels={
                    a["name"]: self.tiles[a["name"]]["labels"]
                    for a in run["assignments"]
                },
                outputs=run["outputs"],
            )
        check(
            self.sides == set(self.tiles)
            and self.prefixes == set(self.register["cubes"])
            and self.blocks == set(self.register["blocks"]),
            "complete addresses",
        )

    def metadata(self):
        data = get(zarr + ".zarray", 65536, self.register["metadata"])
        m = json.loads(data)
        check(
            m["chunks"] == [128] * 3
            and m["dtype"] == "|u1"
            and m["order"] == "C"
            and m["dimension_separator"] == "/"
            and m["compressor"]["id"] == "blosc",
            "Zarr layout",
        )

    def keys(self, tag):
        o = np.array(self.register["cubes"][tag]["origin"][::-1])
        check((o % 128 == 80).all(), "registration")
        return ["/".join(map(str, o // 128 + j)) for j in np.ndindex(3, 3, 3)]

    @lru_cache(maxsize=350)
    def block(self, k):
        sig, vox, n = self.register["blocks"][k]
        check(16 <= n <= 4 * 1024**2, "block length")
        data = get(zarr + k, n, sig)
        check(
            len(data) == n
            and int.from_bytes(data[4:8], "little") == 128**3
            and int.from_bytes(data[12:16], "little") == n,
            "block header",
        )
        arr = np.frombuffer(blosc.decompress(data), "u1").reshape(128, 128, 128)
        check(digest(arr) == vox, "block contents")
        return arr

    def center(self, tag, pool):
        info = self.register["cubes"][tag]
        ct = np.empty((256,) * 3, "u1")
        o = np.array(info["origin"][::-1])
        keys = self.keys(tag)
        for k, c in zip(keys, pool.map(self.block, keys)):
            left = np.array(list(map(int, k.split("/")))) * 128 - o
            lo = np.maximum(0, left)
            hi = np.minimum(256, left + 128)
            ct[tuple(map(slice, lo, hi))] = c[tuple(map(slice, lo - left, hi - left))]
        check(digest(ct) == info["ct"], "CT " + tag)
        return ct

    def side(self, name):
        cfg = self.tiles[name]
        if name not in self.labels:
            t = "_".join("%05d" % n for n in reversed(cfg["origin"]))
            data = get(nrrd + t + "/" + t + "_volume.nrrd", 38000000, cfg["hash"])
            a, o = voxel_io.from_nrrd(io.BytesIO(data), axes="zyx")
            del data
            check(
                a.shape == (256,) * 3
                and o == tuple(cfg["origin"])
                and digest(a) == cfg["ct"],
                "raw neighbor " + name,
            )
            b = segment(a)
            check(digest(b) == cfg["labels"] and b.max() <= 255, "neighbor fit " + name)
            self.labels[name] = zlib.compress(b.astype("u1").tobytes(), level=1)
            print("segmented", name, len(self.labels), flush=True)
        labels = (
            np.frombuffer(zlib.decompress(self.labels[name]), "u1")
            .reshape(256, 256, 256)
            .astype("<u2")
        )
        check(digest(labels) == cfg["labels"], "stored labels")
        return labels

    def run(self, tag, ct, scratch, fields=None):
        plan = self.study[tag]["record"]["run"]
        study = plan["study"]
        check(
            study["gap"] == "gap.nrrd"
            and [t["labels"] for t in study["tiles"]] == ["low.nrrd", "high.nrrd"],
            "filenames",
        )
        with TemporaryDirectory(dir=scratch) as tmp:
            p = Path(tmp)
            sides = []
            for place in study["tiles"]:
                name = place["name"]
                labels = self.side(name)
                voxel_io.write_nrrd(
                    p / place["labels"], labels, tuple(self.tiles[name]["origin"])
                )
                axis = 2 - "xyz".index(tag[-1])
                face = np.take(labels, 0 if sides else -1, axis=axis).astype("u1")
                sides.append(face.tobytes())
                del labels
            voxel_io.write_nrrd(p / "gap.nrrd", ct, tuple(plan["origin"]))
            (p / "study.json").write_bytes(encode(study))
            reconnect.propose(p / "study.json", p / "result")
            report = json.loads((p / "result/run.json").read_bytes())
            check(
                report == plan,
                "run disagreement "
                + tag
                + " "
                + str([k for k in report if report[k] != plan.get(k)]),
            )
            for file, sig in plan["outputs"].items():
                check(
                    sha((p / "result" / file).read_bytes()) == sig, "generated " + file
                )
            q, origin = voxel_io.read_nrrd(p / "result/local-ranks.nrrd")
            check(
                digest(q) == self.register["cubes"][tag[:-2]]["local"]
                and origin == tuple(plan["origin"]),
                "rank voxels",
            )
            a, o = voxel_io.read_nrrd(p / "result/continuations.nrrd")
            check(
                o == origin
                and int(a.max()) <= 255
                and digest(a.astype("u1")) == self.study[tag]["path"],
                "continuation",
            )
            check([sha(side) for side in sides] == self.study[tag]["raw_faces"],
                  "neighbor faces")
            if fields:
                fields.mkdir(exist_ok=True, parents=True)
                data = a.astype("u1").tobytes() + b"".join(sides)
                save(fields / (tag + ".xz"), lzma.compress(data, preset=5))
            print(
                "matched",
                tag,
                len(plan["witnesses"]),
                plan["summary"]["voxels"],
                len(plan["outputs"]),
                flush=True,
            )
            return self.plans[tag]


def main(a):
    obj = Reader(a.release)
    cases = sorted(obj.study)
    if a.check:
        check(not (a.fetch or a.resume or a.only or a.fields), "use --check by itself")
    else:
        check(a.folder is not None, "output folder required")
        a.folder.mkdir(exist_ok=True, parents=True)
    names = [a.only] if a.only else cases
    check(all(k in cases for k in names), "case")
    todo = []
    for k in names:
        if a.check:
            continue
        f = a.folder / (k + ".json")
        if a.resume and f.exists() and (not a.fields or (a.fields / (k + ".xz")).is_file()):
            check(f.read_bytes() == encode(obj.plans[k]), "previous " + k)
            print("prior receipt", k, flush=True)
        else:
            todo.append(k)
    if todo:
        check(a.fetch, "pass --fetch to retrieve missing data")
        obj.metadata()
        active = None
        with ThreadPoolExecutor(2) as pool:
            for tag in todo:
                if tag[:-2] != active:
                    active = tag[:-2]
                    ct = obj.center(active, pool)
                    print("center", active, flush=True)
                rec = obj.run(tag, ct, a.scratch, a.fields)
                save(a.folder / (tag + ".json"), encode(rec))
    if not a.check:
        print("replayed", len(todo), "of", len(names), "in this invocation")
    if len(names) == len(cases):
        summary = dict(
            trials=len(names),
            centers=len(obj.prefixes),
            blocks=len(obj.blocks),
            compressed_block_bytes=sum(t[-1] for t in obj.register["blocks"].values()),
            sides=len(obj.tiles),
            outputs=sum(len(item["outputs"]) for item in obj.plans.values()),
            plans={k: sha(encode(v)) for k, v in obj.plans.items()},
        )
        check(
            (here / "replay.json").read_bytes() == encode(summary), "registered plans"
        )
        if a.check:
            print("Plan and input inventory only. No CT was fetched or processed.")
        else:
            save(a.folder / "replay.json", encode(summary))
        print({k: v for k, v in summary.items() if k != "plans"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the planned records offline without rerunning segmentation",
    )
    parser.add_argument("--release", default=here.parents[1], type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--fields", type=Path, help="Save predicted components and automatic contact faces")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only")
    parser.add_argument("--fetch", action="store_true")
    main(parser.parse_args())
