"""Rebuild directional CT support and, optionally, the bundled interactive example."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from functools import lru_cache

from replay import (
    EVIDENCE,
    SOURCES,
    Inputs,
    PinnedVolume,
    require,
    example,
    digest,
    hidden,
)
from scrollphase_pinpoint import case, model, page, proof, reach
from scrollphase_pinpoint._repair import volume
import numpy as np


def doc(path):
    return json.loads(path.read_bytes())


class CT(PinnedVolume):
    def __init__(self, inputs, pins):
        self.inputs = inputs
        self.prefix = "ct/PHerc1447/0/"
        self.pins = pins
        self.obtain(".zarray", 1 << 20)
        volume.Volume.__init__(self, inputs.path(self.prefix))
        require(tuple(self.chunks) == (128, 128, 128), "unexpected CT shape")

    @lru_cache(maxsize=40)
    def chunk(self, key):
        if key not in self.pins["sha256"]:
            return None
        data = self.obtain(key, 128**3)
        self.reads[key] = volume.sha(data)
        return np.frombuffer(data, np.uint8).reshape(self.chunks)


def recorded(p, e, b, ref, ct):
    meta = dict(scale=[0.25, 0.25], name="PHerc. 1447 · w058", voxel_size_um=8.64)
    record = dict(
        box=[4, 4, 64, 64],
        selected=list(e.ij),
        predicted=p.receipt(),
        reach=e.summary(),
        limits=b.summary(),
    )
    review = case.Review(ref, meta, np.s_[0:72, 0:72], p, e, b, record)
    data = page.packet(review, ct)
    data.update(
        example=True,
        origin=[160, 640],
        selected=[160 + e.ij[0], 640 + e.ij[1]],
        other={},
    )
    for a in data["ready"]:
        a.pop("choices", None)
    raw = json.dumps(
        data, separators=(",", ":"), allow_nan=False, ensure_ascii=True
    ).replace("<", "\\u003c")
    template = Path(page.__file__).with_name("desk.html").read_text(encoding="utf-8")
    return template.replace("__REVIEW__", raw).encode()


def restore(inputs, site, lock):
    row = inputs.data["sites"][site]
    if site == inputs.data["example"]["site"]:
        ref, v, _ = example(inputs.data["example"], lock)
    else:
        ref = inputs.reference(site)
        v = inputs.m7("PHerc1447")
    require(digest(ref) == row["sha256"], "reference digest " + site)
    x = hidden(ref)
    require(digest(x) == lock["hidden"], "input digest " + site)
    p = model.prepare(x, v)
    require(
        all(lock[k] == v for k, v in p.receipt().items()), "frozen proposal " + site
    )
    return p, ref


def check(p, e, b, d):
    require(e.summary() == d["sampling"], "measured depth table")
    require(
        all(d["bound"][k] == v for k, v in b.summary().items()), "CT support result"
    )
    require(np.all(e.levels[:49] <= b.ceiling_minus), "negative ceiling breached")
    require(np.all(e.levels[48:] <= b.ceiling_plus), "positive ceiling breached")
    require(b.minimum <= min(e.count), "incompatible directions")
    require(np.all(e.blocked[b.impossible]), "invalid exclusion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("pinpoint-inputs"))
    parser.add_argument(
        "--fetch", action="store_true", help="opt in to acquiring missing public inputs"
    )
    parser.add_argument("--all", action="store_true", help="check all 65 cases")
    parser.add_argument(
        "--html",
        type=Path,
        help="regenerate the recorded review and compare it byte for byte",
    )
    args = parser.parse_args()
    inputs = Inputs(args.cache, args.fetch, doc(SOURCES / "catalog.json"))
    pins = doc(EVIDENCE / "support" / "ct.json")
    cases = doc(EVIDENCE / "support" / "counts.json")
    locks = {
        x["case"]: x
        for group in ("dev", "new")
        for x in doc(EVIDENCE / group / "locked.json")
    }
    example_key = inputs.data["example"]["site"].split("/")[1]
    ct = CT(inputs, pins)
    n = 0
    for key, d in cases.items():
        if not args.all and key != example_key:
            continue
        site = ("dev/" if key.startswith("dev-") else "new/") + key
        p, ref = restore(inputs, site, locks[key])
        e = reach.measured(p, ct)
        b = proof.bound(p, ct, e.threshold)
        check(p, e, b, d)
        n += 1
        if key == example_key and args.html:
            examples = EVIDENCE.parent / "examples"
            local = doc(examples / "ct-blocks.json")
            require(
                all(v == pins["sha256"].get(k, v) for k, v in local.items()),
                "viewer CT hashes",
            )
            plot = CT(
                inputs,
                dict(
                    url=pins["url"],
                    sha256={".zarray": pins["sha256"][".zarray"], **local},
                ),
            )
            raw = recorded(p, e, b, ref, plot)
            require(
                raw == (examples / "Explore-w058.html").read_bytes(),
                "viewer drift, use recorded dependency versions",
            )
            with args.html.open("xb") as f:
                f.write(raw)
    require(n == (65 if args.all else 1), "incomplete run")
    print(
        f"PASS   {n} regions   {n * 97 * 4096:,} measured values inside their directional bounds"
    )


if __name__ == "__main__":
    main()
