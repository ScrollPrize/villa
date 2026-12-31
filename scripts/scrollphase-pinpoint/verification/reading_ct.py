"""Optional upstream replay of the 36 frozen CT reader examples, including geometry.

The fast offline check is reading.py. This separate command supports a single
tile, all tiles, or a complete stack check without model inference. Input and
output directories belong outside this source tree. No uploading or telemetry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import replay
import numpy as np

from reading import COHORT, ORDER, check, verify
from reading_inputs import load, digest, check_logits, score
from reading_model import Reader, WEIGHTS
import reading_sample as render
from trial import Region, judge
from scrollphase_pinpoint._repair import fit
from scrollphase_pinpoint.model import hidden, interior


def forecasts(inputs, comparison, lock):
    """Run pinned geometry with each response supplied only after forecast checks."""
    case = lock["case"]
    key = ("dev/" if case.startswith("dev-") else "new/") + case
    ref = inputs.reference(key)
    check(digest(ref) == inputs.data["sites"][key]["sha256"], "geometry source " + key)
    x = hidden(ref)
    mask = interior(x.shape[:2])
    vol = inputs.m7(lock["scroll"])
    repair, plate, initial, _ = fit.offsets(x, mask, vol)
    if comparison == "local":
        path = inputs.path("guided/" + key + ".f32")
        check(path.stat().st_size == 72 * 72 * 12, "guided extent")
        guided = np.fromfile(path, "<f4").reshape(72, 72, 3)
    elif replay.is_published(key):
        guided = replay.published_guided(inputs, key)
    else:
        guided = comparison(x, vol)
    reg = Region(
        case,
        lock["cohort"],
        lock["scroll"],
        lock["winding"],
        x,
        repair,
        guided,
        plate,
        initial,
        vol.shape,
    )
    outputs = {"reference": ref}
    judge(reg, ref, locked=lock, store=outputs)
    return {m: outputs[m] for m in ORDER}, inputs.data["sites"][key]


def sample(inputs, source, lock, outputs, site):
    """Place each 72² surface in the same surrounding geometry before sampling CT."""
    case = lock["case"]
    s = lock["scroll"]
    first = s == "PHerc1447"
    maps = {}
    if first:
        r, c = divmod(int(case[-2:]) - 1, 4)
        u, v = site["row"] - 96 * r - 12, site["col"] - 96 * c - 12
        base = inputs.chart(site["chart"])[u : u + 288, v : v + 384]
        check(base.shape == (288, 384, 3), "published chart extent")
        sl = np.s_[r * 96 : r * 96 + 96, c * 96 : c * 96 + 96]
        update = np.s_[r * 96 + 12 : r * 96 + 84, c * 96 + 12 : c * 96 + 84]
    else:
        info = source["sites"][case]
        # A locally preserved input crop is sufficient if its digest matches.
        path = inputs.path("surround/" + case + ".f32")
        if path.is_file():
            check(path.stat().st_size == 100 * 100 * 12, "local surround extent")
            base = np.fromfile(path, "<f4").reshape(100, 100, 3)
        else:
            x, y = info["origin"]
            base = inputs.chart(site["chart"])[y : y + 100, x : x + 100]
        check(digest(base) == info["target"], "strip surrounding chart " + case)
        sl = np.s_[2:98, 2:98]
        update = np.s_[14:86, 14:86]
    check(np.array_equal(base[update], outputs["reference"]), "mismatched chart")
    for m, a in outputs.items():
        q = base.copy()
        q[update] = a
        maps[m] = q
    config = source["ct"][s]
    if first:
        lo, hi = render.bounds(maps, sl)
        pairs = {name: (q, fit.normal(q.astype("d"))) for name, q in maps.items()}
        allowed = config["sha256"]
    else:
        pairs = render.normals(maps)
        codes = np.array([list(map(int, k.split("/"))) for k in info["ct"]])
        lo, hi = codes.min(0), codes.max(0)
        allowed = {"0/" + entry: config["sha256"][entry] for entry in info["ct"]}

    def block(k):
        key = k if first else k[2:]
        meta = dict(url=config["url"] + key, sha256=allowed[k])
        raw = inputs.get(f"ct/{s}/{key}", meta, 128**3)
        return np.frombuffer(raw, dtype=np.uint8).reshape(128, 128, 128)

    data, origin, inside, _ = render.region(lo, hi, allowed, block)
    for name, (q, n) in pairs.items():
        stack, valid = render.sample(q, n, sl, data, origin, inside)
        check(valid[64:320, 64:320].all(), "invalid center")
        yield name, stack


def run(inputs, source, records, ledger, key, solver, net, output, resume=False):
    if resume and (output / (key + ".npz")).exists():
        check_logits(output, records, key)
        return "existing logits verified"
    lock = ledger[key]
    out, site = forecasts(inputs, solver, lock)
    expected = records[key]["readers"]
    check(
        all(digest(x) == expected[k]["geometry"] for k, x in out.items()),
        "geometry digest " + key,
    )
    raw = {}
    for m, stack in sample(inputs, source, lock, out, site):
        check(digest(stack) == expected[m]["stack"], "CT stack digest " + key + " " + m)
        if net is not None:
            pred, scale = render.infer(net, stack)
            check(
                scale == expected[m]["normalization"], "normalization " + key + " " + m
            )
            check(
                digest(pred) == expected[m]["logits"],
                "float32 predictions differ " + key + " " + m,
            )
            raw[m] = pred
    if net is None:
        return "six CT stacks verified"
    output.mkdir(exist_ok=True, parents=True)
    with (output / (key + ".npz")).open("xb") as f:
        np.savez(f, **raw)
    check_logits(output, records, key)
    return "six CT stacks and logits verified"


def locks():
    return {
        q["case"]: q
        for folder in ("dev", "new")
        for q in json.loads((replay.EVIDENCE / folder / "locked.json").read_bytes())
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path("pinpoint-inputs"))
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--upstream", action="store_true", help="run the pinned external comparator"
    )
    mode.add_argument(
        "--local-guided",
        action="store_true",
        help="use previously saved guided XYZ grids offline",
    )
    cli.add_argument(
        "--fetch", action="store_true", help="retrieve missing public data"
    )
    subset = cli.add_mutually_exclusive_group(required=True)
    subset.add_argument(
        "--case", choices=sorted(k for ids in COHORT.values() for k in ids)
    )
    subset.add_argument("--all", action="store_true")
    cli.add_argument(
        "--stacks-only", action="store_true", help="stop after verifying CT inputs"
    )
    cli.add_argument(
        "--model", type=Path, help="directory prepared with reading_model.py"
    )
    cli.add_argument("--out", type=Path, help="predictions output directory")
    cli.add_argument(
        "--resume", action="store_true", help="reuse only fully checked output files"
    )
    args = cli.parse_args()
    if args.local_guided and args.fetch:
        cli.error("local guided mode uses a complete offline cache")
    if args.stacks_only and (args.resume or args.model or args.out):
        cli.error("the stack check has no output files or model")
    if not args.stacks_only and (not args.model or not args.out):
        cli.error("supply --model and --out for inference")
    verify()
    ledger = locks()
    source = load("sources.json")
    check(source["reader"] == WEIGHTS, "wrong weights digest")
    records = load("readers.json")
    inputs = replay.Inputs(
        args.cache,
        args.fetch,
        json.loads((replay.SOURCES / "catalog.json").read_bytes()),
    )
    solver = "local" if args.local_guided else replay.comparator(inputs)
    net = (
        None
        if args.stacks_only
        else Reader(args.model / "vendor", args.model / "v3.pth")
    )
    keys = [args.case] if args.case else [k for ids in COHORT.values() for k in ids]
    started = time.monotonic()
    for i, key in enumerate(keys, 1):
        status = run(
            inputs, source, records, ledger, key, solver, net, args.out, args.resume
        )
        print(
            f"{i}/{len(keys)}  {key}  {status}  {time.monotonic() - started:.1f} s",
            flush=True,
        )
    if args.all and net is not None:
        score(inputs, args.out)


if __name__ == "__main__":
    main()
