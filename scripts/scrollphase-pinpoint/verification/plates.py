"""Create three audit plates from measured CT and stored geometry. No generated textures."""

from __future__ import annotations
from pathlib import Path
import argparse
import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from replay import EVIDENCE, SOURCES, Inputs, require, digest
from support import CT, restore, doc
from scrollphase_pinpoint.page import texture, cut
from scrollphase_pinpoint.model import hidden

PAPER = "#f7f8f5"
DARK = "#0c3034"
MUTED = "#435f61"
WATER = "#006a62"
RUST = "#9a3e18"


def font(size, bold=False):
    try:
        return ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
    except OSError:
        return ImageFont.load_default(size=size)


def color(a):
    return Image.fromarray(
        np.clip((a.astype(float) - 30) * 1.42, 0, 255).astype("u1")
    ).convert("RGB")


def choices():
    available = doc(EVIDENCE / "support/counts.json")
    with (EVIDENCE / "summary/regions.csv").open() as f:
        rank = sorted(
            (int(a["pin_minus_repair"]), a["case"])
            for a in csv.DictReader(f)
            if a["cohort"] == "fresh"
        )
    seen = [t for t in rank if t[1] in available]
    require(len(rank) == 127 and len(seen) == 46, "roster")
    return [
        ("gain", "Largest gain", rank[-1]),
        ("middle", "Lower median of the 46 with CT", seen[22]),
        ("loss", "Largest loss", rank[0]),
    ]


def build(inputs, ct, locks, which, dest):
    name, title, (delta, key) = which
    site = "new/" + key
    p, ref = restore(inputs, site, locks[key])
    index = {}
    with (EVIDENCE / "new/counts.csv").open() as f:
        for r in csv.DictReader(f):
            if r["case"] == key:
                index[r["method"]] = r
    step = float(index["pin"]["voxels"])
    pin = p.apply(step)
    methods = [
        ("input", "Open gap", hidden(ref)),
        ("repair", "Repair 1.0", p.repair),
        ("auto", "Automatic", p.base),
        ("pin", "Simulated pin", pin),
        ("target", "Published chart", ref),
    ]
    paper = Image.new("RGB", (1640, 1096), PAPER)
    g = ImageDraw.Draw(paper)

    def t(x, y, v, size=19, shade=DARK, bold=False):
        g.text((x, y), v, font=font(size, bold), fill=shade)

    g.rectangle((0, 0, 1640, 122), fill=DARK)
    t(
        38,
        19,
        "SCROLLPHASE   /   PINPOINT                                     PHERC. 1447     ·     "
        + key.upper(),
        18,
        "#79dfcb",
        True,
    )
    t(
        38,
        53,
        title + "    /    " + f"{delta:+,} knots within tolerance",
        34,
        "#ffffff",
        True,
    )
    c = p.base[p.pin].astype("d")
    z = int(np.rint(c[2]))
    low = np.floor(c[:2] - 72).astype(int)
    slab, valid = ct.read(
        np.array([z, *low[::-1]]), np.array([z + 1, *(low + 144)[::-1]])
    )
    xy = color(slab[0])
    if valid is not None:
        data = np.asarray(xy).copy()
        data[valid[0] == 0] = [41, 68, 86]
        xy = Image.fromarray(data)
    t(38, 144, "Same axial section through the selected knot", 22, DARK, True)
    t(
        955,
        146,
        f"Z {z}    ·    XY origin {low[0]}, {low[1]}    ·    144 × 144 voxels",
        18,
        MUTED,
    )
    for i, (m, label, q) in enumerate(methods):
        x = 38 + 315 * i
        if m in index:
            require(
                digest(q[p.mask]) == index[m]["output"],
                "geometry mismatch " + key + " " + m,
            )
        t(x, 187, label, 21, WATER if m == "pin" else DARK, True)
        view = xy.resize((297, 297), Image.Resampling.NEAREST)
        d = ImageDraw.Draw(view)
        for line in cut(q, z, low):
            d.line(
                [(v + 0.5) * 297 / 144 for v in line],
                fill="#52fce2" if m == "pin" else "#ffc063",
                width=2,
            )
        paper.paste(view, (x, 227))
        if m == "input":
            src = color(texture(ref, ct))
            # The gap covers the interior and every cell touching an absent knot.
            ImageDraw.Draw(src).rectangle([12, 12, 271, 271], fill="#233a40")
        else:
            src = color(texture(q, ct))
        paper.paste(src.resize((297, 297), Image.Resampling.BILINEAR), (x, 578))
        if m in index:
            r = index[m]
            t(x, 896, f"{int(r['within3']):,} within 3", 23, WATER, True)
            t(x, 934, f"{int(r['over10']):,} beyond 10", 19, RUST)
        elif m == "input":
            t(x, 897, "4,096 knots hidden", 20, MUTED)
        else:
            t(x, 897, "Scoring reference", 20, MUTED)
    t(38, 538, "CT sampled on each mesh", 21, DARK, True)
    t(
        793,
        540,
        "Fixed contrast throughout. Blue-gray marks unavailable or masked areas.",
        18,
        MUTED,
    )
    g.line((38, 982, 1596, 982), fill="#bbc9c5", width=2)
    t(
        38,
        998,
        f"One simulated depth {step:+.2f} voxels at local knot {p.pin}. Counts use distance along the published normal. All other inputs are fixed.",
        19,
        DARK,
    )
    t(
        38,
        1035,
        "CT and derived surfaces courtesy of Vesuvius Challenge, EduceLab and Youssef Nader et al.   ·   CC BY-NC 4.0",
        17,
        MUTED,
    )
    paper.save(dest / (name + ".png"))
    print(key, delta, step, flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("destination", type=Path)
    a.add_argument("--cache", type=Path, default=Path("pinpoint-inputs"))
    a.add_argument("--fetch", action="store_true")
    a.add_argument("--middle-only", action="store_true")
    flags = a.parse_args()
    flags.destination.mkdir(parents=True, exist_ok=False)
    ip = Inputs(flags.cache, flags.fetch, doc(SOURCES / "catalog.json"))
    locks = {x["case"]: x for x in doc(EVIDENCE / "new/locked.json")}
    pins = doc(EVIDENCE / "support/ct.json")
    all_keys = set()
    for choice in choices():
        if flags.middle_only and choice[0] != "middle":
            continue
        case = choice[2][1]
        keys = doc(EVIDENCE / "support/counts.json")[case]["ct"]
        sel = {k: pins["sha256"][k] for k in keys + [".zarray"]}
        if choice[0] == "middle":
            sel.update(doc(EVIDENCE.parent / "examples/ct-blocks.json"))
        ct = CT(ip, dict(url=pins["url"], sha256=sel))
        build(ip, ct, locks, choice, flags.destination)
        all_keys.update(ct.reads)
    print("CT source blocks", len(all_keys))


if __name__ == "__main__":
    main()
