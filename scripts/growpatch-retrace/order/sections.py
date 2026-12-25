"""Regenerate matched, derived comparison plates at the three named examples.

No scan, mask, trace coordinates or fitted model are written to disk.
"""

import argparse
from pathlib import Path
import csv
import gzip
import numpy as np
from PIL import Image, ImageDraw
from study import plates as pl
from study import north
from study.sources import Cache, DIR, read, array, sha
from . import experiment as exp
from .transitions import REGION, EXT
from growpatch_retrace_order import flags

CASES = [
    (
        "blind_08",
        3,
        "A trace returns to the starting sheet",
        "675 wrong-sheet sites became connected correct. Another 28 disappeared.",
    ),
    (
        "blind_06",
        3,
        "Most of the error reduction came from stopping",
        "Only 2 wrong-sheet sites became connected correct. Another 1,131 disappeared.",
    ),
    (
        "blind_01",
        6,
        "The bound can introduce a wrong turn",
        "The ordinary trace had no wrong-sheet hits in this disk. The bound introduced 568.",
    ),
]
RG = "#9fdcc9"
ORD = "#f7b957"
BND = "#43e4d1"


def stored():
    with gzip.open(exp.ROOT / "evidence/scores.csv.gz", "rt") as f:
        return {
            (r["case"], int(r["corner"]), r["method"]): r
            for r in csv.DictReader(f)
            if r["radius"] == "64" and r["triangles"] == "0"
        }


def view(chart, point, orientation, origin, ids, mask, who, a, ref, prior):
    counts, code = north.grade(
        chart.xyz, point, orientation, origin, ids, who, mask, 64
    )
    if any(int(prior[k]) != v for k, v in counts.items()):
        raise ValueError("grading mismatch")
    z = (chart.xyz[EXT].astype(float) - point) @ orientation[2]
    z[~chart.valid[EXT]] = np.nan
    detail = pl.texture(a, dict(depth=z, spread=np.zeros_like(z)), ref)
    return counts, detail, pl.code_map(dict(area=REGION, code=code), k=6)


def draw(get, folder, name, corner, title, note, prior, locked):
    case = exp.population()[name]
    origin = np.array(case["origin_xyz"])
    scan = array(get, name, "ct", case["ct"], origin)
    digest, (point, orientation, run) = exp.attempt(scan, origin, name, corner)
    if locked != digest:
        raise ValueError("forecast mismatch")
    ids = array(get, name, "truth", read(DIR / "labels.json")[name]["truth"], origin)
    who, mask = north.same_material(ids, point - origin)
    ct, ordered = (run.charts[x] for x in ("ct", "order"))
    mark = flags(ct, ordered)[EXT] & REGION
    # Same XY choice in each pair. Choose a native half-slice at the median
    # flagged ordinary Z, regardless of either identity or success.
    plane = float(np.floor(np.median(ct.xyz[EXT][mark, 2])) + 0.5)
    if not 0.5 <= plane - origin[2] < 255:
        raise ValueError("plane")
    ref = dict(fr=orientation, base=point, origin=origin)
    images = {
        k: view(
            run.charts[k],
            point,
            orientation,
            origin,
            ids,
            mask,
            who,
            scan,
            ref,
            prior[name, corner, k],
        )
        for k in ("ct", "order")
    }
    scale = float(
        np.quantile(
            np.concatenate([abs(raw[valid]) for _, (raw, valid), _ in images.values()]),
            0.985,
        )
    )
    picture = Image.new("RGB", (1680, 1290), pl.PAPER)
    d = ImageDraw.Draw(picture)

    def note_at(x, y, s, size=21, color=pl.INK, bold=False, anchor="lm"):
        font = pl.font(size, bold)
        box = d.textbbox((x, y), s, font=font, anchor=anchor)
        if box[0] < 0 or box[2] >= picture.width or box[3] >= picture.height:
            raise ValueError((s, box))
        d.text((x, y), s, fill=color, font=font, anchor=anchor)

    d.rectangle((0, 0, 1680, 184), fill=pl.BG)
    note_at(
        48,
        39,
        "P.HERC. PARIS 4    /    "
        + name.upper()
        + "    /    START "
        + str(corner)
        + "    /    7.91 µm",
        20,
        RG,
        True,
    )
    note_at(47, 94, title, 40, "#ffffff", True)
    note_at(48, 149, note, 24, "#e4efec")
    note_at(50, 226, "64-voxel radius", 22, pl.INK, True)
    note_at(351, 226, "Surface texture", 22, pl.INK, True)
    note_at(777, 226, "Hand-ID comparison", 22, pl.INK, True)
    note_at(1206, 226, f"XY edges   /   Z {plane:.1f}", 22, pl.INK, True)
    receipt = dict(
        case=name,
        corner=corner,
        marked=int(mark.sum()),
        plane=plane,
        texture_clip=scale,
    )
    for i, (k, caption, shade) in enumerate(
        [("ct", "Ordinary", ORD), ("order", "Bounded", BND)]
    ):
        y = 262 + i * 459
        d.line((48, y - 9, 1632, y - 9), fill=pl.RULE, width=2)
        counts, detail, classified = images[k]
        patch = pl.show_detail(detail, scale).resize(
            (390, 390), Image.Resampling.BILINEAR
        )
        pic, num = pl.section(scan, run.charts[k].xyz, ref, shade, plane)
        receipt[k + "_segments"] = num
        d.rectangle((50, y + 24, 78, y + 52), fill=shade, outline=pl.INK)
        note_at(92, y + 38, caption, 28, pl.INK, True)
        for j, (field, label) in enumerate(
            [
                ("strict", "Connected"),
                ("other", "Other sheet"),
                ("unknown", "Unknown"),
                ("accepted", "Returned"),
            ]
        ):
            y0 = y + 111 + 53 * j
            note_at(50, y0, label, 21, pl.QUIET)
            note_at(309, y0, f"{counts[field]:,}", 24, pl.INK, True, "rm")
        note_at(50, y + 345, "3,096 scored sites", 19, pl.QUIET)
        picture.paste(patch, (349, y + 18))
        picture.paste(classified, (777, y + 18))
        picture.paste(pic.resize((426, 426), Image.Resampling.LANCZOS), (1206, y))
    for x, k, leg in [
        (50, 6, "Connected"),
        (290, 5, "Detached"),
        (494, 4, "Other sheet"),
        (744, 3, "Unknown"),
        (946, 1, "No answer"),
        (1184, 0, "Outside or excluded"),
    ]:
        d.rectangle((x, 1188, x + 21, 1209), fill=pl.PALETTE[k], outline=pl.QUIET)
        note_at(x + 31, 1199, leg, 19, pl.INK)
    note_at(
        50,
        1252,
        "Identical filters and section per pair. Color lines follow each mesh. Surface texture is high-pass CT.   /   EduceLab-Scrolls",
        21,
        pl.QUIET,
    )
    path = folder / f"{name}-{corner}.jpg"
    with path.open("xb") as f:
        picture.save(f, "JPEG", quality=89, optimize=True, subsampling=0)
    receipt.update(bytes=path.stat().st_size, sha256=sha(path.read_bytes()))
    return receipt


def main(get=None):
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("folder", type=Path)
    q.add_argument("--cache", type=Path, required=get is None)
    q.add_argument("--download", action="store_true")
    opt = q.parse_args()
    if get is None:
        get = Cache(opt.cache, opt.download)
    if opt.folder.resolve().is_relative_to(exp.ROOT.parents[1]):
        raise ValueError("write outside the repository")
    opt.folder.mkdir(parents=True, exist_ok=False)
    locks = exp.load_lock(exp.RECEIPT, exp.population())
    prior = stored()
    out = []
    for case, j, title, note in CASES:
        r = draw(get, opt.folder, case, j, title, note, prior, locks[case][j - 1])
        out.append(r)
        print(case, j, r["bytes"], r["ct_segments"], r["order_segments"], flush=True)
    exp.write(opt.folder / "sections.csv", out)


if __name__ == "__main__":
    main()
