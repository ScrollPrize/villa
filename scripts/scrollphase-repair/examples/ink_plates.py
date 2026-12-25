"""Generate the per-gap matched CT and Reader V3 contact sheets, offline."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from ink_replay import fields, registered
from ink_score import PRIMARY, checked_records, gap, labels, logits, sha, write_once
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.special import expit

METHODS = ("villa", "guided", "transport", "published")
TITLE = ("VC3D inpaint", "M7 repair", "Scrollphase Repair", "Intact reference")
INK = "#132e3b"
DIM = "#405d65"
TEAL = "#036660"
GRAY = "#dbe1df"
PAPER = "#f7f8f5"


def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


def array(a, v=None):
    g = np.clip(np.rint(a), 0, 255).astype("u1")
    b = np.stack([g, g, g], axis=-1)
    if v is not None:
        b[~v] = [192, 210, 220]
    return Image.fromarray(b)


def ct(a, v=None):
    return array((a.astype(float) - 26) * (255 / 149), v)


def crossing(xyz, origin):
    """Intersect the two triangles of each mesh cell with a horizontal plane."""
    a = xyz.astype(float) - np.asarray(origin)
    tl, tr, bl, br = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    for h in [(tl, tr, br), (tl, br, bl)]:
        tri = np.stack(h, -2).reshape(-1, 3, 3)
        both = (tri[:, :, 2].min(1) <= 0) & (tri[:, :, 2].max(1) > 0)
        for t in tri[both]:
            line = []
            for p, q in zip(t, np.roll(t, -1, axis=0)):
                if (p[2] <= 0) != (q[2] <= 0):
                    fraction = p[2] / (p[2] - q[2])
                    line.append(tuple(p[:2] + (q[:2] - p[:2]) * fraction))
            if len(line) == 2:
                yield line


def overlay(image, q, ref, xyz):
    im = image.copy()
    d = ImageDraw.Draw(im)
    for mesh, color, width in ((ref, "#fee189", 3), (q, "#07cfda", 2)):
        for seg in crossing(mesh, xyz):
            d.line(seg, fill=color, width=width)
    return im


def tables(fits):
    with (fits / "per-region.csv").open() as f:
        return {
            (r["case"], int(r["id"]), r["method"]): int(r["within3"])
            for r in csv.DictReader(f)
        }


def run(a):
    checked_records(a.layers, PRIMARY)
    _, locks = registered()
    geometry = tables(a.fits)
    for case in ["w058", "w060"]:
        ink, valid = labels(a.labels, case)
        charts = fields(a.inputs, a.fits, case, PRIMARY)
        scores = {
            k: expit(gaussian_filter(logits(a.layers, case, k), 4)) for k in METHODS
        }
        for i in range(12):
            tag = f"{case}-{i:02d}"
            if a.only and a.only != tag:
                continue
            origin = a.sections / (tag + ".json")
            manifest = json.loads(origin.read_bytes())
            if (
                manifest["key"] != tag
                or sha(origin.with_suffix(".npz")) != manifest["hash"]
            ):
                raise ValueError("changed section")
            if any(
                manifest["inputs"][k] != locks[tag]["models"][k]["mesh"]
                for k in METHODS
            ):
                raise ValueError("geometry")
            with np.load(origin.with_suffix(".npz"), allow_pickle=False) as z:
                maps = dict(z)
            loc = gap(i)
            r, c = divmod(i, 4)
            sl = np.s_[r * 96 + 16 : r * 96 + 80, c * 96 + 16 : c * 96 + 80]
            planes = manifest["cuts"]
            rawxy = ct(
                maps["xy1"], np.unpackbits(maps["seen1"]).reshape(384, 384).astype(bool)
            )
            xyz = planes[1]["origin"]
            width, height = 1450, 1095
            page = Image.new("RGB", (width, height), PAPER)
            d = ImageDraw.Draw(page)
            d.text(
                (27, 17),
                "Repair across a missing surface",
                font=font(32, True),
                fill=INK,
            )
            d.text(
                (width - 30, 22),
                f"PHerc. 1447    /    {case}    /    Gap {i + 1:02d}",
                font=font(24, True),
                fill=TEAL,
                anchor="ra",
            )
            d.text(
                (30, 67),
                f"256 × 256 render pixels     •     2.21 mm across     •     4,096 hidden vertices     •     {int(valid[loc].sum()):,} annotated pixels",
                font=font(18),
                fill=DIM,
            )
            d.line((30, 104, width - 30, 104), fill=GRAY, width=2)
            lefts = [30 + j * 282 for j in range(5)]
            for j, k in enumerate(METHODS):
                left = lefts[j]
                n = (
                    4096
                    if k == "published"
                    else geometry[case, i + 1, "repair" if k == "transport" else k]
                )
                d.text(
                    (left, 120),
                    TITLE[j],
                    font=font(20, True),
                    fill=TEAL if k == "transport" else INK,
                )
                d.text(
                    (left, 151),
                    f"{n:,} within 3 voxels"
                    if k != "published"
                    else "Reference surface",
                    font=font(17),
                    fill=DIM,
                )
                roi = np.s_[64:320, 64:320]
                tissue = maps[k][roi]
                if not np.unpackbits(maps[k + "_valid"]).reshape(384, 384)[roi].all():
                    raise ValueError("missing tissue")
                page.paste(ct(tissue), (left, 181))
                page.paste(array(255 * (1 - scores[k][loc])), (left, 477))
                xy = overlay(rawxy, charts[k][sl], charts["published"][sl], xyz)
                page.paste(xy.resize((256, 256), Image.Resampling.LANCZOS), (left, 771))
            left = lefts[4]
            d.text((left, 120), "How to read", font=font(20, True), fill=INK)
            d.text((left, 151), "Same area in each column", font=font(17), fill=DIM)
            d.text((left, 197), "01    Surface CT", font=font(19, True), fill=TEAL)
            d.multiline_text(
                (left, 239),
                "Plane +0.5 voxel along\nthe mesh normal. Brighter\npixels have higher CT\nvalues. The display range\nis 26 to 175 in every tile.",
                font=font(16),
                fill=DIM,
                spacing=8,
            )
            d.line((left, 410, left + 116, 410), fill=INK, width=5)
            d.text((left + 131, 398), "1 mm", font=font(17, True), fill=INK)
            d.text(
                (lefts[0], 447),
                "02    Reader V3 score     /     black is high, white is low",
                font=font(17, True),
                fill=TEAL,
            )
            d.text((left, 447), "Reference ink labels", font=font(17, True), fill=INK)
            page.paste(array(np.where(ink[loc], 20.0, 250.0), valid[loc]), (left, 477))
            d.text(
                (lefts[0], 741),
                f"03    Shared CT section     /     Z = {xyz[2]:,}     /     cyan shows each mesh, gold shows the intact surface",
                font=font(17, True),
                fill=TEAL,
            )
            d.text((left, 741), "Unmarked CT", font=font(17, True), fill=INK)
            page.paste(rawxy.resize((256, 256), Image.Resampling.LANCZOS), (left, 771))
            d.text(
                (30, 1049),
                "Blue-gray indicates missing CT coverage or labels. The 1 mm bar applies to the two upper rows. All images use one fixed display range per row.",
                font=font(16),
                fill=DIM,
            )
            blob = io.BytesIO()
            page.save(blob, format="PNG", optimize=True)
            write_once(a.output / f"{case}-{i + 1:02d}.png", blob.getvalue())
            print(tag, len(blob.getvalue()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["inputs", "fits", "layers", "sections", "labels", "output"]:
        p.add_argument(name, type=Path)
    p.add_argument("--only", choices=sorted(registered()[1]))
    run(p.parse_args())
