"""Plot aggregate, grade-checked comparisons. No scan pixels are used."""

from pathlib import Path
import argparse
import os
import csv
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DATA = HERE / "evidence"
PAPER = "#f4f5ef"
INK = "#0c2d31"
SUB = "#3a5759"
GR = "#d3ded8"
GRAY = "#688588"
TEAL = "#00685f"
LIGHT = "#9cdbca"
RUST = "#b34224"


def rows(name):
    folder = HERE / "focus" if name == "flags" else DATA
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def plot(out):
    vals = {
        r["method"]: r
        for r in rows("totals")
        if r["population"] == "all" and r["radius"] == "64" and r["triangles"] == "0"
    }
    marked = {r["rule"]: r for r in rows("flags") if r["population"] == "all"}
    cubes = rows("cubes")
    diff = sorted(
        [(-int(r["order_delta_other"]), r["case"]) for r in cubes], reverse=True
    )
    changes = [q for q, _ in diff]
    base = int(vals["ct"]["other"])
    better = int(vals["order"]["other"])
    n = int(marked["order"]["reviewed"])
    if not (
        len(cubes) == 58
        and sum(changes) == base - better
        and len(marked) == 3
        and all(int(t["reviewed"]) == n for t in marked.values())
    ):
        raise ValueError("run the offline counts first")
    im = Image.new("RGB", (1700, 1240), PAPER)
    g = ImageDraw.Draw(im)
    font = Path(os.environ.get("RETRACE_FONTS", "/usr/share/fonts/truetype/dejavu"))

    def label(x, y, value, size=24, color=INK, bold=False, anchor="lm"):
        filename = "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
        f = ImageFont.truetype(str(font / filename), size)
        bounds = g.textbbox((x, y), value, anchor=anchor, font=f)
        if (
            bounds[0] < 0
            or bounds[2] >= im.width
            or bounds[1] < 0
            or bounds[3] >= im.height
        ):
            raise ValueError(f"out of frame {value}")
        g.text((x, y), value, font=f, anchor=anchor, fill=color)

    g.rectangle((0, 0, 1700, 204), fill=INK)
    label(
        64,
        46,
        "GROWPATCH RETRACE     /     P.HERC. PARIS 4     /     HAND-LABELED SHEETS",
        22,
        LIGHT,
        True,
    )
    label(
        62,
        106,
        f"{100 * (base - better) / base:.1f}% fewer hits on a different sheet",
        49,
        "white",
        True,
    )
    label(
        64,
        163,
        "Eight off-center starts per CT cube. Two starts lacked a seed. The 462 scored traces overlap.",
        27,
        "#e2eeeb",
    )
    g.line((846, 246, 846, 589), fill=GR, width=2)

    def panel(x, title, sub, series, maximum):
        label(x, 266, title, 29, INK, True)
        label(x, 311, sub, 21, SUB)
        for i, (method, v, c) in enumerate(series):
            y = 382 + 71 * i
            label(
                x, y, method, 23, INK, method == "Bounded" or method == "Disagreement"
            )
            g.rectangle((x + 220, y - 15, x + 580, y + 15), fill="#e0e7e0")
            g.rectangle(
                (x + 220, y - 15, x + 220 + round(v / maximum * 360), y + 15), fill=c
            )
            label(x + 714, y, f"{v:,}", 26, INK, True, "rm")

    panel(
        64,
        "Wrong-sheet hits after growth",
        "Lower is better   /   same point and frame",
        [
            (name, int(vals[k]["other"]), col)
            for name, k, col in [
                ("Ordinary", "ct", GRAY),
                ("Bounded", "order", TEAL),
                ("Band only", "band", GRAY),
            ]
        ],
        40000,
    )
    panel(
        906,
        "Wrong-sheet hits found for review",
        f"Higher is better   /   {n:,} sites per rule",
        [
            (name, int(marked[k]["other"]), col)
            for name, k, col in [
                ("Disagreement", "order", TEAL),
                ("Low quality", "quality", GRAY),
                ("Outer edge", "outer", GRAY),
            ]
        ],
        16000,
    )
    label(
        64,
        587,
        f"Connected correct sites   {int(vals['ct']['strict']):,} → {int(vals['order']['strict']):,}",
        22,
        SUB,
    )
    label(
        906,
        587,
        f"Flagging {100 * float(marked['order']['fraction_reviewed']):.2f}% found {100 * float(marked['order']['captured_other']):.2f}% of wrong-sheet hits.",
        22,
        SUB,
    )
    g.line((64, 629, 1636, 629), fill="#bccfc7", width=2)
    label(64, 682, "Each bar is one cube", 30, INK, True)
    pos = sum(q > 0 for q in changes)
    neg = sum(q < 0 for q in changes)
    label(
        1636,
        682,
        f"{pos} improved   /   {len(changes) - pos - neg} unchanged   /   {neg} worsened",
        25,
        INK,
        True,
        "rm",
    )
    label(
        64,
        729,
        "Reduction in hits on other named sheets, ordinary minus bounded. Sorted by change across all eight attempts.",
        22,
        SUB,
    )
    left = 167
    spacing = 25
    mid = 930
    h = 0.115
    for v in [1000, 500, 0, -500]:
        y = mid - h * v
        g.line((left - 8, y, 1626, y), fill="#afc4bb" if v == 0 else GR, width=2)
        label(138, y, f"{v:+,}" if v else "0", 20, SUB, False, "rm")
    for j, val in enumerate(changes):
        x = left + j * spacing
        if val == 0:
            g.line((x, mid, x + 16, mid), fill="#708885", width=3)
        else:
            extent = max(2, round(abs(val) * h))
            y = mid - extent if val > 0 else mid + extent
            g.rectangle(
                (x, min(mid, y), x + 16, max(mid, y)), fill=TEAL if val > 0 else RUST
            )
    label(
        64,
        1048,
        f"Largest reduction    {diff[0][1]}   /   {changes[0]:,} fewer",
        23,
        TEAL,
        True,
    )
    label(
        1636,
        1048,
        f"Largest increase    {diff[-1][1]}   /   {-changes[-1]:,} more",
        23,
        RUST,
        True,
        "rm",
    )
    g.line((64, 1094, 1636, 1094), fill="#bccfc7", width=2)
    label(
        64,
        1138,
        "The change in connected coverage is uncertain. The simpler band had fewer errors than the full bound.",
        23,
        INK,
        True,
    )
    label(
        64,
        1190,
        "Existing volumes and new starts   /   64-voxel radius   /   Review flags identify disagreements, including correct sites.   /   EduceLab-Scrolls",
        20,
        SUB,
    )
    with out.open("xb") as f:
        im.save(f, format="PNG", optimize=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    plot(p.parse_args().output)
