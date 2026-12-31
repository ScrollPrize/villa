"""Render matched derived XY, surface and error maps for cross-scroll comparisons."""

import json
from PIL import Image, ImageDraw
import numpy as np
from study.plates import PAPER, INK, MINT, QUIET, RULE, label
from .plates import window, paths, fibers
from .measure import valid_reference
from .transfer import METHODS5

NAMES = ["Bicubic", "Local peak", "Full shift", "Fixed half", "Calibrated"]
COLORS = ["#ffab42", "#32bafa", "#bb9efa", "#ffe258", "#3ee4b7"]


def render(folder, spec, win, a, q, n, ct, out, field, t):
    center = (176, 272)
    base, box = window(field, q[center])
    box.update(chart_center=list(center), uv_origin=spec["origin"], grid=spec["scale"])
    valid = valid_reference(t, 32)
    blends = [fibers(ct, out[k].offset) for k in METHODS5]
    mag = max(1.0, float(np.quantile(np.abs(np.stack(blends)), 0.995)))
    box["fiber_scale"] = mag
    card = Image.new("RGB", (1464, 957), PAPER)
    d = ImageDraw.Draw(card)
    left, pitch, W = 24, 286, 272
    z = box["z"]
    first = spec["scroll"]
    name = "P.Herc. Paris 3" if first == 2 else "P.Herc. 332"
    label(
        d,
        left,
        15,
        "GROWPATCH   /   TRANSFER     •     SCROLL "
        + str(first)
        + "     /     "
        + name.upper()
        + "    •    "
        + win.mesh,
        16,
        MINT,
        True,
    )
    label(
        d, left, 45, "Following a sheet between 187 supplied positions", 31, INK, True
    )
    label(
        d,
        left,
        92,
        f"XY section   ·   z {z:,}     /     x {box['x']:,}…{box['x'] + 163:,}     /     y {box['y']:,}…{box['y'] + 89:,}     •     Color traces each proposal. White follows the mesh archive.",
        17,
        QUIET,
    )
    label(d, left, 340, "Surface texture", 18, INK, True)
    label(
        d,
        left + 190,
        341,
        "Same three samples along the normal and same contrast for every method.",
        17,
        QUIET,
    )
    label(
        d,
        left,
        560,
        "Distance from the archived surface along the original normal",
        18,
        INK,
        True,
    )
    lut = np.array(
        [
            [247, 246, 238],
            [214, 228, 217],
            [105, 185, 167],
            [33, 113, 120],
            [40, 60, 97],
            [99, 36, 80],
        ],
        dtype=np.uint8,
    )
    for i in range(6):
        xx = 784 + i * 98
        d.rectangle((xx, 559, xx + 18, 577), fill=tuple(int(k) for k in lut[i]))
        label(
            d, xx + 26, 558, ("≥5" if i == 5 else str(i) + "–" + str(i + 1)), 16, QUIET
        )
    for j, k in enumerate(METHODS5):
        x = left + j * pitch
        label(d, x, 132, NAMES[j], 21, INK, True)
        d.rectangle((x, 160, x + W - 1, 165), fill=COLORS[j])
        o = out[k]
        bg = base.resize((820, 450), Image.Resampling.NEAREST)
        paths(bg, box, t, "white", 10)
        paths(bg, box, o.xyz, COLORS[j], 6)
        card.paste(bg.resize((W, 149), Image.Resampling.LANCZOS), (x, 171))
        fieldimg = Image.fromarray(
            (127.5 + 127.5 * blends[j] / mag).clip(0, 255).astype("u1")
        )
        card.paste(fieldimg.resize((W, 170), Image.Resampling.LANCZOS), (x, 372))
        delta = np.abs(((o.xyz.astype(float) - t) * n).sum(-1))
        img = lut[np.nan_to_num(delta, nan=0.0).clip(0, 5).astype("u1")]
        img[~valid] = [186, 186, 185]
        card.paste(
            Image.fromarray(img).resize((W, 170), Image.Resampling.NEAREST), (x, 597)
        )
        score = delta[valid]
        label(d, x, 779, f"Mean    {score.mean():.3f} voxels", 18, INK, True)
        label(d, x, 810, f"Over 5    {100 * (score > 5).mean():.2f}%", 16, QUIET)
    d.line((left, 850, 1438, 850), fill=RULE, width=2)
    g = out["balance"].report["gain"]
    label(
        d,
        left,
        866,
        f"Each view spans 1,024 × 640 chart units. The gray disks around anchors are excluded. Measured positions per method   {int(valid.sum()):,}.",
        17,
        QUIET,
    )
    label(
        d,
        left,
        895,
        f"Calibrated multiplier   {g:.3f}. The archive is a reference estimate. Errors are in 7.91 µm voxels. Distant texture is reduced to display size.",
        17,
        QUIET,
    )
    label(
        d,
        left,
        925,
        "Derived CT sections and surface samples from EduceLab-Scrolls. No labels or text were used as input.",
        15,
        MINT,
        True,
    )
    with (folder / (win.mesh + ".jpg")).open("xb") as f:
        card.save(f, format="JPEG", quality=81, optimize=True, subsampling=0)
    with (folder / (win.mesh + ".view.json")).open("x") as f:
        json.dump(box, f, sort_keys=True, indent=2)
        f.write("\n")
