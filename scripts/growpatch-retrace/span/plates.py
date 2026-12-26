"""Expose identical sections and CT filtering on three frozen reconstructions."""

import json
from PIL import Image, ImageDraw, ImageColor
import numpy as np
from scipy import ndimage as nd

from study.plates import PAPER, INK, MINT, STOCK, QUIET, RULE, BG, PALETTE, label, cut
from .measure import valid_reference
from .proposal import METHODS

WIDTH = 410
COLOR = ["#feac4f", "#56b6ff", "#58f2c5"]
NAMES = ["Bicubic", "Local peak", "CT transport"]


def fibers(grid, z):
    """Evaluate the stored linear depth profiles at three displaced positions."""
    yy, xx = np.indices(z.shape)
    x = z + 24
    if x.min() < 1 or x.max() >= 47:
        raise ValueError("sample outside ray stack")
    i = np.floor(x).astype(int)
    f = x - i
    avg = (
        sum(
            (1 - f) * grid[yy, xx, i + t] + f * grid[yy, xx, i + t + 1]
            for t in [-1, 0, 1]
        )
        / 3
    )
    return avg - nd.gaussian_filter(avg, 3)


def window(field, center):
    """No additional CT access. Dark margin indicates unavailable data."""
    x, y, z = np.floor(center + 0.5).astype(int)
    left = x - 82
    top = y - 45
    u, v = np.meshgrid(np.arange(left, left + 164), np.arange(top, top + 90))
    image = np.zeros(u.shape, float)
    filled = np.zeros(u.shape, bool)
    for a in range(v.min() // 128, v.max() // 128 + 1):
        for b in range(u.min() // 128, u.max() // 128 + 1):
            tile = field.data.get((z // 128, a, b))
            if tile is None:
                continue
            chosen = (u // 128 == b) & (v // 128 == a)
            image[chosen] = tile[z % 128, v[chosen] % 128, u[chosen] % 128]
            filled[chosen] = True
    # Normalize the lowpass in the presence of missing tiles.
    low = nd.gaussian_filter(image, 4) / nd.gaussian_filter(
        filled.astype(float), 4
    ).clip(1e-6)
    diag = image - low
    mag = max(1, float(np.quantile(abs(diag[filled]), 0.994)))
    panel = np.tile(
        (121 + diag * 121 / mag).clip(0, 255).astype("u1")[..., None], (1, 1, 3)
    )
    panel[~filled] = ImageColor.getrgb(BG)
    return Image.fromarray(panel), dict(
        x=int(left),
        y=int(top),
        z=int(z),
        width=164,
        height=90,
        voxels=int(filled.sum()),
        section_clip=mag,
    )


def paths(pic, box, surf, clr, thick):
    # A reversed column order makes the split coincide with the area calculation.
    d = ImageDraw.Draw(pic)
    for line in cut(surf[:, ::-1], box["z"]):
        p = line - [box["x"] - 0.5, box["y"] - 0.5]
        d.line((p * 5).ravel().tolist(), fill=clr, width=thick)


def render(folder, win, anchors, q, n, ct, out, field, views):
    t, maps, ref_id, where = views
    valid = valid_reference(t, 32)
    target = valid & (ref_id > 0)
    h, w = q.shape[:2]
    center = (h // 2, w // 2)
    background, section = window(field, q[center])
    section["chart_rc"] = list(center)
    section["mesh"] = win.mesh
    section["uv_start"] = win.start
    section["uv_span"] = win.span
    all_fibers = [fibers(ct, out[k].offset) for k in METHODS]
    lim = max(1, float(np.quantile(np.abs(np.stack(all_fibers)), 0.995)))
    section["fiber_clip"] = lim
    # All panels of a window use the same scales and endpoints.
    x0 = 28
    pitch = 430
    whole_width = 1326
    height = int(round(WIDTH * h / w))
    chart_top = 490
    chart_bottom = chart_top + height
    id_top = chart_bottom + 61
    bbox = np.argwhere(target)
    lo, hi = bbox.min(0), bbox.max(0) + 1
    section["id_rc_half_open"] = [lo.tolist(), hi.tolist()]
    ih, iw = hi - lo
    factor = min(208 / ih, WIDTH / iw)
    shape = round(iw * factor), round(ih * factor)
    id_bottom = id_top + shape[1]
    card = Image.new("RGB", (whole_width, id_bottom + 165), PAPER)
    d = ImageDraw.Draw(card)
    label(
        d,
        x0,
        18,
        "GROWPATCH    /    SPARSE SURVEY     •     PARIS 4     /     "
        + win.name.upper(),
        16,
        MINT,
        True,
    )
    label(
        d,
        x0,
        47,
        f"{anchors.shape[0] * anchors.shape[1]:,} fixed points   ·   {(w - 1) * (h - 1):,} reconstructed quads",
        31,
        INK,
        True,
    )
    label(
        d,
        x0,
        94,
        f"{win.mesh}     /     XY at z {section['z']:,}    •    x {section['x']:,}…{section['x'] + 163:,}    y {section['y']:,}…{section['y'] + 89:,}    •    white shows the archived surface",
        17,
        QUIET,
    )
    label(d, x0, 410, "Surface texture", 19, INK, True)
    label(
        d,
        x0,
        440,
        "All positions, same contrast. Each value averages three CT samples along the normal, then removes the local mean.",
        17,
        QUIET,
    )
    label(
        d,
        x0,
        chart_bottom + 20,
        "Hand-labeled sites   /   all intersecting targets",
        18,
        INK,
        True,
    )
    cols = np.array([ImageColor.getrgb(c) for c in PALETTE], "u1")
    for j, k in enumerate(METHODS):
        x = x0 + pitch * j
        geom = out[k].xyz
        e = abs(((geom.astype(float) - t) * n).sum(-1)[valid])
        label(d, x, 138, NAMES[j], 22, INK, True)
        panel = background.resize((820, 450), Image.Resampling.NEAREST)
        paths(panel, section, t, "white", 8)
        paths(panel, section, geom, COLOR[j], 4)
        card.paste(panel.resize((WIDTH, 225), Image.Resampling.LANCZOS), (x, 177))
        d.rectangle((x, 168, x + WIDTH - 1, 172), fill=COLOR[j])
        label(d, x, 466, f"Mean normal error   {e.mean():.3f} voxels", 16, QUIET, True)
        f = Image.fromarray(
            (127.5 + 127.5 * all_fibers[j] / lim).clip(0, 255).astype("u1")
        )
        card.paste(f.resize((WIDTH, height), Image.Resampling.LANCZOS), (x, chart_top))
        codes = maps[k][tuple(map(slice, lo, hi))]
        small = Image.fromarray(cols[codes]).resize(shape, Image.Resampling.NEAREST)
        card.paste(small, (x + (WIDTH - shape[0]) // 2, id_top))
        d.rectangle((x - 1, id_top - 1, x + WIDTH, id_bottom + 1), outline=RULE)
        right = int((codes == 6).sum())
        other = int((codes == 4).sum())
        label(
            d,
            x,
            id_bottom + 13,
            f"{right:,} / {int(target.sum()):,} match   ·   {other:,} other",
            17,
            INK,
            True,
        )
    for x, k, s in [
        (28, 6, "Same ID"),
        (170, 4, "Other ID"),
        (315, 3, "Unassigned"),
        (492, 1, "Outside"),
    ]:
        d.rectangle((x, id_bottom + 57, x + 17, id_bottom + 74), fill=PALETTE[k])
        label(d, x + 24, id_bottom + 55, s, 17, QUIET)
    label(
        d,
        658,
        id_bottom + 55,
        "Blank excludes missing targets and the anchor neighborhoods.",
        17,
        QUIET,
    )
    label(
        d,
        28,
        id_bottom + 100,
        "Rows are chart coordinates. The section uses CT minus a local mean. All error figures omit the supplied neighborhoods.",
        16,
        QUIET,
    )
    label(
        d,
        28,
        id_bottom + 126,
        "Reference mesh and CT from EduceLab-Scrolls. Identity colors at display resolution can hide isolated sites. See identity.csv.",
        16,
        QUIET,
    )
    name = "span-" + win.name
    with (folder / (name + ".jpg")).open("xb") as dst:
        card.save(dst, format="JPEG", quality=85, subsampling=0, optimize=True)
    with (folder / (name + ".json")).open("x") as dst:
        json.dump(section, dst, indent=2, sort_keys=True)
        dst.write("\n")
