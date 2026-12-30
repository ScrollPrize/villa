"""Recreate the same-CT w058 trace comparison from hash-pinned public data.

No network unless --fetch is explicit. The cache holds about 38 MB of original
data for the local user. Do not distribute it as part of this demonstration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from scrollphase_pinpoint._repair import fit
from scrollphase_pinpoint._repair.volume import Volume, digest
from scrollphase_pinpoint.scan import load_any, nearby, voids


ISSUE = "https://github.com/ScrollPrize/villa/issues/3076"
POINT = np.array([4656.0, 3713.0, 13626.0])
SIZE = 144
CLIP = POINT[:2].astype(int) - SIZE // 2
CUTOFF = 70
LEVELS = (65, 70, 75, 80, 90)
AWS = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/"
SOURCES = {
    "coarse": AWS
    + "segments/20260928183143-w058/mesh/20260928183143-on-20250521151220-8.64um.tifxyz/",
    "refined": "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/7e4d918712a8d8642a6fdeee45b80217c1e98317/w058/tifxyz/",
    "ct": AWS + "volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/",
}
SHA256 = {
    "coarse/meta.json": "7354b092ed7add4459b95f64c1c79123226a5599fcf4fbeb73b0348b078f2a2a",
    "coarse/x.tif": "7dd6ffcf44553294a85a80db319b22dfdd53d1dcaf8f2eba3501c999ef4f5c3c",
    "coarse/y.tif": "063128a1e298009a7223677ce309fb5c5350baf2264e350a88aad653c1686358",
    "coarse/z.tif": "be23d7c00a23cd47ca1b88a91b4283e34e875a75c31c0cd963a38b665470dc1d",
    "refined/meta.json": "716dbcb2fd1290a009c402ef68a79dd1680f8843db20a1f425cff205be4dcb42",
    "refined/x.tif": "a1e898eb244421841fd9488d99eb184648935d4f2cf8cd77d55213141ef8afda",
    "refined/y.tif": "78ab2493045ff28009251a20c973024e07b8e46cc82992e1bf89f2dd4f25b225",
    "refined/z.tif": "ee0d5f4b834e7b67ad1cb471113a47dd8ce85c1ea2a251d3ec23ce5185033766",
    "ct/.zarray": "55afda2ebb68ddb376a33f87d8d624683162e9cef3bc7d36fc5fb92eb1b9fb60",
    "ct/106/28/35": "02a095a28ca4ab237fb7b45a1513a4b3b59c1919617eb949d315d28362322d25",
    "ct/106/28/36": "06c33f4325bd03bb5c64054c1c1c52743162e965d172cf0c9c56d2f87921255d",
    "ct/106/29/35": "7755cc42c147e4877f9755a680e9cfb68c85ff11a8717ff50b0e2fb3de96ffef",
    "ct/106/29/36": "5ac0cf21fe85eeab2dff3c788097742f155e8813449004c6c7d6236f5fc809fb",
}


def acquire(folder, fetch):
    for key, code in SHA256.items():
        name, suffix = key.split("/", 1)
        path = folder / key
        if not path.resolve().is_relative_to(folder.resolve()) or path.is_symlink():
            raise ValueError("input outside cache")
        if not path.exists() and fetch:
            for attempt in range(3):
                try:
                    with urlopen(SOURCES[name] + suffix, timeout=60) as response:
                        if not response.geturl().startswith("https://"):
                            raise ValueError("unexpected redirect")
                        data = response.read(12 * 1024**2 + 1)
                    break
                except (URLError, TimeoutError):
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
            if hashlib.sha256(data).hexdigest() != code:
                raise ValueError("download failed checksum for " + key)
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                f.write(data)
        if (
            not path.is_file()
            or path.stat().st_size > 12 * 1024**2
            or hashlib.sha256(path.read_bytes()).hexdigest() != code
        ):
            raise ValueError("input missing or changed in cache: " + key)


def segments(patch, z):
    """Tessellate each valid cell along its upper-left to lower-right diagonal."""
    a, b, c, d = patch[:-1, :-1], patch[:-1, 1:], patch[1:, 1:], patch[1:, :-1]
    tri = np.stack(
        [np.stack([a, b, c], axis=-2), np.stack([a, c, d], axis=-2)], axis=-3
    )
    tri = tri.reshape(-1, 3, 3).astype("d")
    tri = tri[(tri >= 0).all(axis=(1, 2))]
    next_vertex = np.roll(tri, -1, axis=1)
    cross = (tri[:, :, 2] <= z) != (next_vertex[:, :, 2] <= z)
    if (cross.sum(1) % 2).any():
        raise ValueError("triangle intersection has unpaired endpoints")
    p, q = tri[cross], next_vertex[cross]
    weight = (z - p[:, 2]) / (q[:, 2] - p[:, 2])
    return (p[:, :2] + (q[:, :2] - p[:, :2]) * weight[:, None]).reshape(-1, 2, 2)


def ray(volume, start, normal):
    # Four extra voxels of context on both sides for smoothing.
    grid = np.arange(-98, 70.01, 0.25)
    raw = volume.planes(start[None, None, :], normal[None, None, :], grid)[0, 0]
    smooth = gaussian_filter1d(raw, 4, mode="nearest")
    keep = slice(16, -16)
    g, s = grid[keep], smooth[keep]
    crossings = {}
    for t in LEVELS:
        minus = g[(g < 0) & (s >= t)]
        plus = g[(g > 0) & (s >= t)]
        crossings[str(t)] = [
            float(minus[-1]) if minus.size else None,
            float(plus[0]) if plus.size else None,
        ]
    report = dict(
        start_xyz=start.tolist(),
        direction_xyz=normal.round(9).tolist(),
        raw_center=round(float(raw[grid == 0][0]), 4),
        first_at_or_above_by_level_voxels=crossings,
        smooth_at_integer_voxels=np.round(s[::4].astype(float), 4).tolist(),
    )
    return report, (g, s)


def trace(cache, volume, name, width):
    q, meta = load_any(cache / name)
    if meta["scale"] != ([0.05, 0.05] if name == "coarse" else [0.25, 0.25]):
        raise ValueError("wrong chart scale")
    box, dist = nearby(q, POINT, width)
    i, j = box[0] + width // 2, box[1] + width // 2
    center = q[i, j].astype("d")
    n = fit.normal(q[i - 3 : i + 4, j - 3 : j + 4].astype("d"), 0.7)[3, 3]
    xy = n.copy()
    xy[2] = 0
    xy /= np.linalg.norm(xy)
    norm, profile = ray(volume, center, n)
    axial, _ = ray(volume, POINT, xy)
    rec, closest, data = voids(q, box, volume, threshold=CUTOFF)
    auto, auto_distance, _ = voids(q, box, volume)
    tiny, _ = nearby(q, POINT, 5)
    small, tiny_distance, _ = voids(q, tiny, volume)
    near_max = gaussian_filter1d(data, 0.9, axis=2, mode="nearest")[..., 20:29].max(-1)
    sensitivity = {str(t): int((near_max < t).sum()) for t in LEVELS}
    if sensitivity[str(CUTOFF)] != rec["low_support"] or not np.array_equal(
        near_max < CUTOFF, closest >= 5
    ):
        raise ValueError("inconsistent warning count")
    r = 12 if name == "coarse" else 60
    cross = segments(q[i - r : i + r + 1, j - r : j + r + 1], POINT[2])
    a = cross[:, 0] - POINT[:2]
    b = cross[:, 1] - cross[:, 0]
    den = (b * b).sum(1)
    t = np.clip(
        np.divide(-(a * b).sum(1), den, out=np.zeros_like(den), where=den > 0), 0, 1
    )
    offset = float(np.linalg.norm(a + t[:, None] * b, axis=1).min())
    h = width // 2
    result = dict(
        knot_spacing_nominal=1 / meta["scale"][0],
        knot_row_col=[i, j],
        nearest_knot_distance_3d=round(dist, 5),
        nearest_section_distance_xy=round(offset, 5),
        surface_crop_radius_knots=r,
        box_row_col_height_width=box,
        native_knots=rec["native_knots"],
        low_support=rec["low_support"],
        low_support_by_level=sensitivity,
        nearest_knot_clearance=int(closest[h, h]),
        nearest_knot_flagged=bool(closest[h, h] >= 5),
        component_count=len(rec["components"]),
        largest_component=rec["components"][0]["count"] if rec["components"] else 0,
        auto=dict(
            cutoff=round(auto["threshold"], 4),
            low_support=auto["low_support"],
            center_clearance=int(auto_distance[h, h]),
        ),
        auto_five_by_five=dict(
            cutoff=round(small["threshold"], 4),
            low_support=small["low_support"],
            center_clearance=int(tiny_distance[2, 2]),
        ),
        normal=norm,
        axial=axial,
        source_box_sha256=rec["target"],
    )
    return result, cross, profile


def measure(folder):
    v = Volume(folder / "ct")
    if (
        v.shape != (24297, 8343, 8343)
        or v.chunks != (128, 128, 128)
        or v.codec is not None
    ):
        raise ValueError("wrong level-zero CT layout")
    a = np.array([int(POINT[2]), *CLIP[::-1]])
    data, support = v.read(a, a + [1, SIZE, SIZE])
    if support is not None and not np.all(support):
        raise ValueError("missing CT pixels in the displayed area")
    section = data[0]
    center = int(section[SIZE // 2, SIZE // 2])
    record = dict(
        source_issue=ISSUE,
        source_roots=SOURCES,
        source_sha256=SHA256,
        xyz=POINT.astype(int).tolist(),
        native_voxel_um=8.64,
        level=0,
        ct_shape_zyx=list(v.shape),
        ct_chunk_shape_zyx=list(v.chunks),
        xy_crop=[*map(int, CLIP), SIZE, SIZE],
        displayed_native_pixels=int(section.size),
        supported_pixels=int(section.size),
        section_sha256=digest(section),
        intensity_at_issue=center,
        profile_offsets=[-94, 66],
        profile_step_voxels=0.25,
        saved_profile_step_voxels=1,
        normal_smoothing_sigma_knots=0.7,
        smoothing_sigma_voxels=1,
        scanner_cutoff=CUTOFF,
        scanner_clearance_voxels=5,
        scanner_search_radius=24,
        scanner_smoothing_sigma_voxels=0.9,
        charts={},
    )
    curves = {}
    lines = {}
    for k, w in [("coarse", 5), ("refined", 21)]:
        row, curves[k], lines[k] = trace(folder, v, k, w)
        record["charts"][k] = row
    if {"ct/" + k: x for k, x in v.reads.items()} != {
        k: x for k, x in SHA256.items() if k.startswith("ct/106/")
    }:
        raise ValueError("unexpected set of measured scan blocks")
    return record, section, curves, lines


def font(size, bold=False):
    names = (
        ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf")
        if bold
        else ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf")
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow 10.0, before the scalable default was introduced.
        return ImageFont.load_default()


def draw(record, section, curves, lines):
    white = "#f5f6f3"
    muted = "#b3c2ce"
    rules = "#344452"
    deep = "#0e1922"
    colors = {"coarse": "#ffc964", "refined": "#56ead9"}
    W, H = 1456, 1118
    img = Image.new("RGB", (W, H), deep)
    d = ImageDraw.Draw(img)

    def label(x, y, t, size=18, color=white, bold=False, anchor="la"):
        face = font(size, bold)
        d.text((x, y), t, fill=color, font=face, anchor=anchor)

    def rule(x, y, end, ink=rules):
        d.line([x, y, end, y], fill=ink, width=1)

    label(
        44,
        26,
        "PHERC. 1447    /    W058      ·      VILLA ISSUE 3076",
        17,
        colors["refined"],
        True,
    )
    label(W - 44, 26, "ORIGINAL CT     /     8.64 µm PER VOXEL", 17, muted, True, "ra")
    label(42, 57, "Both traces cross a dark band in the CT", 42, white, True)
    label(
        44,
        118,
        "The circle marks the reported location. Each overlay follows the intersection of a published mesh with the same axial slice.",
        19,
        muted,
    )
    rule(44, 162, W - 44)
    k0 = 3
    side = SIZE * k0
    pos = (44, 512, 980)
    y0 = 232
    data = np.clip((section.astype("d") - 36) * 1.7, 0, 255).astype("u1")
    base = (
        Image.fromarray(data)
        .convert("RGB")
        .resize((side, side), Image.Resampling.NEAREST)
    )
    charts = record["charts"]
    for x, role in zip(pos, ("raw", "coarse", "refined")):
        color = colors.get(role, white)
        tile = base.copy()
        if role == "raw":
            tag = "Axial CT"
            detail = "z = 13,626"
            line = "x = 4,656    y = 3,713    CT = " + str(record["intensity_at_issue"])
        else:
            rec = charts[role]
            tag = "Catalogue trace" if role == "coarse" else "Refined trace"
            detail = f"{int(rec['knot_spacing_nominal'])}-voxel grid"
            line = f"{rec['low_support']} of {rec['native_knots']} knots flagged in 3D"
            layer = Image.new("RGBA", (side * 3, side * 3), (0, 0, 0, 0))
            overlay = ImageDraw.Draw(layer)
            for seg in curves[role]:
                a, b, c, f = ((seg - CLIP + 0.5) * k0 * 3).ravel()
                overlay.line((a, b, c, f), fill=color, width=8)
            layer = layer.resize(tile.size, Image.Resampling.LANCZOS)
            tile.paste(layer, mask=layer.getchannel("A"))
        label(x, 186, tag, 23, color, True)
        label(x + side, 191, detail, 17, muted, False, "ra")
        g = ImageDraw.Draw(tile)
        u, v = [int(round(z)) for z in (POINT[:2] - CLIP + 0.5) * k0]
        g.ellipse((u - 11, v - 11, u + 11, v + 11), outline=white, width=2)
        if role == "raw":
            g.rectangle((12, side - 54, 132, side - 10), fill="#111a21")
            g.line(
                (22, side - 21, 22 + round(250 / 8.64 * k0), side - 21),
                fill=white,
                width=4,
            )
            g.text((22, side - 48), "250 µm", font=font(16, True), fill=white)
        img.paste(tile, (x, y0))
        label(x, y0 + side + 14, line, 18, color, True)
    rule(44, 727, W - 44)
    label(
        44,
        748,
        "How far from the trace does CT intensity first reach 70?",
        25,
        white,
        True,
    )
    label(
        44,
        791,
        "Each profile starts at its own nearest 3D knot. Offsets follow the local surface normal. Dashed lines show the intensity threshold.",
        17,
        muted,
    )
    for x0, key in zip([44, 746], ("coarse", "refined")):
        row = charts[key]
        ink = colors[key]
        x1 = x0 + 654
        ytop = 864
        ybottom = 986
        off, values = lines[key]
        lo, hi = row["normal"]["first_at_or_above_by_level_voxels"][str(CUTOFF)]

        def X(f):
            return float(x0 + 38 + (x1 - x0 - 38) * (f + 94) / 160)

        def Y(f):
            return float(ybottom - (f - 25) / 190 * (ybottom - ytop))

        tag = "Catalogue" if key == "coarse" else "Refined"
        label(x0, 827, tag, 18, ink, True)
        label(x1, 827, f"{lo:+.2f}  /  {hi:+.2f} voxels", 18, white, True, "ra")
        d.rectangle((X(-94), ytop, X(66), ybottom), fill="#14242f")
        d.rectangle((X(lo), ytop, X(hi), ybottom), fill="#263843")
        for level in (70, 190):
            if level == 70:
                for xx in range(int(X(-94)), x1 - 5, 11):
                    d.line((xx, Y(level), xx + 5, Y(level)), fill="#bac8cc", width=1)
            else:
                rule(X(-94), Y(level), X(66))
            label(x0 + 30, Y(level), str(level), 14, muted, False, "rm")
        d.line((X(0), ytop, X(0), ybottom), fill=white, width=1)
        d.line([(X(a), Y(b)) for a, b in zip(off, values)], fill=ink, width=2)
        for p in (lo, hi):
            d.ellipse((X(p) - 4, Y(70) - 4, X(p) + 4, Y(70) + 4), fill=white)
        for a in (-90, -60, -30, 0, 30, 60):
            text = f"{a:+d}" if a != 0 else "0"
            label(X(a), ybottom + 7, text, 15, white if a == 0 else muted, False, "ma")
    rule(44, 1033, W - 44)
    label(
        44,
        1048,
        "The warning marks weak support in this scan. It cannot identify the intended sheet or establish a physical gap width.",
        18,
        white,
    )
    label(
        44,
        1080,
        "CT & catalogue   Vesuvius Challenge / EduceLab      ·      Refined mesh   Youssef Nader and collaborators      ·      CC BY-NC 4.0",
        16,
        muted,
    )
    return img


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, help="directory for the original source files")
    cli.add_argument(
        "output", type=Path, help="new directory for the two rebuilt files"
    )
    cli.add_argument(
        "--fetch",
        action="store_true",
        help="obtain missing inputs from the public archives",
    )
    cli.add_argument(
        "--check",
        type=Path,
        help="compare numeric results with this copy of measurements.json",
    )
    opt = cli.parse_args()
    if opt.output.exists() or opt.output.is_symlink():
        cli.error("output must be a new directory")
    acquire(opt.cache, opt.fetch)
    results = measure(opt.cache)
    rec = results[0]
    if opt.check and rec != json.loads(opt.check.read_bytes()):
        raise ValueError("measurements differ from the supplied record")
    image = draw(*results)
    opt.output.mkdir(exist_ok=False, parents=True)
    image.save(opt.output / "comparison.png")
    (opt.output / "measurements.json").write_text(
        json.dumps(rec, sort_keys=True, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "All",
        len(SHA256),
        "source objects verified.",
        rec["supported_pixels"],
        "supported CT pixels.",
    )
    for k, m in rec["charts"].items():
        print(k, m["low_support"], "of", m["native_knots"], "knots flagged.")


if __name__ == "__main__":
    main()
