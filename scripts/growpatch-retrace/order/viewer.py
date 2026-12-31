"""Write one private, offline volume review as standalone HTML.

Use python -m order.viewer OUTPUT --demo or supply --result, --expected and
--volume for full replay of a GrowPatch Retrace Order comparison.
"""

from __future__ import annotations
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from scipy import ndimage as ndi
from growpatch_retrace import mesh
from growpatch_retrace.volume import volume
from growpatch_retrace_order import compare, flags
from growpatch_retrace_order.cli import verify
from .viewer_template import TEMPLATE


def sections(a, point, origin, frame, n):
    """Registered rows by signed normal by columns. Zero means outside CT."""
    if n < 17 or n > 129 or n % 2 != 1:
        raise ValueError("unsupported chart size")
    m = np.asarray(frame, dtype=float)[[1, 2, 0], ::-1].T * [2.0, 1.0, 2.0]
    offset = (np.asarray(point, dtype=float) - origin)[::-1] - m @ [n // 2, 128, n // 2]
    z = ndi.affine_transform(
        a,
        m,
        offset,
        output_shape=(n, 257, n),
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
        output=np.float32,
    )
    low, high = np.percentile(a[::3, ::3, ::3], [1, 99.5])
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError("scan has no display range")
    valid = np.isfinite(z)
    encoded = np.zeros(z.shape, np.uint8)
    encoded[valid] = 1 + np.rint(
        254 * np.clip((z[valid] - float(low)) / float(high - low), 0.0, 1.0)
    ).astype("u1")
    return encoded, [float(low), float(high)]


def vertices(xyz, point, frame):
    """Coordinates and signed depth from the original float32 vertex."""
    if xyz is None:
        return []
    v = np.asarray(xyz).reshape(-1, 3)
    zz = (v.astype("d") - np.asarray(point)) @ np.asarray(frame)[2]
    return [
        list(map(float, xyz)) + [float(z)] if min(xyz) >= 0 else None
        for xyz, z in zip(v, zz, strict=True)
    ]


def payload(a, origin, point, frame, base, ordered, review, um, signature):
    n = len(base)
    if (
        base.shape != (n, n, 3)
        or review.shape != (n, n)
        or (ordered is not None and ordered.shape != base.shape)
    ):
        raise ValueError("chart dimensions")
    if not np.isin(review, [0, 1]).all():
        raise ValueError("review is not binary")
    if signature is not None and not re.fullmatch("[a-f0-9]{64}", signature):
        raise ValueError("comparison fingerprint")
    byte, limits = sections(a, point, origin, frame, n)
    original = vertices(base, point, frame)
    replacement = vertices(ordered, point, frame)
    ids = np.flatnonzero(review).tolist()
    if any(original[i] is None for i in ids):
        raise ValueError("marked ordinary site missing")
    return dict(
        n=n,
        baseline=original,
        bounded=replacement,
        marks=ids,
        um=um,
        signature=signature,
        limits=limits,
        ct=base64.b64encode(byte.tobytes()).decode("ascii"),
    )


def demo():
    from .simulate import phantom

    a, *_ = phantom(144, False, 7, "cut")
    point = [60] * 3
    result = compare(a, point, [0, 1, 0], tangent=[1, 0, 0], guide=[0, 0, 1], extent=52)
    b, c = (result.charts[k] for k in ("ct", "order"))
    return payload(
        a,
        [0] * 3,
        point,
        b.axes,
        b.xyz,
        c.xyz if c is not None else None,
        flags(b, c),
        None,
        None,
    )


def replay(result, expected, source, *, box=None, origin=None, nrrd_axes=None):
    if not expected or not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("supply the saved comparison digest")
    a, o = volume(source, box, origin, nrrd_axes=nrrd_axes)
    info = verify(result, expected, scan=(a, o))
    ref = json.loads((result / "ct" / "trace.json").read_bytes())
    raw = mesh.read_xyz(result / "ct" / "surface")
    bound = mesh.read_xyz(result / "order" / "surface") if info["ordered"] else None
    marks = mesh.channel(result / "review.tif")
    if int(marks.sum()) != info["marked"]:
        raise ValueError("review changed")
    return payload(
        a, o, ref["seed"], ref["frame"], raw, bound, marks, ref["voxel_um"], expected
    )


def document(data):
    js = json.dumps(
        data, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    if TEMPLATE.count("__DATA__") != 1:
        raise RuntimeError("missing data slot")
    return TEMPLATE.replace("__DATA__", js).encode("utf8")


def save(data, path):
    html = document(data)
    with path.open("xb") as f:
        f.write(html)
    return dict(
        html_sha256=hashlib.sha256(html).hexdigest(),
        bytes=len(html),
        marks=len(data["marks"]),
        simulation=data["signature"] is None,
        comparison_sha256=data["signature"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--result", type=Path)
    parser.add_argument("--expected")
    parser.add_argument("--volume", type=Path)
    parser.add_argument("--box", type=int, nargs=6)
    parser.add_argument("--origin", type=int, nargs=3)
    parser.add_argument("--nrrd-axes", choices=("xyz", "zyx"))
    q = parser.parse_args()
    dest = q.output.resolve()
    if dest.suffix.lower() != ".html" or dest.is_relative_to(
        Path(__file__).resolve().parents[1]
    ):
        parser.error("write a new .html outside the retrace project")
    if q.demo:
        if any(
            x is not None for x in (q.expected, q.volume, q.box, q.origin, q.nrrd_axes)
        ):
            parser.error("no external inputs in simulation mode")
        data = demo()
    else:
        if not q.volume or not q.expected:
            parser.error("use --volume and --expected with --result")
        if any(dest.is_relative_to(p.resolve()) for p in (q.result, q.volume)):
            parser.error("keep HTML separate from the scan and comparison")
        data = replay(
            q.result,
            q.expected,
            q.volume,
            box=q.box,
            origin=q.origin,
            nrrd_axes=q.nrrd_axes,
        )
    print(json.dumps(save(data, q.output), sort_keys=True))


if __name__ == "__main__":
    main()
