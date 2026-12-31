"""Produce an offline interactive editor from local CT sections and a compiled fit."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .choices import load_fit
from .cli import axes
from .io import digest, read_box


def _ranking(g):
    # Measure *distinct sheet positions* that can change on either answer.
    # Bound work on very large graphs. This only affects suggestion order.
    footprint = [set() for _ in range(g.size)]
    for i, j in zip(g.group.tolist(), g.slot.tolist()):
        footprint[i].add(j)
    out = [[] for _ in range(g.size)]
    rev = [[] for _ in range(g.size)]
    for a, b in zip(g.src.tolist(), g.dst.tolist()):
        out[a].append(b)
        rev[b].append(a)

    def size(graph, u):
        stack = [u]
        marked = {u}
        sites = set()
        while stack and len(marked) < 5000 and len(sites) < 10000:
            k = stack.pop()
            sites.update(footprint[k])
            for j in graph[k]:
                if j not in marked:
                    marked.add(j)
                    stack.append(j)
        return len(sites)

    candidates = sorted(
        range(g.size), key=lambda i: -len(footprint[i]) - min(len(out[i]), len(rev[i]))
    )
    values = []
    for i in candidates[:14000]:
        a, b = size(out, i), size(rev, i)
        values.append((-min(a, b), -a - b, i))
    rank = [u[2] for u in sorted(values)] + candidates[14000:]
    chosen = np.full(g.size, -1, np.int64)
    wide = (g.high - g.low).ravel()
    for j, (i, s) in enumerate(zip(g.group.tolist(), g.slot.tolist())):
        if chosen[i] < 0 or wide[g.slot[chosen[i]]] < wide[s]:
            chosen[i] = j
    return chosen[rank].tolist()


def panel(fit, sections, *, title="Panel", left=0, above=0):
    g, r = load_fit(fit)
    if g.slot.size > 200000 or g.low.size > 300000 or g.src.size > 600000:
        raise ValueError("reduce the panel size for an interactive review")
    h, w, k = g.low.shape
    pitch = r["pitch"]
    row, col, depth = axes(r["depth"])
    origin = r["origin_zyx"]
    shape = r["shape"]
    if h != len(range(0, shape[row], pitch)) or w != len(range(0, shape[col], pitch)):
        raise ValueError("fit geometry disagrees with grid")
    if (
        sections.dtype != np.uint8
        or sections.ndim != 3
        or sections.shape[0] != h
        or min(above, left) < 0
        or sections.shape[1] < above + g.d
        or sections.shape[2] < left + (w - 1) * pitch + 1
    ):
        raise ValueError("section dimensions")
    if sections.size > 60000000 or max(sections.shape) > 8000:
        raise ValueError("too many pixels for a local review")
    rr = list(range(origin[row], origin[row] + shape[row], pitch))
    if (r["depth"] == "y") ^ r["reverse"]:
        rr.reverse()
    info = {
        key: r[key]
        for key in (
            "graph_id",
            "volume",
            "answers",
            "pitch",
            "gap",
            "value",
            "voxel_um",
        )
    }
    info.update(
        title=str(title),
        rows=rr,
        x0=origin[col],
        y0=origin[depth],
        axes="".join("ZYX"[x] for x in (col, depth, row)),
        shape=[h, w, k],
        d=g.d,
        components=g.size,
        shortlist=_ranking(g),
        above=above,
        left=left,
        image=list(sections.shape[1:]),
        ct_hash=digest(sections),
        ct=base64.b64encode(sections.tobytes()).decode("ascii"),
    )
    with np.load(Path(fit) / "fit.npz", allow_pickle=False) as a:
        if (
            a["score_start"].shape != g.low.shape
            or a["score_deeper"].shape != g.slot.shape
        ):
            raise ValueError("score shape mismatch")
        info.update(
            initial=a["score_start"].ravel().tolist(),
            deeper=a["score_deeper"].tolist(),
            spread=r["max_spread"],
            minimum=r["threshold"],
            jump=r["max_jump"],
            retained=r["retained"],
        )
    for key in ("low", "high", "slot", "threshold", "group", "src", "dst"):
        info[key] = getattr(g, key).ravel().tolist()
    return info


def standalone(records, file):
    root = Path(__file__).parent
    contents = (root / "viewer.html").read_text()
    script = (root / "viewer.js").read_text()
    raw = json.dumps(
        records, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).replace("<", "\\u003c")
    text = contents.replace("<!--APP-->", script).replace("<!--DATA-->", raw)
    with Path(file).open("x", encoding="utf8") as f:
        f.write(text)


def from_volume(fit, ct_path, title, offset=(0, 0, 0)):
    _, r = load_fit(fit)
    row, col, dep = axes(r["depth"])
    x = [a - b for a, b in zip(r["origin_zyx"], offset)]
    b = x + [i + j for i, j in zip(x, r["shape"])]
    ct = read_box(ct_path, b)
    s = ct.transpose(row, dep, col)[:: r["pitch"]]
    if (r["depth"] == "y") ^ r["reverse"]:
        s = s[::-1]
    return panel(fit, s, title=title)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", help="Fit directory with choices.npz")
    p.add_argument(
        "ct", help="Local registered, isotropic uint8 CT volume in ZYX order"
    )
    p.add_argument("output", help="New standalone HTML document")
    p.add_argument("--name", default="Surface review")
    p.add_argument(
        "--ct-origin",
        type=int,
        nargs=3,
        default=(0, 0, 0),
        help="ZYX world offset of CT array",
    )
    a = p.parse_args()
    standalone([from_volume(a.fit, a.ct, a.name, a.ct_origin)], a.output)
