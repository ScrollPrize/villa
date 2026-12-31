"""Only a CT cube and contact faces are needed to reconnect across a hole.

A Block describes measured labels in an adjacent block on a common lattice.
Its signed side is relative to the empty position. No labels are taken from
the missing block, whose integer ranks can be entirely local.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from . import continuity as C
from . import relay
from . import stitch as st
from .partition import partition


@dataclass
class Border:
    index: int
    axis: int
    side: int
    face: np.ndarray
    nodes: dict


def borders(tiles, o, shape):
    """Retain just the immediately adjacent neighbor faces. Origins are XYZ."""
    o = st.origin_xyz(o)
    if len(shape) != 3 or any(type(i) != int or i < 2 for i in shape):
        raise ValueError("dimensions")
    n = 0
    blocks = []
    colors = []
    for i, t in enumerate(tiles):
        if tuple(shape) != tuple(t.shape):
            raise ValueError("cube dimensions differ")
        d = [v - u for u, v in zip(o, t.origin)]
        if not any(d) or any(q % s for q, s in zip(d, shape)):
            raise ValueError("tiles misregistered or overlapping")
        idx = {v: j + n for j, v in enumerate(t.ids)}
        n += len(t.ids)
        colors.extend([i] * len(t.ids))
        if sum(abs(q // s) for q, s in zip(d, shape)) != 1:
            continue
        k = next(a for a, b in enumerate(d) if b)
        sign = 1 if d[k] > 0 else -1
        blocks.append(Border(i, k, sign, t.faces[k, -sign], idx))
    if len({(v.axis, v.side) for v in blocks}) != len(blocks):
        raise ValueError("duplicate border")
    return colors, blocks


def assignment(a, b, left, right, qualified=True):
    """Interface matches between two face arrays under a common voxel grid."""
    rows = []
    for i, j, n, s, t, r, c in st.contacts(a, b):
        if i not in left or j not in right:
            raise ValueError("missing local ID")
        w = st.reward(n, s, t, r, c)
        rows.append((left[i], right[j], dict(weight=n if w or not qualified else 0)))
    return C.match(rows, "weight")


def across(near):
    """Zero-motion control. Match pixel coordinates on opposite sides."""
    for l, r in combinations(near, 2):
        if l.axis == r.axis and l.side == -r.side:
            yield (
                (l.index, r.index),
                assignment(l.face, r.face, l.nodes, r.nodes, False),
            )


def links(near, missing, offset, qualified=True):
    """Vertices of the context cube follow the supplied measured vertex offset."""
    ids = {t: i + offset for i, t in enumerate(missing.ids)}
    out = []
    for q in near:
        b = missing.faces[q.axis, q.side]
        out.extend(assignment(q.face, b, q.nodes, ids, qualified))
    return out


def connect(colors, groups, near, missing, *, guard="all", qualified=True, paths=True):
    if len(colors) != len(groups) or not colors:
        raise ValueError("measured IDs")
    e = links(near, missing, len(colors), qualified)
    c = colors + [max(colors) + 1] * len(missing.ids)
    out = relay.project(c, groups, [0] * len(groups), e, guard=guard, paths=paths)
    return dict(
        out,
        links=e,
        borders=[(q.index, q.axis, q.side) for q in near],
        local=missing.ids,
    )


def fill(tiles, groups, origin, ct, *, guard="all", step=4):
    """Run uncalibrated partition on the raw gap CT, return a projected join report.

    Input groups are aligned to the node order of stitch.assemble(tiles).
    Returns a grouping of exactly those IDs, the contact evidence and the
    uncalibrated local trace. Unsupported voxels stay unlabeled.
    """
    t = st.order(tiles)
    colors, near = borders(t, origin, tuple(ct.shape[::-1]))
    if len(near) < 2:
        raise ValueError("at least two neighboring faces required")
    p = partition(ct, step=step)
    block = st.tile("context", p.render(), origin)
    ans = connect(colors, groups, near, block, guard=guard)
    return dict(
        ans, ct=st.digest(ct), origin=block.origin, volume=block.checksum, step=step
    ), p
