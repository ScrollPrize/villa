"""Require contact through the same connected component of a CT-derived rank.

The missing volume is a segmentation estimate, not a material certificate.
Only the pre-existing, one-to-one contact assignments are eligible. An edge
cannot move to another rank merely because it passes the connectivity test.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import ndimage

from . import gap, relay, stitch


def structure(neighbors):
    if type(neighbors) != int or neighbors not in (6, 26):
        raise ValueError("use 6 or 26 neighbors")
    return ndimage.generate_binary_structure(3, 1 if neighbors == 6 else 3)


def coordinate(q, mask, shape):
    """Local ZYX locations of all contacts on the measured side of the gap cube."""
    other = iter(np.nonzero(mask))
    z = np.full(int(mask.sum()), 0 if q.side < 0 else shape[2 - q.axis] - 1, np.intp)
    return tuple(z if a == 2 - q.axis else next(other) for a in range(3))


def contacts(colors, near, missing):
    loc = defaultdict(list)
    for q in near:
        back = {i: label for label, i in q.nodes.items()}
        for i, j, count in gap.links([q], missing, len(colors)):
            rank = missing.ids[j - len(colors)]
            a = (q.face == back[i]) & (missing.faces[q.axis, q.side] == rank)
            if int(a.sum()) != count or colors[i] != q.index:
                raise ValueError("inconsistent leg")
            v = coordinate(q, a, missing.shape[::-1])
            loc[rank].append((i, q.index, back[i], int(count), v))
    return loc


def components(labels, loc, neighbors=26):
    """Attach each original leg to its majority component, with a witness voxel."""
    st = structure(neighbors)
    objects = ndimage.find_objects(labels)
    for rank, terms in sorted(loc.items()):
        box = objects[rank - 1]
        work, n = ndimage.label(labels[box] == rank, st)
        if not n:
            raise ValueError("missing rank")
        for i, tile, local, full, ix in terms:
            where = tuple(t - s.start for t, s in zip(ix, box))
            a = work[where]
            if len(a) != full or np.any(a < 1):
                raise ValueError("rank at contact")
            counts = np.bincount(a)
            k = int(counts.argmax())
            mass = int(counts[k])
            # Choose a contact close to the centroid of the majority component's contact.
            good = np.flatnonzero(a == k)
            p = np.column_stack([b[good] for b in ix])
            mid = int(np.argmin(np.square(p - p.mean(0)).sum(1)))
            yield dict(
                measured=i,
                tile=tile,
                local=local,
                rank=rank,
                part=k,
                pieces=n,
                full=full,
                mass=mass,
                pass_leg=2 * mass > full and mass >= 24,
                xyz=p[mid, ::-1].tolist(),
                n_contacts=int(np.count_nonzero(counts)),
            )
        del work


def project(colors, groups, legs, *, guard="all"):
    """Each component is a distinct vertex. The gap is still one protected tile."""
    if len(colors) != len(groups) or not colors:
        raise ValueError("measured IDs")
    valid = [d for d in legs if d["pass_leg"]]
    start = len(colors)
    ids = sorted({(d["rank"], d["part"]) for d in valid})
    nodes = {k: i + start for i, k in enumerate(ids)}
    links = [(v["measured"], nodes[v["rank"], v["part"]], v["mass"]) for v in valid]
    result = relay.project(
        colors + [max(colors) + 1] * len(ids),
        groups,
        [0] * start,
        links,
        guard=guard,
        paths=True,
    )
    return dict(result, legs=legs, links=links, components=ids)


def connect(colors, groups, near, missing, labels, *, neighbors=26, guard="all"):
    """Check dense labels against the border summary before deciding connectivity."""
    a = np.asarray(labels)
    if (
        a.ndim != 3
        or a.shape[::-1] != tuple(missing.shape)
        or a.dtype.kind not in "ui"
        or a.min() < 0
        or a.max() > 65535
    ):
        raise ValueError("invalid gap labels")
    a = a.astype("<u2", copy=False)
    if stitch.digest(a) != missing.checksum:
        raise ValueError("gap labels changed")
    pos = contacts(colors, near, missing)
    legs = list(components(a, pos, neighbors))
    return dict(project(colors, groups, legs, guard=guard), neighbors=neighbors)


def recover(labels, rank, part, neighbors):
    """Return a ZYX component mask and its enclosing slice coordinates in the gap."""
    if type(rank) != int or rank < 1 or type(part) != int or part < 1:
        raise ValueError("component IDs")
    box = ndimage.find_objects((labels == rank).astype("u1"))
    if not box:
        raise ValueError("rank absent")
    sl = box[0]
    groups, n = ndimage.label(labels[sl] == rank, structure(neighbors))
    if part > n:
        raise ValueError("missing component")
    return groups == part, sl
