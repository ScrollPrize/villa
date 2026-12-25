"""Trace-bound review packets. Data remain local and no reference labels are read."""

from __future__ import annotations

import base64
import gzip

import numpy as np

from . import refine
from .correct import template
from .repairs import repair


def packed(data, kind):
    x = np.ascontiguousarray(data, kind)
    return base64.b64encode(
        gzip.compress(x.tobytes(), compresslevel=3, mtime=0)
    ).decode("ascii")


def graph_document(data, weights):
    """Only small graphs get a live solver. All can export original observation IDs."""
    p = data["problem"]
    if p.order:
        raise ValueError("ordered constraints are unsupported in this preview")
    events = int(np.sum(p.hi - p.lo, dtype="i8"))
    work = 0
    for e in p.edges:
        a = p.lo[e.i] + e.m
        b = p.hi[e.i] + e.m
        work += int(
            (np.maximum(b, p.hi[e.j]) - np.minimum(a, p.lo[e.j])).sum(dtype="i8")
        )
    if events > 200000 or work > 900000 or p.n > 60000:
        return None
    links = []
    for e in p.edges:
        links.extend(np.stack([e.i, e.j, e.w, e.m], axis=1).tolist())
    return dict(
        lo=p.lo.tolist(),
        hi=p.hi.tolist(),
        rank=data["rank"].tolist(),
        weight=weights.tolist(),
        links=links,
    )


def contacts(data, weights):
    """Return ordered raw-measurement pairs representing contacts, with a one-step challenge."""
    if "parent" not in data:
        return []
    h, z = refine.observations(data["parent"])
    if not np.array_equal(data["group"], h["ids"]):
        raise ValueError("region index")
    # Keep the most strongly supported measured local link of each type.
    i, j, m, w, idx, dist, along, rise, lateral = z
    near = data["extrapolated"]
    frame = data["frame"]
    center = (frame.points[i] + frame.points[j]) * 0.5
    border = np.minimum(center, np.array(data["shape"]) - 1 - center).min(axis=1)
    support = (~near[i]) & (~near[j])
    score = (
        w
        * (np.maximum(0.25, along) ** 2)
        / (1 + dist * 0.08)
        * np.clip(border / 9.0, 0.05, 1.0)
    )
    rank = data["rank"]
    u, v = h["u"], h["v"]
    delta = rank[u] - rank[v]
    toward = h["direction"]
    sign = np.where(toward >= 0, -1, 1)
    proposal = np.where(delta == 0, sign, 0)
    agrees = np.where(delta[idx] == 0, (m != 0) & (-m == proposal[idx]), m == 0)
    trusted = np.flatnonzero(support)
    if not len(trusted):
        return []
    order = trusted[
        np.lexsort((trusted, -score[trusted], ~agrees[trusted], idx[trusted]))
    ]
    which = order[np.r_[True, idx[order][1:] != idx[order][:-1]]]
    rows = []
    for t in which:
        k = idx[t]
        a = int(u[k])
        b = int(v[k])
        if not weights[a] or not weights[b] or abs(delta[k]) > 1:
            continue
        if delta[k] == 0 and h["signal"][k] < 1.0 and abs(toward[k]) < 0.1:
            continue
        n = int(h["count"][k])
        prob = float(data["probabilities"][k])
        credible = prob if delta[k] else 1 - prob
        # This score orders questions. It is not calibrated to error probability.
        scale = min(weights[a], weights[b]) ** 0.42
        prior = (
            (0.03 + credible**2)
            * scale
            * min(3.0, np.log1p(n) / 2.0)
            * (1 if agrees[t] else 0.4)
        )
        rows.append(
            dict(
                a=int(i[t]),
                b=int(j[t]),
                u=a,
                v=b,
                old=int(delta[k]),
                delta=int(proposal[k]),
                links=n,
                affinity=prob,
                score=float(prior),
            )
        )
    return sorted(rows, key=lambda r: (-r["score"], r["a"], r["b"]))


def proposals(data, weights, limit=12, budget=72):
    if not 0 <= limit <= 64 or not 0 <= budget <= 512:
        raise ValueError("inspection limits")
    if not limit or not budget:
        return []
    rows = contacts(data, weights)
    if not rows:
        return []
    options = {}
    total = int(np.sum(weights))
    for row in rows[:budget]:
        try:
            e = repair(
                data["problem"],
                data["rank"],
                [(row["u"], row["v"], row["delta"])],
                weights,
            )
        except ValueError as err:
            if "bound" in str(err) or "infeasible" in str(err):
                continue
            raise
        p = e.stats
        added = p["cost"] - p["base"]
        if added < 0:
            raise RuntimeError("improved a verified optimum")
        weight = p["weight"]
        # A change to almost all ranks may simply shift a gauge. Discount it.
        impact = min(weight, total - weight)
        if impact < 1:
            continue
        priority = row["score"] * impact**0.50 / (50 + added) ** 0.65
        item = dict(
            **row,
            moved=weight,
            energy=p["cost"],
            nodes=p["moved"],
            increase=added,
            priority=float(priority),
        )
        key = (e.rank - data["rank"]).tobytes()
        if key not in options or priority > options[key]["priority"]:
            options[key] = item
    selected = []
    pts = data["frame"].points
    used = []
    for row in sorted(options.values(), key=lambda r: -r["priority"]):
        center = (pts[row["a"]] + pts[row["b"]]) * 0.5
        if any(float(np.linalg.norm(z - center)) < 16 for z in used):
            continue
        selected.append(row)
        used.append(center)
        if len(selected) == limit:
            break
    return selected


def build_packet(src, *, suggest=12):
    record, data, labels, vol, nearest, weights = src
    if vol.size > 320**3:
        raise ValueError("crop to at most 32,768,000 voxels for the offline viewer")
    graph = graph_document(data, weights)
    group = data.get("group")
    count = len(data["frame"].points)
    if group is None:
        group = np.arange(count, dtype="i4")
    unit = "<u2" if len(weights) < 65535 else "<u4"
    index = np.zeros(labels.shape, unit)
    live = labels > 0
    index[live] = group[nearest[live]] + 1
    if not np.array_equal(
        np.bincount(index.ravel(), minlength=len(weights) + 1)[1:], weights
    ):
        raise ValueError("voxel map")
    dtype = "u1" if vol.dtype.itemsize == 1 else "<u2"
    points = np.ascontiguousarray(data["frame"].points[:, ::-1], dtype="<f4")
    low, high = np.percentile(vol[::2, ::2, ::2], [0.5, 99.8])
    if not high > low:
        low, high = 0.0, float(np.iinfo(vol.dtype).max)
    chosen = proposals(data, weights, suggest) if graph is not None else []
    return dict(
        format="scrollphase/inspector/1",
        template=template(data),
        graph=graph,
        rank=None if graph is not None else data["rank"].tolist(),
        cost=int(data["energy"]),
        kind="regions" if "group" in data else "observations",
        origin=list(data["origin"]),
        shape=list(vol.shape[::-1]),
        voxel_um=float(record["settings"]["voxel_um"]),
        base=int(data["base"]),
        material=int(weights.sum()),
        unit=np.dtype(unit).itemsize,
        bytes=vol.dtype.itemsize,
        count=count,
        range=[int(low), int(high)],
        proposals=chosen,
        arrays=dict(
            ct=packed(vol, dtype),
            nodes=packed(index, unit),
            groups=packed(group, unit),
            xyz=packed(points, "<f4"),
            outside=packed(data["extrapolated"], "u1"),
        ),
    )
