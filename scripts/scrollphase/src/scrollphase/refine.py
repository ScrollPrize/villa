"""Optional region regrouping for 7.91 μm Paris 4 data.

First keep a certificate of the original local graph. A second proof applies
only to the regional graph conditional on those original regions and weights.
"""

from pathlib import Path

import numpy as np

from . import regional
from .io import digest
from .prices import signed_graph, solve, verify


def model_digest():
    return digest(
        np.frombuffer(
            Path(regional.__file__).with_name("paris4-links.json").read_bytes(),
            dtype="u1",
        )
    )


def observations(data):
    return regional.contacts(
        data["cloud"], data["frame"], data["problem"].edges[0], data["rank"]
    )


def affinities(data, vol, h, links, model=None):
    if not len(h["u"]):
        return np.zeros(0, "f")
    x, names = regional.features(data["cloud"], data["frame"], vol, h, links)
    return regional.probability(x, names, model)


def regroup(data, vol, model=None):
    h, links = observations(data)
    p = affinities(data, vol, h, links, model)
    problem, start, anchor = regional.reweight(h, p, data["anchor"])
    rank, lo, hi, stats, flow = solve(problem, start, witness=True)
    stats.update(
        groups=problem.n,
        contacts=len(p),
        fixed=anchor,
        ties=int((lo != hi).sum()),
        changed=int((rank[h["ids"]] != data["rank"]).sum()),
    )
    return dict(
        group=h["ids"], probabilities=p, rank=rank, low=lo, high=hi, flow=flow
    ), stats


def save(file, data, vol, nearest, foreground):
    from .partition import paint

    result, stats = regroup(data, vol)
    groups = result["group"]
    rank = result["rank"][groups]
    base = int(rank.min()) - 2
    newlabels = paint(nearest, foreground, rank, base)
    with Path(file).open("xb") as f:
        np.savez_compressed(
            f,
            **result,
            format=np.asarray("scrollphase/regions/1"),
            base=base,
            ct=np.asarray(data["ct"]),
            initial=np.asarray(data["labels"]),
            model=np.asarray(model_digest()),
            labels=np.asarray(digest(newlabels)),
        )
    return stats, newlabels


def read(file, parent):
    with np.load(file, allow_pickle=False) as d:
        if (
            d["format"].item() != "scrollphase/regions/1"
            or d["ct"].item() != parent["ct"]
            or d["initial"].item() != parent["labels"]
            or d["model"].item() != model_digest()
        ):
            raise ValueError("different regional source")
        h, _ = observations(parent)
        p = d["probabilities"]
        problem, start, anchor = regional.reweight(h, p, parent["anchor"])
        group = h["ids"]
        rank, lo, hi, flow = d["rank"], d["low"], d["high"], d["flow"]
        base = int(d["base"])
        if not np.array_equal(group, d["group"]) or base != int(rank.min()) - 2:
            raise ValueError("inconsistent contact regions")
        q = [np.r_[v, np.int32(0)] for v in (rank, lo, hi)]
        energy = verify(problem, signed_graph(problem), flow, *q, extrema=True)
        return dict(
            parent,
            parent=parent,
            group=group,
            probabilities=p,
            problem=problem,
            init=start,
            anchor=anchor,
            rank=rank,
            low=lo,
            high=hi,
            flow=flow,
            energy=energy,
            base=base,
            labels=d["labels"].item(),
        )


def replay(data, vol):
    parent = data["parent"]
    h, links = observations(parent)
    prob = affinities(parent, vol, h, links)
    if not np.array_equal(prob, data["probabilities"]):
        raise ValueError("different regional affinities")


def index(data, point):
    if point is None:
        return None
    return int(data["group"][point]) if "group" in data else point


def lift(data, r):
    return r[data["group"]] if "group" in data else r


def tied(data):
    mask = lift(data, data["low"] != data["high"])
    if "parent" in data:
        prior = data["parent"]
        mask = mask | (prior["low"] != prior["high"])
    return mask
