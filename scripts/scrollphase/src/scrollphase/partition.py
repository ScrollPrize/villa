"""Trace, check and paint all observed sheets in a CT box. No seed is required."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter

from .frames import Map, graph
from .io import digest
from .levels import Layers
from .margins import Margins
from .observations import Cloud, measure
from .prices import signed_graph, solve, verify
from .spread import spread
from .voxel_io import origin_xyz

# Seven-term logistic regression on 16 historical Paris 4 development cubes.
# Use only in the same intensity convention. The default predictor has no fit.
PARIS4 = {
    "coefficients": {
        "raw": -0.02257892051056639,
        "m0.9": 0.08997489534719821,
        "m1.25": 0.15451176066004146,
        "m2.8": -0.07067230973959521,
        "g0.9": 0.0343167341321406,
        "g1.25": -0.040992034483791864,
        "s1.25": -0.08716997462585066,
    },
    "intercept": -19.814394454451403,
    "cases": [
        "dev_01",
        "dev_02",
        "dev_03",
        "dev_04",
        "test_01",
        "test_02",
        "test_03",
        "test_04",
        "test_05",
        "test_06",
        "test_07",
        "test_08",
        "confirm_01",
        "confirm_02",
        "confirm_03",
        "confirm_04",
    ],
}


def density(vol, model=None):
    """Signed score for the calibrated Paris 4 foreground option."""
    if model is None:
        model = PARIS4
    if vol.ndim != 3 or vol.dtype not in (np.uint8, np.uint16):
        raise ValueError("expected native unsigned 8/16-bit CT")
    values = vol.astype("f") * (255.0 / float(np.iinfo(vol.dtype).max))
    coef = model["coefficients"]
    score = np.full(vol.shape, model["intercept"], "f")
    score += np.float32(coef["raw"]) * values
    for s in sorted({float(k[1:]) for k in coef if k != "raw"}):
        tag = str(s)
        t = gaussian_filter(values, s, mode="nearest")
        if "m" + tag in coef:
            score += np.float32(coef["m" + tag]) * t
        if "g" + tag in coef:
            a = np.zeros_like(t)
            for d in range(3):
                power = np.gradient(t, axis=d)
                np.square(power, out=power)
                a += power
            np.sqrt(a, out=a)
            score += np.float32(coef["g" + tag]) * a
            del power, a
        if "s" + tag in coef:
            a = gaussian_filter(np.square(values), s, mode="nearest")
            a -= t * t
            np.maximum(0.0, a, out=a)
            np.sqrt(a, out=a)
            score += np.float32(coef["s" + tag]) * a
            del a
        del t
    return score


def inferred_edges(cloud, frame, shape):
    """Indicators for centers inferred from one visible end of a truncated wall."""
    outside = (frame.points < 0) | (frame.points > np.asarray(shape) - 1)
    return outside.any(axis=1)


def _valid_centers(cloud, frame, shape):
    # For a partial interval the algorithm projects half a wall from
    # its observed edge. Only that ray axis may exit the scan, and only
    # within 3.7 * sqrt(1 + 2.2). These centers cannot be queried as CT.
    extension = np.eye(3, dtype=np.float32)[cloud.dir] * 6.62
    return bool(
        np.all(frame.points >= -extension)
        and np.all(frame.points <= np.asarray(shape) - 1 + extension)
    )


def paint(assign, foreground, q, base):
    """Zero is unassigned. All nonzero codes have the same rank origin."""
    if (
        assign.ndim != 3
        or foreground.shape != assign.shape
        or foreground.dtype != np.bool_
    ):
        raise ValueError("voxel map dimensions")
    if (
        q.ndim != 1
        or q.dtype.kind != "i"
        or not len(q)
        or assign.dtype.kind != "i"
        or not assign.size
    ):
        raise ValueError("signed center IDs and labels")
    if not (1 <= int(q.min()) - base <= int(q.max()) - base <= 65535):
        raise ValueError("label range")
    if assign.min() < -1 or assign.max() >= len(q):
        raise ValueError("invalid center")
    table = (q - base).astype("u2")
    out = table[assign]
    out[(assign < 0) | ~foreground] = 0
    return out


@dataclass
class Partition:
    cloud: Cloud
    frame: Map
    problem: Layers
    start: np.ndarray
    anchor: int
    rank: np.ndarray
    low: np.ndarray
    high: np.ndarray
    flow: np.ndarray
    stats: dict
    foreground: np.ndarray
    nearest: np.ndarray

    @property
    def base(self):
        # Allow single-step alternatives to introduce one new group on either end.
        return int(self.rank.min()) - 2

    def render(self, rank=None):
        return paint(
            self.nearest,
            self.foreground,
            self.rank if rank is None else rank,
            self.base,
        )

    def ambiguity(self):
        """Mark the material voxels touching an observation with tied optimal ranks."""
        return (
            self.foreground
            & (self.nearest >= 0)
            & (self.low != self.high)[self.nearest]
        )

    def margins(self):
        return Margins(self.problem, self.rank, self.flow)

    def certificate(self, path, origin, volume_digest):
        """Store sparse inputs and a conserved integral flow. The graph is reconstructed on load."""
        a, v = self.cloud, self.frame
        origin = origin_xyz(origin)
        with Path(path).open("xb") as f:
            np.savez_compressed(
                f,
                format=np.asarray("scrollphase/partition/1"),
                shape=self.foreground.shape,
                origin=origin,
                ray=a.ray,
                axis=a.dir,
                width=a.width,
                confidence=a.conf,
                points=v.points,
                normal=v.normal,
                coherence=v.coherence,
                direction=v.axis,
                extrapolated=inferred_edges(a, v, self.foreground.shape),
                init=self.start,
                anchor=self.anchor,
                rank=self.rank,
                low=self.low,
                high=self.high,
                flow=self.flow,
                ct=np.asarray(volume_digest),
                labels=digest(self.render()),
                pitch=float(self.stats["pitch"]),
                base=self.base,
            )
        return int(Path(path).stat().st_size)


def restore(path):
    """Check a sparse certificate. This checks graph optimality, not correspondence to the CT."""
    with np.load(path, allow_pickle=False) as d:
        if d["format"].item() != "scrollphase/partition/1":
            raise ValueError("certificate format")
        a = Cloud(d["ray"], d["axis"], d["width"], d["confidence"])
        v = Map(d["points"], d["normal"], d["coherence"], d["direction"])
        if (
            a.size > 2000000
            or v.points.shape != (a.size, 3)
            or v.normal.shape != v.points.shape
            or v.axis.shape != (3,)
        ):
            raise ValueError("sparse inputs")
        if any(
            t.shape != (a.size,) for t in (a.ray, a.dir, a.conf, a.width, v.coherence)
        ):
            raise ValueError("input length")
        if not all(
            np.isfinite(q).all()
            for q in (a.width, a.conf, v.normal, v.points, v.axis, v.coherence)
        ):
            raise ValueError("nonfinite values")
        shape = tuple(d["shape"].tolist())
        pitch = float(d["pitch"])
        if (
            len(shape) != 3
            or not all(type(n) is int and n > 0 for n in shape)
            or shape[0] * shape[1] * shape[2] > 512**3
            or not 4 <= pitch <= 64
            or a.size == 0
            or a.dir.dtype != np.int32
            or a.ray.dtype != np.int32
            or np.any(a.dir < 0)
            or np.any(a.dir > 2)
            or np.any(a.ray < 0)
            or np.any(a.ray[:-1] > a.ray[1:])
            or np.any(a.width <= 0)
            or np.any(a.conf <= 0)
            or np.any(a.conf > 1.001)
            or np.any(v.coherence <= 0)
            or np.any(v.coherence > 1.001)
            or not _valid_centers(a, v, shape)
            or not np.array_equal(d["extrapolated"], inferred_edges(a, v, shape))
            or np.any(np.abs(np.linalg.norm(v.normal, axis=1) - 1) > 0.0001)
            or abs(np.linalg.norm(v.axis) - 1) > 0.0001
        ):
            raise ValueError("invalid sparse geometry")
        p, init, idx = graph(a, v, pitch=pitch)
        rank, lo, hi, flow = d["rank"], d["low"], d["high"], d["flow"]
        if (
            not np.array_equal(init, d["init"])
            or idx != int(d["anchor"])
            or int(d["base"]) != int(rank.min()) - 2
        ):
            raise ValueError("initialization")
        x = [np.append(u, np.int32(0)) for u in (rank, lo, hi)]
        energy = verify(p, signed_graph(p), flow, *x, extrema=True)
        return dict(
            problem=p,
            rank=rank,
            low=lo,
            high=hi,
            flow=flow,
            energy=energy,
            base=int(d["base"]),
            frame=v,
            cloud=a,
            anchor=idx,
            init=init,
            ct=d["ct"].item(),
            labels=d["labels"].item(),
            shape=shape,
            pitch=pitch,
            origin=origin_xyz(d["origin"].tolist()),
            extrapolated=d["extrapolated"],
        )


def partition(vol, *, step=4, pitch=17.0, material="relative"):
    if material not in ("relative", "paris4"):
        raise ValueError("unknown material model")
    if not 4 <= pitch <= 64:
        raise ValueError("expected sheet spacing between 4 and 64 voxels")
    tic = perf_counter()
    a, v, x = measure(vol, step, blur=1.25, ratio=0.84, fill=True)
    build = perf_counter()
    p, start, k = graph(a, v, pitch=pitch)
    t = perf_counter()
    q, l, h, stats, flow = solve(p, start, witness=True)
    solved = perf_counter()
    if material == "relative":
        mask = x > 0.5
        del x
    else:
        del x
        mask = density(vol) > 0
    occupied = perf_counter()
    idx, dist = spread(vol.shape, v, a, k=1.3)
    del dist
    stats.update(
        measure_s=build - tic,
        graph_s=t - build,
        solve_s=solved - t,
        material_s=occupied - solved,
        spread_s=perf_counter() - occupied,
        step=step,
        pitch=pitch,
        material=material,
        anchor=k,
        extrapolated=int(inferred_edges(a, v, vol.shape).sum()),
        unresolved=int((l != h).sum()),
        free_boundaries=int(((l == p.lo) | (h == p.hi)).sum()) - 1,
        foreground=int(mask.sum()),
        unassigned=int((mask & (idx < 0)).sum()),
        fit_s=perf_counter() - tic,
    )
    return Partition(a, v, p, start, k, q, l, h, flow, stats, mask, idx)
