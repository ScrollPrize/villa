"""Exact interval-valued solutions of a bounded L1 offset graph, by circulation."""

import ctypes as C
from functools import lru_cache
from time import perf_counter

import numpy as np

from .native import library


@lru_cache(maxsize=1)
def backend():
    f = library().sp_prices
    f.argtypes = [C.c_int] * 2 + [C.c_void_p] * 11
    f.restype = C.c_int
    return f


def signed_graph(problem):
    n = problem.n
    root = np.full(n, n, "i4")
    sites = np.arange(n, dtype="i4")
    edges = problem.edges
    capacity = 1 + 2 * sum(int(e.w.sum()) for e in edges)
    if capacity > 2**58:
        raise ValueError("capacity")
    hard = [(j, i) for i, j in problem.order]
    t = sum(len(i) for i, j in hard)
    a = np.concatenate([e.i for e in edges] + [i for i, j in hard] + [root, sites])
    b = np.concatenate([e.j for e in edges] + [j for i, j in hard] + [sites, root])
    cost = np.concatenate(
        [e.m for e in edges] + [np.zeros(t, "i4"), problem.hi, -problem.lo]
    )
    forward = np.concatenate(
        [e.w for e in edges] + [np.full(t + 2 * n, capacity, np.int64)]
    )
    backward = forward.copy()
    backward[-(t + 2 * n) :] = 0
    return a, b, cost, forward, backward


def _extreme(data, flow, q, *, top):
    """Every node must be pinned to the gauge by tight residual inequalities.

    If f < u then x[j] − x[i] <= cost. At an upper extremum the
    equality x[j] = x[i] + cost pins j from above once i is pinned.
    At the lower extremum it pins i from below once j is pinned.
    A missing path would let all unreached nodes move one step together.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order

    i, j, c, u, b = data
    tight = c + q[i] == q[j]
    left = tight & (flow < u)
    right = tight & (flow > -b)
    src = np.r_[i[left], j[right]]
    dst = np.r_[j[left], i[right]]
    if not top:
        src, dst = dst, src
    g = csr_matrix((np.ones(len(src), bool), (src, dst)), shape=(len(q), len(q)))
    reach = breadth_first_order(g, len(q) - 1, directed=True, return_predecessors=False)
    if len(reach) != len(q):
        raise ValueError(
            "incomplete upper envelope" if top else "incomplete lower envelope"
        )


def verify(p, data, flow, r, lo, hi, *, extrema=False):
    """Recompute feasibility, conservation, complementary slackness and equality."""
    n = p.n
    i, j, m, u, b = data
    if (
        flow.shape != u.shape
        or flow.dtype != np.int64
        or np.any(flow > u)
        or np.any(flow < -b)
    ):
        raise ValueError("bad flow")
    if any(
        x.shape != (n + 1,) or x[-1] != 0 or x.dtype != np.int32 for x in (r, lo, hi)
    ):
        raise ValueError("bad potential")
    if np.any(lo > r) or np.any(hi < r):
        raise ValueError("bad bounds")
    if int(np.max(np.abs(flow))) * (len(i) + 1) > 1 << 61:
        z = np.zeros(n + 1, object)
    else:
        z = np.zeros(n + 1, np.int64)
    np.add.at(z, i, -flow)
    np.add.at(z, j, flow)
    if np.any(z):
        raise ValueError("unbalanced circulation")
    amount = p.energy(r[:-1])
    for q in (lo, r, hi):
        if p.energy(q[:-1]) != amount:
            raise ValueError("energy")
        slack = m + q[i] - q[j]
        if np.any((slack < 0) & (flow < u)) or np.any((slack > 0) & (flow > -b)):
            raise ValueError("violated slackness")
    if int(np.abs(m).max()) * int(np.max(np.abs(flow))) * len(m) > 1 << 61:
        dual = -sum(int(f) * int(c) for f, c in zip(flow, m))
    else:
        dual = -int(np.dot(flow, m.astype("i8")))
    if dual != amount:
        raise ValueError("primal dual gap")
    if extrema:
        _extreme(data, flow, lo, top=False)
        _extreme(data, flow, hi, top=True)
    return amount


def solve(p, r, witness=False):
    """Solve and verify the primal, dual and optimal interval. Return the flow on request."""
    tic = perf_counter()
    start = np.r_[p.validate(r), np.int32(0)].astype("i4")
    data = signed_graph(p)
    n = p.n
    m = len(data[0])
    if n >= 100000000 or m > 900000000:
        raise ValueError("size")
    result, low, high = (np.empty(n + 1, "i4") for _ in range(3))
    flow = np.empty(m, "i8")
    stats = np.zeros(4, "i8")
    t = perf_counter()
    status = backend()(
        n + 1,
        m,
        *(v.ctypes.data for v in (*data, start, result, low, high, flow, stats)),
    )
    if status != 0:
        raise RuntimeError(f"integer circulation status {status}")
    cost_time = perf_counter() - t
    amount = verify(p, data, flow, result, low, high)
    metrics = dict(
        initial=p.energy(r),
        energy=amount,
        dual=amount,
        nodes=n,
        edges=sum(len(e.i) for e in p.edges),
        rounds=int(stats[0]),
        paths=int(stats[1]),
        adoptions=int(stats[2]),
        scans=int(stats[3]),
        kernel=cost_time,
        seconds=perf_counter() - tic,
    )
    response = (result[:-1], low[:-1], high[:-1], metrics)
    return (*response, flow) if witness else response
