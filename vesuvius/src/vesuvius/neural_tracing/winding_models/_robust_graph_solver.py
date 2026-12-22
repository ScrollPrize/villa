"""Shared robust graph-offset solver for winding reconstruction."""

from __future__ import annotations

import numpy as np


def _mst_initial_offsets(
    nodes: int,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    target: np.ndarray,
    base_weight: np.ndarray,
) -> np.ndarray:
    """Propagate offsets along a maximum-weight spanning forest in O(E log E)."""
    parent = list(range(nodes))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    adj: list[list[tuple[int, float]]] = [[] for _ in range(nodes)]
    order = np.argsort(-base_weight, kind="mergesort")
    for idx in order:
        u = int(edge_u[idx])
        v = int(edge_v[idx])
        ru = _find(u)
        rv = _find(v)
        if ru == rv:
            continue
        parent[rv] = ru
        dt = float(target[idx])
        adj[u].append((v, dt))
        adj[v].append((u, -dt))

    x0 = np.zeros(nodes, dtype=np.float64)
    visited = np.zeros(nodes, dtype=bool)
    deg = np.bincount(edge_u, minlength=nodes) + np.bincount(edge_v, minlength=nodes)
    # Seed each connected component from its highest-degree node
    for start in np.argsort(-deg, kind="mergesort"):
        s = int(start)
        if visited[s] or not adj[s]:
            continue
        visited[s] = True
        stack = [s]
        while stack:
            u = stack.pop()
            xu = x0[u]
            for v, dt in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    x0[v] = xu + dt
                    stack.append(v)
    # Zero-mean each component slightly so prior regularization stays symmetric
    return x0


def solve_robust_graph_offsets(
    prior,
    edge_u,
    edge_v,
    edge_delta,
    edge_weight,
    *,
    iterations=5,
    huber=0.25,
    prior_weight=0.02,
    prior_huber=0.5,
    max_correction=4.0,
    maxiter=2000,
    rtol=1e-6,
    init_from_mst=False,
    error_context="graph offset",
):
    """Solve ``offset[v] - offset[u] = delta`` with matrix-free/sparse IRLS.

    Returns the solved offsets, their correction from ``prior``, final edge
    residuals, and per-node edge degree. Invalid edges are discarded.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import LinearOperator, cg

    prior = np.asarray(prior, dtype=np.float64)
    edge_u = np.asarray(edge_u, dtype=np.int64)
    edge_v = np.asarray(edge_v, dtype=np.int64)
    edge_delta = np.asarray(edge_delta, dtype=np.float64)
    base_weight = np.asarray(edge_weight, dtype=np.float64)
    nodes = len(prior)
    finite = (
        np.isfinite(edge_delta)
        & np.isfinite(base_weight)
        & (base_weight > 0)
        & (edge_u >= 0)
        & (edge_u < nodes)
        & (edge_v >= 0)
        & (edge_v < nodes)
        & (edge_u != edge_v)
    )
    edge_u, edge_v, edge_delta, base_weight = (
        value[finite] for value in (edge_u, edge_v, edge_delta, base_weight)
    )
    degree = np.bincount(edge_u, minlength=nodes) + np.bincount(edge_v, minlength=nodes)
    if not len(edge_u):
        return prior.copy(), np.zeros(nodes, dtype=np.float64), edge_delta, degree

    target = edge_delta - (prior[edge_v] - prior[edge_u])
    if init_from_mst or (float(prior_weight) <= 1e-4 and nodes > 256):
        correction = _mst_initial_offsets(nodes, edge_u, edge_v, target, base_weight)
        np.clip(correction, -float(max_correction), float(max_correction), out=correction)
        init_res = correction[edge_v] - correction[edge_u] - target
        robust_edge_weight = base_weight * np.minimum(
            1.0, float(huber) / np.maximum(np.abs(init_res), 1e-12)
        )
    else:
        correction = np.zeros(nodes, dtype=np.float64)
        robust_edge_weight = base_weight.copy()
    robust_prior_weight = np.full(nodes, float(prior_weight), dtype=np.float64)

    diag_idx = np.arange(nodes, dtype=np.int64)
    rows = np.concatenate((edge_u, edge_v, diag_idx))
    cols = np.concatenate((edge_v, edge_u, diag_idx))

    for _ in range(max(1, int(iterations))):
        diagonal = (
            np.bincount(edge_u, robust_edge_weight, minlength=nodes)
            + np.bincount(edge_v, robust_edge_weight, minlength=nodes)
            + robust_prior_weight
        )
        data = np.concatenate((-robust_edge_weight, -robust_edge_weight, diagonal))
        lap = coo_matrix((data, (rows, cols)), shape=(nodes, nodes)).tocsr()
        inv_diag = 1.0 / np.maximum(diagonal, 1e-12)
        preconditioner = LinearOperator(
            (nodes, nodes),
            matvec=lambda values, inv_d=inv_diag: values * inv_d,
            dtype=np.float64,
        )
        weighted_target = robust_edge_weight * target
        rhs = np.bincount(edge_v, weighted_target, minlength=nodes) - np.bincount(
            edge_u, weighted_target, minlength=nodes
        )
        correction, info = cg(
            lap,
            rhs,
            x0=correction,
            M=preconditioner,
            rtol=float(rtol),
            atol=1e-8,
            maxiter=int(maxiter),
        )
        if info < 0:  # pragma: no cover - scipy input/internal failure
            raise RuntimeError(f"{error_context} solve failed: cg={info}")
        np.clip(
            correction,
            -float(max_correction),
            float(max_correction),
            out=correction,
        )
        residual = correction[edge_v] - correction[edge_u] - target
        robust_edge_weight = base_weight * np.minimum(
            1.0, float(huber) / np.maximum(np.abs(residual), 1e-12)
        )
        robust_prior_weight = float(prior_weight) * np.minimum(
            1.0,
            float(prior_huber) / np.maximum(np.abs(correction), 1e-12),
        )

    solved = prior + correction
    residual = solved[edge_v] - solved[edge_u] - edge_delta
    return solved, correction, residual, degree
