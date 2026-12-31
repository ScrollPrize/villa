"""Linear winding IRLS in double precision with preconditioned CG run to convergence.

Single precision is not enough: with weakly attached groups next to strongly weighted ones the CG loses the
true residual and leaves those groups at arbitrary windings. Every round's CG therefore runs until its true
residual, per node, says no node is more than `cg_tolerance` windings from its linear solution; there is no
iteration limit."""
import time

import numpy as np
import torch


def round_components(x, component):
    """Historic component circular-phase removal, then nearest integer."""
    phase = np.arctan2(np.bincount(component, np.sin(2*np.pi*x)),
                       np.bincount(component, np.cos(2*np.pi*x))) / (2*np.pi)
    return np.rint(x-phase[component]).astype(np.int64)


def solve_l1(n, a, b, d, wt, prior, prior_w, dev='cuda', irls=15, cg_tolerance=1e-4, eps=0.05, log=print, ineq=None,
             ineq_up=0.0, check_every=100, stats=None):
    """min sum wt*|x_b - x_a - d| + prior_w*|x - prior|^2 via IRLS; CG on the GPU.
    Edges flagged in `ineq` are one-sided: cost wt*max(0, d - (x_b - x_a)) (step at least d).

    Each round's CG runs until converged, without an iteration limit: every `check_every` iterations it takes
    the true residual rhs - A x divided by the diagonal - the distance, in windings, one more Jacobi step
    would still move each node - and stops once no node is more than `cg_tolerance` from its solution. A
    weakly attached group the CG has not settled yet shows there while it vanishes in the residual norm. At
    each check the recurrence residual is replaced by the true one, so rounding cannot hold the CG short of
    the tolerance. `stats`, a dict, receives per round `node_update` (the final value), `cg_iterations` and
    `solution_range`, and their worst."""
    if not cg_tolerance > 0:raise ValueError('cg_tolerance must be positive')
    a = torch.from_numpy(a).long().to(dev); b = torch.from_numpy(b).long().to(dev)
    d = torch.from_numpy(d).double().to(dev); wt = torch.from_numpy(wt).double().to(dev)
    prior = torch.from_numpy(np.asarray(prior)).double().to(dev)
    pw = torch.from_numpy(np.broadcast_to(np.asarray(prior_w, dtype=np.float64), (n,)).copy()).to(dev)
    x = prior.clone()
    iq = torch.zeros_like(d, dtype=torch.bool) if ineq is None else torch.from_numpy(ineq).to(dev)
    residuals = []; ranges = []; iterations = []; started = time.monotonic()
    for it in range(irls + 1):
        r = x[b] - x[a] - d
        c = wt if it == 0 else wt / torch.clamp(r.abs(), min=eps)
        if it > 0:
            c = torch.where(iq & (r >= 0), c * ineq_up, c)
        def A(v):
            f = c * (v[b] - v[a])
            out = pw * v
            out.index_add_(0, b, f); out.index_add_(0, a, -f)
            return out
        rhs = pw * prior
        f = c * d
        rhs.index_add_(0, b, f); rhs.index_add_(0, a, -f)
        diag = pw.clone(); diag.index_add_(0, a, c); diag.index_add_(0, b, c)
        rr = rhs - A(x); zz = rr / diag; p = zz.clone(); rz = (rr * zz).sum(); done = 0
        while True:
            if done % check_every == 0:
                rr = rhs - A(x); zz = rr / diag
                reached = float(zz.abs().max())
                if not np.isfinite(reached):raise RuntimeError(f'IRLS round {it}: nonfinite CG residual after {done} iterations')
                if reached <= cg_tolerance:break
                rz = (rr * zz).sum()
            Ap = A(p); al = rz / (p * Ap).sum().clamp(min=1e-20)
            x = x + al * p; rr = rr - al * Ap; zz = rr / diag
            rzn = (rr * zz).sum(); p = zz + (rzn / rz) * p; rz = rzn; done += 1
        residuals.append(reached); ranges.append(float(x.max() - x.min())); iterations.append(done)
        if stats is not None:
            stats.update(node_update=list(residuals), solution_range=list(ranges), cg_iterations=list(iterations),
                         largest_node_update=max(residuals), largest_solution_range=max(ranges),
                         largest_cg_iterations=max(iterations), total_cg_iterations=sum(iterations))
        res = (x[b] - x[a] - d)
        res = torch.where(iq, torch.relu(-res), res.abs())
        log(f'  IRLS {it}/{irls} ({time.monotonic() - started:.0f} s): weighted L1 {float((wt * res).sum()):.0f}, '
            f'edges off by >0.5: {float((res > 0.5).double().mean()):.4f}, CG iterations {done}, '
            f'largest node update {reached:.1e}, solution range {ranges[-1]:.0f}')
    rr = x[b] - x[a] - d
    return x.cpu().numpy(), torch.where(iq, torch.relu(-rr), rr.abs()).cpu().numpy()
