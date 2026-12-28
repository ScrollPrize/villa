"""Blend packed sheet tiles one plane at a time, keeping both passes in tile order."""

import numpy as np
from numba import njit


@njit(nogil=True, cache=True)
def _select(u, q, nodes, wz, wy, wx, offset, labels, trust, peak, best):
    # Store only this plane's votes. The first maximum wins a tie.
    votes = np.empty((*nodes.shape, 2), dtype=np.float32)
    for y in range(nodes.shape[0]):
        wzy = wz * wy[y]
        for x in range(nodes.shape[1]):
            node = nodes[y, x]
            if node < 0:
                votes[y, x, 0] = votes[y, x, 1] = np.float32(0)
                continue
            idx = offset + node
            if idx < 0 or idx >= len(labels):
                raise IndexError("Sheet node outside the solved graph")
            phase = np.float32(u[y, x]) / np.float32(256)
            point = np.float32(labels[idx]) + (phase - np.rint(phase))
            quality = np.float32(q[y, x]) / np.float32(255)
            score = (wzy * wx[x] + np.float32(1e-4)) * (quality * quality) * max(trust[idx], np.float32(0.02))
            if score > best[y, x]:
                best[y, x] = score
                peak[y, x] = point
            votes[y, x, 0] = point
            votes[y, x, 1] = score
    return votes


@njit(nogil=True, cache=True)
def _accumulate(votes, peak, num, den):
    for y in range(peak.shape[0]):
        for x in range(peak.shape[1]):
            point = votes[y, x, 0]
            if abs(point - peak[y, x]) < np.float32(0.35):
                score = votes[y, x, 1]
                num[y, x] += point * score
                den[y, x] += score


def blend(tiles, shape, labels, trust):
    # Retain only packed tile data (five bytes per voxel), one output block,
    # and one plane of votes and accumulators. No worker-local tile cache.
    tiles = list(tiles)
    if labels.shape != trust.shape:
        raise ValueError("Mismatched node and trust arrays")
    for spans, data, tapers, _ in tiles:
        # Validate before entering the JIT loops, which omit bounds checks.
        crop = tuple(s.stop - s.start for s in spans)
        if any(a.shape != crop for a in data) or crop != tuple(len(w) for w in tapers):
            raise ValueError("Mismatched sheet tile and taper shapes")
        if any(s.start < 0 or s.stop > d for s, d in zip(spans, shape)):
            raise ValueError("Sheet tile outside output block")
    out = np.empty(shape, dtype=np.float32)
    peak, best, den = np.empty((3, *shape[1:]), dtype=np.float32)
    for z, num in enumerate(out):
        peak.fill(0)
        best.fill(0)
        den.fill(0)
        num.fill(0)
        active = []
        for (sz, sy, sx), (u, q, nodes), (wz, wy, wx), offset in tiles:
            if sz.start <= z < sz.stop:
                i = z - sz.start
                votes = _select(u[i], q[i], nodes[i], wz[i], wy, wx, offset, labels, trust, peak[sy, sx], best[sy, sx])
                active.append((sy, sx, votes))
        for sy, sx, votes in active:
            _accumulate(votes, peak[sy, sx], num[sy, sx], den[sy, sx])
        num[:] = np.where(den > 0, num / np.maximum(den, 1e-8), 0.0)
    return out
