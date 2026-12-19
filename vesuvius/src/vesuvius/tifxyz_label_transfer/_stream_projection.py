"""Optional CPU projection kernel for SurfaceMapper. No fast-math or nested threads."""
import numpy as np
from numba import njit


@njit(inline="always")
def _dot(a, b):
    # Follow NumPy's common three-wide float64 einsum reduction order.
    return (a[0]*b[0] + a[2]*b[2]) + a[1]*b[1]


@njit(inline="always")
def _sub(a, b):
    return a[0]-b[0], a[1]-b[1], a[2]-b[2]


@njit(inline="always")
def _step(a, t, b):
    return a[0]+t*b[0], a[1]+t*b[1], a[2]+t*b[2]


@njit
def _triangle(p, a, b, c):
    """Squared distance and weights. Keep AB, BC, CA, face tie priority."""
    best = np.inf
    weights = (0., 0., 0.)
    verts = (a, b, c)
    for i in range(3):
        start = verts[i]
        edge = _sub(verts[(i+1) % 3], start)
        length = _dot(edge, edge)
        t = 0.
        if length > 1e-20:
            t = min(1., max(0., _dot(_sub(p, start), edge)/length))
        diff = _sub(p, _step(start, t, edge))
        d = _dot(diff, diff)
        if d < best:
            best = d
            if i == 0:
                weights = (1.-t, t, 0.)
            elif i == 1:
                weights = (0., 1.-t, t)
            else:
                weights = (t, 0., 1.-t)
    ab, ac, ap = _sub(b,a), _sub(c,a), _sub(p,a)
    aa, bb, cc = _dot(ab,ab), _dot(ab,ac), _dot(ac,ac)
    da, db = _dot(ap,ab), _dot(ap,ac)
    det = aa*cc - bb*bb
    if abs(det) > 1e-20:
        v = (cc*da - bb*db)/det
        w = (aa*db - bb*da)/det
        u = 1.-v-w
        if min(u,v,w) >= 0.:
            diff = _sub(p, _step(_step(a,v,ab),w,ac))
            d = _dot(diff,diff)
            if d < best:
                return d, (u,v,w)
    return best, weights


@njit(inline="always")
def _xyz(x, y, z, r, c):
    return x[r,c], y[r,c], z[r,c]


@njit(nogil=True, cache=True)
def project(query, neighbors, valid_flat, valid, x, y, z, rows, cols, dist2):
    """Visit unique adjacent quads with O(k) scratch space per worker."""
    h, w = valid.shape
    cells = np.empty(4 * neighbors.shape[1], dtype=np.int64)
    for i in range(query.shape[0]):
        n = 0
        for j in range(neighbors.shape[1]):
            idx = neighbors[i,j]
            if idx >= valid_flat.size:
                continue
            flat = valid_flat[idx]
            vr, vc = flat // w, flat % w
            for r in range(max(0,vr-1), min(h-1,vr+1)):
                for c in range(max(0,vc-1), min(w-1,vc+1)):
                    key = r*w+c
                    # Sorted insertion preserves the reference's row-major ties.
                    pos = 0
                    while pos < n and cells[pos] < key:
                        pos += 1
                    if pos < n and cells[pos] == key:
                        continue
                    for m in range(n,pos,-1):
                        cells[m] = cells[m-1]
                    cells[pos] = key
                    n += 1
        p = query[i,0], query[i,1], query[i,2]
        for j in range(n):
            r, c = cells[j] // w, cells[j] % w
            if not (valid[r,c] and valid[r,c+1] and valid[r+1,c] and valid[r+1,c+1]):
                continue
            a = _xyz(x,y,z,r,c)
            b = _xyz(x,y,z,r,c+1)
            d = _xyz(x,y,z,r+1,c)
            e = _xyz(x,y,z,r+1,c+1)
            first, f = _triangle(p,a,b,d)
            second, s = _triangle(p,b,e,d)
            if second < first:
                if second < dist2[i]:
                    dist2[i] = second
                    rows[i], cols[i] = r+(s[1]+s[2]), c+(s[0]+s[1])
            elif first < dist2[i]:
                dist2[i] = first
                rows[i], cols[i] = r+f[2], c+f[1]
