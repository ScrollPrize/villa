"""seat_check.py (standalone version: https://github.com/EconLearn/seatcheck): does a feature seen on a surface render really sit on that sheet, how far is it from the sheet's real
edge, and which wrap's voxels does the render slab sample there?

Works on any tifxyz surface (x/y/z.tif + meta.json; invalid nodes z <= 0 or non-finite) and its render, for features given
as a render pixel, a render box, or a mask image the size of the render.

  python seat_check.py --seg DIR [--neighbours DIR ...] (--px U,V ... | --box U0,V0,U1,V1 ... | --node R,C ... | --mask PNG) --out OUT
            [--voxel-um 7.91] [--disc-mm 1.0] [--slab 8] [--render-scale S]

Per feature it reports (seat.csv / seat.md, one row per feature; figure seat_<i>.png):
  on_mesh      : is the feature's centre on a valid node of this surface.
  edge_mm      : distance from the feature to the surface's true edge = the nearest invalid node OR the end of the array
                 (resolution: one node step, ~0.16 mm at 20 vx nodes and 8 um voxels).
                 (scipy's distance_transform_edt only measures distance to zeros inside the array: on a grid that is valid up
                 to its border it reports "far from any edge" right at the border. seatcheck pads the mask with one invalid
                 ring, so the array border counts as edge. `edge_mm_unpadded` is the naive value, for comparison.)
  seat_pct     : share of the feature region (a disc of --disc-mm radius for a pixel, the box / mask itself otherwise) that
                 lies on valid nodes of this surface.
  per neighbour: the signed offset (vx, + = along this surface's normal) of the nearest neighbour point, median over the
                 region, and the share of the region where that neighbour lies inside the render slab: |offset| <= --slab
                 AND on the node's normal ray (sideways distance <= half a node step; a sheet that ends beside the feature
                 is not sampled by the render there).
  verdict      : OFF_MESH (centre not on the surface) / EDGE (the region runs off the surface: seat < 100 %) /
                 CONTACT (a neighbour within 4 vx over >= half the region: the two traces share voxels, the render cannot
                 tell them apart) / SHARED (a neighbour inside the slab over >= half the region: the render mixes two wraps) /
                 SEATED (on the surface, fully seated, no neighbour inside the slab over half the region).

Render pixel <-> node: a tifxyz render has one pixel per voxel step along the surface, i.e. 1/scale pixels per grid node
(scale from meta.json, e.g. 0.05 -> 20 px per node). Pixel (u, v) = (column, row) of the render -> node (v * scale, u * scale).
Pass --render-scale to override.
"""
import argparse, csv, json, os, numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, zoom, map_coordinates
from scipy.spatial import cKDTree

CONTACT_VX = 4.0

# ---------------------------------------------------------------- mesh helpers (same conventions as ghostkit)
def load(d):
    G = np.stack([np.array(Image.open(os.path.join(d, f'{c}.tif'))).astype(np.float64) for c in 'xyz'], -1)
    V = (G[..., 2] > 0) & np.isfinite(G).all(-1)
    return G, V

def meta(d):
    p = os.path.join(d, 'meta.json')
    return json.load(open(p)) if os.path.exists(p) else {}

def normals(G):
    n = np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0)); return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)

def node_spacing(G, V):
    """Measured median 3D step between neighbouring valid nodes, (along columns, along rows), in voxels."""
    dx = np.linalg.norm(np.diff(G, axis=1), axis=-1)[V[:, 1:] & V[:, :-1]]; dy = np.linalg.norm(np.diff(G, axis=0), axis=-1)[V[1:] & V[:-1]]
    return float(np.median(dx)), float(np.median(dy))

def densify(G, V, k=4):
    """Points of the surface at 1/k node steps: every valid node, plus bilinear points inside each grid cell whose four
    corners are all valid (no interpolation with invalid nodes, so no stray points at the rim; independent of cropping).
    Returns points (n, 3) float32 and their fractional (row, col)."""
    pts, rcs = [G[V].astype(np.float32)], [np.argwhere(V).astype(np.float32)]
    cell = V[:-1, :-1] & V[1:, :-1] & V[:-1, 1:] & V[1:, 1:]
    ci = np.argwhere(cell)
    if len(ci):
        a, b = G[:-1, :-1][cell].astype(np.float32), G[1:, :-1][cell].astype(np.float32)
        c, d = G[:-1, 1:][cell].astype(np.float32), G[1:, 1:][cell].astype(np.float32)
        for i in range(k):
            for j in range(k):
                if i == 0 and j == 0: continue                     # the node itself is already in
                u, v = i / k, j / k                                # u along rows, v along columns
                pts.append((1 - u) * (1 - v) * a + u * (1 - v) * b + (1 - u) * v * c + u * v * d)
                rcs.append(ci.astype(np.float32) + (u, v))
    # cell edges on the rim (both ends valid, cell not fully valid) are covered along their line
    for axis in (0, 1):
        e = (V[:-1, :] & V[1:, :]) if axis == 0 else (V[:, :-1] & V[:, 1:])
        full = np.zeros_like(e)
        if axis == 0:
            full[:, :-1] |= cell; full[:, 1:] |= cell
        else:
            full[:-1, :] |= cell; full[1:, :] |= cell
        e &= ~full
        ei = np.argwhere(e)
        if not len(ei): continue
        p0 = G[ei[:, 0], ei[:, 1]].astype(np.float32)
        p1 = G[ei[:, 0] + (axis == 0), ei[:, 1] + (axis == 1)].astype(np.float32)
        for i in range(1, k):
            t = i / k
            pts.append((1 - t) * p0 + t * p1); rcs.append(ei.astype(np.float32) + ((t, 0) if axis == 0 else (0, t)))
    return np.concatenate(pts), np.concatenate(rcs)

def dense_tree(G, V, k=4, lo=None, hi=None):
    """KD-tree of the surface densified k x (see densify), optionally only the part inside the 3D box [lo, hi] (plus one
    node of margin in the grid), which keeps memory small for big neighbours. Returns tree, points, their (row, col)."""
    r0 = c0 = 0
    if lo is not None:
        inb = V & np.all((G >= lo) & (G <= hi), axis=-1)
        rows, cols = np.where(inb.any(1))[0], np.where(inb.any(0))[0]
        if not len(rows): return cKDTree(np.full((1, 3), 1e12)), np.full((1, 3), 1e12, np.float32), np.zeros((1, 2))
        r0, r1 = max(rows[0] - 1, 0), min(rows[-1] + 2, V.shape[0]); c0, c1 = max(cols[0] - 1, 0), min(cols[-1] + 2, V.shape[1])
        G, V = G[r0:r1, c0:c1], V[r0:r1, c0:c1]
    P, RC = densify(G, V, k)
    if not len(P): return cKDTree(np.full((1, 3), 1e12)), np.full((1, 3), 1e12, np.float32), np.zeros((1, 2))
    return cKDTree(P), P, RC + (r0, c0)

def _closest_on_triangles(P, A, B, C):
    """Closest point to P on triangle ABC, row-wise (Ericson, Real-Time Collision Detection 5.1.5). Returns the point and its
    barycentric weights (wa, wb, wc)."""
    ab, ac = B - A, C - A; ap, bp, cp = P - A, P - B, P - C
    dot = lambda u, v: np.einsum('...i,...i->...', u, v)
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc; den = np.where(np.abs(den) > 1e-12, den, 1e-12)
    W = np.stack([1 - (vb + vc) / den, vb / den, vc / den], -1)             # interior (the default)
    done = np.zeros(d1.shape, bool)
    def put(m, wa, wb, wc):
        nonlocal done
        m = m & ~done; W[m] = np.stack([wa, wb, wc], -1)[m]; done |= m
    one, zero = np.ones_like(d1), np.zeros_like(d1)
    put((d1 <= 0) & (d2 <= 0), one, zero, zero)                                                    # vertex A
    put((d3 >= 0) & (d4 <= d3), zero, one, zero)                                                   # vertex B
    t = d1 / np.where(d1 - d3 != 0, d1 - d3, 1); put((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1 - t, t, zero)   # edge AB
    put((d6 >= 0) & (d5 <= d6), zero, zero, one)                                                   # vertex C
    t = d2 / np.where(d2 - d6 != 0, d2 - d6, 1); put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1 - t, zero, t)   # edge AC
    e1, e2 = d4 - d3, d5 - d6; t = e1 / np.where(e1 + e2 != 0, e1 + e2, 1)
    put((va <= 0) & (e1 >= 0) & (e2 >= 0), zero, 1 - t, t)                                          # edge BC
    X = W[..., :1] * A + W[..., 1:2] * B + W[..., 2:] * C
    return X, W

class Surface:
    """A tifxyz surface as a triangle mesh, for EXACT point-to-surface distances (no densifying).

    Each grid cell with 4 valid corners is two triangles; a cell with 3 valid corners is the one triangle they span. Triangles
    with an edge longer than `tear` x the measured node step span a mesh tear and are dropped. A valid node with no triangle
    counts as a point. query(P) checks every triangle that touches one of the k nearest valid nodes.
    Returns (distance, closest point xyz, fractional grid (row, col) of that point)."""
    def __init__(self, G, V, k=8, tear=2.0):
        self.G, self.V, self.k = G, V, k
        rc = np.argwhere(V); self.rc = rc.astype(np.float64); self.X = G[V].astype(np.float64)
        I = np.full(V.shape, -1, np.int64); I[V] = np.arange(len(rc))
        a, b, c, d = I[:-1, :-1], I[:-1, 1:], I[1:, :-1], I[1:, 1:]
        va, vb, vc, vd = a >= 0, b >= 0, c >= 0, d >= 0
        T = []
        full = va & vb & vc & vd
        T += [np.stack([a[full], b[full], d[full]], -1), np.stack([a[full], d[full], c[full]], -1)]
        for m, tri in (((~va) & vb & vc & vd, (b, d, c)), (va & (~vb) & vc & vd, (a, d, c)),
                       (va & vb & (~vc) & vd, (a, b, d)), (va & vb & vc & (~vd), (a, b, c))):
            T.append(np.stack([t[m] for t in tri], -1))
        T = np.concatenate(T).reshape(-1, 3)
        if len(T):                                  # a cell spanning a mesh tear is not surface: drop triangles with an edge > tear x node step
            step = max(node_spacing(G, V)) if (V[:, 1:] & V[:, :-1]).any() and (V[1:] & V[:-1]).any() else np.inf
            E = np.stack([np.linalg.norm(self.X[T[:, i]] - self.X[T[:, (i + 1) % 3]], axis=-1) for i in range(3)], -1).max(-1)
            T = T[E <= tear * step]
        self.T = T
        node, tri = self.T.ravel(), np.repeat(np.arange(len(self.T)), 3)         # incident triangles per node, padded with -1
        o = np.argsort(node, kind='stable'); node, tri = node[o], tri[o]
        start = np.searchsorted(node, np.arange(len(rc))); slot = np.arange(len(node)) - start[node]
        self.inc = np.full((len(rc), max(int(slot.max()) + 1, 1) if len(node) else 1), -1, np.int64); self.inc[node, slot] = tri
        self.tree = cKDTree(self.X)
    def query(self, P, chunk=4000):
        P = np.asarray(P, np.float64); single = P.ndim == 1; P = P.reshape(-1, 3)
        if not len(P): return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 2))
        k = min(self.k, len(self.X)); dn, jn = self.tree.query(P, k=k)
        dn, jn = dn.reshape(len(P), -1), jn.reshape(len(P), -1)
        D, X, RC = dn[:, 0].copy(), self.X[jn[:, 0]].copy(), self.rc[jn[:, 0]].copy()      # nearest node (exact for isolated nodes)
        for s in range(0, len(P), chunk):
            e = min(s + chunk, len(P)); cand = self.inc[jn[s:e]].reshape(e - s, -1)
            ok = cand >= 0
            if not ok.any(): continue
            tri = self.T[np.where(ok, cand, 0)]                                       # (n, m, 3) node indices
            Q, W = _closest_on_triangles(P[s:e, None, :], self.X[tri[..., 0]], self.X[tri[..., 1]], self.X[tri[..., 2]])
            dist = np.where(ok, np.linalg.norm(Q - P[s:e, None, :], axis=-1), np.inf)
            i = np.argmin(dist, 1); r = np.arange(e - s); best = dist[r, i]; b = best < D[s:e]
            D[s:e][b] = best[b]; X[s:e][b] = Q[r, i][b]
            rcb = np.einsum('nj,njk->nk', W[r, i], self.rc[tri[r, i]]); RC[s:e][b] = rcb[b]
        return (D[0], X[0], RC[0]) if single else (D, X, RC)

def surface_tree(G, V, lo=None, hi=None):
    """Exact-distance Surface of a neighbour, optionally only the part inside the 3D box [lo, hi] (plus one node of margin in
    the grid), which keeps memory small for big neighbours. Its query returns grid (row, col) in the full grid."""
    r0 = c0 = 0
    if lo is not None:
        inb = V & np.all((G >= lo) & (G <= hi), axis=-1)
        rows, cols = np.where(inb.any(1))[0], np.where(inb.any(0))[0]
        if not len(rows): G, V = np.full((1, 1, 3), 1e12), np.ones((1, 1), bool)       # nothing near: one far-away point
        else:
            r0, r1 = max(rows[0] - 1, 0), min(rows[-1] + 2, V.shape[0]); c0, c1 = max(cols[0] - 1, 0), min(cols[-1] + 2, V.shape[1])
            G, V = G[r0:r1, c0:c1], V[r0:r1, c0:c1]
    if not V.any(): G, V = np.full((1, 1, 3), 1e12), np.ones((1, 1), bool)
    S = Surface(G, V); S.rc = S.rc + (r0, c0)
    return S

def load_render(path):
    """Render / prediction image as float 0-1 (uint8 / uint16 scaled by their range; float kept)."""
    a = np.array(Image.open(path))
    if a.ndim == 3: a = a[..., :3].mean(-1)
    if a.dtype == np.uint8: return a.astype(np.float32) / 255
    if a.dtype == np.uint16: return a.astype(np.float32) / 65535
    return a.astype(np.float32)

def check_frame(img, grid_shape, scale, what, allow=False):
    """A render made on this grid has (grid size / scale) pixels, +-1 px of rounding. Anything else means the render was
    made on another mesh or at another scale: refuse (or warn with allow=True)."""
    want = (grid_shape[0] / scale, grid_shape[1] / scale)
    bad = [abs(img.shape[i] - want[i]) > max(2.0, 0.01 * want[i]) for i in (0, 1)]
    if any(bad):
        msg = (f'{what}: render is {img.shape[1]} x {img.shape[0]} px, but the mesh grid {grid_shape[1]} x {grid_shape[0]} at '
               f'--render-scale {scale:g} implies {want[1]:.0f} x {want[0]:.0f}. Wrong mesh, wrong volume or wrong --render-scale?')
        if not allow: raise SystemExit(msg + ' (pass --allow-size-mismatch to run anyway)')
        print('WARNING ' + msg, file=__import__('sys').stderr)
        return False
    return True

def sample_render(img, rc, scale):
    """Bilinear render value at fractional grid nodes rc (n, 2) -> pixel (row / scale, col / scale)."""
    return map_coordinates(img, [rc[:, 0] / scale, rc[:, 1] / scale], order=1, mode='constant', cval=np.nan)

# ---------------------------------------------------------------- the three measurements
def px_to_node(u, v, scale):
    """Render pixel (u = column, v = row) -> fractional grid node (row, col)."""
    return v * scale, u * scale

def edge_distance_nodes(V, sampling=(1.0, 1.0), pad=True):
    """Per node: distance to the nearest invalid node, in units of `sampling` (row step, col step).
    pad=True counts the array border as edge (one invalid ring around the grid); pad=False is the naive EDT."""
    if pad:
        W = np.pad(V, 1, constant_values=False)
        return distance_transform_edt(W, sampling=sampling)[1:-1, 1:-1]
    if V.all():   # scipy has no zero to measure to: every node is "infinitely" far from an edge
        return np.full(V.shape, np.inf)
    return distance_transform_edt(V, sampling=sampling)

def disc_region(shape, rc, radius_nodes_rc):
    """Boolean region of nodes within an ellipse (radius in rows, cols) around rc. Also returns the share of the
    disc that falls outside the array (those nodes are not on the surface)."""
    rr, rc_ = radius_nodes_rc
    r0, c0 = rc
    R0, R1 = int(np.floor(r0 - rr)), int(np.ceil(r0 + rr)); C0, C1 = int(np.floor(c0 - rc_)), int(np.ceil(c0 + rc_))
    r, c = np.mgrid[R0:R1 + 1, C0:C1 + 1]
    inside = ((r - r0) / rr) ** 2 + ((c - c0) / rc_) ** 2 <= 1.0
    r, c = r[inside], c[inside]
    inarr = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    M = np.zeros(shape, bool); M[r[inarr], c[inarr]] = True
    return M, int(inside.sum()), int(inarr.sum())

def neighbour_offsets(G, V, N, region, tree, with_index=False):
    """Signed offset (vx, + along this surface's normal) from each region node to the nearest point of the neighbour surface
    (exact, see Surface). with_index also returns that point's (row, col) in the neighbour grid."""
    idx = np.argwhere(region & V)
    if not len(idx): return (np.array([]), np.array([]), np.array([], int)) if with_index else (np.array([]), np.array([]))
    P = G[idx[:, 0], idx[:, 1]]; n = N[idx[:, 0], idx[:, 1]]
    d, X, rc = tree.query(P)
    s = np.einsum('ij,ij->i', X - P, n)
    return (d, s, rc) if with_index else (d, s)

def seat_feature(G, V, region, n_total, rc, um, sampling, trees, names, slab=8.0, N=None, E=None, E0=None,
                 render=None, nb_renders=None, scale=0.05, contact=CONTACT_VX):
    """All per-feature numbers for a region (bool mask) whose nominal size is n_total nodes (incl. off-array ones)."""
    N = normals(G) if N is None else N
    r, c = int(round(rc[0])), int(round(rc[1]))
    inarr = 0 <= r < V.shape[0] and 0 <= c < V.shape[1]
    on = bool(inarr and V[r, c])
    E = edge_distance_nodes(V, sampling, pad=True) if E is None else E
    E0 = edge_distance_nodes(V, sampling, pad=False) if E0 is None else E0
    vx_mm = um * 1e-3
    reg_valid = region & V
    edge = float(E[reg_valid].min()) * vx_mm if reg_valid.any() else 0.0
    edge0 = float(E0[reg_valid].min()) * vx_mm if reg_valid.any() else 0.0
    ctr_edge = float(E[r, c]) * vx_mm if on else 0.0
    ctr_edge0 = float(E0[r, c]) * vx_mm if on else 0.0
    seat = 100.0 * reg_valid.sum() / max(n_total, 1)
    lat_tol = 0.5 * min(sampling)                               # a neighbour point counts as on the ray within half a node step
    row = dict(on_mesh=on, centre_row=round(rc[0], 1), centre_col=round(rc[1], 1),
               centre_edge_vx=(round(float(E[r, c]), 2) if on else 0.0), centre_edge_mm=round(ctr_edge, 3),
               centre_edge_mm_unpadded=(round(ctr_edge0, 3) if np.isfinite(ctr_edge0) else 'inf'),
               region_edge_mm=round(edge, 3), region_edge_mm_unpadded=(round(edge0, 3) if np.isfinite(edge0) else 'inf'),
               seat_pct=round(float(seat), 1), region_nodes=int(n_total))
    if render is not None:
        rv = sample_render(render, np.argwhere(reg_valid).astype(float), scale)
        row['render_mean'] = round(float(np.nanmean(rv)), 3) if np.isfinite(rv).any() else ''
    worst, verdict_nb = None, ''
    for name, tree in zip(names, trees):
        d, s, j = neighbour_offsets(G, V, N, region, tree, with_index=True)
        if not len(d):
            row[f'{name}:median_offset_vx'] = ''; row[f'{name}:in_slab_pct'] = ''; row[f'{name}:contact_pct'] = ''; continue
        lat = np.sqrt(np.maximum(d * d - s * s, 0))             # sideways distance from this node's normal ray
        inslab = (np.abs(s) <= slab) & (lat <= lat_tol)
        ins = float(np.mean(inslab) * 100); con = float(np.mean(d <= contact) * 100)
        nbr = (nb_renders or {}).get(name)
        if nbr is not None:                                       # echo: the neighbour's own render at the same 3D spot
            ev = sample_render(nbr, j[inslab], scale) if inslab.any() else np.array([])
            row[f'{name}:echo'] = round(float(np.nanmean(ev)), 3) if np.isfinite(ev).any() else ''
            ea = sample_render(nbr, j, scale)                        # control: nearest neighbour point, any distance
            row[f'{name}:echo_nearest'] = round(float(np.nanmean(ea)), 3) if np.isfinite(ea).any() else ''
        row[f'{name}:median_offset_vx'] = round(float(np.median(s)), 1); row[f'{name}:in_slab_pct'] = round(ins, 1); row[f'{name}:contact_pct'] = round(con, 1)
        key = (con >= 50, ins >= 50, ins)
        if worst is None or key > worst[0]: worst = (key, name)
    if not on: v = 'OFF_MESH'
    elif worst and worst[0][0]: v, verdict_nb = 'CONTACT', worst[1]
    elif worst and worst[0][1]: v, verdict_nb = 'SHARED', worst[1]
    elif seat < 99.95: v = 'EDGE'
    else: v = 'SEATED'
    row['verdict'] = v; row['with'] = verdict_nb
    row['edge_too'] = bool(on and seat < 99.95 and v != 'EDGE')        # CONTACT / SHARED that also runs off the surface
    return row

# ---------------------------------------------------------------- CLI
def _ints(s): return [float(x) for x in s.split(',')]

def run(seg, neighbours, out, px=(), boxes=(), mask=None, voxel_um=None, disc_mm=1.0, slab=8.0, render_scale=None, figure=True, nodes=(),
        render=None, neighbour_renders=(), mask_threshold=None, mask_components=False, min_nodes=4, slab_um=None, contact_um=None,
        allow_size_mismatch=False, densify=4):
    os.makedirs(out, exist_ok=True)
    G, V = load(seg); m = meta(seg)
    scale = render_scale or (m.get('scale') or [None])[0]
    if not scale:
        scale = 0.05
        if px or boxes or mask or render: print('WARNING meta.json has no scale: assuming 0.05 (20 render px per node); pass --render-scale', file=__import__('sys').stderr)
    um = voxel_um or m.get('voxelsize') or m.get('voxel_size_um') or m.get('voxel_um')
    if not um: raise SystemExit('voxel size unknown: pass --voxel-um (e.g. 7.91, 8.64, 9.362)')
    um = float(um)
    if slab_um is not None: slab = slab_um / um                 # physical thresholds: the same size on any volume
    contact = contact_um / um if contact_um is not None else CONTACT_VX
    sc, sr = node_spacing(G, V); sampling = (sr, sc)          # vx per node step along rows, cols
    N = normals(G)
    names = [os.path.basename(os.path.normpath(n)) for n in neighbours]
    R_img = load_render(render) if render else None
    NR = {nm: load_render(p) for nm, p in zip(names, neighbour_renders)} if neighbour_renders else {}
    if R_img is not None: check_frame(R_img, V.shape, scale, render, allow_size_mismatch)
    for nm, nbdir in zip(names, neighbours):
        if nm in NR:
            check_frame(NR[nm], load(nbdir)[1].shape, scale, nm + ' render', allow_size_mismatch)
    feats = []
    rad = disc_mm * 1e3 / um                                   # disc radius in vx
    for (u, v) in px:
        rc = px_to_node(u, v, scale)
        reg, ntot, _ = disc_region(V.shape, rc, (rad / sr, rad / sc))
        feats.append((f'px {u:g},{v:g}', rc, reg, ntot))
    for (rr_, cc_) in nodes:
        reg, ntot, _ = disc_region(V.shape, (rr_, cc_), (rad / sr, rad / sc))
        feats.append((f'node {rr_:g},{cc_:g}', (rr_, cc_), reg, ntot))
    for (u0, v0, u1, v1) in boxes:
        a, b = px_to_node(min(u0, u1), min(v0, v1), scale), px_to_node(max(u0, u1), max(v0, v1), scale)
        r, c = np.mgrid[int(np.floor(a[0])):int(np.ceil(b[0])) + 1, int(np.floor(a[1])):int(np.ceil(b[1])) + 1]
        inarr = (r >= 0) & (r < V.shape[0]) & (c >= 0) & (c < V.shape[1])
        reg = np.zeros(V.shape, bool); reg[r[inarr], c[inarr]] = True
        feats.append((f'box {u0:g},{v0:g},{u1:g},{v1:g}', ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), reg, int(r.size)))
    if mask or (mask_threshold is not None and R_img is not None):
        M = (np.array(Image.open(mask).convert('L')) > 127) if mask else (R_img >= mask_threshold)
        lab0 = os.path.basename(mask) if mask else f'render>={mask_threshold:g}'
        node_h, node_w = V.shape
        Ms = map_coordinates(M.astype(float), np.mgrid[0:node_h, 0:node_w] / scale, order=0, mode='constant') > 0.5
        if mask_components:
            from scipy.ndimage import label
            L, n = label(Ms, structure=np.ones((3, 3)))
            for k in range(1, n + 1):
                Mk = L == k
                if Mk.sum() >= min_nodes:
                    idx = np.argwhere(Mk); feats.append((f'{lab0} #{k}', tuple(idx.mean(0)), Mk, int(Mk.sum())))
        else:
            idx = np.argwhere(Ms)
            if len(idx): feats.append((f'mask {lab0}', tuple(idx.mean(0)), Ms, int(Ms.sum())))
    E, E0 = edge_distance_nodes(V, sampling, True), edge_distance_nodes(V, sampling, False)
    # neighbours are only needed near the features (incl. the +-3 mm figure window): crop them to that 3D box
    allreg = np.zeros(V.shape, bool)
    for (_, rc_, reg_, _) in feats:
        allreg |= reg_
        if figure:
            hr, hc = int(3e3 / um / sr) + 2, int(3e3 / um / sc) + 2; r_, c_ = int(round(rc_[0])), int(round(rc_[1]))
            allreg[max(r_ - hr, 0):max(r_ + hr + 1, 0), max(c_ - hc, 0):max(c_ + hc + 1, 0)] = True
    allreg &= V
    if allreg.any():
        margin = max(4 * slab, 50.0)
        lo, hi = G[allreg].min(0) - margin, G[allreg].max(0) + margin
    else:
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    trees = [surface_tree(*load(n), lo=lo, hi=hi) for n in neighbours]
    rows = []
    for i, (lab, rc, reg, ntot) in enumerate(feats):
        row = dict(feature=lab, **seat_feature(G, V, reg, ntot, rc, um, sampling, trees, names, slab, N, E, E0, R_img, NR, scale, contact))
        rows.append(row)
        if figure: _figure(G, V, N, reg, rc, trees, names, slab, um, sampling, os.path.join(out, f'seat_{i}.png'), lab, row,
                           render=R_img, nb_renders=NR, scale=scale)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(out, 'seat.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow(r) for r in rows]
    with open(os.path.join(out, 'seat.md'), 'w') as f:
        f.write(f"surface: {seg}\nvoxel {um} um, node step {sc:.1f} x {sr:.1f} vx, render scale {scale}, disc radius {disc_mm} mm, slab +-{slab:g} vx ({slab * um:g} um), contact {contact:g} vx ({contact * um:g} um)\n\n")
        f.write('| ' + ' | '.join(keys) + ' |\n|' + '---|' * len(keys) + '\n')
        for r in rows: f.write('| ' + ' | '.join(str(r.get(k, '')) for k in keys) + ' |\n')
    summ = summarize(rows, names)
    open(os.path.join(out, 'summary.txt'), 'w').write(summ)
    return rows

def summarize(rows, names, thr=0.5):
    """Verdict counts, and per neighbour the share of features whose neighbour render is >= thr at its nearest point
    (echo_nearest), split by verdict: the side-by-side test of 'is this ink also on the other wrap?'."""
    import collections
    L = [f'{len(rows)} features; verdicts: ' + ', '.join(f'{k} {v}' for k, v in collections.Counter(
        (r['verdict'] + (' ' + r['with'] if r.get('with') else '')) for r in rows).most_common())]
    for nm in names:
        k = f'{nm}:echo_nearest'
        if not any(r.get(k) not in (None, '') for r in rows): continue
        parts = []
        for v in ('CONTACT', 'SHARED', 'SEATED', 'EDGE'):
            e = [float(r[k]) for r in rows if r['verdict'] == v and (v in ('SEATED', 'EDGE') or r.get('with') == nm) and r.get(k) not in (None, '')]
            if e: parts.append(f'{v} {100 * np.mean(np.array(e) >= thr):.0f} % of {len(e)}')
        if parts: L.append(f'{nm} render >= {thr:g} at its point nearest the feature, by verdict: ' + '; '.join(parts))
    return '\n'.join(L) + '\n'

def _figure(G, V, N, reg, rc, trees, names, slab, um, sampling, path, lab, row, half_mm=3.0, render=None, nb_renders=None, scale=0.05):
    """Same-spot figure, +-half_mm around the feature, one pixel block per grid node.
    Panel 1 (seat map): grey = on this surface, white = off it, blue = a neighbour inside the render slab, red = feature outline.
    Panel 2 (if --render): this surface's render. Panel 3 (if --neighbour-renders): the neighbour's OWN render, sampled at
    the neighbour point nearest to each node of this surface, shown only where that point lies inside the slab on the node's
    normal ray (the same 3D spot); for the neighbour named in the verdict."""
    hr, hc = int(half_mm * 1e3 / um / sampling[0]) + 1, int(half_mm * 1e3 / um / sampling[1]) + 1
    r0, c0 = int(round(rc[0])), int(round(rc[1]))
    R0, R1, C0, C1 = r0 - hr, r0 + hr + 1, c0 - hc, c0 + hc + 1
    H, W = R1 - R0, C1 - C0
    rr, cc = np.mgrid[R0:R1, C0:C1]; ok = (rr >= 0) & (rr < V.shape[0]) & (cc >= 0) & (cc < V.shape[1])
    win = np.zeros((H, W), bool); win[ok] = V[rr[ok], cc[ok]]
    box = np.zeros(V.shape, bool); box[max(R0, 0):max(R1, 0), max(C0, 0):max(C1, 0)] = True
    idx = np.argwhere(box & V)
    from scipy.ndimage import binary_erosion
    regw = np.zeros((H, W), bool); regw[ok] = reg[rr[ok], cc[ok]]
    outline = regw & ~binary_erosion(regw)
    seatimg = np.full((H, W, 3), 255, np.uint8); seatimg[win] = (170, 170, 170)
    pick = row.get('with') or (names[0] if names else '')
    nbimg = None
    for name, tree in zip(names, trees):
        d, s_, j = neighbour_offsets(G, V, N, box, tree, with_index=True)
        if not len(d): continue
        m = (np.abs(s_) <= slab) & (np.sqrt(np.maximum(d * d - s_ * s_, 0)) <= 0.5 * min(sampling))
        seatimg[idx[m, 0] - R0, idx[m, 1] - C0] = (90, 140, 220)
        if name == pick and nb_renders and nb_renders.get(name) is not None:
            nbimg = np.full((H, W), np.nan, np.float32)
            v_ = sample_render(nb_renders[name], j, scale); v_[~m] = np.nan     # only where it is the same 3D spot
            nbimg[idx[:, 0] - R0, idx[:, 1] - C0] = v_
    panels = [('seat map (blue: a wrap in the +-%g vx slab)' % slab, seatimg)]
    def grey(a):
        g = np.full((H, W, 3), 255, np.uint8); f = np.isfinite(a)
        g[f] = (np.clip(a[f], 0, 1) * 255).astype(np.uint8)[:, None]; return g
    if render is not None:
        a = np.full((H, W), np.nan, np.float32); a[idx[:, 0] - R0, idx[:, 1] - C0] = sample_render(render, idx.astype(float), scale)
        panels.append(('this surface: render', grey(a)))
    if nbimg is not None:
        panels.append((f'{pick}: same 3D spot (white: off slab)', grey(nbimg)))
    k = max(1, 300 // max(H, W))
    ims = []
    for t, a in panels:
        a = a.copy(); a[outline] = (220, 30, 30)
        if 0 <= r0 - R0 < H and 0 <= c0 - C0 < W: a[r0 - R0, c0 - C0] = (255, 200, 0)
        ims.append((t, Image.fromarray(np.kron(a, np.ones((k, k, 1), np.uint8)))))
    pw = ims[0][1].width; gap = 10
    canvas = Image.new('RGB', (max(len(ims) * (pw + gap) - gap + 8, 330), ims[0][1].height + 80), 'white')
    dr = ImageDraw.Draw(canvas)
    dr.text((4, 2), f"{lab}: {row['verdict']} {row.get('with', '')}", fill=(0, 0, 0))
    dr.text((4, 17), f"seat {row['seat_pct']} %; edge at centre {row['centre_edge_mm']} mm (naive EDT {row['centre_edge_mm_unpadded']})", fill=(0, 0, 0))
    dr.text((4, 32), f"nearest edge over feature {row['region_edge_mm']} mm (naive {row['region_edge_mm_unpadded']}); +-{half_mm:g} mm window", fill=(0, 0, 0))
    for n_, (t, im) in enumerate(ims):
        x = 4 + n_ * (pw + gap); dr.text((x, 58), t[:60], fill=(0, 0, 0)); canvas.paste(im, (x, 74))
    canvas.save(path)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--seg', required=True, help='tifxyz folder of the surface the render was made from')
    ap.add_argument('--neighbours', nargs='*', default=[], help='tifxyz folders of neighbouring wraps')
    ap.add_argument('--px', nargs='*', default=[], help='render pixels u,v (column,row)')
    ap.add_argument('--box', nargs='*', default=[], help='render boxes u0,v0,u1,v1')
    ap.add_argument('--node', nargs='*', default=[], help='grid nodes r,c (row,col of the tifs), instead of render pixels')
    ap.add_argument('--mask', help='mask image the size of the render (white = feature)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--voxel-um', type=float); ap.add_argument('--disc-mm', type=float, default=1.0)
    ap.add_argument('--slab', type=float, default=8.0, help='render slab half-thickness in vx (default 8)')
    ap.add_argument('--slab-um', type=float, help='render slab half-thickness in um (overrides --slab; use on fine volumes)')
    ap.add_argument('--contact-um', type=float, help='contact distance in um (default 4 vx)')
    ap.add_argument('--render-scale', type=float, help='grid nodes per render pixel (default: scale from meta.json)')
    ap.add_argument('--render', help="this surface's render or prediction image (any size: pixel = node / --render-scale)")
    ap.add_argument('--neighbour-renders', nargs='*', default=[], help='renders of the --neighbours, same order and same scale: gives <neighbour>:echo')
    ap.add_argument('--mask-threshold', type=float, help='use render >= T (0-1) as the feature mask')
    ap.add_argument('--mask-components', action='store_true', help='each 8-connected blob of the mask is its own feature')
    ap.add_argument('--min-nodes', type=int, default=4, help='smallest blob kept with --mask-components (grid nodes)')
    ap.add_argument('--densify', type=int, default=4, help='ignored since version 0.2 (distances are exact; kept so old commands still run)')
    ap.add_argument('--allow-size-mismatch', action='store_true', help='run even if a render does not match its mesh grid at --render-scale')
    ap.add_argument('--no-figure', action='store_true')
    a = ap.parse_args(argv)
    if not (a.px or a.box or a.mask or a.node or a.mask_threshold is not None): ap.error('give at least one --px, --box, --node, --mask or --mask-threshold')
    if a.neighbour_renders and len(a.neighbour_renders) != len(a.neighbours): ap.error('--neighbour-renders needs one image per --neighbours folder')
    rows = run(a.seg, a.neighbours, a.out, [_ints(p) for p in a.px], [_ints(b) for b in a.box], a.mask, a.voxel_um, a.disc_mm, a.slab, a.render_scale, not a.no_figure, [_ints(n) for n in a.node],
               a.render, a.neighbour_renders, a.mask_threshold, a.mask_components, a.min_nodes, a.slab_um, a.contact_um, a.allow_size_mismatch, a.densify)
    if len(rows) <= 20:
        for r in rows: print(f"{r['feature']}: {r['verdict']} {r.get('with', '')}  seat {r['seat_pct']} %  edge at centre {r['centre_edge_mm']} mm (naive {r['centre_edge_mm_unpadded']}), nearest over feature {r['region_edge_mm']} mm (naive {r['region_edge_mm_unpadded']})")
    print(open(os.path.join(a.out, 'summary.txt')).read(), end='')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
