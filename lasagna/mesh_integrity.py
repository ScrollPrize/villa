"""CT interpolation and indexed integrity checks at the coordinates used for export."""

import numpy as np
from scipy import ndimage


def segment_min_ct(A, B, vol, org):
    """Minimum of the piecewise-trilinear CT on each closed XYZ segment.

    Split at every crossed voxel plane. Between successive crossings the CT
    is a cubic; both endpoints and every real stationary point are tested.
    Endpoints outside native support return -inf. The subdivision and cubic
    solver are identical to the scalar implementation.
    """
    a, b = np.asarray(A, float) - org, np.asarray(B, float) - org
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("segments must have matching (N,3) endpoints")
    limit = np.asarray(vol.shape[::-1]) - 1
    valid = ((a >= 0) & (a <= limit) & (b >= 0) & (b <= limit)).all(1)
    result = np.full(len(a), -np.inf)
    if not valid.any():
        return result
    source = np.flatnonzero(valid)
    a, b = a[source], b[source]
    first = np.floor(np.minimum(a, b)).astype(np.intp) + 1
    count = np.maximum(0, np.ceil(np.maximum(a, b)).astype(np.intp) - first)
    prefix = np.r_[0, np.cumsum(1 + count.sum(1))]
    nodes = np.array([0., 1/3, 2/3, 1.])
    vandermonde = np.vander(nodes, 4, increasing=True)
    lo = 0
    while lo < len(source):
        # Bound intermediate interpolation arrays by the number of pieces, not
        # the number of rays (a single long diagonal can cross many planes).
        hi = max(lo + 1, np.searchsorted(prefix, prefix[lo] + 16384, side="right") - 1)
        start, delta = a[lo:hi], b[lo:hi] - a[lo:hi]
        ids = np.arange(hi - lo)
        owners, cuts = [ids, ids], [np.zeros(len(ids)), np.ones(len(ids))]
        for axis in range(3):
            n = count[lo:hi, axis]
            rays = np.repeat(ids, n)
            ordinal = np.arange(len(rays)) - np.repeat(np.cumsum(n) - n, n)
            plane = first[lo:hi, axis][rays] + ordinal
            t = (plane - start[rays, axis]) / delta[rays, axis]
            inside = (t > 0) & (t < 1)
            owners.append(rays[inside])
            cuts.append(t[inside])
        rays, times = np.concatenate(owners), np.concatenate(cuts)
        order = np.lexsort((times, rays))
        rays, times = rays[order], times[order]
        dt = np.diff(times)
        interval = (rays[:-1] == rays[1:]) & (dt > 1e-14)
        piece = rays[:-1][interval]
        t = times[:-1][interval, None] + dt[interval, None] * nodes
        xyz = start[piece, None, :] + t[..., None] * delta[piece, None, :]
        values = ndimage.map_coordinates(vol, np.moveaxis(xyz[..., ::-1], -1, 0),
                                         order=1, mode="nearest", output=np.float64,
                                         prefilter=False)
        coef = np.linalg.solve(vandermonde, values.T).T
        minimum = np.minimum(values[:, 0], values[:, -1])
        qa, qb, qc = 3*coef[:, 3], 2*coef[:, 2], coef[:, 1]
        discriminant = qb*qb - 4*qa*qc
        with np.errstate(divide="ignore", invalid="ignore"):
            real = np.sqrt(np.maximum(discriminant, 0))
            linear = -qc / qb
            roots = ((linear, np.abs(qa) < 1e-9),
                     ((-qb - real) / (2*qa), (np.abs(qa) >= 1e-9) & (discriminant >= 0)),
                     ((-qb + real) / (2*qa), (np.abs(qa) >= 1e-9) & (discriminant >= 0)))
        for root, use in roots:
            use = use & np.isfinite(root) & (root > 0) & (root < 1)
            x = root[use]
            f = coef[use]
            val = f[:, 0] + x*(f[:, 1] + x*(f[:, 2] + x*f[:, 3]))
            minimum[use] = np.minimum(minimum[use], val)
        best = np.full(len(ids), np.inf)
        np.minimum.at(best, piece, minimum)
        result[source[lo:hi]] = best
        lo = hi
    return result


EDGE_LIMIT = 8.0  # Voxel step used by the independent grid integrity protocols.


def _areas(points):
    return np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


class _Mesh:
    """Initially delivered grid primitives and their vertex incidence table."""

    def __init__(self, live, start, fit, baseline, prior, preserve_existing):
        ids = np.arange(live.size, dtype=np.intp).reshape(live.shape)
        self.shape = ids.shape
        nw, ne, sw, se = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
        # Repeat the second endpoint for edge primitives to share vertex storage.
        def triple(a, b, c):
            return np.stack((a.ravel(), b.ravel(), c.ravel()), axis=1)

        edges = np.concatenate((triple(ids[1:], ids[:-1], ids[:-1]),
                                triple(ids[:, 1:], ids[:, :-1], ids[:, :-1])))
        faces = np.concatenate((triple(nw, sw, ne), triple(se, ne, sw)))
        edges = edges[live.ravel()[edges].all(1)]
        faces = faces[live.ravel()[faces].all(1)]
        self.vertices = np.concatenate((edges, faces))
        self.nedges = len(edges)
        self.edge_limit = np.full(len(edges), EDGE_LIMIT)
        # IND4 uses fit serialized to float32; IND6 uses the dense start in
        # its original precision. Both judges evaluate the EXPORTED vertices.
        self.start_normal = _areas(start[faces])
        self.fit_normal = _areas(fit[faces])
        start_area = np.linalg.norm(self.start_normal, axis=1)
        self.check_start = start_area > 0
        self.check_fit = np.linalg.norm(self.fit_normal, axis=1) > 1e-8
        if preserve_existing:
            old_edge = prior[edges].all(1)
            lengths = np.linalg.norm(baseline[edges[:, 0]] - baseline[edges[:, 1]], axis=1)
            self.edge_limit[old_edge] = np.maximum(EDGE_LIMIT, lengths[old_edge])
            old_face = prior[faces].all(1)
            normal = _areas(baseline[faces])
            # The native start-relative score excludes unmeasurable triangles.
            # Such a face cannot authorize a measurable negative at its index.
            previously_measurable = old_face & (np.linalg.norm(normal, axis=1) * start_area > 1e-12)
            self.check_start &= ~previously_measurable | (_dot(normal, self.start_normal) >= 0)
            self.check_fit &= ~old_face | (_dot(normal, self.fit_normal) > 0)
        # Each grid vertex touches at most four edges and six triangles.
        e, f = np.arange(len(edges)), np.arange(len(edges), len(self.vertices))
        owners = np.concatenate((edges[:, 0], edges[:, 1], faces[:, 0], faces[:, 1], faces[:, 2]))
        primitive = np.concatenate((e, e, f, f, f))
        order = np.argsort(owners, kind="stable")
        owners, primitive = owners[order], primitive[order]
        n = np.bincount(owners, minlength=live.size)
        slot = np.arange(len(owners)) - np.repeat(np.cumsum(n) - n, n)
        self.incident = np.full((live.size, 10), len(self.vertices), dtype=np.intp)
        self.incident[owners, slot] = primitive

    def defects(self, xyz, prim, moving=None, proposals=None):
        """Per primitive. For a local trial replace its single moving vertex."""
        vertices = self.vertices[prim]
        points = xyz[vertices]
        if moving is not None:
            points = np.where((vertices == moving[:, None])[..., None], proposals[:, None, :], points)
        edge = prim < self.nedges
        bad = np.empty(len(prim), bool)
        lines = points[edge]
        bad[edge] = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) > self.edge_limit[prim[edge]]
        face = prim[~edge] - self.nedges
        normals = _areas(points[~edge])
        bad[~edge] = ((self.check_fit[face] & (_dot(normals, self.fit_normal[face]) <= 0))
                      | (self.check_start[face] & (_dot(normals, self.start_normal[face]) < 0)))
        return bad

    def local_improvements(self, xyz, ids, proposed, broken):
        """Select proposals resolving at least one defect and creating none."""
        incidence = self.incident[ids]
        owner, slot = np.nonzero(incidence < len(self.vertices))
        affected = incidence[owner, slot]
        after = self.defects(xyz, affected, ids[owner], proposed[owner])
        before = broken[affected]
        worse = np.bincount(owner[after & ~before], minlength=len(ids)) > 0
        better = np.bincount(owner[before & ~after], minlength=len(ids)) > 0
        return better & ~worse

    def update(self, xyz, ids, broken):
        index = self.incident[ids].ravel()
        index = index[index < len(self.vertices)]
        broken[index] = self.defects(xyz, index)

    def counts(self, xyz, state):
        valid = state[self.vertices].all(1)
        i = np.flatnonzero(valid)
        bad = self.defects(xyz, i)
        return int((bad & (i < self.nedges)).sum()), int((bad & (i >= self.nedges)).sum())


def _material_valid(xyz, vol, org, threshold, native, roi):
    if __package__:
        from .ct_material_guard import _inside, _grey
    else:
        from ct_material_guard import _inside, _grey
    good = _inside(xyz, org, np.asarray(vol.shape[::-1]), roi)
    ids = np.flatnonzero(good)
    good[ids] = ((_grey(vol, org, xyz[ids], np.float64) > threshold)
                 & (_grey(vol, org, xyz[ids], np.uint8) > native))
    return good


def _neighbours(ids, mesh_shape):
    rows, cols = np.unravel_index(ids, mesh_shape)
    height, width = mesh_shape
    neighbours = np.stack((ids-width, ids+width, ids-1, ids+1), axis=-1)
    inside = np.stack((rows > 0, rows+1 < height, cols > 0, cols+1 < width), axis=-1)
    return np.clip(neighbours, 0, height*width-1), inside


def _repair(mesh, q, live, fit, initial, fallback, prior, colour, broken,
            vol, org, threshold, native, roi, max_shift):
    """Short same-material moves, committed only when primitive errors decrease."""
    moves = 0
    # One full step and one bisection of each proposal. Recompute the median
    # after each four-colour sweep. Integer defect count falls on every commit.
    for _ in range(2):
        previous_moves = moves
        for group in range(4):
            affected = broken[mesh.incident].any(1)
            ids = np.flatnonzero(affected & (colour == group))
            if not len(ids):
                continue
            neighbours, inside = _neighbours(ids, mesh.shape)
            usable = inside & live[neighbours]
            # An isolated vertex has no incident edge/face defect.
            displacement = q[neighbours] - fit[neighbours]
            median = np.nanmedian(np.where(usable[..., None], displacement, np.nan), axis=1)
            goals = (fallback[ids], fit[ids] + median)
            for which, goal in enumerate(goals):
                good_goal = np.isfinite(goal).all(1) & (prior[ids] if which == 0 else True)
                for step in (1., .5):
                    still_bad = broken[mesh.incident[ids]].any(1)
                    choose = np.flatnonzero(good_goal & still_bad & np.any(goal != q[ids], axis=1))
                    if not len(choose):
                        continue
                    key = ids[choose]
                    raw = q[key] + step*(goal[choose] - q[key])
                    delta = raw - initial[key]
                    distance = np.linalg.norm(delta, axis=1)
                    factor = np.ones(len(distance))
                    np.divide(max_shift, distance, out=factor, where=distance > max_shift)
                    points = (initial[key] + delta*factor[:, None]).astype(np.float32).astype(float)
                    # Rounding at native scan coordinates can overshoot the movement cap.
                    inside = np.linalg.norm(points - initial[key], axis=1) <= max_shift + 1.e-6
                    inside &= np.any(points != q[key], axis=1)
                    inside &= mesh.local_improvements(q, key, points, broken)
                    keep = np.flatnonzero(inside)
                    if not len(keep):
                        continue
                    key, points = key[keep], points[keep]
                    good = _material_valid(points, vol, org, threshold, native, roi)
                    key, points = key[good], points[good]
                    if not len(key):
                        continue
                    minimum = segment_min_ct(q[key], points, vol, org)
                    # The interpolation cannot cross a dark gap on the way to a bright endpoint.
                    ok = (minimum > threshold) & (minimum >= native + .5)
                    key, points = key[ok], points[ok]
                    if len(key):
                        q[key] = points
                        mesh.update(q, key, broken)
                        moves += len(key)
        if moves == previous_moves:
            break
    return moves


def _project_patch(mesh, q, initial, changeable, scope, max_shift):
    """Simultaneous least-norm edge/area corrections on a fixed one-ring.

    Project the constraint gradients under an equal per-vertex mass. Sound
    constraints enter the solve if neighbouring moves begin to violate them.
    No tissue or winding label is used. Iterates are proposals, never exports.
    """
    mesh_edges = scope[scope < mesh.nedges]
    edges = mesh.vertices[mesh_edges, :2]
    limits = mesh.edge_limit[mesh_edges]
    fidx = scope[scope >= mesh.nedges] - mesh.nedges
    faces = mesh.vertices[fidx + mesh.nedges]
    refs = []
    for normals, measured, fit in ((mesh.fit_normal, mesh.check_fit, True),
                                   (mesh.start_normal, mesh.check_start, False)):
        use = measured[fidx]
        n = normals[fidx[use]]
        nominal_area = np.linalg.norm(n, axis=1)
        n = n / nominal_area[:, None]
        signed = _dot(_areas(q[faces[use]]), n)
        # Restore the sampling face's area when feasible. Merely turning its
        # signed area just positive can collapse an entire triangle to a line.
        wanted = np.where((signed <= 0) if fit else (signed < 0), nominal_area, 0.)
        refs.append((faces[use], n, fit, wanted))
    writable = np.zeros(len(q), bool)
    writable[changeable] = True
    # Moving approximately one exported ULP inside a constraint prevents
    # a numerically correct projection rounding back to its failing side.
    ulp = np.linalg.norm(np.spacing(np.abs(q).astype(np.float32)).astype(float), axis=1)
    proposal = q.copy()
    # First seek the reference sampling area, then project onto the hard
    # edge/orientation inequalities alone. A soft area target must never
    # keep stretching an edge past the hard limit at equilibrium.
    for preserve_area in (True, False):
        for _ in range(16):
            displacement = np.zeros_like(q)
            weight = np.zeros(len(q), np.intp)
            vectors = proposal[edges[:, 1]] - proposal[edges[:, 0]]
            length = np.linalg.norm(vectors, axis=1)
            bad = length > limits
            a, b = edges[bad].T
            if len(a):
                slack = ulp[a] + ulp[b]
                amount = (length[bad] - limits[bad] + slack) / length[bad]
                amount /= (writable[a].astype(int) + writable[b])
                correction = vectors[bad] * amount[:, None]
                np.add.at(displacement, a, correction)
                np.add.at(displacement, b, -correction)
                np.add.at(weight, a, 1)
                np.add.at(weight, b, 1)
            for tris, normals, from_fit, wanted in refs:
                corners = proposal[tris]
                area = _dot(_areas(corners), normals)
                required = wanted if preserve_area else np.zeros_like(wanted)
                bad = ((area <= 0) if from_fit else (area < 0)) | (area < required)
                if not bad.any():
                    continue
                ti, n, coordinates = tris[bad], normals[bad], corners[bad]
                # Gradients of dot(cross(B-A,C-A),n) at the three corners.
                sides = coordinates[:, [1, 2, 0]] - coordinates[:, [2, 0, 1]]
                gradients = np.cross(sides, n[:, None, :]) * writable[ti, None]
                norm2 = np.einsum("ijk,ijk->ij", gradients, gradients)
                denom = norm2.sum(1)
                margin = (np.sqrt(norm2) * ulp[ti]).sum(1)
                amount = np.divide(required[bad]+margin-area[bad], denom, out=np.zeros(len(denom)), where=denom > 0)
                np.add.at(displacement, ti.ravel(), (gradients * amount[:, None, None]).reshape(-1, 3))
                np.add.at(weight, ti[norm2 > 0], 1)

            active = changeable[weight[changeable] > 0]
            if not len(active):
                break
            step = proposal[active] + displacement[active] / weight[active, None]
            offset = step - initial[active]
            dist = np.linalg.norm(offset, axis=1)
            factors = np.ones(len(dist))
            np.divide(max_shift, dist, out=factors, where=dist > max_shift)
            quantized = (initial[active] + offset*factors[:, None]).astype(np.float32).astype(float)
            if np.array_equal(quantized, proposal[active]):
                break
            proposal[active] = quantized
    return proposal


def _subvoxel_faces(mesh, proposal, prim):
    """A newly restored face needs one native voxel of transverse separation.

    The least altitude of a projected triangle is its signed double area
    divided by its longest projected edge. A sub-voxel sliver can switch
    orientation if its corners are displaced by half a native voxel.
    """
    faces = prim[prim >= mesh.nedges]
    ids = faces - mesh.nedges
    points = proposal[mesh.vertices[faces]]
    edges = points[:, [1, 2, 0]] - points[:, [0, 1, 2]]
    area = _areas(points)
    bad = np.zeros(len(faces), bool)
    for normals, check in ((mesh.start_normal, mesh.check_start), (mesh.fit_normal, mesh.check_fit)):
        use = check[ids]
        n = normals[ids[use]]
        n = n / np.linalg.norm(n, axis=1)[:, None]
        longest = np.linalg.norm(np.cross(edges[use], n[:, None]), axis=2).max(axis=1)
        bad[use] |= _dot(area[use], n) < longest
    return faces[bad]


def _unsupported_repairs(mesh, proposal, prim, vol, org, threshold, native):
    # A shorter edge can still bridge a dark gap. Check the connecting edge,
    # or all three edges of a restored triangle, before accepting the group.
    v = mesh.vertices[prim]
    boundaries = np.stack((v[:, [0, 1]], v[:, [1, 2]], v[:, [2, 0]]), axis=1)
    pairs, inverse = np.unique(np.sort(boundaries.reshape(-1, 2), axis=1), axis=0, return_inverse=True)
    active = pairs[:, 0] != pairs[:, 1]
    a, b = pairs[active].T
    minimum = segment_min_ct(proposal[a], proposal[b], vol, org)
    supported = np.ones(len(pairs), bool)
    supported[active] = (minimum > threshold) & (minimum >= native + .5)
    return prim[~supported[inverse.reshape(-1, 3)].all(1)]


def _coupled_repair(mesh, q, initial, broken, vol, org, threshold, native, roi, max_shift):
    """Commit only physically supported groups that remove a defect without adding one."""
    if not broken.any() or max_shift == 0:
        return 0, 0, 0, 0, 0
    ids = np.unique(mesh.vertices[np.flatnonzero(broken)])
    scope = np.unique(mesh.incident[ids])
    scope = scope[scope < len(mesh.vertices)]
    proposal = _project_patch(mesh, q, initial, ids, scope, max_shift)
    attempt = ids[np.any(proposal[ids] != q[ids], axis=1)]
    # Clip each suggested displacement to connected CT support. A dark
    # interruption anywhere along the segment invalidates the full step.
    target = proposal[attempt].copy()
    proposal[attempt] = q[attempt]
    fraction = 1.
    for _ in range(np.finfo(np.float32).nmant + 1):
        if not len(attempt):
            break
        tested = (q[attempt] + fraction*(target-q[attempt])).astype(np.float32).astype(float)
        changed = np.any(tested != q[attempt], axis=1)
        good = changed & (np.linalg.norm(tested-initial[attempt], axis=1) <= max_shift+1.e-6)
        good &= _material_valid(tested, vol, org, threshold, native, roi)
        k = np.flatnonzero(good)
        if len(k):
            minimum = segment_min_ct(q[attempt[k]], tested[k], vol, org)
            good[k] = (minimum > threshold) & (minimum >= native + .5)
            proposal[attempt[good]] = tested[good]
        again = changed & ~good
        attempt, target = attempt[again], target[again]
        fraction *= .5

    trial = broken.copy()
    trial[scope] = mesh.defects(proposal, scope)
    # Remove only offending edits until neighbouring formerly sound
    # primitives are sound again. Every rollback shrinks the set of edits.
    certified = np.zeros_like(trial)
    material_veto = np.zeros_like(trial)
    shape_veto = np.zeros_like(trial)
    while True:
        conflicts = scope[trial[scope] & ~broken[scope]]
        if not len(conflicts):
            pending = scope[broken[scope] & ~trial[scope] & ~certified[scope]]
            if not len(pending):
                break
            thin = _subvoxel_faces(mesh, proposal, pending)
            shape_veto[thin] = True
            passing = np.setdiff1d(pending, thin, assume_unique=True)
            unsupported = _unsupported_repairs(mesh, proposal, passing, vol, org, threshold, native)
            material_veto[unsupported] = True
            conflicts = np.r_[thin, unsupported]
            certified[pending] = True
            if not len(conflicts):
                break
        bad_vertices = np.unique(mesh.vertices[conflicts])
        revert = bad_vertices[np.any(proposal[bad_vertices] != q[bad_vertices], axis=1)]
        if not len(revert):
            raise RuntimeError("geometry rollback cannot identify a changed vertex")
        proposal[revert] = q[revert]
        mesh.update(proposal, revert, trial)
        certified[mesh.incident[revert]] = False

    resolved = scope[broken[scope] & ~trial[scope]]
    if not len(resolved):
        return 0, 0, 0, int(material_veto.sum()), int(shape_veto.sum())
    # Changed regions that have not repaired a primitive keep their original
    # coordinates. Eight-connectivity contains every shared edge/face.
    edited = np.any(proposal != q, axis=1).reshape(mesh.shape)
    labels, _ = ndimage.label(edited, structure=np.ones((3, 3), np.uint8))
    labels = labels.ravel()
    useful = np.unique(labels[mesh.vertices[resolved]])
    take = np.flatnonzero(np.isin(labels, useful[useful > 0]))
    q[take] = proposal[take]
    mesh.update(q, take, broken)
    return len(take), int((resolved < mesh.nedges).sum()), int((resolved >= mesh.nedges).sum()), int(material_veto.sum()), int(shape_veto.sum())


def _crown_tiles(edge, shape):
    """A six-site rail, its four movable inner sites and both fixed side rails."""
    rows, cols = shape
    a, b = np.sort(edge, axis=1).T
    vertical = (b-a == cols) & (cols > 1)
    r, c = a//cols, a%cols
    along = np.arange(-2, 4)[None, None, :]
    across = np.arange(-1, 2)[None, :, None]
    rr = r[:, None, None] + np.where(vertical[:, None, None], along, across)
    cc = c[:, None, None] + np.where(vertical[:, None, None], across, along)
    inside = ((rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)).all((1, 2))
    return inside, (rr*cols + cc).reshape(len(edge), 18)


_CROWN_INNER = np.arange(7, 11)
_CROWN_RIM = np.r_[0:7, 11:18]
_crown_grid = np.arange(18).reshape(3, 6)
_a, _b = _crown_grid[:-1, :-1], _crown_grid[1:, :-1]
_c, _d = _crown_grid[:-1, 1:], _crown_grid[1:, 1:]
_CROWN_FACES = np.concatenate((np.stack((_a, _b, _c), -1).reshape(-1, 3),
                               np.stack((_d, _c, _b), -1).reshape(-1, 3)))
del _a, _b, _c, _d, _crown_grid


def _rail_candidates(tiles, previous, initial, healthy, max_shift):
    """Redistribute arclength along measured segments, keeping both ends fixed."""
    rail = previous[tiles[:, 6:12]]
    steps = np.diff(rail, axis=1)
    length = np.linalg.norm(steps, axis=2)
    mean = length.mean(1)
    # Strictly forward along the chord: a loop or U-turn cannot be redistributed.
    forward = np.einsum("bij,bj->bi", steps, rail[:, -1]-rail[:, 0]) > 0
    valid = forward.all(1) & (mean <= EDGE_LIMIT) & (length[:, 2] > EDGE_LIMIT)
    at = np.flatnonzero(valid)
    if not len(at):
        return at, np.empty((0, 4, 3))
    rail, length, mean = rail[at], length[at], mean[at]
    abscissa = np.c_[np.zeros(len(at)), np.cumsum(length, axis=1)]
    # Approach the equal-spacing solution only as far as the tightest edge needs.
    # The margin derives from the actual serialized coordinate precision.
    ulp = np.linalg.norm(np.spacing(np.abs(rail).astype(np.float32)).astype(float), axis=2).max(1)
    target = np.maximum(mean, EDGE_LIMIT-2*ulp)
    fraction = np.divide(length-target[:, None], length-mean[:, None],
                         out=np.zeros_like(length), where=length > target[:, None]).max(1)
    position = abscissa[:, 1:-1] + fraction[:, None]*(mean[:, None]*np.arange(1, 5)-abscissa[:, 1:-1])
    segment = (position[:, :, None] >= abscissa[:, None, 1:]).sum(2).clip(0, 4)
    row = np.arange(len(at))[:, None]
    t = (position-abscissa[row, segment])/length[row, segment]
    candidate = (rail[row, segment] + t[:, :, None]*np.diff(rail, axis=1)[row, segment])
    candidate = candidate.astype(np.float32).astype(float)
    ids = tiles[at][:, _CROWN_INNER]
    moved = np.any(previous[ids] != candidate, axis=2)
    # Isolate the extra degree of freedom: an originally sound shoulder must move.
    uses_rim = (moved[:, [0, 3]] & healthy[ids[:, [0, 3]]]).any(1)
    within = (np.linalg.norm(candidate-initial[ids], axis=2) <= max_shift).all(1)
    return at[uses_rim & within], candidate[uses_rim & within]


def _positive_motion(b0, b1, b2, normals):
    """Test the true minimum of every signed triangle area during a linear move."""
    s0 = np.sum(b0*normals, axis=-1)
    s1 = np.sum(b1*normals, axis=-1)
    s2 = np.sum(b2*normals, axis=-1)
    t = np.divide(-s1, 2*s2, out=np.zeros_like(s1), where=s2 > 0).clip(0, 1)
    return np.minimum(np.minimum(s0, s0+s1+s2), s0+t*(s1+t*s2)) > 0


def _simple_crown_boundary(points):
    """An unchanged, injective boundary plus positive chart areas excludes a local wrap."""
    rim = points[:, [0, 1, 2, 3, 4, 5, 11, 17, 16, 15, 14, 13, 12, 6]]
    end = np.roll(rim, -1, axis=1)
    a, b = np.triu_indices(rim.shape[1], k=2)
    nonadjacent = (a != 0) | (b != rim.shape[1]-1)
    a, b = a[nonadjacent], b[nonadjacent]
    p, q, r, s = rim[:, a], end[:, a], rim[:, b], end[:, b]
    overlap = (np.maximum(np.minimum(p, q), np.minimum(r, s))
               <= np.minimum(np.maximum(p, q), np.maximum(r, s))).all(2)

    def side(left, right, point):
        d, e = right-left, point-left
        return d[:, :, 0]*e[:, :, 1]-d[:, :, 1]*e[:, :, 0]

    crossing = (side(p, q, r)*side(p, q, s) <= 0) & (side(r, s, p)*side(r, s, q) <= 0)
    return ~(crossing & overlap).any(1)


def _crown_geometry(tiles, proposed, previous, start, fit):
    """Every moved cardinal edge, both triangle judges and the swept chart."""
    old = previous[tiles]
    after = old.copy()
    after[:, _CROWN_INNER] = proposed
    lattice = after.reshape(-1, 3, 6, 3)
    good = ((np.linalg.norm(np.diff(lattice[:, 1], axis=1), axis=2) <= EDGE_LIMIT).all(1)
            & (np.linalg.norm(np.diff(lattice, axis=1), axis=3) <= EDGE_LIMIT).all((1, 2)))
    # The rim fixes the tangent plane and the chart axis before any motion.
    centre = old[:, _CROWN_RIM].mean(1)
    normal = np.cross(old[:, 11]-old[:, 6], old[:, 12:].mean(1)-old[:, :6].mean(1))
    axis = np.abs(normal).argmax(1)
    row = np.arange(len(tiles))
    good &= np.abs(normal[row, axis]) > 1e-8
    tri0, tri1 = old[:, _CROWN_FACES], after[:, _CROWN_FACES]
    a = tri0[:, :, 1]-tri0[:, :, 0]
    b = tri0[:, :, 2]-tri0[:, :, 0]
    da = tri1[:, :, 1]-tri1[:, :, 0]-a
    db = tri1[:, :, 2]-tri1[:, :, 0]-b
    b0, b1, b2 = np.cross(a, b), np.cross(da, b)+np.cross(a, db), np.cross(da, db)
    chart = np.eye(3)[axis] * np.sign(b0[row, 0, axis])[:, None]
    good &= _positive_motion(b0, b1, b2, chart[:, None]).all(1)
    for dim in range(3):
        subset = np.flatnonzero(good & (axis == dim))
        if len(subset):
            good[subset] &= _simple_crown_boundary(old[subset][:, :, [k for k in range(3) if k != dim]])
    sides = tri1[:, :, [1, 2, 0]]-tri1
    for reference in (start, fit):
        vertices = reference[tiles[:, _CROWN_FACES]]
        n = np.cross(vertices[:, :, 1]-vertices[:, :, 0], vertices[:, :, 2]-vertices[:, :, 0])
        norm = np.linalg.norm(n, axis=2)
        n = np.divide(n, norm[:, :, None], out=np.zeros_like(n), where=norm[:, :, None] > 0)
        altitude_scale = np.linalg.norm(np.cross(sides, n[:, :, None]), axis=3).max(2)
        good &= ((norm > 1e-8) & (altitude_scale > 0)
                 & _positive_motion(b0, b1, b2, n)
                 & (np.sum((b0+b1+b2)*n, axis=2) >= altitude_scale)).all(1)
    return good, centre, normal, axis


def _crown_material(tiles, proposed, previous, initial, centres, normals, axis, reach,
                    vol, org, roi, threshold, native):
    """Enclose the entire motion in one CT-bright, air-bounded patch tied to its fixed rim.

    Every corner trajectory, every triangle at every interpolation time, and the
    old rail used for arclength interpolation lie inside the oriented rectangle
    and its depth interval. Certifying its whole interior also covers the mesh
    diagonals and transitions between adjacent sites, independently of scoring.
    """
    n = len(tiles)
    old = previous[tiles]
    points = np.concatenate((old, proposed), axis=1)
    uv = [k for k in range(3) if k != axis]
    slope = -normals[:, uv]/normals[:, axis, None]

    def plane(coords):
        return centres[:, None, axis] + np.einsum("bni,bi->bn", coords-centres[:, None, uv], slope)

    residue = points[:, :, axis] - plane(points[:, :, uv])
    lo, hi = residue.min(1), residue.max(1)
    # The nearest fully observed one-voxel air slabs on BOTH sides must agree
    # across all fourteen unchanged rim sites. A second sheet cannot cross
    # either slab while remaining part of the isolated observed band.
    fixed = tiles[:, _CROWN_RIM]
    nodes, inverse = np.unique(fixed, return_inverse=True)
    bands = _anchor_band_table(previous[nodes], axis, reach, vol, org, roi, threshold, native)
    rim = bands[inverse.reshape(fixed.shape)]
    at = plane(previous[fixed][:, :, uv])
    left_min = (rim[:, :, 2]-at).max(1)
    left_max = (rim[:, :, 3]-at).min(1)
    right_min = (rim[:, :, 4]-at).max(1)
    right_max = (rim[:, :, 5]-at).min(1)
    minus = left_max-hi-.5
    plus = right_min-lo+.5
    valid = (np.isfinite(rim).all((1, 2)) & (lo+minus-.5 >= left_min)
             & (hi+plus+.5 <= right_max) & (hi+minus+.5 < lo) & (lo+plus-.5 > hi))
    # A cheap direct query avoids rasterizing a slab with a dark candidate
    # or an obvious interruption of either measured air curtain at a vertex.
    active = np.flatnonzero(valid)
    if len(active):
        valid[active] &= _material_valid(proposed[active].reshape(-1, 3), vol, org, threshold,
                                         native, roi).reshape(len(active), 4).all(1)
    active = np.flatnonzero(valid)
    if len(active):
        if __package__:
            from .ct_material_guard import _grey, _inside
        else:
            from ct_material_guard import _grey, _inside
        probe = points[active].copy()
        base_z = probe[:, :, axis] - residue[active]
        for offset, air in ((lo, False), (hi, False), (lo+minus, True), (hi+plus, True)):
            probe[:, :, axis] = base_z + offset[active, None]
            xyz = probe.reshape(-1, 3)
            inside = _inside(xyz, org, np.asarray(vol.shape[::-1]), roi)
            level = _grey(vol, org, xyz, np.float64).reshape(len(active), -1)
            ok = ((level > 0) & (level <= min(threshold, native)) if air
                  else level > max(threshold, native+.5))
            valid[active] &= inside.reshape(len(active), -1).all(1) & ok.all(1)
    active = np.flatnonzero(valid)
    if not len(active):
        return valid
    # Also prove the direct link to the previously exported placement when
    # the earlier repair has already consumed part of the four-voxel budget.
    ids = tiles[active][:, _CROWN_INNER]
    xyz = proposed[active].reshape(-1, 3)
    prior = initial[ids].reshape(-1, 3)
    old_xyz = previous[ids].reshape(-1, 3)
    changed = np.flatnonzero(np.any(prior != old_xyz, axis=1) & np.any(old_xyz != xyz, axis=1))
    if len(changed):
        supported = _connected(prior[changed], xyz[changed], vol, org, threshold, native)
        valid[active[changed[~supported]//4]] = False
    active = np.flatnonzero(valid)
    if not len(active):
        return valid
    # Align the prism with the original rail, avoiding unrelated material in
    # the corners of an axis-aligned bounding box on oblique paper.
    direction = old[:, 11][:, uv] - old[:, 6][:, uv]
    norm = np.linalg.norm(direction, axis=1)
    direction = np.divide(direction, norm[:, None], out=np.zeros_like(direction), where=norm[:, None] > 0)
    side = np.stack((-direction[:, 1], direction[:, 0]), axis=1)
    delta = points[:, :, uv] - centres[:, None, uv]
    du = np.einsum("bni,bi->bn", delta, direction)
    dv = np.einsum("bni,bi->bn", delta, side)
    u0, u1, v0, v1 = du.min(1), du.max(1), dv.min(1), dv.max(1)
    u = np.stack((u0, u0, u1, u1), axis=1)
    v = np.stack((v0, v1, v0, v1), axis=1)
    corners = np.empty((n, 4, 3))
    xy = centres[:, None, uv] + u[:, :, None]*direction[:, None] + v[:, :, None]*side[:, None]
    corners[:, :, uv] = xy
    corners[:, :, axis] = plane(xy)
    valid &= (norm > 0) & (u1 > u0) & (v1 > v0)
    active = np.flatnonzero(valid)
    for i in range(0, len(active), 2):
        run = active[i:i+2]
        tri = corners[run][:, [[0, 1, 2], [3, 2, 1]]].reshape(-1, 3, 3)
        owner = np.repeat(np.arange(len(run)), 2)
        valid[run] &= _certify_band_fan(tri, owner, axis, minus[run], plus[run], len(run),
                                        vol, org, roi, threshold, native,
                                        envelope=(lo[run], hi[run]))
    return valid


def _crown_repair(mesh, q, initial, live, broken, start, fit, vol, org, threshold, native, roi,
                  max_shift, reach):
    """One finite pass over remaining long edges; the outer patch rim is immutable."""
    ev = dict(residual_edges=0, interior_rails=0, geometrically_feasible=0, rejected_by_scan=0,
              overlapping_repairs=0, final_geometry_refusals=0, patches=0, vertices_moved=0,
              healthy_shoulders_moved=0, repaired_edges=0, repaired_faces=0)
    edge = np.flatnonzero(broken[:mesh.nedges])
    ev["residual_edges"] = len(edge)
    if not len(edge) or max_shift <= 0 or min(mesh.shape) < 3 or reach < 2:
        return ev
    reach = min(int(reach), 2*int(EDGE_LIMIT))
    max_shift = min(float(max_shift), EDGE_LIMIT/2)
    previous = q.copy()
    originally_healthy = ~broken[mesh.incident].any(1)
    # Reading a changed site as an immutable rim witness in a later proposal
    # would make the result depend on propagation. Only fixed, shared rims
    # may overlap. Every seed is examined a single time.
    moved = np.zeros(len(q), bool)
    fixed = np.zeros(len(q), bool)
    for begin in range(0, len(edge), 128):
        inside, tiles = _crown_tiles(mesh.vertices[edge[begin:begin+128], :2], mesh.shape)
        tiles = tiles[inside]
        tiles = tiles[live[tiles].all(1)]
        ev["interior_rails"] += len(tiles)
        at, targets = _rail_candidates(tiles, previous, initial, originally_healthy, max_shift)
        if not len(at):
            continue
        tiles = tiles[at]
        good, centres, normals, axes = _crown_geometry(tiles, targets, previous, start, fit)
        ev["geometrically_feasible"] += int(good.sum())
        for axis in range(3):
            idx = np.flatnonzero(good & (axes == axis))
            if not len(idx):
                continue
            overlaps = moved[tiles[idx]].any(1) | fixed[tiles[idx][:, _CROWN_INNER]].any(1)
            ev["overlapping_repairs"] += int(overlaps.sum())
            idx = idx[~overlaps]
            if not len(idx):
                continue
            supported = _crown_material(tiles[idx], targets[idx], previous, initial,
                                        centres[idx], normals[idx], axis, reach, vol, org,
                                        roi, threshold, native)
            ev["rejected_by_scan"] += int((~supported).sum())
            for k in idx[supported]:
                tile = tiles[k]
                ids = tile[_CROWN_INNER]
                if moved[tile].any() or fixed[ids].any():
                    ev["overlapping_repairs"] += 1
                    continue
                change = np.any(q[ids] != targets[k], axis=1)
                active = ids[change]
                incidence = np.unique(mesh.incident[active])
                incidence = incidence[incidence < len(mesh.vertices)]
                before = broken[incidence].copy()
                q[active] = targets[k, change]
                after = mesh.defects(q, incidence)
                # Audit the real indexed primitives at the exported positions.
                # An inherited or unrelated defect never pays for a new one.
                if (after & ~before).any() or not (before & ~after).any():
                    q[active] = previous[active]
                    ev["final_geometry_refusals"] += 1
                    continue
                broken[incidence] = after
                resolved = incidence[before & ~after]
                ev["repaired_edges"] += int((resolved < mesh.nedges).sum())
                ev["repaired_faces"] += int((resolved >= mesh.nedges).sum())
                ev["vertices_moved"] += len(active)
                ev["healthy_shoulders_moved"] += int((change[[0, 3]] & originally_healthy[ids[[0, 3]]]).sum())
                ev["patches"] += 1
                moved[active] = True
                fixed[tile] = True
    return ev


def _readmit_redundant(mesh, q, live, rounds, vol, org, threshold, native, roi):
    """Remove redundant abstentions in reverse order, without moving a vertex.

    Each recorded round is an independent grid colour, so simultaneously
    tentatively restoring its vertices cannot combine two unchecked edits
    in one edge or face. The final live set only grows in these rounds.
    """
    restored = isolated = 0
    for group in reversed(rounds):
        live[group] = True
        incidence = mesh.incident[group]
        owner, slot = np.nonzero(incidence < len(mesh.vertices))
        prim = incidence[owner, slot]
        complete = live[mesh.vertices[prim]].all(1)
        owner, prim = owner[complete], prim[complete]
        reject = np.zeros(len(group), bool)
        reject[owner[mesh.defects(q, prim)]] = True

        remaining = ~reject[owner]
        thin = _subvoxel_faces(mesh, q, prim[remaining])
        reject[owner[np.isin(prim, thin)]] = True
        remaining = ~reject[owner]
        unsupported = _unsupported_repairs(mesh, q, prim[remaining], vol, org, threshold, native)
        reject[owner[np.isin(prim, unsupported)]] = True
        candidates = np.flatnonzero(~reject)
        reject[candidates] |= ~_material_valid(q[group[candidates]], vol, org, threshold, native, roi)
        live[group[reject]] = False
        restored += int((~reject).sum())
        isolated += int(((~reject) & (np.bincount(owner, minlength=len(group)) == 0)).sum())
    return restored, isolated


def _connected(a, b, vol, org, threshold, native):
    grey = segment_min_ct(a, b, vol, org)
    return (grey > threshold) & (grey >= native + .5)


def _solid_rim(rings, ring_live, q, vol, org, threshold, native):
    """The original neighbour-to-neighbour side of every new triangle must be in paper."""
    row, side = np.nonzero(ring_live & np.roll(ring_live, -1, axis=1))
    left = rings[row, side]
    right = rings[row, (side + 1) % 6]
    valid = np.ones(len(rings), bool)
    if len(row):
        solid = _connected(q[left], q[right], vol, org, threshold, native)
        valid[row[~solid]] = False
    return valid


def _hole_star(centres, rings, ring_live, start, fit, ids, q, vol, org, threshold, native, roi):
    """Certify every incident edge and oriented triangle of each proposed vertex."""
    valid = _material_valid(centres, vol, org, threshold, native, roi)
    neighbours = q[rings]
    # The fan is ordered S, E, NE, N, W, SW. NE/SW are mesh diagonals.
    cardinal = (0, 1, 3, 4)
    valid &= (np.linalg.norm(neighbours[:, cardinal] - centres[:, None], axis=2) <= EDGE_LIMIT).all(1)
    row, side = np.nonzero(valid[:, None] & ring_live)
    if len(row):
        solid = _connected(centres[row], neighbours[row, side], vol, org, threshold, native)
        valid[row[~solid]] = False

    faces = ring_live & np.roll(ring_live, -1, axis=1)
    row, side = np.nonzero(valid[:, None] & faces)
    if not len(row):
        return valid
    left = rings[row, side]
    right = rings[row, (side + 1) % 6]
    centre, a, b = centres[row], q[left], q[right]
    area = np.cross(a - centre, b - centre)
    edges = np.stack((a - centre, b - a, centre - b), axis=1)
    solid = np.ones(len(row), bool)
    for frame in (start, fit):
        ref = frame[ids[row]]
        normal = np.cross(frame[left] - ref, frame[right] - ref)
        norm = np.linalg.norm(normal, axis=1)
        unit = np.divide(normal, norm[:, None], out=np.zeros_like(normal), where=norm[:, None] > 0)
        # A restored face must have a measurable reference and at least one
        # native voxel of projected altitude (the same test as _subvoxel_faces).
        span = np.linalg.norm(np.cross(edges, unit[:, None]), axis=2).max(axis=1)
        solid &= (norm > 1e-8) & (span > 0) & (_dot(area, unit) >= span)
    valid[row[~solid]] = False
    return valid


def _bridge_holes(q, s, live, initial, old_state, entry, prior, allowed, start, fit,
                  shape, vol, org, threshold, native, roi, max_shift):
    """One pass, four original anchors, two independent native-scale continuations."""
    counts = dict(enclosed_geometry=0, enclosed_without_prior=0, agreeing_predictions=0,
                  ambiguous_bands=0, restored_geometry=0, restored_without_prior=0)
    anchors = live.reshape(shape).copy()
    enclosed = np.zeros(shape, bool)
    enclosed[1:-1, 1:-1] = (anchors[:-2, 1:-1] & anchors[2:, 1:-1]
                             & anchors[1:-1, :-2] & anchors[1:-1, 2:])
    missing = enclosed.ravel() & ~live & allowed.ravel()
    geometric = missing & entry
    without_prior = missing & ~entry & (old_state == 0) & ~prior
    counts["enclosed_geometry"] = int(geometric.sum())
    counts["enclosed_without_prior"] = int(without_prior.sum())
    selected = np.flatnonzero(geometric | without_prior)
    if not len(selected):
        return counts
    width = shape[1]
    offsets = np.array([width, 1, 1 - width, -width, -1, width - 1])
    # Pin the anchor set before filling. A diagonal connection can still
    # complete a new triangle, so update by independent colours and audit again.
    rows, cols = np.divmod(selected, width)
    colours = 2*(rows % 2) + cols % 2
    restored = []
    bound = min(4., max_shift)
    samples = np.arange(-int(np.ceil(bound)), int(np.ceil(bound)) + 1)
    for colour in range(4):
        ids = selected[colours == colour]
        if not len(ids):
            continue
        rings = ids[:, None] + offsets
        displacement = q[rings] - fit[rings]
        centre = fit[ids]
        length = np.linalg.norm(fit[rings] - centre[:, None], axis=2)
        scale = np.min(length[:, (0, 1, 3, 4)], axis=1)
        radius = np.minimum(bound, scale)
        row_weight = length[:, 3] / np.maximum(length[:, 0] + length[:, 3], 1e-15)
        col_weight = length[:, 4] / np.maximum(length[:, 1] + length[:, 4], 1e-15)
        along_rows = centre + displacement[:, 3] + row_weight[:, None]*(displacement[:, 0] - displacement[:, 3])
        along_cols = centre + displacement[:, 4] + col_weight[:, None]*(displacement[:, 1] - displacement[:, 4])
        tangent_r = fit[rings[:, 0]] - fit[rings[:, 3]]
        tangent_c = fit[rings[:, 1]] - fit[rings[:, 4]]
        normal = np.cross(tangent_r, tangent_c)
        norm = np.linalg.norm(normal, axis=1)
        agree = ((scale > 0) & (norm > 1e-8)
                 & (np.linalg.norm(along_rows - along_cols, axis=1) <= 1.))
        counts["agreeing_predictions"] += int(agree.sum())
        if not agree.any():
            continue
        ids, rings, radius = ids[agree], rings[agree], radius[agree]
        prediction = .5*(along_rows[agree] + along_cols[agree])
        normal = normal[agree] / norm[agree, None]
        ring_live = live[rings]
        solid_rim = _solid_rim(rings, ring_live, q, vol, org, threshold, native)
        if not solid_rim.any():
            continue
        ids, rings, radius, normal, prediction, ring_live = (
            a[solid_rim] for a in (ids, rings, radius, normal, prediction, ring_live))
        trial = (prediction[:, None] + normal[:, None] * samples[None, :, None]).astype(np.float32).astype(float)
        possible = np.zeros(trial.shape[:2], bool)
        for j, offset in enumerate(samples):
            pos = trial[:, j]
            permitted = (abs(offset) <= radius) & (np.linalg.norm(pos - prediction, axis=1) <= radius)
            original = permitted & geometric[ids]
            if original.any():
                keep = np.linalg.norm(pos[original] - initial[ids[original]], axis=1) <= bound
                keep &= _connected(initial[ids[original]], pos[original], vol, org, threshold, native)
                permitted[original] = keep
            at = np.flatnonzero(permitted)
            if len(at):
                possible[at, j] = _hole_star(pos[at], rings[at], ring_live[at], start, fit,
                                             ids[at], q, vol, org, threshold, native, roi)
        # Count connected *feasible* bands on the sampled normal. Even two
        # adjacent admissible samples form separate bands if a dark dip lies
        # between them under continuous trilinear interpolation.
        components = possible[:, 0].astype(np.int16)
        for j in range(1, len(samples)):
            connected = possible[:, j-1] & possible[:, j]
            if connected.any():
                connected[connected.copy()] = _connected(trial[connected, j-1], trial[connected, j],
                                                        vol, org, threshold, native)
            components += possible[:, j] & ~connected
        counts["ambiguous_bands"] += int(np.count_nonzero(components > 1))
        rows = np.flatnonzero(components == 1)
        if len(rows):
            nearest = np.argmin(np.where(possible[rows], abs(samples), np.inf), axis=1)
            admit = ids[rows]
            q[admit] = trial[rows, nearest]
            s[admit] = np.where(geometric[admit], old_state[admit], 3)
            live[admit] = True
            restored.append(admit)
    if restored:
        ids = np.concatenate(restored)
        rings = ids[:, None] + offsets
        complete_rim = _solid_rim(rings, live[rings], q, vol, org, threshold, native)
        complete_star = _hole_star(q[ids], rings, live[rings], start, fit, ids, q, vol, org,
                                   threshold, native, roi)
        if not (complete_rim & complete_star).all():
            raise RuntimeError("newly delivered hole failed its final CT/mesh audit")
        counts["restored_geometry"] = int(geometric[ids].sum())
        counts["restored_without_prior"] = int(without_prior[ids].sum())
    return counts


def _small_components(anchors, eligible):
    """List closed, four-connected holes of two to four sites, before CT scoring."""
    labels, n = ndimage.label(~anchors)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    groups = []
    height, width = anchors.shape
    for label, bounds in enumerate(ndimage.find_objects(labels), 1):
        if sizes[label] < 2 or sizes[label] > 4:
            continue
        rows, cols = bounds
        if (rows.stop - rows.start > 2 or cols.stop - cols.start > 2
                or rows.start < 2 or cols.start < 2 or rows.stop + 2 > height or cols.stop + 2 > width):
            continue
        outer = np.s_[rows.start-2:rows.stop+2, cols.start-2:cols.stop+2]
        component = labels[outer] == label
        if not (anchors[outer] | component).all() or not eligible[outer][component].all():
            continue
        rr, cc = np.nonzero(component)
        ids = (rr + rows.start - 2)*width + cc + cols.start - 2
        inner = (slice(rows.start-1, rows.stop+1), slice(cols.start-1, cols.stop+1))
        groups.append((ids, inner))
    return groups


def _two_axis_placement(ids, anchors, fit, q):
    """Extrapolate displacements from measured tangents at four fixed arc ends."""
    width = anchors.shape[1]
    live = anchors.ravel()
    predictions = []
    weights = []
    spacing = []
    for stride in (-width, width, -1, 1):
        first = ids + stride
        through = ~live[first]
        endpoint = np.where(through, first + stride, first)
        second = endpoint + stride
        if not (live[endpoint] & live[second]).all():
            return None
        first_step = np.linalg.norm(fit[first] - fit[ids], axis=1)
        distance = first_step + np.where(through, np.linalg.norm(fit[endpoint] - fit[first], axis=1), 0.)
        exterior = np.linalg.norm(fit[endpoint] - fit[second], axis=1)
        if (first_step <= 0).any() or (exterior <= 0).any():
            return None
        d = q[endpoint] - fit[endpoint]
        slope = (d - (q[second] - fit[second])) / exterior[:, None]
        predictions.append(fit[ids] + d + slope*distance[:, None])
        weights.append(1. / distance)
        spacing.extend((first_step, exterior))
    # All four one-sided extrapolations, including opposing estimates along
    # each axis, must agree within one native voxel in physical XYZ.
    if any((np.linalg.norm(a-b, axis=1) > 1.).any()
           for i, a in enumerate(predictions) for b in predictions[:i]):
        return None
    w = np.asarray(weights)
    w[:2] /= w[:2].sum(0)
    w[2:] /= w[2:].sum(0)
    points = .5 * (np.asarray(predictions) * w[..., None]).sum(0)
    return points.astype(np.float32).astype(float), float(np.min(spacing))


def _patch_triangles(shape, rect):
    """Original mesh diagonal and vertex orientation across the complete border patch."""
    rows, cols = rect
    r = np.arange(rows.start, rows.stop)
    c = np.arange(cols.start, cols.stop)
    index = r[:, None]*shape[1] + c
    nw, ne, sw, se = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
    return np.concatenate((np.stack((nw, sw, ne), -1).reshape(-1, 3),
                           np.stack((se, ne, sw), -1).reshape(-1, 3)))


def _column_boxes(triangles):
    """Half-voxel XY boxes enclosing each intersection with a planar triangle."""
    boxes = []
    for tri in triangles:
        uv = tri[:, :2]
        edges = np.roll(uv, -1, axis=0) - uv
        det = edges[0, 0] * (uv[2, 1] - uv[0, 1]) - edges[0, 1] * (uv[2, 0] - uv[0, 0])
        if det == 0:
            return None
        slope = np.linalg.solve(uv[1:]-uv[0], tri[1:, 2]-tri[0, 2])
        lo = np.floor(2*uv.min(0)).astype(int)
        hi = np.ceil(2*uv.max(0)).astype(int)
        x, y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
        cells = .5*np.stack((x.ravel(), y.ravel()), axis=1)
        corners = cells[:, None] + np.array([[0., 0.], [.5, 0.], [0., .5], [.5, .5]])
        inside = np.ones(len(cells), bool)
        for origin, edge in zip(uv, edges):
            rel = corners - origin
            side = (edge[0]*rel[..., 1] - edge[1]*rel[..., 0])*np.sign(det)
            inside &= (side >= 0).any(1)
        if inside.any():
            depth = tri[0, 2] + (corners[inside] - uv[0]) @ slope
            # The prism is deliberately a superset of the clipped triangle.
            boxes.append((cells[inside], depth.min(1), depth.max(1)))
    if not boxes:
        return None
    return tuple(np.concatenate(entry) for entry in zip(*boxes))


def _isolated_lamina(qtri, vol, org, roi, spacing, threshold, native):
    """Certify one solid patch between two continuous, positive-signal air slabs.

    Along a native Cartesian axis the trilinear CT is piecewise linear. A
    cell's axial slope is bilinear in the two remaining coordinates. Its four
    corner slopes bound the slope everywhere in a subcell. In cells that may
    cross the paper threshold, the slope must have the outward sign, making
    a second paper band before the certified air slab impossible.
    """
    area = _areas(qtri)
    axis = int(np.argmax(np.abs(area.sum(0))))
    if (area[:, axis] == 0).any() or np.any(np.sign(area[:, axis]) != np.sign(area[0, axis])):
        return None
    axes = [k for k in range(3) if k != axis] + [axis]
    projected = (qtri - org)[..., axes]
    cover = _column_boxes(projected)
    if cover is None:
        return None
    uv, lo, hi = cover
    # The two observed outer grid rings define the witness search distance.
    reach = int(np.floor(2.*min(4., spacing)))
    if reach < 2:
        return None
    levels = np.arange(int(np.floor(lo.min()))-reach, int(np.ceil(hi.max()))+reach+1)
    ab = np.floor(uv).astype(np.intp)
    block = vol.transpose(tuple(2-k for k in axes))
    lower = np.array([ab[:, 0].min(), ab[:, 1].min(), levels.min()])
    upper = np.array([ab[:, 0].max()+1, ab[:, 1].max()+1, levels.max()])
    if (lower < 0).any() or (upper >= block.shape).any():
        return None
    if roi is not None:
        roi_xyz = np.asarray(roi) - org
        if (lower < roi_xyz[0, axes]).any() or (upper >= roi_xyz[1, axes]).any():
            return None
    corners = np.stack([block[ab[:, 0, None]+u, ab[:, 1, None]+v, levels]
                        for u, v in ((0, 0), (1, 0), (0, 1), (1, 1))], axis=1).astype(float)
    # A zero tile can be unacquired padding. It provides no air witness.
    if np.any(corners == 0):
        return None
    frac = uv[:, None] - ab[:, None] + np.array([[0., 0.], [.5, 0.], [0., .5], [.5, .5]])
    x, y = frac[..., 0], frac[..., 1]
    w = np.stack(((1-x)*(1-y), x*(1-y), (1-x)*y, x*y), axis=-1)
    grey = w @ corners
    slope = np.diff(grey, axis=2)
    bright = max(threshold, native + .5)
    air = min(threshold, native)

    def bounds(bottom, top):
        low = np.maximum(levels[:-1], bottom[:, None])
        high = np.minimum(levels[1:], top[:, None])
        x0 = np.clip(low - levels[:-1], 0., 1.)[:, None, :]
        x1 = np.clip(high - levels[:-1], 0., 1.)[:, None, :]
        v0 = grey[:, :, :-1] + x0*slope
        v1 = grey[:, :, :-1] + x1*slope
        return low <= high, np.minimum(v0.min(1), v1.min(1)), np.maximum(v0.max(1), v1.max(1))

    hit, floor, _ = bounds(lo, hi)
    # In particular this covers triangle interiors, even if their three edges
    # are bright and a small pore is entirely within the face.
    if np.any(hit & (floor <= bright)):
        return None
    distances = []
    for sign in (-1, 1):
        for d in range(1, reach):
            a, b = sorted((sign*d, sign*(d+1)))
            hit, _, peak = bounds(lo+a, hi+b)
            if np.any(hit & (peak > air)):
                continue
            hit, floor, peak = bounds(lo + min(0, a), hi + max(0, b))
            crosses = hit & (floor <= bright) & (peak >= bright)
            contrary = (sign*slope).max(1) > 0
            if not np.any(crosses & contrary):
                distances.append(d)
                break
        else:
            return None
    return axis, distances


def _confirmed_intervening_air(previous, point, axis, distances, spacing, vol, org, roi, threshold, native):
    """A provisional point may be replaced only across positively measured air."""
    delta = previous - point
    lateral = np.delete(delta, axis)
    depth = delta[axis]
    d = distances[int(depth > 0)]
    if (not np.isfinite(delta).all() or np.linalg.norm(lateral) > 1. or abs(depth) < d+1
            or np.linalg.norm(delta) > 4*min(4., spacing)):
        return False
    lo = np.floor((np.minimum(previous, point)-org)).astype(int)
    hi = np.ceil((np.maximum(previous, point)-org)).astype(int)
    if (lo < 0).any() or (hi >= np.asarray(vol.shape[::-1])).any():
        return False
    if roi is not None and ((lo + org < roi[0]).any() or (hi + org >= roi[1]).any()):
        return False
    crop = vol[lo[2]:hi[2]+1, lo[1]:hi[1]+1, lo[0]:hi[0]+1]
    if (crop == 0).any():
        return False
    norm = np.linalg.norm(delta)
    along = delta / norm
    t = np.arange(0., norm - 1. + 1e-12, .5)
    a = point + t[:, None]*along
    b = a + along
    # Complement only the bounded local crop; a complete native voxel of
    # measured dark matter is required along the former-to-restored segment.
    maximum = 255. - segment_min_ct(a, b, 255-crop, org+lo)
    return bool(np.any(maximum <= min(threshold, native)))


def _bridge_small_lacunae(q, s, live, anchors, initial, old_state, entry, prior, allowed,
                          start, fit, shape, vol, org, threshold, native, roi, max_shift):
    geometric = entry
    new = (~entry) & (old_state == 0) & ~prior
    eligible = allowed.reshape(shape) & (geometric | new).reshape(shape) & ~live.reshape(shape)
    groups = _small_components(anchors, eligible)
    count = dict(eligible_components=len(groups), candidate_ceiling=sum(len(ids) for ids, _ in groups),
                 agreeing_vertices=0, rejected_continuation=0, rejected_material=0,
                 rejected_geometry_or_edges=0, rejected_air_or_interior=0, rejected_old_proposal=0,
                 certified_components=0, same_material_geometry=0, independently_replaced=0, without_prior=0)
    offsets = np.array([shape[1], 1, 1-shape[1], -shape[1], -1, shape[1]-1])
    for ids, rect in groups:
        placed = _two_axis_placement(ids, anchors, fit, q)
        if placed is None:
            count["rejected_continuation"] += 1
            continue
        points, spacing = placed
        count["agreeing_vertices"] += len(ids)
        rings = ids[:, None] + offsets
        inside = _material_valid(points, vol, org, threshold, native, roi)
        if not inside.all():
            count["rejected_material"] += 1
            continue
        # All edits are to currently withheld sites and the small component
        # commits atomically. Restore each tentative edit on every failure.
        old_q, old_s = q[ids].copy(), s[ids].copy()
        committed = False
        try:
            q[ids] = points
            live[ids] = True
            ring_live = live[rings]
            if not _solid_rim(rings, ring_live, q, vol, org, threshold, native).all():
                count["rejected_geometry_or_edges"] += 1
                continue
            if not _hole_star(points, rings, ring_live, start, fit, ids, q, vol, org,
                              threshold, native, roi).all():
                count["rejected_geometry_or_edges"] += 1
                continue
            triangles = _patch_triangles(shape, rect)
            proof = _isolated_lamina(q[triangles], vol, org, roi, spacing, threshold, native)
            if proof is None:
                count["rejected_air_or_interior"] += 1
                continue
            axis, distances = proof
            independent = []
            for i in np.flatnonzero(geometric[ids]):
                source = initial[ids[i]]
                same = np.linalg.norm(points[i]-source) <= min(4., max_shift)
                if same and _connected(source[None], points[i:i+1], vol, org, threshold, native)[0]:
                    continue
                if not _confirmed_intervening_air(source, points[i], axis, distances, spacing,
                                                  vol, org, roi, threshold, native):
                    count["rejected_old_proposal"] += 1
                    break
                independent.append(i)
            else:
                s[ids] = np.where(geometric[ids], old_state[ids], 3)
                s[ids[independent]] = 3
                count["without_prior"] += int(new[ids].sum())
                count["same_material_geometry"] += int(geometric[ids].sum()) - len(independent)
                count["independently_replaced"] += len(independent)
                count["certified_components"] += 1
                committed = True
        finally:
            if not committed:
                q[ids] = old_q
                s[ids] = old_s
                live[ids] = False
    return count


def _step_sites(ids, dr, dc, shape):
    r, c = np.divmod(ids, shape[1])
    r, c = r + dr, c + dc
    return (np.clip(r, 0, shape[0]-1)*shape[1] + np.clip(c, 0, shape[1]-1),
            (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1]))


def _front_anchors(ids, anchor, shape):
    """Opposed original points and a non-collinear original witness; no propagation."""
    result = np.full((len(ids), 4), -1, dtype=np.intp)
    quality = np.full(len(ids), 99)
    front = np.zeros(len(ids), bool)

    def at(dr, dc):
        index, inside = _step_sites(ids, dr, dc, shape)
        return index, inside & anchor[index]

    # An interior rail can cross up to one other missing sampling site. Prefer
    # the shorter bracketing span, then the grid's natural axis order.
    for dr, dc in ((1, 0), (0, 1)):
        left, ll = at(-dr, -dc)
        right, rr = at(dr, dc)
        left2, l2 = at(-2*dr, -2*dc)
        right2, r2 = at(2*dr, 2*dc)
        span = 2 + (~ll).astype(int) + (~rr).astype(int)
        for tr, tc in ((dc, dr), (-dc, -dr), (dr+dc, dc+dr), (-dr-dc, -dc-dr),
                       (dr-dc, dc-dr), (dc-dr, dr-dc)):
            side, ss = at(tr, tc)
            take = (ll | l2) & (rr | r2) & ss & (span < quality)
            result[take] = np.c_[np.where(ll, left, left2), np.where(rr, right, right2), side, side][take]
            quality[take] = span[take]

    # Away from a rail, advance at most one row from a pre-existing front.
    # Two transverse anchors flank its centre; the second row fixes the
    # inward tangent independently. No newly supplied point is an anchor.
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        c, c1 = at(dr, dc)
        deep, d1 = at(2*dr, 2*dc)
        a, a1 = at(dr+dc, dc-dr)
        b, b1 = at(dr-dc, dc+dr)
        take = (quality == 99) & c1 & d1 & a1 & b1
        result[take] = np.c_[a, b, c, deep][take]
        quality[take] = 5
        front[take] = True
    return result, front


def _native_bands(points, axis, reach, vol, org, roi, threshold, native):
    """Exact threshold crossings along native-axis rays. Unknown support is marked.

    Each certified bright interval must reach one full voxel of observed air
    on either side before encountering another bright interval or missing data.
    """
    xyz = points-org
    axes = [k for k in range(3) if k != axis]+[axis]
    scan = vol.transpose(tuple(2-k for k in axes))
    uv = xyz[:, axes[:2]]
    base = np.floor(uv).astype(int)
    k = np.arange(2*reach+1)
    z0 = np.floor(xyz[:, axis]).astype(int)-reach
    z = z0[:, None] + k
    known = (z >= 0) & (z < scan.shape[2])
    if roi is not None:
        known &= (z+org[axis] >= roi[0][axis]) & (z+org[axis] < roi[1][axis])
    clipped = z.clip(0, scan.shape[2]-1)
    grey = np.zeros(z.shape)
    frac = uv-base
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
        u, v = base[:, 0]+du, base[:, 1]+dv
        weight = (frac[:, 0] if du else 1-frac[:, 0]) * (frac[:, 1] if dv else 1-frac[:, 1])
        inside = (u >= 0) & (u < scan.shape[0]) & (v >= 0) & (v < scan.shape[1])
        if roi is not None:
            for values, index in ((u, axes[0]), (v, axes[1])):
                inside &= (values+org[index] >= roi[0][index]) & (values+org[index] < roi[1][index])
        raw = scan[u.clip(0, scan.shape[0]-1)[:, None], v.clip(0, scan.shape[1]-1)[:, None], clipped]
        known &= (weight[:, None] == 0) | (inside[:, None] & (raw > 0))
        grey += weight[:, None] * raw
    bright_level = max(threshold, native+.5)
    bright = known & (grey > bright_level)
    air = known & (grey <= min(threshold, native))
    row, a = np.nonzero(bright & ~np.c_[np.zeros(len(points), bool), bright[:, :-1]])
    _, b = np.nonzero(bright & ~np.c_[bright[:, 1:], np.zeros(len(points), bool)])
    pair = np.c_[air[:, :-1] & air[:, 1:], np.zeros(len(points), bool)]
    before = np.maximum.accumulate(np.where(pair, k, -1), axis=1)
    after = np.minimum.accumulate(np.where(pair, k, len(k))[:, ::-1], axis=1)[:, ::-1]
    low_pair = before[row, (a-1).clip(0)]
    high_pair = after[row, (b+1).clip(max=len(k)-1)]
    complete = (low_pair >= 0) & (high_pair < len(k))
    lp, hp = low_pair.clip(0, len(k)-2), high_pair.clip(0, len(k)-2)
    # No second ridge (including a partly observed one) in the transition.
    count = np.c_[np.zeros(len(points), int), np.cumsum(~known | bright, axis=1)]
    complete &= (count[row, a] == count[row, lp+2]) & (count[row, hp] == count[row, b+1])
    left_air = np.maximum.accumulate(np.where(~air, k, -1), axis=1)[row, lp] + 1
    right_air = np.minimum.accumulate(np.where(~air, k, len(k))[:, ::-1], axis=1)[:, ::-1][row, hp+1] - 1
    # Interpolate the two material crossings at their true native positions.
    az, bz = (a-1).clip(0), (b+1).clip(max=len(k)-1)
    ga, gb = grey[row, a], grey[row, b]
    da, db = ga-grey[row, az], gb-grey[row, bz]
    fa = np.divide(ga-bright_level, da, out=np.ones_like(ga), where=da > 0).clip(0, 1)
    fb = np.divide(gb-bright_level, db, out=np.ones_like(gb), where=db > 0).clip(0, 1)
    zero = z0[row]+org[axis]
    bands = zero[:, None] + np.stack((a-fa, b+fb, left_air, lp+1, hp, right_air), axis=1)
    return row, bands, complete, known, z0+org[axis]


def _separated_from_anchor(preferred, witnesses, low, high, subjects, axis, vol, org, roi, threshold, native):
    """Prove ALL positions in a rival depth interval would cross observed air.

    At a fixed fraction of the chord from a known anchor, the possible points
    form a native-axis segment. Its maximum occurs at its endpoints or voxel
    planes. A single entirely dark cut excludes that whole band analytically.
    """
    air = min(threshold,native)
    axes = [k for k in range(3) if k!=axis]+[axis]
    scan = vol.transpose(tuple(2-k for k in axes))
    origin = org[axes]
    target = preferred[:,axes]-origin
    source = witnesses[:,:,axes]-origin
    low = low-org[axis]; high=high-org[axis]
    veto = np.zeros(len(low),bool)
    # All retained witness chords are at most two physical mesh edges long.
    for t in np.arange(1, 2*int(EDGE_LIMIT))/(2*EDGE_LIMIT):
        remaining = np.bincount(subjects[~veto], minlength=int(subjects.max()) + 1)
        # A unique survivor goes on to the full paper/air certification.
        ids = np.flatnonzero(~veto & (remaining[subjects] > 1))
        if not len(ids):
            break
        uv = (1-t)*source[ids,:,:2]+t*target[ids,None,:2]
        zl=(1-t)*source[ids,:,2]+t*low[ids,None]
        zh=(1-t)*source[ids,:,2]+t*high[ids,None]
        p = np.floor(uv).astype(int)
        k0=np.floor(zl).astype(int)
        # At most 16 possible native depths at the far endpoint; most cuts
        # span one or two voxels. Extra columns are masked explicitly.
        width=int(np.max(np.ceil(zh)-k0))+1
        k=k0[:,:,None]+np.arange(width)
        use=(k <= np.ceil(zh)[:,:,None])
        ok=(k>=0)&(k<scan.shape[2])
        if roi is not None:
            ok&=(k+origin[2]>=roi[0][axis])&(k+origin[2]<roi[1][axis])
        val=np.zeros(k.shape,float)
        frac=uv-p
        for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
            x,y=p[:,:,0]+dx,p[:,:,1]+dy
            weight=(frac[:,:,0] if dx else 1-frac[:,:,0])*(frac[:,:,1] if dy else 1-frac[:,:,1])
            inside=(x>=0)&(y>=0)&(x<scan.shape[0])&(y<scan.shape[1])
            if roi is not None:
                for d,value in enumerate((x,y)):
                    inside &= (value+origin[d]>=roi[0][axes[d]])&(value+origin[d]<roi[1][axes[d]])
            raw=scan[x.clip(0,scan.shape[0]-1)[:,:,None],
                     y.clip(0,scan.shape[1]-1)[:,:,None],k.clip(0,scan.shape[2]-1)]
            ok &= (weight[:,:,None]==0) | (inside[:,:,None] & (raw>0))
            val += weight[:,:,None]*raw
        witnessed=(ok | ~use).all(2)
        inside=(k>=zl[:,:,None])&(k<=zh[:,:,None])
        peak=np.where(inside,val,-np.inf).max(2)
        for end in (zl,zh):
            j=np.floor(end).astype(int)-k0
            lo=np.take_along_axis(val,j[:,:,None],axis=2)[:,:,0]
            hi=np.take_along_axis(val,np.minimum(j+1,width-1)[:,:,None],axis=2)[:,:,0]
            peak=np.maximum(peak,lo+(end-np.floor(end))*(hi-lo))
        veto[ids]=(witnessed & (peak<=air)).any(1)
    return veto


def _anchor_band_table(points, axis, reach, vol, org, roi, threshold, native):
    row, bounds, complete, _, _ = _native_bands(points, axis, reach, vol, org, roi, threshold, native)
    z = points[row, axis]
    contains = complete & (z > bounds[:, 0]) & (z < bounds[:, 1])
    out = np.full((len(points), 6), np.nan)
    out[row[contains]] = bounds[contains]
    return out


def _fixed_witness_profiles(q, witness, axes, reach, vol, org, roi, threshold, native):
    # Witnesses are drawn only from the original, fixed anchor set. The
    # candidates below were missing on entry and never update these points.
    # Each native-axis witness profile can therefore be computed exactly once.
    tables = []
    witness_rows = np.empty_like(witness)
    block = max(1, min(512, 32768//(2*reach+1)))
    for axis in range(3):
        which = np.flatnonzero(axes==axis)
        unique, inverse = np.unique(witness[which], return_inverse=True)
        table = np.empty((len(unique),6), dtype=float)
        for i in range(0,len(unique),block):
            band = slice(i, i+block)
            table[band] = _anchor_band_table(q[unique[band]],axis,reach,vol,org,roi,threshold,native)
        witness_rows[which] = inverse.reshape(witness[which].shape)
        tables.append(table)
    return tables, witness_rows


def _real_ring(ids, shape):
    dirs = ((1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1))
    flat, valid = zip(*(_step_sites(ids, dr, dc, shape) for dr, dc in dirs))
    return np.stack(flat, axis=1), np.stack(valid, axis=1)


def _masked_fan(points, ids, rings, active, start, fit, q):
    """Every newly completed face uses its actual fan and native orientation."""
    closed = active & np.roll(active, -1, axis=1)
    row, side = np.nonzero(closed)
    bad = ~closed.any(1)
    l = rings[row, side]
    r = rings[row, (side+1) % 6]
    tri = np.stack((points[row], q[l], q[r]), axis=1)
    area = _areas(tri)
    edges = tri[:, [1, 2, 0]] - tri
    for ref in (start, fit):
        normal = np.cross(ref[l]-ref[ids[row]], ref[r]-ref[ids[row]])
        norm = np.linalg.norm(normal, axis=1)
        unit = np.divide(normal, norm[:, None], out=np.zeros_like(normal), where=norm[:, None] > 0)
        longest = np.linalg.norm(np.cross(edges, unit[:, None]), axis=2).max(1)
        good = (norm > 1e-8) & (longest > 0) & (_dot(area, unit) >= longest)
        bad[row[~good]] = True
    return ~bad, row, tri


def _certify_band_fan(tri, owner, axis, minus, plus, nsites, vol, org, roi, threshold, native, *, envelope=None):
    """Bound the full native CT on the paper triangles and both air curtains.

    Each projected half-voxel square is a superset of the triangle portion.
    Trilinear values attain box extrema at corners. A mixed-threshold cell
    must have the outward sign on its four axial slopes, precluding a second
    paper band between the solid patch and either certified air slab.
    """
    axes = [k for k in range(3) if k != axis]+[axis]
    points = (tri-org)[..., axes]
    uv, height = points[:, :, :2], points[:, :, 2]
    d1, d2 = uv[:,1]-uv[:,0], uv[:,2]-uv[:,0]
    det = d1[:,0]*d2[:,1] - d1[:,1]*d2[:,0]
    valid = np.ones(nsites, bool)
    valid[owner[np.abs(det) <= 1e-8]] = False
    use = valid[owner]
    if not use.any():
        return valid
    uv, height, d1, d2, det, owner = (x[use] for x in (uv, height, d1, d2, det, owner))
    bottom = np.floor(2*uv.min(1)).astype(int)
    top = np.ceil(2*uv.max(1)).astype(int)
    size = top - bottom
    n = size.prod(1)
    tid = np.repeat(np.arange(len(n)), n)
    local = np.arange(len(tid)) - np.repeat(np.cumsum(n)-n, n)
    boxes = .5*(bottom[tid] + np.c_[local//size[tid,1], local%size[tid,1]])
    delta = np.array([[0.,0.],[.5,0.],[0.,.5],[.5,.5]])
    corners = boxes[:,None]+delta
    inside = np.ones(len(boxes), bool)
    for i in range(3):
        off = corners-uv[tid,i,None]
        edge = uv[tid,(i+1)%3]-uv[tid,i]
        side = (edge[:,0,None]*off[...,1]-edge[:,1,None]*off[...,0])*np.sign(det[tid,None])
        inside &= (side >= 0).any(1)
    boxes, corners, tid = boxes[inside], corners[inside], tid[inside]
    if not len(tid):
        return np.zeros(nsites, bool)
    dz1, dz2 = height[:,1]-height[:,0], height[:,2]-height[:,0]
    slope_u = (dz1*d2[:,1]-dz2*d1[:,1])/det
    slope_v = (d1[:,0]*dz2-d2[:,0]*dz1)/det
    uvrel = corners-uv[tid,0,None]
    depth = height[tid,0,None]+uvrel[...,0]*slope_u[tid,None]+uvrel[...,1]*slope_v[tid,None]
    min_height, max_height = height[tid].min(1), height[tid].max(1)
    low = np.clip(depth.min(1), min_height, max_height)
    high = np.clip(depth.max(1), min_height, max_height)
    site = owner[tid]
    if envelope is not None:
        # Extend the solid interval to enclose the entire swept patch in this chart.
        low = low + envelope[0][site]
        high = high + envelope[1][site]
    base = np.floor(boxes).astype(int)
    l, h = minus[site], plus[site]
    k0 = np.floor(low+l-.5).astype(int)
    k1 = np.ceil(high+h+.5).astype(int)
    scan = vol.transpose(tuple(2-k for k in axes))
    frac = corners-base[:,None]
    u,v = frac[...,0],frac[...,1]
    weights = np.stack(((1-u)*(1-v),u*(1-v),(1-u)*v,u*v),axis=-1)
    paper=max(threshold,native+.5)
    air=min(threshold,native)
    # A missing contributor rejects every face that owns this half-voxel box.
    uv_inside = ((base >= 0) & (base+1 < np.asarray(scan.shape[:2]))).all(1)
    if roi is not None:
        lo_roi,hi_roi = (np.asarray(v)[axes]-org[axes] for v in roi)
        uv_inside &= ((base >= lo_roi[:2]) & (base+1 < hi_roi[:2])).all(1)
    # k0..k1-1 are exactly the original layers. Checking their extrema is
    # equivalent to checking the bounds and the rectangular ROI on every row.
    if (k1 < k0).any():
        raise ValueError("Negative native slab extent")
    whole = uv_inside & (k0 >= 0) & (k1 < scan.shape[2])
    if roi is not None:
        whole &= (k0 >= lo_roi[2]) & (k1 < hi_roi[2])
    valid[site[(k1 > k0) & ~whole]] = False

    def check_cells(ci, kk):
        chosen = valid[site[ci]]
        if not chosen.any():
            return
        ci, kk = ci[chosen], kk[chosen]
        x,y = base[ci].T
        corner = np.stack([scan[x+dx,y+dy,kk+z] for dx,dy in ((0,0),(1,0),(0,1),(1,1))
                           for z in (0,1)],axis=1).reshape(-1,4,2)
        values = weights[ci] @ corner
        v0 = values[:,:,0]
        slope = values[:,:,1]-v0
        bad = (corner==0).any((1,2))

        def bounds(lo,hi):
            a = np.maximum(0.,lo-kk); b=np.minimum(1.,hi-kk)
            aa,bb = v0+a[:,None]*slope,v0+b[:,None]*slope
            return a<=b,np.minimum(aa.min(1),bb.min(1)),np.maximum(aa.max(1),bb.max(1))

        hit, floor, _ = bounds(low[ci],high[ci])
        bad |= hit & (floor<=paper)
        for sign, offset in ((-1,l[ci]),(1,h[ci])):
            hit, _, peak = bounds(low[ci]+offset-.5,high[ci]+offset+.5)
            bad |= hit & (peak>air)
            hit, floor, peak = bounds(low[ci]+np.minimum(0.,offset-.5),high[ci]+np.maximum(0.,offset+.5))
            bad |= hit & (floor<=paper) & (peak>=paper) & ((sign*slope).max(1)>0)
        valid[site[ci[bad]]] = False

    # Test actual cells from this very rasterisation first. Every rejection
    # uses the unchanged eight-corner predicate above; no sampled success is
    # accepted. Surviving owners subsequently receive their entire certificate.
    run = np.flatnonzero(np.r_[True, tid[1:] != tid[:-1], True])
    start, width = run[:-1], np.diff(run)
    picks = np.unique((start[:,None] + (width[:,None]-1)*np.arange(5)//4).ravel())
    picks = picks[valid[site[picks]] & (k1[picks] > k0[picks])]
    if len(picks):
        middle = .5*(low[picks]+high[picks])
        heights = np.column_stack((middle, middle+l[picks], middle+h[picks]))
        sample = np.clip(np.floor(heights).astype(np.intp), k0[picks,None], k1[picks,None]-1)
        check_cells(np.repeat(picks, 3), sample.ravel())

    keep = np.flatnonzero(valid[site] & (k1 > k0))
    layers = k1[keep]-k0[keep]
    cell = np.repeat(keep, layers)
    k = k0[cell]+np.arange(len(cell))-np.repeat(np.cumsum(layers)-layers,layers)
    for i in range(0,len(cell),16384):
        check_cells(cell[i:i+16384], k[i:i+16384])
    return valid

def _segment_has_native_support(a, b, vol, org, roi):
    """Every voxel with nonzero interpolation weight along the whole segment is observed."""
    local = np.stack((a, b)).astype(np.float64) - org
    if not np.isfinite(local).all():
        return False
    low = np.floor(local.min(axis=0)).astype(np.intp)
    high = np.ceil(local.max(axis=0)).astype(np.intp)
    if np.any(low < 0) or np.any(high >= np.array(vol.shape[::-1])):
        return False
    extent = tuple(slice(i, j+1) for i, j in zip(low[::-1], high[::-1]))
    inside = roi is None or (np.all(low+org >= roi[0]) and np.all(high+org < roi[1]))
    if inside and np.all(vol[extent] != 0):
        return True

    # The interpolation stencil is constant inside each piece between native
    # grid planes. Endpoints plus one midpoint per piece cover all contributors.
    start, stop = local
    direction = stop - start
    nodes = [0., 1.]
    for ax in range(3):
        if direction[ax] != 0.:
            crossings = np.arange(low[ax]+1, high[ax], dtype=float)
            t = (crossings-start[ax]) / direction[ax]
            nodes.extend(t[(t > 0.) & (t < 1.)])
    cuts = np.unique(nodes)
    samples = np.concatenate((cuts, (cuts[1:]+cuts[:-1])*.5))
    points = np.clip(start + samples[:,None]*direction, np.minimum(start,stop), np.maximum(start,stop))
    lo = np.floor(points).astype(np.intp)
    hi = np.ceil(points).astype(np.intp)
    if roi is not None and (np.any(lo+org < roi[0]) or np.any(hi+org >= roi[1])):
        return False
    for x in (lo[:,0], hi[:,0]):
        for y in (lo[:,1], hi[:,1]):
            for z in (lo[:,2], hi[:,2]):
                if np.any(vol[z,y,x] == 0):
                    return False
    return True


def _centroid_evidence(tri, owner, axis, minus, plus, vol, org, threshold, native):
    """The same paper and two air-centre samples used by the complete fan rule."""
    centre = tri.mean(1)
    valid = np.ones(len(tri), bool)
    for side in (0, -1, 1):
        xyz = centre.copy()
        if side:
            offsets = minus if side < 0 else plus
            xyz[:,axis] += offsets[owner]
        grey = ndimage.map_coordinates(vol,(xyz-org)[:,::-1].T,order=1,mode="constant",
                                       cval=np.nan,prefilter=False,output=np.float64)
        observed = np.isfinite(grey) & (grey > 0)
        observed &= (grey > max(threshold,native+.5)) if side == 0 else (grey <= min(threshold,native))
        valid &= observed
    return valid


def _follow_band_batch(ids, witnesses, front, axis, preferred, q, s, live, initial, old_state,
                       geometry, start, fit, shape, vol, org, threshold, native, roi, max_shift, reach,
                       descriptors):
    """Intersect CT bands with the exact depth interval allowed by the live edges."""
    n = len(ids)
    stats = dict(no_feasible_edge_interval=0, uncertified_anchor_or_ray=0, ruled_out_by_air_cut=0, no_trackable_band=0, ambiguous_bands=0,
                 single_band=0, rejected_by_scan_or_fan=0,
                 recovered_geometry=0, recovered_independently=0, added_without_prior=0)
    rings, inside = _real_ring(ids, shape)
    ring_live = inside & live[rings]
    card = [0,1,3,4]
    # Export the tangential coordinates before computing edge spheres. A
    # clipped ring slot on an actual outer boundary must never become an edge.
    preferred = preferred.astype(np.float32).astype(float)
    axes = [i for i in range(3) if i != axis]
    nc = q[rings[:,card]]
    in_plane = nc[:,:,axes] - preferred[:,None,axes]
    slack = EDGE_LIMIT**2 - np.sum(in_plane**2, axis=2)
    distance = np.sqrt(np.maximum(0., slack))
    cc = ring_live[:,card]
    physical_step = np.linalg.norm(fit[rings[:,card]]-fit[ids,None],axis=2)
    local_step = np.min(np.where(inside[:,card],physical_step,np.inf),axis=1)
    low = np.max(np.where(cc,nc[:,:,axis]-distance,-np.inf),axis=1)
    high = np.min(np.where(cc,nc[:,:,axis]+distance,np.inf),axis=1)
    feasible = (cc.any(1) & (low <= high) & ~(cc & (slack < 0)).any(1)
                & (ring_live & np.roll(ring_live,-1,axis=1)).any(1))
    stats["no_feasible_edge_interval"] = int((~feasible).sum())
    if not feasible.any():
        return stats
    reference_z = q[witnesses,axis]
    anchored = np.isfinite(descriptors).all((1,2))
    with np.errstate(invalid="ignore",divide="ignore"):
        fraction = np.median((reference_z-descriptors[:,:,0]) /
                             (descriptors[:,:,1]-descriptors[:,:,0]),axis=1)
    left_lo = (descriptors[:,:,2]-reference_z).max(1)
    left_hi = (descriptors[:,:,3]-reference_z).min(1)
    right_lo = (descriptors[:,:,4]-reference_z).max(1)
    right_hi = (descriptors[:,:,5]-reference_z).min(1)
    anchored &= (left_hi-left_lo >= 1.) & (right_hi-right_lo >= 1.)
    row, bands, complete, known, origin = _native_bands(preferred,axis,reach,vol,org,roi,threshold,native)
    # Missing data or a truncated, unbracketed ridge in the entire feasible
    # interval prevents any claim of a unique trackable band.
    levels = origin[:,None]+np.arange(2*reach+1)
    censor = (((levels >= np.floor(low[:,None])) & (levels <= np.ceil(high[:,None])) & ~known).any(1)
              | (low < levels[:,0]+1.) | (high > levels[:,-1]-1.))
    overlap = (bands[:,1]>low[row]) & (bands[:,0]<high[row])
    censor[row[overlap & ~complete]] = True
    usable = feasible & anchored & ~censor
    stats["uncertified_anchor_or_ray"] = int((feasible & ~usable).sum())
    # Necessary (not sampled) compatibility with one full voxel of both air
    # curtains. Any second physically possible interval forces abstention.
    l = np.maximum.reduce((low[row], bands[:,0], bands[:,2]-left_hi[row]+1.,
                           bands[:,4]-right_hi[row]+1.))
    h = np.minimum.reduce((high[row], bands[:,1], bands[:,3]-left_lo[row]-1.,
                           bands[:,5]-right_lo[row]-1.))
    possible = usable[row] & complete & (l <= h) & overlap
    count = np.bincount(row[possible], minlength=n)
    competing = np.flatnonzero(possible & (count[row] > 1))
    if len(competing):
        subjects=row[competing]
        separated = _separated_from_anchor(preferred[subjects],q[witnesses[subjects]],l[competing],h[competing],
                                           subjects,axis,vol,org,roi,threshold,native)
        possible[competing[separated]] = False
        stats["ruled_out_by_air_cut"] = int(separated.sum())
        count = np.bincount(row[possible], minlength=n)
    stats["no_trackable_band"] = int((usable & (count==0)).sum())
    stats["ambiguous_bands"] = int((count > 1).sum())
    pick = np.flatnonzero(possible & (count[row] == 1))
    if not len(pick):
        return stats
    row, bands, l, h = row[pick], bands[pick], l[pick], h[pick]
    stats["single_band"] = len(row)
    desired = np.clip(bands[:,0]+fraction[row]*(bands[:,1]-bands[:,0]),l,h)
    # Every native axial sample in the feasible region is available as a
    # fallback. The interval is at most twice the fixed cardinal edge limit.
    integer = np.ceil(l[:,None]) + np.arange(2*int(EDGE_LIMIT)+1)
    alt = np.c_[desired,.5*(l+h),l,h,integer]
    alt[(alt < l[:,None]) | (alt > h[:,None])] = np.nan
    order = np.argsort(np.where(np.isfinite(alt),np.abs(alt-desired[:,None]),np.inf),axis=1,kind="stable")
    alt = np.take_along_axis(alt,order,axis=1).astype(np.float32).astype(float)
    # Both rail witness triangles occur in every completed fan, even at an
    # outside front. Their original centre checks can be batched across depth
    # alternatives. Skip an entire iteration only when every active candidate
    # already fails one of these tests; otherwise retain the original ray batch.
    ri, ai = np.nonzero(np.isfinite(alt) & (alt>=l[:,None]) & (alt<=h[:,None])
                        & (alt>bands[:,0,None]) & (alt<bands[:,1,None]))
    rail_possible = np.zeros(alt.shape, bool)
    if len(ri):
        pts = preferred[row[ri]].copy()
        z = alt[ri,ai]; pts[:,axis] = z
        anchors = q[witnesses[row[ri]]]
        tri = np.concatenate((np.stack((pts,anchors[:,0],anchors[:,2]),axis=1),
                              np.stack((pts,anchors[:,2],anchors[:,1]),axis=1)))
        owners = np.tile(np.arange(len(ri)),2)
        minus = np.minimum(left_hi[row[ri]],bands[ri,3]-z)-.5
        plus = np.maximum(right_lo[row[ri]],bands[ri,4]-z)+.5
        ok = _centroid_evidence(tri,owners,axis,minus,plus,vol,org,threshold,native)
        rail_possible[ri,ai] = ok.reshape(2,-1).all(0)
    done = np.zeros(len(row),bool)
    seen_depths = np.full_like(alt,np.nan)
    for attempt in range(alt.shape[1]):
        if done.all():
            break
        z = alt[:,attempt]
        take = ~done & np.isfinite(z) & (z>=l)&(z<=h)&(z>bands[:,0])&(z<bands[:,1])
        if attempt:
            take &= ~(seen_depths[:,:attempt] == z[:,None]).any(1)
        seen_depths[:,attempt] = z
        b = np.flatnonzero(take)
        if not rail_possible[b,attempt].any():
            continue
        rr = row[b]; idx = ids[rr]
        points = preferred[rr].copy();points[:,axis] = z[b]
        minus = np.minimum(left_hi[rr],bands[b,3]-z[b]) - .5
        plus = np.maximum(right_lo[rr],bands[b,4]-z[b]) + .5
        limit_left = np.maximum(left_lo[rr],bands[b,2]-z[b])
        limit_right = np.minimum(right_hi[rr],bands[b,5]-z[b])
        safe = ((minus-.5 >= limit_left) & (plus+.5 <= limit_right)
                & _material_valid(points,vol,org,threshold,native,roi))
        root = witnesses[rr]
        # The reference rays and the candidate must also correspond in 3-D.
        # Bound remote chords to at most two native mesh edges.
        chord = np.linalg.norm(q[root]-points[:,None],axis=2)
        safe &= (chord <= 2*EDGE_LIMIT).all(1)
        act = ring_live[rr]
        touch = q[rings[rr]]
        safe &= ~(act[:,card] & (np.linalg.norm(touch[:,card]-points[:,None],axis=2)>EDGE_LIMIT)).any(1)
        # A cardinal edge with no neighbouring triangle falls outside the face
        # certificate. Its interpolated grey can be bright across an unknown
        # voxel. Check its actual interpolation support before adding the site.
        dangling = act & ~np.roll(act, 1, axis=1) & ~np.roll(act, -1, axis=1)
        for owner, side in zip(*np.nonzero(dangling[:,card] & safe[:,None])):
            if safe[owner] and not _segment_has_native_support(
                    points[owner], touch[owner,card[side]], vol, org, roi):
                safe[owner] = False
        live_owner, live_side = np.nonzero(act & safe[:,None])
        if len(live_owner):
            through = _connected(points[live_owner],touch[live_owner,live_side],vol,org,threshold,native)
            safe[live_owner[~through]] = False
        selected = np.flatnonzero(safe)
        if len(selected):
            source = np.repeat(selected,4)
            through = _connected(points[source],q[root[selected].ravel()],vol,org,threshold,native)
            safe[source[~through]] = False
        sel = np.flatnonzero(safe)
        if not len(sel):
            continue
        prim_ok, owner, tri = _masked_fan(points[sel],idx[sel],rings[rr[sel]],act[sel],start,fit,q)
        # Besides actual mesh faces, certify both observed sides of the
        # bracketing rail. Front extrapolation includes its fixed second row.
        qr = q[root[sel]]
        tri_parts = [tri, np.stack((points[sel],qr[:,0],qr[:,2]),axis=1),
                          np.stack((points[sel],qr[:,2],qr[:,1]),axis=1)]
        keys = [owner,np.arange(len(sel)),np.arange(len(sel))]
        back = np.flatnonzero(front[rr[sel]])
        if len(back):
            tri_parts += [qr[back][:,[0,2,3]], qr[back][:,[2,1,3]]]
            keys += [back,back]
        tri, owner = np.concatenate(tri_parts), np.concatenate(keys)
        # Cheap necessary samples eliminate unphysical trials before the
        # proof over every point of each complete triangle and both air slabs.
        observed = _centroid_evidence(tri,owner,axis,minus[sel],plus[sel],vol,org,threshold,native)
        prim_ok[owner[~observed]] = False
        eligible_faces = prim_ok[owner]
        if eligible_faces.any():
            cert = _certify_band_fan(tri[eligible_faces],owner[eligible_faces],axis,minus[sel],plus[sel],
                                     len(sel),vol,org,roi,threshold,native)
            prim_ok &= cert
        winners = sel[prim_ok]
        former = winners[geometry[idx[winners]]]
        same = np.linalg.norm(points[former]-initial[idx[former]],axis=1) <= min(max_shift,4.)
        close = former[same]
        if len(close):
            same[same.copy()] = _connected(initial[idx[close]],points[close],vol,org,threshold,native)
        direct = former[same]
        independent = [k for k in former[~same] if _confirmed_intervening_air(
            initial[idx[k]],points[k],axis,(-minus[k]-.5,plus[k]-.5),
            local_step[rr[k]],vol,org,roi,threshold,native)]
        fresh = winners[~geometry[idx[winners]]]
        admit = np.r_[direct,fresh,np.asarray(independent,dtype=np.intp)]
        q[idx[admit]] = points[admit]
        s[idx[admit]] = 3
        s[idx[direct]] = old_state[idx[direct]]
        live[idx[admit]] = True
        done[b[admit]] = True
        stats["recovered_geometry"] += len(direct)
        stats["recovered_independently"] += len(independent)
        stats["added_without_prior"] += len(fresh)
    stats["rejected_by_scan_or_fan"] = int((~done).sum())
    return stats


def _bridge_measured_bands(q,s,live,anchors,initial,old_state,entry,prior,allowed,start,fit,shape,
                           vol,org,threshold,native,roi,max_shift,reach):
    """One fixed-front step on measured papyrus; global scope remains the input domain."""
    if not np.isfinite(reach) or reach < 2:
        raise ValueError("native CT profile reach must cover at least two voxels")
    reach = int(np.ceil(reach))
    # All positions are in a bounded scan. An even longer span has no samples.
    reach = min(reach,max(vol.shape))
    candidates = (~live & allowed.ravel() & (entry | ((old_state==0) & ~prior)))
    ids = np.flatnonzero(candidates)
    witness, front = _front_anchors(ids,anchors.ravel(),shape)
    supported = witness[:,0] >= 0
    ids,witness,front = ids[supported],witness[supported],front[supported]
    report = dict(candidate_ceiling=len(ids),rail_sites=int((~front).sum()),
                  one_step_front_sites=int(front.sum()),profile_reach_vox=reach,
                  no_feasible_edge_interval=0,uncertified_anchor_or_ray=0,ruled_out_by_air_cut=0,no_trackable_band=0,ambiguous_bands=0,
                  single_band=0,rejected_by_scan_or_fan=0,recovered_geometry=0,
                  recovered_independently=0,added_without_prior=0)
    if not len(ids):
        return report
    displacements = q[witness] - fit[witness]
    a = np.linalg.norm(fit[witness[:,0]]-fit[ids],axis=1)
    b = np.linalg.norm(fit[witness[:,1]]-fit[ids],axis=1)
    wi = np.divide(a,a+b,out=np.full_like(a,.5),where=a+b>0)
    prediction = fit[ids]+(1.-wi[:,None])*displacements[:,0]+wi[:,None]*displacements[:,1]
    if front.any():
        root = witness[front]
        inward = np.linalg.norm(fit[ids[front]]-fit[root[:,2]],axis=1)
        back = np.linalg.norm(fit[root[:,2]]-fit[root[:,3]],axis=1)
        ratio = np.divide(inward,back,out=np.zeros_like(inward),where=back>0)
        prediction[front] = (fit[ids[front]]+displacements[front,2]
                             +ratio[:,None]*(displacements[front,2]-displacements[front,3]))
    south,_ = _step_sites(ids,1,0,shape); north,_ = _step_sites(ids,-1,0,shape)
    east,_ = _step_sites(ids,0,1,shape); west,_ = _step_sites(ids,0,-1,shape)
    normals = np.cross(fit[south]-fit[north],fit[east]-fit[west])
    axes = np.argmax(np.abs(normals),axis=1)
    tables, witness_rows = _fixed_witness_profiles(q,witness,axes,reach,vol,org,roi,threshold,native)
    r,c=np.divmod(ids,shape[1]); colours=2*(r%2)+c%2
    for colour in range(4):
        for axis in range(3):
            group = np.flatnonzero((colours==colour)&(axes==axis))
            for offset in range(0,len(group),24):
                k=group[offset:offset+24]
                stats=_follow_band_batch(ids[k],witness[k],front[k],axis,prediction[k],q,s,live,initial,
                                         old_state,entry,start,fit,shape,vol,org,threshold,native,roi,max_shift,reach,
                                         tables[axis][witness_rows[k]])
                for name,value in stats.items():
                    report[name]+=value
    return report


def guard_export_geometry(xyz, state, start, fit, vol, org, threshold, native_threshold,
                          *, roi=None, fallback_xyz=None, fallback_state=None,
                          preserve_existing=False, absolute_overlay=False, hole_domain=None, measured_band_reach=None,
                          max_shift=4.0, region=None):
    """Certify the grid after all placement and material passes, including reopenings.

    With preserve_existing, an edge longer than eight voxels may remain at
    its original index, up to its previous float32-exported length. A face
    may keep an orientation defect at the same index, subject to the
    corresponding reference normal and original support. Newly supported
    primitives receive the absolute checks. Without the option, all
    delivered primitives receive the absolute checks. An absolute overlay also
    applies these bounds when the field has no authenticated predecessor mesh.
    A hole domain is supplied only by a globally delivered upstream branch.
    """
    org = np.asarray(org, dtype=np.float64)
    mesh_input = np.asarray(xyz, dtype=np.float32).astype(float, order="C")
    states = np.array(state, copy=True, order="C")
    start_grid = np.asarray(start, float)
    fit_grid = np.asarray(fit, dtype=np.float32).astype(float)
    if (mesh_input.ndim != 3 or mesh_input.shape[-1] != 3 or mesh_input.shape[:-1] != states.shape
            or mesh_input.shape != start_grid.shape or mesh_input.shape != fit_grid.shape):
        raise ValueError("expected equal XYZ grids and matching vertex states")
    if ((fallback_xyz is None) != (fallback_state is None)
            or (preserve_existing and fallback_xyz is None)):
        raise ValueError("a precorrection reference requires both positions and states")
    if fallback_xyz is not None and (np.shape(fallback_xyz) != mesh_input.shape
                                      or np.shape(fallback_state) != states.shape):
        raise ValueError("precorrection grid must match the exported grid")
    if measured_band_reach is not None and (not absolute_overlay or hole_domain is None):
        raise ValueError("measured band recovery requires an absolute overlay and an allowed domain")
    if hole_domain is not None:
        hole_domain = np.asarray(hole_domain, bool)
        if hole_domain.shape != states.shape:
            raise ValueError("hole domain must match the mesh")
    if not np.isfinite(max_shift) or max_shift < 0:
        raise ValueError("expected a nonnegative movement bound")
    q, s = mesh_input.reshape(-1, 3), states.ravel()
    start_flat, fit_flat = start_grid.reshape(-1, 3), fit_grid.reshape(-1, 3)
    base = (np.asarray(fallback_xyz, np.float32).reshape(-1, 3).astype(float)
            if fallback_xyz is not None else q)
    prior = (np.asarray(fallback_state).ravel() > 0 if fallback_state is not None
             else np.zeros(s.size, bool))
    prior &= np.isfinite(base).all(1)
    old_state = s.copy() if hole_domain is not None else None
    live = s > 0
    entered = int(live.sum())
    if entered and native_threshold is None:
        raise ValueError("material certificate missing for delivered vertices")
    ids = np.flatnonzero(live)
    good = np.isfinite(start_flat[ids]).all(1) & np.isfinite(fit_flat[ids]).all(1)
    if entered:
        good &= _material_valid(q[ids], vol, org, threshold, native_threshold, roi)
    live[ids[~good]] = False
    s[~live] = 0
    # A field changes the reference support. Without an authenticated predecessor,
    # absolute bounds are the intersection with every possible historical guard.
    entry = live.copy() if hole_domain is not None else None
    mesh = _Mesh(live.reshape(states.shape), start_flat, fit_flat, base, prior,
                 preserve_existing and not absolute_overlay)
    primitives = np.arange(len(mesh.vertices))
    # Sentinel indexed by empty incidence slots; stays false.
    broken = np.r_[mesh.defects(q, primitives), False]
    initial_edges = int(broken[:mesh.nedges].sum())
    initial_faces = int(broken[mesh.nedges:].sum())
    rows, cols = np.indices(states.shape)
    colours = (2*(rows % 2) + cols % 2).ravel()
    moved = withheld = retained_moved = 0
    readmitted = isolated = 0
    coupled_moves = coupled_edges = coupled_faces = veto = shape_veto = 0
    crown = None
    initial = q
    if broken.any():
        initial = q.copy()
        moved = _repair(mesh, q, live, fit_flat, initial, base, prior, colours, broken,
                        vol, org, threshold, native_threshold, roi, max_shift)
        coupled_moves, coupled_edges, coupled_faces, veto, shape_veto = _coupled_repair(
            mesh, q, initial, broken, vol, org, threshold, native_threshold, roi, max_shift)
        moved += coupled_moves
        if measured_band_reach is not None:
            crown = _crown_repair(mesh, q, initial, live & hole_domain.ravel(), broken, start_flat,
                                  fit_flat, vol, org, threshold, native_threshold, roi, max_shift,
                                  measured_band_reach)
            moved += crown["vertices_moved"]
        # Remove one endpoint of each remaining conflict. Prefer vertices incident
        # to the most failing primitives; a four-colour batch never shares any.
        rounds = []
        while broken.any():
            degree = broken[mesh.incident].sum(1)
            top = np.flatnonzero(degree == degree.max())
            group = np.bincount(colours[top], minlength=4).argmax()
            drop = top[colours[top] == group]
            broken[mesh.incident[drop]] = False
            live[drop] = False
            rounds.append(drop)
            withheld += len(drop)
        readmitted, isolated = _readmit_redundant(mesh, q, live, rounds, vol, org, threshold, native_threshold, roi)
        s[~live] = 0
        retained_moved = int(np.count_nonzero(live & np.any(q != initial, axis=1)))
        # Audit the final serialized mesh independently of rollback bookkeeping.
        remaining = mesh.counts(q, live)
        if remaining != (0, 0):
            raise RuntimeError("exported mesh failed its final geometry audit")
    holes = lacunae = measured = None
    geometry_restores = 0
    if hole_domain is not None:
        anchors = live.reshape(states.shape).copy()
        holes = _bridge_holes(q, s, live, initial, old_state, entry, prior, hole_domain, start_flat,
                              fit_flat, states.shape, vol, org, threshold, native_threshold, roi, max_shift)
        lacunae = _bridge_small_lacunae(q, s, live, anchors, initial, old_state, entry, prior, hole_domain,
                                       start_flat, fit_flat, states.shape, vol, org, threshold,
                                       native_threshold, roi, max_shift)
        geometry_restores = (holes["restored_geometry"] + lacunae["same_material_geometry"]
                             + lacunae["independently_replaced"])
        if measured_band_reach is not None:
            measured = _bridge_measured_bands(q,s,live,anchors,initial,old_state,entry,prior,hole_domain,
                                              start_flat,fit_flat,states.shape,vol,org,threshold,
                                              native_threshold,roi,max_shift,measured_band_reach)
            recovered = measured["recovered_geometry"] + measured["recovered_independently"]
            geometry_restores += recovered
            if recovered or measured["added_without_prior"]:
                # The original primitive table excludes previously missing sites.
                # Rebuild it on the complete emitted float32 support, including all
                # edges between two new sites and all triangles at the outer border.
                entire = _Mesh(live.reshape(states.shape),start_flat,fit_flat,base,prior,False)
                if entire.counts(q,live) != (0,0):
                    raise RuntimeError("complete measured-band export failed its absolute geometry audit")
                if not _material_valid(q[live],vol,org,threshold,native_threshold,roi).all():
                    raise RuntimeError("complete measured-band export failed its native material audit")
        changed_support = geometry_restores or holes["restored_without_prior"] or lacunae["without_prior"]
        if changed_support and mesh.counts(q, live) != (0, 0):
            raise RuntimeError("exported mesh failed audit after local recovery")
    if moved and live.any() and not _material_valid(q[live], vol, org, threshold, native_threshold, roi).all():
        raise RuntimeError("exported mesh failed its final native CT audit")
    region_stats = None
    if region is not None:
        if not absolute_overlay:
            raise ValueError("field registration requires the absolute geometry policy")
        if __package__:
            from . import regional_placement
        else:
            import regional_placement
        region_stats = regional_placement.register(
            q, live, states.shape, start_flat, fit_flat, vol, org, threshold,
            native_threshold, roi, region.get("observation"))
    policy = "absolute over internal reference" if absolute_overlay else ("same-index inherited" if preserve_existing else "absolute")
    evidence = dict(policy=policy,
                    input_delivered=entered, withheld_support_or_material=int((~good).sum()),
                    input_edge_violations=initial_edges, input_face_violations=initial_faces,
                    geometry_moves=moved, retained_moved_vertices=retained_moved, withheld_geometry=withheld-readmitted-geometry_restores,
                    withheld_before_readmission=withheld, readmitted_geometry=readmitted,
                    readmitted_without_primitive=isolated,
                    coupled_moves=coupled_moves, coupled_repaired_edges=coupled_edges,
                    coupled_repaired_faces=coupled_faces, coupled_material_vetoes=veto,
                    coupled_subvoxel_face_vetoes=shape_veto,
                    final_delivered=int(live.sum()),
                    edge_violations_after=0, face_violations_after=0, dark_after=0)
    if holes is not None:
        evidence["isolated_holes"] = holes
        evidence["small_lacunae"] = lacunae
    if measured is not None:
        evidence["measured_bands"] = measured
    if crown is not None:
        evidence["crown_repair"] = crown
    if region_stats is not None:
        evidence["regional_registration"] = region_stats
    return mesh_input, states, evidence
