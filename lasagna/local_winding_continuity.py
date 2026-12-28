"""Track a signed neighbouring winding on a fitted grid using CT and the known start only.

The original fit supplies coordinates and orientation. The independent named winding
surfaces used by the benchmark are deliberately not inputs to this module.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

if __package__:
    from .winding_phase_field import WindingDensity
else:
    from winding_phase_field import WindingDensity


# All distances are native CT voxels for the PHerc0139 pilot. The crop is ZYX.
HALF_PROFILE = 32
MIN_GAP = 12
EDGE_LIMIT = 8.0


def _grey(vol, org, points, roi=None):
    # SciPy's "constant" mode rejects centres outside [0, n - 1], including
    # nonfinite coordinates. Apply the half-open user ROI in base XYZ as well.
    coords = (points.reshape(-1, 3) - org)[:, ::-1].T
    values = ndi.map_coordinates(vol, coords, order=1, mode="constant", cval=np.nan,
                                 output=np.float32, prefilter=False).reshape(points.shape[:-1])
    if roi is not None:
        inside = ((points >= roi[0]) & (points < roi[1])).all(-1)
        values[~inside] = np.nan
    return values


def _profiles(fit, normal, offsets, vol, org, roi):
    pts = fit.reshape(-1, 3)
    unit = normal.reshape(-1, 3)
    result = np.empty((len(pts), len(offsets)), dtype=np.float32)
    # Tiles keep xyz, validity and interpolation buffers bounded. Each native
    # sample is independent of other rows, including along an ROI boundary.
    count = max(1, 128 * 1024 // len(offsets))
    def sample(first):
        rows = slice(first, first + count)
        # Keep absolute positions in their input precision. The CT profile
        # itself is float32. Write one coordinate plane at a time, avoiding a
        # second full XYZ buffer and an implicit stack inside SciPy.
        dtype = np.result_type(pts.dtype, unit.dtype, offsets.dtype, np.asarray(org).dtype)
        coordinates = np.empty((3, len(pts[rows]), len(offsets)), dtype=dtype)
        inside = np.ones(coordinates.shape[1:], dtype=bool) if roi is not None else None
        for axis in range(3):
            world = pts[rows, axis, None] + unit[rows, axis, None] * offsets
            coordinates[2-axis] = world - org[axis]
            if inside is not None:
                inside &= (world >= roi[0][axis]) & (world < roi[1][axis])
        values = ndi.map_coordinates(vol, coordinates, order=1, mode="constant", cval=np.nan,
                                     output=np.float32, prefilter=False)
        if inside is not None:
            values[~inside] = np.nan
        result[rows] = values
    chunks = range(0, len(pts), count)
    if len(chunks) >= 6:
        with ThreadPoolExecutor(max_workers=min(6, len(chunks))) as pool:
            list(pool.map(sample, chunks))
    else:
        for first in chunks:
            sample(first)
    return result.reshape(*fit.shape[:2], -1)


class FitProfiles:
    """Share CT samples for two orientations of the same fitted normals.

    Offsets run along the canonical fitted axis. A reversed normal indexes
    the same measurements in reverse order without averaging adjacent rays.
    """

    def __init__(self, fit, vol, org, roi):
        self.fit, self.vol, self.org, self.roi = fit, vol, org, roi
        self.normal = None
        self.values = None
        self.low = self.high = 0

    def sample(self, normal, offsets):
        lo, hi = int(offsets[0]), int(offsets[-1])
        if self.values is None:
            # The oriented round trip examines the 50 native voxels on either
            # side of this same fit. Include their common support on first use.
            self.low, self.high = min(lo, -50), max(hi, 50)
            span = np.arange(self.low, self.high + 1, dtype=np.float32)
            self.normal = normal
            self.values = _profiles(self.fit, normal, span, self.vol, self.org, self.roi)
        # All callers use consecutive integer offsets. Only reuse data where
        # the requested direction matches the original direction or its negative.
        same = np.all(normal == self.normal, axis=-1)
        if lo >= self.low and hi <= self.high:
            forward = self.values[..., lo - self.low : hi - self.low + 1]
            if np.all(same):
                return forward
            reversed_rows = np.all(normal == -self.normal, axis=-1)
            if (-hi >= self.low and -lo <= self.high) and np.all(same | reversed_rows):
                backward = self.values[..., -hi - self.low : -lo - self.low + 1][..., ::-1]
                result = forward.copy()
                result[~same] = backward[~same]
                return result
        return _profiles(self.fit, normal, offsets, self.vol, self.org, self.roi)


def _target_offset(profiles, offsets, height, anchored, threshold):
    # Advancing a whole window after a majority vote can keep a dark valley or
    # skip a winding locally. Measure the first sustained dark interval from the
    # anchored start *on each ray*. A hole in acquisition invalidates the ray.
    dims = height.shape
    reference = np.full(dims, np.nan, np.float32)
    gap = np.zeros(dims, dtype=np.int16)
    started = np.zeros(dims, dtype=bool)
    know = anchored.copy()
    chosen = np.zeros(dims, dtype=bool)
    second_boundary = np.full(dims, np.nan, np.float32)
    for i, t in enumerate(offsets):
        v = profiles[..., i]
        rel = t + height
        near = np.abs(rel) <= 6
        started |= near & np.isfinite(v) & (v > threshold)
        relevant = rel >= -6
        know &= ~relevant | np.isfinite(v)
        cross = (rel > 2) & started & know
        paper = v > threshold
        closed_gap = cross & paper & (gap >= MIN_GAP)
        second = closed_gap & chosen & ~np.isfinite(second_boundary)
        second_boundary[second] = t - 0.5*gap[second]
        arrived = closed_gap & ~chosen
        if arrived.any():
            # Take the centre of the first bright lamina. A deep second lamina
            # in the same thick packet must not dominate a brighter maximum.
            kmax = min(i + 9, len(offsets))
            prof = profiles[..., i:kmax][arrived]
            continuous = np.minimum.accumulate(np.isfinite(prof) & (prof > threshold), axis=-1)
            weights = np.where(continuous, np.minimum(32., np.maximum(1., prof - threshold)), 0.)
            reference[arrived] = t + (weights * np.arange(kmax-i)).sum(-1) / np.maximum(weights.sum(-1), 1.)
            chosen |= arrived
        gap = np.where(cross & ~paper, gap + 1, 0).astype(np.int16)
    # Thin internal splits, fused packets and missing landmarks leave the raw
    # fitted geometry as the prior. Neighbours provide a local two-axis check.
    good = np.isfinite(reference) & (np.abs(reference) <= np.minimum(42., .85 * height))
    weight = ndi.gaussian_filter(good.astype(np.float32), 5, mode='nearest')
    mean = ndi.gaussian_filter(np.where(good, reference, 0.), 5, mode='nearest') / np.maximum(weight, .001)
    second = ndi.gaussian_filter(np.where(good, reference**2, 0.), 5, mode='nearest') / np.maximum(weight, .001)
    spread = np.sqrt(np.maximum(0., second - mean**2))
    trust = np.clip((weight - .15) / .45, 0, 1) * np.clip((11.-spread) / 7., 0, 1)
    return np.clip(mean, -.45*height,.45*height), trust, reference, second_boundary


def _ridges(profile, t, target, height, threshold):
    # Keep the full float32 Gaussian field for tangent-plane support. Evaluate
    # double-precision ranking arithmetic in strips to preserve historical
    # ties without materialising a full double-precision penalty per pass.
    contrast = np.clip((np.nan_to_num(profile, nan=threshold-40) - threshold) / 20., -1.5, 1.5)
    lateral = ndi.gaussian_filter(contrast, (1.6, 1.6, .8), mode="nearest")
    static = np.empty(profile.shape, dtype=np.result_type(contrast, target, t))
    seen = np.empty(target.shape, dtype=bool)
    strips = [slice(i, i+16) for i in range(0, len(profile), 16)]
    for rows in strips:
        p = profile[rows]
        admissible = (np.isfinite(p) & (p >= threshold+.5)
                      & (np.abs(t) <= np.clip(.55*height[rows], 12., HALF_PROFILE)[...,None]))
        value = .32*contrast[rows] + .65*lateral[rows] - ((t-target[rows,...,None])/15.)**2
        static[rows] = np.where(admissible, value, -1e4)
        seen[rows] = admissible.any(-1)
    field = target
    best = np.empty(target.shape, dtype=np.intp)
    for strength in (.4, .8, 1.2):
        for rows in strips:
            penalty = strength * ((t-field[rows,...,None])/8.)**2
            best[rows] = np.argmax(static[rows]-penalty, axis=-1)
        field = ndi.gaussian_filter(np.where(seen,t[best],field), 1.3, mode="nearest")
    for rows in strips:
        kernel = .9*((t-field[rows,...,None])/6.)**2
        best[rows] = np.argmax(static[rows]-kernel,axis=-1)
    return t[best], seen, lateral


def _endpoints(mask, offsets, marks):
    for idx in offsets:
        marks[idx] |= mask


def _guard_mesh(old, old_live, proposal, live, edits, start):
    """Apply the same joint rollback against immutable reference edges and triangles."""
    if not np.any(edits):
        return old.copy(), old_live.copy(), edits.copy()
    q = np.where(edits[..., None], proposal, old).copy()
    active = np.where(edits, live, old_live)
    changes = edits.copy()
    edges = []
    for a, b in [((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                 ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))]:
        before = np.linalg.norm(old[a] - old[b], axis=-1)
        limit = np.where(old_live[a] & old_live[b], np.maximum(EDGE_LIMIT, before), EDGE_LIMIT)
        edges.append((a, b, limit))
    faces = []
    for a, b, c in [((slice(None, -1), slice(None, -1)), (slice(1, None), slice(None, -1)),
                     (slice(None, -1), slice(1, None))),
                    ((slice(1, None), slice(1, None)), (slice(None, -1), slice(1, None)),
                     (slice(1, None), slice(None, -1)))]:
        old_normal = np.cross(old[b] - old[a], old[c] - old[a])
        reference = np.cross(start[b] - start[a], start[c] - start[a])
        was_positive = (old_normal * reference).sum(-1) > 0
        faces.append((a, b, c, old_normal, reference, was_positive, old_live[a] & old_live[b] & old_live[c]))
    for _ in range(40):
        bad = np.zeros_like(active)
        for a, b, limit in edges:
            exceeds = active[a] & active[b] & (np.linalg.norm(q[a] - q[b], axis=-1) > limit + 1e-10)
            _endpoints(exceeds, (a, b), bad)
        for a, b, c, old_normal, reference, was_positive, old_face in faces:
            new_normal = np.cross(q[b] - q[a], q[c] - q[a])
            current_face = active[a] & active[b] & active[c]
            comparable = current_face & old_face
            turned = comparable & ((new_normal * old_normal).sum(-1) <= 0)
            turned |= current_face & (~comparable | was_positive) & ((new_normal * reference).sum(-1) <= 0)
            _endpoints(turned, (a, b, c), bad)
        bad &= changes
        if not bad.any():
            return q, active, changes
        q[bad] = old[bad]
        active[bad] = old_live[bad]
        changes[bad] = False
    return old.copy(), old_live.copy(), np.zeros_like(edits)


def query_tree(tree, points, **options):
    """Parallelise independent queries, preserving cKDTree's ordering and ties."""
    flat = points.reshape(-1, tree.m)
    return tree.query(flat, workers=-1 if len(flat) >= 4096 else 1, **options)


def place(start, fit, start_normal, fit_normal, old, state, domain, vol, org, threshold, roi=None, *,
          winding_field=None, segment_minimum=None, fit_profiles=None, start_fit_indices=None, hole_veto=None):
    """Return candidate positions and state; false winding identity is never certified."""
    old = np.asarray(old,np.float32).astype(np.float64)
    old_live=state>0
    stats={'delivered_before_geometry':int(old_live.sum())}
    if not old_live.any() or not domain.any():
        return old,state.copy(),stats
    if start_fit_indices is None:
        _, start_fit_indices = query_tree(cKDTree(start.reshape(-1, 3)), fit)
    nearest = start_fit_indices.reshape(domain.shape)
    foot=start.reshape(-1,3)[nearest]
    u0=start_normal.reshape(-1,3)[nearest]
    n=fit_normal*np.where((u0*fit_normal).sum(-1)>=0,1.,-1.)[...,None]
    cos=(n*u0).sum(-1)
    projected=(fit-foot)
    height=np.sum(projected*u0,axis=-1)/np.maximum(.3,cos)
    residual=np.linalg.norm(projected-height[...,None]*n,axis=-1)
    valid=domain & (cos>=.8) & (height>=12) & (height<=170) & (residual<=20.)
    if hole_veto is not None:
        hole_veto |= domain & ~old_live & ~valid
    if not valid.any():
        return old,state.copy(),stats
    t=np.arange(-int(np.ceil(np.max(height[valid])))-7,101,dtype=np.float32)
    profile = (fit_profiles.sample(n, t) if fit_profiles is not None
               else _profiles(fit, n, t, vol, org, roi))
    landmark,trust,first,second_boundary=_target_offset(profile,t,height,valid,threshold)
    base_prior=np.zeros_like(height); phase=None
    if winding_field is not None:
        extent = np.vstack((start.reshape(-1, 3), fit.reshape(-1, 3)))
        low, high = extent.min(0) - HALF_PROFILE - 2, extent.max(0) + HALF_PROFILE + 2
        if isinstance(winding_field, WindingDensity):
            phase = winding_field.cropped(low, high)
        else:
            phase = WindingDensity(winding_field, low, high)
        density=phase.sample(fit)
        integral=phase.integral(foot,fit)
        confident=np.isfinite(integral)&np.isfinite(density)&(density>0)&valid
        base_prior[confident]=np.clip((1.-integral[confident])/density[confident],-20.,20.)
    target=(1.-trust)*base_prior+trust*landmark
    window=(t>=-HALF_PROFILE)&(t<=HALF_PROFILE)
    steps=t[window]
    offset,seen,_=_ridges(profile[...,window],steps,target,height,threshold)
    proposal=(fit+offset[...,None]*n).astype(np.float32).astype(np.float64)
    has=valid&seen
    # Fill a hole only where paper is continuous with independently delivered
    # neighbours along both sheet axes, through their actual native CT midpoint.
    across=[]
    for axis in (0,1):
        backed=np.zeros_like(valid)
        for shift in (-1,1):
            neighbour=np.roll(old,shift,axis=axis); ok=np.roll(old_live,shift,axis=axis)
            sl=[slice(None),slice(None)];sl[axis]=0 if shift==1 else -1;ok[tuple(sl)]=False
            pre=(~old_live)&has&ok&(np.linalg.norm(proposal-neighbour,axis=-1)<=EDGE_LIMIT)
            if pre.any():
                mid=(proposal[pre]+neighbour[pre])*.5
                backed[pre] |= _grey(vol,org,mid,roi)>threshold
        across.append(backed)
    near=across[0]&across[1]
    old_offset=np.sum((old-fit)*n,axis=-1)
    towards_landmark=(np.abs(landmark-offset)+2.<np.abs(landmark-old_offset)) & (trust>.35)
    if phase is not None:
        old_phase=phase.integral(foot,old); new_phase=phase.integral(foot,proposal)
        gain=np.abs(old_phase-1.)-np.abs(new_phase-1.)
        # Require improvement in the upstream one-turn signal or coherent
        # two-axis gap evidence. Do not move an already strong placement just
        # because an unrelated adjacent ridge happens to be bright.
        supported=((gain>.06) & (np.abs(new_phase-1.)<.28)) | (towards_landmark & (gain>=-.12))
        phase_agrees = (np.abs(new_phase-1.) < .18) & (trust > .35)
        if hole_veto is not None:
            hole_veto |= ~old_live & has & ~phase_agrees
        near &= phase_agrees
        stats.update(phase_supported=int(np.isfinite(new_phase[valid]).sum()))
    else:
        supported=towards_landmark
    proposed=has & ((old_live & supported) | near)
    q,active,changes=_guard_mesh(old,old_live,proposal,proposed,proposed & (np.any(old!=proposal,-1)|~old_live),start)
    # Within a connected bright band, take a bounded step towards a physically
    # observed first arrival. A second crossed air band is evidence of overrun.
    # This pass can correct a shortfall even where switching to an entirely
    # different bright ridge would tear the mesh.
    current_offset=np.einsum('ijk,ijk->ij',q-fit,n)
    lateral_error=np.linalg.norm(q-fit-current_offset[...,None]*n,axis=-1)
    near_ray=valid & active & (lateral_error<=8)
    forward=near_ray & np.isfinite(first) & (first>current_offset+5)
    backward=near_ray & np.isfinite(second_boundary) & (second_boundary<current_offset-2)
    if phase is not None:
        # The joint guard preserves exactly one of these two coordinates
        # per vertex. Both phase integrals have already been measured above.
        phase_current = np.where(changes, new_phase, old_phase)
        backward |= near_ray & (phase_current>1.18) & (first<current_offset-8)
    forward &= ndi.gaussian_filter(forward.astype(np.float32),2,mode='nearest')>.65
    backward &= ndi.gaussian_filter(backward.astype(np.float32),2,mode='nearest')>.65
    forward &= ~backward
    side=forward.astype(float)-backward.astype(float)
    indices=np.where(side!=0)
    best=q.copy()
    if len(indices[0]):
        coords=q[indices]; direction=(n*side[...,None])[indices]
        maximum=np.minimum(np.abs(first[indices]-current_offset[indices]),np.clip(.18*height[indices],2,8))
        connected=np.ones(len(coords),bool)
        dist=np.zeros(len(coords))
        for v in np.arange(.5,8.5,.5):
            step=coords+v*direction
            connected &= (v<=maximum) & (_grey(vol,org,step,roi)>threshold+.5)
            dist[connected]=v
        possible=dist>0
        endpoint=(coords+dist[:,None]*direction).astype(np.float32).astype(np.float64)
        if possible.any() and segment_minimum is not None:
            acceptable=segment_minimum(coords[possible],endpoint[possible],vol,org)>threshold
            possible[possible.copy()]=acceptable
        best[indices]=np.where(possible[:,None],endpoint,coords)
    q,active,small=_guard_mesh(q,active,best,active,np.any(best!=q,axis=-1),start)
    stats.update(within_band_edits=int(small.sum()),inside_band_forward=int((small&forward).sum()),
                 inside_band_backward=int((small&backward).sum()))
    result=state.copy();result[active&~old_live]=3
    stats.update(rays_geometrically_supported=int(valid.sum()),rays_with_nearby_consistent_air=int((valid&(trust>.5)).sum()),
                 proposed=int(proposed.sum()),retained_edits=int(changes.sum()),reopened=int((active&~old_live).sum()))
    return q,result,stats
