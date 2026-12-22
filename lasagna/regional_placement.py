"""Register a connected field-supported patch on one CT band with a fixed outer boundary."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

if __package__:
    from . import mesh_integrity as mesh
else:
    import mesh_integrity as mesh


def _bounds(profile, offsets, target, expected, closure, threshold, ids):
    """Closest observed air sample on each side of the selected bright interval."""
    lo = np.full(target.shape, np.nan, np.float32)
    hi = lo.copy()
    for begin in range(0, len(ids), 2048):
        ix = ids[begin:begin+2048]
        rows = profile.reshape(-1, len(offsets))[ix]
        k = np.searchsorted(offsets, target.ravel()[ix])
        cols = np.arange(len(offsets))
        dark_or_missing = ~(np.isfinite(rows) & (rows > threshold))
        before = np.where(dark_or_missing & (cols < k[:,None]), cols, -1).max(1)
        after = np.where(dark_or_missing & (cols > k[:,None]), cols, len(offsets)).min(1)
        centre = rows[np.arange(len(rows)), np.minimum(k, len(offsets)-1)]
        good = ((before >= 0) & (after < len(offsets)) & (k < len(offsets))
                & np.isfinite(centre) & (centre > threshold))
        selected = np.flatnonzero(good)
        a, b = before[good], after[good]
        va, vb = rows[selected, a], rows[selected, b]
        # A zero may be unfilled acquisition padding. It cannot certify air.
        seen = (va > 0) & (va <= threshold) & (vb > 0) & (vb <= threshold)
        # Two distinct bright intervals fitting the measured closure uncertainty
        # leave the sheet identity unresolved at this site. One native sample
        # is the positional precision of the measured peak.
        radius = np.maximum(1., np.maximum(closure.ravel()[ix[good]],
                            np.abs(target.ravel()[ix[good]] - expected.ravel()[ix[good]])))
        nearby = np.abs(offsets - expected.ravel()[ix[good],None]) <= radius[:,None]
        separate = (cols < a[:,None]) | (cols > b[:,None])
        seen &= ~((~dark_or_missing[good]) & separate & nearby).any(1)
        chosen = ix[good][seen]
        lo.ravel()[chosen] = offsets[a[seen]+1]
        hi.ravel()[chosen] = offsets[b[seen]-1]
    return lo, hi


def observe(fit, axis, baseline, active, profile, offsets, target, threshold, field,
            forward_origin, reverse, closed, old_return, old_supported, *, expected, counts=None):
    """Summarize two paths using the very start anchor that generated the forward trace.

    A measured disagreement on a previously delivered site can seed a change of
    sheet. A site whose old scan position falls inside the proposed band may
    only help adjust the seam. Distances and phase limits are the existing
    roundtrip and local phase tolerance used by the predictor.
    """
    audit = {} if counts is None else counts
    mask = active & closed
    after = np.linalg.norm(reverse - forward_origin, axis=-1)
    mask &= after <= mesh.EDGE_LIMIT
    audit["same_start_roundtrip"] = int(mask.sum())
    ids = np.flatnonzero(mask)
    if not len(ids):
        return None
    lo, hi = _bounds(profile, offsets, target, expected, after, threshold, ids)
    mask &= np.isfinite(lo) & np.isfinite(hi)
    audit["single_observed_interval"] = int(mask.sum())
    ids = np.flatnonzero(mask)
    if not len(ids):
        return None
    shape = active.shape
    new_phase = np.full(shape, np.nan)
    old_phase = np.full(shape, np.nan)
    entry = forward_origin[mask]
    candidate = fit[mask] + target[mask,None] * axis[mask]
    new_phase[mask] = field.integral(entry, candidate)
    old_phase[mask] = field.integral(entry, baseline[mask])
    # A half cycle in the measured band would leave two adjacent sheets
    # indistinguishable. Use the native density, not the mesh pixel spacing.
    density = field.sample(candidate)
    width_ok = np.zeros(shape, bool)
    width_ok[mask] = np.isfinite(density) & (density > 0) & ((hi[mask]-lo[mask]+1)*density < .5)
    trusted = mask & width_ok & (np.abs(new_phase-1.) < .18)
    projected = np.sum((baseline - fit)*axis, axis=-1)
    within = (projected >= lo) & (projected <= hi)
    reach = (projected >= offsets[0]) & (projected <= offsets[-1])
    lateral = np.linalg.norm(baseline-fit-projected[...,None]*axis, axis=-1)
    old_distance = np.linalg.norm(old_return - forward_origin, axis=-1)
    distinct = trusted & ~within & reach & (lateral <= mesh.EDGE_LIMIT)
    better_phase = np.abs(old_phase-1.) - np.abs(new_phase-1.)
    # Transport and the phase integral must both improve for an observed swap.
    alternate = (distinct & old_supported & (after+3. < old_distance) & (better_phase > .06))
    seed = alternate & ((np.abs(old_phase-1.) > .28) | (old_distance-after >= 7.))
    audit.update(one_turn=int(trusted.sum()), alternate=int(alternate.sum()), witness=int(seed.sum()))
    if not seed.any():
        return None
    return dict(fit=fit, axis=axis, target=target, lo=lo, hi=hi, allowed=alternate,
                witness=seed, same=trusted & within, direction=np.sign(target-projected),
                spacing=float(field.spacing), anchors=forward_origin)


def _spans_field_cell(xyz, spacing):
    """Require independent extent in both principal tangential directions."""
    if len(xyz) < 3:
        return False
    xyz = np.asarray(xyz, dtype=np.float64)
    centred = xyz - xyz.mean(0)
    _, axes = np.linalg.eigh(centred.T @ centred)
    return bool((np.ptp(centred @ axes[:,1:], axis=0) >= spacing).all())


def _components(alternate, witness, target, direction, vol, org, threshold, native):
    """Use actual solid axis edges to split physically disconnected candidates."""
    H, W = alternate.shape
    ids = np.flatnonzero(alternate)
    if not len(ids):
        return []
    lookup = np.full((H,W), -1, np.intp)
    lookup.ravel()[ids] = np.arange(len(ids))
    starts, ends = [], []
    for u,v in ((lookup[:-1], lookup[1:]), (lookup[:,:-1], lookup[:,1:])):
        mask = (u >= 0) & (v >= 0)
        a, b = u[mask], v[mask]
        ai, bi = ids[a], ids[b]
        pa, pb = target[ai], target[bi]
        good = (direction[ai] == direction[bi]) & (np.linalg.norm(pa-pb,axis=1) <= mesh.EDGE_LIMIT)
        idx = np.flatnonzero(good)
        if len(idx):
            good[idx] = mesh._connected(pa[idx], pb[idx], vol, org, threshold, native)
        starts.append(a[good]); ends.append(b[good])
    u, v = np.concatenate(starts), np.concatenate(ends)
    graph = coo_matrix((np.ones(len(u), np.bool_), (u,v)), shape=(len(ids),len(ids)))
    n, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=n)
    n_witness = np.bincount(labels[witness.ravel()[ids]], minlength=n)
    order = np.argsort(labels, kind="stable")
    split = np.cumsum(sizes)-sizes
    # Descending number of independent witnesses; row-major component breaks ties.
    selected = np.flatnonzero(n_witness >= 3)
    return [ids[order[split[k]:split[k]+sizes[k]]] for k in selected[np.argsort(-n_witness[selected],kind="stable")]]


def _boxes_bright(tri, vol, org, level):
    """Integer extrema bound a trilinear interpolant over each enclosing XYZ box."""
    low = np.floor(tri.min(1)-org).astype(np.intp)
    high = np.ceil(tri.max(1)-org).astype(np.intp)
    size = high-low+1
    inside = ((low >= 0) & (high < np.array(vol.shape[::-1]))).all(1)
    good = np.zeros(len(tri), bool)
    idx = np.flatnonzero(inside)
    if len(idx):
        dims = size[idx]
        count = dims.prod(1)
        owner = np.repeat(np.arange(len(idx)), count)
        lin = np.arange(len(owner))-np.repeat(np.cumsum(count)-count,count)
        xx, rem = np.divmod(lin, dims[owner,1]*dims[owner,2])
        yy, zz = np.divmod(rem, dims[owner,2])
        x,y,z = low[idx[owner]].T
        value = vol[z+zz,y+yy,x+xx]
        good[idx] = np.minimum.reduceat(value,np.cumsum(count)-count) >= level
    return good


def _exact_small_boxes(tri, vol, org, level):
    """For a subvoxel box include every interior lattice plane and both fractional ends."""
    lo = tri.min(1)-org
    hi = tri.max(1)-org
    choices = np.stack([lo,np.clip(np.ceil(lo),lo,hi),hi],axis=1)
    grid = np.indices((3,3,3)).reshape(3,-1)
    points = np.stack(tuple(choices[:,grid[d],d] for d in range(3)),axis=2)
    values = ndi.map_coordinates(vol,points.reshape(-1,3)[:,::-1].T,order=1,
                                 mode="nearest",prefilter=False,output=np.float64)
    return values.reshape(len(tri),-1).min(1) >= level


def _solid_faces(points, vol, org, threshold, native):
    """Reject any unproved face, including pores wholly inside three bright edges."""
    # Both the floating check and native round-to-nearest bin must pass.
    level = max(np.nextafter(float(threshold),np.inf), float(native)+.5)
    for first in range(0,len(points),256):
        pending = points[first:first+256]
        while len(pending):
            pending = pending[~_boxes_bright(pending,vol,org,level)]
            if not len(pending):
                break
            small = (np.ptp(pending,axis=1).max(1) <= 1.)
            if small.any() and not _exact_small_boxes(pending[small],vol,org,level).all():
                return False
            pending = pending[~small]
            if not len(pending):
                break
            centre = (pending.mean(axis=1)-org)[:,::-1].T
            if (ndi.map_coordinates(vol,centre,order=1,mode="nearest",prefilter=False,output=np.float64) < level).any():
                return False
            a,b,c = pending.transpose(1,0,2)
            ab,bc,ca = (a+b)*.5,(b+c)*.5,(c+a)*.5
            pending = np.concatenate(tuple(np.stack(t,axis=1) for t in
                ((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca))))
    return True


def _same_band_as_witness(peaks, published, vol, org, threshold, native, roi):
    """The measured peak and the exported point must share a continuous CT interval."""
    different = np.any(peaks != published, axis=1)
    if not different.any():
        return True
    a, b = peaks[different], published[different]
    return bool(mesh._material_valid(a, vol, org, threshold, native, roi).all()
                and mesh._connected(a, b, vol, org, threshold, native).all())


def _certify(topology, vertices, changed, vol, org, threshold, native, roi):
    touched = np.unique(topology.incident[changed].ravel())
    touched = touched[touched < len(topology.vertices)]
    if not len(touched) or topology.defects(vertices,touched).any():
        return "geometry"
    if not mesh._material_valid(vertices[changed],vol,org,threshold,native,roi).all():
        return "material"
    t = topology.vertices[touched]
    edges = t[touched < topology.nedges,:2]
    if len(edges) and not mesh._connected(vertices[edges[:,0]],vertices[edges[:,1]],
                                           vol,org,threshold,native).all():
        return "air_at_edge"
    face = t[touched >= topology.nedges]
    if len(face) and not _solid_faces(vertices[face],vol,org,threshold,native):
        return "air_or_unproved_face"
    return None


def register(q, live, shape, start, fit, vol, org, threshold, native, roi, evidence):
    """Commit all changed vertices of a region or none. Existing coverage is fixed."""
    stats = dict(witnesses=0, candidate_components=0, supported_components=0, accepted_components=0,
                 accepted_core=0, accepted_crown=0, refused={}, newly_withheld=0)
    if evidence is None:
        return stats
    h,w = shape
    may = evidence["allowed"] & live.reshape(shape)
    seed = evidence["witness"] & may
    stats["witnesses"] = int(seed.sum())
    if not seed.any():
        return stats
    F = evidence["fit"]; n = evidence["axis"]; t = evidence["target"]
    target = (F+t[...,None]*n).astype(np.float32).astype(float).reshape(-1,3)
    comps = _components(may, seed, target, evidence["direction"].ravel(), vol,org,threshold,native)
    stats["candidate_components"] = len(comps)
    topology = None
    trial = q.copy()
    committed = np.zeros(len(q),bool)
    grid_step = [max(1.,float(np.median(np.linalg.norm(np.diff(F,axis=k),axis=-1)))) for k in (0,1)]
    # The existing target score averages evidence over this lateral neighbourhood.
    valid = evidence["same"] | may
    weight = ndi.gaussian_filter(valid.astype(float),1.5,mode="nearest")
    smooth = ndi.gaussian_filter(np.where(valid,t,0.),1.5,mode="nearest")/np.maximum(weight,1e-9)
    smooth = np.clip(smooth,evidence["lo"],evidence["hi"])
    goal = (F+smooth[...,None]*n).reshape(-1,3)

    def refuse(reason):
        stats["refused"][reason] = stats["refused"].get(reason,0)+1

    for ids in comps:
        strong = ids[seed.ravel()[ids]]
        if not _spans_field_cell(evidence["anchors"].reshape(-1,3)[strong],evidence["spacing"]):
            refuse("below_field_resolution")
            continue
        # A separate CT band must actually lie between the native exported
        # position and the field-proposed surface at a witness.
        gap = mesh.segment_min_ct(q[strong],target[strong],vol,org)
        air = (gap > 0) & (gap <= min(threshold,native))
        if not _spans_field_cell(evidence["anchors"].reshape(-1,3)[strong[air]],evidence["spacing"]):
            refuse("no_independent_air_witness")
            continue
        stats["supported_components"] += 1
        dr = np.linalg.norm(q[ids]-target[ids],axis=-1)
        # A transition cannot dilute a displacement by more than the spare
        # length of a native grid edge at a step. The final edge certificate,
        # rather than this width estimate, decides each proposed transition.
        margin = max(1.,mesh.EDGE_LIMIT-max(grid_step))
        radius = max(max(grid_step),float(np.ceil(dr.max()/margin))*max(grid_step))
        iy, ix = np.unravel_index(ids,shape)
        a = max(0,int(iy.min()-np.ceil(radius/grid_step[0])-1))
        b = min(h,int(iy.max()+np.ceil(radius/grid_step[0])+2))
        c = max(0,int(ix.min()-np.ceil(radius/grid_step[1])-1))
        d = min(w,int(ix.max()+np.ceil(radius/grid_step[1])+2))
        mark = np.zeros((b-a,d-c),bool); mark[iy-a,ix-c]=True
        dist = ndi.distance_transform_edt(~mark,sampling=grid_step)
        crown = evidence["same"][a:b,c:d] & live.reshape(shape)[a:b,c:d] & ~mark & (dist < radius)
        rr,cc = np.nonzero(crown)
        ring = (rr+a)*w+cc+c
        alpha = 1.-dist[rr,cc]/radius
        proposed_core = goal[ids]
        if len(ring):
            proposed_ring = (q[ring]+alpha[:,None]*(goal[ring]-q[ring])).astype(np.float32).astype(float)
            # A damped ribbon may slide within its measured sheet, never jump
            # another sheet for the benefit of a neighbouring core.
            same = mesh._connected(q[ring],proposed_ring,vol,org,threshold,native)
            if not same.all():
                refuse("crown_leaves_native_band")
                continue
        else:
            proposed_ring = np.empty((0,3))
        all_ids = np.concatenate((ids,ring))
        proposals = np.vstack((proposed_core,proposed_ring)).astype(np.float32).astype(float)
        moving = np.any(proposals != q[all_ids],axis=1)
        changed = all_ids[moving]
        if not len(changed) or committed[changed].any():
            refuse("stationary_or_overlapping")
            continue
        if topology is None:
            topology = mesh._Mesh(live.reshape(shape),start,fit,q,live,False)
        if not _same_band_as_witness(target[changed], proposals[moving], vol, org,
                                     threshold, native, roi):
            refuse("peak_disconnected")
            continue
        trial[changed] = proposals[moving]
        reason = _certify(topology,trial,changed,vol,org,threshold,native,roi)
        if reason is not None:
            trial[changed] = q[changed]
            refuse(reason)
            continue
        q[changed] = trial[changed]
        committed[changed] = True
        stats["accepted_components"] += 1
        stats["accepted_core"] += int(moving[:len(ids)].sum())
        stats["accepted_crown"] += int(moving[len(ids):].sum())
    if stats["accepted_components"] and (
            topology.counts(q,live) != (0,0)
            or not mesh._material_valid(q[live],vol,org,threshold,native,roi).all()):
        raise RuntimeError("regional export failed its complete float32 recheck")
    return stats
