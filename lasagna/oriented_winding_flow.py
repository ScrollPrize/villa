"""A local one-turn flow integrated forward and backward through Lasagna's 3D field.

Phase along the normal transports the known start. Native CT material, closure
back to that start and a two-axis mesh check decide which coordinates can change.
Inputs to the predictor contain no reference target.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import tempfile
import weakref

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

if __package__:
    from . import local_winding_continuity as first
    from .winding_phase_field import WindingDensity, _array_location
else:
    import local_winding_continuity as first
    from winding_phase_field import WindingDensity, _array_location


def _unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-7)


def _write_resolved_manifest(cache_dir, manifest_root, manifest_spec):
    """Materialize an already-parsed remote manifest locally with resolved group URLs.

    Passing this local JSON file to vc.volume.NormalSampler avoids native remote
    manifest-download stderr logging (which only strips query strings) and supports
    remote compact v3 Zarr roots (both Zarr v2 .zattrs and Zarr v3 zarr.json).
    """
    materialized = dict(manifest_spec)
    groups = manifest_spec.get("groups")
    if isinstance(groups, dict):
        materialized["groups"] = {
            name: {**group, "zarr": _array_location(manifest_root, group["zarr"])}
            for name, group in groups.items()
        }
    manifest_path = Path(cache_dir) / "manifest.lasagna.json"
    manifest_path.write_text(json.dumps(materialized), encoding="utf-8")
    return manifest_path


def _open_shared_normal_sampler(
    manifest,
    is_remote=False,
    *,
    manifest_root=None,
    manifest_spec=None,
    manifest_is_remote=False,
):
    """Open volume-cartographer's shared LasagnaNormalSampler when bindings are installed."""
    try:
        from vc import volume as vc_volume
    except ImportError:
        return None, None
    normal_sampler = getattr(vc_volume, "NormalSampler", None)
    if normal_sampler is None:
        return None, None
    cache_dir = None
    try:
        if is_remote:
            cache_dir = tempfile.TemporaryDirectory(prefix="lasagna-normal-cache-")
            target = os.fspath(manifest)
            if manifest_is_remote and manifest_root is not None and isinstance(manifest_spec, dict):
                target = str(_write_resolved_manifest(cache_dir.name, manifest_root, manifest_spec))
            sampler = normal_sampler(target, cache_root=cache_dir.name)
        else:
            sampler = normal_sampler(os.fspath(manifest))
        return sampler, cache_dir
    except Exception as exc:
        if cache_dir is not None:
            cache_dir.cleanup()
        if is_remote or "://" in str(exc):
            raise ValueError(f"Cannot read remote Lasagna winding field ({type(exc).__name__})") from None
        raise


class OrientedField:
    """One-turn transport through co-registered sheet density and normals."""

    _normal_sampler = None
    _normal_cache = None
    _remote = False

    def __init__(self, manifest, start, fit):
        points = np.vstack((start.reshape(-1, 3), fit.reshape(-1, 3)))
        self.density = WindingDensity(manifest, points.min(0) - 240., points.max(0) + 240.,
                                      normals=True)
        self._remote = getattr(self.density, "_remote", False)
        location = getattr(self.density, "_manifest_location", manifest)
        self._normal_sampler, self._normal_cache = _open_shared_normal_sampler(
            location,
            is_remote=self._remote,
            manifest_root=getattr(self.density, "_manifest_root", None),
            manifest_spec=getattr(self.density, "_manifest_spec", None),
            manifest_is_remote=getattr(self.density, "_manifest_is_remote", False),
        )
        if self._normal_cache is not None:
            weakref.finalize(self, self._normal_cache.cleanup)
        self.normals = self.density.normals

    def _sample_shared_normals(self, pos):
        """Sample sign-aligned unit normals via vc.volume.NormalSampler."""
        flat = np.asarray(pos, dtype=np.float32).reshape(-1, 3)
        finite = np.isfinite(flat).all(axis=-1)
        direction = np.full(flat.shape, np.nan, dtype=np.float64)
        valid = np.zeros(len(flat), dtype=bool)
        if finite.any():
            query = np.ascontiguousarray(flat[finite], dtype=np.float32)
            try:
                sampled, ok = self._normal_sampler.sample(query, threads=1)
            except Exception as exc:
                if self._remote or "://" in str(exc):
                    raise ValueError(f"Cannot read remote Lasagna winding field ({type(exc).__name__})") from None
                raise
            ok_arr = np.asarray(ok, dtype=bool)
            sampled_arr = np.asarray(sampled, dtype=np.float64)
            valid[finite] = ok_arr
            good_idx = np.flatnonzero(finite)[ok_arr]
            direction[good_idx] = _unit(sampled_arr[ok_arr])
        return direction.reshape(pos.shape), valid.reshape(pos.shape[:-1])

    def _interpolate_axis(self, pos, previous):
        """Fallback corner-axis sign alignment before trilinear interpolation when vc.volume is absent."""
        grid = pos / self.density.spacing - self.density.corner
        shape = np.array(self.normals[0].shape[::-1])
        inside = (np.isfinite(grid) & (grid >= 0) & (grid <= shape - 1)).all(axis=-1)
        safe = np.where(inside[..., None], grid, 0.0)
        lower = safe.astype(np.intp)
        fraction = safe - lower
        # Clipping the upper index is valid at the last native centre, where
        # its out-of-bounds corner has zero weight.
        upper = np.minimum(lower + 1, shape - 1)
        result = np.zeros_like(safe)
        for dx, dy, dz in product((0, 1), repeat=3):
            x = (lower, upper)[dx][..., 0]
            y = (lower, upper)[dy][..., 1]
            z = (lower, upper)[dz][..., 2]
            nx = self.normals[0][z, y, x]
            ny = self.normals[1][z, y, x]
            nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
            axis = _unit(np.stack((nx, ny, nz), axis=-1))
            cosine = np.sum(axis * previous, axis=-1)
            axis *= np.where(cosine < 0.0, -1.0, 1.0)[..., None]
            weight = np.where((dx, dy, dz), fraction, 1.0 - fraction).prod(axis=-1)
            # Do not bridge missing support. Zero-weight corners do not
            # contaminate a native centre with a neighbouring missing normal.
            contributes = weight > 0.0
            known = np.isfinite(axis).all(axis=-1)
            inside &= known | ~contributes
            result += np.where((known & contributes)[..., None], axis * weight[..., None], 0.0)
        return np.where(inside[..., None], _unit(result), np.nan)

    def vector(self, pos, previous):
        if self._normal_sampler is not None:
            direction, normal_valid = self._sample_shared_normals(pos)
        else:
            direction = self._interpolate_axis(pos, previous)
            normal_valid = np.isfinite(direction).all(axis=-1)
        cosine = np.sum(direction * previous, axis=-1)
        direction *= np.where(cosine < 0., -1., 1.)[..., None]
        mag = self.density.sample(pos)
        ok = normal_valid & np.isfinite(mag) & (mag >= 1. / 180.) & (mag <= 1. / 10.) & (np.abs(cosine) >= .65)
        return np.where(ok[..., None], direction, previous), np.where(ok, mag, 1. / 40.), ok

    def _advance_batch(self, pos, initial):
        xyz=pos.copy()
        direction=initial.copy()
        valid=np.isfinite(pos).all(-1)
        for _ in range(6):
            du,mag,good=self.vector(xyz,direction)
            mid=xyz+du*(1./12./mag)[...,None]
            du,mag,mid_good=self.vector(mid,du)
            valid &= good & mid_good
            xyz+=du*(1./6./mag)[...,None]
            direction=du
        return xyz, direction, valid


    def advance(self, pos, initial):
        """Integrate each seed independently in six midpoint steps of 1/6 turn."""
        if pos.ndim != 2 or len(pos) < 16384:
            return self._advance_batch(pos, initial)
        # Every trajectory uses only the immutable field. Keeping rows in their
        # original order also preserves downstream tie-breaking by cKDTree.
        step = max(8192, (len(pos)+5)//6)
        spans = [slice(i, i+step) for i in range(0, len(pos), step)]
        def calculate(span):
            return self._advance_batch(pos[span], initial[span])
        with ThreadPoolExecutor(max_workers=len(spans)) as pool:
            parts = list(pool.map(calculate, spans))
        return tuple(np.concatenate(items, axis=0) for items in zip(*parts))


def _tissue_anchor(start, n, vol, org, threshold, roi):
    """If the centre of the supplied start is dark, use nearby, laterally supported paper."""
    offsets=np.arange(-6,7,dtype=np.float32)
    grey=first._profiles(start,n,offsets,vol,org,roi)
    material=np.isfinite(grey)&(grey>threshold+.5)
    lateral=ndi.gaussian_filter(material.astype(np.float32),(1.5,1.5,0.),mode='nearest')
    cost=np.where(material & (lateral>.5),np.abs(offsets)-.15*lateral,1e4)
    k=np.argmin(cost,axis=-1)
    valid=np.min(cost,axis=-1)<100.
    distance=np.where(valid,offsets[k],0.)
    return start+distance[...,None]*n, valid


def _nearest(tree, query):
    distance, index = first.query_tree(tree, query)
    return tree.data[index].reshape(query.shape), distance.reshape(query.shape[:-1])


def place(start, fit, start_normal, fit_normal, old, state, domain, vol, org, threshold,
          roi=None, *, winding_field=None, segment_minimum=None, hole_veto=None, region_sink=None):
    if region_sink is not None:
        region_sink["observation"] = None
    initial_live = state > 0
    field = None
    profiles = None
    start_tree = None
    start_fit_indices = None
    if winding_field is not None and domain.any():
        field = OrientedField(winding_field, start, fit)
        profiles = first.FitProfiles(fit, vol, org, roi)
        origin, anchor = _tissue_anchor(start, start_normal, vol, org, threshold, roi)
        anchors = domain & anchor
        anchor_points = origin[anchors]
        # The raw start and CT-anchored start are normally distinct point
        # sets. Reuse both the tree and query only when their contents and
        # ordering really agree, including indices at ties.
        if initial_live.any() and anchors.all() and np.array_equal(origin, start):
            start_tree = cKDTree(start.reshape(-1, 3))
            _, start_fit_indices = first.query_tree(start_tree, fit)
    density = field.density if field is not None else None
    q, s, evidence = first.place(start, fit, start_normal, fit_normal, old, state, domain,
                                 vol, org, threshold, roi, winding_field=density,
                                 segment_minimum=segment_minimum, fit_profiles=profiles,
                                 start_fit_indices=start_fit_indices, hole_veto=hole_veto)
    if field is None:
        return q, s, evidence
    active = s > 0
    if len(anchor_points):
        guide, _, supported = field.advance(anchor_points, start_normal[anchors])
        available = guide[supported]
    else:
        available = anchor_points
    stats = {"transported_start_anchors": len(available)}
    evidence["oriented_field_roundtrip"] = stats
    if len(available) < 4:
        return q, s, evidence
    if start_tree is None:
        start_tree = cKDTree(anchor_points)
        near_start, _ = _nearest(start_tree, fit)
    else:
        near_start = start_tree.data[start_fit_indices].reshape(fit.shape)
    guide_tree = cKDTree(available)
    if region_sink is None:
        proposed_target, guide_distance = _nearest(guide_tree, fit)
    else:
        distances, seed_index = first.query_tree(guide_tree, fit)
        proposed_target = guide_tree.data[seed_index].reshape(fit.shape)
        guide_distance = distances.reshape(fit.shape[:-1])
        paired_start = anchor_points[supported][seed_index].reshape(fit.shape)
    orientation=np.where((fit_normal*start_normal).sum(-1)>=0,1.,-1.)
    n=fit_normal*orientation[...,None]
    expected=np.sum((proposed_target-fit)*n,axis=-1)
    residual=np.linalg.norm(proposed_target-fit-expected[...,None]*n,axis=-1)
    good=domain & (residual<=12.) & (guide_distance<=72.)
    # A neighbouring fold may be spatially closer; the reverse trip has to
    # reach this local start patch, with a small tangential error as well.
    delta=np.arange(-50,51,dtype=np.float32)
    profile=profiles.sample(n,delta)
    contrast = np.clip((np.nan_to_num(profile, nan=threshold-30) - threshold) / 22., -1., 1.25)
    tangent = ndi.gaussian_filter(contrast, (1.5, 1.5, .7), mode="nearest")
    target = np.empty(domain.shape, dtype=delta.dtype)
    # Only the Gaussian field uses neighbouring rows. The native per-row
    # scores, tie-breaking order and admissibility can be evaluated in strips.
    for i in range(0, len(target), 16):
        rows = slice(i, i + 16)
        distance = delta - expected[rows, :, None]
        score = (distance / 8.) ** 2 - .5 * tangent[rows] - .24 * contrast[rows]
        admissible = (np.isfinite(profile[rows]) & (profile[rows] > threshold + .5)
                      & (np.abs(distance) < 16.))
        target[rows] = delta[np.argmin(np.where(admissible, score, 1e4), axis=-1)]
        good[rows] &= admissible.any(-1)
    candidate = (fit + target[..., None] * n).astype(np.float32).astype(float)
    base = np.where(active[..., None], q, fit)
    dr = np.sum((candidate - base) * n, axis=-1)
    # Every downstream decision is gated by "good". Identical base/candidate
    # positions cannot improve. A wholly refused mesh has no active swaps.
    compare = good & np.any(candidate != base, axis=-1) & bool(active.any())
    improved = np.zeros_like(good)
    aligned = np.zeros_like(good)
    distance_gain = np.zeros(domain.shape)
    if good.any():
        n_before = int(compare.sum())
        points = np.concatenate((base[compare], candidate[good]))
        normals = np.concatenate((-n[compare], -n[good]))
        returned, _, supported = field.advance(points, normals)
        closest, distances = _nearest(start_tree, returned)
        after = slice(n_before, None)
        d1 = np.zeros(domain.shape)
        d1[good] = distances[after]
        normal_error = ((returned - closest) * -normals).sum(-1)
        signed_after = np.zeros(domain.shape)
        signed_after[good] = normal_error[after]
        aligned[good] = (supported[after] & (distances[after] <= 8.)
                         & (np.linalg.norm(closest[after] - near_start[good], axis=-1) <= 20.))
        if n_before:
            before = slice(0, n_before)
            supported_after = np.zeros_like(good)
            supported_after[good] = supported[after]
            improved[compare] = (supported[before] & supported_after[compare]
                                 & (d1[compare] + 3. < distances[before])
                                 & (np.abs(signed_after[compare]) + 2. < np.abs(normal_error[before]))
                                 & (normal_error[before] * dr[compare] < 0.))
            distance_gain[compare] = distances[before] - d1[compare]
            if region_sink is not None:
                if __package__:
                    from . import regional_placement
                else:
                    import regional_placement
                candidate_return = np.full_like(base, np.nan)
                candidate_return[good] = returned[after]
                previous_return = np.full_like(base, np.nan)
                previous_return[compare] = returned[before]
                previous_support = np.zeros_like(active)
                previous_support[compare] = supported[before]
                counts = {}
                region_sink["observation"] = regional_placement.observe(
                    fit, n, base, active, profile, delta, target, threshold, field.density,
                    paired_start, candidate_return, aligned, previous_return, previous_support,
                    expected=expected, counts=counts)
                stats["region_observations"] = counts
    if hole_veto is not None:
        # A measured return that points elsewhere is explicit contrary evidence.
        hole_veto |= domain & ~active & good & ~aligned
    improved &= ndi.gaussian_filter(improved.astype(np.float32), 2, mode="nearest") >= .60
    missing = (~active) & aligned
    # In a window refused as a whole require a continuous air separator. Dense
    # tissue alone can correspond to the adjacent wrong winding.
    if not initial_live.any():
        if missing.any():
            origin_missing, candidate_missing = near_start[missing], candidate[missing]
            delta_missing = candidate_missing - origin_missing
            coords = origin_missing[:, None] + delta_missing[:, None] * np.linspace(0, 1, 25)[None, :, None]
            material = first._grey(vol, org, coords, roi)
            dark = (material <= threshold) & np.isfinite(material)
            consecutive = np.zeros(len(material), np.int16)
            longest = consecutive.copy()
            events = consecutive.copy()
            for i in range(1, 24):
                consecutive = np.where(dark[:, i], consecutive + 1, 0)
                events += (consecutive == 5)
                longest = np.maximum(longest, consecutive)
            missing[missing.copy()] = ((events == 1) & (longest >= 5) & np.isfinite(material).all(-1))
        missing &= ndi.gaussian_filter(missing.astype(np.float32), 2, mode="nearest") > .8
    else:
        local=ndi.convolve(active.astype(np.int8),np.array([[0,1,0],[1,0,1],[0,1,0]]),mode='constant')
        missing &= (local>=2)
    # Large replacements need a full round trip to the starting sheet. For
    # less certain evidence, move along the current solid lamina only, with
    # an exact minimum over the trilinear segment and a mesh check.
    swap = active & improved & aligned & (distance_gain >= 7.)
    q1,live,edits=first._guard_mesh(base,active,candidate,active|missing,swap|missing,start)
    directed=active & ~edits & improved & (np.abs(dr)>=2.)
    local_q=q1.copy()
    if directed.any():
        centre=q1[directed]
        normal=n[directed]*np.sign(dr[directed])[:,None]
        limit=np.minimum(7.,np.abs(dr[directed]))
        shift=np.zeros(len(centre));inside=np.ones(len(centre),bool)
        for h in np.arange(.5,7.5,.5):
            inside &= (h<=limit)&(first._grey(vol,org,centre+h*normal,roi)>threshold+.5)
            shift[inside]=h
        end=(centre+shift[:,None]*normal).astype(np.float32).astype(float)
        moving=shift>0
        if moving.any() and segment_minimum is not None:
            moving[moving.copy()] = segment_minimum(centre[moving],end[moving],vol,org)>threshold
        local_q[directed]=np.where(moving[:,None],end,centre)
    q2,live,small=first._guard_mesh(q1,live,local_q,live,np.any(local_q!=q1,-1),start)
    out_state=s.copy();out_state[live&~active]=3
    stats.update(feasible_target=int(good.sum()), supported_roundtrips=int(aligned.sum()),
                 changed_band=int((edits&active).sum()), within_band=int(small.sum()),reopened=int((live&~active).sum()))
    return q2,out_state,evidence
