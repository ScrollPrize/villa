"""CT ridge placement for inspection of an existing Lasagna Offset fit.

Inputs: registered start/fit XYZ grids at the CT voxel scale, and a uint8 CT crop.
Outputs: provisional coordinates, per-vertex state and local gap-vote evidence.
`accepted` means the local checks and final coverage gate passed. It never means
that winding identity is established. Delamination can create internal air gaps;
compression can hide boundaries. Even a default delivery requires inspection.

Fallback marching, pocket repair, smoothing and auto-orientation are opt-in,
experimental modes. All lengths are CT voxels, not scale-independent constants.
The historical IND results in docs/offset_ct_snap.md did not validate a safe
winding follower. Software-contract regressions are a separate kind of evidence.
Only NumPy and SciPy are required by this core.
"""
from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage, sparse
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

if __package__:
	from . import ct_material_guard, oriented_winding_flow, periodic_winding_continuation
	from .mesh_integrity import guard_export_geometry, segment_min_ct
	from .local_winding_continuity import query_tree
	from .spatial_winding_vote import check_default_vote
else:
	import ct_material_guard
	import oriented_winding_flow
	import periodic_winding_continuation
	from mesh_integrity import guard_export_geometry, segment_min_ct
	from local_winding_continuity import query_tree
	from spatial_winding_vote import check_default_vote

PARAMS = {
	# dense grid and normal profiles
	"dense_step_vox": 4,            # spacing of the working grid
	"reach_vox": 60,                # half length of the CT profile read along each normal
	"profile_smooth_vox": 1.0,
	"ridge_prominence": 8.0,
	# snapping
	"anchor_snap_vox": 6.0,         # a vertex already on paper anchors to a ridge at most this far
	"follow_tol_vox": 6.0,          # a neighbour follows if its ridge is within this of the local median
	"min_corrected_neighbors": 2,
	"island_step_vox": 6.0,         # largest step between neighbours of one continuous patch
	"consensus_window": 7,
	"consensus_tol_vox": 6.0,
	"consensus_iters": 3,
	# check: rays marched from the start winding along the step normal
	"air_min_run_vox": 14,          # an air gap counts when at least this long
	"segment_step_vox": 1.0,
	"end_margin_vox": 2,
	"march_max_vox": 220.0,
	"ridge_window_vox": 12,
	"start_margin_vox": 2,
	"next_winding_consensus_window": 11,
	"next_winding_consensus_tol_vox": 12.0,
	"proj_radius_vox": 20.0,
	"min_forward_vox": 6.0,
	"double_step_excess_vox": 20.0,
	"min_valid_rays": 30,
	"min_delivered_fraction": 0.55,
	"accept_margin_share": 0.05,        # "one air gap" must lead "no gap" and "two gaps" by more than this share of the rays
	"fallback_min_fit_move_vox": 0.0,   # legacy absolute guard on the CT march (0 = off; V6-FR used 45), replaced by the evidence below
	# fallback 1: provisional placement on ridges designated by the fit when gap evidence did not pass
	"fit_sheet_min_step_vox": 18.0,     # empirical minimum candidate height in scan voxels
	"fit_sheet_stayed_fraction": 0.5,   # a vertex closer to the start than this fraction of the local step is left out
	"fit_sheet_max_double_share": 0.35, # maximum share of projected rays assigned to the two-or-more class
	"fit_sheet_max_left_share": 0.8,    # nor when the raw fit lies above the start packet on this share of the rays (it floats)
	# fallback 2: CT march, only for a fit that went past the middle of the first air gap without landing on a sheet
	"march_min_past_mid_gap_share": 0.5,  # share of start rays where the raw fit is beyond the middle of the first air gap
	# pocket repair is transactional: a repaired patch is kept only if it does not open a step with its unrepaired neighbours
	"repair_depression_fraction": 0.6,  # a pocket is a vertex lower than this fraction of the level set by the one-gap vertices
	"repair_level_tol_fraction": 0.3,   # its repair must bring it back within this fraction of that level (at least 12 voxels)
	"repair_jump_vox": 8.0,             # and the whole repair must not add steps longer than this
	# recovery of vertices the snap left out although a ridge exists
	"recover_tol_vox": 12.0,
	"recover_window": 7,
	"recover_min_neighbors": 3,
	"recover_max_passes": 30,
	# optional post-regularization and fallback march (disabled by default)
	"smooth_window": 5,
	"smooth_max_shift_vox": 4.0,
	"smooth_iters": 3,
	"march_jump_margin_vox": 28.0,
}

ACCEPTED = 1
__version__ = "0.2.0rc7"
MIN_EDGE_VOX = 1e-6          # two neighbouring vertices closer than this are the same point


def _mark(stages, name, **data):
	"""Optional export for viewers: record that a real step just finished, with the arrays it produced.
	Does nothing when no collector is passed; never changes a result."""
	if stages is None:
		return
	stages.setdefault("events", []).append({"stage": name, "unix_time": time.time()})
	stages.update(data)


@dataclass
class Snap:
	points: np.ndarray      # (H, W, 3) input grid
	snapped: np.ndarray     # (H, W, 3) grid moved onto the ridge where a ridge was taken
	state: np.ndarray       # (H, W) int8
	shift: np.ndarray       # (H, W) signed move along the normal, NaN where none
	inside: np.ndarray      # (H, W) whole profile lies in the CT crop
	threshold: float        # paper / air grey level
	normals: np.ndarray     # (H, W, 3)
	ridges: list            # ridges[i][j] : ridge positions along the normal
	ridge_table: np.ndarray | None = None


def otsu(values: np.ndarray) -> float:
	h, _ = np.histogram(values, bins=256, range=(0, 256))
	p = h / h.sum()
	w = np.cumsum(p)
	m = np.cumsum(p * np.arange(256))
	s = (m[-1] * w - m) ** 2 / np.maximum(w * (1 - w), 1e-12)
	return float(np.argmax(s))


def _nanmedian_filter2d(arr: np.ndarray, size: int, mask: np.ndarray | None = None) -> np.ndarray:
	"""Exact 2D sliding-window nanmedian (mode='nearest') without Python per-pixel callbacks or All-NaN RuntimeWarnings."""
	pad = size // 2
	padded = np.pad(arr, pad, mode="edge")
	has_any = ndimage.maximum_filter(np.isfinite(padded), size=size, mode="constant", cval=False)[pad:-pad, pad:-pad]
	if mask is not None:
		has_any = has_any & mask
	out = np.full(arr.shape, np.nan, dtype=arr.dtype)
	if not has_any.any():
		return out
	win = sliding_window_view(padded, (size, size))[has_any].reshape(-1, size * size)
	cnt = np.isfinite(win).sum(axis=1)
	s = np.sort(np.where(np.isnan(win), np.inf, win), axis=1)
	rows = np.arange(len(cnt))
	lo_v = s[rows, (cnt - 1) >> 1]
	hi_v = s[rows, cnt >> 1]
	out[has_any] = np.where(cnt & 1, lo_v, 0.5 * (lo_v + hi_v)).astype(arr.dtype, copy=False)
	return out


def _sample_interior_profiles(vol, org, points, normals, offsets, smooth):
	"""Sample independent, complete normal profiles in bounded coordinate buffers."""
	count = len(points)
	values = np.empty((count, len(offsets)), dtype=np.float32)
	# Bound each worker's three XYZ buffers on high-resolution crops.
	rows_per_batch = max(1, 128 * 1024 // len(offsets))
	def sample(first):
		rows = slice(first, first + rows_per_batch)
		coords = [points[rows, axis, None] + normals[rows, axis, None] * offsets - org[axis]
				  for axis in (2, 1, 0)]
		raw = ndimage.map_coordinates(vol, coords, order=1, mode="nearest", prefilter=False)
		values[rows] = ndimage.gaussian_filter1d(raw.astype(np.float32), smooth, axis=1)
	batches = range(0, count, rows_per_batch)
	if len(batches) >= 6:
		with ThreadPoolExecutor(max_workers=3) as pool:
			list(pool.map(sample, batches))
	else:
		for first in batches:
			sample(first)
	return values


def _profile_peaks(profiles, prominence, height):
	"""Find all interior peaks, returning paired row and sample indices in order."""
	rows, columns = profiles.shape
	padded = np.empty((rows, columns + 2), dtype=np.float32)
	padded[:, 0] = padded[:, -1] = 1e9
	padded[:, 1:-1] = profiles
	peaks, _ = find_peaks(padded.ravel(), prominence=prominence, height=(height, 1e8))
	row, col = np.divmod(peaks, columns + 2)
	return row, col - 1


def grid_subdivision(step_src: float, step: float) -> int:
	"""Number of intervals each source grid interval is divided into by dense_grid."""
	return max(1, int(round(step_src / step)))


def dense_grid(xyz: np.ndarray, step_src: float, step: float) -> np.ndarray:
	"""Bilinear refinement of an (H, W, 3) grid from spacing step_src to about step."""
	f = grid_subdivision(step_src, step)
	H, W, _ = xyz.shape
	gi = np.linspace(0, H - 1, (H - 1) * f + 1)
	gj = np.linspace(0, W - 1, (W - 1) * f + 1)
	A, B = np.meshgrid(gi, gj, indexing="ij")
	return np.stack([ndimage.map_coordinates(xyz[..., k], [A, B], order=1) for k in range(3)], -1)


def grid_step(xyz: np.ndarray) -> float:
	return float(np.mean([np.linalg.norm(np.diff(xyz, axis=0), axis=-1).mean(), np.linalg.norm(np.diff(xyz, axis=1), axis=-1).mean()]))


def step_normal(P: np.ndarray, offset_sign: float, sigma: float = 3.0) -> np.ndarray:
	"""Smoothed unit normal of the grid, oriented by the sign of the offset."""
	Ps = np.stack([ndimage.gaussian_filter(P[..., k].astype(np.float32), sigma) for k in range(3)], -1)
	U = np.cross(np.gradient(Ps, axis=0), np.gradient(Ps, axis=1))
	U = U / (np.linalg.norm(U, axis=-1, keepdims=True) + 1e-12)
	return (U * float(np.sign(offset_sign))).astype(np.float32)


def _padded_ridges(ridges):
	"""Ordered ridge values per cell, padded with infinity for batched nearest lookup."""
	rows = [row for line in ridges for row in line]
	lengths = np.fromiter(map(len, rows), dtype=np.intp, count=len(rows))
	width = max(1, int(lengths.max(initial=0)))
	table = np.full((len(rows), width), np.inf, np.float32)
	if lengths.any():
		owner = np.repeat(np.arange(len(rows)), lengths)
		begin = np.cumsum(lengths) - lengths
		column = np.arange(len(owner)) - begin[owner]
		table[owner, column] = np.concatenate(rows)
	return table.reshape(len(ridges), len(ridges[0]), width)


def _largest_patch(points, normals, valid, limit):
	"""Directed reachability with the original row-major seed priority.

	The edge test uses the normal at its origin. Ordinary undirected connected
	components would join islands that the original traversal cannot reach.
	"""
	ids = np.full(valid.shape, -1, dtype=np.intp)
	ids[valid] = np.arange(int(valid.sum()))
	if not valid.any():
		return valid.copy()
	src, dst = [], []
	for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
		active = valid[a] & valid[b]
		delta = points[b] - points[a]
		for origin, target in ((a, b), (b, a)):
			projected = (delta[..., None, :] @ normals[origin][..., None])[..., 0, 0]
			connect = active & (np.abs(projected) <= limit)
			src.append(ids[origin][connect])
			dst.append(ids[target][connect])
	src, dst = np.concatenate(src), np.concatenate(dst)
	count = int(valid.sum())
	graph = sparse.csr_matrix((np.ones(len(src), np.bool_), (src, dst)), shape=(count, count))
	n_components, labels = sparse.csgraph.connected_components(graph, directed=True, connection="strong")
	if n_components == 1:
		return valid.copy()
	# Collapse cycles. Each component belongs to the earliest seed that can reach it.
	owners = np.full(n_components, count, dtype=np.intp)
	np.minimum.at(owners, labels, np.arange(count))
	a, b = labels[src], labels[dst]
	different = a != b
	dag = sparse.csr_matrix((np.ones(int(different.sum()), bool), (a[different], b[different])),
		shape=(n_components, n_components))
	indegree = np.bincount(dag.indices, minlength=n_components)
	queue = deque(np.flatnonzero(indegree == 0).tolist())
	while queue:
		node = queue.popleft()
		next_ids = dag.indices[dag.indptr[node]:dag.indptr[node + 1]]
		if next_ids.size:
			owners[next_ids] = np.minimum(owners[next_ids], owners[node])
			indegree[next_ids] -= 1
			queue.extend(next_ids[indegree[next_ids] == 0].tolist())
	seed = owners[labels]
	main = np.zeros_like(valid)
	main[valid] = seed == np.bincount(seed).argmax()
	return main


def snap_to_paper(
	P: np.ndarray,
	vol: np.ndarray,
	org: np.ndarray,
	params: dict = PARAMS,
	q0_foot: np.ndarray | None = None,
	u0_foot: np.ndarray | None = None,
	b1_foot: np.ndarray | None = None,
	d1_foot: np.ndarray | None = None,
) -> Snap:
	"""Move each vertex of P along its normal onto a papyrus ridge of the CT, keeping one continuous patch.

	vol is the CT crop indexed (z, y, x); org is the xyz position of its first voxel.
	Optional barrier arguments (q0_foot, u0_foot, b1_foot, d1_foot) restrict candidate ridges during opt-in fallback marching.
	"""
	p = params
	H, W, _ = P.shape
	R = p["reach_vox"]
	Ps = np.stack([ndimage.gaussian_filter(P[..., k].astype(np.float32), 2.0) for k in range(3)], -1)
	n = np.cross(np.gradient(Ps, axis=0), np.gradient(Ps, axis=1))
	n = (n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)
	t = np.arange(-R, R + 1, 1.0, dtype=np.float32)
	lim = np.array(vol.shape[::-1]) - 2
	p_rel = P - org
	rn = R * np.abs(n)
	inside = ((p_rel - rn >= 1) & (p_rel + rn < lim)).all(-1)
	if "_roi_bounds_xyz" in p:
		lo, hi = p["_roi_bounds_xyz"]
		inside &= ((P - rn >= lo) & (P + rn < hi)).all(-1)
	# Affine profiles attain their coordinate extrema at the two ends. Use
	# the same operation order as each actual sample for boundary rounding.
	first = P + t[0] * n - org
	last = P + t[-1] * n - org
	inside &= ((np.minimum(first, last) >= 1) & (np.maximum(first, last) < lim)).all(-1)
	on_paper = np.zeros((H, W), dtype=bool)
	if inside.any():
		profiles = _sample_interior_profiles(vol, org, P[inside], n[inside], t, p["profile_smooth_vox"])
		thr = otsu(profiles)
		on_paper[inside] = profiles[:, R] > thr
		row, col = _profile_peaks(profiles, p["ridge_prominence"], thr)
		vertex = np.flatnonzero(inside)[row]
		offset = t[col]
		if b1_foot is not None and q0_foot is not None and u0_foot is not None:
			h0 = np.einsum("ijk,ijk->ij", P - q0_foot, u0_foot).ravel()[vertex]
			cosine = np.einsum("ijk,ijk->ij", n, u0_foot).ravel()[vertex]
			barrier = b1_foot.ravel()[vertex]
			height = h0 + offset * cosine
			keep = ~np.isfinite(barrier) | (height >= barrier)
			if d1_foot is not None:
				upper = d1_foot.ravel()[vertex]
				keep &= ~np.isfinite(barrier) | ~np.isfinite(upper) | (height <= upper + p.get("march_jump_margin_vox", 28.0))
			vertex, offset = vertex[keep], offset[keep]
	else:
		thr = 80.0
		vertex, offset = np.empty(0, np.intp), np.empty(0, np.float32)
	lengths = np.bincount(vertex, minlength=H*W)
	ends = np.cumsum(lengths)
	flat = np.split(offset, ends[:-1])
	ridges = [flat[i*W:(i+1)*W] for i in range(H)]
	width = max(1, int(lengths.max(initial=0)))
	table = np.full((H*W, width), np.inf, np.float32)
	table[vertex, np.arange(len(vertex)) - (ends - lengths)[vertex]] = offset
	table = table.reshape(H, W, width)

	d = np.full((H, W), np.nan, dtype=np.float32)
	state = np.zeros((H, W), np.int8)

	closest = np.take_along_axis(table, np.abs(table).argmin(axis=-1)[..., None], axis=-1)[..., 0]
	anchors = inside & on_paper & (np.abs(closest) <= p["anchor_snap_vox"])
	state[anchors], d[anchors] = 1, closest[anchors]
	# Process FIFO waves in their original order. Within a wave, new moves
	# are immediately visible to later attempts exactly as in the scalar queue.
	di = np.array([-1,-1,-1,0,0,1,1,1], dtype=np.intp)
	dj = np.array([-1,0,1,-1,1,-1,0,1], dtype=np.intp)
	def propagate(seeds):
		wave = np.flatnonzero(seeds)
		while wave.size:
			i, j = np.divmod(wave, W)
			r, c = i[:,None] + di, j[:,None] + dj
			in_grid = (r >= 0) & (r < H) & (c >= 0) & (c < W)
			r, c = r[in_grid], c[in_grid]
			pending = (state[r,c] == 0) & (lengths[r*W+c] > 0)
			new = []
			for a, b in zip(r[pending].tolist(), c[pending].tolist()):
				if state[a,b]:
					continue
				nb = d[max(0,a-1):a+2, max(0,b-1):b+2].ravel().tolist()
				nb = sorted(v for v in nb if v == v)
				if len(nb) < p["min_corrected_neighbors"]:
					continue
				pred = (nb[len(nb)//2] + nb[(len(nb)-1)//2]) * .5
				rg = ridges[a][b]
				k = int(rg.searchsorted(pred))
				if k == len(rg) or (k and pred - float(rg[k-1]) <= float(rg[k]) - pred):
					k -= 1
				if abs(float(rg[k]) - pred) <= p["follow_tol_vox"]:
					d[a,b] = rg[k]
					state[a,b] = 2
					new.append(a*W+b)
			wave = np.asarray(new, dtype=np.intp)
	propagate(anchors)

	# keep the largest patch where the snapped surface is continuous; undo the rest and regrow from the main patch
	T3 = np.stack([P[..., k] + np.nan_to_num(d) * n[..., k] for k in range(3)], -1)
	ok = state > 0
	main = _largest_patch(T3, n, ok, p["island_step_vox"])
	if np.any(ok & ~main):
		d[ok & ~main] = np.nan
		state[ok & ~main] = 0
		propagate(main)

	# each kept vertex re-hooks to the ridge nearest the median move of its neighbourhood
	for _ in range(p["consensus_iters"]):
		active = state > 0
		dm = _nanmedian_filter2d(np.where(active, d, np.nan), p["consensus_window"], mask=active)
		row, col = np.nonzero(active & np.isfinite(dm))
		values = table[row, col]
		nearest = values[np.arange(len(row)), np.abs(values - dm[row, col, None]).argmin(axis=1)]
		change = (np.abs(nearest - dm[row, col]) <= p["consensus_tol_vox"]) & (nearest != d[row, col])
		d[row[change], col[change]] = nearest[change]
		if not change.any():
			break
	Q = np.where(np.isfinite(d)[..., None], P + np.nan_to_num(d)[..., None] * n, P)
	return Snap(P, Q, state, d, inside, thr, n, ridges, table)


def _inpaint_nearest(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
	if not valid.any():
		return np.zeros_like(arr, dtype=np.float32)
	if valid.all():
		return arr.astype(np.float32)
	idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
	return arr[tuple(idx)].astype(np.float32)


def march_rays(A: np.ndarray, U: np.ndarray, vol: np.ndarray, org: np.ndarray, thr: float, params: dict = PARAMS):
	"""Read the CT along rays A + s U. For each ray: ridges met right after an air gap and the width of that gap,
	plus the middle of the first and second air gaps."""
	p = params
	s = np.arange(0.0, int(p["march_max_vox"]) + 1.0, 1.0, dtype=np.float32)
	N = len(A)
	if N == 0:
		return [], np.array([], dtype=np.float32), np.array([], dtype=np.float32)
	b1 = np.full(N, np.nan, dtype=np.float32)
	b2 = np.full(N, np.nan, dtype=np.float32)
	empty = np.empty(0, np.float32)
	events = [(empty, empty)] * N
	prom = p["ridge_prominence"] / 2.0
	rw = int(p["ridge_window_vox"])
	index = np.arange(len(s))
	limit = np.array(vol.shape[::-1]) - 2
	# Each ray is independent. Share the original working-memory allowance across
	# the three workers and keep the result at the input ray's position.
	parallel = N >= 6144
	batch_size = 672 if parallel else 2048

	def sample_batch(start):
		end = min(start + batch_size, N)
		pts = A[start:end, None, :] + s[None,:,None] * U[start:end,None,:] - org
		ok = ((pts >= 1) & (pts < limit)).all(axis=-1)
		if "_roi_bounds_xyz" in p:
			lo, hi = p["_roi_bounds_xyz"]
			ok &= ((pts + org >= lo) & (pts + org < hi)).all(axis=-1)
		stop = np.where(ok.all(axis=1), len(s), ok.argmin(axis=1))
		rows = np.flatnonzero(stop >= 20)
		if not rows.size:
			return
		pos, stop = pts[rows], stop[rows]
		if "_roi_bounds_xyz" in p:
			# Match the historical constant padding after the first crop exit.
			pos = pos[np.arange(len(rows))[:,None], np.minimum(index, stop[:,None]-1)]
		values = ndimage.map_coordinates(vol, [pos[...,2],pos[...,1],pos[...,0]],
			order=1, mode="nearest").astype(np.float32)
		values = ndimage.gaussian_filter1d(values, 1.0, axis=1)
		air = (values <= thr) & (index < stop[:,None])
		air[:, :p["start_margin_vox"]] = False
		transitions = np.diff(air.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
		row, left = np.nonzero(transitions == 1)
		_, right = np.nonzero(transitions == -1)
		width = right - left
		keep = (width >= p["air_min_run_vox"]) & (right < stop[row])
		row, left, right, width = row[keep], left[keep], right[keep], width[keep]
		if not row.size:
			return
		mid = (left + right) * .5
		count = np.bincount(row, minlength=len(rows))
		ends = np.cumsum(count)
		first = ends - count
		target = start + rows
		b1[target[count >= 1]] = mid[first[count >= 1]]
		b2[target[count >= 2]] = mid[first[count >= 2]+1]
		window = values[row[:,None], np.minimum(right[:,None] + np.arange(rw+1), len(s)-1)]
		# find_peaks ignores both endpoints. Higher sentinels reproduce the
		# per-window prominence calculation without a SciPy call per air gap.
		padded = np.pad(window, ((0,0),(1,1)), constant_values=1e9)
		peaks, _ = find_peaks(padded.ravel(), prominence=prom, height=(None,1e8))
		pr, pc = np.divmod(peaks, padded.shape[1])
		offset = np.argmax(window, axis=1)
		pr, pi = np.unique(pr, return_index=True)
		offset[pr] = pc[pi]-1
		ridges = (right + offset).astype(np.float32)
		widths = width.astype(np.float32)
		for r in np.flatnonzero(count):
			events[target[r]] = (ridges[first[r]:ends[r]], widths[first[r]:ends[r]])
	starts = range(0, N, batch_size)
	if parallel:
		with ThreadPoolExecutor(max_workers=3) as workers:
			list(workers.map(sample_batch, starts))
	else:
		for start in starts:
			sample_batch(start)
	return events, b1, b2


def _consensus_maps(use, b1_use, mask, p, barrier_cap):
	"""Rasterize selected events and smooth them; event selection stays with the caller."""
	H, W = mask.shape
	first_map = np.full((H, W), np.nan, dtype=np.float32)
	b1_raw = np.full((H, W), np.nan, dtype=np.float32)
	idx = np.argwhere(mask)
	for k, ((i, j), (ev, _)) in enumerate(zip(idx, use)):
		b1_raw[i, j] = b1_use[k]
		if len(ev) >= 1:
			first_map[i, j] = ev[0]
	med = _nanmedian_filter2d(first_map, p["next_winding_consensus_window"], mask=mask)
	d1_raw = np.full((H, W), np.nan, dtype=np.float32)
	for (i, j), (ev, _) in zip(idx, use):
		if len(ev) and np.isfinite(med[i, j]):
			q = np.abs(ev - med[i, j]).argmin()
			if abs(ev[q] - med[i, j]) <= p["next_winding_consensus_tol_vox"]:
				d1_raw[i, j] = ev[q]
	b1_med = _nanmedian_filter2d(b1_raw, p["next_winding_consensus_window"])
	b1_map = ndimage.gaussian_filter(_inpaint_nearest(b1_med, np.isfinite(b1_med)), sigma=3.0)
	d1_smooth = ndimage.gaussian_filter(_inpaint_nearest(d1_raw, np.isfinite(d1_raw)), sigma=2.5)
	b1_map = np.clip(np.minimum(b1_map, 0.6 * d1_smooth), 6.0, barrier_cap)
	return b1_map, d1_smooth, d1_raw


def consensus_target(events, b1, b2, mask: np.ndarray, params: dict = PARAMS):
	"""Maps on the start grid: half-gap barrier and distance to the next winding, by spatial consensus.
	A thin internal split of the start winding (a small gap followed by a clearly wider one) is skipped."""
	p = params
	H, W = mask.shape
	first = np.array([e[0] if len(e) else np.nan for e, _ in events], dtype=np.float32)
	second = np.array([e[1] if len(e) >= 2 else np.nan for e, _ in events], dtype=np.float32)
	w0 = np.array([w[0] if len(w) else np.nan for _, w in events], dtype=np.float32)
	w1 = np.array([w[1] if len(w) >= 2 else np.nan for _, w in events], dtype=np.float32)
	valid = np.isfinite(first)
	use = events
	b1_use = b1.copy()
	if valid.sum() > 100:
		blister = valid & np.isfinite(second) & (w0 <= 18.0) & (w1 >= 26.0) & (w1 >= 1.8 * w0)
		if blister.sum() > 0.15 * valid.sum():
			med_blister = float(np.nanmedian(first[blister]))
			high = valid & (w0 >= 26.0) & (first >= med_blister + 28.0)
			if high.sum() > 0.12 * valid.sum():
				cutoff = 0.5 * (med_blister + float(np.nanmedian(first[high])))
				use = [(e[e >= cutoff], w[e >= cutoff]) for e, w in events]
				b1_use = np.where((first < cutoff) & np.isfinite(b2), b2, b1)
	return _consensus_maps(use, b1_use, mask, p, 85.0)


def consensus_target_v6f(events, b1, b2, mask: np.ndarray, params: dict = PARAMS):
	"""Delamination-aware multi-event ray consensus for V6-F:
	Detects local and global start-winding delamination splits (narrow gap w0 followed by wider inter-winding gap w1
	where the second event matches the clean target-sheet height h_ref within +-26 voxels) and promotes the second
	event and its half-gap barrier b2."""
	p = params
	H, W = mask.shape
	first = np.array([e[0] if len(e) else np.nan for e, _ in events], dtype=np.float32)
	second = np.array([e[1] if len(e) >= 2 else np.nan for e, _ in events], dtype=np.float32)
	w0 = np.array([w[0] if len(w) else np.nan for _, w in events], dtype=np.float32)
	w1 = np.array([w[1] if len(w) >= 2 else np.nan for _, w in events], dtype=np.float32)
	valid = np.isfinite(first)
	use = list(events)
	b1_use = b1.copy()
	promoted = np.zeros(len(events), dtype=bool)
	if valid.sum() > 100:
		clean = valid & ((~np.isfinite(w1)) | (w0 >= w1) | (w0 >= 28.0))
		if clean.sum() >= 0.15 * valid.sum():
			h_clean_med = float(np.nanmedian(first[clean]))
			h_clean_p65 = float(np.nanpercentile(first[clean], 65))
			if h_clean_med >= 78.0:
				low_split = valid & np.isfinite(second) & (w0 <= 36.0) & (w1 >= 18.0) & (w1 >= 1.15 * w0) & (first <= h_clean_p65 - 20.0)
				if low_split.sum() >= 0.03 * valid.sum():
					h_ref = h_clean_p65 if (low_split.sum() > 0.20 * valid.sum()) else h_clean_med
					h_low1 = float(np.nanmedian(first[low_split]))
					h_low2 = float(np.nanmedian(second[low_split]))
					if (h_ref - h_low1 >= 40.0) and (abs(h_low2 - h_ref) <= 26.0):
						cutoff = 0.5 * (h_low1 + h_ref)
						promote_k = valid & np.isfinite(second) & (first < cutoff) & (w1 >= w0) & (second <= h_ref + 35.0)
						for k in np.nonzero(promote_k)[0]:
							ev_k, w_k = use[k]
							use[k] = (ev_k[1:], w_k[1:])
							if np.isfinite(b2[k]):
								b1_use[k] = b2[k]
							promoted[k] = True
	b1_map, d1_smooth, d1_raw = _consensus_maps(use, b1_use, mask, p, 95.0)
	prom_map = np.zeros((H, W), dtype=bool)
	prom_map[mask] = promoted
	return b1_map, d1_smooth, d1_raw, prom_map


def _tangent_frame(u0: np.ndarray):
	u_mean = u0.mean(axis=0)
	u_mean = u_mean / (np.linalg.norm(u_mean) + 1e-12)
	ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(u_mean[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
	t1 = np.cross(u_mean, ref)
	t1 /= np.linalg.norm(t1) + 1e-12
	return t1, np.cross(u_mean, t1)


def project_on_rays(Q0, U0, mask0, Q1, mask1, r_max: float):
	"""Height of the arrival surface Q1 above each start vertex, measured along the start ray (Q0, U0)."""
	H, W = mask0.shape
	h_map = np.full((H, W), np.nan, dtype=np.float32)
	q1_proj = np.zeros_like(Q0, dtype=np.float32)
	if not mask0.any() or not mask1.any():
		return h_map, q1_proj
	pts0, u0, pts1 = Q0[mask0], U0[mask0], Q1[mask1]
	t1, t2 = _tangent_frame(u0)
	c0 = np.c_[pts0 @ t1, pts0 @ t2]
	c1 = np.c_[pts1 @ t1, pts1 @ t2]
	dists, nn = query_tree(cKDTree(c1), c0, k=min(8, len(pts1)), distance_upper_bound=r_max)
	if dists.ndim == 1:
		dists, nn = dists[:, None], nn[:, None]
	# k is at most eight. A missing tree result has index len(pts1).
	diff = pts1[np.minimum(nn, len(pts1) - 1)] - pts0[:, None, :]
	h = (diff @ u0[..., None])[..., 0]
	perp = np.linalg.norm(diff - h[..., None] * u0[:, None, :], axis=-1)
	keep = (dists < r_max) & (perp <= r_max)
	w = np.where(keep, 1.0 / (perp + 1.0) ** 2, 0.)
	den = w.sum(axis=1)
	rows = den > 0
	w[rows] /= den[rows, None]
	height = (w * h).sum(axis=1)
	i, j = np.nonzero(mask0)
	h_map[i[rows], j[rows]] = height[rows]
	q1_proj[i[rows], j[rows]] = pts0[rows] + height[rows, None].astype(u0.dtype) * u0[rows]
	return h_map, q1_proj


def footpoints(Q0, U0, mask0, b1_map, P):
	"""For each vertex of P: nearest start vertex in the tangent plane, its ray direction and its barrier height."""
	H, W, _ = P.shape
	if not mask0.any():
		return np.zeros_like(P), np.zeros_like(P), np.full((H, W), np.nan, dtype=np.float32)
	pts0, u0, b0 = Q0[mask0], U0[mask0], b1_map[mask0]
	t1, t2 = _tangent_frame(u0)
	flat = P.reshape(-1, 3)
	_, nn = query_tree(cKDTree(np.c_[pts0 @ t1, pts0 @ t2]), np.c_[flat @ t1, flat @ t2], k=1)
	return pts0[nn].reshape(H, W, 3), u0[nn].reshape(H, W, 3), b0[nn].reshape(H, W)


def count_air(A, B, vol, org, thr, params: dict = PARAMS) -> np.ndarray:
	"""Number of air runs of at least air_min_run_vox on each segment A[k] -> B[k]."""
	p = params
	if len(A) == 0:
		return np.zeros(0, int)
	L = np.linalg.norm(B - A, axis=1)
	M = np.maximum(2, np.ceil(L / p["segment_step_vox"]).astype(int) + 1)
	offsets = np.r_[0, np.cumsum(M)]
	total_pts = int(offsets[-1])
	idx = np.arange(total_pts)
	seg_id = np.repeat(np.arange(len(A)), M)
	local_i = idx - offsets[seg_id]
	s = (local_i / np.maximum(1, M[seg_id] - 1))[:, None]
	pts = A[seg_id] + s * (B[seg_id] - A[seg_id]) - org
	air_all = ndimage.map_coordinates(vol, [pts[:, 2], pts[:, 1], pts[:, 0]], order=1, mode="nearest") <= thr
	e = p["end_margin_vox"]
	out = np.zeros(len(A), int)
	step_scale = L / np.maximum(1, M - 1)
	min_run = p["air_min_run_vox"]
	if e:
		air_all &= (local_i >= e) & (local_i < M[seg_id] - e)
	# A run may touch a segment endpoint when end_margin_vox is zero.
	prev_air = np.r_[False, air_all[:-1]]
	next_air = np.r_[air_all[1:], False]
	first = np.flatnonzero(air_all & (~prev_air | (local_i == 0)))
	last = np.flatnonzero(air_all & (~next_air | (local_i + 1 == M[seg_id])))
	owners = seg_id[first]
	long_enough = (last - first + 1) * step_scale[owners] >= min_run
	out = np.bincount(owners[long_enough], minlength=len(A))
	return out


def recover(snap: Snap, Q, state, shift, params: dict = PARAMS):
	"""Hook vertices the snap left out although a ridge exists: take the ridge nearest the median move of the already
	placed neighbours, if close enough. Recovered vertices get state 3."""
	p = params
	state = state.copy()
	d = shift.copy()
	h = p["recover_window"] // 2
	# A row-major predecessor within h rows and columns always has a smaller
	# (h+1)*row + column. Sites on the same diagonal are independent.
	# This preserves immediate updates while evaluating neighbourhoods in batches.
	table = snap.ridge_table if getattr(snap, "ridge_table", None) is not None else _padded_ridges(snap.ridges)
	candidates = (state == 0) & snap.inside & np.isfinite(table[..., 0])
	rows, cols = np.nonzero(candidates)
	if len(rows):
		padding = np.pad(d, h, constant_values=np.nan)
		windows = sliding_window_view(padding, (2*h+1, 2*h+1))
		rank = (h+1)*rows + cols
		order = np.argsort(rank, kind="stable")
		diagonals = np.split(order, np.flatnonzero(np.diff(rank[order])) + 1)
		for _ in range(p["recover_max_passes"]):
			changed = 0
			for indices in diagonals:
				i, j = rows[indices], cols[indices]
				open_sites = candidates[i, j]
				if not open_sites.any():
					continue
				i, j = i[open_sites], j[open_sites]
				neighbors = np.sort(windows[i,j].reshape(len(i), -1), axis=-1)
				count = np.isfinite(neighbors).sum(axis=-1)
				ok = count >= p["recover_min_neighbors"]
				if not ok.any():
					continue
				i, j, neighbors, count = i[ok], j[ok], neighbors[ok], count[ok]
				k = np.arange(len(i))
				median = (neighbors[k, (count-1)//2] + neighbors[k, count//2]) * .5
				rg = table[i,j]
				nearest = rg[k, np.abs(rg-median[:,None]).argmin(axis=-1)]
				take = np.abs(nearest-median) <= p["recover_tol_vox"]
				ii, jj = i[take], j[take]
				d[ii,jj] = padding[ii+h,jj+h] = nearest[take]
				state[ii,jj], candidates[ii,jj] = 3, False
				changed += len(ii)
			if not changed:
				break
	rec = state == 3
	Q = np.where(rec[..., None], snap.points + np.nan_to_num(d)[..., None] * snap.normals, Q)
	return Q, state, d, int(rec.sum())


def _jump_vertices(Q: np.ndarray, valid: np.ndarray, thr_step: float = 8.0) -> np.ndarray:
	has_jump = np.zeros(valid.shape, dtype=bool)
	for ax in (0, 1):
		a = [slice(None)] * 2
		b = [slice(None)] * 2
		a[ax] = slice(0, -1)
		b[ax] = slice(1, None)
		m = valid[tuple(a)] & valid[tuple(b)]
		jmp = m & (np.linalg.norm(Q[tuple(b)] - Q[tuple(a)], axis=-1) > thr_step)
		has_jump[tuple(a)] |= jmp
		has_jump[tuple(b)] |= jmp
	return has_jump


def _long_edge_regression_in_coordinates(Q_before, valid_before, Q_after, valid_after, threshold):
	"""Compare edge identities, never an aggregate allowance for new jumps."""
	for axis in (0, 1):
		a, b = [slice(None)] * 2, [slice(None)] * 2
		a[axis], b[axis] = slice(0, -1), slice(1, None)
		a, b = tuple(a), tuple(b)
		before = np.linalg.norm(Q_before[b] - Q_before[a], axis=-1)
		after = np.linalg.norm(Q_after[b] - Q_after[a], axis=-1)
		old_valid = valid_before[a] & valid_before[b]
		new_valid = valid_after[a] & valid_after[b]
		bad = new_valid & (after > threshold + 1e-6) & (~old_valid | (before <= threshold) | (after > before + 1e-6))
		if bad.any():
			return True
	return False


def _new_or_worse_long_edge(Q_before, valid_before, Q_after, valid_after, threshold):
	# Guard both working geometry and the coordinates actually written to TIFF.
	if _long_edge_regression_in_coordinates(Q_before, valid_before, Q_after, valid_after, threshold):
		return True
	before = np.asarray(Q_before, np.float32).astype(np.float64)
	after = np.asarray(Q_after, np.float32).astype(np.float64)
	return _long_edge_regression_in_coordinates(before, valid_before, after, valid_after, threshold)

def regularize_within_paper(
	s1: Snap,
	Q: np.ndarray,
	state: np.ndarray,
	domain: np.ndarray,
	vol: np.ndarray,
	org: np.ndarray,
	thr: float,
	q0_f: np.ndarray | None = None,
	u0_f: np.ndarray | None = None,
	b1_f: np.ndarray | None = None,
	params: dict = PARAMS,
) -> np.ndarray:
	"""Targeted papyrus-core normal regularizer:
	- Leaves all already-continuous vertices (4-connected 3D step <= 8 voxels) untouched on their exact CT ridge peak.
	- On vertices participating in a >8-voxel step, prefers a true CT ridge in s1.ridges near the 5x5 median if one exists;
	  otherwise damps the normal offset toward the 5x5 median within +-smooth_max_shift_vox.
	- Requires the entire trilinearly interpolated movement segment to remain in the CT core
	  (CT >= max(thr + 2, 0.80 * CT_orig)); bounds the actual displacement from the input, preserves its tangential part,
	  above the half-air barrier b1_f, and reverts any move that would create a new >8-voxel edge."""
	p = params
	P = s1.points
	normals = s1.normals
	valid = domain & (state > 0)
	if not valid.any():
		return Q
	win_size = int(p.get("smooth_window", 5))
	max_shift = float(p.get("smooth_max_shift_vox", 4.0))
	iters = int(p.get("smooth_iters", 3))
	Q_work = Q.copy()
	d_orig = np.einsum("ijk,ijk->ij", Q_work - P, normals).astype(np.float32)
	d_work = d_orig.copy()
	lim = np.array(vol.shape[::-1]) - 2
	pts0 = Q_work[valid].astype(np.float32).astype(np.float64) - org
	ct_orig = np.zeros(state.shape, dtype=np.float64)
	ct_orig[valid] = ndimage.map_coordinates(vol, [pts0[:, 2], pts0[:, 1], pts0[:, 0]], order=1, mode="nearest", output=np.float64)
	use_barrier = (b1_f is not None) and (q0_f is not None) and (u0_f is not None)

	for _ in range(iters):
		target_mask = valid & _jump_vertices(Q_work, valid, 8.0)
		if not target_mask.any():
			break
		d_med = _nanmedian_filter2d(np.where(valid, d_work, np.nan), win_size, mask=target_mask)
		idx_t = np.argwhere(target_mask)
		d_cand = np.clip(d_med[target_mask], d_orig[target_mask] - max_shift, d_orig[target_mask] + max_shift)
		for k, (i, j) in enumerate(idx_t):
			mv = float(d_med[i, j])
			if not np.isfinite(mv):
				d_cand[k] = d_work[i, j]
				continue
			rg = s1.ridges[i][j]
			if len(rg):
				rk = float(rg[np.abs(rg - mv).argmin()])
				if abs(rk - mv) <= max_shift and abs(rk - d_orig[i, j]) <= max_shift:
					d_cand[k] = rk
		Q_cand = Q[target_mask] + (d_cand - d_orig[target_mask])[:, None] * normals[target_mask]
		pts_c = Q_cand - org
		in_b = ((pts_c >= 1) & (pts_c < lim)).all(-1)
		min_ct = np.maximum(thr + 2.0, 0.80 * ct_orig[target_mask])
		Q_serialized = Q_cand.astype(np.float32).astype(np.float64)
		Q_initial_serialized = Q[target_mask].astype(np.float32).astype(np.float64)
		minimum = segment_min_ct(Q_work[target_mask].astype(np.float32).astype(np.float64), Q_serialized, vol, org)
		ok_p = in_b & (minimum >= min_ct - 1e-6) & np.isfinite(d_cand)
		ok_p &= np.linalg.norm(Q_cand - Q[target_mask], axis=-1) <= max_shift + 1e-6
		ok_p &= np.linalg.norm(Q_serialized - Q_initial_serialized, axis=-1) <= max_shift + 1e-6
		if "_roi_bounds_xyz" in p:
			lo, hi = p["_roi_bounds_xyz"]
			ok_p &= ((Q_cand >= lo) & (Q_cand < hi)).all(-1)
		if use_barrier:
			h_c = np.einsum("ij,ij->i", Q_cand - q0_f[target_mask], u0_f[target_mask])
			b1_t = b1_f[target_mask]
			ok_p &= (~np.isfinite(b1_t) | (h_c >= np.minimum(10.0, b1_t - 6.0)))
		if not ok_p.any():
			break
		Q_next = Q_work.copy()
		d_next = d_work.copy()
		upd_idx = idx_t[ok_p]
		Q_next[upd_idx[:, 0], upd_idx[:, 1]] = Q_cand[ok_p]
		d_next[upd_idx[:, 0], upd_idx[:, 1]] = d_cand[ok_p]
		if _new_or_worse_long_edge(Q_work, valid, Q_next, valid, 8.0):
			break
		Q_work = Q_next
		d_work = d_next
	return Q_work


def _local_step(height: np.ndarray, placed: np.ndarray, block: int = 16) -> np.ndarray:
	"""Step height the surface itself claims locally: median of `height` over blocks of `block` vertices, smoothed and
	interpolated back to the grid. NaN everywhere when no block holds enough placed vertices."""
	H, W = height.shape
	hb, wb = -(-H // block), -(-W // block)
	med = np.full((hb, wb), np.nan, dtype=np.float32)
	for a in range(hb):
		for b in range(wb):
			sl = (slice(a * block, (a + 1) * block), slice(b * block, (b + 1) * block))
			v = height[sl][placed[sl]]
			if len(v) >= 8:
				med[a, b] = np.median(v)
	if not np.isfinite(med).any():
		return np.full((H, W), np.nan, dtype=np.float32)
	med = ndimage.gaussian_filter(_inpaint_nearest(med, np.isfinite(med)), 1.0)
	gi, gj = np.meshgrid((np.arange(H) + 0.5) / block - 0.5, (np.arange(W) + 0.5) / block - 0.5, indexing="ij")
	return ndimage.map_coordinates(med, [gi, gj], order=1, mode="nearest").astype(np.float32)


def _count_steps(Q: np.ndarray, valid: np.ndarray, thr_step: float) -> int:
	n = 0
	for ax in (0, 1):
		a = [slice(None)] * 2
		b = [slice(None)] * 2
		a[ax] = slice(0, -1)
		b[ax] = slice(1, None)
		a, b = tuple(a), tuple(b)
		n += int((valid[a] & valid[b] & (np.linalg.norm(Q[b] - Q[a], axis=-1) > thr_step)).sum())
	return n


def commit_repairs(Q_before, state_before, height_before, Q_after, state_after, height_after, level, params: dict = PARAMS):
	"""Transactional pocket repair: compare before and after, keep only what is justified, roll back the rest.

	level : (H, W) step height set locally by the vertices that crossed exactly one air gap (the evidence the surface was
	        accepted on). A start pocket is a depression below that level; repairing it means bringing it back to it.
	A repaired vertex is kept only if it was lower than repair_depression_fraction x level before, and lies within
	repair_level_tol_fraction x level (at least 12 voxels) of it after. A vertex that was already at the level of the
	accepted surface was not trapped: moving it by about one winding is exactly the destructive repair this guards against.
	If what is kept adds steps longer than repair_jump_vox to the surface, everything is rolled back.
	Returns (Q, state, vertices kept, vertices rolled back)."""
	p = params
	moved = (state_after != state_before) | (Q_after != Q_before).any(-1)
	if not moved.any():
		return Q_after, state_after, 0, 0
	tol = np.maximum(12.0, p["repair_level_tol_fraction"] * level)
	was_low = (state_before == 0) | (height_before < p["repair_depression_fraction"] * level)
	keep = moved & np.isfinite(level) & was_low & (state_after > 0) & (np.abs(height_after - level) <= tol)
	Q = np.where(keep[..., None], Q_after, Q_before)
	state = np.where(keep, state_after, state_before)
	if keep.any() and _new_or_worse_long_edge(Q_before, state_before > 0, Q, state > 0, p["repair_jump_vox"]):
		return Q_before, state_before, 0, int(moved.sum())
	return Q, state, int(keep.sum()), int((moved & ~keep).sum())


def _check_inputs(start_xyz, fit_xyz, vol, org, offset_sign):
	"""Refuse inputs the method was never measured on, with a message that says what is wrong."""
	start_xyz, fit_xyz = np.asarray(start_xyz), np.asarray(fit_xyz)
	for name, g in (("start", start_xyz), ("fit", fit_xyz)):
		if g.ndim != 3 or g.shape[-1] != 3:
			raise ValueError(f"{name} grid must have shape (h, w, 3), got {g.shape}")
		if g.shape[0] < 2 or g.shape[1] < 2:
			raise ValueError(f"{name} grid must be at least 2 x 2 vertices, got {g.shape[:2]}")
		if not np.isfinite(g).all():
			raise ValueError(f"{name} grid has non-finite coordinates")
		if (g <= 0).all(axis=-1).any():
			raise ValueError(f"{name} grid has absent vertices (the (-1, -1, -1) sentinel); pass a window where every vertex is present")
	if fit_xyz.shape != start_xyz.shape:
		raise ValueError(f"start and fit grids must have the same shape, got {start_xyz.shape} and {fit_xyz.shape}")
	for name, g in (("start", start_xyz), ("fit", fit_xyz)):
		g64 = g.astype(np.float64)
		edges = min(float(np.linalg.norm(np.diff(g64, axis=0), axis=-1).min()), float(np.linalg.norm(np.diff(g64, axis=1), axis=-1).min()))
		if edges < MIN_EDGE_VOX:
			raise ValueError(f"{name} grid has coincident neighbouring vertices (an edge shorter than {MIN_EDGE_VOX} voxel)")
		cells = np.linalg.norm(np.cross(g64[1:, :-1] - g64[:-1, :-1], g64[:-1, 1:] - g64[:-1, :-1]), axis=-1)
		if float(cells.max()) < MIN_EDGE_VOX ** 2:
			raise ValueError(f"{name} grid is degenerate: all its vertices lie on a line, it spans no surface")
	vol = np.asarray(vol)
	if vol.ndim != 3:
		raise ValueError(f"CT crop must be a 3D array indexed (z, y, x), got {vol.ndim} dimensions")
	if vol.dtype != np.uint8:
		raise ValueError(f"CT crop must be uint8 (thresholds are 8-bit grey levels), got {vol.dtype}")
	if vol.size == 0 or min(vol.shape) < 2:
		raise ValueError(f"CT crop is empty or flat, shape {vol.shape}")
	# Two different measured values prove contrast. If the coarse lattice is
	# uniform, inspect the whole input so that a single off-lattice voxel counts.
	strides = tuple(slice(None, None, max(1, size // 32)) for size in vol.shape)
	witness = vol[strides]
	if witness.min() == witness.max() and vol.min() == vol.max():
		raise ValueError(f"CT crop has a single grey level ({int(vol.flat[0])}): no CT contrast to identify a ridge")
	org = np.asarray(org, dtype=float)
	if org.shape != (3,) or not np.isfinite(org).all():
		raise ValueError("org must be the xyz position of the first voxel of the crop (3 finite numbers)")
	if offset_sign not in (1, -1):
		raise ValueError("offset_sign must be +1 or -1")
	return start_xyz, fit_xyz, vol, org


def _march_out(out, Q_m, state_m, dom_m, s1, p, stages):
	"""V6-FS: deliver a fallback march only if it places at least min_delivered_fraction of its domain."""
	if (state_m > 0).sum() < p["min_delivered_fraction"] * max(1, int(dom_m.sum())):
		reason = (f"march placed too few vertices: {int((state_m > 0).sum())}/{int(dom_m.sum())} vertices "
		          f"in the march domain, minimum {p['min_delivered_fraction']:.1%}")
		out.update(xyz=s1.snapped, state=np.zeros_like(s1.state), fallback_refused=reason, refusal_reason=reason)
		out.pop("fallback_height_from", None)
		_mark(stages, "surface_refused")
		return out
	p["_hole_domain"] = dom_m
	out.update(xyz=Q_m, state=state_m, domain=dom_m, fallback_marched=True, delivery_basis="ct_march")
	_mark(stages, "surface_fallback_marched", xyz_final=Q_m, state_final=state_m)
	return out


def _gap_vote_reason(counts, n_valid, p):
	"""Describe the classifier vote using exactly the denominator and margin used in the decision."""
	if n_valid < p["min_valid_rays"]:
		return f"undecided: too few valid rays ({n_valid}, minimum {p['min_valid_rays']}); no gap votes cast"
	c0, c1, c2 = map(int, counts)
	lead = c1 - max(c0, c2)
	margin = p["accept_margin_share"]
	if lead > margin * n_valid:
		outcome = "one-gap class passed the vote"
	elif abs(lead) <= margin * n_valid:
		outcome = "near tie: insufficient one-gap lead"
	elif c0 == c2:
		outcome = "tie between the no-gap and two-or-more classes; the one-gap class is behind"
	else:
		outcome = "no-gap class leads" if c0 > c2 else "two-or-more class leads"
	return (f"{outcome}; vote counts (0/1/2+) = {c0}/{c1}/{c2} for {n_valid} valid projected rays; "
	        f"one-gap lead {100 * lead / n_valid:+.2f} percentage points, "
	        f"accept_margin_share requires more than {100 * margin:g} percentage points")


def _defer_smoothing(params, snap, domain, foot, normal, barrier):
	"""Retain the branch's CT ridges and winding barrier for use on the final placement."""
	params["_regularizer"] = (snap, domain, foot, normal, barrier)


def _snap_offset_surface_impl(
	start_xyz,
	fit_xyz,
	vol,
	org,
	offset_sign: float,
	params: dict = PARAMS,
	stages: dict | None = None,
	*,
	smooth_within_paper: bool = False,
	allow_march_fallback: bool = False,
	auto_orient: bool = False,
	repair_start_pockets: bool = False,
) -> dict:
	"""Snap, check and complete the surface of an Offset fit.

	stages : optional dict filled, for viewers, with the arrays each real step produced and the wall-clock time at which
			 each step finished (see _mark). The steps are whole passes over the surface; the order in which vertices are
			 visited inside a pass is not recorded. Passing it does not change any result.

	start_xyz, fit_xyz   : (h, w, 3) grids in voxel xyz of the CT level of `vol`; same shape.
	vol, org             : CT crop indexed (z, y, x) and the xyz position of its first voxel.
	offset_sign          : sign of the offset that produced fit_xyz from start_xyz (+1 or -1).
	smooth_within_paper  : opt-in (default False); smooth normal displacements within the CT papyrus ridge to reduce jumps.
	allow_march_fallback : opt-in (default False, experimental); when verdict is 0 or 2, try a fitted-ridge placement
	                       or a CT march. The report names the branch in delivery_basis and, for a march, identifies
	                       the source of its heights. Both modes require final mesh coverage.
	auto_orient          : opt-in (default False); flip offset_sign if fit moved strongly to the opposite side of start.
	repair_start_pockets : opt-in (default False); try to repair local depressions on locally accepted surfaces.
	Fallback requires median movement along the start normal >= min_forward_vox. A refused fallback is reported
	in fallback_refused. A locally accepted candidate is never modified by allow_march_fallback.

	Returns a dict: xyz (dense snapped grid), state (0 / 1 / 2 / 3 / 4), domain (vertices whose start and arrival profiles
	lie in the crop), verdict (1 local gap-vote pass, 0 or 2 according to the rival vote classes or a coverage refusal,
	-1 undecided), accepted, recovered, grid_step, median_fit_normal_move_vox, auto_oriented, fallback_marched.
	When verdict is not 1 and allow_march_fallback is False, nothing is delivered: state is all zeros.
	"""
	p = params
	start_xyz, fit_xyz, vol, org = _check_inputs(start_xyz, fit_xyz, vol, org, offset_sign)
	step = grid_step(start_xyz)
	P0 = dense_grid(start_xyz, step, p["dense_step_vox"])
	P1 = dense_grid(fit_xyz, step, p["dense_step_vox"])
	_mark(stages, "grids_densified", start_dense=P0, fit_dense=P1, grid_step=step)
	p['_grids'] = (P0, P1)
	s0 = snap_to_paper(P0, vol, org, p)
	_mark(stages, "start_snapped", start_snapped=s0.snapped, start_state=s0.state)
	s1 = snap_to_paper(P1, vol, org, p)
	_mark(stages, "fit_snapped", fit_snapped=s1.snapped, fit_state_after_snap=s1.state, fit_shift_after_snap=s1.shift, fit_normals=s1.normals, fit_inside=s1.inside)
	thr = 0.5 * (s0.threshold + s1.threshold)
	U0 = step_normal(P0, offset_sign)
	move = np.einsum("ijk,ijk->ij", P1 - P0, U0)
	if "_roi_bounds_xyz" in p and (s0.inside & s1.inside).any():
		move = move[s0.inside & s1.inside]
	raw_move = float(np.median(move))
	auto_oriented = False
	if auto_orient and raw_move <= -2.0 * p["min_forward_vox"]:
		U0 = -U0
		raw_move = -raw_move
		auto_oriented = True
	p['_start_normal'] = U0
	mask0 = s0.inside & (s0.state > 0)
	mask1 = s1.inside & (s1.state > 0)
	events, b1, b2 = march_rays(s0.snapped[mask0], U0[mask0], vol, org, thr, p)
	b1_map, d1_smooth, d1_raw = consensus_target(events, b1, b2, mask0, p)
	_mark(stages, "rays_marched", rays=int(mask0.sum()), paper_threshold=thr)

	h_map, q1_proj = project_on_rays(s0.snapped, U0, mask0, s1.snapped, mask1, p["proj_radius_vox"])
	valid = mask0 & np.isfinite(h_map)
	domain = s0.inside & s1.inside
	p["_input_domain"] = domain.copy()
	valid &= domain
	if "_roi_bounds_xyz" in p:
		lo, hi = p["_roi_bounds_xyz"]
		valid &= ((q1_proj >= lo) & (q1_proj < hi)).all(-1)
	raw_c0_frac = 0.0
	h_c0_med = 999.0
	h_c1_med = 0.0
	c_air_raw = np.zeros(0, dtype=int)
	initial_placed = int((domain & (s1.state > 0)).sum())
	initial_eligible = int(domain.sum())
	initial_coverage_reason = None
	if valid.sum() >= p["min_valid_rays"]:
		crossed = np.zeros(valid.sum(), dtype=int)
		crossed_raw = np.zeros(valid.sum(), dtype=int)
		h_vals = h_map[valid]
		fwd = h_vals >= p["min_forward_vox"]
		if fwd.any():
			c_air_raw = count_air(s0.snapped[valid][fwd], q1_proj[valid][fwd], vol, org, thr, p)
			crossed_raw[fwd] = np.minimum(c_air_raw, 2)
			c_air = np.minimum(c_air_raw, 2)
			c_air = np.where((c_air == 1) & (h_vals[fwd] - d1_smooth[valid][fwd] > p["double_step_excess_vox"]), 2, c_air)
			crossed[fwd] = c_air
		raw_c0_frac = float((crossed_raw == 0).sum()) / max(1, valid.sum())
		if (crossed_raw == 0).any() and (crossed_raw >= 1).any():
			h_c0_med = float(np.median(h_vals[crossed_raw == 0]))
			h_c1_med = float(np.median(h_vals[crossed_raw >= 1]))
		counts = np.bincount(crossed, minlength=3)
		# accepted when "one air gap" leads both rivals by more than accept_margin_share of the rays: a lead of a few rays
		# is a tie the check cannot break (with accept_margin_share = 0 this is the strict plurality of the first versions)
		if counts[1] - max(counts[0], counts[2]) > p["accept_margin_share"] * valid.sum():
			verdict = ACCEPTED
		elif counts[2] > counts[0]:
			verdict = 2
		else:
			verdict = 0
		# A sparse initial snap may need the explicitly requested fallback. This
		# preliminary check never replaces the final serialized-mesh gate.
		if verdict == ACCEPTED and initial_placed < p["min_delivered_fraction"] * max(1, initial_eligible):
			verdict = 2
			initial_coverage_reason = (f"initial coverage too low: {initial_placed}/{initial_eligible} eligible vertices, "
			                           f"minimum {p['min_delivered_fraction']:.1%}")
	else:
		verdict = -1
		counts = np.zeros(3, dtype=int)

	# evidence the decision rests on; all of it is measured on the CT, the start and the fit of this very surface
	n_valid = int(valid.sum())
	decided = verdict != -1
	vote_reason = _gap_vote_reason(counts, n_valid, p)
	if verdict == 0 and counts[0] > counts[2] and counts[0] - counts[1] > p["accept_margin_share"] * n_valid and raw_move <= -p["min_forward_vox"]:
		vote_reason += f"; median fit movement {raw_move:+.1f} voxels is opposite the requested direction: check --offset or grid orientation"
	sampled_counts = np.bincount(np.minimum(c_air_raw, 2), minlength=3)
	w_first = np.array([w[0] if len(w) else np.nan for _, w in events], dtype=np.float32)
	packet_top = b1 - 0.5 * w_first                                # per start ray: where the paper of the start packet ends
	h_raw = np.einsum("ijk,ijk->ij", P1 - s0.snapped, U0)[mask0]   # raw fit above the snapped start, same grid index
	left_share = float((np.isfinite(packet_top) & (h_raw >= packet_top)).sum()) / max(1, int(mask0.sum()))
	past_mid_share = float((np.isfinite(b1) & (h_raw >= b1)).sum()) / max(1, int(mask0.sum()))   # nearer the next sheet than the start packet
	evidence = {
		"fit_move_vox": round(raw_move, 2),
		"gap_vote_counts": [int(v) for v in counts],  # classes after the direction and excess-height rules
		"gap_votes_cast": int(counts.sum()),
		"gap_vote_reason": vote_reason,
		"sampled_gap_counts": [int(v) for v in sampled_counts],  # counted dark runs on sampled forward rays
		"forward_gap_samples": len(c_air_raw),
		"nonforward_unsampled": n_valid - len(c_air_raw) if decided else None,
		"one_gap_reclassified_as_two": int(counts[2] - sampled_counts[2]) if decided else None,
		"initial_placed_vertices": initial_placed,
		"initial_eligible_vertices": initial_eligible,
		"initial_coverage_reason": initial_coverage_reason,
		"fit_sheet_refusal_reason": None,
		"one_gap_share": round(float(counts[1]) / n_valid, 4) if decided else None,
		"no_gap_share": round(float(counts[0]) / n_valid, 4) if decided else None,
		"double_share": round(float(counts[2]) / n_valid, 4) if decided else None,
		"acceptance_margin": round(float(counts[1] - max(counts[0], counts[2])) / n_valid, 4) if decided else None,
		"fit_left_start_packet_share": round(left_share, 4),
		"fit_past_mid_gap_share": round(past_mid_share, 4),
		"start_on_paper_share": round(float(mask0.mean()), 4),
		"fit_anchored_share": round(float((s1.state > 0).mean()), 4),
		"step_height_vox": None,
	}
	out = {
		"verdict": verdict,
		"accepted": verdict == ACCEPTED,
		"domain": domain,
		"grid_step": step,
		"grid_subdivision": grid_subdivision(step, p["dense_step_vox"]),
		"recovered": 0,
		"median_fit_normal_move_vox": round(raw_move, 2),
		"auto_oriented": auto_oriented,
		"fallback_marched": False,
		"fallback_refused": None,
		"delivery_basis": None,
		"refusal_reason": None,
		"evidence": evidence,
		"valid_rays": n_valid,
		"start_vertices_on_paper": int(mask0.sum()),
		"start_pockets_repaired": 0,
		"start_pockets_rolled_back": 0,
		"paper_threshold": float(thr),
		"winding_verified": False,
	}
	check_default_vote(out, s0.snapped, s1.snapped, U0, s1.normals,
		mask0, mask1, domain, h_map, vol, org, thr, p, project_on_rays)
	verdict = out["verdict"]
	_mark(stages, "surface_checked", verdict=verdict, domain=domain, valid_rays=n_valid)

	def refuse(reason):
		out.update(xyz=s1.snapped, state=np.zeros_like(s1.state), refusal_reason=reason)
		out.pop("fallback_height_from", None)
		if allow_march_fallback:
			out["fallback_refused"] = reason
		_mark(stages, "surface_refused")
		return out

	if verdict != ACCEPTED:
		if not allow_march_fallback:
			return refuse(out["refusal_reason"] or initial_coverage_reason or vote_reason)
		if not mask0.any():
			return refuse("no start vertex met the local CT ridge criteria")
		if verdict == -1:
			return refuse(out["refusal_reason"] or vote_reason)
		if raw_move < p["min_forward_vox"]:
			return refuse(f"fit did not move forward far enough along the start normal: median {raw_move:+.1f} voxels, "
			              f"minimum min_forward_vox = {p['min_forward_vox']:g} voxels")

		# fallback 1: keep the ridge the fit designates when the gap vote is inconclusive.
		# No counted gap does not establish that windings touch, or identify a winding.
		if raw_move < p["fit_sheet_min_step_vox"]:
			why_fit = (f"median fit movement {raw_move:.1f} voxels along the start normal is below "
			           f"fit_sheet_min_step_vox = {p['fit_sheet_min_step_vox']:g} voxels")
		elif left_share >= p["fit_sheet_max_left_share"]:
			why_fit = (f"the raw fit reaches or exceeds the estimated packet boundary on {left_share:.1%} of "
			           f"{int(mask0.sum())} start rays; fit_sheet_max_left_share requires less than {p['fit_sheet_max_left_share']:.1%}")
		elif evidence["double_share"] <= p["fit_sheet_max_double_share"]:
			# Exclude candidate ridges below the minimum projected height before snapping.
			start_map = np.zeros(mask0.shape, dtype=np.float32)
			q0_p, u0_p, _ = footpoints(s0.snapped, U0, mask0, start_map, P1)
			barrier = np.full(mask0.shape, p["fit_sheet_min_step_vox"], dtype=np.float32)
			sf = snap_to_paper(P1, vol, org, p, q0_foot=q0_p, u0_foot=u0_p, b1_foot=barrier)
			Qf, state_f, _, n_rec = recover(sf, sf.snapped, sf.state, sf.shift, p)
			q0_f, u0_f, b1_f = footpoints(s0.snapped, U0, mask0, b1_map, Qf)
			height = np.einsum("ijk,ijk->ij", Qf - q0_f, u0_f)
			placed = domain & sf.inside & (state_f > 0)
			need = p["min_delivered_fraction"] * max(1, int(domain.sum()))
			if placed.sum() < need:
				why_fit = (f"the snapped fit places {int(placed.sum())}/{initial_eligible} eligible vertices, "
				           f"below min_delivered_fraction = {p['min_delivered_fraction']:.1%}")
			else:
				step_h = float(np.median(height[placed]))
				evidence["step_height_vox"] = round(step_h, 2)
				if step_h < p["fit_sheet_min_step_vox"]:
					why_fit = (f"median snapped height {step_h:.1f} voxels is below "
					           f"fit_sheet_min_step_vox = {p['fit_sheet_min_step_vox']:g} voxels")
				else:
					local = _local_step(height, placed)
					floor = p["fit_sheet_stayed_fraction"] * np.maximum(np.nan_to_num(local, nan=step_h), step_h)
					state_f = np.where(height < floor, 0, state_f).astype(np.int8)      # vertices left on the start side
					if (domain & (state_f > 0)).sum() < need:
						why_fit = (f"the local height filter retains {int((domain & (state_f > 0)).sum())}/{initial_eligible} "
						           f"eligible vertices, below min_delivered_fraction = {p['min_delivered_fraction']:.1%}")
					else:
						if smooth_within_paper:
							_defer_smoothing(p, sf, domain, q0_f, u0_f, b1_f)
						kept = domain & (state_f > 0)
						evidence["fit_to_sheet_shift_vox"] = round(float(np.median(np.linalg.norm(Qf[kept] - P1[kept], axis=-1))), 2)
						p["_hole_domain"] = domain & sf.inside & np.isfinite(height) & (height >= floor)
						out.update(xyz=Qf, state=state_f, recovered=n_rec, fallback_marched=True, delivery_basis="fit_sheet")
						_mark(stages, "surface_fit_sheet_delivered", xyz_final=Qf, state_final=state_f)
						return out
		else:
			why_fit = (f"the two-or-more class has {int(counts[2])}/{n_valid} valid projected rays; its reported share "
			           f"{evidence['double_share']:.2%} exceeds fit_sheet_max_double_share = {p['fit_sheet_max_double_share']:.2%}")

		evidence["fit_sheet_refusal_reason"] = why_fit
		# fallback 2: CT march (V6-F), only for a fit that went past the middle of the first air gap: a fit floating in the
		# lower half of that gap is nearer the start packet than the next sheet, and says nothing a march could rely on
		if past_mid_share < p["march_min_past_mid_gap_share"]:
			return refuse(f"{why_fit}; the raw fit reaches or is past the middle of the first air gap detected on "
			              f"{past_mid_share:.1%} of {int(mask0.sum())} start rays, below march_min_past_mid_gap_share = "
			              f"{p['march_min_past_mid_gap_share']:.1%}")
		b1_map_v6f, d1_smooth_v6f, d1_raw_v6f, prom_map = consensus_target_v6f(events, b1, b2, mask0, p)
		d1_med = float(np.nanmedian(np.where(mask0, d1_smooth_v6f, np.nan))) if np.isfinite(d1_smooth_v6f[mask0]).any() else np.nan
		out["fallback_target_height_vox"] = round(d1_med, 2) if np.isfinite(d1_med) else None
		if not np.isfinite(d1_med):
			return refuse(f"{why_fit}; the CT gap consensus returned no finite candidate ridge height")
		if raw_move < p["fallback_min_fit_move_vox"]:
			return refuse(f"{why_fit}; no march either: the fit moved {raw_move:.1f} voxels along the start normal, less than "
			              f"fallback_min_fit_move_vox = {p['fallback_min_fit_move_vox']:g}")
		d0_smooth = ndimage.gaussian_filter(_inpaint_nearest(s0.shift, s0.state > 0), sigma=2.0)
		Q0_full = np.where((s0.state > 0)[..., None], s0.snapped, P0 + d0_smooth[..., None] * s0.normals)
		d1_filled = np.where(np.isfinite(d1_raw_v6f), d1_raw_v6f, d1_smooth_v6f)
		s0_u0 = np.einsum("ijk,ijk->ij", s0.snapped - P0, U0)
		s0_drifted = (float(np.nanpercentile(s0_u0[mask0], 85)) >= 18.0) and (float(np.nanmedian(s0_u0[mask0])) >= 8.0) and (raw_move >= 20.0)
		blister_rescued = False
		if verdict == 2 and valid.sum() >= p["min_valid_rays"] and prom_map.sum() >= 0.25 * mask0.sum() and len(c_air_raw):
			prom_fwd = prom_map[valid][fwd]
			d1_fwd = d1_smooth_v6f[valid][fwd]
			b1_fwd = b1_map_v6f[valid][fwd]
			c_adj = np.where(prom_fwd & (c_air_raw >= 2) & (h_vals[fwd] >= b1_fwd) & (h_vals[fwd] <= d1_fwd + p["double_step_excess_vox"]), c_air_raw - 1, c_air_raw)
			c_adj = np.minimum(c_adj, 2)
			c_adj = np.where((c_adj == 1) & (h_vals[fwd] - d1_fwd > p["double_step_excess_vox"]), 2, c_adj)
			cr_adj = np.zeros(valid.sum(), dtype=int)
			cr_adj[fwd] = c_adj
			cnt_adj = np.bincount(cr_adj, minlength=3)
			if cnt_adj[1] > cnt_adj[0] and cnt_adj[1] > cnt_adj[2]:
				blister_rescued = True
		out["fallback_refused"] = None
		if s0_drifted or blister_rescued:
			Q0_ref = P0 if s0_drifted else Q0_full
			out["fallback_height_from"] = "fit"   # heights projected from the snapped fit (drifted start or blister)
			h_p0, _ = project_on_rays(Q0_ref, U0, s0.inside, s1.snapped, mask1, 24.0)
			valid_h = np.isfinite(h_p0) & (h_p0 >= 15.0)
			if valid_h.any():
				h_smooth = ndimage.gaussian_filter(_inpaint_nearest(h_p0, valid_h), sigma=3.0)
				b1_h = np.clip(0.55 * h_smooth, 12.0, 85.0)
				Pc = Q0_ref + h_smooth[..., None] * U0
				sm = snap_to_paper(Pc, vol, org, p, q0_foot=Q0_ref, u0_foot=U0, b1_foot=b1_h, d1_foot=h_smooth)
				dom_m = s0.inside & sm.inside
				state_m = np.where(dom_m & (sm.state > 0), np.int8(4), np.int8(0))
				if smooth_within_paper:
					_defer_smoothing(p, sm, dom_m, Q0_ref, U0, b1_h)
				Q_m = sm.snapped
				return _march_out(out, Q_m, state_m, dom_m, s1, p, stages)
		out["fallback_height_from"] = "ct_consensus"   # heights from the CT barrier consensus, not from the fit
		Pc = Q0_full + d1_filled[..., None] * U0
		sm = snap_to_paper(Pc, vol, org, p, q0_foot=Q0_full, u0_foot=U0, b1_foot=b1_map_v6f, d1_foot=d1_filled)
		dom_m = s0.inside & sm.inside
		state_m = np.where(dom_m & (sm.state > 0), np.int8(4), np.int8(0))
		if smooth_within_paper:
			_defer_smoothing(p, sm, dom_m, Q0_full, U0, b1_map_v6f)
		Q_m = sm.snapped
		return _march_out(out, Q_m, state_m, dom_m, s1, p, stages)

	# accepted: one air gap crossed
	if repair_start_pockets and mask0.any():
		b1_map_v6f, d1_smooth_v6f, d1_raw_v6f, prom_map = consensus_target_v6f(events, b1, b2, mask0, p)
	else:
		b1_map_v6f, d1_smooth_v6f, d1_raw_v6f = b1_map, d1_smooth, d1_raw
		prom_map = np.zeros(mask0.shape, dtype=bool)
	Q, state, _, n_rec = recover(s1, s1.snapped, s1.state, s1.shift, p)
	_mark(stages, "vertices_recovered", xyz_after_recover=Q, state_after_recover=state, recovered=n_rec)
	q0_f, u0_f, b1_f = footpoints(s0.snapped, U0, mask0, b1_map_v6f, Q)
	height = np.einsum("ijk,ijk->ij", Q - q0_f, u0_f)
	Q_before_repair, state_before_repair, height_before_repair = Q.copy(), state.copy(), height.copy()
	if repair_start_pockets and mask0.any():
		has_start_pocket = (prom_map.sum() >= 0.14 * max(1, mask0.sum())) or (raw_c0_frac >= 0.25 and h_c0_med <= 27.5 and (h_c1_med - h_c0_med) <= 45.0)
		if has_start_pocket and raw_c0_frac >= 0.14:
			d1_filled = np.where(np.isfinite(d1_raw_v6f), d1_raw_v6f, d1_smooth_v6f)
			_, _, d1_f = footpoints(s0.snapped, U0, mask0, d1_filled, Q)
			_, _, prom_f = footpoints(s0.snapped, U0, mask0, prom_map.astype(np.float32), Q)
			act_low = domain & (state > 0) & np.isfinite(b1_f) & (height < b1_f - 2.0)
			if act_low.any():
				c_low = count_air(q0_f[act_low], Q[act_low], vol, org, thr, p)
				req_air = np.where(prom_f[act_low] > 0.5, 2, 1)
				really_trapped = (c_low < req_air) | (height[act_low] < np.minimum(14.0, b1_f[act_low] - 6.0))
				trapped = np.zeros(domain.shape, dtype=bool)
				for (i, j), is_t in zip(np.argwhere(act_low), really_trapped):
					if is_t:
						trapped[i, j] = True
				if trapped.sum() >= 0.04 * max(1, domain.sum()):
					trapped |= (domain & (state == 0) & np.isfinite(b1_f))
				if trapped.any():
					for i, j in zip(*np.nonzero(trapped)):
						rg = s1.ridges[i][j]
						if len(rg):
							pts_r = s1.points[i, j][None, :] + rg[:, None] * s1.normals[i, j][None, :]
							h_r = (pts_r - q0_f[i, j]) @ u0_f[i, j]
							ok_r = (h_r >= b1_f[i, j]) & (np.abs(h_r - d1_f[i, j]) <= 22.0)
							if ok_r.any():
								cand_rg = rg[ok_r]
								cand_hr = h_r[ok_r]
								best = np.abs(cand_hr - d1_f[i, j]).argmin()
								Q[i, j] = s1.points[i, j] + float(cand_rg[best]) * s1.normals[i, j]
								state[i, j] = 3
								height[i, j] = float(cand_hr[best])
								trapped[i, j] = False
					still_trapped = trapped & (height < b1_f - 2.0)
					if still_trapped.sum() >= 0.02 * max(1, domain.sum()):
						Pc_acc = q0_f + d1_f[..., None] * u0_f
						sm_acc = snap_to_paper(Pc_acc, vol, org, p, q0_foot=q0_f, u0_foot=u0_f, b1_foot=b1_f, d1_foot=d1_f)
						rep = still_trapped & sm_acc.inside & (sm_acc.state > 0)
						Q = np.where(rep[..., None], sm_acc.snapped, Q)
						state = np.where(rep, np.int8(4), state)
		# transaction: only depressions below the level of the one-gap vertices may be repaired, and only back to that level
		if ((state != state_before_repair) | (Q != Q_before_repair).any(-1)).any():
			placed_b = domain & (state_before_repair > 0)
			one_gap = np.zeros(domain.shape, dtype=bool)
			one_gap[placed_b] = count_air(q0_f[placed_b], Q_before_repair[placed_b], vol, org, thr, p) == 1
			level = _local_step(height_before_repair, one_gap)
			if one_gap.any():
				level = np.where(np.isfinite(level), level, float(np.median(height_before_repair[one_gap])))
			height_after = np.einsum("ijk,ijk->ij", Q - q0_f, u0_f)
			Q, state, kept, rolled = commit_repairs(Q_before_repair, state_before_repair, height_before_repair, Q, state, height_after, level, p)
			out["start_pockets_repaired"], out["start_pockets_rolled_back"] = kept, rolled
		height = np.einsum("ijk,ijk->ij", Q - q0_f, u0_f)
	stayed = np.isfinite(b1_f) & (height < np.minimum(10.0, b1_f - 6.0))     # vertices left on the start winding
	p["_hole_domain"] = domain & ~stayed
	if stayed.any():
		state = np.where(stayed, 0, state)
	if smooth_within_paper:
		_defer_smoothing(p, s1, domain, q0_f, u0_f, b1_f)
	placed = domain & (state > 0)
	if placed.any():
		evidence["step_height_vox"] = round(float(np.median(height[placed])), 2)
	out.update(xyz=Q, state=state, recovered=n_rec, delivery_basis="air_gap")
	_mark(stages, "surface_delivered", stayed=stayed, xyz_final=Q, state_final=state)
	return out


def snap_offset_surface(start_xyz, fit_xyz, vol, org, offset_sign, params=PARAMS, stages=None, *,
						smooth_within_paper=False, allow_march_fallback=False,
						auto_orient=False, repair_start_pockets=False, roi_bounds_xyz=None,
						winding_field=None, periodic_field=None, periodic_mode="phase_crete",
						use_native_continuation=True):
	"""Propose a CT-supported placement, then validate the final exported mesh.

	`accepted` means the local gap-vote and final coverage checks passed. Gap
	counts do not establish winding identity; `winding_verified` remains False.
	ROI bounds are exact half-open XYZ bounds, independent of I/O block padding.
	"""
	p = dict(params)
	p.pop("_hole_domain", None)
	if roi_bounds_xyz is not None:
		bounds = np.asarray(roi_bounds_xyz, float)
		if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or not (bounds[1] > bounds[0]).all():
			raise ValueError("ROI requires finite increasing XYZ bounds")
		p["_roi_bounds_xyz"] = bounds
	out = _snap_offset_surface_impl(start_xyz, fit_xyz, vol, org, offset_sign, params=p, stages=stages,
		smooth_within_paper=smooth_within_paper, allow_march_fallback=allow_march_fallback,
		auto_orient=auto_orient, repair_start_pockets=repair_start_pockets)
	# Validate exactly the coordinates that tifxyz will serialize, including
	# float32 rounding near an ROI boundary. The denominator is fixed before
	# recovery, fallback, final filtering or smoothing, never the surviving mesh.
	Q = np.asarray(out["xyz"], dtype=np.float32).astype(np.float64)
	domain = p["_input_domain"]
	state = np.asarray(out["state"]).copy()
	usable = out['accepted'] or out.get('fallback_marched', False)
	roi = p.get('_roi_bounds_xyz')
	tentative = bool(allow_march_fallback and (out.get('median_fit_normal_move_vox') or 0) >= p['min_forward_vox'])
	if not usable and tentative and winding_field is not None:
		out['evidence']['pre_field_refusal_reason'] = out['refusal_reason']
		state[:] = 0
	# The raw dense placement is the internal geometric reference. Snapshot it
	# before field corrections, native-material reseating and deferred smoothing.
	fallback_xyz, fallback_state = Q.copy(), state.copy()
	# No hole recovery on a globally refused raw branch, including a later
	# whole-window field rescue. The domain excludes the raw identity vetoes.
	holes = p.get("_hole_domain") if usable and winding_field is not None else None
	hole_veto = np.zeros_like(domain, dtype=bool) if holes is not None else None
	# Regional moves require an accepted starting placement and the full, opt-in flow.
	region_sink = {} if usable and allow_march_fallback and winding_field is not None else None
	if "_grids" in p:
		start, fit = p["_grids"]
	else:
		# Wrappers providing their own placement can supply already-dense grids.
		start, fit = np.asarray(start_xyz), np.asarray(fit_xyz)
	if winding_field is not None and (usable or tentative):
		sign = -offset_sign if out.get('auto_oriented', False) else offset_sign
		start_normal = p["_start_normal"] if "_start_normal" in p else step_normal(start, sign)
		Q, state, evidence = oriented_winding_flow.place(start, fit, start_normal,
			step_normal(fit, sign), Q, state, domain, vol, org, out['paper_threshold'], roi, winding_field=winding_field, segment_minimum=segment_min_ct, hole_veto=hole_veto,
			**({"region_sink": region_sink} if region_sink is not None else {}))
		out['evidence']['local_continuity'] = evidence
		if not usable and tentative and int((state > 0).sum()) >= max(p['min_valid_rays'], np.ceil(p['min_delivered_fraction']*domain.sum())):
			usable = True
			out.update(fallback_marched=True, delivery_basis='ct_field_roundtrip',
				fallback_height_from='oriented_density_and_ct', fallback_refused=None, refusal_reason=None)
		elif not usable:
			state[:] = 0

	if usable and np.any(state > 0):
		state[~domain] = 0
		material_input = (state > 0) if holes is not None else None
		Q, state, material = ct_material_guard.secure_material(Q, state, vol, org, out['paper_threshold'], roi=roi, segment_minimum=segment_min_ct)
		if holes is not None:
			holes = holes & domain & ~hole_veto & ~(material_input & (state == 0))
		if "_regularizer" in p and np.any(state > 0):
			snap, smooth_domain, foot, normal, barrier = p.pop("_regularizer")
			_mark(stages, "before_smooth", xyz_unsmoothed=Q.copy(), state_unsmoothed=state.copy(), domain_unsmoothed=smooth_domain.copy())
			Q = regularize_within_paper(snap, Q, state, domain & smooth_domain, vol, org, out["paper_threshold"], foot, normal, barrier, p)
		out['evidence']['native_material'] = material
		if np.any(state > 0):
			Q, state, geometry = guard_export_geometry(Q, state, start, fit, vol, org,
				out["paper_threshold"], material["paper_threshold_uint8"], roi=roi,
				fallback_xyz=fallback_xyz, fallback_state=fallback_state,
				preserve_existing=True, absolute_overlay=winding_field is not None, hole_domain=holes,
				measured_band_reach=p["reach_vox"] if holes is not None else None,
				**({"region": region_sink} if region_sink is not None else {}))
			geometry["reference_stage"] = "float32_branch_placement_before_field_material_and_deferred_smoothing"
			out["evidence"]["mesh_integrity"] = geometry
	valid = domain & (state > 0) & np.isfinite(Q).all(-1)
	pts = Q - org
	valid &= ((pts >= 0) & (pts <= np.array(vol.shape[::-1]) - 1)).all(-1)
	if "_roi_bounds_xyz" in p:
		lo, hi = p["_roi_bounds_xyz"]
		valid &= ((Q >= lo) & (Q < hi)).all(-1)
	values = np.empty(0, float)
	if valid.any():
		i, j = np.nonzero(valid)
		points = pts[valid]
		values = ndimage.map_coordinates(vol, [points[:, 2], points[:, 1], points[:, 0]], order=1, mode="nearest", output=np.float64)
		valid[i[values <= out["paper_threshold"]], j[values <= out["paper_threshold"]]] = False
	state[~valid] = 0
	n = int(domain.sum()); delivered = int((state > 0).sum())
	fraction = delivered / n if n else 0.0
	out["evidence"].update(final_eligible_vertices=n, final_candidate_vertices=delivered,
		vertices_removed_by_final_validity_filter=int(((np.asarray(out["state"]) > 0) & ~valid).sum()),
		final_candidate_fraction=fraction, minimum_delivered_fraction=p["min_delivered_fraction"],
		paper_threshold=out["paper_threshold"], winding_identity="unverified",
		intensity_recipe="native CT at exported float32 XYZ; float and quantized material checks (details in native_material)")
	if (out["accepted"] or out.get("fallback_marched")) and (not n or fraction < p["min_delivered_fraction"]):
		reason = f"final coverage too low: {delivered}/{n} eligible vertices ({fraction:.2%}), minimum {p['min_delivered_fraction']:.2%}"
		state[:] = 0
		out.update(accepted=False, verdict=2, fallback_marched=False, delivery_basis=None, refusal_reason=reason)
		if allow_march_fallback:
			out["fallback_refused"] = reason
	out.update(xyz=Q, state=state, domain=domain, winding_verified=False, recovered=int((state == 3).sum()))
	_mark(stages, "delivery_contract_checked", xyz_final=Q, state_final=state, domain_final=domain,
		accepted=out["accepted"], winding_verified=False)
	if periodic_field is not None and winding_field is not None and (out["accepted"] or out.get("fallback_marched")):
		out = periodic_winding_continuation.apply_regional_and_periodic_continuation(
			out, start, fit, vol, org, offset_sign, p, step_normal,
			winding_field=winding_field, periodic_field=periodic_field,
			periodic_mode=periodic_mode, roi_bounds_xyz=roi,
			stages=stages, mark_fn=_mark, use_native=use_native_continuation,
		)
	return out
