"""Can any gap table fit the fiber pins? Measured on the pins alone.

A gap table gives each sheet k a radius R_k(theta, z), constrained only by
(i) ordering along a ray, R_{k+1} >= R_k + min_gap, (ii) one value per
(sheet, theta, z) at its resolution, and (iii) R_0 fixed and seam
continuity. This module measures how the pins themselves (their intermediate
radii, after the flow and before the gap expander, with the V loss offset
applied: pin_gap_table.collect_points' ``r_pin``) violate (i) and (ii),
independently of the current table and of any fill or smoothing.

Column cells. Sheets are grouped in bands of BAND sheets (1-10, 11-20, ...);
a band's columns are angular bins of ``cell`` voxels of arc at the band's
middle radius ((10 b + 6) dr) times z bins of ``cell`` voxels, so the arc of
a cell is within about +-50% of ``cell`` on the inner bands and +-10% outward.
A column is one chain of up to BAND sheets; ordering between the last sheet
of a band and the first of the next is checked separately (band_edge) and
not enforced by the oracle.

Per sheet-cell: pin count, mean radius, mean |r - mean| (scatter) and the
radius spread (max - min; a fold when above half a turn). Per column the
min-gap isotonic regression of the cell means (weighted by count) is the
best ordered set of radii any table could give that column (an oracle: per
column, no smoothness). The minimum number of pins to drop so that every
column is ordered is the weight of cells off the heaviest ordered chain
(cell granularity: a cell is kept or dropped whole).

Far-pin coherence (block_consensus, column_interpolation): for each pin, the
median residual of other fibers' pins on the same sheet nearby, and the
residual interpolated from the nearest pinned inner and outer sheets in the
same ray column; local_consensus combines them for pin_gap_table's
--reject-mode local.

Command line: ``python pin_feasibility.py`` with pin_gap_table's loading
options writes feasibility_report.json (see main).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from gap_pinning import as_float64, work_device, z_row

BAND = 10


def _work(*tensors):
    """The tensors on their work device (the CPU for MPS, which has no
    float64): every analysis below runs there."""
    out = tuple(t.to(work_device(t.device)) if isinstance(t, torch.Tensor) else t for t in tensors)
    return out if len(out) > 1 else out[0]


def _work_pins(pins):
    return {k: _work(v) if isinstance(v, torch.Tensor) else v for k, v in pins.items()}


# --- columns and cells ---------------------------------------------------------

def band_columns(sheet, theta, z, cell, dr, min_z):
    """(column key int64, chain position) per pin: band of BAND sheets,
    angular bin of ``cell`` voxels at the band's middle radius, z bin."""
    sheet = sheet.long()
    band = (sheet - 1).clamp(min=0) // BAND
    radius = (band.double() * BAND + 6.0) * float(dr)
    bins = (2 * math.pi * radius / cell).round().clamp(min=1).long()
    tcell = torch.minimum((theta.double() / (2 * math.pi) * bins).floor().long(), bins - 1)
    zcell = ((z.double() - float(min_z)) / cell).floor().long()
    key = (band * 1_000_000 + tcell) * 100_000 + zcell
    return key, (sheet - 1).clamp(min=0) % BAND, band, tcell, zcell, bins


def sheet_cells(key, position, radius, fiber, weight_masks):
    """Group pins by (column, position). Returns per-cell tensors (column
    index into ``columns``, position, count, mean, scatter, spread, fibers at
    the min and max radius, extra per-mask counts) and the pin -> cell index."""
    cell_key = key * BAND + position
    cells, inverse, count = torch.unique(cell_key, return_inverse=True, return_counts=True)
    r = radius.double()
    total = torch.zeros(len(cells), dtype=torch.float64, device=r.device).index_add_(0, inverse, r)
    mean = total / count
    scatter = torch.zeros_like(mean).index_add_(0, inverse, (r - mean[inverse]).abs()) / count
    # Sort by (cell, radius) to take the min and max pin per cell.
    by_radius = torch.argsort(r)
    by_cell = by_radius[torch.argsort(inverse[by_radius], stable=True)]
    start = torch.cumsum(count, 0) - count
    low = by_cell[start]
    high = by_cell[start + count - 1]
    columns, column_index = torch.unique(cells // BAND, return_inverse=True)
    extra = {name: torch.zeros(len(cells), dtype=torch.float64, device=r.device).index_add_(
        0, inverse, m.double()) for name, m in weight_masks.items()}
    return {'column_keys': columns, 'column': column_index, 'position': cells % BAND,
            'count': count.double(), 'mean': mean, 'scatter': scatter,
            'spread': r[high] - r[low], 'same_fiber_spread': fiber[high] == fiber[low],
            'extra': extra}, inverse


def dense(cells, values, fill=0.0):
    """[columns, BAND] array of a per-cell value."""
    out = torch.full((len(cells['column_keys']), BAND), fill, dtype=values.dtype,
                     device=values.device)
    out[cells['column'], cells['position']] = values
    return out


# --- ordering ------------------------------------------------------------------

def isotonic_min_gap(y, w, min_gap, chunk=100_000):
    """Per row of y [C, L] (weights w, 0 where absent), the weighted least
    squares x with x_{i'} >= x_i + (i' - i) min_gap: isotonic regression of
    y - i min_gap, by the minimax formula x_i = max_{j<=i} min_{k>=i} Av(j, k)."""
    L = y.shape[1]
    steps = torch.arange(L, dtype=y.dtype, device=y.device) * min_gap
    z = y - steps
    out = torch.empty_like(y)
    j_idx = torch.arange(L, device=y.device)
    upper = j_idx[:, None] <= j_idx[None, :]  # j <= k
    for begin in range(0, y.shape[0], chunk):
        zz, ww = z[begin:begin + chunk], w[begin:begin + chunk]
        sw = torch.cumsum(ww, 1)
        swy = torch.cumsum(ww * zz, 1)
        pad = lambda t: torch.cat([torch.zeros_like(t[:, :1]), t], 1)  # noqa: E731
        sw, swy = pad(sw), pad(swy)
        W = sw[:, None, 1:] - sw[:, :-1, None]        # [c, j, k] weight of j..k
        S = swy[:, None, 1:] - swy[:, :-1, None]
        A = torch.where((W > 0) & upper, S / W.clamp(min=1e-300),
                        torch.full_like(W, math.inf))
        # min over k >= i: suffix minimum along k
        suffix = torch.flip(torch.cummin(torch.flip(A, [2]), 2).values, [2])  # [c, j, i]
        suffix = torch.where(upper, suffix, torch.full_like(suffix, -math.inf))
        x = torch.cummax(suffix, 1).values                                     # max over j <= i
        out[begin:begin + chunk] = torch.diagonal(x, dim1=1, dim2=2)
    return out + steps


def heaviest_ordered_chain(y, w, min_gap):
    """Per row, the largest total weight of present entries that are ordered
    with the min gap (y_i' - y_i >= (i' - i) min_gap for kept i < i')."""
    L = y.shape[1]
    z = y - torch.arange(L, dtype=y.dtype, device=y.device) * min_gap
    present = w > 0
    best = torch.zeros_like(w)
    for i in range(L):
        prior = torch.zeros_like(w[:, 0])
        for j in range(i):
            ok = present[:, j] & (z[:, j] <= z[:, i])
            prior = torch.where(ok, torch.maximum(prior, best[:, j]), prior)
        best[:, i] = torch.where(present[:, i], w[:, i] + prior, torch.zeros_like(prior))
    return best.max(1).values


def adjacent_violations(z_like, present):
    """Consecutive present entries (j < i, nothing present between) per row:
    returns (row, j, i, z_j - z_i) for every pair; a positive last value is a
    violation of the (already min-gap shifted) ordering."""
    L = present.shape[1]
    rows, js, is_, size = [], [], [], []
    last = torch.full((present.shape[0],), -1, dtype=torch.long, device=present.device)
    for i in range(L):
        has = present[:, i] & (last >= 0)
        r = torch.nonzero(has).squeeze(-1)
        rows.append(r)
        js.append(last[r])
        is_.append(torch.full_like(r, i))
        size.append(z_like[r, last[r]] - z_like[r, i])
        last = torch.where(present[:, i], torch.full_like(last, i), last)
    return torch.cat(rows), torch.cat(js), torch.cat(is_), torch.cat(size)


def distribution(values, dr):
    v = values.double()
    if not v.numel():
        return {'count': 0}
    q = torch.quantile(v[torch.randperm(v.numel(), generator=torch.Generator().manual_seed(0))[:1_000_000].to(v.device)]
                       if v.numel() > 1_000_000 else v, torch.tensor([0.5, 0.9, 0.99], dtype=v.dtype, device=v.device))
    return {'count': int(v.numel()), 'mean_voxels': float(v.mean()), 'median_voxels': float(q[0]),
            'p90_voxels': float(q[1]), 'p99_voxels': float(q[2]), 'max_voxels': float(v.max()),
            'over_0.1_turn': int((v > 0.1 * dr).sum()), 'over_0.25_turn': int((v > 0.25 * dr).sum()),
            'over_0.5_turn': int((v > 0.5 * dr).sum()), 'over_1_turn': int((v > dr).sum())}


def detrended(pins, cell, dr, min_z, radius_at):
    """Pin radii moved to their cell centre along the fitted table's local
    shape: r - R_k(pin) + R_k(centre), so the slope of a sheet within a cell
    (in theta or z) is not counted as scatter, folds or ordering; nothing
    else of the fitted table enters. Without ``radius_at`` the raw radii."""
    if radius_at is None:
        return pins['r'].double()
    _, _, band, tcell, zcell, bins = band_columns(pins['sheet'], pins['theta'], pins['z'],
                                                  cell, dr, min_z)
    theta_c = ((tcell.double() + 0.5) / bins.double() * 2 * math.pi).to(pins['theta'].dtype)
    z_c = (min_z + (zcell.double() + 0.5) * cell).to(pins['z'].dtype)
    return (pins['r'].double() - pins['R'].double()
            + as_float64(radius_at(theta_c, z_c, pins['sheet'])).to(pins['r'].device))


def feasibility(pins, cell, dr, min_gap, min_z, core_sheets=(6, 70), holdout=None,
                radius_at=None):
    """The ordering / single-value / fold measures and the oracle for one pin
    set. ``pins``: dict of tensors sheet, theta, z, r (r_pin), fiber,
    vertical (bool), far (bool: beyond half a turn of the current fit),
    gap_up / gap_down (the fitted table's R_{k+1} - R_k and R_k - R_{k-1} at
    the pin, for turns where the oracle has no neighbour). ``holdout``: an
    optional second pin dict evaluated against the oracle built from ``pins``.
    With ``radius_at(theta, z, sheet)`` (the fitted table's R_k) and pins['R']
    (R_k at each pin) the radii are first moved to the cell centres
    (detrended). Returns (report, per-pin oracle residual in turns)."""
    pins = _work_pins(pins)
    if holdout is not None:
        holdout = _work_pins(holdout)
    key, position, *_ = band_columns(pins['sheet'], pins['theta'], pins['z'], cell, dr, min_z)
    masks = {'V': pins['vertical'], 'far': pins['far']}
    radius = detrended(pins, cell, dr, min_z, radius_at)
    cells, inverse = sheet_cells(key, position, radius, pins['fiber'], masks)
    w = dense(cells, cells['count'])
    y = dense(cells, cells['mean'])
    x = isotonic_min_gap(y, w, min_gap)
    present = w > 0
    moved = (x - y).abs()
    moved_cell = moved[cells['column'], cells['position']]
    pin_moved = moved_cell[inverse]
    columns_violating = int(((moved > 1e-6) & present).any(1).sum())
    chain = heaviest_ordered_chain(y, w, min_gap)
    total = float(w.sum())
    steps = torch.arange(BAND, dtype=y.dtype, device=y.device) * min_gap
    rows, js, is_, size = adjacent_violations(y - steps, present)
    bad = size > 0
    column_band = (cells['column_keys'] // 100_000 // 1_000_000)
    lo, hi = core_sheets
    sheet_j = column_band[rows] * BAND + js + 1
    sheet_i = column_band[rows] * BAND + is_ + 1

    def cell_attr(name):
        return dense(cells, cells['extra'][name])

    v_count, far_count = cell_attr('V'), cell_attr('far')
    def majority_v(r, p):
        return v_count[r, p] * 2 > w[r, p]
    family_pair = torch.where(majority_v(rows, js), 1, 0) + torch.where(majority_v(rows, is_), 1, 0)
    involves_far = (far_count[rows, js] > 0) | (far_count[rows, is_] > 0)
    core_pair = (sheet_j >= lo) & (sheet_i <= hi)
    zband = (cells['column_keys'][rows] % 100_000) * cell // 1000

    def split(m):
        return distribution(size[bad & m], dr)

    report = {
        'cell_voxels': cell, 'pins': int(pins['r'].numel()), 'sheet_cells': int(len(cells['count'])),
        'columns': int(w.shape[0]), 'columns_with_violation': columns_violating,
        'pins_moved_by_oracle': {f'over_{t}_turn': int((pin_moved > t * dr).sum()) for t in (0.1, 0.25, 0.5)},
        'min_pins_dropped_for_order': {'pins': int(round(total - float(chain.sum()))),
                                       'fraction': (total - float(chain.sum())) / max(total, 1.0)},
        'adjacent_pairs': int(size.numel()), 'violating_pairs': int(bad.sum()),
        'violations': distribution(size[bad], dr),
        'violations_core': split(core_pair),
        'violations_by_far': {'near_near': split(~involves_far), 'involves_far': split(involves_far)},
        'violations_by_family': {name: split(family_pair == k) for k, name in ((0, 'H-H'), (1, 'H-V'), (2, 'V-V'))},
        'violations_by_sheet_band': {f'{10 * b + 1}-{10 * b + 10}': int((bad & (column_band[rows] == b)).sum())
                                     for b in torch.unique(column_band[rows]).tolist()},
        'violations_by_z_band_1000': {str(int(b) * 1000): int((bad & (zband == b)).sum())
                                      for b in torch.unique(zband).tolist()},
        'scatter_within_cell': distribution(cells['scatter'][cells['count'] >= 2], dr),
    }
    fold = cells['spread'] > 0.5 * dr
    report['folds'] = {'cells': int(fold.sum()),
                       'pins_in_fold_cells': int(cells['count'][fold].sum()),
                       'same_fiber_extremes': int((fold & cells['same_fiber_spread']).sum()),
                       'spread': distribution(cells['spread'][fold], dr)}
    report['band_edge'] = band_edge_violations(cells, y, w, min_gap, cell, dr)

    # Oracle residual in turns: per pin against its cell's oracle value, with
    # the oracle's own gap to the neighbouring sheet where it has one.
    oracle = x[cells['column'], cells['position']][inverse]
    residual = radius - oracle
    col, pos = cells['column'][inverse], cells['position'][inverse]
    up_ok = (pos < BAND - 1)
    up_ok = up_ok & present[col, (pos + 1).clamp(max=BAND - 1)]
    down_ok = (pos > 0) & present[col, (pos - 1).clamp(min=0)]
    gap_up = torch.where(up_ok, x[col, (pos + 1).clamp(max=BAND - 1)] - x[col, pos],
                         pins['gap_up'].double())
    gap_down = torch.where(down_ok, x[col, pos] - x[col, (pos - 1).clamp(min=0)],
                           pins['gap_down'].double())
    turns = torch.where(residual >= 0, residual / gap_up.clamp(min=1e-3),
                        residual / gap_down.clamp(min=1e-3))
    report['oracle_pin_residual_voxels'] = distribution(residual.abs(), dr)
    if holdout is not None:
        report['holdout'] = holdout_against_oracle(holdout, cells, x, present, cell, dr, min_z,
                                                   radius_at)
    return report, turns


def band_edge_violations(cells, y, w, min_gap, cell, dr):
    """Ordering between the last sheet of band b and the first of band b + 1
    (different column grids): each first-sheet cell is matched to the
    band-b cell holding its centre angle and z bin."""
    keys = cells['column_keys']
    band = keys // 100_000 // 1_000_000
    tcell = (keys // 100_000) % 1_000_000
    zcell = keys % 100_000
    has_first = w[:, 0] > 0
    has_last = w[:, BAND - 1] > 0
    if not bool(has_first.any()) or not bool(has_last.any()):
        return {'pairs': 0, 'violating': 0}
    radius = lambda b: (b.double() * BAND + 6.0) * dr  # noqa: E731
    bins = lambda b: (2 * math.pi * radius(b) / cell).round().clamp(min=1).long()  # noqa: E731
    first = torch.nonzero(has_first & (band > 0)).squeeze(-1)
    angle = (tcell[first].double() + 0.5) / bins(band[first])
    prev_band = band[first] - 1
    prev_t = torch.minimum((angle * bins(prev_band)).floor().long(), bins(prev_band) - 1)
    prev_key = (prev_band * 1_000_000 + prev_t) * 100_000 + zcell[first]
    pos = torch.searchsorted(keys, prev_key).clamp(max=len(keys) - 1)
    found = (keys[pos] == prev_key) & has_last[pos]
    size = (y[pos, BAND - 1] + min_gap) - y[first, 0]
    size = size[found]
    return {'pairs': int(found.sum()), 'violating': int((size > 0).sum()),
            'violations': distribution(size[size > 0], dr)}


def holdout_against_oracle(pins, cells, x, present, cell, dr, min_z, radius_at=None):
    """Held-out pins against the oracle of the training cells: coverage and
    the residual distribution where their sheet-cell has training pins."""
    key, position, *_ = band_columns(pins['sheet'], pins['theta'], pins['z'], cell, dr, min_z)
    col = torch.searchsorted(cells['column_keys'], key).clamp(max=len(cells['column_keys']) - 1)
    found = (cells['column_keys'][col] == key) & present[col, position]
    residual = detrended(pins, cell, dr, min_z, radius_at) - x[col, position]
    return {'pins': int(key.numel()), 'covered': int(found.sum()),
            'residual': distribution(residual[found].abs(), dr), 'found': found,
            'residual_voxels': residual}


# --- far-pin coherence -------------------------------------------------------

def sheet_blocks(sheet, theta, z, dr, min_z, block_voxels):
    """Block id per pin: same sheet, angular bins of ``block_voxels`` arc at
    the sheet's nominal radius (k + 0.5) dr, z bins of ``block_voxels``."""
    sheet = sheet.long()
    bins = (2 * math.pi * (sheet.double() + 0.5) * dr / block_voxels).round().clamp(min=1).long()
    tb = torch.minimum((theta.double() / (2 * math.pi) * bins).floor().long(), bins - 1)
    zb = ((z.double() - min_z) / block_voxels).floor().long()
    return (sheet * 1_000_000 + tb) * 100_000 + zb, sheet, tb, zb, bins


def block_consensus(block, fiber, delta):
    """Per pin: the median, over the OTHER fibers in its block, of each
    fiber's mean delta in that block (lower median), and how many other
    fibers there are; NaN without another fiber. (block, fiber) pairs are
    grouped by a two-key unique, so any id ranges work."""
    block, fiber, delta = _work(block, fiber, delta)
    pairs, pair_index = torch.unique(torch.stack([block.long(), fiber.long()]), dim=1,
                                     return_inverse=True)
    ones = torch.ones(delta.numel(), dtype=torch.float64, device=delta.device)
    counts = torch.zeros(pairs.shape[1], dtype=torch.float64, device=delta.device).index_add_(
        0, pair_index, ones)
    means = torch.zeros_like(counts).index_add_(0, pair_index, as_float64(delta)) / counts
    _, pair_block = torch.unique(pairs[0], return_inverse=True)
    # Sort the pairs by (block, mean).
    order = torch.argsort(means)
    order = order[torch.argsort(pair_block[order], stable=True)]
    position = torch.empty_like(order)
    position[order] = torch.arange(len(order), device=delta.device)
    _, per_block = torch.unique_consecutive(pair_block[order], return_counts=True)
    start_sorted = torch.repeat_interleave(torch.cumsum(per_block, 0) - per_block, per_block)
    size_sorted = torch.repeat_interleave(per_block, per_block)
    start = start_sorted[position]
    rank = position - start
    n_other = size_sorted[position] - 1
    middle = (n_other - 1).clamp(min=0) // 2
    pick = torch.where(rank <= middle, middle + 1, middle)
    value = means[order][(start + pick).clamp(max=len(order) - 1)]
    value = torch.where(n_other > 0, value, torch.full_like(value, math.nan))
    return value[pair_index], n_other[pair_index]


def column_interpolation(sheet, theta, z, delta, G, theta_nodes, rows_z, min_z, max_z,
                         theta_block=4, z_block=2):
    """Per pin: the mean delta of the nearest pinned inner and outer sheets
    in the same ray column (theta_block nodes of the table's theta grid by
    z_block lattice rows, common to all sheets), linearly interpolated in
    the sheet index; the inner one alone, or the outer one alone, when only
    one exists; NaN when neither. Also returns the inner sheet's value."""
    sheet, theta, z, delta = _work(sheet, theta, z, delta)
    t = torch.minimum((as_float64(theta) / (2 * math.pi) * theta_nodes).floor().long(),
                      torch.tensor(theta_nodes - 1, device=theta.device)) // theta_block
    zr = z_row(z, min_z, max_z, rows_z).round().long() // z_block
    column = t * 1_000_000 + zr
    columns, col_index = torch.unique(column, return_inverse=True)
    C = len(columns)
    sheet = sheet.long()
    total = torch.zeros(C * G, dtype=torch.float64, device=delta.device)
    count = torch.zeros_like(total)
    flat = col_index * G + sheet
    total.index_add_(0, flat, as_float64(delta))
    count.index_add_(0, flat, torch.ones(delta.numel(), dtype=torch.float64, device=delta.device))
    total, count = total.view(C, G), count.view(C, G)
    mean = total / count.clamp(min=1)
    present = count > 0
    idx = torch.arange(G, device=delta.device).expand(C, G)
    # nearest present strictly inner / outer sheet
    inner_idx = torch.where(present, idx, torch.full_like(idx, -1)).cummax(1).values
    inner_idx = torch.cat([torch.full_like(inner_idx[:, :1], -1), inner_idx[:, :-1]], 1)
    outer_src = torch.where(present, idx, torch.full_like(idx, G))
    outer_idx = torch.flip(torch.flip(outer_src, [1]).cummin(1).values, [1])
    outer_idx = torch.cat([outer_idx[:, 1:], torch.full_like(outer_idx[:, :1], G)], 1)
    ki = inner_idx[col_index, sheet]
    ko = outer_idx[col_index, sheet]
    vi = torch.where(ki >= 0, mean[col_index, ki.clamp(min=0)], torch.full_like(delta, math.nan, dtype=torch.float64))
    vo = torch.where(ko < G, mean[col_index, ko.clamp(max=G - 1)], torch.full_like(delta, math.nan, dtype=torch.float64))
    frac = (sheet - ki).double() / (ko - ki).clamp(min=1).double()
    both = (ki >= 0) & (ko < G)
    value = torch.where(both, vi + (vo - vi) * frac, torch.where(ki >= 0, vi, vo))
    return value, vi


def local_consensus(sheet, theta, z, delta, fiber, dr, geometry, block_voxels=48.0,
                    min_other_fibers=2):
    """The local residual consensus for --reject-mode local: the other-fiber
    block median (block_consensus) where the pin's block has at least
    ``min_other_fibers`` other fibers, else the inner/outer column
    interpolation (column_interpolation), else 0 (the current fit). Also
    returns which source was used (2, 1, 0)."""
    G, theta_nodes, rows_z, min_z, max_z = geometry
    sheet, theta, z, delta, fiber = _work(sheet, theta, z, delta, fiber)
    block, *_ = sheet_blocks(sheet, theta, z, dr, min_z, block_voxels)
    c1, n_other = block_consensus(block, fiber, delta)
    c2, _ = column_interpolation(sheet, theta, z, delta, G, theta_nodes, rows_z, min_z, max_z)
    use1 = (n_other >= min_other_fibers) & torch.isfinite(c1)
    use2 = ~use1 & torch.isfinite(c2)
    value = torch.where(use1, c1, torch.where(use2, c2, torch.zeros_like(c1)))
    source = torch.where(use1, 2, torch.where(use2, 1, 0))
    return value, source


def coherence(pins, dr, geometry, block_voxels=48.0, tolerance=0.25, core_sheets=(6, 70)):
    """For pins beyond half a turn of the current fit: the fraction whose
    delta agrees with the other-fiber block consensus within ``tolerance``
    turns (coherent), whose consensus is within ``tolerance`` of zero
    (isolated), neither, or without neighbours; the same against the column
    interpolation; per family and on core sheets; the sizes of connected
    regions of blocks holding coherent far pins; and delta relative to the
    nearest pinned inner sheet in the column."""
    G, theta_nodes, rows_z, min_z, max_z = geometry
    pins = _work_pins(pins)
    delta = as_float64(pins['delta'])
    block, sheet, tb, zb, bins = sheet_blocks(pins['sheet'], pins['theta'], pins['z'], dr,
                                              min_z, block_voxels)
    c1, n_other = block_consensus(block, pins['fiber'], delta)
    c2, inner = column_interpolation(pins['sheet'], pins['theta'], pins['z'], delta, G,
                                     theta_nodes, rows_z, min_z, max_z)
    far = pins['far']
    lo, hi = core_sheets
    core = (pins['sheet'] >= lo) & (pins['sheet'] <= hi)
    tol = tolerance * dr

    def classify(consensus, m):
        has = m & torch.isfinite(consensus)
        coherent = has & ((delta - consensus).abs() <= tol)
        isolated = has & ~coherent & (consensus.abs() <= tol)
        n = int(m.sum())
        return {'far_pins': n, 'with_neighbours': int(has.sum()),
                'coherent': int(coherent.sum()), 'isolated': int(isolated.sum()),
                'other': int((has & ~coherent & ~isolated).sum()),
                'coherent_fraction': float(coherent.sum()) / max(n, 1),
                'isolated_fraction': float(isolated.sum()) / max(n, 1)}, coherent

    out = {}
    for fam, fm in (('H', ~pins['vertical']), ('V', pins['vertical'])):
        for scope, sm in (('all', torch.ones_like(far)), ('core', core)):
            m = far & fm & sm
            r1, coherent = classify(c1, m)
            r2, _ = classify(c2, m)
            out[f'{fam} {scope}'] = {'block_consensus': r1, 'column_interpolation': r2}
    _, coherent_all = classify(c1, far)
    out['coherent_regions'] = connected_regions(sheet[coherent_all], tb[coherent_all],
                                                zb[coherent_all])
    has_inner = torch.isfinite(inner)
    relative = delta - inner
    far_abs = far
    near_rel = has_inner & (relative.abs() <= 0.5 * dr)
    out['relative_to_inner'] = {
        'pins_with_inner': int(has_inner.sum()),
        'far_absolute': int((far_abs & has_inner).sum()),
        'far_absolute_near_relative': int((far_abs & near_rel).sum()),
        'near_absolute_far_relative': int((~far_abs & has_inner & ~near_rel).sum()),
    }
    return out


def connected_regions(sheet, tb, zb):
    """Sizes (blocks) of 4-connected regions of the given blocks on each
    sheet (theta wrap ignored)."""
    from scipy import ndimage
    sizes = []
    s, t, z = (v.cpu().numpy() for v in (sheet, tb, zb))
    for k in np.unique(s):
        m = s == k
        tt, zz = t[m], z[m]
        if not len(tt):
            continue
        grid = np.zeros((tt.max() + 1, zz.max() - zz.min() + 1), dtype=bool)
        grid[tt, zz - zz.min()] = True
        labels, n = ndimage.label(grid)
        sizes.extend(np.bincount(labels.ravel())[1:].tolist())
    sizes = np.asarray(sizes)
    if not len(sizes):
        return {'regions': 0}
    return {'regions': int(len(sizes)), 'blocks': int(sizes.sum()),
            'size_1': int((sizes == 1).sum()), 'size_2_4': int(((sizes >= 2) & (sizes <= 4)).sum()),
            'size_5_16': int(((sizes >= 5) & (sizes <= 16)).sum()),
            'size_17_64': int(((sizes >= 17) & (sizes <= 64)).sum()),
            'size_over_64': int((sizes > 64).sum()), 'largest': int(sizes.max())}


# --- command line --------------------------------------------------------------

def main(argv=None):
    """Load the fit as pin_gap_table does (its options; nothing is pinned or
    saved), then write feasibility_report.json into --out-dir: per pin set
    (H, HV; reject 0.5 and none) and cell size (24, 12, 8) the measures of
    ``feasibility`` with the oracle's satisfaction (pins only) beside the
    reference, the oracle on held-out fibers (10%, built without them), and
    the far-pin coherence."""
    import json
    import os
    import time
    import pin_gap_table as cli
    from fiber_cc_loss import accepted
    from gap_pinning import pin_radii

    parser = cli.build_parser()
    parser.add_argument('--cell-sizes', type=float, nargs='+', default=(24.0, 12.0, 8.0))
    parser.add_argument('--only', choices=('all', 'occupancy'), default='all',
                        help="'occupancy': only the lattice node occupancy (lattices 24, 12, 8)")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    ctx = cli.load_context(parser, args)
    if args.v_offset is not None:
        cli.apply_v_offset(ctx, args.v_offset)
    loss, model = ctx.fiber_cc_loss, ctx.spiral_and_transform
    c0 = loss.c0
    dr = float(model.get_dr_per_winding())
    points = cli.collect_points(ctx)
    gap_expander, _ = model.get_slice_to_intermediate_transform()
    G = len(model.gap_expander_params.num_by_winding)
    sheet = points['sheet']
    in_range = (sheet >= 1) & (sheet <= G - 1)
    base = accepted(points['rho']) & in_range
    dist = (points['s'] - c0).abs()
    R = pin_radii(gap_expander, points['theta'], points['z'], sheet)
    gap_up = pin_radii(gap_expander, points['theta'], points['z'], (sheet + 1).clamp(max=G - 1)) - R
    gap_down = R - pin_radii(gap_expander, points['theta'], points['z'], (sheet - 1).clamp(min=0))
    fiber = points['fiber']
    rng = np.random.default_rng(0)
    held = torch.zeros_like(base)
    for fam in (~points['vertical'], points['vertical']):
        cand = torch.unique(fiber[fam]).cpu().numpy()
        chosen = torch.as_tensor(np.sort(rng.choice(cand, size=round(0.1 * len(cand)), replace=False)),
                                 device=fiber.device)
        held |= torch.isin(fiber, chosen) & fam

    def subset(m):
        return {'sheet': sheet[m], 'theta': points['theta'][m], 'z': points['z'][m],
                'r': points['r_pin'][m], 'fiber': fiber[m], 'vertical': points['vertical'][m],
                'far': (dist > 0.5)[m], 'gap_up': gap_up[m], 'gap_down': gap_down[m],
                'R': R[m]}

    def radius_at(theta, z, k):
        device = gap_expander.params.logits.device
        return pin_radii(gap_expander, theta.to(device), z.to(device), k.to(device))

    min_z = float(gap_expander.min_z)
    report = {'c0': c0, 'dr': dr, 'v_offset': points['offset'], 'min_gap': gap_expander.min_gap,
              'runs': {}}
    pinned = base & (dist <= 0.5)
    report['occupancy'] = {}
    for resolution in (24, 12, 8):
        lattice = model.make_gap_expander_params(resolution)
        for families, fam in (('H', ~points['vertical']), ('V', points['vertical']),
                              ('HV', torch.ones_like(base))):
            m = pinned & fam
            occ = node_occupancy(sheet[m], points['theta'][m], points['z'][m],
                                 lattice.num_by_winding, lattice.num_z, min_z,
                                 float(gap_expander.max_z))
            report['occupancy'][f'{resolution} {families}'] = occ
            print(f'occupancy lattice {resolution} {families}: {occ}', flush=True)
        del lattice
    if args.only == 'occupancy':
        report.pop('runs')
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, 'feasibility_report.json'), 'w') as stream:
            json.dump(report, stream, indent=1,
                      default=lambda o: o.item() if hasattr(o, 'item') else str(o))
        return 0
    core = (sheet >= 6) & (sheet <= 70)
    for families in ('H', 'HV'):
        fam = ~points['vertical'] if families == 'H' else torch.ones_like(base)
        for reject in (0.5, math.inf):
            m = base & fam & (dist <= reject)
            for cell in args.cell_sizes:
                name = f'{families} reject {reject} cell {cell:g}'
                rep, turns = feasibility(subset(m), cell, dr, gap_expander.min_gap, min_z,
                                         radius_at=radius_at)
                oracle_dist = torch.zeros_like(dist)
                oracle_dist[m] = turns.abs().float().to(dist.device)
                ok_all = torch.ones_like(base)
                rep['oracle_metrics'] = {
                    scope: {'reference': cli.fiber_metrics(dist, points['ok'], fiber, m & sm),
                            'oracle': cli.fiber_metrics(oracle_dist, ok_all, fiber, m & sm)}
                    for scope, sm in (('all', torch.ones_like(base)), ('core', core))}
                # Held-out: oracle from the other fibers.
                train, test = m & ~held, m & held
                rep_h, _ = feasibility(subset(train), cell, dr, gap_expander.min_gap, min_z,
                                       holdout=subset(test), radius_at=radius_at)
                ho = rep_h['holdout']
                found = ho.pop('found').to(dist.device)
                res = ho.pop('residual_voxels').to(dist.device)
                test_idx = torch.nonzero(test).squeeze(-1)
                hd = torch.full_like(dist, math.inf)
                hd[test_idx[found]] = (res[found].abs() / dr).float()
                ho['metrics_covered'] = {
                    scope: {'reference': cli.fiber_metrics(dist, points['ok'], fiber, test & sm & (hd < math.inf)),
                            'oracle': cli.fiber_metrics(hd, ok_all, fiber, test & sm & (hd < math.inf))}
                    for scope, sm in (('all', torch.ones_like(base)), ('core', core))}
                rep['holdout_oracle'] = ho
                report['runs'][name] = rep
                print(f'{name}: columns violating {rep["columns_with_violation"]:,}/{rep["columns"]:,}, '
                      f'violating pairs {rep["violating_pairs"]:,}, drop for order '
                      f'{100 * rep["min_pins_dropped_for_order"]["fraction"]:.2f}%, folds '
                      f'{rep["folds"]["cells"]:,} ({time.perf_counter() - started:.0f}s)', flush=True)
    # Far-pin coherence on all accepted in-range pins (no rejection), HV.
    delta = points['r_pin'] - R
    geom = (G, int(model.gap_expander_params.num_by_winding.max()),
            int(model.gap_expander_params.logits.shape[-2]), min_z, float(gap_expander.max_z))
    pins = subset(base)
    pins['delta'] = delta[base]
    report['coherence'] = coherence(pins, dr, geom)
    print('coherence:', json.dumps(report['coherence']))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'feasibility_report.json'), 'w') as stream:
        json.dump(report, stream, indent=1,
                  default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(f'wrote {args.out_dir}/feasibility_report.json ({time.perf_counter() - started:.0f}s)')
    return 0



# --- why fibers stay unsatisfied ----------------------------------------------

def attribute_failures(fiber, good, causes):
    """Per point not ``good``, the first cause in ``causes`` (ordered list of
    (name, bool mask)) that holds, else 'unexplained'. Counts per cause: the
    failing points, the not fully satisfied fibers having that cause, and
    those for which it is the only cause."""
    fiber, good = _work(fiber, good)
    causes = [(name, _work(mask)) for name, mask in causes]
    failing = ~good
    assigned = torch.full_like(fiber, -1)
    names = [name for name, _ in causes] + ['unexplained']
    for i, (_, mask) in enumerate(causes):
        assigned = torch.where(failing & (assigned < 0) & mask, torch.full_like(assigned, i), assigned)
    assigned = torch.where(failing & (assigned < 0), torch.full_like(assigned, len(causes)), assigned)
    num_fibers = int(fiber.max()) + 1 if fiber.numel() else 1
    bad_fibers = torch.zeros(num_fibers, dtype=torch.bool, device=fiber.device)
    bad_fibers[fiber[failing]] = True
    per_cause = torch.zeros(len(names), num_fibers, dtype=torch.long, device=fiber.device)
    for i in range(len(names)):
        m = assigned == i
        per_cause[i] = torch.bincount(fiber[m], minlength=num_fibers)
    causes_per_fiber = (per_cause > 0).sum(0)
    out = {'failing_points': int(failing.sum()), 'unsatisfied_fibers': int(bad_fibers.sum()),
           'fibers': int(torch.unique(fiber).numel())}
    for i, name in enumerate(names):
        has = per_cause[i] > 0
        out[name] = {'points': int(per_cause[i].sum()), 'fibers': int(has.sum()),
                     'sole_cause_fibers': int((has & (causes_per_fiber == 1)).sum())}
    return out


def node_disagreement(node, family, fiber, residual, tolerance):
    """For pins grouped by nearest node: whether the mean residual of (1) the
    other family's pins, (2) the same family's pins of other fibers, (3) the
    pin's own fiber's other pins in the node differs from the pin's residual
    by more than ``tolerance`` (per pin). Each is False where the group is
    empty. Groups use two-key uniques, so any id ranges work."""
    node, family, fiber, residual, tolerance = _work(node, family, fiber, residual, tolerance)
    r = as_float64(residual)
    _, ni = torch.unique(node, return_inverse=True)
    fam = family.long()

    def group(keys):
        _, key = torch.unique(torch.stack(keys), dim=1, return_inverse=True)
        size = int(key.max()) + 1 if key.numel() else 0
        s = torch.zeros(size, dtype=torch.float64, device=r.device).index_add_(0, key, r)
        c = torch.zeros(size, dtype=torch.float64, device=r.device).index_add_(
            0, key, torch.ones_like(r))
        return s, c, key

    sf, cf, fam_key = group([ni, fam])
    sp, cp, pair_key = group([ni, fiber.long()])
    # The other family's group in the same node, if any pin of it is there.
    _, other_key_all = torch.unique(torch.stack([torch.cat([ni, ni]), torch.cat([fam, 1 - fam])]),
                                    dim=1, return_inverse=True)
    n = r.numel()
    lookup = torch.full((int(other_key_all.max()) + 1 if n else 0,), -1, dtype=torch.long,
                        device=r.device)
    lookup[other_key_all[:n]] = fam_key
    other = lookup[other_key_all[n:]]
    has_other = other >= 0
    other_s = torch.where(has_other, sf[other.clamp(min=0)], torch.zeros_like(r))
    other_c = torch.where(has_other, cf[other.clamp(min=0)], torch.zeros_like(r))
    same_s = sf[fam_key] - sp[pair_key]
    same_c = cf[fam_key] - cp[pair_key]
    own_s, own_c = sp[pair_key] - r, cp[pair_key] - 1

    def differs(s, c):
        return (c > 0) & ((s / c.clamp(min=1) - r).abs() > tolerance)

    return differs(other_s, other_c), differs(same_s, same_c), differs(own_s, own_c)


def satisfied_by_length(fiber, good, bins=(1, 5, 9, 17, 33, 65)):
    """Fiber length (points) distribution and the fraction of fibers with
    every point good per length bin [b_i, b_{i+1})."""
    fiber, good = _work(fiber, good)
    total = torch.bincount(fiber)
    present = total > 0
    ok = torch.bincount(fiber, weights=as_float64(good), minlength=total.numel()).round().long() == total
    lengths = as_float64(total[present])
    out = {'fibers': int(present.sum()), 'median_points': float(lengths.median()),
           'p90_points': float(torch.quantile(lengths, 0.9))}
    edges = list(bins) + [10 ** 9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = present & (total >= lo) & (total < hi)
        out[f'{lo}-{hi - 1 if hi < 10 ** 9 else "inf"}'] = {
            'fibers': int(m.sum()), 'fully_good': float((ok & m).sum()) / max(int(m.sum()), 1)}
    return out


def far_stretch_classes(fiber, signed, ok, n_label, w_s, zyx, far_turns=0.5, settle=0.25):
    """Fibers with some accepted points beyond ``far_turns`` and some within,
    points in fiber order (consecutive indices). Classes: 'step' (one far
    run touching a fiber end whose signed offsets settle near a nonzero
    integer: median |signed - k| < settle), 'excursion' (every far run
    interior: it returns), 'noisy' (otherwise). Run lengths in points and
    voxels (path length), the share touching an end, and for steps the
    transition pair (last near point, first far point): 'label' when the
    label n steps while s + n (the shifted radius in turns) is continuous
    (split by whether w_s is continuous, i.e. a rounding flip of w_s -
    theta / 2pi, or jumps), 'radius' when s + n jumps by about a winding
    and n does not, 'ramp' when s itself changes by less than half a turn
    across the pair."""
    fib = fiber.cpu().numpy()
    sg = signed.cpu().double().numpy()
    okn = ok.cpu().numpy()
    n = n_label.cpu().double().numpy()
    ws = w_s.cpu().double().numpy()
    xyz = zyx.cpu().double().numpy()
    order = np.argsort(fib, kind='stable')
    fib, sg, okn, n, ws, xyz = fib[order], sg[order], okn[order], n[order], ws[order], xyz[order]
    starts = np.flatnonzero(np.r_[True, fib[1:] != fib[:-1]])
    ends = np.r_[starts[1:], len(fib)]
    counts = {'step': 0, 'excursion': 0, 'noisy': 0}
    lengths = {'step': [], 'excursion': [], 'noisy': []}
    voxels = {'step': [], 'excursion': [], 'noisy': []}
    at_end = {'step': 0, 'excursion': 0, 'noisy': 0}
    transition = {'label_ws_continuous': 0, 'label_ws_jump': 0, 'radius': 0, 'ramp': 0, 'other': 0}
    for a, b in zip(starts, ends):
        good = okn[a:b]
        s = sg[a:b]
        far = good & (np.abs(s) > far_turns)
        near = good & ~far
        if not far.any() or not near.any():
            continue
        idx = np.flatnonzero(good)
        f = far[idx]
        runs = []
        start = None
        for j, flag in enumerate(f):
            if flag and start is None:
                start = j
            if not flag and start is not None:
                runs.append((start, j - 1)); start = None
        if start is not None:
            runs.append((start, len(f) - 1))
        touches = [r0 == 0 or r1 == len(f) - 1 for r0, r1 in runs]
        run_s = np.concatenate([s[idx[r0:r1 + 1]] for r0, r1 in runs])
        k = np.round(np.median(run_s))
        if len(runs) == 1 and touches[0] and k != 0 and np.median(np.abs(run_s - k)) < settle:
            cls = 'step'
        elif not any(touches):
            cls = 'excursion'
        else:
            cls = 'noisy'
        counts[cls] += 1
        at_end[cls] += int(any(touches))
        for r0, r1 in runs:
            pts = idx[r0:r1 + 1] + a
            lengths[cls].append(len(pts))
            voxels[cls].append(float(np.linalg.norm(np.diff(xyz[pts], axis=0), axis=1).sum()) if len(pts) > 1 else 0.0)
        if cls == 'step':
            r0, r1 = runs[0]
            if r0 == 0:
                i_far, i_near = idx[r1] + a, idx[r1 + 1] + a
            else:
                i_far, i_near = idx[r0] + a, idx[r0 - 1] + a
            ds = sg[i_far] - sg[i_near]
            dn = n[i_far] - n[i_near]
            dshift = (sg[i_far] + n[i_far]) - (sg[i_near] + n[i_near])
            dws = ws[i_far] - ws[i_near]
            if abs(ds) < 0.5:
                transition['ramp'] += 1
            elif abs(dshift) < 0.5 and dn != 0:
                transition['label_ws_continuous' if abs(dws) < 0.5 else 'label_ws_jump'] += 1
            elif abs(dshift) >= 0.5 and dn == 0:
                transition['radius'] += 1
            else:
                transition['other'] += 1

    def dist(v):
        v = np.asarray(v, dtype=float)
        if not len(v):
            return {'runs': 0}
        return {'runs': int(len(v)), 'median': float(np.median(v)), 'p90': float(np.percentile(v, 90))}

    return {'fibers': counts, 'touching_an_end': at_end,
            'run_points': {k: dist(v) for k, v in lengths.items()},
            'run_voxels': {k: dist(v) for k, v in voxels.items()},
            'step_transition': transition}


# --- node occupancy -------------------------------------------------------------

def node_occupancy(sheet, theta, z, num_by_winding, num_z, min_z, max_z, sheets=(1, 74),
                   max_steps=64):
    """How densely pins cover the gap lattice: per sheet k the nodes that
    set R_k (gap k - 1's angular pixels times the z rows), each pin at its
    nearest node. Returns the fraction of nodes holding a pin, pins per
    occupied node, and the distribution of the Chebyshev distance (nodes)
    from an empty node to the nearest occupied node on the same sheet
    (theta wraps), capped at max_steps."""
    lo, hi = sheets
    sheet, theta, z = _work(sheet, theta, z)
    device = sheet.device
    nbw = num_by_winding.to(device).long()
    total_nodes = occupied_nodes = pins = 0
    distance_counts = torch.zeros(max_steps + 2, dtype=torch.long, device=device)
    for k in range(lo, hi + 1):
        m = sheet == k
        n_theta = int(nbw[k - 1])
        grid = torch.zeros(num_z, n_theta, dtype=torch.float32, device=device)
        if bool(m.any()):
            t = torch.round(as_float64(theta[m]) / (2 * math.pi) * n_theta).long() % n_theta
            r = z_row(z[m], min_z, max_z, num_z).round().long()
            grid.index_put_((r, t), torch.ones_like(t, dtype=torch.float32), accumulate=True)
        occupied = grid > 0
        total_nodes += occupied.numel()
        occupied_nodes += int(occupied.sum())
        pins += int(m.sum())
        distance = torch.full_like(grid, max_steps + 1, dtype=torch.long)
        reached = occupied.clone()
        distance[reached] = 0
        for step in range(1, max_steps + 1):
            if bool(reached.all()) or not bool(reached.any()):
                break
            padded = torch.cat([reached[:, -1:], reached, reached[:, :1]], 1).float()[None, None]
            grown = torch.nn.functional.max_pool2d(padded, 3, stride=1, padding=(1, 0))[0, 0] > 0
            new = grown & ~reached
            distance[new] = step
            reached |= grown
        distance_counts += torch.bincount(distance[~occupied].flatten(), minlength=max_steps + 2)[:max_steps + 2]
    empty = int(distance_counts.sum())
    cumulative = torch.cumsum(distance_counts, 0)
    edges = sorted({e for e in (1, 2, 4, 8, 16, 32, max_steps) if e <= max_steps})
    return {'nodes': total_nodes, 'occupied_fraction': occupied_nodes / max(total_nodes, 1),
            'pins_per_occupied_node': pins / max(occupied_nodes, 1),
            'empty_nodes_within': {f'{e}': float(cumulative[e]) / max(empty, 1) for e in edges},
            'empty_beyond_max': float(distance_counts[max_steps + 1]) / max(empty, 1)}


if __name__ == '__main__':
    import sys
    sys.exit(main())
