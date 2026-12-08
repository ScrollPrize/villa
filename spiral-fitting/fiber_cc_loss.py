"""The fiber loss: one term per connected component (CC) of the winding solve.

The solve (fiber_solve_inputs.WindingSolve) gives every kept fiber point a
seam-relative continuous winding ``w_s``. Only its integer is trusted, read in
the model's own angle at the point (the "sheet" rule, branch_target):

    n(p) = round(w_s(p) - theta_model(p) / 2pi)          # detached
    rho(p) = w_s(p) - theta_model(p) / 2pi - n(p)         # |rho| > 0.4 rejected
    s(p) = (shifted(p) - offset(p) * stretch(p)) / dr - n(p)

Spiral's branch label q = shifted / dr steps at theta = 0, where n steps too,
so s is constant over a correctly placed CC: the CC's offset between Spiral's
windings and the solve's sheets. ``offset`` is the optional outward shift of
vertical fibers (the sheet's back face), converted to spiral radius by the
transform's normal stretch (sample_spiral.get_radial_normal_stretch).

Per CC, on its accepted sampled points (Huber on the error, quadratic below
fiber_huber_delta_turns, linear above):

- the largest CC: |s - c0| from step 0, c0 an integer gauge;
- every other CC: |s - median(s)| over the step's samples (zero when fewer
  than MIN_MEDIAN_SAMPLES are accepted), then, from loss_start_fiber_dt,
  |s - T_CC| with T_CC = round(median(s)) over all its accepted points,
  refreshed every fiber_dt_target_update_interval steps (stateless: computed
  again at start or resume).

With fiber_vertical_barrier_enabled the vertical points' term is one-sided
instead (vertical_barrier_error): a vertical fiber lies somewhere behind its
sheet, so it only stops the sheet passing it (and the next sheet out coming
inside it) and, optionally, pulls weakly once it is far behind. The other components'
references (the step median, T_CC) then come from their horizontal points
alone, a vertical point being anywhere in the gap behind its sheet; a
component without horizontal points uses the V_ONLY_QUANTILE of its vertical
points (those nearest the sheet). The metrics keep the fixed offset.

With fiber_multiplier_enabled (an augmented Lagrangian on the residuals)
each point carrying a multiplier (every horizontal point; every vertical one
too with fiber_multiplier_families "HV", which the vertical barrier excludes)
holds a dimensionless lambda (FiberCCLoss.multiplier, 0 at the start), and
its per-point term is huber(r) + lambda * r, r = s_vox - target * dr (the
residual the loss charges, fixed offset included). The Huber slope beyond
delta is 1, so with |lambda| < fiber_multiplier_max < 1 the far side's tail
still pulls back with slope 1 - |lambda| (a bound of 1 would leave it flat).
Training steps in the DT phase (loss_start_fiber_dt) are counted, and every
fiber_multiplier_update_interval of them a no-grad pass over every carrying
point, at the next such step, sets lambda <- clamp(lambda +
fiber_multiplier_step * r / delta, +-fiber_multiplier_max), delta the Huber
delta in voxels; so the first update comes after one full interval of the
plain loss against the DT targets, however long the run was before the DT
phase. A point that is not valid in that pass (phase rejected, or a
non-largest component without a target) keeps its lambda; a point whose
|r| exceeds half a turn (dr / 2) gets lambda = 0 instead (its sheet label
has most likely changed since the last pass, moving r by a whole turn, so
its lambda was measured against another sheet). With
fiber_multiplier_cell_voxels > 0 the update uses, in place of a point's own
r, the mean r of its cell (multiplier_cells): the valid carrying points of
its family sharing its component, its sheet label n and a bin of that many
spiral voxels along the spiral z and along the sheet's arc length theta *
radius; the points beyond half a turn take no part. Only training steps move
the schedule (loss(training=False), the preview's call, applies the current
lambdas and changes nothing). In the DT phase every point's target is the
one the loss uses (c0 or T_CC); before it the term applies to the largest
component's points only. The multipliers are dropped (and the count
restarts) when the offsets are refilled (refill_vertical_offsets) or the
carrying set changes; dropping the DT targets (reset_targets, every
interactive Run boundary) keeps them, and each refresh restarts at 0 the
points of a component whose T_CC differs from the one its multipliers were
last measured against (multiplier_targets). They are not in the checkpoint.
Each update also records diagnostics (multiplier_statistics, logged and kept
in multiplier_history): mean and median |r|, the share at the bound, the
correlation of r with the previous pass's r (and of the cell means), and the
correlation and sign agreement of the multipliers before the update with r.
fiber_multiplier_step 0 runs the passes and diagnostics with every lambda
left at 0 (a no-multiplier control).

The CCs are the solve's, or those left after cutting the crossings the
solve violates by more than fiber_constraint_cut_turns
(fiber_constraint_cut), which takes a mislabelled group out of the largest.

The gauge: per fiber, its sheet labels lie in [floor(w_min - c),
floor(w_max - c)] (whole fiber). As a backstop after the cut, largest-CC
fibers whose minimum lies more than fiber_outlier_margin_turns below the
fiber_largest_cc_min_percentile-th percentile of the minima (or whose
maximum lies that far above the matching high percentile of the maxima) are
dropped everywhere: a fiber left below the gauge would ask for a winding
below the innermost. ``n_low`` is the smallest minimum of the kept ones, and
c0 = fiber_largest_cc_min_winding - n_low, so the innermost kept sheet is
that winding.
"""
import math
import time

import numpy as np
import torch

from sample_spiral import get_radial_normal_stretch, get_theta_and_radii
from loss_maps import diagnostics_enabled, record_loss_samples
from fiber_solve_inputs import FAMILY_V
from spiral_helpers import _huber_abs
from tracks import _transform_shape_bucketed

# Ported from the frozen winding_convention.py (PHerc0332 repro tree, tag
# pherc0332-s1_f327-2026-11-09).
RHO_MAX = 0.4
# Accepted samples a non-largest CC needs in a step for its median target.
MIN_MEDIAN_SAMPLES = 2
# With the vertical barrier, the reference of a component holding no
# horizontal points: this quantile of its vertical points' s.
V_ONLY_QUANTILE = 0.1
# Points (and consecutive-point pairs) the health metrics draw.
METRIC_SAMPLES = 8192
# Seed of the metrics' own generator (offset by the iteration), so measuring
# never moves the training RNG streams.
METRIC_SEED = 0x5F1BE2
# Points transformed per chunk by the DT-target refresh.
CHUNK = 65536
# The statistics each multiplier update records (multiplier_statistics),
# saved as history_<key> in fiber_multipliers_<suffix>.npz.
MULTIPLIER_HISTORY = (
    'iteration', 'points', 'mean_abs_residual', 'median_abs_residual', 'saturated_fraction',
    'persistent_points', 'corr_residual_previous', 'corr_cell_mean_previous',
    'lambda_points', 'corr_lambda_residual', 'sign_agreement')


def branch_target(w_cont, phi):
    """(t, rho) for continuous gauged windings and wrapped angles; numpy or torch, any matching shapes."""
    if isinstance(w_cont, torch.Tensor) or isinstance(phi, torch.Tensor):
        w_cont = torch.as_tensor(w_cont)
        phi = torch.as_tensor(phi, device=w_cont.device, dtype=w_cont.dtype)
        x = w_cont - phi / (2 * math.pi)
        t = torch.round(x)
        return t, x - t
    x = np.asarray(w_cont, dtype=np.float64) - np.asarray(phi, dtype=np.float64) / (2 * np.pi)
    t = np.round(x)
    return t, x - t


def accepted(rho):
    """Phase acceptance: |rho| <= RHO_MAX (inclusive)."""
    if isinstance(rho, torch.Tensor):
        return rho.abs() <= RHO_MAX
    return np.abs(rho) <= RHO_MAX


def vertical_radial_offset(config):
    """Outward target offset (scroll voxels) of vertical fibers; 0 when off."""
    if not config['fiber_vertical_radial_offset_enabled']:
        return 0.0
    return float(config['fiber_vertical_radial_offset_voxels'])


def vertical_barrier_error(behind, stretch, dr, config):
    """The three one-sided errors (spiral voxels, each >= 0) of a vertical
    point ``behind`` its target sheet (spiral voxels outward of it, no offset
    applied; ``stretch`` converts scroll voxels along the sheet normal to
    spiral radius):

    - wall: the sheet is less than fiber_vertical_barrier_margin_voxels
      inward of the point (or outward of it);
    - far: the point is more than fiber_vertical_barrier_free_voxels behind
      the sheet (weighted by fiber_vertical_barrier_pull_weight in the loss);
    - outer: the next sheet out (dr away) is less than the margin outward of
      the point.

    Between the margin and the free distance all three are zero."""
    margin = float(config['fiber_vertical_barrier_margin_voxels']) * stretch
    free = float(config['fiber_vertical_barrier_free_voxels']) * stretch
    wall = torch.relu(margin - behind)
    # The free zone ends at the next sheet's margin at the latest, so that
    # beyond it far and outer coincide and pull * far + (1 - pull) * outer
    # counts in full wherever the windings are tight.
    far = torch.relu(behind - torch.minimum(torch.maximum(free, margin), dr - margin))
    outer = torch.relu(behind - (dr - margin))
    return wall, far, outer


def largest_cc_gauge(solve, config):
    """The largest CC's outlier backstop and gauge, from whole-fiber label extremes.

    Returns a dict: ``dropped`` bool [F] (largest-CC fibers dropped), ``n_low``,
    ``c0``, the percentiles, the kept label range and how many kept fibers
    have their minimum at n_low and at n_low + 1.
    """
    low = np.floor(solve.w_min - solve.c).astype(np.int64)
    high = np.floor(solve.w_max - solve.c).astype(np.int64)
    largest = solve.fiber_cc == solve.largest_cc
    percentile = float(config['fiber_largest_cc_min_percentile'])
    margin = float(config['fiber_outlier_margin_turns'])
    p_low = float(np.percentile(low[largest], percentile))
    p_high = float(np.percentile(high[largest], 100.0 - percentile))
    dropped = largest & ((low < p_low - margin) | (high > p_high + margin))
    kept = largest & ~dropped
    n_low = int(low[kept].min())
    return {
        'dropped': dropped, 'percentile': percentile, 'margin': margin,
        'p_low': p_low, 'p_high': p_high,
        'n_low': n_low, 'c0': int(config['fiber_largest_cc_min_winding']) - n_low,
        'kept_range': (n_low, int(high[kept].max())),
        'at_n_low': int((low[kept] == n_low).sum()),
        'at_n_low_plus_1': int((low[kept] == n_low + 1).sum()),
    }


def _group_median(group, values, mask, num_groups, fraction=0.5):
    """Per group, the (lower) median of ``values`` where ``mask`` (or the
    order statistic at ``fraction`` of the way up), and the masked count.
    Returns (median [num_groups], count [num_groups]); the median is
    meaningless where the count is 0."""
    keyed = torch.where(mask, values, torch.full_like(values, float('inf')))
    order = torch.argsort(keyed)
    order = order[torch.argsort(group[order], stable=True)]
    totals = torch.bincount(group, minlength=num_groups)
    counts = torch.bincount(group[mask], minlength=num_groups)
    starts = torch.cumsum(totals, 0) - totals
    rank = (torch.div((counts - 1).clamp(min=0), 2, rounding_mode='floor') if fraction == 0.5
            else torch.floor((counts - 1).clamp(min=0) * fraction).long())
    middle = (starts + rank).clamp(max=max(int(values.numel()) - 1, 0))
    sorted_values = keyed[order]
    if not sorted_values.numel():
        return torch.zeros(num_groups, dtype=values.dtype, device=values.device), counts
    return sorted_values[middle], counts


def component_reference(group, s, ok, num_groups, vertical=None, min_count=1):
    """Per group, the reference position of its accepted points and their
    count: the median of s; with ``vertical`` (the vertical barrier is on),
    the median of the horizontal points when at least ``min_count`` are
    accepted, else the V_ONLY_QUANTILE of the vertical ones (and their
    count)."""
    if vertical is None:
        return _group_median(group, s, ok, num_groups)
    h_reference, h_count = _group_median(group, s, ok & ~vertical, num_groups)
    v_reference, v_count = _group_median(group, s, ok & vertical, num_groups, V_ONLY_QUANTILE)
    use_h = h_count >= min_count
    return torch.where(use_h, h_reference, v_reference), torch.where(use_h, h_count, v_count)


def _packed_keys(keys):
    """int64 [N, k] rows as one int64 per row that is equal exactly when
    the rows are: each column ranked among its distinct values, then the
    ranks in mixed radix (a 1-D sort is far faster than torch.unique over
    rows). Rows themselves (unique over dim 0) when the radix product would
    not fit in 62 bits."""
    packed = torch.zeros(keys.shape[0], dtype=torch.int64, device=keys.device)
    capacity = 1
    for column in keys.unbind(-1):
        distinct, rank = torch.unique(column, return_inverse=True)
        capacity *= int(distinct.numel())
        if capacity >= 1 << 62:
            return torch.unique(keys, dim=0, return_inverse=True)[1]
        packed = packed * int(distinct.numel()) + rank
    return packed


def cell_means(values, include, keys):
    """(mean, cells): per point the mean of ``values`` over the included
    points sharing its row of ``keys`` (int64 [N, k]), NaN where not
    included (float32, like ``values``), and the number of occupied cells.
    Deterministic: the cells come from a sort (torch.unique) and each sum is
    a difference of a float64 prefix sum in cell order, no atomics."""
    mean = torch.full_like(values, float('nan'))
    picked = torch.nonzero(include).squeeze(-1)
    if not picked.numel():
        return mean, 0
    _, inverse, counts = torch.unique(_packed_keys(keys[picked]), return_inverse=True,
                                      return_counts=True)
    order = torch.argsort(inverse, stable=True)
    prefix = torch.cat([torch.zeros(1, dtype=torch.float64, device=values.device),
                        torch.cumsum(values[picked][order].double(), 0)])
    end = torch.cumsum(counts, 0)
    cell = (prefix[end] - prefix[end - counts]) / counts
    mean[picked] = cell[inverse].to(values.dtype)
    return mean, int(counts.numel())


def pearson(x, y):
    """Pearson correlation of two equal-length tensors (float64), NaN with
    fewer than two values or no spread in either."""
    if x.numel() < 2:
        return float('nan')
    x = x.double() - x.double().mean()
    y = y.double() - y.double().mean()
    norm = float(torch.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum()) / norm if norm > 0 else float('nan')


def whole_winding_targets(group, s, ok, num_groups, vertical=None):
    """Per group, round(median s) over its accepted points (``ok``), NaN for
    a group with none; and the accepted count (component_reference; pass
    ``vertical`` when the vertical barrier is on). The DT targets T_CC and
    the satisfaction pass's targets are this."""
    median, count = component_reference(group, s, ok, num_groups, vertical)
    nan = torch.full_like(median, float('nan'))
    return torch.where(count > 0, torch.round(median), nan), count


class _Table:
    """Sampling tables over items (points or consecutive-point pairs) grouped
    by fiber. A fiber with k items weighs k ** exponent (fibers without items
    never draw): a CC by its fibers' total weight, a fiber within it by its
    weight, then an item uniformly within the fiber's range. Exponent 0
    weighs every fiber alike, 1 every item alike."""

    def __init__(self, item_start, item_count, fiber_cc, num_cc, device):
        fibers = np.flatnonzero(item_count > 0)
        order = fibers[np.argsort(fiber_cc[fibers], kind='stable')]
        cc_count = np.bincount(fiber_cc[fibers], minlength=num_cc)
        self.size = int(item_count.sum())
        as_tensor = lambda values: torch.as_tensor(values, dtype=torch.int64, device=device)  # noqa: E731
        self.fiber_order = as_tensor(order)
        self.cc_start = as_tensor(np.cumsum(cc_count) - cc_count)
        self.cc_count = as_tensor(cc_count)
        self.cc_weight = torch.as_tensor(cc_count, dtype=torch.float32, device=device)
        self.item_start = as_tensor(item_start)
        self.item_count = as_tensor(item_count)
        # Per fiber in CC order, for the weighted tables (_weighted).
        self._order_counts = item_count[order].astype(np.float64)
        self._cc_end = np.cumsum(cc_count)
        self._cc_begin = self._cc_end - cc_count
        self._weighted_exponent = None

    def _weighted(self, exponent):
        """(cumulative weight at each CC's end, cumulative fiber weight, cc
        base, cc total) for ``exponent``, built on first use and kept until
        it changes. The tables are float64 (CPU on MPS, which has none): one
        point among millions weighs less than a float32 can resolve."""
        if self._weighted_exponent != exponent:
            weight = self._order_counts ** exponent
            cumulative = np.cumsum(weight)
            edges = np.concatenate([[0.0], cumulative])
            end, base = edges[self._cc_end], edges[self._cc_begin]
            device = self.cc_count.device
            table = torch.device('cpu') if device.type == 'mps' else device
            as_double = lambda values: torch.as_tensor(values, dtype=torch.float64, device=table)  # noqa: E731
            self._weighted_tables = (
                as_double(end), as_double(cumulative), as_double(base), as_double(end - base))
            # The last CC with weight: where rounding up to the total lands.
            self._last_cc = int(np.searchsorted(end, end[-1])) if len(end) else 0
            self._weighted_exponent = exponent
        return self._weighted_tables

    def _fraction(self, count, like, generator):
        """``count`` uniforms in [0, 1) as ``like``'s dtype and device, drawn
        on the sampler's device. A float32 uniform has 24 bits, too coarse
        for one point among millions: a second draw refines it below
        2 ** -24."""
        u = torch.rand((2, count), device=self.cc_count.device, generator=generator).to(like)
        return u[0] + u[1] * 2.0 ** -24

    def sample(self, draws, per_draw, generator=None, exponent=0.0):
        """``(cc, item)`` int64 [draws * per_draw]: ``draws`` CCs, then
        ``per_draw`` (fiber, item) picks in each, fibers weighted by their
        item count ** ``exponent``. Exponent 0 is the uniform-fiber draw."""
        exponent = float(exponent)
        weighted = self._weighted(exponent) if exponent != 0.0 else None
        if weighted is None:
            cc = torch.multinomial(self.cc_weight, draws, replacement=True, generator=generator)
        else:
            # Inverse CDF over the CCs (a multinomial on float32 weights
            # cannot resolve a few-point CC beside one of millions); a CC
            # without weight has an empty interval and is never drawn.
            cc_end = weighted[0]
            target = self._fraction(draws, cc_end, generator) * cc_end[-1]
            cc = torch.searchsorted(cc_end, target, right=True)
            cc = cc.clamp(max=self._last_cc).to(self.cc_count.device)
        cc = cc[:, None].expand(draws, per_draw).reshape(-1)
        u = torch.rand((2, cc.numel()), device=cc.device, generator=generator)
        count = self.cc_count[cc]
        if weighted is None:
            rank = torch.minimum((u[0] * count).long(), count - 1)
            fiber = self.fiber_order[self.cc_start[cc] + rank]
        else:
            # Inverse CDF within the CC, clamped into its range against
            # rounding at either end.
            _, cumulative, base, total = weighted
            cc_table = cc.to(cumulative.device)
            fraction = self._fraction(cc.numel(), cumulative, generator)
            target = base[cc_table] + fraction * total[cc_table]
            position = torch.searchsorted(cumulative, target, right=True).to(cc.device)
            start = self.cc_start[cc]
            position = torch.minimum(torch.maximum(position, start), start + count - 1)
            fiber = self.fiber_order[position]
        count = self.item_count[fiber]
        item = self.item_start[fiber] + torch.minimum((u[1] * count).long(), count - 1)
        return cc, item


class FiberCCLoss:
    """The fiber CC loss over one solve's kept points (see the module).

    Built once the model exists and ``solve.c`` is set (build); lives with the
    model stage. Tables index the eligible points: kept (in-window) points of
    fibers the gauge did not drop.
    """

    def __init__(self, solve, config, device, log=print):
        self.device = device
        self.log = log
        gauge = largest_cc_gauge(solve, config)
        self.gauge = gauge
        self.c0 = gauge['c0']
        keep_fiber = ~gauge['dropped']
        points = np.flatnonzero(keep_fiber[solve.point_fiber])
        self.num_points = len(points)
        fiber = solve.point_fiber[points]
        fibers, fiber_local, fiber_count = np.unique(fiber, return_inverse=True, return_counts=True)
        fiber_start = np.cumsum(fiber_count) - fiber_count
        ccs, fiber_cc = np.unique(solve.fiber_cc[fibers], return_inverse=True)
        self.num_cc = len(ccs)
        self.cc_fiber_count = np.bincount(fiber_cc, minlength=self.num_cc)
        # Per kept fiber (points are grouped by fiber, in this order) and per
        # CC, for the whole-set satisfaction pass (fiber_satisfaction).
        self.fiber_cc = fiber_cc
        self.fiber_point_count = fiber_count
        self.fiber_uuid = solve.fiber_uuid[fibers]
        self.cc_component = solve.cc_component[ccs]
        self.run_uuid = solve.run_uuid
        largest_local = np.flatnonzero(ccs == solve.largest_cc)
        self.largest_local = int(largest_local[0]) if len(largest_local) else -1

        # Pairs: consecutive kept points of one in-window piece.
        piece = np.searchsorted(solve.piece_offsets, points, side='right') - 1
        pair_first = np.flatnonzero((points[1:] == points[:-1] + 1) & (piece[1:] == piece[:-1]))
        pair_fiber = fiber_local[pair_first]
        pair_count = np.bincount(pair_fiber, minlength=len(fibers))
        pair_start = np.cumsum(pair_count) - pair_count

        as_long = lambda values: torch.as_tensor(values, dtype=torch.int64, device=device)  # noqa: E731
        self.zyx = torch.as_tensor(solve.zyx[points], dtype=torch.float32, device=device)
        self.w_s = torch.as_tensor(solve.w_s[points], dtype=torch.float32, device=device)
        self.vertical = torch.as_tensor(
            solve.family[fiber] == FAMILY_V, dtype=torch.bool, device=device)
        self.n0 = solve.n0[points]
        self.point_z = solve.zyx[points, 0]
        self.point_largest = fiber_cc[fiber_local] == self.largest_local
        self.points = _Table(fiber_start, fiber_count, fiber_cc, self.num_cc, device)
        self.pairs = _Table(pair_start, pair_count, fiber_cc, self.num_cc, device)
        self.pair_first = as_long(pair_first)
        self.cc_is_largest = torch.arange(self.num_cc, device=device) == self.largest_local
        # The other CCs' points, for the DT-target refresh.
        others = np.flatnonzero(~self.point_largest)
        self.other_points = as_long(others)
        self.other_point_cc = as_long(fiber_cc[fiber_local[others]])
        self.offset = None
        self.has_offsets = False
        self.drop_multipliers()
        self.refill_vertical_offsets(config)

    @classmethod
    def build(cls, solve, config, device, log=print):
        """The loss for a solve whose c is measured, or None (logged) when no
        fiber point lies in the z window."""
        if solve is None:
            return None
        if solve.c is None:
            log('fiber loss: off for this run: no fiber point in the z window')
            return None
        loss = cls(solve, config, device, log=log)
        for line in loss.report():
            log(line)
        if loss.num_points == 0:
            log('fiber loss: off for this run: every fiber point in the z window '
                'belongs to a dropped fiber')
            return None
        return loss

    def report(self):
        gauge = self.gauge
        dropped = int(gauge['dropped'].sum())
        low, high = gauge['kept_range']
        largest = self.cc_fiber_count[self.largest_local] if self.largest_local >= 0 else 0
        return [
            f'fiber loss: largest component: the outlier backstop dropped {dropped:,} fibers '
            f'(whole-fiber sheet '
            f'labels outside [{gauge["p_low"]:g} - {gauge["margin"]:g}, {gauge["p_high"]:g} + '
            f'{gauge["margin"]:g}], the {gauge["percentile"]:g}th-percentile minimum and '
            f'maximum); kept labels [{low}, {high}]',
            f'fiber loss: gauge n_low = {gauge["n_low"]}, c0 = {self.c0} (innermost kept sheet '
            f'at winding {self.c0 + gauge["n_low"]}); kept largest-component fibers with their '
            f'minimum at n_low: {gauge["at_n_low"]}, at n_low + 1: {gauge["at_n_low_plus_1"]}',
            f'fiber loss: {self.num_points:,} points of {int(self.cc_fiber_count.sum()):,} '
            f'fibers in {self.num_cc:,} components ({largest:,} fibers in the largest), '
            f'{self.pairs.size:,} consecutive pairs']

    def refill_vertical_offsets(self, config):
        """Per-point outward offsets from each fiber's family and the current
        settings; drops the DT targets and the multipliers measured against
        the old ones."""
        offset = vertical_radial_offset(config)
        self.offset = torch.where(
            self.vertical, torch.tensor(offset, device=self.device),
            torch.tensor(0.0, device=self.device))
        self.has_offsets = offset != 0.0 and bool(self.vertical.any())
        self.vertical_barrier = (bool(config['fiber_vertical_barrier_enabled'])
                                 and bool(self.vertical.any()))
        self.reset_targets()
        self.drop_multipliers()

    def reset_targets(self):
        """Drop the DT targets (recomputed at the next eligible step). The
        multipliers stay: the next refresh restarts only the components
        whose new T_CC differs from the one their multipliers were measured
        against."""
        self.targets = None
        self.targets_iteration = None

    # --- evaluation -------------------------------------------------------

    def _evaluate(self, transform, dr, index):
        """(spiral, theta, n, rho, s_vox) at points ``index``: s_vox = s * dr,
        n and rho detached."""
        return self._evaluate_with_stretch(transform, dr, index)[:5]

    def _evaluate_with_stretch(self, transform, dr, index, need_stretch=False):
        """_evaluate plus the normal stretch at the points (None when neither
        the offsets nor ``need_stretch`` ask for it)."""
        zyx = self.zyx[index]
        spiral = _transform_shape_bucketed(transform, zyx)
        theta, _, shifted = get_theta_and_radii(spiral[..., 1:], dr)
        n, rho = branch_target(self.w_s[index], theta.detach())
        stretch = None
        if self.has_offsets or need_stretch:
            # Constant with respect to the fit: the offset is data, not a
            # lever the transform could shrink by compressing the normal.
            stretch = get_radial_normal_stretch(transform, zyx, spiral_zyx=spiral.detach())
        if self.has_offsets:
            shifted = shifted - self.offset[index] * stretch
        return spiral, theta, n, rho, shifted - n * dr, stretch

    def evaluate_points(self, transform, dr, index):
        """``(s, ok)`` at points ``index`` (int64 tensor), under no_grad in
        chunks of CHUNK points: s in turns (float32) and the phase
        acceptance (bool)."""
        values, masks = [], []
        with torch.no_grad():
            for begin in range(0, index.numel(), CHUNK):
                _, _, _, rho, s_vox = self._evaluate(transform, dr, index[begin:begin + CHUNK])
                values.append(s_vox / dr)
                masks.append(accepted(rho))
        if not values:
            return (torch.zeros(0, device=self.device),
                    torch.zeros(0, dtype=torch.bool, device=self.device))
        return torch.cat(values), torch.cat(masks)

    def refresh_targets(self, transform, dr, iteration):
        """T_CC = round(median s) over each non-largest CC's accepted points;
        NaN for a CC with none. Logs how many targets changed."""
        targets = torch.full((self.num_cc,), float('nan'), device=self.device)
        if self.other_points.numel():
            s, ok = self.evaluate_points(transform, dr, self.other_points)
            targets, _ = whole_winding_targets(
                self.other_point_cc, s, ok, self.num_cc,
                self.vertical[self.other_points] if self.vertical_barrier else None)
            targets[self.cc_is_largest] = float('nan')
        previous = self.targets
        has = torch.isfinite(targets)
        reset = 0
        if previous is None:
            changed = None
        else:
            same = (torch.isfinite(previous) == has) & (~has | (previous == targets))
            changed = int((~same).sum())
        if self.multiplier is not None:
            # A T_CC other than the one a component's multipliers were
            # measured against moves its points' residuals by whole turns:
            # they start again. Compared with the measured targets, not the
            # previous ones, which reset_targets may have dropped. A
            # component without a target now keeps them (they do not apply
            # until it has one, and are compared again then).
            measured = self.multiplier_targets
            moved_cc = torch.isfinite(measured) & has & (measured != targets)
            if bool(moved_cc.any()):
                moved = moved_cc[self.multiplier_point_cc.long()]
                reset = int(moved.sum())
                self.multiplier[self.multiplier_index[moved].long()] = 0.0
                measured[moved_cc] = float('nan')
        self.targets = targets
        self.targets_iteration = iteration
        self.log(f'fiber DT targets (step {iteration}): {int(has.sum()):,} of '
                 f'{self.num_cc - (self.largest_local >= 0):,} other components'
                 + ('' if changed is None else f', {changed:,} changed')
                 + (f' ({reset:,} multipliers reset)' if reset else ''))

    # --- augmented-Lagrangian multipliers -------------------------------------

    def drop_multipliers(self):
        """Forget the multipliers; the next enabled step starts them at 0."""
        self.multiplier = None
        self.multiplier_carrier = None
        self.multiplier_index = None
        self.multiplier_point_cc = None
        self.multiplier_families = None
        # Per component, the T_CC its multipliers were last measured against
        # (NaN: never, or restarted since); c0 for the largest is fixed.
        self.multiplier_targets = None
        # DT-phase training steps since the last update (or the start).
        self.multiplier_dt_steps = 0
        self.multiplier_updates = 0
        self.multiplier_iteration = None
        # The previous update's residuals (and cell means), for the
        # persistence statistics; one list per MULTIPLIER_HISTORY key, one
        # entry per update.
        self.multiplier_previous = None
        self.multiplier_history = {key: [] for key in MULTIPLIER_HISTORY}

    def multiplier_carriers(self, config):
        """bool [num_points]: the points that carry a multiplier under
        ``config`` (horizontals; verticals too with families HV and no
        vertical barrier)."""
        if config['fiber_multiplier_families'] == 'HV' and not self.vertical_barrier:
            return torch.ones_like(self.vertical)
        return ~self.vertical

    def sync_multipliers(self, config):
        """Allocate (zeros), keep or drop the multipliers as ``config`` asks."""
        if not config['fiber_multiplier_enabled']:
            if self.multiplier is not None:
                self.drop_multipliers()
            return
        families = config['fiber_multiplier_families']
        if self.multiplier is not None and self.multiplier_families == families:
            return
        self.drop_multipliers()
        carrier = self.multiplier_carriers(config)
        point_fiber = torch.repeat_interleave(
            torch.arange(len(self.fiber_point_count), device=self.device),
            torch.as_tensor(self.fiber_point_count, device=self.device))
        point_cc = torch.as_tensor(self.fiber_cc, device=self.device)[point_fiber]
        index = torch.nonzero(carrier).squeeze(-1)
        self.multiplier = torch.zeros(self.num_points, dtype=torch.float32, device=self.device)
        self.multiplier_carrier = carrier
        # int32 to halve the resident size; widened per chunk.
        self.multiplier_index = index.to(torch.int32)
        self.multiplier_point_cc = point_cc[index].to(torch.int32)
        self.multiplier_families = families
        self.multiplier_targets = torch.full(
            (self.num_cc,), float('nan'), dtype=torch.float32, device=self.device)

    def multiplier_residuals(self, transform, dr):
        """(residual, valid) over the carrying points (multiplier_index
        order), no grad, in chunks: residual = s_vox - target * dr in spiral
        voxels with the loss's targets (c0; T_CC for the others, invalid
        without one) and fixed offsets; valid = phase accepted and a
        target."""
        return self.multiplier_pass(transform, dr)[:2]

    def multiplier_pass(self, transform, dr, cell_voxels=0.0):
        """multiplier_residuals plus, with ``cell_voxels`` > 0, each carrying
        point's cell key (int64 [P, 5]: component, vertical, sheet label n,
        floor(spiral z / cell_voxels), floor(theta * radius / cell_voxels),
        theta and radius the point's own in spiral space); None otherwise."""
        residuals, masks, keys = [], [], []
        targets = self.targets
        with torch.no_grad():
            for begin in range(0, self.multiplier_index.numel(), CHUNK):
                index = self.multiplier_index[begin:begin + CHUNK].long()
                cc = self.multiplier_point_cc[begin:begin + CHUNK].long()
                spiral, theta, n, rho, s_vox = self._evaluate(transform, dr, index)
                if cell_voxels > 0:
                    arc = theta * torch.linalg.norm(spiral[..., 1:], dim=-1)
                    keys.append(torch.stack([
                        cc, self.vertical[index].long(), n.long(),
                        torch.floor(spiral[..., 0] / cell_voxels).long(),
                        torch.floor(arc / cell_voxels).long()], dim=-1))
                largest = self.cc_is_largest[cc]
                other = (targets[cc] if targets is not None
                         else torch.full_like(s_vox, float('nan')))
                target = torch.where(largest, torch.full_like(s_vox, float(self.c0)), other)
                valid = accepted(rho) & torch.isfinite(target)
                residuals.append(s_vox - torch.where(valid, target, torch.zeros_like(target)) * dr)
                masks.append(valid)
        cells = None
        if cell_voxels > 0:
            cells = (torch.cat(keys) if keys
                     else torch.zeros((0, 5), dtype=torch.int64, device=self.device))
        if not residuals:
            return (torch.zeros(0, device=self.device),
                    torch.zeros(0, dtype=torch.bool, device=self.device), cells)
        return torch.cat(residuals), torch.cat(masks), cells

    @staticmethod
    def multiplier_cells(residual, valid, keys, dr):
        """(cell mean residual, occupied cells) of a multiplier_pass: the
        mean over the valid points with |r| <= dr / 2 (those the update
        moves) sharing a key; NaN at the others."""
        return cell_means(residual, valid & (residual.abs() <= 0.5 * dr), keys)

    def multiplier_line(self, residual, valid, config, label, seconds=None, cell_mean=None,
                        cells=None):
        """The log line of a multiplier pass: points measured, |r| (spiral
        voxels) mean and median per family, mean |lambda| and the share at
        +-fiber_multiplier_max; with ``cell_mean`` (multiplier_cells) the
        occupied cells and, per family, the mean |cell-mean r| over the
        points in a cell."""
        bound = float(config['fiber_multiplier_max'])
        index = self.multiplier_index.long()
        vertical = self.vertical[index]
        lam = self.multiplier[index].abs()
        parts = [f'{int(valid.sum()):,} of {index.numel():,} points valid']
        if cell_mean is not None:
            parts.append(f'{cells:,} cells of {float(config["fiber_multiplier_cell_voxels"]):g} vx')
        for name, family in (('H', ~vertical), ('V', vertical)):
            if not bool(family.any()):
                continue
            r = residual[valid & family].abs()
            text = f'{name}: |r| ' + (f'mean {float(r.mean()):.3f} median {float(r.median()):.3f} vx'
                                      if r.numel() else 'n/a')
            if cell_mean is not None:
                mean = cell_mean[family]
                mean = mean[torch.isfinite(mean)].abs()
                text += ', cell-mean |r| ' + (f'mean {float(mean.mean()):.3f} vx'
                                              if mean.numel() else 'n/a')
            parts.append(f'{text}, mean |lambda| {float(lam[family].mean()):.4f}, '
                         f'{100 * float((lam[family] >= bound).float().mean()):.2f}% saturated')
        if seconds is not None:
            parts.append(f'{seconds:.2f}s')
        return f'fiber multipliers ({label}): ' + '; '.join(parts)

    def update_multipliers(self, transform, dr, config, iteration):
        """One full pass: lambda <- clamp(lambda + step * r / delta, +-max)
        at every valid carrying point with |r| <= dr / 2, lambda <- 0 at a
        valid one beyond (a changed sheet label: r moved by a whole turn);
        the others keep theirs. With fiber_multiplier_cell_voxels > 0, r is
        the point's cell mean (multiplier_cells). Records the targets
        measured against and logs the residuals the update used."""
        synchronize = self.device.type == 'cuda'
        if synchronize:
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        dr = dr.detach()
        cell_voxels = float(config['fiber_multiplier_cell_voxels'])
        residual, valid, keys = self.multiplier_pass(transform, dr, cell_voxels)
        drive, cell_mean, cells = residual, None, None
        if keys is not None:
            # NaN at the points it leaves out, all of which take the
            # torch.where branches below that ignore it.
            cell_mean, cells = self.multiplier_cells(residual, valid, keys, dr)
            drive = cell_mean
            del keys
        delta = float(config['fiber_huber_delta_turns']) * dr
        bound = float(config['fiber_multiplier_max'])
        index = self.multiplier_index.long()
        current = self.multiplier[index]
        updated = torch.clamp(current + float(config['fiber_multiplier_step']) * drive / delta,
                              -bound, bound)
        jumped = valid & (residual.abs() > 0.5 * dr)
        updated = torch.where(jumped, torch.zeros_like(updated), updated)
        self.multiplier[index] = torch.where(valid, updated, current)
        statistics = self.multiplier_statistics(residual, valid, current, dr, bound,
                                                cell_mean, iteration)
        if self.targets is not None:
            self.multiplier_targets = torch.where(
                torch.isfinite(self.targets), self.targets, self.multiplier_targets)
        self.multiplier_updates += 1
        self.multiplier_iteration = iteration
        if synchronize:
            torch.cuda.synchronize(self.device)
        line = self.multiplier_line(residual, valid, config, f'update {self.multiplier_updates}, '
                                    f'step {iteration}', time.perf_counter() - started,
                                    cell_mean=cell_mean, cells=cells)
        self.log(line + f'; {int(jumped.sum()):,} beyond half a turn reset; '
                 + self.multiplier_statistics_text(statistics))

    def multiplier_statistics(self, residual, valid, before, dr, bound, cell_mean, iteration):
        """The diagnostics of one update, appended to multiplier_history
        (dict, one entry per key of MULTIPLIER_HISTORY). Over the valid
        points: mean and median |r| (spiral voxels); over the carrying
        points, the share at +-bound after the update. Over the points the
        update moves (valid, |r| <= dr / 2) in this pass and the previous
        one: the Pearson correlation of r with the previous pass's r (NaN on
        the first update) and, with cells, of the cell-mean r with the
        previous cell-mean r (points in a cell both times; NaN without
        cells). Over the points the update moves whose lambda before it
        (``before``) is non-zero: corr(lambda, r) and the share where their
        signs agree. Keeps this pass's r, mask and cell means for the next
        update (the pass's device and dtype)."""
        moved = valid & (residual.abs() <= 0.5 * dr)
        stats = {'iteration': int(iteration), 'points': int(valid.sum())}
        r = residual[valid].abs()
        stats['mean_abs_residual'] = float(r.mean()) if r.numel() else float('nan')
        stats['median_abs_residual'] = float(r.median()) if r.numel() else float('nan')
        lam = self.multiplier[self.multiplier_index.long()]
        stats['saturated_fraction'] = (float((lam.abs() >= bound).float().mean())
                                       if lam.numel() else float('nan'))
        previous = self.multiplier_previous
        stats['persistent_points'] = 0
        stats['corr_residual_previous'] = stats['corr_cell_mean_previous'] = float('nan')
        if previous is not None:
            both = moved & previous['moved']
            stats['persistent_points'] = int(both.sum())
            stats['corr_residual_previous'] = pearson(residual[both],
                                                      previous['residual'][both])
            if cell_mean is not None and previous['cell_mean'] is not None:
                cells = torch.isfinite(cell_mean) & torch.isfinite(previous['cell_mean'])
                stats['corr_cell_mean_previous'] = pearson(cell_mean[cells],
                                                           previous['cell_mean'][cells])
        held = moved & (before != 0)
        stats['lambda_points'] = int(held.sum())
        stats['corr_lambda_residual'] = pearson(before[held], residual[held])
        stats['sign_agreement'] = (
            float((torch.sign(before[held]) == torch.sign(residual[held])).float().mean())
            if stats['lambda_points'] else float('nan'))
        self.multiplier_previous = {'residual': residual, 'moved': moved,
                                    'cell_mean': cell_mean}
        for key in MULTIPLIER_HISTORY:
            self.multiplier_history[key].append(stats[key])
        return stats

    @staticmethod
    def multiplier_statistics_text(stats):
        """The persistence part of an update's log line."""
        def value(x):
            return 'n/a' if x != x else f'{x:.3f}'
        text = (f'corr(r, previous r) {value(stats["corr_residual_previous"])} over '
                f'{stats["persistent_points"]:,}')
        if stats['corr_cell_mean_previous'] == stats['corr_cell_mean_previous']:
            text += f', cell-mean {value(stats["corr_cell_mean_previous"])}'
        agree = stats['sign_agreement']
        text += (f'; corr(lambda before, r) {value(stats["corr_lambda_residual"])}, signs agree '
                 + ('n/a' if agree != agree else f'{100 * agree:.1f}%')
                 + f' over {stats["lambda_points"]:,}')
        return text

    def _step_multipliers(self, transform, dr, config, iteration, dt_active, training):
        """Sync the multipliers with ``config``; on a training step in the
        DT phase run the update when fiber_multiplier_update_interval such
        steps have passed since the last one (or the start), then count this
        step. Steps outside the DT phase, and calls that are not training
        steps, neither count nor update."""
        self.sync_multipliers(config)
        if self.multiplier is None or not training or not dt_active:
            return
        if self.multiplier_dt_steps >= int(config['fiber_multiplier_update_interval']):
            self.update_multipliers(transform, dr, config, iteration)
            self.multiplier_dt_steps = 0
        self.multiplier_dt_steps += 1

    def multiplier_state(self):
        """The multipliers as CPU numpy, for saving (None when off): per
        eligible point (grouped by fiber in fiber_uuid order, fiber_point_count
        each) the multiplier, whether it carries one and its family."""
        if self.multiplier is None:
            return None
        return {
            'multiplier': self.multiplier.cpu().numpy(),
            'carrier': self.multiplier_carrier.cpu().numpy(),
            'vertical': self.vertical.cpu().numpy(),
            'fiber_point_count': np.asarray(self.fiber_point_count, dtype=np.int64),
            'fiber_uuid': np.asarray(self.fiber_uuid),
            'fiber_cc': np.asarray(self.fiber_cc, dtype=np.int64),
            'c0': np.array(self.c0, dtype=np.int64),
            'run_uuid': np.array(self.run_uuid or ''),
            'families': np.array(self.multiplier_families),
            'updates': np.array(self.multiplier_updates, dtype=np.int64),
            'last_update_iteration': np.array(
                -1 if self.multiplier_iteration is None else self.multiplier_iteration,
                dtype=np.int64),
            **{f'history_{key}': np.asarray(
                values, dtype=np.int64 if key in ('iteration', 'points', 'persistent_points',
                                                  'lambda_points') else np.float64)
               for key, values in self.multiplier_history.items()},
        }

    def loss(self, transform, dr, config, *, iteration, dt_active, generator=None,
             training=True):
        """The weighted-mean Huber error of the step's sampled points, in
        scroll voxels (an error of e turns is e * dr voxels). ``training``
        False (a preview or diagnostic evaluation) leaves the multiplier
        schedule alone: no update and no step counted; the current
        multipliers still apply to the value."""
        if dt_active and (self.targets is None or iteration - self.targets_iteration
                          >= max(1, int(config['fiber_dt_target_update_interval']))):
            self.refresh_targets(transform, dr, iteration)
        self._step_multipliers(transform, dr, config, iteration, dt_active, training)
        cc, index = self.points.sample(
            int(config['sample_count_fiber_ccs']),
            int(config['sample_count_points_per_fiber_cc']), generator,
            exponent=config['fiber_sampling_length_exponent'])
        barrier = self.vertical_barrier
        spiral, theta, n, rho, s_vox, stretch = self._evaluate_with_stretch(
            transform, dr, index, need_stretch=barrier)
        valid = accepted(rho)
        largest = self.cc_is_largest[cc]
        if dt_active:
            other_target = self.targets[cc]
            has_target = torch.isfinite(other_target)
        else:
            median, count = component_reference(
                cc, (s_vox / dr).detach(), valid, self.num_cc,
                self.vertical[index] if barrier else None, MIN_MEDIAN_SAMPLES)
            other_target = median[cc]
            has_target = count[cc] >= MIN_MEDIAN_SAMPLES
        valid = valid & (largest | has_target)
        # A point without a target gets a finite stand-in and weight 0: an
        # infinite or NaN target would turn its zero weight into NaN.
        target = torch.where(largest, torch.full_like(s_vox, float(self.c0)),
                             torch.where(has_target, other_target, torch.zeros_like(s_vox)))
        residual = s_vox - target * dr
        delta = float(config['fiber_huber_delta_turns']) * dr.detach()
        per_point = _huber_abs(residual, delta)
        recorded = per_point
        if self.multiplier is not None:
            # The augmented-Lagrangian term (zero where a point carries no
            # multiplier); before the DT phase only the largest component's
            # targets are the ones the multipliers were measured against.
            lam = self.multiplier[index]
            if not dt_active:
                lam = torch.where(largest, lam, torch.zeros_like(lam))
            per_point = per_point + lam * residual
        if barrier:
            # The point's distance behind its sheet, without the fixed offset.
            behind = residual + self.offset[index] * stretch if self.has_offsets else residual
            wall, far, outer = vertical_barrier_error(behind, stretch, dr.detach(), config)
            pull = float(config['fiber_vertical_barrier_pull_weight'])
            one_sided = (_huber_abs(wall, delta) + pull * _huber_abs(far, delta)
                         + (1.0 - pull) * _huber_abs(outer, delta))
            per_point = torch.where(self.vertical[index], one_sided, per_point)
            recorded = torch.where(self.vertical[index], one_sided, recorded)
        weight = valid.to(per_point.dtype)
        loss = (per_point * weight).sum() / weight.sum().clamp(min=1)
        if diagnostics_enabled():
            # The target radius: the point's own radius moved by the error
            # (the offset times its stretch is part of both).
            radius = (torch.linalg.norm(spiral[..., 1:], dim=-1) - residual).detach()
            display = torch.stack([spiral[..., 0], torch.sin(theta) * radius,
                                   torch.cos(theta) * radius], dim=-1).detach()
            record_loss_samples('fiber', spiral, recorded, valid, display_spiral_zyx=display)
        return loss

    # --- health metrics -----------------------------------------------------

    @torch.no_grad()
    def metrics(self, transform, dr, iteration):
        """The label health checks on a fixed-size sample drawn from the
        metrics' own generator: the rejected fraction (|rho| > RHO_MAX), the
        largest CC's mean |s - c0| (turns), its signed median and the share of
        it off by more than half a turn, and the label-step mismatch fraction of consecutive
        accepted pairs (n must step exactly where q does, at theta = 0). Fibers
        weigh alike here whatever fiber_sampling_length_exponent says, so the
        checks compare across settings."""
        generator = torch.Generator(device=self.device)
        generator.manual_seed(METRIC_SEED + int(iteration))
        cc, index = self.points.sample(METRIC_SAMPLES, 1, generator)
        _, _, _, rho, s_vox = self._evaluate(transform, dr, index)
        ok = accepted(rho)
        largest = self.cc_is_largest[cc] & ok
        signed = (s_vox / dr - self.c0)[largest]
        error = signed.abs()
        # Keys without a sample to measure are left out, never NaN.
        metrics = {'fiber_rejected_fraction': float(1.0 - ok.float().mean())}
        if error.numel():
            metrics.update({
                'fiber_largest_cc_median_offset': float(signed.median()),
                'fiber_largest_cc_mean_abs_offset': float(error.mean()),
                'fiber_largest_cc_off_fraction': float((error > 0.5).float().mean()),
            })
        if self.pairs.size:
            _, item = self.pairs.sample(METRIC_SAMPLES, 1, generator)
            first = self.pair_first[item]
            both = torch.cat([first, first + 1])
            _, theta, n, rho, _ = self._evaluate(transform, dr, both)
            half = first.numel()
            step = theta[half:] - theta[:half]
            k = (step < -math.pi).to(n.dtype) - (step > math.pi).to(n.dtype)
            pair_ok = accepted(rho[:half]) & accepted(rho[half:])
            mismatch = (n[half:] - n[:half] != k) & pair_ok
            count = int(pair_ok.sum())
            if count:
                metrics['fiber_label_step_pairs'] = count
                metrics['fiber_label_step_mismatch'] = float(mismatch.sum()) / count
        return metrics

    def metrics_lines(self, metrics, config, label):
        """The printed metrics line and any warnings."""
        parts = [f'rejected {100 * metrics["fiber_rejected_fraction"]:.2f}%']
        if 'fiber_largest_cc_mean_abs_offset' in metrics:
            parts.append(
                f'largest component mean |s - c0| = '
                f'{metrics["fiber_largest_cc_mean_abs_offset"]:.3f} turns (median s - c0 = '
                f'{metrics["fiber_largest_cc_median_offset"]:+.2f}), '
                f'{100 * metrics["fiber_largest_cc_off_fraction"]:.1f}% off by more than half a turn')
        if 'fiber_label_step_mismatch' in metrics:
            parts.append(
                f'label-step mismatch {100 * metrics["fiber_label_step_mismatch"]:.3f}% of '
                f'{metrics["fiber_label_step_pairs"]:,} pairs')
        lines = [f'fiber metrics ({label}): ' + '; '.join(parts)]
        if metrics['fiber_rejected_fraction'] > float(config['fiber_rejected_fraction_warn']):
            lines.append(
                f'WARNING: {100 * metrics["fiber_rejected_fraction"]:.2f}% of fiber points are '
                f'rejected (|rho| > {RHO_MAX}), above fiber_rejected_fraction_warn: the model\'s '
                'angle has drifted near half a turn from the raw angle there')
        if metrics.get('fiber_label_step_mismatch', 0.0) > float(
                config['fiber_label_step_mismatch_warn']):
            lines.append(
                f'WARNING: {100 * metrics["fiber_label_step_mismatch"]:.3f}% of consecutive fiber '
                'point pairs step their sheet label where Spiral\'s winding does not, above '
                'fiber_label_step_mismatch_warn: the model\'s angle has drifted past half a '
                'turn somewhere')
        return lines

    # --- winding-range and shell-index inference ----------------------------

    def range_windings(self, z_begin, z_end):
        """Spiral winding labels n0 + c0 of the largest CC's kept points in
        [z_begin, z_end) (int64), for winding-range and shell-index
        inference; the other CCs' labels have an arbitrary offset."""
        inside = self.point_largest & (self.point_z >= z_begin) & (self.point_z < z_end)
        return self.n0[inside] + self.c0

