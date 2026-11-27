"""Stage 1 of fiber pinning: remap a finished fit's gap table onto its fibers.

Loads a finished checkpoint and its fit inputs through FitContext exactly as a
resumed fit does (the checkpoint's resolved configuration, its pinned
object-store inputs, the same winding solve, seam offset c measured under the
step-0 transform, gauge c0, constraint cut and fiber CC loss), builds the
target gap table once from the largest component's fiber points of the
families --pin-families names (gap_pinning, no gradients), optionally after
resampling the fitted table onto a finer lattice (--gap-resolution), writes
it into the model and, in a NEW output
directory, saves the checkpoint (annotated 'gap_pinning') and runs the
end-of-stage outputs (fiber satisfaction pass, mesh export;
FitContext.write_final_outputs). No optimizer step is taken.

Pins: points of the largest component whose phase is accepted (|rho| <=
0.4), whose canonical sheet k = n + c0 the table can move (1 <= k <= G - 1,
G the gap count) and that lie within --reject-turns of the current fit
(default 0.5; 'inf' pins every point at its absolute label). A V pin asks
its sheet for its intermediate radius less the loss's vertical-fiber offset
carried into intermediate space (gap_pinning.offset_pin_radius), so pinning
drives the loss's own s to c0 for both families. --suppress-v-near-h drops
V pins whose nearest grid node lies within that many nodes of an H pin's
nearest node (0: the same node).
--holdout-fraction withholds whole fibers of each pinned family (seeded) and
reports them per family. Every table is also given on the core sheets
(--core-sheets, default 6..70): a point counts there when its own sheet
label is in the range; a fiber's core figures use its core points only, and
a fiber without one is left out.

Writes pinning_report.json beside the checkpoint: pin counts (rejected,
suppressed, held out, used per family); how each family's pin residual
matches the loss's dr (s - c0) and the signed residuals per band of core
sheets; the resample's change (when --gap-resolution); the within-lattice-cell
scatter floor of the H residuals and where the points beyond half a turn lie
(per sheet, z band and fiber); the target build (clamp and conflict
measures) and per-write errors and residuals; the before/after |s - c0|
distributions (all, H, V, within/beyond half a turn before pinning, pinned,
held out; all sheets and core); fiber metrics (points within T, fibers with
every point within T, point-weighted; all sheets, core, held out per
family); the change of V points by distance to the nearest H pin; gap
statistics; a fixed-sample symmetric Dirichlet value; transform round-trip
checks; the satisfaction pass before and after; and the saved checkpoint's
resume preflight.

Example:

  python pin_gap_table.py --checkpoint RUN/checkpoint_fitted.ckpt \\
      --inputs spiral-inputs.json --cache CACHE --out-dir NEW_RUN_DIR
"""
import argparse
import dataclasses
import json
import math
import os
import resource
import sys
import time

import numpy as np
import torch

from checkpoint_io import load_checkpoint_cpu
from checkpoint_migrations import tolerate_checkpoint_config
from config import Config, FitConfig
from fiber_cc_loss import CHUNK, accepted, branch_target, vertical_radial_offset
from gap_pinning import (PinTableSettings, StripGeometry, as_float64, cell_distance,
                         containing_winding, near_cells, offset_pin_radius, pin_gap_table,
                         pin_radii, resample_gap_table, strip_gaps, work_device)
from sample_spiral import get_radial_normal_stretch, get_theta_and_radii
from tracks import _transform_shape_bucketed

THRESHOLDS = (0.05, 0.1, 0.25, 0.5)


def parse_turns(text):
    if str(text).lower() in ('none', 'inf', 'off'):
        return math.inf
    return float(text)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--inputs', required=True, help='input manifest of the fit')
    parser.add_argument('--cache', required=True)
    parser.add_argument('--object-store', default=None,
                        help="default: the checkpoint's object_store_location")
    parser.add_argument('--out-dir', required=True, help='new output directory (must not exist)')
    parser.add_argument('--run-tag', default='hpin')
    parser.add_argument('--reject-turns', type=parse_turns, default=0.5,
                        help='exclude pins farther than this from the current fit (turns; '
                             "'inf'/'none' pins every point at its absolute label)")
    parser.add_argument('--holdout-fraction', type=float, default=0.0)
    parser.add_argument('--holdout-seed', type=int, default=0)
    parser.add_argument('--iterations', type=int, default=3,
                        help='writes toward the fixed target (the table is built once)')
    parser.add_argument('--theta-nodes', type=int, default=0,
                        help='nodes per turn (0: the largest per-winding logit count)')
    parser.add_argument('--fill-theta-voxels', type=float, default=16.0)
    parser.add_argument('--fill-z-voxels', type=float, default=48.0)
    parser.add_argument('--fill-passes', type=int, default=2)
    parser.add_argument('--max-fill-turns', type=float, default=0.25)
    parser.add_argument('--confidence-scale', type=float, default=1.0)
    parser.add_argument('--anchor-stiffness', type=float, default=100.0)
    parser.add_argument('--min-gap-eps', type=float, default=1e-3)
    parser.add_argument('--dirichlet-points', type=int, default=400_000)
    parser.add_argument('--no-export', action='store_true',
                        help='save the checkpoint and run the fiber satisfaction pass only')
    parser.add_argument('--pin-families', choices=('H', 'V', 'HV'), default='H')
    parser.add_argument('--suppress-v-near-h', default='0',
                        help="drop V pins whose nearest grid node (theta node, z row) lies "
                             "within this many nodes (Chebyshev) of an H pin's nearest node; 0 "
                             "means the same nearest node (the splat itself spreads a pin "
                             "bilinearly over four nodes); 'off' keeps every V pin")
    parser.add_argument('--gap-resolution', type=int, default=0,
                        help='resample the fitted gap table onto a lattice of this spacing '
                             '(voxels) before pinning (0: keep the checkpoint\'s). Lossy: exact '
                             'at the new strip pixels only, with errors between them adding up '
                             'outward (on the 0332 fibers-only fit, mean 0.24 / p99 1.8 / max '
                             '13 voxels of winding radius at 12; the satisfaction pass drops '
                             'about 0.5 points); the z rows do not nest (num_z is set by the '
                             'spacing); the gap logits\' optimizer moments are dropped')
    parser.add_argument('--core-sheets', type=int, nargs=2, default=(6, 70), metavar=('LO', 'HI'))
    return parser


def parse_suppression(text):
    return None if str(text).lower() == 'off' else int(text)


def settings_from_args(args, max_num_by_winding, pin_spacing_voxels):
    return PinTableSettings(
        theta_nodes=args.theta_nodes or int(max_num_by_winding),
        fill_theta_voxels=args.fill_theta_voxels, fill_z_voxels=args.fill_z_voxels,
        fill_passes=args.fill_passes, max_fill_turns=args.max_fill_turns,
        pin_spacing_voxels=float(pin_spacing_voxels),
        confidence_scale=args.confidence_scale, anchor_stiffness=args.anchor_stiffness,
        min_gap_eps=args.min_gap_eps)


def peak_rss_gib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # bytes on macOS, KiB on Linux
    return rss / 2**30 if sys.platform == 'darwin' else rss / 2**20


def distance_stats(distance, ok, dr):
    """|s - c0| (turns) summary over the accepted points of a group."""
    d = as_float64(distance[ok])
    out = {'points': int(distance.numel()), 'accepted': int(d.numel())}
    if not d.numel():
        return out
    out.update({
        'mean_turns': float(d.mean()), 'median_turns': float(d.median()),
        'mean_voxels': float(d.mean() * dr), 'median_voxels': float(d.median() * dr),
    })
    for t in THRESHOLDS:
        out[f'within_{t}'] = float((d <= t).double().mean())
    return out


def gap_stats(gap_expander, dr):
    """Gaps the transform reads at strip pixels of usable gaps (0..G-2,
    pixel 0 excluded)."""
    geom = StripGeometry(gap_expander, int(gap_expander.params.num_by_winding.max()))
    j, _ = geom.pixel_theta()
    usable = (j <= geom.G - 2)
    usable[0] = False
    gaps = as_float64(strip_gaps(gap_expander))
    g = gaps[:, usable.to(gaps.device)].flatten()
    floor = gap_expander.min_gap + 0.01
    return {'count': int(g.numel()), 'min': float(g.min()), 'median': float(g.median()),
            'max': float(g.max()), 'mean': float(g.mean()),
            'fraction_at_floor': float((g <= floor).double().mean()),
            'fraction_above_2dr': float((g > 2 * dr).double().mean())}


def lattice_cell_scatter(gap_expander, sheet, theta, z, residual):
    """The within-cell scatter floor of pin residuals: cell = one lattice
    node's footprint on one sheet (z row x the angular pixel of gap k - 1,
    which sets R_k). Mean |residual - cell mean| over pins in cells with two
    or more pins, and over all pins; pooled std."""
    params = gap_expander.params
    geom = StripGeometry(gap_expander, int(params.num_by_winding.max()))
    sheet = sheet.to(geom.work).long()
    nbw = params.num_by_winding.to(geom.work)
    pixels = nbw[(sheet - 1).clamp(0, len(nbw) - 1)]
    tcell = (as_float64(theta).to(geom.work) / (2 * math.pi) * pixels).round().long() % pixels
    zcell = geom.z_to_row(z).round().long()
    cell = (sheet * 1_000_000 + tcell) * 10_000 + zcell
    _, inverse, counts = torch.unique(cell, return_inverse=True, return_counts=True)
    v = as_float64(residual).to(cell.device)
    mean = torch.zeros(len(counts), dtype=v.dtype, device=v.device).index_add_(0, inverse, v) / counts
    deviation = (v - mean[inverse]).abs()
    multi = counts[inverse] >= 2
    return {'cells': int(len(counts)), 'pins': int(v.numel()), 'pins_in_multi': int(multi.sum()),
            'mean_abs_dev_multi': float(deviation[multi].mean()),
            'pooled_std_multi': float((deviation[multi] ** 2).mean().sqrt()),
            'mean_abs_dev_all': float(deviation.mean()),
            'mean_abs_residual_all': float(v.abs().mean())}


def far_pin_distribution(sheet, scroll_z, fiber, far, considered):
    """Where the points beyond half a turn lie: per sheet and per 500-voxel
    z band (count and fraction of the considered points there), and per
    fiber, how many with any far point are entirely or partly far."""
    def histogram(keys, width):
        keys = (keys // width).long()
        out = {}
        for key in torch.unique(keys[considered]).tolist():
            here = considered & (keys == key)
            out[str(key * width)] = [int((here & far).sum()), float((here & far).sum() / here.sum())]
        return out
    fibers_any = torch.unique(fiber[far])
    point_fiber = fiber[considered]
    total = torch.bincount(point_fiber, minlength=int(fiber.max()) + 1)
    far_count = torch.bincount(fiber[far], minlength=int(fiber.max()) + 1)
    entire = int(((far_count == total) & (far_count > 0)).sum())
    return {'by_sheet': histogram(sheet, 1), 'by_z': histogram(scroll_z.round(), 500),
            'fibers_with_far_points': int(fibers_any.numel()),
            'fibers_entirely_far': entire,
            'fibers_partly_far': int(fibers_any.numel()) - entire,
            'far_points_in_entirely_far_fibers': int(far[torch.isin(
                fiber, torch.nonzero((far_count == total) & (far_count > 0)).squeeze(-1))].sum())}


def dirichlet(ctx, transform, dr, points, seed=0x5D1):
    from losses import get_symmetric_dirichlet_loss
    values = []
    chunk = 50_000
    with torch.random.fork_rng(devices=[ctx.device] if ctx.device.type == 'cuda' else []):
        torch.manual_seed(seed)
        with torch.no_grad():
            for _ in range(max(1, points // chunk)):
                values.append(float(get_symmetric_dirichlet_loss(
                    transform, dr, ctx.shell_outer_winding_idx, chunk, cfg=ctx.config,
                    z_begin=ctx.z_begin, z_end=ctx.z_end)))
    return float(np.mean(values))


def round_trip(transform, zyx):
    with torch.no_grad():
        errors = []
        for begin in range(0, len(zyx), CHUNK):
            part = zyx[begin:begin + CHUNK]
            back = transform.inv(transform(part))
            errors.append((back - part).norm(dim=-1))
        e = as_float64(torch.cat(errors))
    return {'points': int(e.numel()), 'mean': float(e.mean()), 'max': float(e.max()),
            'p99': float(torch.kthvalue(e, max(1, math.ceil(0.99 * e.numel()))).values)}


def print_table(title, before, after):
    print(title)
    print(f'  {"group":<30}{"accepted":>10}{"mean t":>9}{"med t":>8}{"mean vx":>9}{"med vx":>8}'
          + ''.join(f'{"<=" + str(t):>8}' for t in THRESHOLDS))
    for name in before:
        for label, row in (('before', before[name]), ('after', after[name])):
            if 'mean_turns' not in row:
                print(f'  {name + " " + label:<30}{row["accepted"]:>10,}')
                continue
            print(f'  {name + " " + label:<30}{row["accepted"]:>10,}{row["mean_turns"]:>9.4f}'
                  f'{row["median_turns"]:>8.4f}{row["mean_voxels"]:>9.3f}{row["median_voxels"]:>8.3f}'
                  + ''.join(f'{100 * row[f"within_{t}"]:>7.2f}%' for t in THRESHOLDS))


def refuse(parser, args, checkpoint):
    """The refusals checked before anything is loaded: an output directory
    that is not new, and a checkpoint short of its horizon."""
    if os.path.exists(args.out_dir) and os.listdir(args.out_dir):
        parser.error(f'--out-dir {args.out_dir} exists and is not empty')
    if os.path.realpath(args.out_dir) == os.path.realpath(os.path.dirname(args.checkpoint)):
        parser.error('--out-dir must differ from the checkpoint directory')
    remaining = (int(checkpoint['resolved_config']['optimizer_num_training_steps'])
                 - int(checkpoint['completed_iterations']))
    if remaining != 0:
        parser.error(f'the checkpoint is {remaining} steps short of its horizon; stage 1 '
                     'remaps finished fits only')


def fiber_metrics(distance, ok, fiber, mask):
    """Over the points in ``mask``: the fraction within T turns (accepted
    and |s - c0| <= T), the fraction of fibers with every masked point within
    T, and the masked points of those fibers as a fraction of all masked
    points (point-weighted), for T in THRESHOLDS. At T = 0.5 these are the
    fiber satisfaction pass's three largest-component figures."""
    f = fiber[mask].to(work_device(fiber.device))
    out = {'points': int(f.numel())}
    if not f.numel():
        return out
    total = torch.bincount(f, minlength=int(fiber.max()) + 1)
    present = total > 0
    out['fibers'] = int(present.sum())
    for t in THRESHOLDS:
        good = as_float64((ok & (distance <= t))[mask]).to(f.device)
        good_count = torch.bincount(f, weights=good, minlength=total.numel())
        all_good = present & (good_count.round().long() == total)
        out[f'points_within_{t}'] = float(good.mean())
        out[f'fibers_all_within_{t}'] = float(all_good.sum() / present.sum())
        out[f'point_weighted_all_within_{t}'] = float(total[all_good].sum() / total.sum())
    return out


def collect_points(ctx):
    """Every largest-component point (both families) under the loaded fit:
    the loss's s and acceptance, family, fiber, and its intermediate-space
    theta, z, radius, phase rho and canonical sheet k = n + c0; for V points
    the normal stretch and the pin radius with the
    loss's vertical offset applied (offset_pin_radius, with the full
    transform's normal stretch the loss itself uses)."""
    loss, model, device = ctx.fiber_cc_loss, ctx.spiral_and_transform, ctx.device
    dr = model.get_dr_per_winding().detach()
    transform = model.get_slice_to_spiral_transform()
    index = torch.nonzero(torch.as_tensor(loss.point_largest, device=device)).squeeze(-1)
    s, ok = loss.evaluate_points(transform, dr, index)
    point_count = torch.as_tensor(loss.fiber_point_count, device=device)
    fiber = torch.repeat_interleave(torch.arange(len(point_count), device=device),
                                    point_count)[index]
    gap_expander, to_intermediate = model.get_slice_to_intermediate_transform()
    parts = {k: [] for k in ('theta', 'z', 'r', 'rho', 'sheet', 'winding')}
    consistency = 0.0
    with torch.no_grad():
        for begin in range(0, index.numel(), CHUNK):
            sel = index[begin:begin + CHUNK]
            inter = _transform_shape_bucketed(to_intermediate, loss.zyx[sel])
            theta, radius, _ = get_theta_and_radii(inter[..., 1:], dr)
            n, rho = branch_target(loss.w_s[sel], theta)
            if begin == 0:
                consistency = float((gap_expander.inv(inter) - transform(loss.zyx[sel])).abs().max())
            for key, value in (('theta', theta), ('z', inter[..., 0]), ('r', radius),
                               ('rho', rho), ('sheet', (n + loss.c0).long()),
                               ('winding', containing_winding(gap_expander, inter))):
                parts[key].append(value)
    points = {k: torch.cat(v) for k, v in parts.items()}
    vertical = loss.vertical[index]
    offset = vertical_radial_offset(ctx.config)
    r_pin = points['r'].clone()
    stretch = torch.zeros_like(points['r'])
    if offset and bool(vertical.any()):
        v = torch.nonzero(vertical).squeeze(-1)
        stretch[v] = get_radial_normal_stretch(transform, loss.zyx[index[v]], device=device)
        # The gap of the winding holding the point (its bracket in the
        # gap expander's inverse), which the loss's stretch carries.
        winding = points['winding'][v]
        theta, z = points['theta'][v], points['z'][v]
        gap = (pin_radii(gap_expander, theta, z, winding + 1)
               - pin_radii(gap_expander, theta, z, winding))
        r_pin[v] = offset_pin_radius(points['r'][v], offset, stretch[v], gap, dr)
    points.update({
        'index': index, 's': s, 'ok': ok, 'fiber': fiber, 'vertical': vertical,
        'stretch': stretch, 'offset': offset, 'scroll_z': loss.zyx[index, 0],
        'r_pin': r_pin, 'split_check': consistency,
    })
    return points


def residual_agreement(gap_expander, points, c0, dr):
    """Per family, the pin residual (r_pin - R_k) against dr (s - c0) on
    accepted points within half a turn: correlation, least-squares slope
    and the mean and median of each."""
    residual = points['r_pin'] - pin_radii(gap_expander, points['theta'], points['z'],
                                           points['sheet'])
    loss_side = (points['s'] - c0) * dr
    out = {}
    for name, family in (('H', ~points['vertical']), ('V', points['vertical'])):
        m = family & points['ok'] & ((points['s'] - c0).abs() <= 0.5)
        if not bool(m.any()):
            continue
        a, b = as_float64(residual[m]), as_float64(loss_side[m])
        out[name] = {'points': int(m.sum()), 'corr': float(torch.corrcoef(torch.stack([a, b]))[0, 1]),
                     'slope_residual_on_loss': float((a * b).sum() / (b * b).sum()),
                     'mean_residual': float(a.mean()), 'mean_loss_voxels': float(b.mean()),
                     'median_residual': float(a.median()), 'median_loss_voxels': float(b.median())}
    return out, residual


def signed_by_band(points, c0, dr, core, band=10):
    """Mean and median signed dr (s - c0) (V with the loss's offset) per
    family on core points within half a turn, overall and per band of
    ``band`` sheets."""
    signed = (points['s'] - c0) * dr
    good = points['ok'] & ((points['s'] - c0).abs() <= 0.5) & core
    out = {}
    lo = int(points['sheet'][core].min()) if bool(core.any()) else 0
    for name, family in (('H', ~points['vertical']), ('V', points['vertical'])):
        m = good & family
        rows = {'all': [int(m.sum()), float(signed[m].mean()), float(signed[m].median())]}
        for start in range(lo, int(points['sheet'][core].max()) + 1, band):
            b = m & (points['sheet'] >= start) & (points['sheet'] < start + band)
            if bool(b.any()):
                rows[f'{start}-{start + band - 1}'] = [int(b.sum()), float(signed[b].mean()),
                                                       float(signed[b].median())]
        out[name] = rows
    return out


def swap_gap_lattice(ctx, resolution):
    """Replace the model's gap-expander parameters by a lattice of spacing
    ``resolution`` carrying the fitted radius field (resample_gap_table),
    keep the optimizer consistent (the new logits replace the old in their
    group, without moments) and record the resolution in the configuration
    the checkpoint stores. Returns the resample report."""
    model = ctx.spiral_and_transform
    reference, _ = model.get_slice_to_intermediate_transform()
    old = model.gap_expander_params
    new = model.make_gap_expander_params(resolution).to(ctx.device)
    model.gap_expander_params = new
    for group in ctx.optimiser.param_groups:
        group['params'] = [new.logits if p is old.logits else p for p in group['params']]
    ctx.optimiser.state.pop(old.logits, None)
    ctx.gap_expander_params = list(new.parameters())
    ctx.dist_grad_params = list(model.parameters())
    ctx.dist_grad_named = list(model.named_parameters())
    ctx.config.update({'model_gap_expander_logit_resolution': resolution})
    started = time.perf_counter()
    resampled = model.get_slice_to_intermediate_transform()[0]
    change = resample_gap_table(reference, resampled, new.logits)
    ctx.slice_to_spiral_transform = model.get_slice_to_spiral_transform()
    return {'from_shape': list(old.logits.shape), 'to_shape': list(new.logits.shape),
            'seconds': time.perf_counter() - started,
            'radius_change_at_nodes': summary_of(change),
            'radius_change_at_random_points': random_radius_change(reference, resampled)}


def summary_of(change):
    a = as_float64(change).abs().flatten()
    return {'points': int(a.numel()), 'mean': float(a.mean()), 'max': float(a.max()),
            'p99': float(torch.kthvalue(a, max(1, math.ceil(0.99 * a.numel()))).values)}


def random_radius_change(reference, resampled, count=1_000_000, seed=11):
    """|R_k| change between two gap expanders at a seeded uniform sample of
    (sheet 1..G-1, theta, z over the lattice's z range)."""
    generator = torch.Generator().manual_seed(seed)
    G = len(reference.params.num_by_winding)
    device = reference.params.logits.device
    sheet = torch.randint(1, G, (count,), generator=generator).to(device)
    theta = (torch.rand(count, generator=generator) * 2 * math.pi).to(device)
    low, high = float(reference.min_z), float(reference.max_z)
    z = (low + torch.rand(count, generator=generator) * (high - low)).to(device)
    reference._pinned_scaled_logits = None
    return summary_of(pin_radii(resampled, theta, z, sheet) - pin_radii(reference, theta, z, sheet))


def triton_agreement(gap_expander, points, count=200_000):
    """Max |difference| between the Triton and the torch gap-expander paths
    (forward and inverse) on a sample of intermediate points; None without
    Triton."""
    pick = torch.arange(0, points['r'].numel(), max(1, points['r'].numel() // count),
                        device=points['r'].device)
    theta, z, r = points['theta'][pick], points['z'][pick], points['r'][pick]
    inter = torch.stack([z, torch.sin(theta) * r, torch.cos(theta) * r], dim=-1)
    with torch.no_grad():
        if not gap_expander._use_triton(inter, gap_expander.dr_per_winding):
            return None
        triton_inv = gap_expander.inv(inter)
        triton_fwd = gap_expander(triton_inv)
        gap_expander._use_triton = lambda *_: False
        torch_inv = gap_expander.inv(inter)
        torch_fwd = gap_expander(triton_inv)
        del gap_expander._use_triton
    return {'points': int(pick.numel()),
            'inverse_max_abs_diff': float((triton_inv - torch_inv).abs().max()),
            'forward_max_abs_diff': float((triton_fwd - torch_fwd).abs().max())}


def v_change_by_h_distance(geom, points, used_h, c0, dr, core, before_s, after_s, max_cells=16):
    """V points (core, accepted before and after) binned by the Chebyshev
    distance in grid cells from their cell to the nearest H pin's cell on
    the unrolled strip: count and mean |s - c0| and signed (s - c0) before
    and after, in voxels."""
    u = lambda m: as_float64(points['sheet'][m]) + as_float64(points['theta'][m]) / (2 * math.pi)  # noqa: E731
    v = points['vertical'] & core & points['ok']
    distance = cell_distance(geom, u(used_h), points['z'][used_h], u(v), points['z'][v], max_cells)
    distance = distance.to(before_s.device)
    out = {}
    for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 17)):
        m = (distance >= lo) & (distance <= hi)
        if not bool(m.any()):
            continue
        b = (before_s[v][m] - c0) * dr
        a = (after_s[v][m] - c0) * dr
        out[f'{lo}-{hi}' if hi < 17 else '>16'] = {
            'points': int(m.sum()), 'abs_before': float(b.abs().mean()),
            'abs_after': float(a.abs().mean()), 'signed_before': float(b.mean()),
            'signed_after': float(a.mean())}
    return out


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    suppression = parse_suppression(args.suppress_v_near_h)
    checkpoint, _ = tolerate_checkpoint_config(load_checkpoint_cpu(args.checkpoint))
    refuse(parser, args, checkpoint)

    from dataclasses import replace
    from fit_session import load_input_manifest
    from fit_spiral import FitContext

    started = time.perf_counter()
    config = Config().as_dict()
    config.update(checkpoint['resolved_config'])
    if args.object_store:
        config['object_store_location'] = args.object_store
    del checkpoint
    scroll_spec, input_paths = load_input_manifest(args.inputs, cache_directory=args.cache)
    input_paths = replace(input_paths, cache_directory=args.cache)
    ctx = FitContext(FitConfig(config), scroll=scroll_spec, paths=input_paths,
                     resume_path=args.checkpoint, run_dir=args.out_dir, run_tag=args.run_tag,
                     cache_dir=args.cache)
    ctx.check_cuda_ready()
    ctx.load_host_inputs()
    ctx.prepare_output()
    ctx.build_device_state()
    if ctx.num_training_steps != ctx.start_iteration:
        raise SystemExit('the resumed fit has training steps left; stage 1 takes none')
    loss = ctx.fiber_cc_loss
    model = ctx.spiral_and_transform
    solve = ctx.fiber_solve
    device = ctx.device
    c0 = loss.c0
    print(f'loaded in {time.perf_counter() - started:.0f}s: c = {solve.c:.4f} turns, '
          f'c0 = {c0}, {loss.num_cc:,} components, largest '
          f'{int(loss.cc_fiber_count[loss.largest_local]):,} fibers')

    report = {'args': {k: (v if not (isinstance(v, float) and math.isinf(v)) else 'inf')
                       for k, v in vars(args).items()},
              'c': float(solve.c), 'c0': int(c0), 'components': int(loss.num_cc),
              'largest_fibers': int(loss.cc_fiber_count[loss.largest_local])}
    report['satisfaction_reference'] = ctx._fiber_satisfaction('prepin')

    dr = model.get_dr_per_winding().detach()
    drf = float(dr)
    lo, hi = args.core_sheets

    # The loaded fit: points, pin radii, and how the pin residual matches the loss.
    points = collect_points(ctx)
    core = (points['sheet'] >= lo) & (points['sheet'] <= hi)
    vertical, fiber = points['vertical'], points['fiber']
    print(f'intermediate split check: |gap_expander.inv(intermediate) - transform| max '
          f'{points["split_check"]:.2e} voxels; V offset {points["offset"]} voxels')
    gap_expander, _ = model.get_slice_to_intermediate_transform()
    report['residual_agreement'], _ = residual_agreement(gap_expander, points, c0, drf)
    report['signed_by_band_core'] = signed_by_band(points, c0, drf, core)
    print(f'pin residual vs dr (s - c0): {report["residual_agreement"]}')
    print(f'signed dr (s - c0) on core sheets, [points, mean, median] per band: '
          f'{report["signed_by_band_core"]}')
    reference_s, reference_ok = points['s'], points['ok']

    # Optional finer lattice, resampled before pinning.
    if args.gap_resolution and args.gap_resolution != ctx.config['model_gap_expander_logit_resolution']:
        report['resample'] = swap_gap_lattice(ctx, args.gap_resolution)
        resampled = collect_points(ctx)
        report['resample']['triton_vs_torch'] = triton_agreement(
            model.get_slice_to_intermediate_transform()[0], resampled)
        report['resample']['s_change_max_turns'] = float((resampled['s'] - points['s']).abs().max())
        report['resample']['satisfaction'] = ctx._fiber_satisfaction('resampled')
        print(f'resampled the gap table to {args.gap_resolution} voxels: {report["resample"]}')
        points = resampled
        core = (points['sheet'] >= lo) & (points['sheet'] <= hi)
        vertical, fiber = points['vertical'], points['fiber']

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    build_started = time.perf_counter()
    transform = model.get_slice_to_spiral_transform()
    gap_expander, _ = model.get_slice_to_intermediate_transform()
    G = len(model.gap_expander_params.num_by_winding)
    s_before, ok_before = points['s'], points['ok']
    dist_before = (s_before - c0).abs()

    # Holdout: whole fibers of each pinned family.
    families = {'H': ~vertical, 'V': vertical}
    pinned_family = torch.zeros_like(vertical)
    for name in args.pin_families:
        pinned_family |= families[name]
    rng = np.random.default_rng(args.holdout_seed)
    holdout = torch.zeros_like(vertical)
    holdout_counts = {}
    for name in args.pin_families:
        candidates = torch.unique(fiber[families[name]]).cpu().numpy()
        count = int(round(args.holdout_fraction * len(candidates)))
        chosen = (np.sort(rng.choice(candidates, size=count, replace=False)) if count
                  else np.zeros(0, np.int64))
        held_fibers = torch.isin(fiber, torch.as_tensor(chosen, device=device, dtype=torch.long))
        holdout |= held_fibers & families[name]
        holdout_counts[name] = {'fibers': count, 'points': int((held_fibers & families[name]).sum())}

    phase_ok = accepted(points['rho'])
    in_range = (points['sheet'] >= 1) & (points['sheet'] <= G - 1)
    within = dist_before <= args.reject_turns
    candidate = pinned_family & ~holdout
    pinnable = phase_ok & within & in_range
    used = candidate & pinnable
    settings = settings_from_args(args, model.gap_expander_params.num_by_winding.max(),
                                  ctx.config['fiber_min_point_spacing'])
    geom = StripGeometry(gap_expander, settings.theta_nodes)
    u_all = as_float64(points['sheet']) + as_float64(points['theta']) / (2 * math.pi)
    used_h = used & ~vertical
    suppressed = torch.zeros_like(used)
    if 'V' in args.pin_families and 'H' in args.pin_families and suppression is not None:
        v_used = used & vertical
        near = near_cells(geom, u_all[used_h], points['z'][used_h], u_all[v_used],
                          points['z'][v_used], suppression).to(device)
        suppressed[torch.nonzero(v_used).squeeze(-1)[near]] = True
        used = used & ~suppressed
    counts = {
        'largest_points': int(points['r'].numel()), 'families': args.pin_families,
        'holdout': holdout_counts,
        'rejected_rho': int((candidate & ~phase_ok).sum()),
        'rejected_distance': int((candidate & phase_ok & ~within).sum()),
        'rejected_sheet_range': int((candidate & phase_ok & within & ~in_range).sum()),
        'suppressed_v_near_h': int(suppressed.sum()),
        'used_h': int((used & ~vertical).sum()), 'used_v': int((used & vertical).sum()),
        'G': G, 'sheet_min': int(points['sheet'].min()), 'sheet_max': int(points['sheet'].max()),
    }
    report['pins'] = counts
    print('pins: ' + ', '.join(f'{k} {v}' for k, v in counts.items()))

    h_near = ~vertical & phase_ok & in_range & (dist_before <= 0.5)
    residual_old = points['r'] - pin_radii(gap_expander, points['theta'], points['z'],
                                           points['sheet'])
    report['lattice_cell_scatter_h'] = lattice_cell_scatter(
        gap_expander, points['sheet'][h_near], points['theta'][h_near], points['z'][h_near],
        residual_old[h_near])
    report['beyond_half_turn'] = {}
    for name, family in (('H', ~vertical), ('V', vertical)):
        considered = phase_ok & in_range & family
        report['beyond_half_turn'][name] = far_pin_distribution(
            points['sheet'], points['scroll_z'], fiber, considered & (dist_before > 0.5),
            considered)
        far = report['beyond_half_turn'][name]
        print(f'{name} points beyond half a turn: {far["fibers_with_far_points"]:,} fibers, '
              f'{far["fibers_entirely_far"]:,} entirely beyond, {far["fibers_partly_far"]:,} partly')

    def pin_set(mask):
        return {'theta': points['theta'][mask], 'z': points['z'][mask],
                'r': points['r_pin'][mask], 'sheet': points['sheet'][mask]}

    pins = pin_set(used)
    held = pin_set(holdout & pinnable)
    report['settings'] = dataclasses.asdict(settings)
    gap_before = gap_stats(gap_expander, drf)

    def make_gap_expander():
        return model.get_slice_to_intermediate_transform()[0]

    report['table'] = pin_gap_table(make_gap_expander, model.gap_expander_params.logits, pins,
                                    settings, args.iterations, holdout=held)
    build_seconds = time.perf_counter() - build_started
    report['build'] = {
        'seconds': build_seconds,
        'peak_cuda_allocated_gib': (torch.cuda.max_memory_allocated() / 2**30
                                    if device.type == 'cuda' else None),
        'peak_rss_gib': peak_rss_gib(),
    }
    print(f'build: {build_seconds:.1f}s, peak CUDA allocated '
          f'{report["build"]["peak_cuda_allocated_gib"]}, peak RSS '
          f'{report["build"]["peak_rss_gib"]:.2f} GiB')

    # After: the model's transform with the new logits (no stale caches).
    ctx.slice_to_spiral_transform = model.get_slice_to_spiral_transform()
    transform_after = ctx.slice_to_spiral_transform
    s_after, ok_after = loss.evaluate_points(transform_after, dr, points['index'])
    dist_after = (s_after - c0).abs()
    gap_after = gap_stats(make_gap_expander(), drf)
    report['gaps'] = {'before': gap_before, 'after': gap_after}
    print(f'gaps before: {gap_before}\ngaps after:  {gap_after}')

    near = dist_before <= 0.5
    every = torch.ones_like(vertical)
    groups = {}
    for scope, scope_mask in (('', every), ('core ', core)):
        for name, family in (('all', every), ('H', ~vertical), ('V', vertical)):
            m = scope_mask & family
            groups[f'{scope}{name}'] = m
            if name != 'all':
                groups[f'{scope}{name} within 0.5'] = m & near
                groups[f'{scope}{name} beyond 0.5'] = m & ~near
                groups[f'{scope}{name} pinned'] = m & used
                if bool((m & holdout).any()):
                    groups[f'{scope}{name} holdout'] = m & holdout
    before = {k: distance_stats(dist_before[m], ok_before[m], drf) for k, m in groups.items()}
    after = {k: distance_stats(dist_after[m], ok_after[m], drf) for k, m in groups.items()}
    report['distance'] = {'before': before, 'after': after}
    if 'resample' in report:
        report['distance']['reference'] = {
            k: distance_stats((reference_s - c0).abs()[m], reference_ok[m], drf)
            for k, m in groups.items()}
        print_table('reference (before the resample) vs resampled', report['distance']['reference'],
                    before)
    print_table('largest component |s - c0| (turns / fit voxels; % within)', before, after)

    report['fiber_metrics'] = {}
    for name, m in (('all sheets', every), ('core', core)):
        report['fiber_metrics'][name] = {
            'reference': fiber_metrics((reference_s - c0).abs(), reference_ok, fiber, m),
            'before': fiber_metrics(dist_before, ok_before, fiber, m),
            'after': fiber_metrics(dist_after, ok_after, fiber, m)}
        if bool(holdout.any()):
            for fam, fam_mask in (('H', ~vertical), ('V', vertical)):
                hm = m & holdout & fam_mask
                if bool(hm.any()):
                    report['fiber_metrics'][f'{name} {fam} holdout'] = {
                        'before': fiber_metrics(dist_before, ok_before, fiber, hm),
                        'after': fiber_metrics(dist_after, ok_after, fiber, hm)}
    for name, rows in report['fiber_metrics'].items():
        for label in [k for k in ('reference', 'before', 'after') if k in rows]:
            row = rows[label]
            print(f'fiber metrics {name} {label}: ' + ', '.join(
                f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in row.items()))

    if bool(used_h.any()):
        report['v_change_by_h_distance_core'] = v_change_by_h_distance(
            geom, points, used_h, c0, drf, core & ok_after, s_before, s_after)
        print(f'V change by distance (cells) to the nearest H pin, core: '
              f'{report["v_change_by_h_distance_core"]}')

    sample = torch.Generator(device='cpu').manual_seed(7)
    index = points['index']
    pick = index[torch.randperm(index.numel(), generator=sample)[:100_000].to(device)]
    zyx_sample = loss.zyx[pick]
    report['round_trip'] = {'before': round_trip(transform, zyx_sample),
                            'after': round_trip(transform_after, zyx_sample)}
    report['sym_dirichlet'] = {'points': args.dirichlet_points,
                               'before': dirichlet(ctx, transform, dr, args.dirichlet_points),
                               'after': dirichlet(ctx, transform_after, dr, args.dirichlet_points)}
    print(f'round trip |T^-1 T x - x|: {report["round_trip"]}')
    print(f'symmetric Dirichlet (fixed sample, unweighted): {report["sym_dirichlet"]}')

    # Outputs: checkpoint (same format, annotated), satisfaction pass, mesh export.
    ctx.checkpoint_annotations = {'gap_pinning': {
        'source_checkpoint': os.path.abspath(args.checkpoint),
        'settings': report['settings'], 'reject_turns': report['args']['reject_turns'],
        'pin_families': args.pin_families, 'suppress_v_near_h': args.suppress_v_near_h,
        'gap_resolution': ctx.config['model_gap_expander_logit_resolution'],
        'holdout_fraction': args.holdout_fraction, 'holdout_seed': args.holdout_seed,
        'iterations': args.iterations, 'pins': counts}}
    if args.no_export:
        saved = ctx._save_model('fitted', ctx.num_training_steps)
        report['satisfaction_after'] = ctx._fiber_satisfaction('fitted')
    else:
        ctx.write_final_outputs('fitted')
        saved = os.path.join(ctx.out_path, 'checkpoint_fitted.ckpt')
        with open(os.path.join(ctx.out_path, 'satisfaction_metrics_fitted.json')) as stream:
            report['satisfaction_after'] = json.load(stream)['summary']
    # The saved checkpoint passes the normal resume preflight for its configuration.
    verdict = ctx.inspect_checkpoint(load_checkpoint_cpu(saved), source=saved)
    report['saved_checkpoint_preflight'] = {'accepted': bool(verdict.accepted),
                                            'reasons': list(verdict.reasons)}
    print(f'saved checkpoint preflight: {report["saved_checkpoint_preflight"]}')
    keys = ('satisfied_fiber_points_largest_cc_fraction', 'satisfied_fibers_largest_cc_fraction',
            'satisfied_fibers_largest_cc_point_weighted_fraction', 'fiber_largest_cc_mean_abs_offset',
            'fiber_largest_cc_off_fraction')
    for key in keys:
        b = (report['satisfaction_reference'] or {}).get(key)
        a = (report['satisfaction_after'] or {}).get(key)
        print(f'satisfaction {key}: {b} -> {a}')
    with open(os.path.join(ctx.out_path, 'pinning_report.json'), 'w') as stream:
        json.dump(report, stream, indent=1,
                  default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(f'wrote {ctx.out_path}/pinning_report.json ({time.perf_counter() - started:.0f}s total)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
