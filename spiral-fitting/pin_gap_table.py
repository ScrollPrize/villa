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
    parser.add_argument('--exclude-fibers', default=None,
                        help='text file of winding-solve fiber UUIDs to leave out (one per line, '
                             '32 hex digits; fiber_exclude_uuids_path): they are neither pinned '
                             'nor measured, and the saved checkpoint records the list')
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
    parser.add_argument('--v-offset', type=float, default=None,
                        help='vertical-fiber radial offset (fit voxels) for this run: replaces '
                             'fiber_vertical_radial_offset_voxels in the fiber loss, so the V '
                             'pins and every metric (reference, before, after, the satisfaction '
                             'passes) use it; the saved checkpoint keeps the trained value in its '
                             'configuration and records this one in its annotation')
    parser.add_argument('--voxel-tolerances', type=float, nargs='+', default=(1.0, 2.0, 3.0, 5.0),
                        help='tolerances in FIT voxels (the fit volume, fit_volume_level; the '
                             'loss\'s point frame) for the voxel fiber metrics: a point is '
                             'within T voxels when accepted and |s - c0| dr / stretch <= T, its '
                             'distance from its target sheet along the sheet normal in that frame '
                             '(stretch: the loss\'s get_radial_normal_stretch)')
    parser.add_argument('--attribution', action='store_true',
                        help='report why fibers are not fully satisfied after pinning '
                             '(pin_feasibility.attribute_failures), the fully-satisfied rate by '
                             'fiber length, and the shapes of fibers with a far stretch')
    parser.add_argument('--fill-mode', choices=('smooth', 'holes'), default='smooth',
                        help="'smooth': the along-sheet blur averages every node with its "
                             "neighbours; 'holes': nodes holding pins keep their own value and "
                             'are held in the cross-sheet solve, the blur only fills nodes '
                             'without pins')
    parser.add_argument('--write-mode', choices=('pixel', 'direct'), default='pixel',
                        help="'pixel': write the grid target gap by gap; 'direct': then fit the "
                             "stored logits to the pins through the transform's own radii "
                             '(gap_pinning.direct_write)')
    parser.add_argument('--direct-steps', type=int, default=200)
    parser.add_argument('--direct-lr', type=float, default=2e-4)
    parser.add_argument('--direct-anchor', type=float, default=1.0,
                        help='weight of keeping strip gaps outside every pin footprint at the '
                             'starting (hole-filled) table, relative to the mean squared pin misfit')
    parser.add_argument('--direct-smoothing', type=float, default=0.0,
                        help="weight of a membrane on the direct write's change of the gaps between "
                             'adjacent strip nodes, per edge relative to one pin (0: none)')
    parser.add_argument('--v-barrier', type=float, default=None, metavar='VOXELS',
                        help='with --pin-families H and --write-mode direct: vertical fibers act as '
                             'barriers in the direct write instead of pins. Each accepted V point of '
                             'sheet k must lie at least this many fit voxels outward of sheet k and '
                             'inward of sheet k + 1 (one-sided penalties, gap_pinning.direct_write); '
                             'a point already between its two sheets asks nothing')
    parser.add_argument('--v-barrier-weight', type=float, default=1.0,
                        help='weight of one violated barrier against one pin')
    parser.add_argument('--hole-membrane-reach', type=float, default=0.0,
                        help='coverage holes: re-solve every node of a sheet farther than this many '
                             'voxels (along the sheet) from every pinned node of that sheet as a '
                             'membrane interpolation of the target around it, kept between the '
                             'neighbouring sheets (gap_pinning.membrane_hole_fill); 0: off')
    parser.add_argument('--hole-membrane-max', type=float, default=0.0,
                        help='with --hole-membrane-reach: re-solve only nodes within this many voxels '
                             'of a pinned node of their sheet (larger unsupported regions keep their '
                             'target); 0: no limit')
    parser.add_argument('--hole-membrane-quantity', choices=('radius', 'gap_ratio'), default='radius',
                        help="with --hole-membrane-reach: interpolate the sheet's radius ('radius', then "
                             "clamped between its neighbours) or its position between the sheets "
                             "below and above it ('gap_ratio')")
    parser.add_argument('--pin-iterations', type=int, default=0,
                        help="with --fill-mode holes: rounds of correcting the target by the "
                             "pins' misfit under the written transform, then writing again")
    parser.add_argument('--refine-iterations', type=int, default=0,
                        help="with --fill-mode holes: least-squares corrections of the pinned "
                             'nodes against the pins (bilinear splat and sampling), regularised '
                             'by --refine-smoothing')
    parser.add_argument('--refine-smoothing', type=float, default=0.03,
                        help='with --refine-iterations: weight of a membrane (a spring on every '
                             'lattice edge between two pinned nodes of a sheet, the same along the '
                             "angle and across rows; relative to one pin's squared misfit) in the "
                             "refinement's least squares. It "
                             'stops nodes that hold only a sliver of their pins\' bilinear weight '
                             'from running away where nearby pins disagree (single-node gap spikes); '
                             '0 is the unregularised fit, which diverges at such nodes as the '
                             'iterations grow')
    parser.add_argument('--reject-mode', choices=('fit', 'local'), default='fit',
                        help="'fit': reject pins more than --reject-turns from the current fit; "
                             "'local': reject pins whose residual differs by more than "
                             '--reject-turns (times dr) from their local consensus '
                             '(pin_feasibility.local_consensus: the median over other fibers on '
                             'the same sheet within a 48-voxel block when two or more, else '
                             'the inner/outer-sheet interpolation in the same ray column, else 0)')
    return parser


def check_args(parser, args):
    """Refuse options that would be silently ignored."""
    if args.fill_mode != 'holes' and (args.refine_iterations or args.pin_iterations):
        parser.error('--refine-iterations and --pin-iterations need --fill-mode holes')


def parse_suppression(text):
    return None if str(text).lower() == 'off' else int(text)


def settings_from_args(args, max_num_by_winding, pin_spacing_voxels):
    return PinTableSettings(
        theta_nodes=args.theta_nodes or int(max_num_by_winding),
        fill_theta_voxels=args.fill_theta_voxels, fill_z_voxels=args.fill_z_voxels,
        fill_passes=args.fill_passes, max_fill_turns=args.max_fill_turns,
        pin_spacing_voxels=float(pin_spacing_voxels),
        confidence_scale=args.confidence_scale, anchor_stiffness=args.anchor_stiffness,
        min_gap_eps=args.min_gap_eps, fill_mode=getattr(args, 'fill_mode', 'smooth'),
        refine_iterations=getattr(args, 'refine_iterations', 0),
        refine_smoothing=getattr(args, 'refine_smoothing', 0.03),
        pin_iterations=getattr(args, 'pin_iterations', 0),
        write_mode=getattr(args, 'write_mode', 'pixel'),
        direct_steps=getattr(args, 'direct_steps', 200),
        direct_lr=getattr(args, 'direct_lr', 2e-4),
        direct_anchor=getattr(args, 'direct_anchor', 1.0),
        direct_smoothing=getattr(args, 'direct_smoothing', 0.0),
        hole_membrane_reach_voxels=getattr(args, 'hole_membrane_reach', 0.0),
        hole_membrane_max_voxels=getattr(args, 'hole_membrane_max', 0.0),
        hole_membrane_quantity=getattr(args, 'hole_membrane_quantity', 'radius'))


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


def chunk_sizes(points, chunk=50_000):
    """Chunk sizes summing to exactly ``points`` (at least 1): full chunks,
    then the remainder."""
    points = max(1, int(points))
    return [chunk] * (points // chunk) + ([points % chunk] if points % chunk else [])


def dirichlet(ctx, transform, dr, points, seed=0x5D1):
    """The symmetric Dirichlet over a fixed seeded sample of exactly
    ``points`` points (chunk_sizes; the chunk means weighted by their
    sizes). Drawn in spiral space scaled by ``dr``: the same seed gives the
    same draws, the same scroll points only at the same dr and transform."""
    from losses import get_symmetric_dirichlet_loss
    values = []
    sizes = chunk_sizes(points)
    with torch.random.fork_rng(devices=[ctx.device] if ctx.device.type == 'cuda' else []):
        torch.manual_seed(seed)
        with torch.no_grad():
            for size in sizes:
                values.append(float(get_symmetric_dirichlet_loss(
                    transform, dr, ctx.shell_outer_winding_idx, size, cfg=ctx.config,
                    z_begin=ctx.z_begin, z_end=ctx.z_end,
                    spiral_z_remap=getattr(ctx, 'spiral_z_remap', None))))
    if len(set(sizes)) == 1:
        return float(np.mean(values))  # equal chunks: as before
    return float(np.average(values, weights=sizes))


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


def fiber_metrics(distance, ok, fiber, mask, thresholds=THRESHOLDS):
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
    for t in thresholds:
        good = as_float64((ok & (distance <= t))[mask]).to(f.device)
        good_count = torch.bincount(f, weights=good, minlength=total.numel())
        all_good = present & (good_count.round().long() == total)
        out[f'points_within_{t}'] = float(good.mean())
        out[f'fibers_all_within_{t}'] = float(all_good.sum() / present.sum())
        out[f'point_weighted_all_within_{t}'] = float(total[all_good].sum() / total.sum())
    return out


def normal_distance_fit_voxels(s, c0, dr, stretch):
    """Distance (fit voxels: the loss's point frame, one fit voxel being
    2^fit_volume_level voxels of the volume) of a point from its target sheet
    along the sheet normal in that frame, to first order: the loss's s is in canonical
    turns (dr spiral voxels each) and ``stretch`` (sample_spiral.
    get_radial_normal_stretch, the loss's own) is spiral radius per fit
    voxel along that normal, so |s - c0| dr / stretch."""
    return (s - c0).abs() * dr / stretch.clamp(min=1e-6)


def voxel_metrics(distance, ok, fiber, mask, tolerances):
    """Over the points in ``mask``: per tolerance T (fit voxels) the
    fraction of points within T (accepted and distance <= T), of fibers with
    every masked point within T, and point-weighted; and the median and p90
    of the distance over accepted points."""
    out = {}
    for t in tolerances:
        row = fiber_metrics(distance, ok, fiber, mask, thresholds=(t,))
        out.update({k.replace(f'_{t}', f'_{t:g}vx'): v for k, v in row.items()})
    d = as_float64(distance[mask & ok])
    if d.numel():
        q = torch.quantile(d[:: max(1, d.numel() // 1_000_000)],
                           torch.tensor([0.5, 0.9], dtype=d.dtype, device=d.device))
        out.update({'median_voxels': float(q[0]), 'p90_voxels': float(q[1])})
    return out


def check_voxel_conversion(loss, transform, dr, index, distances=(2.0, 5.0), count=20_000,
                           seed=3):
    """Displace a seeded sample of points along the sheet normal (in the
    loss's fit-voxel frame) by +-d fit voxels and compare the change in the loss's s (times dr / stretch) with
    d: the first-order conversion's relative error (mean, p95) per d."""
    from sample_spiral import get_radial_covector_in_scroll_space
    generator = torch.Generator().manual_seed(seed)
    pick = index[torch.randperm(index.numel(), generator=generator)[:count].to(index.device)]
    pick = pick.to(loss.zyx.device)
    original = loss.zyx
    with torch.no_grad():
        normal = torch.cat([torch.nn.functional.normalize(get_radial_covector_in_scroll_space(
            transform, original[pick[b:b + CHUNK]], epsilon=2.0), dim=-1)
            for b in range(0, pick.numel(), CHUNK)])
        stretch = get_radial_normal_stretch(transform, original[pick])
        s0, ok0 = loss.evaluate_points(transform, dr, pick)
        out = {}
        try:
            for d in distances:
                errors = []
                for sign in (1.0, -1.0):
                    loss.zyx = original.clone()
                    loss.zyx[pick] = original[pick] + sign * d * normal
                    s1, ok1 = loss.evaluate_points(transform, dr, pick)
                    moved = (s1 - s0) * dr / stretch * sign
                    good = ok0 & ok1 & ((s1 - s0).abs() < 0.5)
                    errors.append(((moved - d) / d)[good])
                e = as_float64(torch.cat(errors))
                out[f'{d:g}'] = {'points': int(e.numel()), 'mean_relative_error': float(e.mean()),
                                 'mean_abs_relative_error': float(e.abs().mean()),
                                 'p95_abs_relative_error': float(torch.quantile(e.abs(), 0.95))}
        finally:
            loss.zyx = original
    return out


def rejection_counts(candidate, phase_ok, within, in_range):
    """Candidates rejected for phase (rho), for distance (the reject mode's
    test, within = False) and for the sheet range, in that order."""
    return {'rejected_rho': int((candidate & ~phase_ok).sum()),
            'rejected_distance': int((candidate & phase_ok & ~within).sum()),
            'rejected_sheet_range': int((candidate & phase_ok & within & ~in_range).sum())}


def failure_causes(ok_after, candidate, phase_ok, within, in_range, used, r_pin, pin_old,
                   stages, tolerance, node, vertical, fiber):
    """The ordered (name, mask) causes attribute_failures assigns, for one
    tolerance. Per-point inputs (all points): ok_after, candidate, phase_ok,
    within, in_range, used; per used pin (in the order of torch.nonzero(used)):
    r_pin, the fitted table's radius pin_old, the radius at each build stage (dict of 'pin_splat', 'pin_fill',
    'pin_solve', 'pin_clamped', 'pin_intended'; pin_intended is the final
    target, which differs from pin_clamped only after pin rounds), the
    tolerance (intermediate voxels), the nearest-node id, family and fiber.
    A used pin's first stage that misses it by more than the tolerance names
    the cause: the splat (split by which pins of the node disagree), the
    along-sheet fill, the cross-sheet solve, the clamp, the pin rounds; if
    every stage meets it, the write-back."""
    from pin_feasibility import node_disagreement
    work = r_pin.device
    used = used.to(work)
    used_idx = torch.nonzero(used).squeeze(-1)
    r_pin = as_float64(r_pin)
    miss = {k: (as_float64(v).to(work) - r_pin).abs() > tolerance for k, v in stages.items()}
    other_family, same_family, own_fiber = node_disagreement(
        node, vertical, fiber, r_pin - as_float64(pin_old).to(work), tolerance)
    splat_miss = miss['pin_splat']

    def full(mask):
        m = torch.zeros_like(used)
        m[used_idx] = mask.to(work)
        return m

    return [
        ('a_not_accepted', ~ok_after.to(work)),
        ('b_rejected_for_distance', (candidate & phase_ok & in_range & ~within).to(work)),
        ('c1_node_other_family', full(splat_miss & other_family)),
        ('c2_node_same_family_other_fibers', full(splat_miss & same_family)),
        ('c3_node_own_fiber', full(splat_miss & own_fiber)),
        ('c4_node_bilinear_neighbours', full(splat_miss)),
        ('c5_fill_smoothing', full(miss['pin_fill'])),
        ('c6_cross_sheet_solve', full(miss['pin_solve'])),
        ('d_clamp', full(miss['pin_clamped'])),
        ('d2_pin_rounds', full(miss['pin_intended'])),
        ('e_write_back', used),
        ('f_never_a_pin', ~used),
    ]


def failure_report(loss, model, points, plan, used, candidate, phase_ok, within, in_range,
                   s_after, ok_after, stretch_after, vox, reference_s, reference_ok, dr, c0,
                   core):
    """Why fibers stay unsatisfied after pinning, at 0.5 and 0.25 turn and
    2 fit voxels: each failing point's first applicable cause
    (failure_causes, attribute_failures). Tolerances are compared in
    intermediate voxels: T turns as T gap_k, T fit voxels as T stretch gap_k
    / dr, with the final table's gap R_{k+1} - R_k at the point. Also the
    fully-satisfied rate by fiber length and the far-stretch shapes (on the
    reference fit). Runs on the work device."""
    from pin_feasibility import attribute_failures, far_stretch_classes, satisfied_by_length
    device = points['r'].device
    work = work_device(device)
    gap_expander, _ = model.get_slice_to_intermediate_transform()
    G = len(model.gap_expander_params.num_by_winding)
    sheet = points['sheet'].clamp(0, G - 2)
    gap = as_float64(pin_radii(gap_expander, points['theta'], points['z'], sheet + 1)
                     - pin_radii(gap_expander, points['theta'], points['z'], sheet))
    used_w = used.to(work)
    used_idx = torch.nonzero(used_w).squeeze(-1)
    geom = plan.geom
    u = as_float64(points['sheet'])[used_idx] + as_float64(points['theta'])[used_idx] / (2 * math.pi)
    row, column = geom.nearest_node(u, as_float64(points['z'])[used_idx])
    node = (row * geom.num_u + column).to(work)
    r_pin = as_float64(points['r_pin'])[used_idx]
    stages = {name: getattr(plan, name)
              for name in ('pin_splat', 'pin_fill', 'pin_solve', 'pin_clamped', 'pin_intended')}
    dist_after = as_float64((s_after - c0).abs())
    tolerances = {'0.5 turn': (dist_after <= 0.5, 0.5 * gap),
                  '2 fit voxels': (as_float64(vox['after'][0]) <= 2.0,
                                   2.0 * as_float64(stretch_after) * gap / dr),
                  '0.25 turn': (dist_after <= 0.25, 0.25 * gap)}
    fiber = points['fiber'].to(work)
    vertical = points['vertical'].to(work)
    core_w = core.to(work)
    flags = [x.to(work) for x in (ok_after, candidate, phase_ok, within, in_range)]
    out = {}
    for name, (within_t, tol) in tolerances.items():
        good = flags[0] & within_t
        causes = failure_causes(*flags, used_w, r_pin, plan.pin_old, stages, tol[used_idx],
                                node, vertical[used_idx], fiber[used_idx])
        out[name] = {scope: attribute_failures(fiber[m], good[m], [(k, v[m]) for k, v in causes])
                     for scope, m in (('all', torch.ones_like(used_w)), ('core', core_w))}
        reference_ok_w = reference_ok.to(work)
        ref_good = reference_ok_w & (
            (as_float64((reference_s - c0).abs()) <= float(name.split()[0])) if 'turn' in name
            else (as_float64(vox['reference'][0]) <= 2.0))
        out[name]['by_fiber_length'] = {'reference': satisfied_by_length(fiber, ref_good),
                                        'pinned': satisfied_by_length(fiber, good)}
    index = points['index']
    n_label = torch.round(loss.w_s[index].cpu().double()
                          - points['theta'].cpu().double() / (2 * math.pi))
    signed = (reference_s - c0).cpu()
    fiber_cpu, vertical_cpu, core_cpu = fiber.cpu(), vertical.cpu(), core.cpu()
    far = {}
    for fam, fm in (('H', ~vertical_cpu), ('V', vertical_cpu)):
        for scope, sm in (('all', torch.ones_like(fm)), ('core', core_cpu)):
            m = fm & sm
            far[f'{fam} {scope}'] = far_stretch_classes(
                fiber_cpu[m], signed[m], reference_ok.cpu()[m], n_label[m],
                loss.w_s[index].cpu()[m], loss.zyx[index].cpu()[m])
    out['far_stretch'] = far
    return out


def collect_points(ctx, out_device=None, pin_fields=True, chunk=CHUNK):
    """Every largest-component point (both families) under the loaded fit:
    the loss's s and acceptance, family, fiber, and its intermediate-space
    theta, z, radius, phase rho and canonical sheet k = n + c0; for V points
    the normal stretch and the pin radius with the
    loss's vertical offset applied (offset_pin_radius, with the full
    transform's normal stretch the loss itself uses).

    Evaluated ``chunk`` points at a time on the model device, each chunk's
    results written into the gathered arrays on ``out_device`` (default: the
    model device) as they come, so only those arrays (not every
    intermediate, nor a second copy) are held whole; every value is per
    point, so the chunking does not change them.
    ``pin_fields=False`` gathers only what the fiber distances need (index,
    s, ok, fiber, vertical, stretch, offset, scroll_z)."""
    loss, model, device = ctx.fiber_cc_loss, ctx.spiral_and_transform, ctx.device
    out = torch.device(device if out_device is None else out_device)
    dr = model.get_dr_per_winding().detach()
    transform = model.get_slice_to_spiral_transform()
    index = torch.nonzero(torch.as_tensor(loss.point_largest).cpu()).squeeze(-1)
    point_count = torch.as_tensor(loss.fiber_point_count).cpu()
    fiber = torch.repeat_interleave(torch.arange(len(point_count)), point_count)[index].to(out)
    vertical = torch.as_tensor(loss.vertical).to(out)[index.to(out)]
    gap_expander, to_intermediate = model.get_slice_to_intermediate_transform()
    offset = vertical_radial_offset(ctx.config)
    keys = ('s', 'ok', 'stretch', 'scroll_z')
    if pin_fields:
        keys += ('theta', 'z', 'r', 'rho', 'sheet', 'winding', 'r_pin')
    gathered = {}
    consistency = 0.0
    with torch.no_grad():
        for begin in range(0, index.numel(), chunk):
            sel = index[begin:begin + chunk].to(device)
            zyx = loss.zyx[sel]
            s, ok = loss.evaluate_points(transform, dr, sel)
            # The loss's normal stretch (V offsets and voxel distances).
            stretch = get_radial_normal_stretch(transform, zyx, device=device)
            values = {'s': s, 'ok': ok, 'stretch': stretch, 'scroll_z': zyx[:, 0]}
            if pin_fields:
                inter = _transform_shape_bucketed(to_intermediate, zyx)
                theta, radius, _ = get_theta_and_radii(inter[..., 1:], dr)
                n, rho = branch_target(loss.w_s[sel], theta)
                if begin == 0:
                    consistency = float((gap_expander.inv(inter) - transform(zyx)).abs().max())
                winding = containing_winding(gap_expander, inter)
                r_pin = radius.clone()
                v = torch.nonzero(loss.vertical[sel]).squeeze(-1)
                if offset and v.numel():
                    # The gap of the winding holding the point (its bracket in
                    # the gap expander's inverse), which the loss's stretch carries.
                    gap = (pin_radii(gap_expander, theta[v], inter[v, 0], winding[v] + 1)
                           - pin_radii(gap_expander, theta[v], inter[v, 0], winding[v]))
                    r_pin[v] = offset_pin_radius(radius[v], offset, stretch[v], gap, dr)
                values.update({'theta': theta, 'z': inter[..., 0], 'r': radius, 'rho': rho,
                               'sheet': (n + loss.c0).long(), 'winding': winding,
                               'r_pin': r_pin})
            for key in keys:
                value = values[key]
                if key not in gathered:
                    gathered[key] = torch.empty(index.numel(), dtype=value.dtype, device=out)
                gathered[key][begin:begin + chunk] = value
            del values
    points = {k: gathered.get(k, torch.zeros(0, device=out)) for k in keys}
    points.update({'index': index.to(out), 'fiber': fiber, 'vertical': vertical,
                   'offset': offset, 'split_check': consistency})
    return points


def evaluate_points_on(loss, transform, dr, index, device, out_device):
    """loss.evaluate_points over ``index`` (on any device), chunk by chunk
    (its own CHUNK) on ``device``, gathered on ``out_device``."""
    s = torch.empty(index.numel(), dtype=torch.float32, device=out_device)
    ok = torch.empty(index.numel(), dtype=torch.bool, device=out_device)
    for begin in range(0, index.numel(), CHUNK):
        part_s, part_ok = loss.evaluate_points(transform, dr, index[begin:begin + CHUNK].to(device))
        s[begin:begin + CHUNK] = part_s
        ok[begin:begin + CHUNK] = part_ok
    return s, ok


def normal_stretch_on(transform, loss, index, device, out_device):
    """get_radial_normal_stretch at the loss's points ``index`` (on any
    device), chunk by chunk on ``device``, gathered on ``out_device``."""
    out = torch.empty(index.numel(), dtype=torch.float32, device=out_device)
    for begin in range(0, index.numel(), CHUNK):
        sel = index[begin:begin + CHUNK].to(device)
        out[begin:begin + CHUNK] = get_radial_normal_stretch(transform, loss.zyx[sel], device=device)
    return out


def release_dense_volumes(ctx):
    """Drop the fit's Lasagna volumes (the dense normals' resident pool):
    the pinning evaluates no dense loss, and its outputs (checkpoint,
    satisfaction passes, mesh export) do not read them. Returns the CUDA
    memory freed (GiB) or None."""
    if getattr(ctx, 'lasagna_volume', None) is None:
        return None
    import gc
    before = torch.cuda.memory_allocated() if ctx.device.type == 'cuda' else None
    ctx.lasagna_volume = None
    ctx._lasagna_store = None
    gc.collect()
    if before is None:
        return None
    torch.cuda.empty_cache()
    return (before - torch.cuda.memory_allocated()) / 2**30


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
    from fit_spiral import replace_gap_expander_params
    model = ctx.spiral_and_transform
    reference, _ = model.get_slice_to_intermediate_transform()
    old = model.gap_expander_params
    new = replace_gap_expander_params(ctx, model.make_gap_expander_params(resolution))
    # The new lattice is single-scale whatever the old one was.
    ctx.config.update({'model_gap_expander_logit_resolution': resolution,
                       'model_gap_expander_coarse_logit_resolution': 0,
                       'model_gap_expander_coarse_lr_scale': 1.0})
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
    device = gap_expander.params.logits.device
    theta, z, r = (points[k][pick].to(device) for k in ('theta', 'z', 'r'))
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


def load_context(parser, args, check_out_dir=True, config_updates=None):
    """The FitContext of a finished fit, loaded the way a resumed fit is
    (refusing a used --out-dir and an unfinished checkpoint first), with a
    multi-scale gap lattice collapsed into one table. ``config_updates``
    replace the checkpoint's configuration values before anything is built
    (settings that shape what is read, e.g. fiber_exclude_uuids_path; not
    the model's shape). ``args.exclude_fibers``, when set, is one of them."""
    checkpoint, _ = tolerate_checkpoint_config(load_checkpoint_cpu(args.checkpoint))
    if check_out_dir:
        refuse(parser, args, checkpoint)
    from dataclasses import replace
    from fit_session import load_input_manifest
    from fit_spiral import FitContext

    started = time.perf_counter()
    config = Config().as_dict()
    config.update(checkpoint['resolved_config'])
    if args.object_store:
        config['object_store_location'] = args.object_store
    config.update(config_updates or {})
    if getattr(args, 'exclude_fibers', None):
        config['fiber_exclude_uuids_path'] = os.path.abspath(args.exclude_fibers)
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
    # A multi-scale gap lattice (a checkpoint saved by an interactive session)
    # becomes the single table the pinning writes; the field is unchanged.
    ctx.collapse_gap_expander_scales()
    ctx.load_started = started
    return ctx


V_OFFSET_KEYS = ('fiber_vertical_radial_offset_enabled', 'fiber_vertical_radial_offset_voxels')


def apply_v_offset(ctx, voxels):
    """Use a vertical-fiber radial offset of ``voxels`` in the fiber loss
    (its config values and FiberCCLoss.refill_vertical_offsets). Returns the
    previous config values."""
    previous = {key: ctx.config[key] for key in V_OFFSET_KEYS}
    ctx.config.update({'fiber_vertical_radial_offset_enabled': True,
                       'fiber_vertical_radial_offset_voxels': float(voxels)})
    ctx.fiber_cc_loss.refill_vertical_offsets(ctx.config)
    return previous


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    suppression = parse_suppression(args.suppress_v_near_h)
    check_args(parser, args)
    ctx = load_context(parser, args)
    started = ctx.load_started
    trained_v_offset = (apply_v_offset(ctx, args.v_offset) if args.v_offset is not None
                        else None)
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
    report['released_dense_volumes_gib'] = release_dense_volumes(ctx)
    print(f'released the dense volumes: {report["released_dense_volumes_gib"]} GiB')

    dr = model.get_dr_per_winding().detach()
    drf = float(dr)
    lo, hi = args.core_sheets

    # The loaded fit: points, pin radii, and how the pin residual matches the
    # loss. Every per-point array is held on the CPU (pdev); the transform
    # evaluations run chunk by chunk on the model device.
    points = collect_points(ctx, out_device='cpu')
    pdev = points['index'].device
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

    # Distortion of the current table: each call builds a fresh transform,
    # since the gap logits change in place (an older transform object would
    # read them as they are when it is first evaluated).
    sample = torch.Generator(device='cpu').manual_seed(7)
    pick = points['index'][torch.randperm(points['index'].numel(), generator=sample)[:100_000]
                           .to(pdev)]
    zyx_sample = loss.zyx[pick.to(device)]
    report['round_trip'] = {}
    report['sym_dirichlet'] = {'points': args.dirichlet_points}

    def distortion(label):
        current = model.get_slice_to_spiral_transform()
        report['round_trip'][label] = round_trip(current, zyx_sample)
        report['sym_dirichlet'][label] = dirichlet(ctx, current, dr, args.dirichlet_points)

    distortion('reference')
    reference_stretch = points['stretch']
    report['voxel_conversion_check'] = check_voxel_conversion(
        loss, model.get_slice_to_spiral_transform(), dr, points['index'])
    print(f'first-order voxel conversion check: {report["voxel_conversion_check"]}')

    # Optional finer lattice, resampled before pinning.
    if args.gap_resolution and args.gap_resolution != ctx.config['model_gap_expander_logit_resolution']:
        report['resample'] = swap_gap_lattice(ctx, args.gap_resolution)
        resampled = collect_points(ctx, out_device='cpu')
        report['resample']['triton_vs_torch'] = triton_agreement(
            model.get_slice_to_intermediate_transform()[0], resampled)
        report['resample']['s_change_max_turns'] = float((resampled['s'] - points['s']).abs().max())
        report['resample']['satisfaction'] = ctx._fiber_satisfaction('resampled')
        print(f'resampled the gap table to {args.gap_resolution} voxels: {report["resample"]}')
        points = resampled
        core = (points['sheet'] >= lo) & (points['sheet'] <= hi)
        vertical, fiber = points['vertical'], points['fiber']

    if 'resample' in report:
        distortion('before')
    else:
        report['round_trip']['before'] = report['round_trip']['reference']
        report['sym_dirichlet']['before'] = report['sym_dirichlet']['reference']
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    build_started = time.perf_counter()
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
        held_fibers = torch.isin(fiber, torch.as_tensor(chosen, device=pdev, dtype=torch.long))
        holdout |= held_fibers & families[name]
        holdout_counts[name] = {'fibers': count, 'points': int((held_fibers & families[name]).sum())}

    phase_ok = accepted(points['rho'])
    in_range = (points['sheet'] >= 1) & (points['sheet'] <= G - 1)
    candidate = pinned_family & ~holdout
    if args.reject_mode == 'local':
        from pin_feasibility import local_consensus
        pool = torch.nonzero(candidate & phase_ok & in_range).squeeze(-1)
        delta = points['r_pin'][pool] - pin_radii(gap_expander, points['theta'][pool],
                                                  points['z'][pool], points['sheet'][pool])
        geometry = (G, int(model.gap_expander_params.num_by_winding.max()),
                    int(model.gap_expander_params.logits.shape[-2]),
                    float(gap_expander.min_z), float(gap_expander.max_z))
        consensus, source = local_consensus(points['sheet'][pool], points['theta'][pool],
                                            points['z'][pool], delta, fiber[pool], drf, geometry)
        agree = ((as_float64(delta) - consensus.to(as_float64(delta).device)).abs()
                 <= args.reject_turns * drf).to(pdev)
        # Only the pool (accepted, in range) is judged; the rest keeps
        # within = True so the counts below attribute it to rho or range.
        within = torch.ones_like(candidate)
        within[pool] = agree
        source = source.to(pdev)
        report['local_consensus'] = {
            'pool': int(pool.numel()),
            'source_block': int((source == 2).sum()), 'source_column': int((source == 1).sum()),
            'source_zero': int((source == 0).sum()),
            'rejected_beyond_half_turn_of_fit': int((~agree & (dist_before[pool] > 0.5)).sum()),
            'rejected_within_half_turn_of_fit': int((~agree & (dist_before[pool] <= 0.5)).sum()),
            'kept_beyond_half_turn_of_fit': int((agree & (dist_before[pool] > 0.5)).sum())}
        print(f'local consensus: {report["local_consensus"]}')
    else:
        within = dist_before <= args.reject_turns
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
                          points['z'][v_used], suppression).to(pdev)
        suppressed[torch.nonzero(v_used).squeeze(-1)[near]] = True
        used = used & ~suppressed
    counts = {
        'largest_points': int(points['r'].numel()), 'families': args.pin_families,
        'holdout': holdout_counts,
        **rejection_counts(candidate, phase_ok, within, in_range),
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
        return {'theta': points['theta'][mask].to(device), 'z': points['z'][mask].to(device),
                'r': points['r_pin'][mask].to(device), 'sheet': points['sheet'][mask].to(device)}

    pins = pin_set(used)
    held = pin_set(holdout & pinnable)
    report['settings'] = dataclasses.asdict(settings)
    gap_before = gap_stats(gap_expander, drf)
    from gap_pinning import roughness
    report['roughness_core'] = {'before': roughness(gap_expander, geom, (lo, hi))}

    def make_gap_expander():
        return model.get_slice_to_intermediate_transform()[0]

    barriers = None
    if args.v_barrier is not None:
        if args.pin_families != 'H' or args.write_mode != 'direct':
            parser.error('--v-barrier needs --pin-families H and --write-mode direct')
        # The point's own position, in turns behind its sheet (the offset
        # taken back out of s): kept from reject_turns in front of the sheet
        # to reject_turns past the next one, the range the barrier allows
        # widened as the pins' is.
        behind = (as_float64(s_before) - c0
                  + float(points['offset']) * as_float64(points['stretch']) / drf).to(pdev)
        b = (vertical & phase_ok & in_range & (points['sheet'] <= G - 2)
             & (behind >= -args.reject_turns) & (behind <= 1.0 + args.reject_turns))
        winding = points['winding'][b]
        gap = (pin_radii(gap_expander, points['theta'][b], points['z'][b], winding + 1)
               - pin_radii(gap_expander, points['theta'][b], points['z'][b], winding))
        radius, stretch = points['r'][b], points['stretch'][b]
        barriers = {'theta': points['theta'][b], 'z': points['z'][b], 'sheet': points['sheet'][b],
                    'r_low': offset_pin_radius(radius, args.v_barrier, stretch, gap, dr.to(pdev)),
                    'r_high': offset_pin_radius(radius, -args.v_barrier, stretch, gap, dr.to(pdev))}
        barriers = {k: v.to(device) for k, v in barriers.items()}
        barriers['weight'] = args.v_barrier_weight
        report['pins']['barrier_v'] = int(b.sum())
        print(f'V barriers: {int(b.sum()):,} points, margin {args.v_barrier} voxels')

    # The plan's grids are kept for the attribution only.
    diagnostics = {} if args.attribution else None
    report['table'] = pin_gap_table(make_gap_expander, model.gap_expander_params.logits, pins,
                                    settings, args.iterations, holdout=held,
                                    diagnostics=diagnostics, barriers=barriers)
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
    s_after, ok_after = evaluate_points_on(loss, transform_after, dr, points['index'], device, pdev)
    dist_after = (s_after - c0).abs()
    report['signed_by_band_core_after'] = signed_by_band(
        {**points, 's': s_after, 'ok': ok_after}, c0, drf, core)
    gap_after = gap_stats(make_gap_expander(), drf)
    report['roughness_core']['after'] = roughness(make_gap_expander(), geom, (lo, hi))
    print(f'roughness (core sheets, RMS second difference, voxels): {report["roughness_core"]}')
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
    # The same in fit voxels along the sheet normal.
    stretch_after = normal_stretch_on(transform_after, loss, points['index'], device, pdev)
    vox = {'reference': (normal_distance_fit_voxels(reference_s, c0, drf, reference_stretch), reference_ok),
           'before': (normal_distance_fit_voxels(s_before, c0, drf, points['stretch']), ok_before),
           'after': (normal_distance_fit_voxels(s_after, c0, drf, stretch_after), ok_after)}
    tolerances = tuple(args.voxel_tolerances)
    report['fiber_metrics_voxels'] = {}
    for name, m in (('all sheets', every), ('core', core)):
        for fam, fam_mask in (('All', every), ('H', ~vertical), ('V', vertical)):
            report['fiber_metrics_voxels'][f'{name} {fam}'] = {
                label: voxel_metrics(d, ok, fiber, m & fam_mask, tolerances)
                for label, (d, ok) in vox.items()}
            if fam != 'All' and bool((m & holdout & fam_mask).any()):
                report['fiber_metrics_voxels'][f'{name} {fam} holdout'] = {
                    label: voxel_metrics(d, ok, fiber, m & holdout & fam_mask, tolerances)
                    for label, (d, ok) in vox.items() if label != 'reference'}
    if args.attribution:
        report['attribution'] = failure_report(
            loss, model, points, diagnostics['plan'], used, pinned_family & ~holdout,
            phase_ok, within, in_range, s_after, ok_after, stretch_after, vox, reference_s,
            reference_ok, drf, c0, core)
        print('attribution:', json.dumps(report['attribution'])[:4000])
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

    distortion('after')
    print(f'round trip |T^-1 T x - x|: {report["round_trip"]}')
    print(f'symmetric Dirichlet (fixed sample, unweighted): {report["sym_dirichlet"]}')
    # Measured: release the per-point arrays before the outputs.
    del (vox, groups, s_after, ok_after, dist_after, stretch_after, dist_before, s_before,
         ok_before, reference_s, reference_ok, reference_stretch, residual_old, u_all, core,
         vertical, fiber, families, pinned_family, holdout, candidate, phase_ok, in_range,
         within, pinnable, used, used_h, suppressed, h_near, pins, held, barriers)
    v_offset = points['offset']
    points.clear()
    import gc
    gc.collect()

    # Outputs: checkpoint (same format, annotated), satisfaction pass, mesh export.
    if trained_v_offset is not None:
        # The checkpoint keeps the trained offset in its configuration (the
        # fiber loss keeps using the override for the passes below).
        ctx.config.update(trained_v_offset)
    ctx.checkpoint_annotations = {'gap_pinning': {
        'v_offset': v_offset, 'reject_mode': args.reject_mode,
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
