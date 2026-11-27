"""Stage 1 of H-fiber pinning: remap a finished fit's gap table onto its H fibers.

Loads a finished checkpoint and its fit inputs through FitContext exactly as a
resumed fit does (the checkpoint's resolved configuration, its pinned
object-store inputs, the same winding solve, seam offset c measured under the
step-0 transform, gauge c0, constraint cut and fiber CC loss), builds the
target gap table once from the largest component's H fiber points
(gap_pinning, no gradients), writes it into the model and, in a NEW output
directory, saves the checkpoint (annotated 'gap_pinning') and runs the
end-of-stage outputs (fiber satisfaction pass, mesh export;
FitContext.write_final_outputs). No optimizer step is taken.

Pins: H points of the largest component whose phase is accepted (|rho| <=
0.4), whose canonical sheet k = n + c0 the table can move (1 <= k <= G - 1,
G the gap count) and that lie within --reject-turns of the current fit
(default 0.5; 'inf' pins every point at its absolute label).
--holdout-fraction withholds whole H fibers from the pins (seeded) and reports
them separately.

Writes pinning_report.json beside the checkpoint: pin counts, the target
build (clamp and conflict measures), per-write errors and residuals, the
before/after |s - c0| distributions (H/V, within/beyond half a turn before
pinning, pinned, holdout), the within-lattice-cell scatter floor of the pin
residuals, where the pins beyond half a turn lie, gap statistics, a
fixed-sample symmetric Dirichlet value and transform round-trip checks.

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
from fiber_cc_loss import CHUNK, accepted, branch_target
from gap_pinning import (PinTableSettings, StripGeometry, as_float64, pin_gap_table, pin_radii,
                         strip_gaps)
from sample_spiral import get_theta_and_radii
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
    return parser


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
    nbw = params.num_by_winding.to(sheet.device)
    pixels = nbw[(sheet - 1).clamp(0, len(nbw) - 1)]
    tcell = (theta.double() / (2 * math.pi) * pixels).round().long() % pixels
    zcell = geom.z_to_row(z).round().long().to(sheet.device)
    cell = (sheet.long() * 1_000_000 + tcell) * 10_000 + zcell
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
    """Where the H points beyond half a turn lie: per sheet and per 500-voxel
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


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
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
    print(f'loaded in {time.perf_counter() - started:.0f}s: c = {solve.c:.4f} turns, '
          f'c0 = {loss.c0}, {loss.num_cc:,} components, largest '
          f'{int(loss.cc_fiber_count[loss.largest_local]):,} fibers')

    report = {'args': {k: (v if not (isinstance(v, float) and math.isinf(v)) else 'inf')
                       for k, v in vars(args).items()},
              'c': float(solve.c), 'c0': int(loss.c0), 'components': int(loss.num_cc),
              'largest_fibers': int(loss.cc_fiber_count[loss.largest_local])}
    report['satisfaction_before'] = ctx._fiber_satisfaction('prepin')

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    build_started = time.perf_counter()
    dr = model.get_dr_per_winding().detach()
    drf = float(dr)
    transform = model.get_slice_to_spiral_transform()
    largest = torch.as_tensor(loss.point_largest, device=device)
    index = torch.nonzero(largest).squeeze(-1)
    s_before, ok_before = loss.evaluate_points(transform, dr, index)
    dist_before = (s_before - loss.c0).abs()
    vertical = loss.vertical[index]
    point_count = torch.as_tensor(loss.fiber_point_count, device=device)
    point_fiber = torch.repeat_interleave(torch.arange(len(point_count), device=device),
                                          point_count)[index]

    # Holdout: whole H fibers of the largest component.
    h_fibers = torch.unique(point_fiber[~vertical]).cpu().numpy()
    rng = np.random.default_rng(args.holdout_seed)
    count = int(round(args.holdout_fraction * len(h_fibers)))
    holdout_fibers = (np.sort(rng.choice(h_fibers, size=count, replace=False)) if count
                      else np.zeros(0, np.int64))
    holdout_fiber_mask = torch.zeros(len(point_count), dtype=torch.bool, device=device)
    holdout_fiber_mask[torch.as_tensor(holdout_fibers, device=device, dtype=torch.long)] = True

    # Pins: H points pushed to the intermediate space.
    h = torch.nonzero(~vertical).squeeze(-1)  # positions in `index`
    h_points = index[h]
    gap_expander, to_intermediate = model.get_slice_to_intermediate_transform()
    G = len(model.gap_expander_params.num_by_winding)
    thetas, zs, rs, rhos, sheets = [], [], [], [], []
    consistency = 0.0
    with torch.no_grad():
        for begin in range(0, h_points.numel(), CHUNK):
            sel = h_points[begin:begin + CHUNK]
            inter = _transform_shape_bucketed(to_intermediate, loss.zyx[sel])
            theta, radius, _ = get_theta_and_radii(inter[..., 1:], dr)
            n, rho = branch_target(loss.w_s[sel], theta)
            if begin == 0:
                consistency = float((gap_expander.inv(inter) - transform(loss.zyx[sel])).abs().max())
            thetas.append(theta)
            zs.append(inter[..., 0])
            rs.append(radius)
            rhos.append(rho)
            sheets.append((n + loss.c0).long())
    theta, z, r, rho, sheet = (torch.cat(x) for x in (thetas, zs, rs, rhos, sheets))
    print(f'intermediate split check: |gap_expander.inv(intermediate) - transform| max '
          f'{consistency:.2e} voxels')
    d_h = dist_before[h]
    phase_ok = accepted(rho)
    in_range = (sheet >= 1) & (sheet <= G - 1)
    holdout = holdout_fiber_mask[point_fiber[h]]
    within = d_h <= args.reject_turns
    candidate = ~holdout
    rejected_rho = candidate & ~phase_ok
    rejected_distance = candidate & phase_ok & ~within
    rejected_range = candidate & phase_ok & within & ~in_range
    used = candidate & phase_ok & within & in_range
    holdout_pins = holdout & phase_ok & within & in_range
    counts = {
        'h_largest_points': int(h.numel()),
        'holdout_fibers': int(count), 'holdout_points': int(holdout.sum()),
        'rejected_rho': int(rejected_rho.sum()),
        'rejected_distance': int(rejected_distance.sum()),
        'rejected_sheet_range': int(rejected_range.sum()),
        'rejected_sheet_below_1': int((rejected_range & (sheet < 1)).sum()),
        'rejected_sheet_above_G-1': int((rejected_range & (sheet > G - 1)).sum()),
        'used': int(used.sum()),
        'used_beyond_half_turn': int((used & (d_h > 0.5)).sum()),
        'holdout_pinnable': int(holdout_pins.sum()),
        'G': G, 'sheet_min': int(sheet.min()), 'sheet_max': int(sheet.max()),
        'evaluate_vs_intermediate_phase_disagree': int((phase_ok != ok_before[h]).sum()),
    }
    report['pins'] = counts
    print('pins: ' + ', '.join(f'{k} {v:,}' for k, v in counts.items()))

    residual_old = r - pin_radii(gap_expander, theta, z, sheet)
    near_pins = phase_ok & in_range & (d_h <= 0.5)
    report['lattice_cell_scatter'] = lattice_cell_scatter(
        gap_expander, sheet[near_pins], theta[near_pins], z[near_pins], residual_old[near_pins])
    far = phase_ok & in_range & (d_h > 0.5)
    report['far_pins'] = far_pin_distribution(
        sheet, loss.zyx[h_points, 0], point_fiber[h], far, phase_ok & in_range)
    print(f'within-lattice-cell scatter of H residuals (pins within half a turn): '
          f'{report["lattice_cell_scatter"]}')
    print(f'pins beyond half a turn: {report["far_pins"]["fibers_with_far_points"]:,} fibers, '
          f'{report["far_pins"]["fibers_entirely_far"]:,} entirely far, '
          f'{report["far_pins"]["fibers_partly_far"]:,} partly; by sheet {report["far_pins"]["by_sheet"]}; '
          f'by z {report["far_pins"]["by_z"]}')

    pins = {'theta': theta[used], 'z': z[used], 'r': r[used], 'sheet': sheet[used]}
    held = {'theta': theta[holdout_pins], 'z': z[holdout_pins], 'r': r[holdout_pins],
            'sheet': sheet[holdout_pins]}
    settings = settings_from_args(args, model.gap_expander_params.num_by_winding.max(),
                                  ctx.config['fiber_min_point_spacing'])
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
    s_after, ok_after = loss.evaluate_points(transform_after, dr, index)
    dist_after = (s_after - loss.c0).abs()
    gap_after = gap_stats(make_gap_expander(), drf)
    report['gaps'] = {'before': gap_before, 'after': gap_after}
    print(f'gaps before: {gap_before}\ngaps after:  {gap_after}')

    near = dist_before <= 0.5
    h_mask = ~vertical
    used_full = torch.zeros_like(h_mask)
    used_full[h] = used
    holdout_full = torch.zeros_like(h_mask)
    holdout_full[h] = holdout
    groups = {
        'all': torch.ones_like(h_mask), 'H': h_mask, 'V': vertical,
        'H within 0.5': h_mask & near, 'H beyond 0.5': h_mask & ~near,
        'V within 0.5': vertical & near, 'V beyond 0.5': vertical & ~near,
        'H pinned': used_full,
    }
    if count:
        groups['H holdout'] = holdout_full
        groups['H holdout within 0.5'] = holdout_full & near
        groups['H holdout beyond 0.5'] = holdout_full & ~near
    before = {k: distance_stats(dist_before[m], ok_before[m], drf) for k, m in groups.items()}
    after = {k: distance_stats(dist_after[m], ok_after[m], drf) for k, m in groups.items()}
    report['distance'] = {'before': before, 'after': after}
    print_table('largest component |s - c0| (turns / fit voxels; % within)', before, after)

    # Where the H points end up, split by their distance before pinning.
    landing = {}
    for name, m in (('H within 0.5', h_mask & near), ('H beyond 0.5', h_mask & ~near)):
        d = dist_after[m & ok_after]
        landing[name] = {'points': int(d.numel()),
                         'over_0.1': int((d > 0.1).sum()), 'over_0.5': int((d > 0.5).sum())}
    report['landing'] = landing
    print(f'H points after pinning, more than 0.1 / 0.5 turns from their sheet: {landing}')

    sample = torch.Generator(device='cpu').manual_seed(7)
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
        'holdout_fraction': args.holdout_fraction, 'holdout_seed': args.holdout_seed,
        'iterations': args.iterations, 'pins': counts}}
    if args.no_export:
        ctx._save_model('fitted', ctx.num_training_steps)
        report['satisfaction_after'] = ctx._fiber_satisfaction('fitted')
    else:
        ctx.write_final_outputs('fitted')
        with open(os.path.join(ctx.out_path, 'satisfaction_metrics_fitted.json')) as stream:
            report['satisfaction_after'] = json.load(stream)['summary']
    keys = ('satisfied_fiber_points_largest_cc_fraction', 'satisfied_fibers_largest_cc_fraction',
            'satisfied_fibers_largest_cc_point_weighted_fraction', 'fiber_largest_cc_mean_abs_offset',
            'fiber_largest_cc_off_fraction')
    for key in keys:
        b = (report['satisfaction_before'] or {}).get(key)
        a = (report['satisfaction_after'] or {}).get(key)
        print(f'satisfaction {key}: {b} -> {a}')
    with open(os.path.join(ctx.out_path, 'pinning_report.json'), 'w') as stream:
        json.dump(report, stream, indent=1,
                  default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(f'wrote {ctx.out_path}/pinning_report.json ({time.perf_counter() - started:.0f}s total)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
