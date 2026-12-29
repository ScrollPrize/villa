"""Re-fit a finished fit's gap table alone, with everything else frozen.

Loads a finished checkpoint and its fit inputs exactly as pin_gap_table.py
does (pin_gap_table.load_context: the checkpoint's resolved configuration,
pinned object-store inputs, winding solve, fiber loss), freezes every model
parameter, replaces the gap expander by a new lattice (single- or
multi-scale, as --overrides set model_gap_expander_logit_resolution,
model_gap_expander_coarse_logit_resolution and
model_gap_expander_coarse_lr_scale; by default the checkpoint's), started
either at the identity (--init cold) or from the checkpoint's gap field
(--init warm: copied, or for a multi-scale lattice split into the coarse
level's least-squares fit and the fine residual), and trains it for --steps
steps through the fit's own step (FitContext.step: the same losses at the
configuration's weights, gradients and optimizer), with a fresh learning-rate
schedule from --lr down to --lr-final-factor times it over the steps. The
loss configuration (the penalties' weights, norms, order) comes from
--overrides on top of the checkpoint's; those that shape what is read (e.g.
fiber_exclude_uuids_path) apply before the inputs load.

Then, in a NEW output directory, it writes the final outputs exactly as a fit
does (FitContext.write_final_outputs: a multi-scale table collapsed into one
single-scale table, the checkpoint annotated 'gap_refit', the satisfaction
metrics and the mesh export), so pin_gap_table.py and the other tools run on
the result, plus refit_report.json (arguments, overrides, timings, the loss
every --log-every steps, the satisfaction summaries before and after).

--train all instead continues every parameter of the loaded fit (no new
lattice, the optimizer state kept), and --train flow the same with the gap
expander frozen, so only the flow field (and dr and the linear logits)
moves. Both continue at the learning rate the fit ended at (the
configuration's schedule at the checkpoint's iteration,
fit_spiral.get_exponential_lr_at_step), held constant unless
--lr-final-factor is given; --lr sets another starting rate. The report
records the rate used and whether the gap expander's parameters had
optimizer state on load.

refit_report.json also holds, before and after, measured on fixed seeded
samples: the symmetric Dirichlet (pin_gap_table.dirichlet), the dense-normals
loss unweighted when the fit has one (dense_normals_value), and the largest
component's fiber distances along the sheet normal in fit voxels per family
(fiber_voxel_distances). The Dirichlet and normals samples are drawn in
spiral space, scaled by the current dr: before and after are the same draws
but, when dr trains, not literally the same scroll points.

The fiber loss's DT targets of the non-largest components are first taken
from the loaded fit (and refreshed at the configured interval after). The
steps are numbered on from the checkpoint's last iteration, so iteration-
gated losses are in their end-of-fit state.

Example:

  python refit_gap_table.py --checkpoint RUN/checkpoint_fitted.ckpt \\
      --inputs spiral-inputs.json --cache CACHE --out-dir NEW_RUN_DIR --steps 2000 \\
      --overrides '{"loss_weight_gap_surface_smoothness": 3.0}'
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

from config import Config
from pin_gap_table import load_context

# The model keys a refit may change: the gap lattice's own. Every other model
# setting shapes the frozen parameters.
GAP_LATTICE_KEYS = ('model_gap_expander_logit_resolution',
                    'model_gap_expander_coarse_logit_resolution',
                    'model_gap_expander_coarse_lr_scale')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--inputs', required=True, help='input manifest of the fit')
    parser.add_argument('--cache', required=True)
    parser.add_argument('--object-store', default=None,
                        help="default: the checkpoint's object_store_location")
    parser.add_argument('--out-dir', required=True, help='new output directory (must not exist)')
    parser.add_argument('--run-tag', default='refit')
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--overrides', default='{}',
                        help='configuration overrides: a JSON object, or the path of a JSON file')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--init', choices=('cold', 'warm'), default='cold',
                        help="'cold': the new table starts at the identity (uniform gaps); "
                             "'warm': at the checkpoint's gap field")
    parser.add_argument('--train', choices=('gap', 'all', 'flow'), default='gap',
                        help="'gap': only a new gap table trains (the rest frozen); 'all': every "
                             'parameter of the loaded fit trains on from the checkpoint (a warm '
                             'continuation of the whole model; no new gap lattice, --init warm '
                             "only, the optimizer state kept); 'flow': as 'all' with the gap "
                             'expander frozen')
    parser.add_argument('--lr', type=float, default=None,
                        help="initial learning rate (default: --train gap, the configuration's "
                             "optimizer_learning_rate; all and flow, the rate the fit ended at)")
    parser.add_argument('--lr-final-factor', type=float, default=None,
                        help="the learning rate's final factor over the steps (default: --train "
                             "gap, the configuration's optimizer_lr_final_factor; all and flow, "
                             '1, a constant rate; exponential schedule when '
                             'optimizer_exp_lr_schedule, else constant)')
    parser.add_argument('--log-every', type=int, default=200)
    parser.add_argument('--metric-points', type=int, default=400_000,
                        help='sample size of the before/after symmetric Dirichlet and dense-normals '
                             'measurements')
    parser.add_argument('--voxel-tolerances', type=float, nargs='+', default=(1.0, 2.0, 3.0, 5.0),
                        help='tolerances (fit voxels) of the before/after fiber distance metrics')
    parser.add_argument('--no-export', action='store_true',
                        help='save the checkpoint and run the fiber satisfaction pass only')
    return parser


def parse_overrides(text):
    if os.path.isfile(text):
        with open(text) as stream:
            text = stream.read()
    overrides = json.loads(text)
    if not isinstance(overrides, dict):
        raise SystemExit('--overrides must be a JSON object')
    return overrides


def check_override_keys(overrides):
    """Refuse unknown keys and model keys other than the gap lattice's."""
    unknown = sorted(set(overrides) - set(Config().as_dict()))
    if unknown:
        raise SystemExit(f'unknown configuration keys: {unknown}')
    frozen = sorted(key for key in overrides
                    if key.startswith('model_') and key not in GAP_LATTICE_KEYS)
    if frozen:
        raise SystemExit(f'a refit cannot change the frozen model: {frozen}')


def check_overrides(config, overrides):
    """check_override_keys, then validate ``config`` with the overrides.
    Returns the configuration with the overrides."""
    check_override_keys(overrides)
    merged = dict(config)
    merged.update(overrides)
    try:
        Config(merged)
    except ValueError as error:
        raise SystemExit(f'invalid overrides: {error}')
    return merged


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def warm_start(ctx, new, previous):
    """Write the previous gap field (``previous``: the old lattice's
    GapExpanderParams, read through the old transform) into ``new``: the
    same field at the same resolution, else resampled onto it
    (gap_pinning.resample_gap_table); a multi-scale ``new`` gets the
    least-squares coarse fit of that table (fit_coarse_logits) and the fine
    residual. Returns the largest |change| of the combined pinned table
    against the single-scale target, in logits."""
    from transforms import fit_coarse_logits, pinned_scaled_gap_logits
    model = ctx.spiral_and_transform
    lr_scale = ctx.config['model_gap_expander_lr_scale']
    resolution = ctx.config['model_gap_expander_logit_resolution']
    with torch.no_grad():
        if tuple(previous.logits.shape) == tuple(new.logits.shape):
            table = previous.combined_logits().detach().clone()
        else:
            from gap_pinning import resample_gap_table
            single = model.make_gap_expander_params(resolution).to(ctx.device)
            resample_gap_table(model.make_gap_expander(previous),
                               model.make_gap_expander(single), single.logits)
            table = single.logits.detach().clone()
        table = pinned_scaled_gap_logits(table, 1.0)
        if new.coarse_logits is None:
            new.logits.copy_(table)
        else:
            new.coarse_logits.copy_(
                fit_coarse_logits(table, new.coarse_factor).to(new.coarse_logits)
                / new.coarse_scale)
            new.logits.copy_(table - new.coarse_part())
        error = (pinned_scaled_gap_logits(new.combined_logits(), lr_scale)
                 - pinned_scaled_gap_logits(table, lr_scale)).abs().max() / lr_scale
    return float(error)


def dense_normals_value(ctx, transform, dr, points, seed=0x5D2):
    """The dense-normals loss (losses.iter_lasagna_losses), unweighted, over
    a fixed seeded sample of exactly ``points`` points in chunks
    (pin_gap_table.chunk_sizes; the chunk means weighted by their sizes);
    None when the fit has no active normals loss (input_use_normals off, a
    zero weight, no Lasagna volume or no outer winding, where
    iter_lasagna_losses would yield a stand-in 0). The points are drawn in
    spiral space scaled by ``dr``: the same seed gives the same draws, the
    same scroll points only at the same dr and transform."""
    from losses import iter_lasagna_losses
    from pin_gap_table import chunk_sizes
    if not (getattr(ctx, 'dense_normals_enabled', False)
            and float(ctx.config['loss_weight_dense_normals']) > 0
            and getattr(ctx, 'lasagna_volume', None) is not None
            and getattr(ctx, 'shell_outer_winding_idx', None) is not None):
        return None
    values, sizes = [], []
    with torch.random.fork_rng(devices=[ctx.device] if ctx.device.type == 'cuda' else []):
        torch.manual_seed(seed)
        with torch.no_grad():
            for size in chunk_sizes(points):
                for name, value in iter_lasagna_losses(
                        transform, dr, ctx.lasagna_volume, ctx.shell_outer_winding_idx,
                        size, compute_spacing=False, compute_normals=True,
                        cfg=ctx.config, z_begin=ctx.z_begin, z_end=ctx.z_end,
                        spiral_z_remap=getattr(ctx, 'spiral_z_remap', None)):
                    if name == 'dense_normals':
                        values.append(float(value))
                        sizes.append(size)
    if not values:
        return None
    return float(np.average(values, weights=sizes))


def fiber_voxel_distances(ctx, tolerances):
    """The largest component's distances to their target sheets along the
    normal in fit voxels, per family (All, H, V; V at the fixed offset),
    as pin_gap_table reports them (collect_points,
    normal_distance_fit_voxels, voxel_metrics); None without the fiber loss.
    The per-point arrays are gathered and measured on the CPU (the
    transform evaluated in chunks on the model device), so the GPU holds
    one chunk of points beside the model, whatever the point count."""
    from pin_gap_table import collect_points, normal_distance_fit_voxels, voxel_metrics
    loss = getattr(ctx, 'fiber_cc_loss', None)
    if loss is None or not ctx._fiber_loss_active():
        return None
    points = collect_points(ctx, out_device='cpu', pin_fields=False)
    dr = float(ctx.spiral_and_transform.get_dr_per_winding().detach())
    distance = normal_distance_fit_voxels(points['s'], loss.c0, dr, points['stretch'])
    vertical = points['vertical']
    out = {name: voxel_metrics(distance, points['ok'], points['fiber'], mask, tolerances)
           for name, mask in (('All', torch.ones_like(vertical)), ('H', ~vertical),
                              ('V', vertical)) if bool(mask.any())}
    del points, distance
    if ctx.device.type == 'cuda':
        torch.cuda.empty_cache()
    return out


def ended_lr(config, completed_steps):
    """The base learning rate of ``config``'s schedule after
    ``completed_steps`` steps (the rate a fit checkpointed there ended at):
    fit_spiral.get_exponential_lr_at_step with optimizer_exp_lr_schedule,
    else the constant optimizer_learning_rate."""
    from fit_spiral import get_exponential_lr_at_step
    if not config['optimizer_exp_lr_schedule']:
        return float(config['optimizer_learning_rate'])
    return get_exponential_lr_at_step(
        config['optimizer_learning_rate'], config['optimizer_lr_final_factor'],
        completed_steps, config['optimizer_num_training_steps'])


def measure(ctx, args):
    """The before/after measurements of the report: symmetric Dirichlet,
    dense normals (or None) and the fiber voxel distances."""
    from pin_gap_table import dirichlet
    model = ctx.spiral_and_transform
    transform = model.get_slice_to_spiral_transform()
    dr = model.get_dr_per_winding().detach()
    started = time.perf_counter()
    out = {'sym_dirichlet': dirichlet(ctx, transform, dr, args.metric_points),
           'dense_normals': dense_normals_value(ctx, transform, dr, args.metric_points),
           'fiber_voxels': fiber_voxel_distances(ctx, tuple(args.voxel_tolerances))}
    out['seconds'] = time.perf_counter() - started
    return out


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error('--steps must be positive')
    overrides = parse_overrides(args.overrides)
    check_override_keys(overrides)
    if args.train != 'gap' and (args.init != 'warm' or any(k in overrides for k in GAP_LATTICE_KEYS)):
        parser.error(f'--train {args.train} continues the loaded model: --init warm, no gap-lattice '
                     'overrides')
    from fit_spiral import realign_optimizer_lr_schedule, replace_gap_expander_params

    # Settings that shape what is read (e.g. fiber_exclude_uuids_path) must
    # be in place before the inputs load; the gap lattice is replaced later.
    ctx = load_context(parser, args, config_updates={
        key: value for key, value in overrides.items() if key not in GAP_LATTICE_KEYS})
    started = ctx.load_started
    print(f'loaded in {time.perf_counter() - started:.0f}s')
    merged = check_overrides(ctx.config, overrides)
    model = ctx.spiral_and_transform
    report = {'args': vars(args), 'overrides': overrides,
              'source_gap_lattice': {key: ctx.config[key] for key in GAP_LATTICE_KEYS},
              'gap_expander_optimizer_state_on_load': any(
                  bool(ctx.optimiser.state.get(param))
                  for param in model.gap_expander_params.parameters())}
    report['satisfaction_reference'] = ctx._fiber_satisfaction('reference')

    # The fiber loss's other-component targets under the loaded fit.
    iteration0 = int(ctx.num_training_steps)
    if ctx.fiber_cc_loss is not None:
        ctx.fiber_cc_loss.refresh_targets(
            model.get_slice_to_spiral_transform(), model.get_dr_per_winding().detach(),
            iteration0)

    ctx.config.update(merged)
    report['measured_before'] = measure(ctx, args)
    print(f'before: {json.dumps(report["measured_before"])[:2000]}')
    if args.train == 'flow':
        for param in model.gap_expander_params.parameters():
            param.requires_grad_(False)
    if args.train == 'gap':
        # Freeze everything, then put the new (trainable) gap lattice in.
        for param in model.parameters():
            param.requires_grad_(False)
        previous = model.gap_expander_params
        new = model.make_gap_expander_params(
            ctx.config['model_gap_expander_logit_resolution'],
            ctx.config['model_gap_expander_coarse_logit_resolution'],
            ctx.config['model_gap_expander_coarse_lr_scale']).to(ctx.device)
        if args.init == 'warm':
            report['warm_start_max_logit_error'] = warm_start(ctx, new, previous)
            print(f'warm start: max |combined - source| {report["warm_start_max_logit_error"]:.2e} logits')
        replace_gap_expander_params(ctx, new)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    print(f'trainable: {trainable}; gap lattice '
          + ', '.join(f'{key} {ctx.config[key]}' for key in GAP_LATTICE_KEYS))

    if args.train == 'gap':
        default_lr = float(ctx.config['optimizer_learning_rate'])
        default_final_factor = float(ctx.config['optimizer_lr_final_factor'])
    else:
        # A continuation picks up where the fit's schedule left off.
        default_lr = ended_lr(ctx.config, iteration0)
        default_final_factor = 1.0
    lr = float(args.lr if args.lr is not None else default_lr)
    final_factor = float(args.lr_final_factor if args.lr_final_factor is not None
                         else default_final_factor)
    ctx.lr_scheduler, _ = realign_optimizer_lr_schedule(
        ctx.optimiser, ctx.lr_scheduler, initial_lr=lr, final_factor=final_factor,
        completed_steps=0, training_horizon=args.steps,
        exponential=bool(ctx.config['optimizer_exp_lr_schedule']))
    report['lr'] = {'initial': lr, 'final_factor': final_factor,
                    'initial_source': ('--lr' if args.lr is not None else
                                       'configuration' if args.train == 'gap' else 'fit_end')}
    print(f"learning rate {lr:.4g} ({report['lr']['initial_source']}), final factor "
          f'{final_factor:g}; gap expander optimizer state on load: '
          f"{report['gap_expander_optimizer_state_on_load']}")
    # The fit's per-step flow-group settings read the base learning rate from
    # the configuration (the frozen flow groups take no steps either way).
    ctx.config.update({'optimizer_learning_rate': lr})

    seed_everything(args.seed)
    history = []
    if ctx.device.type == 'cuda':
        torch.cuda.synchronize()
    train_started = time.perf_counter()
    for step in range(args.steps):
        iteration = iteration0 + step
        loss, losses, _, _ = ctx.step(iteration)
        if step % args.log_every == 0 or step == args.steps - 1:
            row = {'step': step, 'loss': float(loss),
                   **{name: float(value) for name, value in losses.items()}}
            history.append(row)
            elapsed = time.perf_counter() - train_started
            print(f'step {step}/{args.steps} ({(step + 1) / elapsed:.2f} it/s): '
                  + ', '.join(f'{k} {v:.4g}' for k, v in row.items() if k != 'step'))
            sys.stdout.flush()
    if ctx.device.type == 'cuda':
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - train_started
    report['training'] = {'steps': args.steps, 'seconds': train_seconds,
                          'iterations_per_second': args.steps / train_seconds,
                          'history': history}
    if ctx.device.type == 'cuda':
        report['training']['peak_cuda_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
    print(f'trained {args.steps} steps in {train_seconds:.0f}s '
          f'({args.steps / train_seconds:.2f} it/s)')

    # Restore the configuration's own learning rate: the saved checkpoint
    # describes the fit, not this re-fit's schedule.
    ctx.config.update({'optimizer_learning_rate': merged['optimizer_learning_rate']})
    ctx.checkpoint_annotations = {'gap_refit': {
        'source_checkpoint': os.path.abspath(args.checkpoint),
        'train': args.train, 'init': args.init, 'steps': args.steps, 'seed': args.seed,
        'lr': report['lr'], 'overrides': overrides,
        'gap_lattice': {key: ctx.config[key] for key in GAP_LATTICE_KEYS}}}
    report['gap_lattice'] = dict(ctx.checkpoint_annotations['gap_refit']['gap_lattice'])
    if args.no_export:
        ctx.collapse_gap_expander_scales()
        ctx._save_model('fitted', ctx.num_training_steps)
        report['satisfaction_after'] = ctx._fiber_satisfaction('fitted')
    else:
        ctx.write_final_outputs('fitted')
        with open(os.path.join(ctx.out_path, 'satisfaction_metrics_fitted.json')) as stream:
            report['satisfaction_after'] = json.load(stream)['summary']
    report['measured_after'] = measure(ctx, args)
    for key in ('sym_dirichlet', 'dense_normals'):
        print(f'{key}: {report["measured_before"][key]} -> {report["measured_after"][key]}')
    for family, after in (report['measured_after']['fiber_voxels'] or {}).items():
        before = report['measured_before']['fiber_voxels'][family]
        print(f'fiber distance {family} (fit voxels): median {before.get("median_voxels")} -> '
              f'{after.get("median_voxels")}, p90 {before.get("p90_voxels")} -> '
              f'{after.get("p90_voxels")}')
    for key in ('satisfied_fiber_points_largest_cc_fraction', 'satisfied_fibers_largest_cc_fraction',
                'fiber_largest_cc_mean_abs_offset'):
        before = (report['satisfaction_reference'] or {}).get(key)
        after = (report['satisfaction_after'] or {}).get(key)
        print(f'satisfaction {key}: {before} -> {after}')
    with open(os.path.join(ctx.out_path, 'refit_report.json'), 'w') as stream:
        json.dump(report, stream, indent=1,
                  default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(f'wrote {ctx.out_path}/refit_report.json '
          f'({time.perf_counter() - started:.0f}s total)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
