"""Splice an object store's patches into the outputs of a finished patch-free fit.

    python splice_patches.py --checkpoint run/checkpoint_fitted.ckpt --inputs spiral-inputs.json \\
        --cache CACHE --object-store patches.vcobj --out-dir NEW [--patch-tags TAG ...] \\
        [--batch-size N] [--workers W] [--splice-radius-tolerance R] \\
        [--splice-distance-tolerance D] [--splice-quad-fraction F] [--splice-boundary-fraction B] \\
        [--splice-satisfied-quads-only]

A fit trained without patches (input_use_verified_patches off, e.g. the
fibers-only fit, or a checkpoint pin_gap_table.py wrote from one) exports
`_spliced` meshes equal to the plain ones: there is nothing to splice. This
loads the finished checkpoint as it was fitted and writes the end-of-fit
outputs again (the satisfaction passes and the mesh export with its
`_spliced` variant) into a new run directory, with the store's patches in
place of the fit's own (none). The patches are used for the splice and its
patch-satisfaction evaluation only: nothing is trained and the model is not
changed. The patches may come from a different store than the fit's
(--object-store) and may be selected by tag (--patch-tags, as
object_store_patch_tags); they must declare the fit's volume.

The selection is pinned once at the store's head (or --patch-position), then
read, evaluated and spliced --batch-size patches at a time (object_store_inputs.PatchBatches,
satisfaction_metrics.splice_patch_batches), with --workers processes
materializing batches ahead of the evaluation, so the number of patches is
not bounded by memory. The outputs are those of one pass over all of them (a
grid cell several patches cover takes the last in UUID order either way),
except the PNG overlay, which is not written. ``splice_inputs.json`` in the run directory
records the patch store, its pinned position, the selection and the
splicing thresholds.

A patch is spliced when it passes the splicing profile
(spiral_helpers.splice_eligible_patches): at least --splice-quad-fraction of
its quads in the z ROI, or --splice-boundary-fraction of its boundary quads,
are satisfied; a quad (its centre) is satisfied when its shifted radius is
within --splice-radius-tolerance windings of the patch's target winding and
within --splice-distance-tolerance fit voxels (scan space) of the target
winding's point. Unset options keep the defaults
(satisfaction_metrics.SPLICING_METRICS_CONFIG, then metrics_config). The
splice writes every quad of a patch it uses, or with
--splice-satisfied-quads-only only its satisfied quads, so no spliced vertex
moves more than the radius tolerance across the windings.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--checkpoint', required=True, help='a finished fit (no training steps left)')
    parser.add_argument('--inputs', required=True, help='the input manifest of the fit')
    parser.add_argument('--cache', required=True)
    parser.add_argument('--object-store', default=None,
                        help='the store holding the patches (default: the one the checkpoint records)')
    parser.add_argument('--out-dir', required=True, help='new run directory for the outputs')
    parser.add_argument('--run-tag', default=None)
    parser.add_argument('--patch-tags', nargs='+', default=None,
                        help='also select the active patches carrying any of these tags')
    parser.add_argument('--patch-position', default=None,
                        help='read the patch store at this position (JSON {store, generation, '
                             'commit_sequence}, as splice_inputs.json records it) instead of its head')
    parser.add_argument('--batch-size', type=int, default=20000,
                        help='patches read, evaluated and spliced at a time')
    parser.add_argument('--workers', type=int, default=1,
                        help='processes materializing patch batches ahead of the evaluation')
    for option, key, meaning in SPLICE_THRESHOLD_OPTIONS:
        parser.add_argument(option, type=float, default=None, dest=key,
                            help=f'splicing profile: {meaning} (default: SPLICING_METRICS_CONFIG / metrics_config)')
    parser.add_argument('--patch-uuids-file', default=None,
                        help='select only the patches whose UUIDs this text file lists, one per line '
                             '(not split across batches: --batch-size must be at least their count)')
    parser.add_argument('--splice-fiber-relevant', action='store_true',
                        help='judge a patch only on its quads touching a horizontal fiber that lies on the fit, '
                             'on its target winding (satisfaction_metrics.FiberRelevance)')
    parser.add_argument('--splice-fiber-touch', type=float, default=3.0,
                        help='with --splice-fiber-relevant: cell size (fit voxels) of the touch test')
    parser.add_argument('--splice-fiber-on-spiral', type=float, default=2.0,
                        help='with --splice-fiber-relevant: a fiber point lies on the fit within this many fit voxels '
                             'of its winding in spiral space')
    parser.add_argument('--splice-fiber-min-quads', type=int, default=4,
                        help='with --splice-fiber-relevant: the least touched quads of a spliced patch')
    parser.add_argument('--splice-residual-cap', type=float, default=1.0,
                        help='with --splice-fiber-relevant: splice only quads within this many windings of the target')
    parser.add_argument('--splice-satisfied-quads-only', action='store_true', default=None,
                        dest='splice_satisfied_quads_only',
                        help="splice only the satisfied quads of the patches used (default: all their quads)")
    return parser


# splice_patches.py options replacing the splicing profile's thresholds
# (satisfaction_metrics.splicing_thresholds), keyed as metrics_config.
SPLICE_THRESHOLD_OPTIONS = (
    ('--splice-radius-tolerance', 'satisfaction_radius_tolerance',
     "a quad's largest shifted-radius distance to the target winding, in windings"),
    ('--splice-distance-tolerance', 'satisfaction_distance_tolerance',
     "a quad's largest scan-space distance to the target winding's point, in fit voxels"),
    ('--splice-quad-fraction', 'satisfied_patch_quad_fraction',
     "the least fraction of a patch's z-ROI quads satisfied"),
    ('--splice-boundary-fraction', 'boundary_satisfied_patch_quad_fraction',
     "the least fraction of a patch's boundary quads satisfied (else)"),
)


def splicing_overrides(args):
    """The splicing thresholds the command line sets."""
    keys = [key for _, key, _ in SPLICE_THRESHOLD_OPTIONS] + ['splice_satisfied_quads_only']
    return {key: getattr(args, key) for key in keys if getattr(args, key) is not None}


def fiber_relevance(ctx, args):
    """satisfaction_metrics.FiberRelevance of the fit's horizontal fiber
    points that lie on the fit."""
    import math
    import torch
    from sample_spiral import get_theta_and_radii
    from satisfaction_metrics import FiberRelevance
    loss = ctx.fiber_cc_loss
    model = ctx.spiral_and_transform
    transform = model.get_slice_to_spiral_transform()
    dr = model.get_dr_per_winding().detach()
    index = torch.nonzero(~loss.vertical).squeeze(-1)
    projected = []
    with torch.no_grad():
        for begin in range(0, index.numel(), 1 << 20):
            spiral = transform(loss.zyx[index[begin:begin + (1 << 20)]])
            theta, _, shifted = get_theta_and_radii(spiral[..., 1:], dr)
            target = torch.round(shifted / dr) * dr
            on = (shifted - target).abs() <= args.splice_fiber_on_spiral
            radius = target + theta / (2 * math.pi) * dr
            projected.append(torch.stack(
                [spiral[..., 0], torch.sin(theta) * radius, torch.cos(theta) * radius], dim=-1)[on])
    projected = torch.cat(projected)
    print(f'fiber-relevant splice: {index.numel():,} horizontal fiber points, {projected.shape[0]:,} on the fit '
          f'(within {args.splice_fiber_on_spiral:g} fit voxels)', flush=True)
    return FiberRelevance(projected, args.splice_fiber_touch, args.splice_fiber_min_quads,
                          args.splice_residual_cap)


def splice_config(checkpoint_config, object_store=None, patch_tags=None, position=None):
    """The checkpoint's configuration with the patches switched on: the
    store, tags and store position given (else the store's head), the fit
    volume inferred from the selected objects, and the changed surface
    selection allowed on resume."""
    from config import Config
    config = Config().as_dict()
    config.update(checkpoint_config)
    config.update({'input_use_verified_patches': True, 'input_disable_patches': False,
                   'fit_volume_uuid': None, 'object_store_allow_changed_inputs': True,
                   'object_store_input_position': position})
    if object_store is not None:
        config['object_store_location'] = object_store
    if patch_tags is not None:
        config['object_store_patch_tags'] = list(patch_tags)
    return config


def fitted_config(checkpoint_config):
    """The configuration the finished fit is loaded with: the checkpoint's,
    which must select no patches (a fit trained with patches has spliced
    them already)."""
    from config import Config
    from object_store_inputs import request_from_config
    config = Config().as_dict()
    config.update(checkpoint_config)
    if request_from_config(config).selector('surface').uuids != ():
        raise ValueError('the checkpoint was fitted with patches: splice a patch-free fit')
    return config


def load_finished_fit(checkpoint_path, inputs, cache, out_dir, run_tag=None, object_store=None,
                      patch_tags=None, patch_position=None):
    """The finished patch-free fit of ``checkpoint_path`` loaded for its
    end-of-fit outputs into run directory ``out_dir`` (a FitContext with its
    device state built), and the configuration selecting the store's patches
    for it (splice_config, declaring the fit's volume). Raises ValueError for
    a checkpoint fitted with patches or with training steps left."""
    from checkpoint_io import load_checkpoint_cpu
    from checkpoint_migrations import tolerate_checkpoint_config
    from config import FitConfig
    from fit_session import load_input_manifest
    from fit_spiral import FitContext

    checkpoint, _ = tolerate_checkpoint_config(load_checkpoint_cpu(checkpoint_path))
    config = fitted_config(checkpoint['resolved_config'])
    patch_config = splice_config(checkpoint['resolved_config'], object_store, patch_tags, patch_position)
    del checkpoint
    scroll_spec, input_paths = load_input_manifest(inputs, cache_directory=cache)
    input_paths = replace(input_paths, cache_directory=cache)
    ctx = FitContext(FitConfig(config), scroll=scroll_spec, paths=input_paths,
                     resume_path=checkpoint_path, run_dir=out_dir, run_tag=run_tag,
                     cache_dir=cache)
    ctx.check_cuda_ready()
    ctx.load_host_inputs()
    ctx.prepare_output()
    ctx.build_device_state()
    if ctx.num_training_steps != ctx.start_iteration:
        raise ValueError('the checkpoint has training steps left: splice a finished fit')
    # The patches must declare the fit's volume (its own inputs' volume).
    fit_volume = (ctx.object_store_inputs.manifest or {}).get('volume_uuid') or config['fit_volume_uuid']
    if fit_volume:
        patch_config['fit_volume_uuid'] = fit_volume
    return ctx, patch_config


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    from object_store_inputs import PatchBatches
    from satisfaction_metrics import splicing_thresholds

    started = time.perf_counter()
    overrides = splicing_overrides(args)
    thresholds = splicing_thresholds(overrides)
    try:
        ctx, patch_config = load_finished_fit(
            args.checkpoint, args.inputs, args.cache, args.out_dir, args.run_tag, args.object_store,
            args.patch_tags, json.loads(args.patch_position) if args.patch_position else None)
    except ValueError as error:
        parser.error(str(error))
    print(f'loaded in {time.perf_counter() - started:.0f}s', flush=True)

    if args.patch_uuids_file:
        with open(args.patch_uuids_file) as f:
            patch_config['object_store_patch_uuids'] = [line.strip() for line in f if line.strip()]
    relevance = None
    if args.splice_fiber_relevant:
        import satisfaction_metrics
        relevance = satisfaction_metrics.FIBER_RELEVANCE = fiber_relevance(ctx, args)
    batches = PatchBatches(patch_config, batch_size=args.batch_size, workers=args.workers,
                           cache_directory=args.cache)
    for line in batches.lines:
        print(line)
    print(f'splicing {len(batches):,} patches of {patch_config["object_store_location"]} '
          f'in batches of {args.batch_size:,} ({args.workers} worker(s))', flush=True)
    with open(os.path.join(ctx.out_path, 'splice_inputs.json'), 'w') as f:
        json.dump({'object_store_location': patch_config['object_store_location'],
                   'position': batches.pins.position.provenance(),
                   'patch_tags': patch_config['object_store_patch_tags'],
                   'patch_uuids': patch_config['object_store_patch_uuids'],
                   'fit_volume_uuid': patch_config['fit_volume_uuid'],
                   'selected_patches': len(batches),
                   'splicing_thresholds': thresholds,
                   'fiber_relevant': None if relevance is None else {
                       'touch': args.splice_fiber_touch, 'on_spiral': args.splice_fiber_on_spiral,
                       'min_quads': args.splice_fiber_min_quads, 'residual_cap': args.splice_residual_cap}}, f, indent=2)
    print(f'splicing thresholds: {thresholds}', flush=True)
    ctx.write_final_outputs('fitted', patch_batches=batches, splicing_overrides=overrides)
    if relevance is not None:
        for line in relevance.lines():
            print(line)
    print(f'done in {time.perf_counter() - started:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
