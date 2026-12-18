"""Splice an object store's patches into the outputs of a finished patch-free fit.

    python splice_patches.py --checkpoint run/checkpoint_fitted.ckpt --inputs spiral-inputs.json \\
        --cache CACHE --object-store patches.vcobj --out-dir NEW [--patch-tags TAG ...] \\
        [--batch-size N] [--workers W]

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
records the patch store, its pinned position and the selection.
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
    return parser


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


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    from checkpoint_io import load_checkpoint_cpu
    from checkpoint_migrations import tolerate_checkpoint_config
    from config import FitConfig
    from fit_session import load_input_manifest
    from fit_spiral import FitContext
    from object_store_inputs import PatchBatches

    started = time.perf_counter()
    checkpoint, _ = tolerate_checkpoint_config(load_checkpoint_cpu(args.checkpoint))
    try:
        config = fitted_config(checkpoint['resolved_config'])
    except ValueError as error:
        parser.error(str(error))
    patch_config = splice_config(checkpoint['resolved_config'], args.object_store, args.patch_tags,
                                 json.loads(args.patch_position) if args.patch_position else None)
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
        parser.error('the checkpoint has training steps left: splice a finished fit')
    print(f'loaded in {time.perf_counter() - started:.0f}s', flush=True)

    # The patches must declare the fit's volume (its own inputs' volume).
    fit_volume = (ctx.object_store_inputs.manifest or {}).get('volume_uuid') or config['fit_volume_uuid']
    if fit_volume:
        patch_config['fit_volume_uuid'] = fit_volume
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
                   'selected_patches': len(batches)}, f, indent=2)
    ctx.write_final_outputs('fitted', patch_batches=batches)
    print(f'done in {time.perf_counter() - started:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
