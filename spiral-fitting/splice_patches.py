"""Splice an object store's patches into the outputs of a finished patch-free fit.

    python splice_patches.py --checkpoint run/checkpoint_fitted.ckpt --inputs spiral-inputs.json \\
        --cache CACHE --object-store patches.vcobj --out-dir NEW [--patch-tags TAG ...]

A fit trained without patches (input_use_verified_patches off, e.g. the
fibers-only fit, or a checkpoint pin_gap_table.py wrote from one) exports
`_spliced` meshes equal to the plain ones: there is nothing to splice. This
loads the finished checkpoint with the store's patches selected and writes the
end-of-fit outputs again (the satisfaction passes and the mesh export with its
`_spliced` variant) into a new run directory. The patches are used for the
splice and its patch-satisfaction evaluation only: nothing is trained and the
model is not changed. The patches may come from a different store than the
fit's (--object-store) and may be selected by tag (--patch-tags, as
object_store_patch_tags); the fit volume is inferred from the frames the
selected objects declare.
"""
import argparse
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
    return parser


def splice_config(checkpoint_config, object_store=None, patch_tags=None):
    """The checkpoint's configuration with the patches switched on for the
    outputs: the store and tags given, the fit volume inferred from the
    selected objects, and the changed surface selection allowed on resume."""
    from config import Config
    config = Config().as_dict()
    config.update(checkpoint_config)
    config.update({'input_use_verified_patches': True, 'input_disable_patches': False,
                   'fit_volume_uuid': None, 'object_store_allow_changed_inputs': True})
    if object_store is not None:
        config['object_store_location'] = object_store
    if patch_tags is not None:
        config['object_store_patch_tags'] = list(patch_tags)
    return config


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    from checkpoint_io import load_checkpoint_cpu
    from checkpoint_migrations import tolerate_checkpoint_config
    from config import FitConfig
    from fit_session import load_input_manifest
    from fit_spiral import FitContext

    started = time.perf_counter()
    checkpoint, _ = tolerate_checkpoint_config(load_checkpoint_cpu(args.checkpoint))
    config = splice_config(checkpoint['resolved_config'], args.object_store, args.patch_tags)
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
    ctx.write_final_outputs('fitted')
    print(f'done in {time.perf_counter() - started:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
