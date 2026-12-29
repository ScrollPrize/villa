"""The scroll presets in configs/ reproduce the fits they were taken from.

tests/data/scroll_preset_recipes.json records each recipe as it was run before
the presets existed: the Config defaults of that code and the override file
the chain passed in FIT_SPIRAL_CONFIG_OVERRIDES. Today's defaults plus the
preset must resolve to the same configuration, key for key, so a change of a
default that would change one of these fits fails here.
"""
import json
from pathlib import Path

import pytest

from config import Config

SPIRAL_DIR = Path(__file__).resolve().parents[1]
RECIPES = json.loads(
    (Path(__file__).with_name('data') / 'scroll_preset_recipes.json').read_text())


@pytest.mark.parametrize('name', sorted(RECIPES['overrides']))
def test_preset_resolves_to_the_recorded_recipe(name):
    expected = RECIPES['defaults'] | RECIPES['overrides'][name]
    resolved = Config(SPIRAL_DIR / 'configs' / f'{name}.json').as_dict()
    # Keys added after the recipe was recorded are not part of it.
    assert set(expected) <= set(resolved)
    assert {key: resolved[key] for key in expected} == expected


# Settings all three fits share that stay out of the defaults: the inputs a
# fit uses (patch-, shell- and winding-inference-based fits keep their
# defaults), the pyramid level, the regularisation sample count and export
# step (the CPU test fits are sized for the defaults) and the track core
# exclusion.
SHARED_PRESET_KEYS = {
    'input_use_verified_patches', 'input_use_outer_shell',
    'input_use_winding_inference', 'dense_spacing_mode',
    'loss_weight_dense_spacing', 'loss_weight_shell_outer', 'fit_volume_level',
    'sample_count_regularisation_points', 'output_step_size',
    'track_inner_exclusion_radius',
}


def test_presets_hold_what_differs_between_scrolls_and_the_shared_inputs():
    presets = {name: json.loads((SPIRAL_DIR / 'configs' / f'{name}.json').read_text())
               for name in RECIPES['overrides']}
    defaults = Config().as_dict()
    shared = set()
    for key in set().union(*presets.values()):
        values = [preset.get(key, defaults[key]) for preset in presets.values()]
        if len({json.dumps(value) for value in values}) == 1:
            shared.add(key)
    assert shared == SHARED_PRESET_KEYS
    assert all(defaults[key] != presets['pherc0332'][key] for key in shared)


def test_paris4_fiber_exclusion_list_is_committed():
    path = json.loads((SPIRAL_DIR / 'configs' / 'pherc_paris4.json').read_text())[
        'fiber_exclude_uuids_path']
    from fiber_solve_inputs import read_fiber_uuid_list
    assert len(read_fiber_uuid_list(str(SPIRAL_DIR / path))) == 7


def test_paris3_whole_scroll_preset_is_the_low_slab_preset_with_the_scroll_wide_settings():
    """pherc_paris3 is pherc_paris3_lowz over the whole scroll: the z window and flow radius of the whole-height
    fit, the radial-fade umbilicus transform (the core is kinked twice) and the solve's fibers to drop."""
    slab = json.loads((SPIRAL_DIR / 'configs' / 'pherc_paris3_lowz.json').read_text())
    whole = json.loads((SPIRAL_DIR / 'configs' / 'pherc_paris3.json').read_text())
    differing = {key: whole[key] for key in whole if slab.get(key) != whole[key]}
    assert differing == {
        'z_end': 16850, 'model_flow_bounds_radius': 5000,
        'model_umbilicus_transform': 'radial_fade', 'model_umbilicus_fade_radius_fraction': 0.75,
        'model_umbilicus_fade_axis_sigma_fraction': 0.5,
        'fiber_exclude_uuids_path': 'configs/pherc_paris3_exclude_fibers.txt'}
    assert set(slab) <= set(whole)
    resolved = Config(SPIRAL_DIR / 'configs' / 'pherc_paris3.json').as_dict()
    assert {key: resolved[key] for key in whole} == whole
    from fiber_solve_inputs import read_fiber_uuid_list
    assert len(read_fiber_uuid_list(str(SPIRAL_DIR / whole['fiber_exclude_uuids_path']))) == 4


def test_paris3_flatten_arguments_select_stretch_confidence_and_the_default_does_not():
    import shlex
    import flatten_fast
    args = shlex.split((SPIRAL_DIR / 'configs' / 'pherc_paris3.flatten_args').read_text())
    config = (SPIRAL_DIR / args[args.index('--config') + 1]).resolve()
    stages = json.loads(config.read_text())['stages']
    assert all(stage['args']['flatten_stretch_confidence_power'] > 0 for stage in stages)
    assert args[args.index('--handoff') + 1] == 'residual'
    default = json.loads(Path(flatten_fast.DEFAULT_CONFIG).read_text())['stages']
    assert all('flatten_stretch_confidence_power' not in stage['args'] for stage in default)
    assert not list((SPIRAL_DIR / 'configs').glob('pherc_paris4.flatten_args'))
    assert not list((SPIRAL_DIR / 'configs').glob('pherc0332.flatten_args'))
