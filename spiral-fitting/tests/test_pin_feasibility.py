import itertools
import math

import numpy as np
import torch

import pin_feasibility as pf

DR = 20.0


def _pava_min_gap(y, w, m):
    """Reference: brute-force weighted isotonic regression with min gap on
    the present entries (small cases), by pool-adjacent-violators."""
    idx = [i for i in range(len(y)) if w[i] > 0]
    z = [y[i] - i * m for i in idx]
    blocks = [[z[k], w[idx[k]], [k]] for k in range(len(idx))]
    merged = True
    while merged:
        merged = False
        for b in range(len(blocks) - 1):
            if blocks[b][0] > blocks[b + 1][0]:
                v0, w0, m0 = blocks[b]
                v1, w1, m1 = blocks[b + 1]
                blocks[b:b + 2] = [[(v0 * w0 + v1 * w1) / (w0 + w1), w0 + w1, m0 + m1]]
                merged = True
                break
    out = {}
    for v, _, members in blocks:
        for k in members:
            out[idx[k]] = v + idx[k] * m
    return out


def test_isotonic_min_gap_matches_pool_adjacent_violators():
    rng = np.random.default_rng(1)
    rows = 300
    y = torch.as_tensor(rng.normal(size=(rows, pf.BAND)).cumsum(1) * 3, dtype=torch.float64)
    w = torch.as_tensor(rng.integers(0, 4, size=(rows, pf.BAND)), dtype=torch.float64)
    x = pf.isotonic_min_gap(y, w, 1.0)
    for r in range(rows):
        expected = _pava_min_gap(y[r].tolist(), w[r].tolist(), 1.0)
        for i, v in expected.items():
            assert abs(float(x[r, i]) - v) < 1e-9


def test_heaviest_ordered_chain_matches_brute_force():
    rng = np.random.default_rng(2)
    rows = 200
    y = torch.as_tensor(rng.normal(size=(rows, 6)) * 3 + np.arange(6) * 2, dtype=torch.float64)
    w = torch.as_tensor(rng.integers(0, 3, size=(rows, 6)), dtype=torch.float64)
    best = pf.heaviest_ordered_chain(y, w, 1.0)
    for r in range(rows):
        top = 0.0
        present = [i for i in range(6) if w[r, i] > 0]
        for n in range(len(present) + 1):
            for subset in itertools.combinations(present, n):
                if all(float(y[r, b] - y[r, a]) >= (b - a) * 1.0 for a, b in zip(subset, subset[1:])):
                    top = max(top, sum(float(w[r, i]) for i in subset))
        assert abs(float(best[r]) - top) < 1e-9


def _synthetic(planted_inversions=0, planted_folds=0, seed=0):
    """Pins on spiral sheets r = (k + theta/2pi) dr over sheets 1..20, a
    pin per 8-voxel arc and z step; then swap whole cells into inversions
    and add fold pins (another fiber, +0.7 turn)."""
    rng = np.random.default_rng(seed)
    sheets, thetas, zs, rs, fibers = [], [], [], [], []
    fiber = 0
    for k in range(1, 21):
        for z in np.arange(4.0, 200.0, 8.0):
            n = int(2 * math.pi * (k + 0.5) * DR / 8)
            theta = (np.arange(n) + 0.5) / n * 2 * math.pi
            sheets.append(np.full(n, k)); thetas.append(theta); zs.append(np.full(n, z))
            rs.append((k + theta / (2 * math.pi)) * DR); fibers.append(np.full(n, fiber))
            fiber += 1
    pins = {'sheet': np.concatenate(sheets), 'theta': np.concatenate(thetas),
            'z': np.concatenate(zs), 'r': np.concatenate(rs), 'fiber': np.concatenate(fibers)}
    pins = {k: torch.as_tensor(v) for k, v in pins.items()}
    key, position, *_ = pf.band_columns(pins['sheet'], pins['theta'], pins['z'], 24.0, DR, 0.0)
    columns = torch.unique(key)
    columns = columns[columns // 100_000 // 1_000_000 == 0]  # band of sheets 1..10
    chosen = torch.as_tensor(rng.choice(len(columns), size=planted_inversions + planted_folds,
                                        replace=False))
    # Inversions: in a column, push sheet 4's cell 3 voxels inside sheet 3's.
    for c in chosen[:planted_inversions]:
        cell = (key == columns[c]) & (pins['sheet'] == 4)
        lower = (key == columns[c]) & (pins['sheet'] == 3)
        pins['r'][cell] = pins['r'][lower].mean() - 3.0
    extra = []
    for c in chosen[planted_inversions:]:
        cell = torch.nonzero((key == columns[c]) & (pins['sheet'] == 7)).squeeze(-1)[0]
        extra.append(cell)
    if extra:
        extra = torch.stack(extra)
        for name in ('sheet', 'theta', 'z'):
            pins[name] = torch.cat([pins[name], pins[name][extra]])
        pins['r'] = torch.cat([pins['r'], pins['r'][extra] + 0.7 * DR])
        pins['fiber'] = torch.cat([pins['fiber'], torch.arange(len(extra)) + fiber])
    n = pins['r'].numel()
    pins.update({'vertical': torch.zeros(n, dtype=torch.bool), 'far': torch.zeros(n, dtype=torch.bool),
                 'R': pins['r'].clone(),
                 'gap_up': torch.full((n,), DR), 'gap_down': torch.full((n,), DR)})
    return pins


def test_feasibility_counts_planted_inversions_and_folds():
    clean, _ = pf.feasibility(_synthetic(), 24.0, DR, 1.0, 0.0)
    assert clean['violating_pairs'] == 0 and clean['columns_with_violation'] == 0
    assert clean['folds']['cells'] == 0
    assert clean['min_pins_dropped_for_order']['pins'] == 0
    planted, turns = pf.feasibility(_synthetic(planted_inversions=7, planted_folds=5), 24.0, DR, 1.0, 0.0)
    assert planted['violating_pairs'] == 7
    assert planted['columns_with_violation'] == 7
    assert planted['folds']['cells'] == 5
    assert planted['folds']['same_fiber_extremes'] == 0
    assert planted['min_pins_dropped_for_order']['pins'] > 0
    assert planted['violations']['max_voxels'] > 3.0
    assert torch.isfinite(turns).all()


def test_block_consensus_excludes_the_pins_own_fiber():
    block = torch.tensor([0, 0, 0, 0, 0, 1, 1])
    fiber = torch.tensor([0, 0, 1, 2, 3, 4, 4])
    delta = torch.tensor([10.0, 12.0, 1.0, 2.0, 3.0, 5.0, 7.0])
    value, n_other = pf.block_consensus(block, fiber, delta)
    # fiber 0 (mean 11) sees fibers 1, 2, 3 (1, 2, 3) -> median 2; fiber 2 sees 1, 3, 11 -> 3
    assert value[0] == 2.0 and value[1] == 2.0 and n_other[0] == 3
    assert value[3] == 3.0
    assert math.isnan(float(value[5])) and n_other[5] == 0


def test_column_interpolation_and_local_consensus():
    G = 10
    sheet = torch.tensor([2, 6, 4, 4])
    theta = torch.full((4,), 0.1)
    z = torch.full((4,), 5.0)
    delta = torch.tensor([2.0, 6.0, 100.0, 100.0])
    value, inner = pf.column_interpolation(sheet, theta, z, delta, G, 400, 50, 0.0, 100.0)
    assert float(value[2]) == 4.0 and float(inner[2]) == 2.0
    fiber = torch.tensor([0, 1, 2, 3])
    consensus, source = pf.local_consensus(sheet, theta, z, delta, fiber, DR, (G, 400, 50, 0.0, 100.0))
    # The two sheet-4 pins see one other fiber each (< 2): the column interpolation is used.
    assert source[2] == 1 and float(consensus[2]) == 4.0


def test_v_offset_option_refills_the_loss_offsets():
    import types
    import pin_gap_table as cli
    from config import Config, FitConfig
    from fiber_cc_loss import FiberCCLoss
    from fiber_solve_inputs import FAMILY_V
    import test_gap_pinning as tg
    zyx = np.array([[10.0, 50.0, 0.0], [12.0, 0.0, 60.0]], dtype=np.float32)
    w_s = np.array([2.0, 3.0])
    values = Config().as_dict()
    values.update({'fiber_largest_cc_min_percentile': 0.0, 'fiber_outlier_margin_turns': 100.0})
    config = FitConfig(values)
    loss = FiberCCLoss(tg._fake_solve(zyx, w_s, FAMILY_V), config, torch.device('cpu'), log=lambda *_: None)
    ctx = types.SimpleNamespace(config=config, fiber_cc_loss=loss)
    previous = cli.apply_v_offset(ctx, 5.0)
    assert previous['fiber_vertical_radial_offset_voxels'] == values['fiber_vertical_radial_offset_voxels']
    assert torch.allclose(loss.offset, torch.full_like(loss.offset, 5.0))
    args = cli.build_parser().parse_args(['--checkpoint', 'c', '--inputs', 'i', '--cache', 'x', '--out-dir', 'o'])
    assert args.reject_mode == 'fit' and args.v_offset is None


def test_detrending_removes_a_sloped_sheet_from_scatter_and_folds():
    # A steep slope in z within each cell would look like scatter and folds
    # on raw radii; moved to the cell centre along the table it vanishes.
    pins = _synthetic()
    slope = 0.6 * pins['z']
    pins['r'] = pins['r'] + slope
    pins['R'] = (pins['sheet'] + pins['theta'] / (2 * math.pi)) * DR + slope
    def radius_at(theta, z, k):
        return (k + theta / (2 * math.pi)) * DR + 0.6 * z
    raw, _ = pf.feasibility(pins, 24.0, DR, 1.0, 0.0)
    flat, _ = pf.feasibility(pins, 24.0, DR, 1.0, 0.0, radius_at=radius_at)
    assert raw['folds']['cells'] > 0
    assert flat['folds']['cells'] == 0 and flat['violating_pairs'] == 0


def test_attribute_failures_first_cause_and_sole_counts():
    fiber = torch.tensor([0, 0, 1, 1, 2, 2])
    good = torch.tensor([True, False, False, False, True, True])
    a = torch.tensor([False, True, True, False, False, False])
    b = torch.tensor([False, True, False, True, False, False])
    out = pf.attribute_failures(fiber, good, [('a', a), ('b', b)])
    assert out['failing_points'] == 3 and out['unsatisfied_fibers'] == 2
    assert out['a'] == {'points': 2, 'fibers': 2, 'sole_cause_fibers': 1}
    assert out['b'] == {'points': 1, 'fibers': 1, 'sole_cause_fibers': 0}
    assert out['unexplained']['points'] == 0


def test_node_disagreement_groups():
    node = torch.tensor([0, 0, 0, 0, 1])
    family = torch.tensor([0, 0, 0, 1, 0])
    fiber = torch.tensor([0, 0, 1, 2, 3])
    residual = torch.tensor([0.0, 0.2, 5.0, 9.0, 1.0])
    other, same, own = pf.node_disagreement(node, family, fiber, residual, torch.full((5,), 1.0))
    assert other.tolist() == [True, True, True, True, False]
    assert same.tolist() == [True, True, True, False, False]
    assert own.tolist() == [False, False, False, False, False]


def test_satisfied_by_length_bins():
    fiber = torch.tensor([0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    good = torch.tensor([True, True, True, True, True, True, True, True, True, True, False])
    out = pf.satisfied_by_length(fiber, good)
    assert out['1-4'] == {'fibers': 1, 'fully_good': 1.0}
    assert out['5-8'] == {'fibers': 2, 'fully_good': 0.5}


def test_far_stretch_classes_step_excursion_noise():
    signed, fibers, n, ws = [], [], [], []
    # step: the last four points one winding out (radius jumps, label steady)
    signed += [0.0, 0.1, -0.1, 0.0, 1.0, 1.05, 0.95, 1.0]; n += [3] * 8; ws += [3.0] * 8; fibers += [0] * 8
    # excursion: an interior far run that returns
    signed += [0.0, 0.1, 0.8, 0.9, 0.1, 0.0]; n += [3] * 6; ws += [3.0] * 6; fibers += [1] * 6
    # noisy: far at an end but not settled
    signed += [0.0, 0.1, 0.0, 0.7, 1.4]; n += [3] * 5; ws += [3.0] * 5; fibers += [2] * 5
    # label step with continuous w_s: n jumps while s + n is continuous
    signed += [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]; n += [3, 3, 3, 2, 2, 2]; ws += [3.0] * 6; fibers += [3] * 6
    count = len(signed)
    zyx = torch.stack([torch.zeros(count), torch.arange(count).float() * 16, torch.zeros(count)], -1)
    out = pf.far_stretch_classes(torch.tensor(fibers), torch.tensor(signed), torch.ones(count, dtype=torch.bool),
                                 torch.tensor(n), torch.tensor(ws), zyx)
    assert out['fibers'] == {'step': 2, 'excursion': 1, 'noisy': 1}
    assert out['step_transition']['radius'] == 1
    assert out['step_transition']['label_ws_continuous'] == 1
    assert out['run_points']['step']['median'] == 3.5
    assert out['touching_an_end']['excursion'] == 0


def test_hole_fill_keeps_pinned_nodes_and_refines_toward_the_pins():
    import gap_pinning as gp
    import test_gap_pinning as tg
    params, make = tg._model()
    geom = gp.StripGeometry(make(), int(params.num_by_winding.max()))
    generator = torch.Generator().manual_seed(3)
    count = 400
    u = 3 + torch.rand(count, generator=generator) * 0.2
    z = 60 + torch.rand(count, generator=generator) * 60
    residual = torch.sin(40 * u.double()) * 3 + torch.cos(z.double() / 7) * 2
    weight = torch.ones(count, dtype=torch.float64)
    num, den = gp.splat(geom, u, z, residual, weight)
    settings = tg._settings(params, fill_mode='holes', refine_iterations=6)
    fill, confidence, report = gp.hole_fill(num, den, geom, settings, DR, u, z, residual, weight)
    pinned = den > 1e-12
    # Misfit to the pins shrinks over the iterations, toward what a bilinear
    # surface on this lattice can represent.
    means = [r['mean'] for r in report]
    assert all(b <= a + 1e-12 for a, b in zip(means, means[1:]))
    assert means[-1] < 0.7 * means[0]
    assert (confidence[pinned] > 1).all()
    smooth, _ = gp.fill_sheets(num, den, geom, tg._settings(params), DR)
    far = (~pinned) & (smooth != 0)
    assert bool(far.any())
    # The smooth fill moves pinned nodes; the hole fill keeps them at the
    # (refined) pinned values and fills the others from them.
    unrefined, _, _ = gp.hole_fill(num, den, geom, tg._settings(params, fill_mode='holes'), DR,
                                   u, z, residual, weight)
    torch.testing.assert_close(unrefined[pinned], (num / den)[pinned])
    assert float((smooth[pinned] - (num / den)[pinned]).abs().max()) > 0.1


def test_roughness_of_a_flat_and_a_bumpy_table():
    import gap_pinning as gp
    import test_gap_pinning as tg
    params, make = tg._model()
    with torch.no_grad():
        params.logits.zero_()
    geom = gp.StripGeometry(make(), int(params.num_by_winding.max()))
    flat = gp.roughness(make(), geom, (2, 8))
    with torch.no_grad():
        params.logits.add_(0.002 * torch.randn(params.logits.shape, generator=torch.Generator().manual_seed(1)))
    bumpy = gp.roughness(make(), geom, (2, 8))
    assert flat['theta_rms'] < 1e-3 and flat['z_rms'] < 1e-3
    assert bumpy['theta_rms'] > 10 * max(flat['theta_rms'], 1e-6)


def test_node_occupancy_counts_and_distances():
    nbw = torch.tensor([4, 8, 8])
    # Sheet 2 (pixels of gap 1: 8 per turn), 5 rows; one pin at pixel 0, row 2.
    sheet = torch.tensor([2, 2])
    theta = torch.tensor([0.0, 0.01])
    z = torch.tensor([50.0, 50.0])
    out = pf.node_occupancy(sheet, theta, z, nbw, 5, 0.0, 100.0, sheets=(2, 2), max_steps=8)
    assert out['nodes'] == 40 and out['occupied_fraction'] == 1 / 40
    assert out['pins_per_occupied_node'] == 2.0
    # Distance 1 (Chebyshev, theta wraps): the 8 surrounding nodes.
    assert out['empty_nodes_within']['1'] == 8 / 39


def test_block_consensus_with_large_fiber_ids():
    # Ids near 2M on an outer sheet used to overflow the packed int64 key.
    for big in (300_000, 2_000_000, 2 ** 40):
        block, *_ = pf.sheet_blocks(torch.full((4,), 90), torch.full((4,), 1.0),
                                    torch.full((4,), 500.0), 20.0, 0.0, 48.0)
        fiber = torch.tensor([0, big // 3, 2 * big // 3, big - 1])
        value, n_other = pf.block_consensus(block, fiber, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        assert n_other.tolist() == [3, 3, 3, 3]
        assert value.tolist() == [3.0, 3.0, 2.0, 2.0]


def test_rejection_counts_for_local_mode():
    import pin_gap_table as cli
    candidate = torch.tensor([True] * 6 + [False])
    phase_ok = torch.tensor([False, True, True, True, True, True, True])
    in_range = torch.tensor([True, True, False, True, True, False, True])
    # Local mode judges only the pool (phase ok and in range); the rest stays True.
    within = torch.tensor([True, True, True, False, True, True, True])
    counts = cli.rejection_counts(candidate, phase_ok, within, in_range)
    assert counts == {'rejected_rho': 1, 'rejected_distance': 1, 'rejected_sheet_range': 2}


def test_failure_causes_follow_the_build_stages():
    import pin_gap_table as cli
    # Ten points: 0 not accepted, 1 rejected for distance, 2 never a pin, 3..9 pins.
    n = 10
    ok = torch.ones(n, dtype=torch.bool); ok[0] = False
    candidate = torch.ones(n, dtype=torch.bool); candidate[2] = False
    phase_ok = torch.ones(n, dtype=torch.bool)
    within = torch.ones(n, dtype=torch.bool); within[1] = False
    in_range = torch.ones(n, dtype=torch.bool)
    used = torch.zeros(n, dtype=torch.bool); used[3:] = True
    r_pin = torch.zeros(7, dtype=torch.float64)
    pin_old = torch.zeros(7, dtype=torch.float64)
    far = 5.0
    # pins 3..9: splat miss (own node alone), fill miss, solve miss, clamp miss,
    # round miss, write-back (all stages meet), and a splat miss where another
    # fiber of the same family in the node disagrees.
    splat = torch.tensor([far, 0, 0, 0, 0, 0, far], dtype=torch.float64)
    fill = torch.tensor([far, far, 0, 0, 0, 0, far], dtype=torch.float64)
    solve = torch.tensor([far, far, far, 0, 0, 0, far], dtype=torch.float64)
    clamped = torch.tensor([far, far, far, far, 0, 0, far], dtype=torch.float64)
    intended = torch.tensor([far, far, far, far, far, 0, far], dtype=torch.float64)
    stages = {'pin_splat': splat, 'pin_fill': fill, 'pin_solve': solve, 'pin_clamped': clamped,
              'pin_intended': intended}
    # Pin 9 shares pin 8's node and asks for 3 voxels where pin 8 asks for 0.
    node = torch.tensor([0, 1, 2, 3, 4, 5, 5])
    r_pin[6] = 3.0
    vertical = torch.zeros(7, dtype=torch.bool)
    fiber_used = torch.arange(7)
    causes = cli.failure_causes(ok, candidate, phase_ok, within, in_range, used, r_pin, pin_old,
                                stages, torch.full((7,), 1.0, dtype=torch.float64), node,
                                vertical, fiber_used)
    good = torch.zeros(n, dtype=torch.bool)
    out = pf.attribute_failures(torch.arange(n), good, causes)
    expected = {'a_not_accepted': 1, 'b_rejected_for_distance': 1, 'f_never_a_pin': 1,
                'c4_node_bilinear_neighbours': 1, 'c5_fill_smoothing': 1, 'c6_cross_sheet_solve': 1,
                'd_clamp': 1, 'd2_pin_rounds': 1, 'e_write_back': 1,
                'c2_node_same_family_other_fibers': 1}
    for name, points in expected.items():
        assert out[name]['points'] == points, name
    assert out['c1_node_other_family']['points'] == 0


def test_cli_refuses_iteration_options_without_hole_fill(tmp_path):
    import pytest
    import pin_gap_table as cli
    common = ['--checkpoint', 'c', '--inputs', 'i', '--cache', str(tmp_path), '--out-dir',
              str(tmp_path / 'o')]
    for extra in (['--refine-iterations', '3'], ['--pin-iterations', '1']):
        with pytest.raises(SystemExit):
            cli.main(common + extra)
