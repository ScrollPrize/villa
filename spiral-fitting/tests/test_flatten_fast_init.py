"""flatten_fast's first-level start (--init profile / aniso) on a synthetic grid whose column spacing drifts."""
import torch

import flatten_fast


def drifting_grid(H=12, W=40):
    """Flat grid, rows 3 apart, column j to j+1 spaced 2 + 0.1 j apart; one invalid vertex."""
    cs = 2.0 + 0.1 * torch.arange(W - 1, dtype=torch.float64)
    x = torch.cat([torch.zeros(1, dtype=torch.float64), cs.cumsum(0)])
    y = 3.0 * torch.arange(H, dtype=torch.float64)
    xyz = torch.stack([x[None].expand(H, W), y[:, None].expand(H, W), torch.zeros(H, W, dtype=torch.float64)], -1).float()
    valid = torch.ones(H, W, dtype=torch.bool)
    valid[4, 7] = False
    return xyz, valid, cs


def test_profile_start_is_isometric_where_spacing_drifts():
    xyz, valid, cs = drifting_grid()
    uv, info = flatten_fast.init_map(xyz, valid, out_step=2.0, profile=True)
    assert torch.allclose(uv[:, 1:, 1] - uv[:, :-1, 1], (cs / 2.0).float()[None].expand(12, -1), atol=1e-4)
    assert torch.allclose(uv[1:, :, 0] - uv[:-1, :, 0], torch.full((11, 40), 1.5), atol=1e-4)
    assert (uv[:, :, 0] == uv[:, :1, 0]).all() and (uv[:, :, 1] == uv[:1, :, 1]).all()   # separable: cannot fold
    assert info['col_step_p01_p50_p99'][0] < info['col_step_p01_p50_p99'][2]


def test_aniso_start_uses_one_step_per_axis():
    xyz, valid, cs = drifting_grid()
    uv, info = flatten_fast.init_map(xyz, valid, out_step=2.0, profile=False)
    d = uv[:, 1:, 1] - uv[:, :-1, 1]
    assert torch.allclose(d, torch.full_like(d, info['col_step'] / 2.0), atol=1e-4)


def test_interval_without_valid_edges_takes_the_median():
    xyz, valid, cs = drifting_grid()
    valid[:, 20] = False                       # column intervals 19 and 20 have no valid edge
    rs, cc = flatten_fast.edge_profiles(xyz, valid)
    assert not cc.isnan().any() and cc[19] == cc[20]
    assert abs(float(cc[5]) - float(cs[5])) < 1e-4


def test_default_config_uses_the_relative_edge_error_without_renorm():
    import json
    with open(flatten_fast.DEFAULT_CONFIG) as fh:
        cfg = json.load(fh)
    for stage in cfg['stages']:
        assert stage['args']['flatten_edge_step_error'] == 'relative'
        assert 'flatten_renorm_interval' not in stage['args']


def test_residual_handoff_carries_correction_not_coarse_chords():
    """A surface bent in x: the coarse grid's chords are shorter than the fine grid's, so the coarse start is
    short. The residual handoff gives the fine start plus the coarse level's correction to its own start."""
    H, W, r = 9, 33, 4
    t = torch.arange(W, dtype=torch.float64) * 0.2
    x, z = 10 * torch.sin(t), 10 * torch.cos(t)                               # arc of radius 10, step 2
    xyz = torch.stack([x[None].expand(H, W), 2.0 * torch.arange(H, dtype=torch.float64)[:, None].expand(H, W),
                       z[None].expand(H, W)], -1).float()
    valid = torch.ones(H, W, dtype=torch.bool)
    fine, _ = flatten_fast.init_map(xyz[::2, ::2].contiguous(), valid[::2, ::2].contiguous(), 1.0)
    coarse, _ = flatten_fast.init_map(xyz[::2 * r, ::2 * r].contiguous(), valid[::2 * r, ::2 * r].contiguous(), 1.0)
    assert coarse[0, -1, 1] < fine[0, -1, 1] - 0.1                            # chords shorten with decimation
    vc = valid[::2 * r, ::2 * r]
    same = flatten_fast.level_handoff(coarse, vc, coarse, fine, r)            # coarse solve kept its start
    assert torch.equal(same, fine)
    shift = coarse + torch.tensor([3.0, -1.0])                                 # coarse solve moved everything
    moved = flatten_fast.level_handoff(shift, vc, coarse, fine, r)
    assert torch.allclose(moved, fine + torch.tensor([3.0, -1.0]), atol=1e-5)
    absolute, _ = flatten_fast.upsample_map(coarse, vc, r, *fine.shape[:2])  # the absolute handoff keeps short chords
    assert absolute[0, -1, 1] < fine[0, -1, 1] - 0.1
