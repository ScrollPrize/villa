"""The half_in / half_out channels: distances from each exported vertex to the fitted mid-surfaces towards the
neighbouring windings, written by save_mesh, concatenated by render_ink and carried through flatten_fast's
rasteriser."""
import json
from unittest import mock

import numpy as np
import torch
from PIL import Image

import half_thickness
import raster_invert
import render_ink
import spiral_helpers
from sample_spiral import get_spiral_yxs
from surface_orientation import GridLayout, export_metadata
from tifxyz import save_tifxyz

DR = 10.0
STEP = 2
C = 0.01   # radial stretch of RadialStretch


class RadialStretch:
    """Scroll radius f(r) = r + C r^2 about the z axis: windings spread outwards, so the inward and outward
    half thicknesses of a vertex differ and are known exactly."""

    @staticmethod
    def f(r):
        return r + C * r * r

    def inv(self, points):
        yx = points[:, 1:]
        r = torch.linalg.norm(yx, dim=-1, keepdim=True)
        return torch.cat([points[:, :1], yx * (self.f(r) / r)], dim=-1)


def expected(radius):
    f = RadialStretch.f
    return f(radius) - f(radius - DR / 2), f(radius + DR / 2) - f(radius)


def test_half_thicknesses_are_distances_to_the_half_winding_points():
    yxs = torch.cat(get_spiral_yxs(8, torch.tensor(DR), STEP, group_by_winding=True, device='cpu')[3:])
    spiral = torch.cat([torch.full((yxs.shape[0], 1), 7.0), yxs], dim=-1)
    scroll = RadialStretch().inv(spiral)
    scroll[5] = -1.0
    half = half_thickness.half_thicknesses(RadialStretch(), spiral, scroll, torch.tensor(DR))
    assert half.shape == (yxs.shape[0], 2) and half.dtype == torch.float32
    assert (half[5] == half_thickness.INVALID).all()
    keep = torch.arange(yxs.shape[0]) != 5
    half_in, half_out = expected(torch.linalg.norm(yxs, dim=-1).double())
    assert torch.allclose(half[keep, 0].double(), half_in[keep], rtol=1e-5, atol=1e-3)
    assert torch.allclose(half[keep, 1].double(), half_out[keep], rtol=1e-5, atol=1e-3)
    assert (half[keep, 1] > half[keep, 0]).all()


def test_save_mesh_writes_the_channels_in_written_voxels(tmp_path):
    cfg = {'shell_outer_winding_idx': None, 'output_step_size': STEP, 'model_flow_bounds_z_margin': 0,
           'fit_volume_level': 1}
    evaluation = mock.MagicMock()
    with mock.patch.object(spiral_helpers, '_build_spliced_overlay'):
        spiral_helpers.save_mesh(
            RadialStretch(), torch.tensor(DR), [], str(tmp_path), cfg, 0, 20, 9.6,
            winding_range=(4, 7), patch_satisfaction_evaluation=evaluation, patch_atlas=None,
            z_direction_is_top_to_bottom=True)
    out = tmp_path / 'meshes' / 'mesh'
    layout = GridLayout.export(True)
    yxs = get_spiral_yxs(7, torch.tensor(DR), STEP, group_by_winding=True, device='cpu')
    for w in (4, 5, 6):
        for suffix in ('', '_spliced'):
            mesh = out / f'w{w:03d}{suffix}'
            x = np.array(Image.open(mesh / 'x.tif'))
            radius = layout.apply(torch.linalg.norm(yxs[w], dim=-1).double()[None].expand(x.shape[0], -1))
            for name, ref in zip(half_thickness.CHANNELS, expected(radius)):
                channel = np.array(Image.open(mesh / f'{name}.tif'))
                assert channel.dtype == np.float32 and channel.shape == x.shape
                # fit level 1: written in voxels twice as fine, like x/y/z
                np.testing.assert_allclose(channel, 2 * ref.numpy(), rtol=1e-5, atol=1e-3)


def test_save_mesh_can_skip_the_channels(tmp_path):
    cfg = {'shell_outer_winding_idx': None, 'output_step_size': STEP, 'model_flow_bounds_z_margin': 0,
           'output_half_thickness': False}
    with mock.patch.object(spiral_helpers, '_build_spliced_overlay'):
        spiral_helpers.save_mesh(
            RadialStretch(), torch.tensor(DR), [], str(tmp_path), cfg, 0, 20, 9.6,
            winding_range=(4, 5), patch_satisfaction_evaluation=None, patch_atlas=None,
            z_direction_is_top_to_bottom=None)
    files = sorted(p.name for p in (tmp_path / 'meshes' / 'mesh' / 'w004').iterdir())
    assert files == ['meta.json', 'x.tif', 'y.tif', 'z.tif']


def test_full_concat_carries_the_channels(tmp_path):
    meshes = tmp_path / 'meshes'
    names = []
    for w, width in ((3, 4), (4, 5)):
        zyxs = np.full((3, width, 3), float(w), np.float32)
        half = np.full((3, width), 10.0 * w, np.float32)
        half_out = half + 1
        half[0, 0] = half_out[0, 0] = half_thickness.INVALID
        save_tifxyz(zyxs, str(meshes), f'w{w:03d}_spliced', 1, 2.4, 't',
                    layout_metadata=export_metadata(True),
                    channels={'half_in': half, 'half_out': half_out})
        names.append((w, f'w{w:03d}_spliced'))
    name, path, width = render_ink.build_full_concat(str(meshes), names, str(meshes / 'concat'), 1, 2.4)
    x = np.array(Image.open(f'{path}/x.tif'))
    for channel, offset in (('half_in', 0), ('half_out', 1)):
        data = np.array(Image.open(f'{path}/{channel}.tif'))
        assert data.shape == x.shape == (3, 9)
        # export layout: outermost winding first, like x/y/z
        assert (data[1:, :5] == 40 + offset).all() and (data[1:, 5:] == 30 + offset).all()
        assert data[0, 0] == data[0, 5] == half_thickness.INVALID
    assert json.load(open(f'{path}/meta.json'))['format'] == 'tifxyz'


def test_rasterize_interpolates_channels_with_the_xyz_weights():
    H, W = 6, 7
    rr, cc = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32),
                            indexing='ij')
    uv = torch.stack([rr * 2.0, cc * 3.0], -1)      # a stretched lattice: many pixels inside each cell
    xyz = torch.stack([cc, rr, torch.zeros_like(rr)], -1)
    channels = torch.stack([rr * 10 + cc, 100 - cc], -1)
    channels[0, 0, 0] = float('nan')                # an invalid source value
    cell = torch.ones(H - 1, W - 1, dtype=torch.bool)
    r = raster_invert.rasterize(uv, xyz, cell, (0, 0), device='cpu', channels=channels)
    m = r['mask']
    out = r['channels']
    assert out.shape == m.shape + (2,)
    src = r['src'][m]
    # channels linear in the source grid: the interpolation is exact wherever all corners are valid
    np.testing.assert_allclose(out[m][:, 1], 100 - src[:, 1], atol=1e-4)
    away = (src[:, 0] >= 1) | (src[:, 1] >= 1)
    np.testing.assert_allclose(out[m][away, 0], src[away, 0] * 10 + src[away, 1], atol=1e-4)
    # next to the invalid value only the valid corners are used: finite everywhere but at that vertex
    assert np.isfinite(out[m][:, 0]).sum() >= m.sum() - 1
    assert np.isnan(out[~m]).all()


def test_points_at_the_spiral_centre_stay_finite():
    """Winding 0 starts at the origin (transformed, though never written): the half-winding points stay finite
    (a model's lookup tables cannot take NaN) and there is no inward half thickness inside dr / 2."""
    spiral = torch.tensor([[3.0, 0.0, 0.0], [3.0, 0.0, 0.2 * DR], [3.0, 0.0, 2.0 * DR]])
    assert torch.isfinite(half_thickness.half_winding_points(spiral, torch.tensor(DR))).all()

    class Identity:
        def inv(self, points):
            assert torch.isfinite(points).all()
            return points

    half = half_thickness.half_thicknesses(Identity(), spiral, spiral, torch.tensor(DR))
    assert (half[:2, 0] == half_thickness.INVALID).all()
    assert torch.allclose(half[1:, 1], torch.full((2,), DR / 2))
    assert torch.isclose(half[2, 0], torch.tensor(DR / 2))
