import math

import pytest
import torch

import losses
from config import Config


class ShiftTransform:
    """Spiral space is scroll space shifted so the umbilicus sits at the volume centre."""

    def __init__(self, centre_zyx):
        self.centre = torch.tensor(centre_zyx, dtype=torch.float32)

    def inv(self, points):
        return points + self.centre


def sheets_along_x(grad_mag):
    # nx = 255 decodes to 1, ny = 128 to 0: every sheet normal points along x.
    volume = torch.empty([3, 4, 64, 64], dtype=torch.uint8)
    volume[0], volume[1], volume[2] = 255, 128, grad_mag
    return {'backend': 'dense_test', 'volume': volume, 'shape': (4, 64, 64),
            'z_origin': 0, 'y_origin': 0, 'x_origin': 0, 'lasagna_scale': 1}


class LinearTransform(ShiftTransform):
    """Scroll space is a learnable linear map of spiral space (then the same shift)."""

    def __init__(self, centre_zyx):
        super().__init__(centre_zyx)
        self.matrix = torch.eye(3, requires_grad=True)

    def inv(self, points):
        return points @ self.matrix.T + self.centre


def spacing_loss(dr, grad_mag, transform=None, **overrides):
    # dense_grad_mag_factor 0.5 / encode 1000 at lasagna_scale 1: stored 250 = 1/8 winding per voxel, i.e. one winding
    # every 8 voxels along the normal.
    cfg = Config().as_dict()
    cfg.update(dense_grad_mag_factor=0.5, **overrides)
    torch.manual_seed(0)
    values = losses.iter_lasagna_losses(
        transform or ShiftTransform([0., 32., 32.]), dr, sheets_along_x(grad_mag), 3, 4000,
        cfg=cfg, z_begin=1, z_end=3)
    name, value = next(values)  # dense_spacing comes first; the normals graph is never built
    assert name == 'dense_spacing'
    return value


def test_unprojected_loss_counts_step_length_in_every_direction():
    # One winding per 8 voxels and an 8-voxel step: the old integral is 1 whatever the step's angle to the sheets.
    assert spacing_loss(torch.tensor(8.), 250).item() < 1e-4


def test_projected_loss_counts_the_crossings_of_a_tilted_step():
    # A step at angle theta to the normal crosses |cos theta| windings; over uniform angles the mean residual
    # |1 - |cos theta|| is 1 - 2/pi.
    projected = spacing_loss(torch.tensor(8.), 250, dense_spacing_project_on_normal=True).item()
    assert projected == pytest.approx(1 - 2 / math.pi, abs=0.03)


def test_projected_loss_moves_steps_only_along_the_sheet_normal():
    # Sheets normal to x; the one-winding steps run radially in (y, x). The gradient may stretch scroll space along x
    # (spacing the sheets) but must not move the steps along y or z, where they slide along the sheets.
    transform = LinearTransform([0., 32., 32.])
    spacing_loss(torch.tensor(8.), 125, transform, dense_spacing_project_on_normal=True).backward()
    grad = transform.matrix.grad
    assert grad[2].abs().sum() > 0  # x row (zyx order)
    assert grad[:2].abs().sum() == 0


def test_projection_reads_the_normals_without_the_normals_loss():
    cfg = Config().as_dict()
    cfg.update(dense_grad_mag_factor=0.5, dense_spacing_project_on_normal=True)
    torch.manual_seed(0)
    yielded = dict(losses.iter_lasagna_losses(
        ShiftTransform([0., 32., 32.]), torch.tensor(8.), sheets_along_x(250), 3, 4000,
        compute_normals=False, cfg=cfg, z_begin=1, z_end=3))
    assert list(yielded) == ['dense_spacing']
    assert yielded['dense_spacing'].item() == pytest.approx(1 - 2 / math.pi, abs=0.03)


@pytest.mark.parametrize('trains_dr', [False, True])
def test_only_dense_spacing_trains_dr_lets_the_loss_move_dr(trains_dr):
    # Stored 125 = one winding per 16 voxels, so an 8-voxel step crosses half a winding: the loss wants a wider dr.
    dr = torch.tensor(8., requires_grad=True)
    loss = spacing_loss(dr, 125, dense_spacing_trains_dr=trains_dr)
    if trains_dr:
        loss.backward()
        assert dr.grad.item() < 0  # gradient descent widens dr
    else:
        assert not loss.requires_grad  # dr is detached: the loss has no path to it
