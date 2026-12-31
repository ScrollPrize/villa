"""Geometry and split checks for the Atlas 19 µm recipe."""
import numpy as np
import pytest
import torch
from vc_reader import tifxyz

from . import dataset
from .losses import geometry as geometry_losses
from .losses.phase import evaluate_implicit_cube
from .coarse_index import crop_origin


def test_context_stays_in_split():
    bounds = np.full(3, 1024)
    boxes = np.array([[[192] * 3, [480] * 3]])
    assert crop_origin([384]*3, bounds, boxes, True) == [192]*3
    assert crop_origin([768]*3, bounds, boxes, True) == [288]*3
    assert crop_origin([192]*3, bounds, boxes, False) is None
    assert crop_origin([0]*3, bounds, boxes, False) == [0]*3
    assert crop_origin([0]*3, bounds, boxes, True) is None


def test_block_centers_and_band(monkeypatch):
    y, x = np.mgrid[1:31, 1:31]
    plane = np.stack([x, y, np.full_like(x, 16)], axis=-1).astype("f")
    surf = tifxyz.Surface(plane * 2 + .5)
    monkeypatch.setattr(tifxyz, "read", lambda path: surf)
    patch = dict(path="plane", bbox_min=[1, 1, 16], bbox_max=[30, 30, 16])
    index = dict(surface_downsample=2, scrolls=[dict(scroll="test", volume="ct", patches=[patch])],
                 val_windows=[dict(scroll_idx=0, low_xyz=[0]*3, n_patches=1)])
    ds = dataset.AtlasV9Dataset(index, "val", side=32)
    ds._volumes[0] = np.ones((32,)*3, dtype=np.uint8)
    item = ds[0]
    np.testing.assert_array_equal(ds._get_surface("plane")[0], plane)
    assert item["target_band"][14:19, 16, 16].tolist() == [0, 85, 255, 85, 0]


def test_half_voxel_probes():
    z = torch.arange(16).view(1, 1, 16, 1, 1)
    phi = ((z - 4 + .25) / 4).expand(1, 1, 16, 16, 16)
    code = ((z[:, 0] % 4) != 2).expand_as(phi[:, 0]).byte()
    pts = torch.full((2, 16, 3), 4.)
    pts[1, :, 0] = 8
    normal = torch.zeros_like(pts)
    normal[..., 0] = 1
    cfg = dict(geometry_losses.DEFAULTS, geometry_scale=.5, placement_slope_max=.4, placement_beta_vx=.5)
    place, cross, metrics = geometry_losses.surface_localization_loss(
        phi, phi, pts, normal, torch.ones((2, 16), dtype=torch.bool), torch.tensor([0, 0]),
        torch.tensor([0, 1]), code=code, cfg=cfg)
    assert metrics["scaled_fraction"] == 1
    assert place.item() == pytest.approx(.0625)
    assert cross.item() == 0


def test_one_voxel_error_separates_recall_tolerances():
    # Both integer crossings are one voxel away from their certified planes.
    phi = ((torch.arange(32) - 9.) / 8).view(1, 32, 1, 1).expand(1, 32, 32, 32)
    pts = torch.full((2, 16, 3), 8.)
    pts[1, :, 0] = 16
    normals = torch.zeros_like(pts)
    normals[..., 0] = 1.
    ct = torch.ones((32,)*3, dtype=torch.uint8)
    metrics = evaluate_implicit_cube(
        None, None, phi, None, None, ct, ct, ct, None, pts, normals,
        torch.ones((2, 16), dtype=torch.bool), torch.tensor([0, 1]),
        phi_192_single=phi, report_half_tolerance=True)
    assert metrics["extract_recall"] == metrics["cert_anchor_recall"] == 1.
    assert metrics["extract_recall_half_tol"] == metrics["cert_anchor_recall_half_tol"] == 0.
