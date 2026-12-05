from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from vesuvius.ink_detection.stos import surface_benchmark as sb
from vesuvius.ink_detection.stos.infer import infer_surface
from vesuvius.ink_detection.stos.model import stos, stos_config


class _ArrayVolume:
    def __init__(self, data_DHW: np.ndarray) -> None:
        self.data_DHW = data_DHW
        self.shape = data_DHW.shape
        self.dtype = data_DHW.dtype

    def read_regions(self, regions, *, out=None):
        results = []
        for idx, (start_3, size_3) in enumerate(regions):
            z0, y0, x0 = (int(v) for v in start_3)
            dz, dy, dx = (int(v) for v in size_3)
            view_DHW = self.data_DHW[z0 : z0 + dz, y0 : y0 + dy, x0 : x0 + dx]
            if out is None:
                results.append(view_DHW.copy())
            else:
                out[idx][...] = view_DHW
                results.append(out[idx])
        return results


def _tiny_model():
    torch.manual_seed(0)
    config = stos_config(
        widths=(4, 4, 8, 8, 8, 8),
        blocks=(1, 1, 1, 1, 1, 1),
        stem="strided",
        field_width=8,
        field_stride=4,
        ink_head="linear",
        view_side=64,
    )
    return stos(config).eval()


def test_roc_auc_matches_pairwise_count_with_ties() -> None:
    rng = np.random.default_rng(3)
    pos = rng.integers(0, 6, size=40).astype(np.float32)
    neg = rng.integers(0, 6, size=55).astype(np.float32)
    pairs = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    assert sb.roc_auc(pos, neg) == pytest.approx(pairs, abs=1e-12)
    assert np.isnan(sb.roc_auc(pos[:0], neg))


def test_normals_of_a_tilted_plane_are_constant_and_unit() -> None:
    iy, ix = np.meshgrid(np.arange(6.0), np.arange(7.0), indexing="ij")
    xyz = np.stack([2.0 * ix, 3.0 * iy, 0.5 * ix + 0.25 * iy], axis=-1)
    xyz[0, 0] = np.nan
    n = sb.normals(xyz)
    expected = np.cross([2.0, 0.0, 0.5], [0.0, 3.0, 0.25])
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(n[3, 3], expected, atol=1e-12)
    assert np.isnan(n[0, 1]).all() and np.isfinite(n[4, 5]).all()


def test_bilinear_reproduces_an_affine_grid_and_marks_holes() -> None:
    iy, ix = np.meshgrid(np.arange(5.0), np.arange(4.0), indexing="ij")
    grid = np.stack([ix + 2 * iy, 3 * ix, iy - ix], axis=-1)
    fy = np.array([0.0, 1.25, 3.5, 4.0, -0.1])
    fx = np.array([0.0, 2.5, 1.75, 1.0, 1.0])
    out = sb.bilinear(grid, fy, fx)
    np.testing.assert_allclose(out[:3], np.stack([fx + 2 * fy, 3 * fx, fy - fx], axis=-1)[:3])
    assert np.isnan(out[3:]).all()  # last row has no lower neighbour; negative y is outside
    holed = grid.copy()
    holed[2, 2] = np.nan
    assert np.isnan(sb.bilinear(holed, np.array([1.5]), np.array([1.5]))).all()


def test_segment_points_put_both_scans_on_the_same_uv(tmp_path: Path, monkeypatch) -> None:
    from vc_reader import tifxyz

    # 2.403 um mesh: 6 x 8 grid at scale 0.5 (canvas 12 x 16); 9.366 um mesh: 3 x 4 grid at scale 0.5 (canvas 6 x 8)
    iy, ix = np.meshgrid(np.arange(6.0), np.arange(8.0), indexing="ij")
    mesh24 = np.stack([10 + 4 * ix, 20 + 4 * iy, np.full_like(ix, 30.0)], axis=-1).astype(np.float32)
    jy, jx = np.meshgrid(np.arange(3.0), np.arange(4.0), indexing="ij")
    mesh9 = np.stack([5 + jx, 7 + jy, np.full_like(jx, 9.0)], axis=-1).astype(np.float32)
    for scan, mesh in (("2.403um", mesh24), ("9.366um", mesh9)):
        surface = tifxyz.Surface(mesh, scale=(0.5, 0.5))
        tifxyz.write(str(tmp_path / f"{scan}.tifxyz"), surface, overwrite=True, mask=False)
    monkeypatch.setattr(sb, "fetch_mesh", lambda segment, scan, cache_dir: tmp_path / f"{scan}.tifxyz")
    ink = np.zeros((12, 16), dtype=bool)
    ink[:, 8:] = True
    sup = np.ones((12, 16), dtype=bool)
    val = np.ones((12, 16), dtype=bool)
    val[0:2] = False
    pts = sb.segment_points("seg", tmp_path, {"inklabels": ink, "supervision": sup, "validation": val})
    # mesh point (i, j) <-> 9.366 mesh ((i + 0.5) / 2 - 0.5, (j + 0.5) / 2 - 0.5) <-> 9.366 canvas (i - 1, j - 1)
    np.testing.assert_allclose(pts.xyz["9.366um"][2, 2], [5 + 0.75, 7 + 0.75, 9.0])
    np.testing.assert_allclose(pts.xyz["9.366um"][3, 5], [5 + 2.25, 7 + 1.25, 9.0])
    np.testing.assert_allclose(pts.render_yx[3, 5], [2.0, 4.0])
    assert not pts.strict[0].any()  # validation unset on canvas rows 0-1
    assert pts.strict[2, 2] and not pts.ink[2, 2] and pts.ink[2, 5]
    assert not pts.strict[5].any()  # no 9.366 um point below the last mesh row


def test_predict_band_matches_infer_surface_on_shifted_points(tmp_path: Path) -> None:
    from vc_reader import tifxyz

    model = _tiny_model()
    rng = np.random.default_rng(7)
    vol = _ArrayVolume(rng.integers(40, 220, size=(96, 96, 96), dtype=np.uint8))
    iy, ix = np.meshgrid(np.linspace(14.0, 78.0, 9), np.linspace(16.0, 80.0, 9), indexing="ij")
    xyz = np.stack([ix, iy, 40.0 + 0.1 * ix], axis=-1)
    n = sb.normals(xyz)
    points = np.ones(xyz.shape[:2], dtype=bool)
    points[0, 0] = False
    band = sb.predict_band(
        model, vol, xyz, n, points, (-4, 0, 8),
        batch_size=4, step=32, device=torch.device("cpu"), use_autocast=False, workdir=tmp_path,
    )
    assert band.shape == (3, 9, 9) and np.isnan(band[:, 0, 0]).all()
    shifted = np.where(points[..., None], xyz + 8 * n, -1.0).astype(np.float32)
    tifxyz.write(str(tmp_path / "ref"), tifxyz.Surface(shifted, scale=(1.0, 1.0)), overwrite=True, mask=False)
    ref = infer_surface(
        model, vol, tmp_path / "ref", scale=1.0, batch_size=4, step=32, device=torch.device("cpu"), use_autocast=False
    )
    np.testing.assert_allclose(band[2], ref, atol=1e-6, equal_nan=True)


def test_score_segment_uses_points_every_prediction_defines() -> None:
    ink = np.array([[True, True, False, False]])
    points = np.array([[True, True, True, True]])
    perfect = np.array([[0.9, 0.8, 0.1, 0.2]])
    partial = np.array([[0.1, np.nan, 0.9, 0.2]])
    row = sb.score_segment(ink, points, {"a": perfect, "b": partial})
    assert row["points"] == 3
    assert row["a"] == pytest.approx(1.0) and row["b"] == pytest.approx(0.0)
