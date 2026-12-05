import json

import numpy as np
import pytest
import tifffile

pytest.importorskip("igl")

import regrid_tifxyz as rg


def uneven_cylinder(h=40, w=70, radius=600.0):
    """A sheet on a cylinder whose columns are 15..60 voxels apart and rows 22 apart (scale says 20)."""
    arc = np.cumsum(np.concatenate([[0.0], 15 + 45 * (0.5 + 0.5 * np.sin(np.arange(w - 1) / 6.0))]))
    th = arc / radius
    z = 1000 + np.arange(h) * 22.0
    xyz = np.zeros((h, w, 3))
    xyz[..., 0] = 2000 + radius * np.cos(th)[None]
    xyz[..., 1] = 2000 + radius * np.sin(th)[None]
    xyz[..., 2] = z[:, None]
    return xyz, radius


def steps(xyz):
    v = rg.valid_mask(xyz)
    dr = np.linalg.norm(xyz[1:] - xyz[:-1], axis=-1)[v[1:] & v[:-1]]
    dc = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)[v[:, 1:] & v[:, :-1]]
    return dr, dc


def test_cells_become_one_over_scale_and_stay_on_the_surface():
    xyz, radius = uneven_cylinder()
    out, stats = rg.regrid(xyz, 0.05)
    dr, dc = steps(out.astype(np.float64))
    assert abs(np.median(dr) - 20) < 0.3 and abs(np.median(dc) - 20) < 0.3
    assert np.percentile(np.concatenate([dr, dc]), 95) < 20.5
    v = rg.valid_mask(out.astype(np.float64))
    r = np.hypot(out[..., 0][v] - 2000, out[..., 1][v] - 2000)
    # linear interpolation between input vertices: sagitta of a 60-voxel chord is 0.75 voxels
    assert np.abs(r - radius).max() < 1.0
    assert stats["flipped_cells_dropped"] == 0
    # rows still run along z, in the same direction
    z = np.where(v, out[..., 2], np.nan)
    assert np.nanmean(np.diff(np.nanmean(z, 1))) > 0


def test_torn_vertex_and_single_vertex_joins_are_left_out():
    xyz, _ = uneven_cylinder()
    xyz[30, 40] += np.array([300.0, 0.0, 0.0])  # a tear across sheets
    xyz[30:40, 0:12] = -1
    xyz[34:40, 0:6] = uneven_cylinder()[0][34:40, 0:6]  # touches the rest at one corner only
    out, stats = rg.regrid(xyz, 0.05)
    assert stats["clean"]["dropped_bad"] >= 6
    assert stats["clean"]["dropped_small_parts"] > 0
    assert stats["edge_ratio_p5_p50_p95"][0] > 0.95


def test_cli_writes_tifxyz_and_refuses_to_overwrite(tmp_path):
    xyz, _ = uneven_cylinder()
    src = tmp_path / "in.tifxyz"
    src.mkdir()
    for i, c in enumerate("xyz"):
        tifffile.imwrite(src / f"{c}.tif", xyz[..., i].astype(np.float32))
    (src / "meta.json").write_text(json.dumps({"format": "tifxyz", "type": "seg", "scale": [0.05, 0.05]}))
    dst = tmp_path / "out.tifxyz"
    assert rg.main([str(src), str(dst), "--cols", "5:60"]) == 0
    meta = json.loads((dst / "meta.json").read_text())
    assert meta["scale"] == [0.05, 0.05]
    assert meta["regrid_tifxyz"]["cols"] == "5:60"
    out = np.stack([tifffile.imread(dst / f"{c}.tif") for c in "xyz"], -1).astype(np.float64)
    dr, dc = steps(out)
    assert abs(np.median(dc) - 20) < 0.3
    assert rg.main([str(src), str(dst)]) == 2


def test_cells_across_a_hole_are_not_renderable():
    from vc_reader import tifxyz

    rows, cols = np.mgrid[0:30, 0:40].astype(np.float64)
    for r, c in [(4, 8), (5, 12)]:
        xyz = np.stack([cols * 11.1, rows * 11.1, np.full_like(rows, 500.0)], -1)
        xyz[r, c] = -1
        out, _ = rg.regrid(xyz, 0.05)
        gy, gx = np.mgrid[0:out.shape[0] - 1:0.1, 0:out.shape[1] - 1:0.1].astype(np.float32)
        p, ok = tifxyz.Surface(np.ascontiguousarray(out)).points_at(gy, gx)[:2]
        dc, dr = (np.asarray(p)[np.asarray(ok, bool)][:, :2] / 11.1 - [c, r]).T
        assert not ((abs(dc) < 0.95) & (abs(dr) < 0.95) & (abs(dc + dr) < 0.95)).any(), (r, c)
