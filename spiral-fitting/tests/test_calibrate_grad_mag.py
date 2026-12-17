import json

import numpy as np
import pytest

from calibrate_grad_mag import main, windings_between_sheets


def rings(size=256, spacing=10.0, density_bias=1.5, stored_per_winding_per_voxel=1000.0):
    """Concentric sheets every `spacing` voxels round the centre, Lasagna normals pointing outwards, and grad_mag
    reading `density_bias` times the true density (1/spacing), stored at 1000 per winding per voxel."""
    y, x = np.mgrid[:size, :size] - size / 2
    r = np.hypot(y, x)
    sheets = (np.abs(r - spacing * np.round(r / spacing)) < 1.0) & (r > spacing / 2)
    grad_mag = np.full((size, size), density_bias / spacing * stored_per_winding_per_voxel, dtype=np.uint8)
    angle = np.arctan2(y, x)
    nx = np.rint(128 + 127 * np.cos(angle)).astype(np.uint8)
    ny = np.rint(128 + 127 * np.sin(angle)).astype(np.uint8)
    return sheets, grad_mag, nx, ny


def test_neighbouring_rings_read_the_density_bias():
    sheets, grad_mag, nx, ny = rings()
    pairs = windings_between_sheets(sheets, 1.0, grad_mag, nx, ny, 1.0, np.array([128.0, 128.0]), 1 / 1000.0)
    assert len(pairs) > 1000
    assert np.median(pairs) == pytest.approx(1.5, abs=0.05)


def test_pairs_leaving_the_lasagna_field_are_skipped():
    sheets, grad_mag, nx, ny = rings()
    centre = np.array([128.0, 128.0])
    full = windings_between_sheets(sheets, 1.0, grad_mag, nx, ny, 1.0, centre, 1 / 1000.0)
    grad_mag[:, 140:] = 0  # no grad_mag right of x = 140: those pairs would under-integrate
    pairs = windings_between_sheets(sheets, 1.0, grad_mag, nx, ny, 1.0, centre, 1 / 1000.0)
    assert 0 < len(pairs) < len(full)
    assert np.median(pairs) == pytest.approx(1.5, abs=0.05)


def test_main_prints_the_factor_that_makes_one_winding_per_pair(tmp_path, capsys):
    zarr = pytest.importorskip("zarr")
    sheets, grad_mag, nx, ny = rings()
    paths = {}
    for name, plane in (("pred", sheets.astype(np.uint8) * 255), ("gm", grad_mag), ("nx", nx), ("ny", ny)):
        paths[name] = str(tmp_path / f"{name}.zarr")
        zarr.save_array(paths[name], np.repeat(plane[None], 3, axis=0))
    umbilicus = tmp_path / "umbilicus.json"
    umbilicus.write_text(json.dumps({"control_points": [
        {"x": 512, "y": 512, "z": 0, "score": 100}, {"x": 512, "y": 512, "z": 8, "score": 100}]}))
    main(["--predictions", paths["pred"], "--umbilicus", str(umbilicus), "--umbilicus-scale", "0.25", "--z", "1",
          "--grad-mag", paths["gm"], "--nx", paths["nx"], "--ny", paths["ny"],
          "--lasagna-scale", "1", "--factor", "1.0"])
    factor = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["dense_grad_mag_factor"]
    assert factor == pytest.approx(1 / 1.5, abs=0.03)
