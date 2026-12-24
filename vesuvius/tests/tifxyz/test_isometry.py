"""Tests for vesuvius.tifxyz.isometry (grid-isometry block proposed in villa issue #2279)."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

from vesuvius.tifxyz import isometry as iso

STEP = 20.0
SCALE = [1 / STEP, 1 / STEP]
W035 = os.environ.get("TIFXYZ_W035")
REF_W035 = {  # docs/assets/tifxyz/isometry-still.json in ChaseHendrick/Scrolls, rounded like the reference tool
    "version": 1, "step_vx": [20.0, 20.0], "edges": 1926584, "within_10pct": 0.9984, "within_25pct": 0.9999,
    "median_abs_log_ratio": 0.0055, "area_ratio": 0.9963, "angle_deg": [88.4, 89.9, 91.2], "stretched_nodes": 43,
    "stretched_area_vx2": 17200.0, "l2_mean": 0.9985, "l2_median": 0.9992, "linf": 1.2094, "area_error": 0.0132,
}


def flat_grid(h=12, w=15, su=STEP, sv=STEP, z=100.0):
    r, c = np.mgrid[0:h, 0:w]
    return np.stack([1000 + c * su, 2000 + r * sv, np.full((h, w), z)], axis=-1).astype(np.float64)


def write_segment(folder: Path, points: np.ndarray, scale=SCALE, meta_text=None, mask=None, **mask_kw):
    folder.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(folder / f"{c}.tif", points[..., i].astype(np.float32))
    if meta_text is None:
        meta_text = json.dumps({"uuid": "t", "scale": list(scale), "format": "tifxyz", "area_vx2": 1.0}, indent=4)
    (folder / "meta.json").write_text(meta_text)
    if mask is not None:
        tifffile.imwrite(folder / "mask.tif", mask, **mask_kw)
    return folder


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "vesuvius.tifxyz.isometry", *map(str, args)],
                          capture_output=True, text=True)


def rot(points, deg, axis="z"):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    R = {"z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
         "x": [[1, 0, 0], [0, c, -s], [0, s, c]],
         "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]]}[axis]
    return points @ np.array(R).T


# ----------------------------------------------------------------------------- the three cases from the issue


def test_exact_grid_is_perfect():
    b = iso.compute_grid_isometry(flat_grid(), SCALE)
    assert b["version"] == 1
    assert b["step_vx"] == [STEP, STEP]
    assert b["edges"] == 12 * 14 + 11 * 15
    assert b["within_10pct"] == 1.0 and b["within_25pct"] == 1.0
    assert b["median_abs_log_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert b["area_ratio"] == pytest.approx(1.0)
    assert b["angle_deg"] == pytest.approx([90.0, 90.0, 90.0])
    assert b["stretched_nodes"] == 0 and b["stretched_area_vx2"] == 0.0
    assert b["l2_mean"] == pytest.approx(1.0)
    assert b["l2_median"] == pytest.approx(1.0)
    assert b["linf"] == pytest.approx(1.0)
    assert b["area_error"] == pytest.approx(0.0, abs=1e-12)


def test_block_key_order_matches_issue_table():
    b = iso.compute_grid_isometry(flat_grid(), SCALE)
    assert list(b) == ["version", "step_vx", "edges", "within_10pct", "within_25pct", "median_abs_log_ratio",
                       "area_ratio", "angle_deg", "stretched_nodes", "stretched_area_vx2", "l2_mean", "l2_median",
                       "linf", "area_error"]


def test_stretch_1_3x_along_columns():
    # Issue: half the edges within 10 %, no stretched nodes since 1.3 < 1.5.
    b = iso.compute_grid_isometry(flat_grid(su=1.3 * STEP), SCALE)
    assert b["within_10pct"] == pytest.approx(0.5, abs=0.02)
    assert b["within_25pct"] == pytest.approx(0.5, abs=0.02)
    assert b["stretched_nodes"] == 0
    # 12x15 grid: 168 column edges at 1.3x, 165 row edges at 1x, so the median is log 1.3
    assert b["median_abs_log_ratio"] == pytest.approx(math.log(1.3))
    assert b["area_ratio"] == pytest.approx(1.3)
    assert b["linf"] == pytest.approx(1.3)
    assert b["l2_mean"] == pytest.approx(math.sqrt((1.3 ** 2 + 1) / 2))


def test_one_invalid_cell_is_skipped():
    P = flat_grid()
    full = iso.compute_grid_isometry(P, SCALE)
    P2 = P.copy()
    P2[5, 5] = -1
    b = iso.compute_grid_isometry(P2, SCALE)
    # 4 edges touch the removed node, 4 cells have it as a corner
    assert b["edges"] == full["edges"] - 4
    assert b["within_10pct"] == 1.0
    assert b["area_ratio"] == pytest.approx(1.0)
    assert b["stretched_nodes"] == 0


# ----------------------------------------------------------------------------- transforms


@pytest.mark.parametrize("axis,deg", [("z", 37), ("x", 80), ("y", 15)])
def test_rotation_keeps_isometry(axis, deg):
    b = iso.compute_grid_isometry(rot(flat_grid(), deg, axis) + [500, 0, 500], SCALE)
    assert b["within_10pct"] == 1.0
    assert b["area_ratio"] == pytest.approx(1.0)
    assert b["angle_deg"] == pytest.approx([90, 90, 90])
    assert b["l2_mean"] == pytest.approx(1.0)


def test_uniform_scaling_of_points_is_not_isometric_to_the_step():
    b = iso.compute_grid_isometry(flat_grid() * [2, 2, 2], SCALE)
    assert b["within_10pct"] == 0.0 and b["within_25pct"] == 0.0
    assert b["median_abs_log_ratio"] == pytest.approx(math.log(2))
    assert b["area_ratio"] == pytest.approx(4.0)
    assert b["stretched_nodes"] == 12 * 15  # every node touches a 2x edge
    assert b["stretched_area_vx2"] == pytest.approx(12 * 15 * STEP * STEP)
    assert b["linf"] == pytest.approx(2.0)


def test_squash_counts_like_stretch():
    b = iso.compute_grid_isometry(flat_grid(sv=0.5 * STEP), SCALE)
    # 12x15 grid: 165 row edges at 0.5x, 168 column edges at 1x, so the median is 0
    assert b["median_abs_log_ratio"] == pytest.approx(0.0)
    # square grid: as many row edges (0.5x) as column edges (1x); numpy's median averages the middle pair
    sq = iso.compute_grid_isometry(flat_grid(h=15, w=15, sv=0.5 * STEP), SCALE)
    assert sq["median_abs_log_ratio"] == pytest.approx(0.5 * math.log(2))
    assert b["stretched_nodes"] == 12 * 15


def test_shear_changes_angles_not_edge_lengths_along_columns():
    P = flat_grid()
    P[..., 0] += 0.5 * (P[..., 1] - 2000)  # shift columns by half a step per row
    b = iso.compute_grid_isometry(P, SCALE)
    row_ratio = math.hypot(0.5, 1.0)
    assert b["angle_deg"][1] == pytest.approx(math.degrees(math.atan2(1.0, 0.5)))
    assert b["median_abs_log_ratio"] == pytest.approx(0.0, abs=0.2)
    assert b["area_ratio"] == pytest.approx(1.0)  # shear preserves area
    assert b["linf"] > row_ratio


def test_anisotropic_scale_uses_each_axis_step():
    P = flat_grid(su=10.0, sv=40.0)
    b = iso.compute_grid_isometry(P, [0.1, 0.025])
    assert b["step_vx"] == [10.0, 40.0]
    assert b["within_10pct"] == 1.0
    assert b["area_ratio"] == pytest.approx(1.0)
    wrong = iso.compute_grid_isometry(P, [0.1, 0.1])
    assert wrong["within_10pct"] < 1.0


def test_curved_surface_with_isometric_grid():
    # Cylinder: columns run around the arc, rows along the axis. Chords are slightly shorter than arcs.
    h, w, R = 10, 40, 2000.0
    r, c = np.mgrid[0:h, 0:w]
    th = c * STEP / R
    P = np.stack([R * np.cos(th), R * np.sin(th), 5000 + r * STEP], -1).astype(float)
    b = iso.compute_grid_isometry(P, SCALE)
    assert b["within_10pct"] == 1.0
    assert b["angle_deg"] == pytest.approx([90, 90, 90])
    assert b["area_ratio"] == pytest.approx(1.0, abs=1e-3)


def test_single_stretched_edge_marks_two_nodes():
    P = flat_grid()
    P[3, 6:, 0] += 0.8 * STEP  # edge between (3,5) and (3,6) becomes 1.8x
    b = iso.compute_grid_isometry(P, SCALE)
    assert b["stretched_nodes"] == 2
    assert b["stretched_area_vx2"] == pytest.approx(2 * STEP * STEP)


def test_threshold_boundaries_are_strict():
    P = flat_grid()
    b = iso.compute_grid_isometry(flat_grid(su=1.5 * STEP, sv=STEP), SCALE)
    assert b["stretched_nodes"] == 0  # exactly 1.5x is not "more than 1.5x"
    P = flat_grid(su=1.1 * STEP)
    b = iso.compute_grid_isometry(P, SCALE)
    assert b["within_10pct"] < 1.0


# ----------------------------------------------------------------------------- invalid nodes and masks


def test_nonfinite_and_negative_coordinates_are_invalid():
    P = flat_grid()
    base = iso.compute_grid_isometry(P, SCALE)
    for bad in ([np.nan, 1, 1], [1, np.inf, 5], [-1, 1, 1], [1, -1, 1], [50, 60, -3]):
        Q = P.copy()
        Q[4, 4] = bad
        b = iso.compute_grid_isometry(Q, SCALE)
        assert b["edges"] == base["edges"] - 4, bad
        assert b["area_ratio"] == pytest.approx(1.0), bad


def test_zero_z_is_valid():
    assert iso.compute_grid_isometry(flat_grid(z=0), SCALE)["edges"] == 12 * 14 + 11 * 15


def test_caller_valid_mask_is_combined():
    P = flat_grid()
    v = np.ones(P.shape[:2], bool)
    v[0, :] = False
    b = iso.compute_grid_isometry(P, SCALE, valid=v)
    assert b["edges"] == 11 * 14 + 10 * 15
    with pytest.raises(ValueError):
        iso.compute_grid_isometry(P, SCALE, valid=np.ones((3, 3), bool))


def test_nonzero_mask_pixels_are_valid():
    P = flat_grid()
    m = np.ones(P.shape[:2], np.uint8)
    m[3, 3] = 0
    b = iso.compute_grid_isometry(P, SCALE, mask=m)
    assert b["edges"] == iso.compute_grid_isometry(P, SCALE)["edges"] - 4


def test_mask_channel_zero_only():
    P = flat_grid()
    m = np.full(P.shape[:2] + (3,), 255, np.uint8)
    m[2, 2, 0] = 0      # channel 0 invalid -> node invalid
    m[3, 3, 1] = 0      # other channels ignored
    b = iso.compute_grid_isometry(P, SCALE, mask=(m, "channel_last"))
    assert b["edges"] == iso.compute_grid_isometry(P, SCALE)["edges"] - 4


def test_mask_pages_first_uses_first_page():
    P = flat_grid()
    m = np.full((3,) + P.shape[:2], 255, np.uint8)
    m[0, 2, 2] = 0
    m[1, 5, 5] = 0
    b = iso.compute_grid_isometry(P, SCALE, mask=(m, "pages_first"))
    assert b["edges"] == iso.compute_grid_isometry(P, SCALE)["edges"] - 4


def test_mask_integer_multiple_invalidates_block():
    P = flat_grid()
    h, w = P.shape[:2]
    m = np.full((2 * h, 3 * w), 255, np.uint8)
    m[2 * 4 + 1, 3 * 7 + 2] = 0  # one pixel of node (4, 7)'s block
    b = iso.compute_grid_isometry(P, SCALE, mask=m)
    assert b["edges"] == iso.compute_grid_isometry(P, SCALE)["edges"] - 4


def test_mask_non_integer_size_is_rejected():
    P = flat_grid()
    m = np.zeros((P.shape[0] + 1, P.shape[1]), np.uint8)
    with pytest.raises(ValueError, match="mask shape"):
        iso.compute_grid_isometry(P, SCALE, mask=m)


def test_mask_on_disk_layouts(tmp_path):
    P = flat_grid()
    h, w = P.shape[:2]
    base = iso.segment_isometry(write_segment(tmp_path / "nomask.tifxyz", P))
    m2 = np.full((h, w), 255, np.uint8)
    m2[6, 6] = 0
    assert iso.segment_isometry(write_segment(tmp_path / "m2.tifxyz", P, mask=m2))["edges"] == base["edges"] - 4
    rgb = np.repeat(m2[..., None], 3, axis=-1)
    assert iso.segment_isometry(write_segment(tmp_path / "rgb.tifxyz", P, mask=rgb, photometric="rgb"))["edges"] == base["edges"] - 4
    pages = np.stack([m2, np.full_like(m2, 255), np.full_like(m2, 255)])
    d = write_segment(tmp_path / "pages.tifxyz", P)
    with tifffile.TiffWriter(d / "mask.tif") as tw:
        for pg in pages:
            tw.write(pg, photometric="minisblack")
    assert iso.segment_isometry(d)["edges"] == base["edges"] - 4
    big = np.repeat(np.repeat(m2, 2, 0), 2, 1)
    assert iso.segment_isometry(write_segment(tmp_path / "big.tifxyz", P, mask=big))["edges"] == base["edges"] - 4


def test_multipage_rgb_mask(tmp_path, monkeypatch):
    P = flat_grid()
    m = np.ones((2, *P.shape[:2], 3), np.uint8)
    m[0, 6, 6, 0] = 0
    d = write_segment(tmp_path / "p.tifxyz", P, mask=m, photometric="rgb")
    want = iso.compute_grid_isometry(P, SCALE)["edges"] - 4
    assert iso.segment_isometry(d)["edges"] == want
    monkeypatch.setitem(sys.modules, "vc_reader", None)
    assert iso.segment_isometry(d)["edges"] == want
    monkeypatch.setitem(sys.modules, "tifffile", None)
    assert iso.segment_isometry(d)["edges"] == want


# ----------------------------------------------------------------------------- degenerate inputs


def test_no_valid_nodes_gives_none_metrics():
    P = np.full((5, 6, 3), -1.0)
    b = iso.compute_grid_isometry(P, SCALE)
    assert b["edges"] == 0 and b["stretched_nodes"] == 0
    for k in ("within_10pct", "area_ratio", "angle_deg", "l2_mean", "linf"):
        assert b[k] is None
    json.dumps(b, allow_nan=False)


def test_single_row_grid():
    b = iso.compute_grid_isometry(flat_grid(h=1, w=8), SCALE)
    assert b["edges"] == 7
    assert b["within_10pct"] == 1.0
    assert b["area_ratio"] is None and b["l2_mean"] is None


def test_tiny_grid():
    b = iso.compute_grid_isometry(flat_grid(h=2, w=2), SCALE)
    assert b["edges"] == 4 and b["area_ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize("scale", [[0, 0.05], [-0.05, 0.05], [0.05], "x", None, [float("nan"), 0.05]])
def test_bad_scale_raises(scale):
    with pytest.raises(ValueError):
        iso.compute_grid_isometry(flat_grid(), scale)


def test_bad_points_shape_raises():
    with pytest.raises(ValueError):
        iso.compute_grid_isometry(np.zeros((4, 4)), SCALE)


# ----------------------------------------------------------------------------- meta.json writing


def test_write_keeps_other_keys_order_and_format(tmp_path):
    text = json.dumps({"area_vx2": 5.5, "bbox": [[0, 0, 0], [1, 1, 1]], "format": "tifxyz", "scale": SCALE,
                       "type": "seg", "uuid": "out", "custom": {"a": [1, 2]}}, indent=4)
    d = write_segment(tmp_path / "s.tifxyz", flat_grid(), meta_text=text)
    before = {f.name: f.read_bytes() for f in d.iterdir()}
    block = iso.update_meta_isometry(d)
    after = json.loads((d / "meta.json").read_text())
    assert list(after) == ["area_vx2", "bbox", "format", "scale", "type", "uuid", "custom", "isometry"]
    orig = json.loads(text)
    assert {k: after[k] for k in orig} == orig
    assert after["isometry"] == block
    new_text = (d / "meta.json").read_text()
    assert '\n    "area_vx2"' in new_text  # 4-space indent kept
    for name in ("x.tif", "y.tif", "z.tif"):
        assert (d / name).read_bytes() == before[name]
    assert sorted(p.name for p in d.iterdir()) == ["meta.json", "x.tif", "y.tif", "z.tif"]


def test_write_replaces_stale_block(tmp_path):
    d = write_segment(tmp_path / "s.tifxyz", flat_grid())
    iso.update_meta_isometry(d)
    P = flat_grid(su=1.3 * STEP)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(d / f"{c}.tif", P[..., i].astype(np.float32))
    iso.update_meta_isometry(d)
    stored = json.loads((d / "meta.json").read_text())["isometry"]
    assert stored == iso.segment_isometry(d)
    assert stored["area_ratio"] == pytest.approx(1.3, abs=1e-5)


def test_compact_meta_stays_readable(tmp_path):
    d = write_segment(tmp_path / "s.tifxyz", flat_grid(), meta_text='{"scale": [0.05, 0.05], "format": "tifxyz"}')
    iso.update_meta_isometry(d)
    assert json.loads((d / "meta.json").read_text())["isometry"]["within_10pct"] == 1.0


# ----------------------------------------------------------------------------- CLI


def test_cli_default_prints_and_does_not_write(tmp_path):
    d = write_segment(tmp_path / "s.tifxyz", flat_grid())
    before = (d / "meta.json").read_bytes()
    r = run_cli(d)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["within_10pct"] == 1.0
    assert (d / "meta.json").read_bytes() == before


def test_cli_write_collapsed_grid(tmp_path):
    d = write_segment(tmp_path / "s.tifxyz", np.ones((2, 3, 3)))
    r = run_cli(d, "--write")
    assert r.returncode == 0, r.stderr
    block = json.loads(r.stdout)
    assert block["median_abs_log_ratio"] is None
    assert block["edges"] == 7 and block["stretched_nodes"] == 6
    assert json.loads((d / "meta.json").read_text())["isometry"] == block
    assert "wrote isometry" in r.stderr


def test_cli_rounded_matches_reference_rounding(tmp_path):
    d = write_segment(tmp_path / "s.tifxyz", flat_grid(su=1.3 * STEP))
    out = json.loads(run_cli(d, "--rounded").stdout)
    full = iso.segment_isometry(d)
    assert out["area_ratio"] == round(full["area_ratio"], 4)
    assert out["angle_deg"] == [round(v, 1) for v in full["angle_deg"]]


def test_cli_trailing_slash_and_main_module(tmp_path):
    d = write_segment(tmp_path / "s.tifxyz", flat_grid())
    r = subprocess.run([sys.executable, "-m", "vesuvius.tifxyz", str(d) + "/"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["edges"] > 0


@pytest.mark.parametrize("kind", ["missing_dir", "missing_z", "missing_meta", "bad_meta", "no_scale", "bad_scale"])
def test_cli_errors_exit_nonzero(tmp_path, kind):
    d = write_segment(tmp_path / "s.tifxyz", flat_grid())
    if kind == "missing_dir":
        d = tmp_path / "nope.tifxyz"
    elif kind == "missing_z":
        (d / "z.tif").unlink()
    elif kind == "missing_meta":
        (d / "meta.json").unlink()
    elif kind == "bad_meta":
        (d / "meta.json").write_text("{not json")
    elif kind == "no_scale":
        (d / "meta.json").write_text('{"format": "tifxyz"}')
    elif kind == "bad_scale":
        (d / "meta.json").write_text('{"scale": [0, 0]}')
    r = run_cli(d, "--write")
    assert r.returncode != 0
    assert "error" in r.stderr
    assert r.stdout == ""


def test_cli_usage_error_exit_code():
    r = run_cli()
    assert r.returncode == 2


# ----------------------------------------------------------------------------- reference segment


@pytest.mark.skipif(not W035 or not Path(W035).is_dir(), reason="set TIFXYZ_W035 to the PHerc0139 w035 tifxyz folder")
def test_reference_w035():
    b = iso.rounded_block(iso.segment_isometry(W035))
    assert b == REF_W035
    P, meta, mask = iso.load_tifxyz(W035)
    area = iso.triangle_area_vx2(P, mask=mask)
    assert round(area * 2.399 ** 2 / 1e8, 2) == 22.07
    assert round(area / meta["area_vx2"], 4) == 1.0
