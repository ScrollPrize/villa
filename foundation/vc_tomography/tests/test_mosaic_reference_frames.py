"""A mosaic's reference from frames (vc_tomography.mosaic.measure_reference, canvas_reconstruction(reference=...),
`vc_tomography_calibration reference`): two tiles and a scan of the whole sample at about twice their pixel, each a
helix of its own, of a sample that changes with height. The reference's record does not say where it stands: its
place, its pixel ratio and its height against the tiles are measured from the rays both recorded, written into the
mosaic's calibration, and the mosaic is reconstructed with it from there."""
import json
import os
import subprocess

import h5py
import numpy as np
import pytest

import vc_tomography
from vc_tomography import bliss, mosaic

from helpers import find_tool

P = 8.64                        # the tiles' pixel [um]
ROWS, COLS, PER_TURN = 24, 64, 720
REF_ROWS, REF_COLS, REF_PER_TURN = 16, 120, 600
RATIO = 2.004                   # the reference's pixel over the tiles'; its record says 2
ABOVE = 5.3                     # the height its middle row sees above the tiles' with the stage at 0 [tile rows]
PLACE = (-10.0, 6.0)            # where its rotation axis passes through the sample [tile px]; on the canvas (x, -y)
TILE_B = 24.0                   # the second tile's axis, along x
SLICES = [8, 14, 20]
# x, y [tile px from the first tile's axis], sigma, line-integral amplitude, and along the height (relative swing,
# period [tile rows], phase). The first is much wider than the tiles reach.
BLOBS = [(5.0, -8.0, 30.0, 1.5, (0.3, 7.0, 0.0)), (-6.0, 10.0, 4.0, 0.5, (0.8, 5.0, 1.0)), (20.0, -5.0, 3.5, 0.4, (0.8, 6.0, 2.0)), (30.0, 12.0, 5.0, 0.5, (0.6, 8.0, 3.0))]
DEVICES = ["cpu"] + (["cuda"] if vc_tomography.cuda_available() else [])
TOOL = find_tool("vc_tomography_calibration")


def _integrals(t, th, w):
    out = np.zeros(np.broadcast(t, th, w).shape)
    for x, y, sigma, amp, (swing, period, phase) in BLOBS:
        out = out + amp * (1 + swing * np.sin(w / period + phase)) * np.exp(-0.5 * ((t - (x * np.cos(th) + y * np.sin(th))) / sigma) ** 2)
    return out


def _write(root, name, *, rows, cols, per_turn, rise, pixel_um, record_um=None, place=(0.0, 0.0), above=0.0, angle0=0.0):
    """root/name/name_0001/name_0001.h5: a helix of four turns rising `rise` rows a frame. Row v of the frame at
    stage height H [rows] sees the sample at above + (H - (v - (rows - 1) / 2)) pixel / P [tile rows]. record_um: the
    pixel its record states (default: the pixel it has). Returns the master and the height of the middle frame [rows]."""
    q = pixel_um / P
    n = 4 * round(per_turn) + 1
    d = root / name / f"{name}_0001"
    d.mkdir(parents=True)
    angles = angle0 + np.arange(n) * 360.0 / per_turn
    heights = rise * np.arange(n)
    th = np.radians(angles)[:, None, None]
    t = (np.arange(cols)[None, None, :] - (cols - 1) / 2) * q + place[0] * np.cos(th) + place[1] * np.sin(th)
    w = above + q * (heights[:, None, None] - (np.arange(rows)[None, :, None] - (rows - 1) / 2))
    proj = np.rint(40000.0 * np.exp(-_integrals(t, th, w)) + 100.0).astype(np.uint16)
    with h5py.File(d / f"{name}_0001.h5", "w") as f:
        g = f.create_group("1.1")
        g["title"], g["start_time"], g["end_time"], g["sample/name"] = "tomo:helical", "2025-05-10T10:00:00.000000+02:00", "2025-05-10T10:01:00.000000+02:00", name
        tc = g.create_group("technique/tomoconfig")
        for k, v in (("detector", [b"det3"]), ("rotation", [b"mrsrot", b"srot"]), ("translation_z", [b"mrsz", b"sz"]), ("translation_y", [b"mryrot", b"yrot"])):
            tc[k] = np.array(v, dtype=object)
        sc = g.create_group("technique/scan")
        for key, value, unit in (("energy", 116.0, "keV"), ("effective_propagation_distance", 1000.0, "mm"), ("exposure_time", 10.0, "ms"), ("latency_time", 1.0, "ms"),
                                 ("sample_pixel_size", record_um or pixel_um, "um")):
            sc[key] = value
            sc[key].attrs["units"] = unit
        sc["scan_type"] = "CONTINUOUS"
        g["technique/optic/sample_pixel_size"] = record_um or pixel_um
        g["technique/optic/sample_pixel_size"].attrs["units"] = "um"
        for si, stype in enumerate(("tomo:dark", "tomo:flat", "tomo:projections", "tomo:flat")):
            g[f"technique/subscans/scan{si}/type"] = stype
        frames = [("2.1", "dark images", 2, np.full((3, rows, cols), 100, np.uint16)), ("3.1", "flat images 1", 1, np.full((4, rows, cols), 40100, np.uint16)),
                  ("4.1", "projections", 0, proj), ("5.1", "flat images 2", 1, np.full((4, rows, cols), 40100, np.uint16))]
        for idx, (entry, title, key, arr) in enumerate(frames):
            e = f.create_group(entry)
            e["title"], e["technique/image_key"] = title, key
            e["start_time"], e["end_time"] = f"2025-05-10T10:00:{idx * 10:02d}.000000+02:00", f"2025-05-10T10:00:{idx * 10 + 9:02d}.000000+02:00"
            e["instrument/machine/current"] = 200.0
            e["instrument/machine/current"].attrs["units"] = "mA"
            e["instrument/positioners/yrot"] = 0.0
            e["instrument/positioners/sz"] = 0.0
            sub = d / f"scan{idx + 2:04d}"
            sub.mkdir()
            with h5py.File(sub / "det3_0000.h5", "w") as lf:
                lf.create_dataset("/entry_0000/instrument/det3/data", data=arr, chunks=(1, rows, cols))
            layout = h5py.VirtualLayout(shape=arr.shape, dtype=np.uint16)
            layout[:] = h5py.VirtualSource(f"scan{idx + 2:04d}/det3_0000.h5", "/entry_0000/instrument/det3/data", shape=arr.shape)
            e.create_virtual_dataset("instrument/det3/image", layout)
            if key == 0:
                e["measurement/mrsrot"] = angles
                e["measurement/mrsrot"].attrs["units"] = "deg"
                e["measurement/mrsz"] = heights * pixel_um * 1e-3
                e["measurement/mrsz"].attrs["units"] = "mm"
                e["measurement/mrsrot_delta"] = np.full(n, 360.0 / per_turn)
                e["measurement/mrsrot_period"] = np.full(n, 0.011)
                e["instrument/mrsrot_trig/data"] = angles
                e["instrument/mrsrot_delta/data"] = np.full(n, 360.0 / per_turn)
                e["instrument/mrsz_center/data"] = heights * pixel_um * 1e-3
    return str(d / f"{name}_0001.h5"), float(heights[n // 2])


def _calibration(scans, *, rows, cols, per_turn, pixel_um, axial_scale=0.0):
    """the geometry step's file of scans (name, master, middle height [rows of the record], d: None for the scan
    nothing moved); axial_scale: the sample travels 1 + axial_scale rows per row of the record"""
    stretch = [{"name": "helix", "index": 0, "helix": True, "frames": 4 * per_turn + 1, "first": 0, "end": 4 * per_turn + 1, "offset": 0}]
    axis = (cols - 1) / 2
    return {
        "model": "joint", "scans": [m for _, m, _, _ in scans],
        "layout": {"rows": rows, "cols": cols, "frames_per_turn": per_turn, "pixel_um": pixel_um, "row_sign": 1.0, "row_time": 0.0, "rows_from_middle": False, "frame_period_s": 0.011,
                   "fan": 0.0, "per_depth": 0.0, "window_columns": cols, "anchor": 0,
                   "scans": [{"name": name, "mid_height": mid, "coarse_axis": axis, "axis_in_field": True, "moved_on_stage": d is not None, "stretches": stretch} for name, _, mid, d in scans]},
        "map": {"i": [], "j": [], "eu": [], "ev": [], "c0": axis, "cs": cols / 2, "v0": (rows - 1) / 2, "vs": rows / 2},
        "row_time": {"seconds_per_row": 0.0, "frame_period_s": 0.011, "frames_per_row": 0.0, "from_middle": False},
        "parameters": {"roll": 0.0, "pitch": 0.0, "about_height": 2.0, "stage": {"height_once": [0.0, 0.0], "axis_twice": [0.0, 0.0]},
                       "scans": [{"axis": axis, "axis_slope": 0.0, "axial_scale": axial_scale, "column_scale": 0.0, "mid_height": mid, "d": list(d or (0.0, 0.0)), "height": 0.0,
                                  "height_once": [0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "stretch_height": {"helix": 0.0}} for _, _, mid, d in scans]}}


@pytest.fixture(scope="module")
def acquisition(tmp_path_factory):
    """the projections folder, the mosaic's calibration (a path), the reference's (a path), and the middle heights"""
    root = tmp_path_factory.mktemp("two_detectors")
    proj = root / "projections"
    tile = dict(rows=ROWS, cols=COLS, per_turn=PER_TURN, rise=6.0 / PER_TURN, pixel_um=P)
    b, _ = _write(proj, "sample_2.4_T1-04", place=(TILE_B, 0.0), angle0=0.8, **tile)
    a, mid = _write(proj, "sample_2.4_T0-01", **tile)
    cal = _calibration([("T0-01", a, mid, None), ("T1-04", b, mid, (-TILE_B, 0.0))], rows=ROWS, cols=COLS, per_turn=PER_TURN, pixel_um=P)
    r, ref_mid = _write(proj, "overview", rows=REF_ROWS, cols=REF_COLS, per_turn=REF_PER_TURN, rise=3.6 / REF_PER_TURN, pixel_um=RATIO * P, record_um=2 * P, place=PLACE, above=ABOVE, angle0=0.4)
    # its record's pixel is 2 P and its rows are RATIO P: the stage's travel counts RATIO / 2 rows of the record per row
    ref_cal = _calibration([("overview", r, ref_mid * RATIO / 2, None)], rows=REF_ROWS, cols=REF_COLS, per_turn=REF_PER_TURN, pixel_um=2 * P, axial_scale=2 / RATIO - 1)
    (root / "geometry.json").write_text(json.dumps(cal))
    (root / "overview.json").write_text(json.dumps(ref_cal))
    return proj, str(root / "geometry.json"), str(root / "overview.json"), mid, ref_mid


def _reference_slice(h, mid, ref_mid):
    """the reference's slice that shows the height of the tiles' slice h (slices are numbered from the middle frame's
    rows: a tile's slice h shows (ROWS - 1) / 2 - (h - mid), the reference's r shows ABOVE + RATIO ((REF_ROWS - 1) / 2 - (r - ref_mid)))"""
    return ref_mid + (REF_ROWS - 1) / 2 - ((ROWS - 1) / 2 - (h - mid) - ABOVE) / RATIO


# where the search starts: the place 3.6 px off; the height as the records have it (the detectors' middle rows at
# one height), 2.6 of the reference's rows off
START = dict(ax=PLACE[0] + 3, ay=-PLACE[1] - 2, taper=8)
BLEND = dict(taper=4, rebin_angles="measured", log=None)


def test_mosaic_subset_keeps_matching_exposures(tmp_path):
    per_turn = 129.495
    step = 360 / per_turn
    tile = dict(rows=ROWS, cols=COLS, per_turn=per_turn, rise=1 / 16, pixel_um=P)
    a, mid = _write(tmp_path, "sample_2.4_T0-01", angle0=160, **tile)
    b, _ = _write(tmp_path, "sample_2.4_T1-04", angle0=160 + 0.1 * step, place=(TILE_B, 0.0), **tile)
    cal = _calibration([("T0-01", a, mid, None), ("T1-04", b, mid, (-TILE_B, 0.0))],
                       rows=ROWS, cols=COLS, per_turn=round(per_turn), pixel_um=P)

    scans = cal["layout"]["scans"]
    with h5py.File(b) as f:
        angles = f["4.1/measurement/mrsrot"][:]
    angles[140] += 0.03 * step  # Starting here rounds the tile's grid up to 130.

    def image(first, turns=0):
        scans[1]["stretches"] = [dict(scans[0]["stretches"][0], first=first)]
        with h5py.File(b, "r+") as f:
            for key in ("4.1/measurement/mrsrot", "4.1/instrument/mrsrot_trig/data"):
                f[key][:] = angles + 360 * turns
        rec = mosaic.canvas_reconstruction(tmp_path, cal, device="cpu", params={"angle_subset": "0/2"}, log=None)
        return rec.reconstruct(2, 3)

    expected = image(0)
    for first, turns in [(140, 0), (141, 0), (141, 10)]:
        np.testing.assert_allclose(image(first, turns), expected, atol=1e-6)


def test_mosaic_discovery_requires_a_single_master_per_matching_tile(tmp_path):
    (tmp_path / "sample_2.4_T0-01").mkdir()
    for other in ("sample_2x4_T1-01", "sample_2.4_T1-01_backup", "sample_2.4_other_T1-01"):
        (tmp_path / other).mkdir()
    with pytest.raises(ValueError, match="found 1"):
        bliss.mosaic_masters(str(tmp_path), "sample_2.4")
    (tmp_path / "sample_2.4_T1-04").mkdir()
    with pytest.raises(ValueError, match="no BLISS master"):
        bliss.mosaic_masters(str(tmp_path), "sample_2.4")


@pytest.mark.skipif(find_tool("vc_tomography_reconstruct") is None, reason="vc_tomography_reconstruct is not built")
def test_mosaic_reconstruct_reuses_joint_calibration(acquisition, tmp_path):
    tifffile = pytest.importorskip("tifffile")
    proj, cal, *_ = acquisition
    cache = tmp_path / "cache"
    cache.mkdir()
    with open(cal) as f:
        geometry = json.load(f)
    assert bliss.mosaic_masters(str(proj), "sample_2.4") == geometry["scans"]
    (cache / "geometry.json").write_text(json.dumps(geometry))
    h = SLICES[1]
    cmd = [find_tool("vc_tomography_reconstruct"), str(proj), "--mosaic", "sample_2.4", "--cache_dir", str(cache),
           "--device", "cpu", "--z", str(h), str(h + 1), "--format", "tiff", "--out_root", str(tmp_path)]
    p = subprocess.run([*cmd, "--tag", "auto"], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "geometry calibration loaded" in p.stdout + p.stderr
    want = mosaic.canvas_reconstruction(proj, cal, device="cpu", log=None).reconstruct(h, h + 1)
    auto = mosaic.canvas_reconstruction(proj, tile_family="sample_2.4", cache_dir=cache, device="cpu", log=None)
    np.testing.assert_allclose(auto.reconstruct(h, h + 1), want, atol=1e-6)
    np.testing.assert_allclose(tifffile.imread(tmp_path / "auto" / f"slice_{h:05d}.tiff"), want[0], atol=1e-6)
    conflict = subprocess.run([*cmd, "--tag", "both", "--set", f"geometry={cal}"], capture_output=True, text=True)
    assert conflict.returncode != 0 and "choose either" in conflict.stdout + conflict.stderr


def test_mosaic_detector_taper_is_opt_in(acquisition):
    proj, cal, *_ = acquisition
    default = mosaic.canvas_reconstruction(proj, cal, device="cpu", log=None)
    with open(cal) as f:
        direct = vc_tomography._core.MosaicReconstruction(str(proj), f.read(), device="cpu")
    assert json.loads(default.info())["taper"] == json.loads(direct.info())["taper"] == 0
    tapered = mosaic.canvas_reconstruction(proj, cal, device="cpu", taper=4, log=None)
    assert json.loads(tapered.info())["taper"] == 4


@pytest.mark.parametrize("device", DEVICES)
def test_a_reference_is_measured_and_taken_from_the_calibration(acquisition, tmp_path, device):
    proj, cal, ref_cal, mid, ref_mid = acquisition
    out = tmp_path / "geometry_with_reference.json"
    found = mosaic.measure_reference(str(proj), cal, dict(START, cal=ref_cal), SLICES, out=out, slack=20, rows=6, device=device, **BLEND)
    assert [m["slice"] for m in found["slices"]] == SLICES
    for m in found["slices"]:
        assert m["converged"] and m["iterations"] > 3
        assert m["ax"] == pytest.approx(PLACE[0], abs=0.1) and m["ay"] == pytest.approx(-PLACE[1], abs=0.1)
        assert m["pixel_ratio"] == pytest.approx(RATIO, abs=0.012)     # 0.7 px at the end of its rows; its record is 0.24 px off
        assert m["reference_slice"] == pytest.approx(_reference_slice(m["slice"], mid, ref_mid), abs=0.35)
        # the height is its slice in the record's pixel against the tiles' slice
        assert m["height_um"] == pytest.approx((m["reference_slice"] - ref_mid) * RATIO * P - (m["slice"] - mid) * P, abs=1e-6)
        assert m["relation"]["residual"] < 0.1 * m["at_start"]["residual"] and m["relation"]["rays"] > 2000
        # the first search: whole slices either side of where the records put it, the least inside
        assert len(m["heights"]) == len(m["residuals"]) >= 7 and min(m["residuals"]) < m["residuals"][0] and min(m["residuals"]) < m["residuals"][-1]
    # the height: the records put the two detectors' middle rows at one height, ABOVE tile rows (2.6 of its rows)
    # off; the mean of the three is within a quarter of a row of it
    by_records = (REF_ROWS - 1) / 2 * RATIO * P - (ROWS - 1) / 2 * P
    measured = np.mean([m["height_um"] for m in found["slices"]])
    assert abs(measured - (by_records + ABOVE * P)) < 0.25 * RATIO * P
    # the calibration written: the mosaic's own, with the mean as "reference"
    written, given = json.loads(out.read_text()), json.loads(open(cal).read())
    assert written == json.loads(found["calibration"])
    record = written.pop("reference")
    assert written == given
    assert record["scan"] == "overview" and record["master"].endswith("overview_0001.h5") and len(record["slices"]) == len(SLICES)
    for key in ("ax", "ay", "pixel_ratio", "height_um"):
        assert record[key] == pytest.approx(np.mean([m[key] for m in found["slices"]]), rel=1e-12)
    # a mosaic opened on it takes the reference from there; what is given overrides it; the other calibration has only the records
    rec = mosaic.canvas_reconstruction(str(proj), out, device=device, reference=dict(cal=ref_cal, taper=8), **BLEND)
    info = json.loads(rec.info())["reference"]
    assert info["from"] == dict(place="calibration", pixel_ratio="calibration", height_um="calibration")
    assert all(info[key] == pytest.approx(record[key], rel=1e-12) for key in ("ax", "ay", "pixel_ratio", "height_um"))
    given_place = json.loads(mosaic.canvas_reconstruction(str(proj), out, device=device, reference=dict(START, cal=ref_cal), **BLEND).info())["reference"]
    assert given_place["from"] == dict(place="options", pixel_ratio="calibration", height_um="calibration") and given_place["ax"] == START["ax"]
    started = json.loads(mosaic.canvas_reconstruction(str(proj), cal, device=device, reference=dict(START, cal=ref_cal), **BLEND).info())["reference"]
    assert started["from"] == dict(place="options", pixel_ratio="records", height_um="records") and started["pixel_ratio"] == 2 and started["height_um"] == pytest.approx(by_records)
    # the slice: the wide part of the sample is in it only with the reference
    h = SLICES[1]
    with_reference = rec.reconstruct(h, h + 1)[0]
    plain = mosaic.canvas_reconstruction(str(proj), cal, device=device, **BLEND).reconstruct(h, h + 1)[0]
    assert with_reference.shape == plain.shape == (rec.size, rec.size)
    relation = rec.relations[0]
    assert relation["residual"] < 0.01 and relation["gain"] == pytest.approx(1.0, abs=0.05)
    half = (rec.size - 1) // 2
    yy, xx = np.mgrid[:rec.size, :rec.size] - half
    w = (ROWS - 1) / 2 - (h - mid)
    truth = np.zeros(plain.shape)
    for x, y, sigma, amp, (swing, period, phase) in BLOBS:
        truth += amp * (1 + swing * np.sin(w / period + phase)) / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((xx - x) ** 2 + (yy + y) ** 2) / sigma ** 2)
    truth /= P * 1e-4
    inside = (np.hypot(xx, yy) < 26) | (np.hypot(xx - TILE_B, yy) < 26)
    broad = BLOBS[0][3] / (BLOBS[0][2] * np.sqrt(2 * np.pi)) / (P * 1e-4)
    error, error_plain = (with_reference - truth)[inside], (plain - truth)[inside]
    assert abs(error_plain.mean()) > 0.2 * broad
    assert abs(error.mean()) < 0.03 * broad and abs(error.mean()) < 0.1 * abs(error_plain.mean())


def test_what_measuring_a_reference_refuses(acquisition):
    proj, cal, ref_cal, mid, ref_mid = acquisition
    with pytest.raises(ValueError, match="no reference"):
        mosaic.canvas_reconstruction(str(proj), cal, device="cpu", **BLEND).measure_reference([SLICES[0]])
    # the place may not move beyond the sinogram the canvas was made with
    rec = mosaic.canvas_reconstruction(str(proj), cal, device="cpu", reference=dict(START, cal=ref_cal, ax=START["ax"] + 12, slack=1), **BLEND)
    with pytest.raises(ValueError, match="slack"):
        rec.measure_reference([SLICES[0]], rows=6)
    # the canvas is left as it was: the slice is still made, at the place it was opened with
    assert rec.reconstruct(SLICES[0], SLICES[0] + 1).shape == (1, rec.size, rec.size)
    with pytest.raises(ValueError, match="outside the doable"):
        rec.measure_reference([10 ** 6])


@pytest.mark.skipif(TOOL is None, reason="vc_tomography_calibration is not built")
def test_the_calibration_tool_measures_a_reference(acquisition, tmp_path):
    proj, cal, ref_cal, mid, ref_mid = acquisition
    out = tmp_path / "geometry_with_reference.json"
    p = subprocess.run([str(TOOL), "reference", cal, ref_cal, "--projections", str(proj), "--z", *map(str, SLICES), "--out", str(out), "--rows", "6", "--slack", "20",
                        "--place", str(START["ax"]), str(START["ay"]), "--set", "tile_taper=4", "--set", "tile_rebin=measured", "--set", "reference_taper=8",
                        "--device", "cpu", "--cache_dir", str(tmp_path / "cache")], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    record = json.loads(out.read_text())["reference"]
    want = mosaic.measure_reference(str(proj), cal, dict(START, cal=ref_cal), SLICES, slack=20, rows=6, device="cpu", **BLEND)
    want = json.loads(want["calibration"])["reference"]
    for key in ("ax", "ay", "pixel_ratio", "height_um"):
        assert record[key] == pytest.approx(want[key], abs=1e-6)
    assert "written to" in p.stdout and p.stdout.count("converged") == len(SLICES)


@pytest.mark.skipif(find_tool("vc_tomography_reconstruct") is None, reason="vc_tomography_reconstruct is not built")
def test_the_reconstruct_tool_takes_a_reference(acquisition, tmp_path):
    tifffile = pytest.importorskip("tifffile")
    proj, cal, ref_cal, mid, ref_mid = acquisition
    out = tmp_path / "geometry_with_reference.json"
    mosaic.measure_reference(str(proj), cal, dict(START, cal=ref_cal), SLICES, out=out, slack=20, rows=6, device="cpu", **BLEND)
    h = SLICES[1]
    settings = ["--set", f"geometry={out}", "--set", "tile_rebin=measured"]
    with_reference = ["--set", f"reference={ref_cal}", "--set", "reference_taper=8"]

    def run(tag, *more):
        p = subprocess.run([find_tool("vc_tomography_reconstruct"), str(proj), "--device", "cpu", *settings, *more, "--z", str(h), str(h + 1), "--format", "tiff",
                            "--out_root", str(tmp_path), "--tag", tag, "--cache_dir", str(tmp_path / "cache")], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        return tifffile.imread(tmp_path / tag / f"slice_{h:05d}.tiff")

    got, plain = run("reference", *with_reference, "--set", "tile_taper=4"), run("plain", "--set", "tile_taper=4")
    run("default_taper")
    assert json.loads((tmp_path / "default_taper" / "manifest.json").read_text())["mosaic"]["taper"] == 0
    want = mosaic.canvas_reconstruction(str(proj), out, device="cpu", reference=dict(cal=ref_cal, taper=8), **BLEND).reconstruct(h, h + 1)[0]
    assert got.shape == want.shape and np.abs(got - want).max() < 1e-5 * np.abs(want).max()
    assert np.abs(got - plain).max() > 0.05 * np.abs(want).max()      # (the same calibration without the setting: no reference)
