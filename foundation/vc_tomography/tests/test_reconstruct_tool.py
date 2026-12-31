"""vc_tomography_reconstruct (tools/vc_tomography_reconstruct.cpp) and vc_tomography::Reconstruction end to end, on a small synthetic
two-scan helical acquisition written the way BLISS / Lima write one (a rest turn, a helix of four turns, a rest
turn; 200 x 240 frames) with a joint geometry calibration made up for it (helpers.joint_calibration): the outputs of both
modes and formats, uint8 alone, the reference volume's mask, previews, the config file, and what is refused."""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

from vc_tomography import _core
from vc_tomography import geometry as G
from vc_tomography.recon import HelicalRecon

from helpers import find_tool, joint_calibration, s3_server

h5py = pytest.importorskip("h5py")
tifffile = pytest.importorskip("tifffile")

# the executable: beside the extension in a build tree, else on the PATH (an installed package)
TOOL = find_tool("vc_tomography_reconstruct")
pytestmark = pytest.mark.skipif(TOOL is None, reason="vc_tomography_reconstruct is not built")
ROWS, COLS, PIXEL_UM = 200, 240, 8.64


def _write(root, name, angles, heights_rows, axis_offset_px, outer=None):
    """root/name/name_0001/name_0001.h5 and its detector files: 20 darks, 20 flats, the projections, 20 flats.
    outer: (radius, direction in degrees, amplitude, sigma) of a third Gaussian of the sample, off the axis"""
    d = root / name / f"{name}_0001"
    d.mkdir(parents=True)
    n = len(angles)
    rng = np.random.default_rng(len(name))
    col = np.arange(COLS) - (COLS - 1) / 2 - axis_offset_px
    entries = [("2.1", "dark images", 2, np.full((20, ROWS, COLS), 100, np.uint16)),
               ("3.1", "flat images 1", 1, (20100 + rng.integers(0, 50, (20, ROWS, COLS))).astype(np.uint16))]
    th = np.deg2rad(angles)[:, None]
    line = 0.6 * np.exp(-0.5 * ((col[None] - 30 * np.cos(th)) / 9.0) ** 2) + 0.4 * np.exp(-0.5 * ((col[None] + 20 * np.sin(th)) / 6.0) ** 2)
    if outer is not None:
        radius, direction, amplitude, sigma = outer
        line = line + amplitude * np.exp(-0.5 * ((col[None] - radius * np.cos(th - np.deg2rad(direction))) / sigma) ** 2)
    proj = (100 + 20000 * np.exp(-line))[:, None, :] * np.ones((1, ROWS, 1))
    entries.append(("4.1", "projections 0 - 600", 0, proj.astype(np.uint16)))
    entries.append(("5.1", "flat images 600", 1, (20100 + rng.integers(0, 50, (20, ROWS, COLS))).astype(np.uint16)))
    with h5py.File(d / f"{name}_0001.h5", "w") as f:
        g = f.create_group("1.1")
        g["title"], g["start_time"], g["end_time"], g["sample/name"] = "tomo:helical", "2025-05-10T10:00:00+02:00", "2025-05-10T10:05:00+02:00", name
        tc = g.create_group("technique/tomoconfig")
        for k, v in (("detector", [b"det3"]), ("rotation", [b"mrsrot", b"srot"]), ("translation_z", [b"mrsz", b"sz"]), ("translation_y", [b"mryrot", b"yrot"])):
            tc[k] = np.array(v, dtype=object)
        for k, v, u in (("energy", 116.0, "keV"), ("effective_propagation_distance", 1000.0, "mm"), ("sample_pixel_size", PIXEL_UM, "um")):
            g[f"technique/scan/{k}"] = v
            g[f"technique/scan/{k}"].attrs["units"] = u
        for k, (entry, title, key, frames) in enumerate(entries):
            e = f.create_group(entry)
            e["title"], e["technique/image_key"] = title, key
            e["start_time"], e["end_time"] = f"2025-05-10T10:0{k}:00+02:00", f"2025-05-10T10:0{k}:50+02:00"
            e["measurement/current"] = np.array([80.0, 80.5])
            e["measurement/current"].attrs["units"] = "mA"
            e["instrument/positioners/yrot"] = axis_offset_px * PIXEL_UM * 1e-3
            e["instrument/positioners/yrot"].attrs["units"] = "mm"
            e["instrument/positioners/sz"] = 0.0
            sub = d / f"scan{k + 2:04d}"
            sub.mkdir()
            with h5py.File(sub / "det3_0000.h5", "w") as lf:
                lf.create_dataset("/entry_0000/instrument/det3/data", data=frames, chunks=(1, ROWS, COLS))
            layout = h5py.VirtualLayout(shape=frames.shape, dtype=np.uint16)
            layout[:] = h5py.VirtualSource(f"scan{k + 2:04d}/det3_0000.h5", "/entry_0000/instrument/det3/data", shape=frames.shape)
            e.create_virtual_dataset("instrument/det3/image", layout)
            if key == 0:
                e["measurement/mrsrot"] = angles
                e["measurement/mrsrot"].attrs["units"] = "deg"
                e["measurement/mrsz"] = -np.asarray(heights_rows) * PIXEL_UM * 1e-3        # (row_sign -1)
                e["measurement/mrsz"].attrs["units"] = "mm"
    return str(d / f"{name}_0001.h5")


@pytest.fixture(scope="module")
def acquisition(tmp_path_factory):
    """the projections folder, and the geometry calibration of its two scans"""
    root = tmp_path_factory.mktemp("acquisition")
    # 100 frames per turn at 3.6 deg + 0.3: a rest turn, a helix of four turns rising 150 rows a turn, a rest turn;
    # the second scan half a row higher, 70 columns from the first
    N = 100
    ang = (np.arange(6 * N) * 3.6 + 0.3, ) * 2
    H0 = np.concatenate([np.zeros(N), 0.5 + 150.0 * np.arange(4 * N) / N, np.full(N, 0.5 + 4 * 150.0)])
    H = (H0, H0 + 0.5)
    offsets = (20.5, 90.5)
    masters = [_write(root / "projections", name, a, h, off) for name, a, h, off in zip(("s_HA", "s_TA"), ang, H, offsets)]
    cal = joint_calibration(masters, [(COLS - 1) / 2 + off for off in offsets], H0, rows=ROWS, cols=COLS, frames_per_turn=N, pixel_um=PIXEL_UM)
    path = root / "geometry.json"
    path.write_text(json.dumps(cal, default=float))
    return root / "projections", str(path)


@pytest.fixture(scope="module")
def lone_scan(tmp_path_factory):
    """a projections folder of one scan alone (an HA without a TA: its axis in its field), as `acquisition`'s"""
    root = tmp_path_factory.mktemp("lone")
    N = 100
    H = np.concatenate([np.zeros(N), 0.5 + 150.0 * np.arange(4 * N) / N, np.full(N, 0.5 + 4 * 150.0)])
    master = _write(root / "projections", "s_HA", np.arange(6 * N) * 3.6 + 0.3, H, 20.5)
    cal = joint_calibration([master], [(COLS - 1) / 2 + 20.5], H, rows=ROWS, cols=COLS, frames_per_turn=N, pixel_um=PIXEL_UM)
    path = root / "geometry.json"
    path.write_text(json.dumps(cal, default=float))
    return root / "projections", str(path)


@pytest.fixture(scope="module")
def short_companion(tmp_path_factory):
    """`acquisition` with its TA stopped two frames before its end (PHerc1482 D_TA, ESRF 2026-12-01: 101 998 frames
    of the HA's 102 000), and its geometry calibration"""
    root = tmp_path_factory.mktemp("short")
    N = 100
    ang = np.arange(6 * N) * 3.6 + 0.3
    H0 = np.concatenate([np.zeros(N), 0.5 + 150.0 * np.arange(4 * N) / N, np.full(N, 0.5 + 4 * 150.0)])
    masters = [_write(root / "projections", "s_HA", ang, H0, 20.5), _write(root / "projections", "s_TA", ang[:-2], H0[:-2] + 0.5, 90.5)]
    cal = joint_calibration(masters, [(COLS - 1) / 2 + off for off in (20.5, 90.5)], H0, rows=ROWS, cols=COLS, frames_per_turn=N,
                            pixel_um=PIXEL_UM, scan_frames=[6 * N, 6 * N - 2])
    path = root / "geometry.json"
    path.write_text(json.dumps(cal, default=float))
    return root / "projections", str(path)


def test_a_companion_stopped_two_frames_early(tmp_path, short_companion, acquisition):
    """a pair whose TA holds two frames fewer than its HA is reconstructed as the pair recorded whole, where the two
    frames do not see the slice"""
    p = _run(tmp_path, short_companion, "--fractions", "0.5", "--tag", "short")
    assert "scans: s_HA_0001 (600 projections) + s_TA_0001 (598)" in p.stdout + p.stderr
    vh = json.loads((tmp_path / "short" / "manifest.json").read_text())["slices"][0]["view_height"]
    short, whole = (HelicalRecon(proj, cache_dir=str(tmp_path / tag), device="cpu", params=dict(geometry=geometry), log=lambda *a: None)
                    .reconstruct_heights(vh, vh + 1)[0] for tag, (proj, geometry) in (("s", short_companion), ("w", acquisition)))
    assert short.shape == whole.shape and np.isfinite(short).all() and short.max() > 1
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "short" / "slice_f0.5000.tiff"), short)
    assert np.corrcoef(short.ravel(), whole.ravel())[0, 1] > 0.9999


def test_a_scan_alone_is_reconstructed(tmp_path, lone_scan, acquisition):
    """a folder of one scan without companions is that scan alone; the slice is the HA of a pair's, reconstructed alone"""
    p = _run(tmp_path, lone_scan, "--fractions", "0.5", "--tag", "lone")
    assert "scans: s_HA_0001 (600 projections)" in p.stdout + p.stderr
    m = json.loads((tmp_path / "lone" / "manifest.json").read_text())
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", m["created"])   # UTC, with its zone
    img = tifffile.imread(tmp_path / "lone" / "slice_f0.5000.tiff")
    assert np.isfinite(img).all() and img.max() > 1
    proj, geometry = acquisition
    vh = m["slices"][0]["view_height"]
    r = HelicalRecon(proj, cache_dir=str(tmp_path / "pair"), device="cpu", params=dict(geometry=geometry, only_scan="HA"), log=lambda *a: None)
    ha = r.reconstruct_heights(vh, vh + 1)[0]
    assert ha.shape == img.shape
    assert np.corrcoef(ha.ravel(), img.ravel())[0, 1] > 0.99


def test_scans_choose_the_acquisition_in_a_session_folder(tmp_path, acquisition):
    """--scans: the acquisition's scan folders below a folder that holds another acquisition too (a session's RAW_DATA);
    the slice is the one of the acquisition's own folder"""
    proj, geometry = acquisition
    raw = tmp_path / "RAW_DATA"
    raw.mkdir()
    for name in ("s_HA", "s_TA"):
        (raw / name).symlink_to(proj / name, target_is_directory=True)
    N = 100
    for name, off in (("o_HA", 20.5), ("o_TA", 90.5)):                         # another acquisition: two turns
        _write(raw, name, np.arange(2 * N) * 3.6 + 0.3, 150.0 * np.arange(2 * N) / N, off)
    session = (raw, geometry)
    p = _run(tmp_path, session, "--fractions", "0.5", "--tag", "all", check=False)
    assert p.returncode and "expected one HA/TA family, found 2" in p.stderr, p.stderr
    p = _run(tmp_path, session, "--fractions", "0.5", "--tag", "chosen", "--scans", "s_HA", "s_TA")
    assert "scans: s_HA_0001 (600 projections) + s_TA_0001 (600)" in p.stdout + p.stderr
    _run(tmp_path, acquisition, "--fractions", "0.5", "--tag", "own")
    chosen, own = (tifffile.imread(tmp_path / t / "slice_f0.5000.tiff") for t in ("chosen", "own"))
    np.testing.assert_array_equal(chosen, own)
    m = json.loads((tmp_path / "chosen" / "manifest.json").read_text())
    assert m["scans"] == ["s_HA_0001", "s_TA_0001"]
    p = _run(tmp_path, session, "--fractions", "0.5", "--tag", "none", "--scans", "s_HA", "x_TA", check=False)
    assert p.returncode and "no scan in" in p.stderr and "x_TA" in p.stderr, p.stderr


def test_scans_give_the_roles_in_their_order(tmp_path, acquisition):
    """--scans of folders of one scan each: the family in the order given, the scans' names not parsed (a retake,
    .._TA_B_0001, which the HA/TA name rule does not take: without --scans there is no family); the same scan's place
    twice is refused"""
    N = 100
    ang = np.arange(6 * N) * 3.6 + 0.3
    H0 = np.concatenate([np.zeros(N), 0.5 + 150.0 * np.arange(4 * N) / N, np.full(N, 0.5 + 4 * 150.0)])
    root = tmp_path / "retake"
    masters = [_write(root, "s_HA", ang, H0, 20.5), _write(root, "s_TA_B", ang, H0 + 0.5, 90.5)]
    cal = joint_calibration(masters, [(COLS - 1) / 2 + off for off in (20.5, 90.5)], H0, rows=ROWS, cols=COLS, frames_per_turn=N, pixel_um=PIXEL_UM)
    (tmp_path / "retake.json").write_text(json.dumps(cal, default=float))
    retake = (root, str(tmp_path / "retake.json"))
    p = _run(tmp_path, retake, "--fractions", "0.5", "--tag", "unnamed", check=False)
    assert p.returncode and "expected one HA/TA family, found 0" in p.stderr, p.stderr
    p = _run(tmp_path, retake, "--fractions", "0.5", "--tag", "given", "--scans", "s_HA", "s_TA_B")
    assert "scans: s_HA_0001 (600 projections) + s_TA_B_0001 (600)" in p.stdout + p.stderr
    assert json.loads((tmp_path / "given" / "manifest.json").read_text())["scans"] == ["s_HA_0001", "s_TA_B_0001"]
    _run(tmp_path, acquisition, "--fractions", "0.5", "--tag", "own")      # the same acquisition, its scans named HA and TA
    given, own = (tifffile.imread(tmp_path / t / "slice_f0.5000.tiff").astype(np.float64) for t in ("given", "own"))
    assert np.corrcoef(given.ravel(), own.ravel())[0, 1] > 0.999
    (root / "again").symlink_to(root / "s_HA", target_is_directory=True)
    p = _run(tmp_path, retake, "--fractions", "0.5", "--tag", "twice", "--scans", "s_HA", "again", check=False)
    assert p.returncode and "recorded at the same place" in p.stderr, p.stderr


def _run(tmp_path, acquisition, *args, check=True):
    proj, geometry = acquisition
    p = subprocess.run([str(TOOL), str(proj), "--set", f"geometry={geometry}", "--device", "cpu", "--cache_dir", str(tmp_path / "cache"),
                        "--out_root", str(tmp_path), *args], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if check and p.returncode:
        raise AssertionError(p.stdout[-3000:] + p.stderr[-3000:])
    return p


def test_the_tool_and_the_python_api_agree(tmp_path, acquisition):
    proj, geometry = acquisition
    _run(tmp_path, acquisition, "--fractions", "0.5", "--uint8", "--tag", "f")
    m = json.loads((tmp_path / "f" / "manifest.json").read_text())
    r = HelicalRecon(proj, cache_dir=str(tmp_path / "cache"), device="cpu", params=dict(geometry=geometry), log=lambda *a: None)
    s = m["slices"][0]
    assert s["view_height"] == r.slice_info(0.5).view_height and m["params"] == r.params
    img = r.reconstruct_heights(s["view_height"], s["view_height"] + 1)[0]
    assert np.isfinite(img).all() and img.max() > 1                              # (the synthetic sample)
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "f" / "slice_f0.5000.tiff"), img)
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "f" / "slice_f0.5000_uint8.tif"), _core.to_uint8(img, *m["uint8_window"]))
    assert m["calibration"]["fingerprint"] == r.cal.fingerprint and m["provenance"]["geometry"]["path"] == geometry
    assert not (tmp_path / "f" / "preview").exists()                             # previews are opted in
    # the run's config.json reruns it
    _run(tmp_path, acquisition, "--config", str(tmp_path / "f" / "config.json"), "--tag", "again", "--previews")
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "again" / "slice_f0.5000.tiff"), img)
    assert (tmp_path / "again" / "preview" / "slice_f0.5000.png").exists() and (tmp_path / "again" / "contact_sheet.png").exists()


@pytest.mark.parametrize("fmt", ["zarr", "tiff"])
@pytest.mark.parametrize("flags,kinds", [([], {"float32"}), (["--uint8"], {"float32", "uint8"}), (["--uint8_only"], {"uint8"})])
def test_range_outputs(tmp_path, acquisition, fmt, flags, kinds):
    _run(tmp_path, acquisition, "--z", "100", "103", "--roi", "100", "164", "90", "150", "--chunk", "2", "--format", fmt, "--u8_window", "0", "0.1",
         "--u8_compression", "none", "--tag", "t", *flags)
    out = tmp_path / "t"
    names = {"float32": "volume.zarr", "uint8": "volume_uint8.zarr"} if fmt == "zarr" else {"float32": "float32", "uint8": "uint8"}
    assert {k for k, n in names.items() if (out / n).exists()} == kinds
    m = json.loads((out / "manifest.json").read_text())
    assert set(m["outputs"]) == kinds and m["shape_zyx"] == [3, 60, 64] and m["z"] == [100, 103]
    if fmt == "tiff":
        stack = {k: [tifffile.imread(out / names[k] / f"z{z:05d}.{'tiff' if k == 'float32' else 'tif'}") for z in (100, 101, 102)] for k in kinds}
        if kinds == {"float32", "uint8"}:
            for f, u in zip(stack["float32"], stack["uint8"]):
                assert f.shape == (60, 64) and f.dtype == np.float32 and u.dtype == np.uint8
                N = m["provenance"]["reconstructor"]["grid_size"]
                np.testing.assert_array_equal(u, _core.to_uint8(f, 0, 0.1, (N, 100, 90)))   # 0 outside the reconstruction disk
    else:
        from vc_reader.reader import open_zarr
        for k in kinds:
            assert open_zarr(str(out / names[k] / "0")).shape == (3, 60, 64)


def test_binned_frames(tmp_path, acquisition):
    """--bin 2: the slices of frames read in bins of 2 x 2, as the Python API makes them; refused with --reduce"""
    proj, geometry = acquisition
    _run(tmp_path, acquisition, "--bin", "2", "--z", "40", "42", "--format", "tiff", "--tag", "b")
    m = json.loads((tmp_path / "b" / "manifest.json").read_text())
    r = HelicalRecon(proj, device="cpu", params=dict(geometry=geometry), log=lambda *a: None, bin=2)
    assert m["provenance"]["frames"]["bin"] == 2 and m["provenance"]["pixel_size_m"] == pytest.approx(2 * PIXEL_UM * 1e-6)
    N = r.info["grid_size"]
    assert m["shape_zyx"] == [2, N, N] and (r.cal.rows, r.cal.cols) == (ROWS // 2, COLS // 2)
    h = r.lo + 41                                                                   # (z counts from the lowest doable height)
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "b" / "float32" / "z00041.tiff"), r.reconstruct_heights(h, h + 1)[0])
    p = _run(tmp_path, acquisition, "--bin", "2", "--reduce", "1", "--z", "40", "41", "--tag", "x", check=False)
    assert p.returncode and "either reduced" in p.stderr


def test_reference_volume_masks_the_uint8_output(tmp_path, acquisition):
    proj, geometry = acquisition
    r = HelicalRecon(proj, cache_dir=str(tmp_path / "cache"), device="cpu", params=dict(geometry=geometry), log=lambda *a: None)
    N, nz = r.info["grid_size"], r.hi - r.lo
    ref = np.zeros((nz, N, N), np.uint8)
    ref[:, 100:130, 110:150] = 200
    w = _core.OmeZarrWriter(str(tmp_path / "ref.zarr"), ref.shape, np.uint8, chunks=(32, 64, 64))
    w.write(0, ref)
    w.close()
    args = ["--z", "100", "103", "--roi", "100", "164", "90", "150", "--chunk", "1", "--format", "tiff", "--u8_window", "0", "0.1"]
    _run(tmp_path, acquisition, *args, "--uint8_only", "--tag", "plain")
    _run(tmp_path, acquisition, *args, "--uint8", "--reference_volume", str(tmp_path / "ref.zarr"), "--tag", "masked")
    for z in (100, 101, 102):     # three chunks: the masks are read ahead into two buffers in turn
        plain = tifffile.imread(tmp_path / "plain" / "uint8" / f"z{z:05d}.tif")
        np.testing.assert_array_equal(tifffile.imread(tmp_path / "masked" / "uint8" / f"z{z:05d}.tif"), np.where(ref[z, 90:150, 100:164], plain, 0))
    assert json.loads((tmp_path / "masked" / "manifest.json").read_text())["reference_volume"]["level_shape"] == [nz, N, N]
    _run(tmp_path, acquisition, *args, "--uint8_only", "--reference_volume", str(tmp_path / "ref.zarr"), "--u8_kept_min", "1", "--tag", "floor")
    zeros = 0
    for z in (100, 101, 102):
        plain, keep = tifffile.imread(tmp_path / "plain" / "uint8" / f"z{z:05d}.tif"), ref[z, 90:150, 100:164] > 0
        zeros += int((plain[keep] == 0).sum())
        np.testing.assert_array_equal(tifffile.imread(tmp_path / "floor" / "uint8" / f"z{z:05d}.tif"), np.where(keep, np.maximum(plain, 1), 0))
    assert zeros
    assert json.loads((tmp_path / "floor" / "manifest.json").read_text())["uint8_kept_min"] == 1
    _run(tmp_path, acquisition, "--fractions", "0.5", "--uint8_only", "--reference_volume", str(tmp_path / "ref.zarr"),
         "--u8_kept_min", "7", "--tag", "single")
    assert json.loads((tmp_path / "single" / "manifest.json").read_text())["uint8_kept_min"] == 7
    p = _run(tmp_path, acquisition, *args, "--uint8_only", "--u8_kept_min", "1", "--tag", "nomask", check=False)
    assert p.returncode and "--reference_volume" in p.stderr
    p = _run(tmp_path, acquisition, *args, "--uint8_only", "--reference_volume", str(tmp_path / "ref.zarr"), "--u8_kept_min", "1", "--bbox", "110", "120",
             "100", "110", "--tag", "box", check=False)
    assert p.returncode and "--bbox" in p.stderr
    p = _run(tmp_path, acquisition, *args, "--reference_volume", str(tmp_path / "ref.zarr"), "--tag", "float", check=False)
    assert p.returncode and "--uint8" in p.stderr


def test_the_atlas_layout_whole_and_in_parts(tmp_path, acquisition):
    """The atlas layout's options (docs/reconstruction.md) at a small scale: the store written whole, and in two parts on
    whole shards that vc_tomography_assemble completes, hold the values of the default (Zarr v2) store at every level."""
    import shutil
    from vc_reader.reader import ZarrReader
    assemble = find_tool("vc_tomography_assemble")
    if assemble is None:
        pytest.skip("vc_tomography_assemble is not built")
    r = HelicalRecon(acquisition[0], cache_dir=str(tmp_path / "cache"), device="cpu", params=dict(geometry=acquisition[1]), log=lambda *a: None)
    ref = np.zeros((r.hi - r.lo, r.info["grid_size"], r.info["grid_size"]), np.uint8)
    ref[:, 96:145, 104:160] = 1                                                   # masked, the kept voxels at least 1
    w = _core.OmeZarrWriter(str(tmp_path / "ref.zarr"), ref.shape, np.uint8, chunks=(32, 64, 64))
    w.write(0, ref)
    w.close()
    common = ["--reference_volume", str(tmp_path / "ref.zarr"), "--u8_kept_min", "1",
              "--roi", "100", "164", "90", "150", "--chunk", "4", "--uint8_only", "--u8_window", "0", "0.1", "--u8_compression", "none",
              "--zarr_chunks", "4", "4", "4", "--levels", "3"]
    # level 0's shards are 8 slices, level 1's and 2's hold 16 of level 0: parts of 16 slices leave only level 2 to assemble
    atlas = ["--zarr_version", "3", "--zarr_shards", "8", "8", "4", "--zarr_name", "/", "--ngff_translation", "pooling", "--metadata_json"]
    _run(tmp_path, acquisition, "--z", "64", "96", *common, "--tag", "v2")
    _run(tmp_path, acquisition, "--z", "64", "96", *common, *atlas, "--tag", "whole")
    merged = tmp_path / "merged.zarr"
    for tag, z in (("p1", ("80", "96")), ("p0", ("64", "80"))):
        _run(tmp_path, acquisition, "--z", *z, "--part_of_z", "64", "96", *common, *atlas, "--tag", tag)
        part = tmp_path / tag / "volume_uint8.zarr"
        assert not (part / "metadata.json").exists()                              # (written by assemble only)
        shutil.copytree(part, merged, dirs_exist_ok=True, ignore=lambda d, names: ["zarr.json"] if d == str(part) else [])
    p = subprocess.run([str(assemble), str(merged)], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    v2 = tmp_path / "v2" / "volume_uint8.zarr"
    for store in (tmp_path / "whole" / "volume_uint8.zarr", merged):
        assert json.loads((store / "zarr.json").read_text())["attributes"]["ome"]["version"] == "0.5"
        metadata = json.loads((store / "metadata.json").read_text())
        assert set(metadata) == {"voxel_size_um", "vc_tomography_record"} and metadata["voxel_size_um"] == pytest.approx(PIXEL_UM)
        assert not (store / "vc_tomography_parts").exists()
        # (what a 0 means is said in the volume itself, assembled or not)
        assert metadata["vc_tomography_record"]["vc_tomography_uint8_kept_min"] == 1
        assert json.loads((store / "zarr.json").read_text())["attributes"]["vc_tomography_uint8_kept_min"] == 1
        for level, shard in enumerate([8, 8, 4]):
            meta = json.loads((store / str(level) / "zarr.json").read_text())
            assert meta["chunk_grid"]["configuration"]["chunk_shape"] == [shard] * 3
            assert meta["codecs"][0]["name"] == "sharding_indexed" and meta["codecs"][0]["configuration"]["chunk_shape"] == [4, 4, 4]
        for level in range(3):
            a, b = ZarrReader.open(str(store), level=level), ZarrReader.open(str(v2), level=level)
            assert tuple(a.shape) == tuple(b.shape) == (32 >> level, 60 >> level, 64 >> level)
            np.testing.assert_array_equal(np.asarray(a[0:a.shape[0]]), np.asarray(b[0:b.shape[0]]), err_msg=f"{store.name} level {level}")
    voxels = np.asarray(ZarrReader.open(str(v2), level=0)[0:32])
    assert voxels.max() > 1                                                        # (the synthetic sample is in the window)
    np.testing.assert_array_equal(voxels == 0, ref[64:96, 90:150, 100:164] == 0)
    p = _run(tmp_path, acquisition, "--z", "68", "80", "--part_of_z", "64", "96", *common, *atlas, "--tag", "off", check=False)
    assert p.returncode and "shard" in p.stderr, p.stderr[-2000:]               # a part starts on level 0's shards


def test_what_is_refused(tmp_path, acquisition):
    for args, said in ((["--z", "1", "2", "--heights", "1", "2"], "either --z or --heights"), (["--fractions", "0.5", "--format", "zarr"], "contiguous range"),
                       (["--z", "0", "100000"], "outside the doable"), (["--set", "nonsense=1"], "unknown parameter"),
                       (["--set", "mode=legacy_reference", "--set", "margin=3"], "pins")):
        p = _run(tmp_path, acquisition, *args, "--tag", "x", "--overwrite", check=False)
        assert p.returncode and said in p.stderr, (args, p.stderr)
    _run(tmp_path, acquisition, "--fractions", "0.5", "--tag", "once")
    p = _run(tmp_path, acquisition, "--fractions", "0.5", "--tag", "once", check=False)
    assert p.returncode and "exists" in p.stderr


def test_a_mosaic_is_not_written_in_parts(tmp_path):
    """A mosaic's store is written whole by one run: --part_of_z and --scans are refused, not ignored (a geometry with a scan moved
    on the stage is a mosaic's; the refusal comes before any tile is read)."""
    geometry = tmp_path / "geometry.json"
    geometry.write_text(json.dumps({"layout": {"scans": [{"name": "tile_A", "moved_on_stage": False}, {"name": "tile_B", "moved_on_stage": True}]}}))
    for extra in (["--part_of_z", "0", "8"], ["--scans", "tile_A"]):
        p = subprocess.run([str(TOOL), str(tmp_path / "projections"), "--set", f"geometry={geometry}", "--device", "cpu", "--z", "0", "4",
                            *extra, "--out_root", str(tmp_path / "out"), "--tag", extra[0][2:]],   # (a tag each: a refused run leaves its folder)
                           capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        assert p.returncode and "a mosaic takes no --part_of_z or --scans" in p.stderr, p.stderr[-2000:]

def test_bbox_computes_part_of_the_slice(tmp_path, acquisition):
    _run(tmp_path, acquisition, "--fractions", "0.5", "--tag", "whole")
    _run(tmp_path, acquisition, "--fractions", "0.5", "--bbox", "150", "250", "180", "260", "--tag", "box")
    whole, box = (tifffile.imread(tmp_path / t / "slice_f0.5000.tiff") for t in ("whole", "box"))
    np.testing.assert_array_equal(box[180:260, 150:250], whole[180:260, 150:250])
    box[180:260, 150:250] = 0
    assert not box.any()
    p = _run(tmp_path, acquisition, "--fractions", "0.5", "--bbox", "1", "9999", "2", "8", "--tag", "bad", check=False)
    assert p.returncode and "--bbox must lie within" in p.stderr


def test_one_scan_alone(tmp_path, acquisition):
    """only_scan: each scan reconstructed alone at the poses the calibration gives it, on a grid about the rotation
    axis. The second scan's axis is at its detector's edge: a half acquisition, every line once, and it holds what
    the first holds."""
    proj, geometry = acquisition
    r = HelicalRecon(proj, cache_dir=str(tmp_path / "cache"), device="cpu", params=dict(geometry=geometry), log=lambda *a: None)
    h = r.slice_info(0.5).view_height
    axis = r.rot_center()                                                        # of the merged frame; the scans lie 70 columns apart in it
    assert r.info["grid_size"] == 421 and r.info["merged_width"] == 310
    sizes = {}
    for which in ("main", "companion"):
        r.set_params(only_scan=which)
        assert r.info["merged_width"] == COLS and r.info["projections"] == [600]   # that scan's columns and frames, no others
        sizes[which] = r.info["grid_size"]
    assert sizes == {"main": 2 * round(axis - 70) + 1, "companion": 421}        # twice each scan's own axis column, + 1
    slices = {}
    for which in ("main", "companion", ""):
        r.set_params(only_scan=which, grid_size=161)
        slices[which] = r.reconstruct_heights(h, h + 1)[0]
        assert np.isfinite(slices[which]).all() and slices[which].max() > 1
    yy, xx = np.mgrid[:161, :161] - 80.0
    inside = np.hypot(yy, xx) < 75
    agree = lambda a, b: np.corrcoef(slices[a][inside], slices[b][inside])[0, 1]
    assert agree("main", "companion") > 0.99 and agree("main", "") > 0.995 and agree("companion", "") > 0.995
    with pytest.raises(ValueError, match="only_scan must be"):
        r.set_params(only_scan="first")


def test_a_lone_helix(tmp_path, acquisition):
    """An acquisition of one scan (a lone helix, or one tile of a mosaic) is reconstructed as a pair is, its family of
    one, with the same defaults: the tool and the Python API agree, and the slice is that scan's in the pair
    reconstructed alone (only_scan) on the same grid."""
    root = tmp_path / "lone"
    N = 100
    angles = np.arange(6 * N) * 3.6 + 0.3
    heights = np.concatenate([np.zeros(N), 0.5 + 150.0 * np.arange(4 * N) / N, np.full(N, 0.5 + 4 * 150.0)])
    master = _write(root / "projections", "s_HA", angles, heights, 20.5)
    cal = joint_calibration([master], [(COLS - 1) / 2 + 20.5], heights, rows=ROWS, cols=COLS, frames_per_turn=N, pixel_um=PIXEL_UM)
    (root / "geometry.json").write_text(json.dumps(cal, default=float))
    lone = (root / "projections", str(root / "geometry.json"))
    p = _run(tmp_path, lone, "--fractions", "0.5", "--set", "grid_size=161", "--tag", "f")
    assert "one scan: rotation axis" in p.stdout + p.stderr
    m = json.loads((tmp_path / "f" / "manifest.json").read_text())
    assert m["params"]["sharpness_weighting"] == "auto"                       # the regular defaults
    r = HelicalRecon(lone[0], cache_dir=str(tmp_path / "cache"), device="cpu", params=dict(geometry=lone[1], grid_size=161), log=lambda *a: None)
    assert r.info["merged_width"] == COLS and r.info["projections"] == [600]
    h = m["slices"][0]["view_height"]
    img = r.reconstruct_heights(h, h + 1)[0]
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "f" / "slice_f0.5000.tiff"), img)
    with pytest.raises(ValueError, match="no companion"):
        r._r.companion
    # the same scan in the pair, alone
    pair = HelicalRecon(acquisition[0], cache_dir=str(tmp_path / "pair_cache"), device="cpu", params=dict(geometry=acquisition[1], only_scan="main", grid_size=161),
                        log=lambda *a: None)
    alone = pair.reconstruct_heights(h, h + 1)[0]
    yy, xx = np.mgrid[:161, :161] - 80.0
    inside = np.hypot(yy, xx) < 75
    assert np.isfinite(img).all() and img.max() > 1
    assert np.corrcoef(img[inside], alone[inside])[0, 1] > 0.995


def test_projections_from_a_remote_location(tmp_path, acquisition):
    """PROJECTIONS as a public S3 location (vc_tomography/remote.hpp): the slices are those of the folder on disk bit
    for bit. Single slices are read by byte ranges and hold nothing on disk; a range of slices holds the frame files
    its chunks come back to, and lets go of each when no later chunk reads it, so that nothing is left at the end."""
    proj, geometry = acquisition
    single = ("--fractions", "0.3", "0.6", "--roi", "100", "164", "90", "150", "--tag", "single")
    block = ("--z", "100", "106", "--roi", "100", "164", "90", "150", "--chunk", "2", "--format", "tiff", "--tag", "block")
    for args in (single, block):
        _run(tmp_path / "disk", acquisition, *args)
    with s3_server(proj.parent) as url:
        # (as a bucket's browser page shows the folder)
        remote = (url + "/index.html#projections/", geometry)
        p = _run(tmp_path / "remote", remote, *single)
        assert "nothing is held" not in p.stdout + p.stderr                      # (said of a range of slices only)
        assert not (tmp_path / "remote" / "single" / "stream").exists()
        p = _run(tmp_path / "remote", remote, *block)
        assert "2 frame files" in p.stdout + p.stderr and "are fetched whole and held while later chunks read them" in p.stdout + p.stderr
        assert not (tmp_path / "remote" / "block" / "stream").exists()           # every file was let go
        m = json.loads((tmp_path / "remote" / "block" / "manifest.json").read_text())
        size = sum(os.path.getsize(proj / n / f"{n}_0001" / "scan0004" / "det3_0000.h5") for n in ("s_HA", "s_TA"))
        assert m["remote"]["files_held"] == 2 and m["remote"]["bytes_of_files_held"] == m["remote"]["most_bytes_held_at_once"] == size
        assert m["projections"] == url + "/projections"
        # where the user names the stream directory, it is used, and left empty too
        _run(tmp_path / "remote", remote, *block[:-1], "named", "--stream_dir", str(tmp_path / "held"))
        assert not list((tmp_path / "held").iterdir())
    # While a chunk waits for its frames the log says what has arrived (--fetch_report): on a slow connection, lines
    # of the files fetched whole and of the bytes, none of them once the slices come.
    with s3_server(proj.parent, delay=0.25) as url:
        p = _run(tmp_path / "remote", (url + "/projections", geometry), *block[:-1], "slow", "--fetch_report", "0.1")
        lines = [line for line in (p.stdout + p.stderr).splitlines() if line.startswith("fetching: ")]
        assert lines and all(" of 2 frame files whole, " in line and " GiB received, " in line and line.endswith(" GiB held") for line in lines)
        p = _run(tmp_path / "remote", (url + "/projections", geometry), *block[:-1], "quiet", "--fetch_report", "0")
        assert "fetching: " not in p.stdout + p.stderr
    for tag, names in (("single", ["slice_f0.3000.tiff", "slice_f0.6000.tiff"]), ("block", [f"float32/z{z:05d}.tiff" for z in range(100, 106)]),
                       ("named", [f"float32/z{z:05d}.tiff" for z in range(100, 106)])):
        for name in names:
            a = tifffile.imread(tmp_path / "disk" / ("block" if tag == "named" else tag) / name)
            assert np.isfinite(a).all() and a.std() > 0.005                      # (a slice with content)
            np.testing.assert_array_equal(tifffile.imread(tmp_path / "remote" / tag / name), a)


def test_a_refused_overwrite_leaves_the_volume(tmp_path, acquisition):
    """--overwrite replaces a volume only once the run is sure to go ahead: a rerun refused for want of room in the
    stream directory (a directory of a filesystem with nothing free: /proc, or macOS's /dev) leaves the stores as they were."""
    full = next((d for d in ("/proc", "/dev") if os.path.isdir(d) and shutil.disk_usage(d).free < 1 << 30), None)
    if full is None:
        pytest.skip("no directory with less than 1 GiB free")
    proj, geometry = acquisition
    block = ("--z", "100", "106", "--roi", "100", "164", "90", "150", "--chunk", "2", "--uint8", "--u8_compression", "none", "--tag", "v")
    _run(tmp_path, acquisition, *block)
    out = tmp_path / "v"
    before = {p.relative_to(out): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file() and p.name != "config.json"}
    assert any(p.parts[:2] == ("volume.zarr", "0") and not p.name.startswith(".") and p.name != "zarr.json" for p in before)   # (a chunk)
    with s3_server(proj.parent) as url:
        p = _run(tmp_path, (url + "/projections", geometry), *block, "--overwrite", "--stream_dir", full, check=False)
    assert p.returncode and f"the stream directory {full} has 0 GiB free" in p.stderr, p.stdout[-2000:] + p.stderr[-2000:]
    after = {p.relative_to(out): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file() and p.name != "config.json"}
    assert after.keys() == before.keys() and all(after[k] == before[k] for k in before)
