"""vc_tomography_reconstruct (tools/vc_tomography_reconstruct.cpp) and vc_tomography::Reconstruction end to end, on a small synthetic
two-scan helical acquisition written the way BLISS / Lima write one (a rest turn, a helix of four turns, a rest
turn; 200 x 240 frames) with a joint geometry calibration made up for it (helpers.joint_calibration): the outputs of both
modes and formats, uint8 alone, the reference volume's mask, previews, the config file, and what is refused."""
import json
import os
from pathlib import Path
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
    assert r.params["quadratic_overlap"] and r.info["quadratic_overlap"]
    assert r.params["motion_3d"] and not r.info["motion_3d"]  # no fan in this calibration
    assert "motion_3d" not in s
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


def test_motion_default_and_opt_out(tmp_path, acquisition):
    proj, geometry = acquisition
    cal = json.loads(Path(geometry).read_text())
    cal["layout"]["fan"] = 1.e-5
    path = tmp_path / "geometry.json"
    path.write_text(json.dumps(cal))
    source = proj, str(path)
    r = HelicalRecon(proj, cache_dir=str(tmp_path / "cache"), device="cpu",
                     params=dict(geometry=str(path)), log=lambda *a: None)
    assert r.info["motion_3d"]
    _run(tmp_path, source, "--fractions", "0.5", "--tag", "auto")
    result = json.loads((tmp_path / "auto" / "manifest.json").read_text())
    # The two helices advance 150 rows per turn on a 200-row detector.
    # No slice has enough common views of the 65-row strip.
    assert result["slices"][0]["motion_3d"] in ("incomplete_turn", "insufficient_overlap")
    _run(tmp_path, source, "--fractions", "0.5", "--tag", "off", "--set", "motion_3d=false")
    off = json.loads((tmp_path / "off" / "manifest.json").read_text())
    assert not off["params"]["motion_3d"] and "motion_3d" not in off["slices"][0]
    r.set_params(motion_3d=False)
    assert not r.info["motion_3d"] and r.info["quadratic_overlap"]
    a, b = (tifffile.imread(tmp_path / tag / "slice_f0.5000.tiff") for tag in ("auto", "off"))
    np.testing.assert_array_equal(a, b)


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
    p = _run(tmp_path, acquisition, *args, "--reference_volume", str(tmp_path / "ref.zarr"), "--tag", "float", check=False)
    assert p.returncode and "--uint8" in p.stderr


def test_what_is_refused(tmp_path, acquisition):
    for args, said in ((["--z", "1", "2", "--heights", "1", "2"], "either --z or --heights"), (["--fractions", "0.5", "--format", "zarr"], "contiguous range"),
                       (["--z", "0", "100000"], "outside the doable"), (["--set", "nonsense=1"], "unknown parameter"),
                       (["--set", "mode=legacy_reference", "--set", "margin=3"], "pins")):
        p = _run(tmp_path, acquisition, *args, "--tag", "x", "--overwrite", check=False)
        assert p.returncode and said in p.stderr, (args, p.stderr)
    _run(tmp_path, acquisition, "--fractions", "0.5", "--tag", "once")
    p = _run(tmp_path, acquisition, "--fractions", "0.5", "--tag", "once", check=False)
    assert p.returncode and "exists" in p.stderr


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
        assert not r.info["quadratic_overlap"]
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
    assert not r.info["quadratic_overlap"] and not r.info["motion_3d"]
    h = m["slices"][0]["view_height"]
    img = r.reconstruct_heights(h, h + 1)[0]
    r.set_params(quadratic_overlap=False)
    np.testing.assert_array_equal(img, r.reconstruct_heights(h, h + 1)[0])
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


def test_shared_projection_cache_reconstructs_offline(tmp_path, acquisition, monkeypatch):
    proj, geometry = acquisition
    args = ("--z", "100", "106", "--roi", "100", "164", "90", "150", "--chunk", "2", "--format", "tiff", "--tag", "block")
    _run(tmp_path / "local", acquisition, *args)
    monkeypatch.setenv("VC_TOMOGRAPHY_PROJECTION_CACHE", str(tmp_path / "shared"))
    monkeypatch.setenv("VC_TOMOGRAPHY_CACHE_MIN_FREE_BYTES", "0")
    monkeypatch.setenv("VC_TOMOGRAPHY_CACHE_OFFLINE", "0")
    with s3_server(proj.parent) as url:
        remote = (url + "/projections", geometry)
        _run(tmp_path / "online", remote, *args)
    # A new executable, new calibration cache and no server. No temporary whole-file staging.
    monkeypatch.setenv("VC_TOMOGRAPHY_CACHE_OFFLINE", "1")
    _run(tmp_path / "offline", remote, *args)
    for label in ("online", "offline"):
        out = tmp_path / label / "block"
        assert not (out / "stream").exists()
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["remote"]["files_held"] == 0
        cache = manifest["projection_cache"]
        assert cache["offline"] == (label == "offline")
        if label == "offline":
            assert manifest["remote"]["requests"] == cache["written_bytes"] == cache["fetched_bytes"] == 0
            assert cache["hit_bytes"] > 0
        else:
            assert cache["written_bytes"] == cache["fetched_bytes"] > 0
        for z in range(100, 106):
            path = f"float32/z{z:05d}.tiff"
            np.testing.assert_array_equal(tifffile.imread(out / path), tifffile.imread(tmp_path / "local/block" / path))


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
