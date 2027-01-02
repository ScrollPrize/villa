"""Regression tests for vesuvius.coupled_recto_align (Zarr v2 and v3 compatible)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
import zarr

from vesuvius.coupled_recto_align import (
    Surface,
    align_slab,
    enforce_monotone_separation,
    normal_axis,
    open_volume,
    read_tifxyz,
    safe_location,
    sample_slab,
    surface_normals,
    verify_aligned_surface,
    write_tifxyz,
)
from vesuvius.coupled_recto_align.cli import main


def _sheets(center=5, pitch=6, shape=(48, 96)):
    z = normal_axis()[:, None, None]
    d = z - np.broadcast_to(center, shape)
    return (32 + sum(175 * np.exp(-0.5 * ((d - a) / 0.85) ** 2) for a in (-pitch, 0, pitch))).astype(np.uint8)


def _write_zarr_multiscale(path: Path, array: np.ndarray) -> None:
    group = zarr.open_group(str(path), mode="w")
    if hasattr(group, "create_array"):
        group.create_array("raw", data=array, chunks=(16, 16, 16))
    else:
        group.create_dataset("raw", data=array, chunks=(16, 16, 16))
    group.attrs["multiscales"] = [{"axes": ["z", "y", "x"], "datasets": [{"path": "raw"}]}]


def _write_zarr_array(path: Path, array: np.ndarray) -> None:
    if hasattr(zarr, "create_array"):
        zarr.create_array(store=str(path), data=array, chunks=(16, 16, 16))
    else:
        zarr.save_array(str(path), array)


def test_l2_isotonic_projection_exact_and_validates():
    x = np.array([[3, 5, 0], [1, 0, 4], [2, 4, 8]])
    y = enforce_monotone_separation(x, 1)
    np.testing.assert_allclose(y, [[1, 2, 0], [2, 3, 4], [3, 4, 8]])
    with pytest.raises(ValueError):
        enforce_monotone_separation(x, -1)


def test_dense_separation_with_drift_and_missing_core():
    drift = 5 * np.linspace(-1, 1, 96) ** 3
    slab = _sheets(drift, 9)
    slab[:, 6:40, 35:59] = 32
    valid = np.ones(slab.shape[1:], bool)
    valid[25:31, 26:40] = False
    result = align_slab(slab, valid, vox_um=9.612, down=2)
    lo, mid, hi = [result[f"z_{key}_v5"][valid] for key in ("lower", "core", "upper")]
    assert result["meta"]["dense_violations"] == 0
    assert result["meta"]["components"] == 1
    assert np.max(np.abs(result["z_core_v5"] - drift)[valid]) < 0.5 * 9
    assert min((mid - lo).min(), (hi - mid).min()) >= result["meta"]["d_min_vox"] - 1e-5
    assert np.all(result["z_recto_v5"][~valid] == 0)


def test_disconnected_pieces_are_solved_independently():
    """Two disconnected valid patches at opposite depths (-4 and +4 vox) must not pull each other."""
    h, w = 48, 96
    left = _sheets(center=-4.0, pitch=7, shape=(h, w))
    right = _sheets(center=+4.0, pitch=7, shape=(h, w))
    slab = np.zeros_like(left)
    valid = np.zeros((h, w), dtype=bool)
    valid[4:44, 4:40] = True
    valid[4:44, 56:92] = True
    slab[:, :, :48] = left[:, :, :48]
    slab[:, :, 48:] = right[:, :, 48:]

    result = align_slab(slab, valid, vox_um=9.612, down=2, with_carto=True)
    assert result["meta"]["components"] == 2
    assert len(result["meta"]["component_recto_offsets_vox"]) == 2
    assert result["meta"]["dense_violations"] == 0
    assert result["carto"]["summary"]["components"] == 2
    np.testing.assert_allclose(result["z_core_v5"][4:44, 4:40], -4.0, atol=0.35)
    np.testing.assert_allclose(result["z_core_v5"][4:44, 56:92], +4.0, atol=0.35)
    assert np.all(result["z_recto_v5"][~valid] == 0)


@pytest.mark.parametrize("widths", [(36, 84), (84, 36), (36, 36)])
def test_disconnected_recto_offset_isolated_from_other_fragment_profile(widths):
    """Widening a disconnected right fragment (sigma 0.85 -> 1.8) must not shift left core or left recto."""
    left_w, right_w = widths
    z = normal_axis()[:, None, None]

    def make_slab(right_sigma: float):
        slab = np.full((49, 48, left_w + right_w + 24), 32, dtype=np.uint8)
        valid = np.zeros(slab.shape[1:], dtype=bool)
        for start, width, sigma in [(4, left_w, 0.85), (20 + left_w, right_w, right_sigma)]:
            profile = sum(175.0 * np.exp(-0.5 * ((z - d) / sigma) ** 2) for d in (-9.0, 0.0, 9.0))
            slab[:, 4:44, start:start + width] = np.clip(32.0 + profile, 0, 255).astype(np.uint8)
            valid[4:44, start:start + width] = True
        return slab, valid

    left_area = np.s_[4:44, 4:4 + left_w]
    cube_narrow, mask = make_slab(0.85)
    cube_wide, _ = make_slab(1.8)

    res_narrow = align_slab(cube_narrow, mask, vox_um=9.612, down=2)
    res_wide = align_slab(cube_wide, mask, vox_um=9.612, down=2)
    res_left_only = align_slab(cube_narrow[:, 4:44, 4:4 + left_w], np.ones((40, left_w), dtype=bool), vox_um=9.612, down=2)

    assert res_narrow["meta"]["components"] == 2
    assert res_wide["meta"]["components"] == 2
    # Both tracked core and exported recto on the unchanged left fragment are strictly invariant.
    np.testing.assert_array_equal(res_narrow["z_core_v5"][left_area], res_wide["z_core_v5"][left_area])
    np.testing.assert_array_equal(res_narrow["z_recto_v5"][left_area], res_wide["z_recto_v5"][left_area])
    # Exact equivalence with solving the tight left rectangle alone.
    np.testing.assert_array_equal(res_narrow["z_core_v5"][left_area], res_left_only["z_core_v5"])
    np.testing.assert_array_equal(res_narrow["z_recto_v5"][left_area], res_left_only["z_recto_v5"])
    # Meanwhile the wider right component receives its own larger CT half-thickness estimate.
    h_left_a, h_right_a = res_narrow["meta"]["component_recto_offsets_vox"]
    h_left_b, h_right_b = res_wide["meta"]["component_recto_offsets_vox"]
    assert h_left_a == pytest.approx(h_left_b)
    assert h_right_b > h_right_a + 0.5


@pytest.mark.parametrize("down", [1, 2, 4])
def test_padded_single_component_matches_paired_and_tight_crop(down):
    """Masking out a distant second island on the same canvas must leave the remaining island unchanged."""
    y, x = np.indices((48, 144))
    left = (4 <= y) & (y < 44) & (4 <= x) & (x < 40)
    right = (4 <= y) & (y < 44) & (56 <= x) & (x < 140)
    xyz = np.stack([x, y, np.full_like(x, 12)], axis=-1).astype(np.float64)
    dz = np.arange(25)[:, None, None] - 12 - np.where(left, (x - 4) * 3.0 / 35.0 - 1.5, 0.0)
    volume = (32 + sum(175 * np.exp(-0.5 * ((dz - p) / 0.85) ** 2) for p in (-9, 0, 9))).astype(np.uint8)

    def sample(mask: np.ndarray):
        surface = Surface(Path("."), xyz, mask, b"{}")
        cube, used = sample_slab(volume, surface, *surface_normals(surface))
        np.testing.assert_array_equal(used, mask)
        return cube, used

    cube_both, mask_both = sample(left | right)
    cube_single, mask_single = sample(left)
    np.testing.assert_array_equal(cube_both[:, left], cube_single[:, left])

    res_both = align_slab(cube_both, mask_both, vox_um=9.612, down=down)
    res_single = align_slab(cube_single, mask_single, vox_um=9.612, down=down)
    res_tight = align_slab(cube_single[:, 4:44, 4:40], mask_single[4:44, 4:40], vox_um=9.612, down=down)

    assert res_both["meta"]["components"] == 2
    assert res_single["meta"]["components"] == 1
    for field in ("z_core_v5", "z_recto_v5"):
        np.testing.assert_array_equal(res_both[field][left], res_single[field][left])
        np.testing.assert_array_equal(res_single[field][left].reshape(40, 36), res_tight[field])
    assert res_single["meta"]["component_recto_offsets_vox"][0] == pytest.approx(
        res_both["meta"]["component_recto_offsets_vox"][0]
    )


def test_five_voxel_drift_and_input_immutability():
    slab = _sheets()
    original = slab.copy()
    result = align_slab(slab, np.ones(slab.shape[1:], bool), vox_um=9.612)
    np.testing.assert_allclose(result["z_core_v5"], 5, atol=0.1)
    np.testing.assert_array_equal(slab, original)
    half = result["meta"]["recto_export_offset_vox"]
    assert 1.2 <= half <= 3.2
    assert half == result["meta"]["h_recto_med"]
    assert result["meta"]["component_recto_offsets_vox"] == [half]
    np.testing.assert_allclose(result["z_recto_v5"], min(5 + half, 8), atol=0.1)


def test_clipped_neighbor_distinguishes_boundary_from_sheet_separation():
    """When one neighbor sits beyond ±12 vox, report boundary limitation and only the observed neighbor clearance."""
    slab = _sheets(center=-5.0, pitch=9)
    mask = np.ones(slab.shape[1:], bool)
    with pytest.raises(ValueError, match="seed"):
        align_slab(slab, mask, vox_um=9.612)
    result = align_slab(slab, mask, vox_um=9.612, seed_vox=-4.0)
    meta = result["meta"]
    assert meta["edge_limited"] is True
    assert meta["lower_boundary_limited"] is True
    assert meta["upper_boundary_limited"] is False
    # Lower neighbor is pinned to the -12 slab boundary; measured_sheet_separation_vox reports only the observed upper side.
    assert meta["measured_sheet_separation_vox"] == pytest.approx(meta["upper_clearance_vox"])
    assert meta["lower_clearance_vox"] >= meta["d_min_vox"] - 1e-5
    np.testing.assert_allclose(result["z_core_v5"], -5.0, atol=0.15)


@pytest.fixture()
def grid(tmp_path):
    root = tmp_path / "seg"
    root.mkdir()
    y, x = np.indices((32, 48), dtype=np.float32)
    for axis, a in zip("xyz", [x + 1.5, y + 1.5, np.full_like(x, 20.25)]):
        a[1, 2] = np.nan
        a[2, 4] = -1
        tifffile.imwrite(root / f"{axis}.tif", a)
    mask = np.full((64, 96, 3), 255, dtype=np.uint8)
    mask[10, 11, 0] = 254
    mask[20:40, :, 1] = 0
    tifffile.imwrite(root / "mask.tif", mask, photometric="rgb")
    tifffile.imwrite(root / "generations.tif", x.astype(np.uint16))
    (root / "meta.json").write_text('{"format":"tifxyz","scale":[1,1],"uuid":"abc"}\n', encoding="utf-8")
    return root


def _volume():
    z = np.arange(42)[:, None, None] - 20.25
    profile = 20 + sum(176 * np.exp(-0.5 * ((z - a) / 1.1) ** 2) for a in (-8, 0, 8))
    return np.broadcast_to(profile.astype(np.uint8), (42, 37, 52)).copy()


@pytest.mark.parametrize("kind", ["npy", "zarr"])
def test_full_round_trip_and_signed_normal_verification(grid, tmp_path, kind):
    surface = read_tifxyz(grid)
    assert surface.valid.sum() == 32 * 48 - 3 and not surface.valid[5, 5]
    array = _volume()
    src = tmp_path / f"ct.{kind}"
    if kind == "npy":
        np.save(src, array)
    else:
        _write_zarr_multiscale(src, array)
    out = tmp_path / "aligned"
    args = [
        "--tifxyz", str(grid),
        "--cube-npy" if kind == "npy" else "--zarr", str(src),
        "--out", str(out),
        "--vox-um", "9.612",
        "--verify",
    ]
    main(args)
    final = read_tifxyz(out)
    assert final.points.shape == surface.points.shape
    assert np.array_equal(final.valid, surface.valid)
    assert np.array_equal(final.points[~final.valid], surface.points[~final.valid], equal_nan=True)
    assert np.isfinite(final.points[final.valid]).all()
    for name in ("meta.json", "mask.tif", "generations.tif"):
        assert (grid / name).read_bytes() == (out / name).read_bytes()

    # Independent signed-vector check passes with matching orientation and REJECTS reversed orientation!
    ok = verify_aligned_surface(grid, out, flip_normals=False)
    assert ok["verified"] is True and ok["max_signed_vector_error_vox"] < 1e-4
    with pytest.raises(ValueError, match="Signed XYZ displacement"):
        verify_aligned_surface(grid, out, flip_normals=True)

    # CLI --verify-only enforces requested orientation explicitly
    main(["--verify-only", "--reference", str(grid), "--aligned", str(out), "--no-flip-normals"])
    with pytest.raises(SystemExit):
        main(["--verify-only", "--reference", str(grid), "--aligned", str(out), "--flip-normals"])

    # Existing output directory is never overwritten
    with pytest.raises(SystemExit):
        main(args)


def test_verification_rejects_mutated_frozen_vertex(grid, tmp_path):
    src = tmp_path / "ct.npy"
    np.save(src, _volume())
    out = tmp_path / "aligned"
    main(["--tifxyz", str(grid), "--cube-npy", str(src), "--out", str(out), "--vox-um", "9.612", "--save-diagnostics"])
    # Tamper with the masked-out vertex (5, 5)
    z_arr = tifffile.imread(out / "z.tif").copy()
    z_arr[5, 5] += 2.0
    tifffile.imwrite(out / "z.tif", z_arr)
    with pytest.raises(ValueError, match="Frozen or invalid"):
        verify_aligned_surface(grid, out, flip_normals=False)


def test_atomic_write_leaves_no_partial_output_on_error(grid, tmp_path, monkeypatch):
    surface = read_tifxyz(grid)
    normals, valid = surface_normals(surface)
    out = tmp_path / "atomic_fail"
    real_write = tifffile.imwrite
    calls = {"n": 0}

    def boom(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated disk error")
        return real_write(*args, **kwargs)

    monkeypatch.setattr(tifffile, "imwrite", boom)
    with pytest.raises(OSError, match="simulated disk error"):
        write_tifxyz(surface, out, normals, np.zeros(valid.shape, dtype=np.float32), valid)
    assert not out.exists()
    assert not list(tmp_path.glob(f".{out.name}.staging-*"))


def test_normal_interpolation_and_rejection(grid, tmp_path):
    surface = read_tifxyz(grid)
    normals, valid = surface_normals(surface)
    np.testing.assert_array_equal(normals[valid, 2], 1)
    flipped, _ = surface_normals(surface, flip=True)
    np.testing.assert_array_equal(flipped, -normals)
    z, y, x = np.indices((40, 38, 53), dtype=np.float32)
    stack, used = sample_slab(x + y + 2 * z, surface, flipped, valid, block=13)
    np.testing.assert_allclose(stack[:, 0, 0], 3 + 2 * (20.25 - normal_axis()))
    assert np.array_equal(valid, used)
    with pytest.raises(ValueError, match="invalidate"):
        write_tifxyz(surface, tmp_path / "bad", flipped, np.full(valid.shape, 30), valid)


def test_read_only_s3_and_redaction(tmp_path, monkeypatch):
    assert safe_location("s3://bucket/path/vol.zarr?token=secret") == "s3://bucket/[redacted]"
    assert safe_location("https://user:pw@example.com/private/0?sig=1") == "https://example.com/[redacted]"
    folder = tmp_path / "ct.zarr"
    _write_zarr_array(folder, _volume())
    calls = []

    if hasattr(getattr(zarr, "storage", None), "FsspecStore"):
        local_store_cls = zarr.storage.LocalStore

        class MockS3FS:
            def __init__(self, *, anon):
                calls.append(anon)

        monkeypatch.setitem(sys.modules, "s3fs", SimpleNamespace(S3FileSystem=MockS3FS))
        monkeypatch.setattr(
            zarr.storage,
            "FsspecStore",
            lambda *, fs, path, read_only: local_store_cls(folder, read_only=read_only),
        )
        a = open_volume("s3://example/ct.zarr", anonymous=True)
        assert a.read_only and calls == [True]
        np.testing.assert_array_equal(a[:], _volume())
    else:
        class MockS3:
            def __init__(self, *, anon):
                calls.append(anon)

            def get_mapper(self, path, *, check):
                calls.append((path, check))
                return zarr.DirectoryStore(str(folder))

        monkeypatch.setitem(sys.modules, "s3fs", SimpleNamespace(S3FileSystem=MockS3))
        a = open_volume("s3://example/ct.zarr", anonymous=True)
        assert a.read_only and calls == [True, ("s3://example/ct.zarr", False)]
        np.testing.assert_array_equal(a[:], _volume())


def test_strongly_ambiguous_drift():
    drift = 5 * np.sin(np.linspace(-np.pi / 2, np.pi / 2, 96))
    slab = _sheets(drift, 9)
    slab[:, 6:40, 35:59] = 32
    valid = np.ones(slab.shape[1:], bool)
    valid[25:31, 26:40] = False
    with pytest.raises(ValueError, match="seed"):
        align_slab(slab, valid, vox_um=9.612, down=2)


def test_native_reader_released_on_bad_data(grid, tmp_path, monkeypatch):
    state = []

    class Reader:
        @staticmethod
        def open(*args, **kwargs):
            state.append(kwargs)
            return SimpleNamespace(ndim=3, shape=(2, 2, 2), dtype=np.uint8, close=lambda: state.append("closed"))

    monkeypatch.setitem(sys.modules, "vc_reader.reader", SimpleNamespace(ZarrReader=Reader))
    with pytest.raises(SystemExit):
        main([
            "--zarr", "s3://example/scan.vcd3d.zarr", "--level", "2", "--anonymous",
            "--tifxyz", str(grid), "--out", str(tmp_path / "out"), "--vox-um", "9.612",
        ])
    assert state[0]["cache_writes"] is False
    assert state[0]["auth"] is None and state[0]["level"] == 2
    assert state[1] == "closed"


def test_oriented_npy_and_historical_mode(tmp_path):
    src = tmp_path / "oriented.npy"
    np.save(src, np.pad(_sheets(center=0, pitch=8), ((11, 11), (0, 0), (0, 0))))
    out = tmp_path / "offsets"
    main([
        "--cube-npy", str(src), "--slab", "--out", str(out), "--vox-um", "9.612",
        "--historical", "--save-diagnostics",
    ])
    assert np.load(out / "z_recto_v5.npy").shape == (48, 96)
    assert json.loads((out / "alignment.json").read_text(encoding="utf-8"))["projection"] == "legacy"
    assert not (out / "x.tif").exists()
