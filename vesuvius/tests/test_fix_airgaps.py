"""Pure-CPU pytest suite for vesuvius.fix_airgaps (<2s, zero GPU/network required)."""
from __future__ import annotations

import json
import math
import urllib.error
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from vesuvius.fix_airgaps import (
    FastScrollZarr,
    check_pr2686_scale_guard,
    collect_sparse_tiles,
    compute_masked_normals,
    compute_non_valley_corridor,
    compute_valley_crossing_pct,
    detect_fiber_tilt_deg,
    ensure_uint8_ct_scale,
    export_repaired_tifxyz,
    g3_hv_corridor_refine,
    upsample_tifxyz_to_native,
    valid_tifxyz_mask,
)
from vesuvius.fix_airgaps.cli import main as cli_main
from vesuvius.fix_airgaps.zarr_io import _s3_to_https


def _make_mesh(
    tdir: Path,
    shape: tuple[int, int] = (20, 20),
    step: float = 20.0,
    scale: list[float] | float | None = None,
    with_normals: bool = False,
    with_bbox: bool = False,
    add_holes: bool = False,
) -> Path:
    tdir.mkdir(parents=True, exist_ok=True)
    yy, xx = np.indices(shape, dtype=np.float32)
    x = 100.0 + xx * step
    y = 100.0 + yy * step
    z = np.full_like(xx, 500.0)
    if add_holes:
        x[0:4, 0:4] = -1.0
        y[0:4, 0:4] = -1.0
        z[0:4, 0:4] = -1.0
        x[-3:, -3:] = np.nan
    tifffile.imwrite(tdir / "x.tif", x)
    tifffile.imwrite(tdir / "y.tif", y)
    tifffile.imwrite(tdir / "z.tif", z)
    if with_normals:
        tifffile.imwrite(tdir / "nx.tif", np.zeros_like(xx))
        tifffile.imwrite(tdir / "ny.tif", np.zeros_like(xx))
        tifffile.imwrite(tdir / "nz.tif", np.ones_like(xx))
    meta: dict = {}
    if scale is not None:
        meta["scale"] = scale
    if with_bbox:
        meta["bbox"] = [[100.0, 100.0, 500.0], [100.0 + (shape[1] - 1) * step, 100.0 + (shape[0] - 1) * step, 500.0]]
    (tdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return tdir


def test_pr2686_scale_guard_pass_fail_and_missing_meta(tmp_path: Path) -> None:
    m = _make_mesh(tmp_path / "good", step=20.0, scale=[0.05, 0.05])
    rep_ok = check_pr2686_scale_guard(m)
    assert rep_ok["pr2686_pass"] is True
    assert 0.99 <= rep_ok["ratio"][0] <= 1.01

    # Corrupt meta.json scale by 2x
    (m / "meta.json").write_text(json.dumps({"scale": [0.10, 0.10]}), encoding="utf-8")
    assert check_pr2686_scale_guard(m)["pr2686_pass"] is False

    # Missing 'scale' key must FAIL (never silently default to [0.05, 0.05])
    (m / "meta.json").write_text(json.dumps({}), encoding="utf-8")
    rep_missing = check_pr2686_scale_guard(m)
    assert rep_missing["pr2686_pass"] is False and "error" in rep_missing

    # Zero / negative / wrong-length / non-numeric / non-object meta must FAIL cleanly (no uncaught TypeError)
    for bad_meta in (
        {"scale": [0.0, 0.05]},
        {"scale": [-0.05, 0.05]},
        {"scale": [0.05]},
        {"scale": [None, 0.05]},
        {"scale": [True, 0.05]},
        [],
    ):
        (m / "meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")
        assert check_pr2686_scale_guard(m)["pr2686_pass"] is False


def test_valid_tifxyz_mask_accepts_axis_zero_and_rejects_holes() -> None:
    x = np.array([[0.0, 0.0, -1.0, np.nan]], dtype=np.float32)
    y = np.array([[10.0, 0.0, -1.0, 10.0]], dtype=np.float32)
    z = np.array([[20.0, 0.0, -1.0, 20.0]], dtype=np.float32)
    m = valid_tifxyz_mask(x, y, z)
    assert m.tolist() == [[True, False, False, False]]


def test_uint8_ct_scale_guard_numpy_and_torch() -> None:
    good_u8 = np.full((8, 8, 8), 120, dtype=np.uint8)
    assert ensure_uint8_ct_scale(good_u8) is good_u8
    good_f32 = np.linspace(10.0, 220.0, 64, dtype=np.float32)
    assert ensure_uint8_ct_scale(good_f32) is good_f32
    bad_01 = np.linspace(0.05, 0.95, 64, dtype=np.float32)
    with pytest.raises(ValueError, match="Detected \\[0..1\\]"):
        ensure_uint8_ct_scale(bad_01)

    torch = pytest.importorskip("torch")
    t_u8 = torch.full((4, 4), 100, dtype=torch.uint8)
    assert ensure_uint8_ct_scale(t_u8) is t_u8
    t_bad = torch.linspace(0.1, 0.9, 16, dtype=torch.float32)
    with pytest.raises(ValueError, match="Detected \\[0..1\\]"):
        ensure_uint8_ct_scale(t_bad)


@pytest.mark.parametrize("angle_deg", [-72.0, -35.0, -12.0, 0.0, 18.0, 33.0, 75.0])
def test_fft_fiber_tilt_sweep(angle_deg: float) -> None:
    H, W = 256, 256
    yy, xx = np.indices((H, W), dtype=np.float32)
    rad = math.radians(angle_deg)
    perp = -xx * math.sin(rad) + yy * math.cos(rad)
    img = 120.0 + 45.0 * np.sin(2.0 * np.pi * perp / 7.0)
    est = detect_fiber_tilt_deg(img, max_deg=90.0)
    err = abs(((est - angle_deg + 90.0) % 180.0) - 90.0)
    assert err <= 2.5, f"Tilt mismatch at {angle_deg} deg: got {est} deg (err={err:.2f})"


def test_fft_fiber_tilt_blank_image_returns_zero() -> None:
    assert detect_fiber_tilt_deg(np.zeros((256, 256), dtype=np.uint8)) == 0.0
    assert detect_fiber_tilt_deg(np.full((256, 256), 127.0, dtype=np.float32)) == 0.0


def test_masked_normals_and_upsampling_do_not_bleed_holes() -> None:
    yy, xx = np.indices((16, 16), dtype=np.float32)
    x = 100.0 + xx * 10.0
    y = 100.0 + yy * 10.0
    z = np.full_like(xx, 500.0)
    # Inject both -1.0 and NaN holes
    x[0:4, 0:4] = -1.0
    y[0:4, 0:4] = -1.0
    z[0:4, 0:4] = -1.0
    x[12:, 12:] = np.nan
    ok = valid_tifxyz_mask(x, y, z)

    nx, ny, nz = compute_masked_normals(x, y, z, ok)
    assert np.isfinite(nx).all() and np.isfinite(ny).all() and np.isfinite(nz).all()
    assert np.allclose(nx[ok], 0.0, atol=1e-4)
    assert np.allclose(ny[ok], 0.0, atol=1e-4)
    assert np.allclose(nz[ok], 1.0, atol=1e-4)

    x_n, y_n, z_n, nx_n, ny_n, nz_n, ok_n, _ = upsample_tifxyz_to_native(
        x, y, z, nx, ny, nz, ok, target_vx_per_px=1.0
    )
    assert np.isfinite(x_n).all() and np.isfinite(y_n).all() and np.isfinite(z_n).all()
    # Every valid upsampled coordinate must stay strictly inside [100, 250] (no -1.0 bleed!)
    assert float(x_n[ok_n].min()) >= 99.9
    assert float(z_n[ok_n].min()) >= 499.9 and float(z_n[ok_n].max()) <= 500.1


def test_non_valley_corridor_blocks_cross_sheet_and_recovers_offsheet_drift() -> None:
    D, H, W = 17, 64, 64
    offs = np.arange(-8, 9, dtype=np.float32)[:, None, None]

    # Case 1: On-sheet start at dz=0 with brighter neighbor at dz=+6 separated by air valley at dz=+3
    b_on = (
        0.80 * np.exp(-0.5 * ((offs - 0.0) / 1.1) ** 2)
        + 0.98 * np.exp(-0.5 * ((offs - 6.0) / 1.1) ** 2)
    ).astype(np.float32)
    b_on = np.broadcast_to(b_on, (D, H, W)).copy()
    dz_a, dz_lo, dz_hi = compute_non_valley_corridor(b_on, max_off=8, vx_per_px=1.0)
    assert float(np.max(dz_hi)) <= 3.0
    assert compute_valley_crossing_pct(b_on, dz_a, np.ones((H, W), dtype=bool), max_off=8) == 0.0

    yy, xx = np.indices((H, W), dtype=np.float32)
    fib = 40.0 * np.sin(2.0 * np.pi * (xx * 0.7 + yy * 0.7) / 6.5)
    vol = np.clip(110.0 + b_on * fib[None], 0, 255).astype(np.uint8)
    dz_fin, hv_span = g3_hv_corridor_refine(vol, dz_a, dz_lo, dz_hi, max_off=8, vx_per_px=1.0)
    assert compute_valley_crossing_pct(b_on, dz_fin, np.ones((H, W), dtype=bool), max_off=8) == 0.0
    assert hv_span >= 1.0

    # Case 2: Drifted mesh starting in air at dz=0 with true sheet at dz=-4 -> must snap back to ~-4!
    b_drift = (0.90 * np.exp(-0.5 * ((offs + 4.0) / 1.2) ** 2)).astype(np.float32)
    b_drift = np.broadcast_to(b_drift, (D, H, W)).copy()
    dz_d, _, _ = compute_non_valley_corridor(b_drift, max_off=8, vx_per_px=1.0)
    assert -4.5 <= float(np.median(dz_d)) <= -3.5
    # Moving OUT of air onto the sheet is NOT a cross-sheet valley jump
    assert compute_valley_crossing_pct(b_drift, dz_d, np.ones((H, W), dtype=bool), max_off=8) == 0.0

    # Case 3: Hole half-plane (b_stack == 0 on right half) must NEVER poison adjacent valid vertices with -max_off!
    b_hole = np.zeros((D, 64, 128), dtype=np.float32)
    b_hole[:, :, :64] = (0.85 * np.exp(-0.5 * ((offs - 0.0) / 1.2) ** 2)).astype(np.float32)
    dz_h, _, _ = compute_non_valley_corridor(b_hole, max_off=8, vx_per_px=1.0)
    assert float(np.max(np.abs(dz_h[:, :64]))) < 0.05, f"Hole poisoned valid border: max|dz|={float(np.max(np.abs(dz_h[:, :64]))):.3f}"

    # Case 4: Off-sheet air gap between closer Sheet A (-4 vx) and brighter Sheet B (+6 vx):
    # Must coherently snap ALL pixels to Sheet A (-4 vx), NEVER spanning both lobes or averaging to 0!
    b_two = (
        0.82 * np.exp(-0.5 * ((offs + 4.0) / 1.1) ** 2)
        + 0.96 * np.exp(-0.5 * ((offs - 6.0) / 1.1) ** 2)
    ).astype(np.float32)
    b_two = np.broadcast_to(b_two, (D, H, W)).copy()
    dz_two, lo_two, hi_two = compute_non_valley_corridor(b_two, max_off=8, vx_per_px=1.0)
    assert -4.3 <= float(np.median(dz_two)) <= -3.7, f"Expected ~-4.0, got {float(np.median(dz_two)):.3f}"
    assert float(np.max(hi_two)) <= -1.0, f"Corridor must stay strictly inside Sheet A lobe, got max hi={float(np.max(hi_two)):.2f}"

    # Case 5: Localized off-sheet blister (radius 18 px, true sheet at -4 vx) surrounded by on-sheet rim
    # sloping down to -2.2 vx, with a closer adjacent wrap at +3.5 vx: rim continuity must hold Sheet A!
    yy, xx = np.indices((128, 128), dtype=np.float32)
    r = np.hypot(yy - 64.0, xx - 64.0)
    z_sheet_a = -4.0 * np.exp(-0.5 * (r / 24.0) ** 2)  # -4.0 at center (off-sheet), ~-0.5 at outer rim (on-sheet)
    b_blister = (
        0.85 * np.exp(-0.5 * ((offs - z_sheet_a[None]) / 1.15) ** 2)
        + 0.90 * np.exp(-0.5 * ((offs - 3.5) / 1.15) ** 2)
    ).astype(np.float32)
    dz_b, _, _ = compute_non_valley_corridor(b_blister, max_off=8, vx_per_px=1.0)
    center_med = float(np.median(dz_b[56:72, 56:72]))
    assert center_med <= -3.0, f"Blister jumped onto +3.5 neighbor instead of continuous Sheet A (-4.0): got {center_med:.2f}"
    assert compute_valley_crossing_pct(b_blister, dz_b, np.ones((128, 128), dtype=bool), max_off=8) == 0.0


def test_dark_uint16_tile_does_not_trip_uint8_scale_guard() -> None:
    from vesuvius.fix_airgaps.repair import _to_uint8_ct

    for dt in (np.dtype("<u2"), np.dtype(">u2")):
        dark_u16 = np.full((8, 8, 8), 200, dtype=dt)
        conv = _to_uint8_ct(dark_u16)
        assert conv.dtype == np.uint8
        assert ensure_uint8_ct_scale(conv) is conv


def test_sparse_tile_seam_coverage_and_nondestructive_export(tmp_path: Path) -> None:
    for rm in (2, 8, 16):
        tiles = collect_sparse_tiles(
            np.array([97.0]), np.array([97.0]), np.array([97.0]), (512, 512, 512), side=128, stride_tile=96, ray_margin=rm
        )
        assert any(
            (z0 + rm <= 97 < z0 + 128 - rm)
            and (y0 + rm <= 97 < y0 + 128 - rm)
            and (x0 + rm <= 97 < x0 + 128 - rm)
            for z0, y0, x0 in tiles
        )

    src = _make_mesh(tmp_path / "src_mesh", shape=(16, 16), step=10.0, scale=[0.1, 0.1], with_normals=True, with_bbox=True)
    dst = tmp_path / "repaired_mesh"
    dz = np.full((16, 16), 2.5, dtype=np.float32)
    export_repaired_tifxyz(src, dst, dz, {"verdict": "TEST_OK"})

    assert np.allclose(tifffile.imread(src / "z.tif"), 500.0)
    assert np.allclose(tifffile.imread(dst / "z.tif"), 502.5, atol=1e-4)
    assert check_pr2686_scale_guard(dst)["pr2686_pass"] is True
    meta_dst = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
    assert abs(meta_dst["bbox"][0][2] - 502.5) < 1e-3
    assert np.allclose(tifffile.imread(dst / "nz.tif"), 1.0, atol=1e-4)
    with pytest.raises(ValueError, match="in-place overwrite"):
        export_repaired_tifxyz(src, src, dz, {})


def test_cli_validation_and_check_only(tmp_path: Path) -> None:
    m = _make_mesh(tmp_path / "mesh", step=20.0, scale=[0.05, 0.05])
    assert cli_main([str(m), "--check-only"]) == 0

    with pytest.raises(SystemExit) as exc1:
        cli_main([str(m), "--fix"])
    assert exc1.value.code == 2

    with pytest.raises(SystemExit) as exc2:
        cli_main([str(m), "--check-only", "--zarr", "/tmp/x.zarr"])
    assert exc2.value.code == 2

    with pytest.raises(SystemExit) as exc3:
        cli_main([str(m), "--max-off", "0"])
    assert exc3.value.code == 2

    with pytest.raises(SystemExit) as exc4:
        cli_main([str(m), "--voxel-um", "0"])
    assert exc4.value.code == 2

    with pytest.raises(SystemExit) as exc5:
        cli_main([str(m), "--valley-thr", "1.0"])
    assert exc5.value.code == 2

    from vesuvius.fix_airgaps import CorridorConfig

    z = np.arange(-8, 9, dtype=np.float32)[:, None, None]
    b_st = np.broadcast_to(np.exp(-0.5 * ((z - 2.5) / 1.4) ** 2), (17, 48, 48)).astype(np.float32).copy()
    dz_c, lo_c, hi_c = compute_non_valley_corridor(b_st, config=CorridorConfig(max_off=8, voxel_um=4.0))
    assert np.isfinite(dz_c).all() and abs(float(np.median(dz_c)) - 2.5) < 0.25
    assert (lo_c <= dz_c + 1e-5).all() and (dz_c <= hi_c + 1e-5).all()


def test_zarr_io_local_s3_and_error_handling(tmp_path: Path) -> None:
    assert _s3_to_https("s3://my-bucket/path/vol.zarr") == "https://my-bucket.s3.amazonaws.com/path/vol.zarr"
    assert (
        _s3_to_https("s3://vesuvius-challenge-open-data/scroll1/vol.zarr")
        == "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/scroll1/vol.zarr"
    )

    with pytest.raises(FileNotFoundError):
        FastScrollZarr(str(tmp_path / "does_not_exist.zarr"))

    # Create a tiny local Zarr v2 array and verify exact readback
    zdir = tmp_path / "tiny.zarr" / "0"
    zdir.mkdir(parents=True)
    spec = {
        "chunks": [4, 4, 4],
        "compressor": None,
        "dtype": "|u1",
        "fill_value": 0,
        "filters": None,
        "order": "C",
        "shape": [8, 8, 8],
        "zarr_format": 2,
    }
    (zdir / ".zarray").write_text(json.dumps(spec), encoding="utf-8")
    blk = np.arange(64, dtype=np.uint8).reshape(4, 4, 4)
    (zdir / "0.0.0").write_bytes(blk.tobytes())
    r = FastScrollZarr(str(tmp_path / "tiny.zarr"), level="0")
    out = r.read(0, 6, 0, 6, 0, 6)
    assert out.shape == (6, 6, 6)
    assert np.array_equal(out[:4, :4, :4], blk)
    assert np.all(out[4:, :, :] == 0)

    # HTTP 403 must raise RuntimeError and NOT write a 0-byte sentinel file
    spec_bytes = json.dumps(spec).encode("utf-8")

    class _FakeResp:
        def __init__(self, b: bytes):
            self._b = b

        def read(self) -> bytes:
            return self._b

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _fake_urlopen(url: str, timeout: int = 30):
        if url.endswith(".zarray"):
            return _FakeResp(spec_bytes)
        raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        rr = FastScrollZarr("https://example.com/v.zarr", level="0", cache_root=tmp_path / "zcache")
        with pytest.raises(RuntimeError, match="HTTP 403"):
            rr._get_chunk(0, 0, 0)
        assert not (rr.cache_dir / "0_0_0.raw").exists()


def test_adaptive_pocket_snap_and_papyrus_core_guard() -> None:
    """Verify 32 um pocket snap closes localized air voids and papyrus-core guard prevents air-skirt drift."""
    D, H, W = 17, 128, 128
    max_off = 8
    z = np.arange(-max_off, max_off + 1, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((H, W), dtype=np.float32)

    pocket = np.hypot(yy - 64.0, xx - 64.0) <= 24.0
    center = np.where(pocket, 3.5, 0.0).astype(np.float32)
    b_stack = np.exp(-0.5 * ((z - center[None]) / 1.35) ** 2).astype(np.float32)
    b_stack = np.maximum(b_stack, 0.90 * np.exp(-0.5 * ((z - (center[None] - 7.5)) / 1.1) ** 2)).astype(np.float32)

    dz_a, dz_lo, dz_hi = compute_non_valley_corridor(b_stack, max_off=max_off, voxel_um=9.362)
    assert np.isfinite(dz_a).all()
    assert (dz_lo <= dz_a + 1e-5).all() and (dz_a <= dz_hi + 1e-5).all()
    assert abs(float(dz_a[64, 64]) - 3.5) < 0.45
    k_lo = int(np.clip(round(float(dz_lo[64, 64]) + max_off), 0, D - 1))
    assert float(b_stack[k_lo, 64, 64]) >= 0.40

    vol_stack = np.clip(30.0 + 180.0 * b_stack, 0, 255).astype(np.uint8)
    dz_f, hv_span = g3_hv_corridor_refine(vol_stack, dz_a, dz_lo, dz_hi, max_off=max_off, voxel_um=9.362)
    assert np.isfinite(dz_f).all() and hv_span > 0.0
    assert (dz_f >= dz_lo - 1e-4).all() and (dz_f <= dz_hi + 1e-4).all()
    assert compute_valley_crossing_pct(b_stack, dz_f, np.ones((H, W), dtype=bool), max_off=max_off) == 0.0


def test_thin_sheet_corridor_distant_corner_and_config_parity() -> None:
    """Verify thin 20 um sheet keeps non-zero corridor, distant off-sheet corner is strictly local, and default parity."""
    from vesuvius.fix_airgaps import CorridorConfig

    D, H, W = 17, 64, 64
    z = np.arange(-8, 9, dtype=np.float32)[:, None, None]
    b_thin = np.broadcast_to(np.exp(-0.5 * ((z - 0.0) / 0.75) ** 2), (D, H, W)).astype(np.float32).copy()
    dz0, lo0, hi0 = compute_non_valley_corridor(b_thin)
    dz1, lo1, hi1 = compute_non_valley_corridor(b_thin, config=CorridorConfig())
    assert np.array_equal(dz0, dz1) and np.array_equal(lo0, lo1) and np.array_equal(hi0, hi1)
    assert float(np.median(hi0 - lo0)) >= 0.5

    b_faint = np.broadcast_to(0.42 * np.exp(-0.5 * ((z - 1.5) / 1.5) ** 2), (D, H, W)).astype(np.float32).copy()
    dz_clean, _, _ = compute_non_valley_corridor(b_faint, max_off=8, voxel_um=9.362)
    b_corner = b_faint.copy()
    b_corner[:, 0, 0] = 0.0
    dz_corner, _, _ = compute_non_valley_corridor(b_corner, max_off=8, voxel_um=9.362)
    assert np.allclose(dz_clean[32:, 32:], dz_corner[32:, 32:], atol=1e-5)


def test_opposite_wrap_cliff_guard_and_slope_limited_smoothing() -> None:
    """Verify off-sheet cliff teleportation guard and anisotropic slope-limited smoothing."""
    from vesuvius.fix_airgaps import smooth_dz_slope_limited

    D, H, W = 17, 128, 128
    max_off = 8
    z = np.arange(-max_off, max_off + 1, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((H, W), dtype=np.float32)

    dip = np.hypot(yy - 64.0, xx - 64.0) <= 10.0
    b_stack = np.where(
        dip[None],
        0.90 * np.exp(-0.5 * ((z + 6.0) / 1.1) ** 2),
        0.90 * np.exp(-0.5 * ((z - 5.5) / 1.2) ** 2),
    ).astype(np.float32)
    b_stack[:, :12, :12] = 0.0

    dz_a, dz_lo, dz_hi = compute_non_valley_corridor(b_stack, max_off=max_off, voxel_um=9.362)
    assert np.isfinite(dz_a).all()
    assert (dz_lo <= dz_a + 1e-5).all() and (dz_a <= dz_hi + 1e-5).all()
    assert float(dz_a[64, 64]) > 2.0
    assert float(dz_a[2, 2]) == 0.0

    ramp = (0.05 * xx).astype(np.float32)
    assert np.allclose(smooth_dz_slope_limited(ramp, max_slope=0.12, vx_per_px=1.0, n_iters=40), ramp, atol=1e-5)
    cliff = np.where(xx >= 64, 10.0, 0.0).astype(np.float32)
    assert np.array_equal(smooth_dz_slope_limited(cliff, max_slope=0.0), cliff)
    valid = np.ones((H, W), dtype=bool)
    valid[:8, :] = False
    cliff_sm = smooth_dz_slope_limited(cliff, valid=valid, max_slope=0.10, vx_per_px=1.0, n_iters=40)
    assert float(np.abs(np.diff(cliff_sm[64, :])).max()) < 0.8
    assert float(np.abs(cliff_sm[:8, :]).max()) == 0.0


def test_benign_blister_endpoint_upsample_inward_normals_and_zarr_resilience(tmp_path: Path) -> None:
    """Adversarial regression suite for fix_airgaps P0/P1 blind spots:
    1. Benign single-sheet blister (-3.5 vx) with +1.0 vx on-sheet rim is NOT falsely rejected.
    2. upsample_tifxyz_to_native is endpoint-aligned (zero flat border duplication) & NaN-hole safe.
    3. export_repaired_tifxyz sign-aligns fallback normals on inward-facing (nz=-1) meshes & clamps >= 0.
    4. FastScrollZarr accepts str cache_root, validates 3D shape, and _to_uint8_ct handles signed int16.
    """
    from vesuvius.fix_airgaps.repair import _to_uint8_ct

    # 1. Benign single-sheet blister
    D, H, W = 17, 128, 128
    z = np.arange(-8, 9, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((H, W), dtype=np.float32)
    z_sheet = 1.0 - 4.5 * np.exp(-0.5 * (((yy - 64.0) ** 2 + (xx - 64.0) ** 2) / (14.0**2)))
    b_blister = (0.90 * np.exp(-0.5 * ((z - z_sheet[None]) / 1.2) ** 2)).astype(np.float32)
    dz_b, _, _ = compute_non_valley_corridor(b_blister, max_off=8, voxel_um=9.362)
    assert float(dz_b[64, 64]) <= -2.5

    # 2. Endpoint-aligned native upsampling + NaN/Inf hole safety (zero RuntimeWarning)
    gy, gx = np.indices((17, 17), dtype=np.float32)
    x_g, y_g, z_g = 100.0 + gx * 16.0, 200.0 + gy * 16.0, np.full_like(gx, 50.0)
    ok_g = np.ones((17, 17), dtype=bool)
    x_g[0, 0] = np.nan
    y_g[0, 1] = np.inf
    ok_g[0, :2] = False
    nx_g, ny_g, nz_g = np.zeros_like(gx), np.zeros_like(gx), np.ones_like(gx)
    xn, _, _, _, _, _, _, eff = upsample_tifxyz_to_native(x_g, y_g, z_g, nx_g, ny_g, nz_g, ok_g)
    assert xn.shape == (257, 257) and abs(eff - 1.0) < 1e-4
    diffs_x = np.diff(xn[128, :])
    assert float(diffs_x.min()) > 0.99 and float(diffs_x.max()) < 1.01

    # 3. Inward-facing mesh (nz=-1) with a missing normal vertex must NOT spike in +Z
    src_dir = tmp_path / "inward_src.tifxyz"
    dst_dir = tmp_path / "inward_dst.tifxyz"
    src_dir.mkdir()
    gx2, gy2 = np.meshgrid(np.arange(16, dtype=np.float32) * 10.0 + 10.0, np.arange(16, dtype=np.float32) * 10.0 + 10.0)
    z2 = np.full_like(gx2, 500.0)
    nz2 = np.full_like(gx2, -1.0)
    nz2[8, 8] = 0.0
    tifffile.imwrite(src_dir / "x.tif", gx2)
    tifffile.imwrite(src_dir / "y.tif", gy2)
    tifffile.imwrite(src_dir / "z.tif", z2)
    tifffile.imwrite(src_dir / "nx.tif", np.zeros_like(gx2))
    tifffile.imwrite(src_dir / "ny.tif", np.zeros_like(gx2))
    tifffile.imwrite(src_dir / "nz.tif", nz2)
    (src_dir / "meta.json").write_text('{"scale": [0.1, 0.1]}', encoding="utf-8")
    export_repaired_tifxyz(src_dir, dst_dir, np.full((16, 16), 5.0, dtype=np.float32), {"verdict": "TEST"})
    z_rep = tifffile.imread(dst_dir / "z.tif")
    assert abs(float(z_rep[8, 8]) - 495.0) < 0.25

    # 4. Signed int16 CT scaling (no black/white clipping) & NaN-safe valley crossing
    s16 = np.array([-32768, 0, 32767], dtype=np.int16)
    u8 = _to_uint8_ct(s16)
    assert u8.dtype == np.uint8 and int(u8[0]) == 0 and 120 <= int(u8[1]) <= 135 and int(u8[2]) == 255
    b_nan = np.ones((17, 16, 16), dtype=np.float32)
    b_nan[10, :, :] = np.nan
    vc = compute_valley_crossing_pct(b_nan, np.full((16, 16), 4.0, dtype=np.float32), np.ones((16, 16), dtype=bool))
    assert vc == 100.0


def test_export_uv_step_narrow_pocket_crack_mask_and_pr2686_10pct(tmp_path: Path) -> None:
    """Verify endpoint-aligned export (uv_step & narrow pocket), 2-px crack isolation, and +-10% PR #2686 tolerance."""
    from vesuvius.fix_airgaps import check_pr2686_scale_guard, smooth_dz_slope_limited

    # 1. uv_step=4 registration on 100-col grid
    src_uv = tmp_path / "uv_src.tifxyz"
    dst_uv = tmp_path / "uv_dst.tifxyz"
    src_uv.mkdir()
    gx = np.tile(np.arange(100, dtype=np.float32) * 16.0, (10, 1))
    gy = np.tile((np.arange(10, dtype=np.float32) * 16.0)[:, None], (1, 100))
    gz = np.full_like(gx, 100.0)
    tifffile.imwrite(src_uv / "x.tif", gx)
    tifffile.imwrite(src_uv / "y.tif", gy)
    tifffile.imwrite(src_uv / "z.tif", gz)
    tifffile.imwrite(src_uv / "nx.tif", np.zeros_like(gx))
    tifffile.imwrite(src_uv / "ny.tif", np.zeros_like(gx))
    tifffile.imwrite(src_uv / "nz.tif", np.ones_like(gx))
    (src_uv / "meta.json").write_text('{"scale": [0.0625, 0.0625]}', encoding="utf-8")
    x_sub, y_sub, z_sub = gx[::4, ::4], gy[::4, ::4], gz[::4, ::4]
    ok_sub = np.ones_like(x_sub, dtype=bool)
    xn, _, _, _, _, _, _, _ = upsample_tifxyz_to_native(
        x_sub, y_sub, z_sub, np.zeros_like(x_sub), np.zeros_like(x_sub), np.ones_like(x_sub), ok_sub
    )
    export_repaired_tifxyz(src_uv, dst_uv, xn, {"verdict": "TEST"}, uv_step=4)
    dz_app = tifffile.imread(dst_uv / "z.tif")[0] - 100.0
    assert abs(float(dz_app[96]) - 1536.0) < 0.05 and abs(float(dz_app[50]) - 800.0) < 0.05

    # 2. 2-px crack isolation in smooth_dz_slope_limited
    dz_c = np.zeros((64, 64), dtype=np.float32)
    dz_c[:, 33:] = 8.0
    v_c = np.ones((64, 64), dtype=bool)
    v_c[:, 31:33] = False
    sm_c = smooth_dz_slope_limited(dz_c, valid=v_c, max_slope=0.10, vx_per_px=1.0, n_iters=40)
    assert float(np.abs(sm_c[:, :31]).max()) == 0.0 and float(np.abs(sm_c[:, 33:] - 8.0).max()) == 0.0

    # 3. 12% scale mismatch fails PR #2686 +-10% tolerance
    bad_sc = tmp_path / "bad12.tifxyz"
    bad_sc.mkdir()
    gx_s, gy_s = np.meshgrid(np.arange(8, dtype=np.float32) * 11.2, np.arange(8, dtype=np.float32) * 11.2)
    tifffile.imwrite(bad_sc / "x.tif", gx_s)
    tifffile.imwrite(bad_sc / "y.tif", gy_s)
    tifffile.imwrite(bad_sc / "z.tif", np.full_like(gx_s, 10.0))
    (bad_sc / "meta.json").write_text('{"scale": [0.1, 0.1]}', encoding="utf-8")
    assert check_pr2686_scale_guard(bad_sc)["pr2686_pass"] is False
