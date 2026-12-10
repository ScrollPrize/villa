"""Pure-CPU pytest suite for vesuvius.fix_airgaps (zero GPU/network required)."""
from __future__ import annotations

import builtins
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from vc_reader import tifxyz
from vc_reader.reader import ZarrWriter, create_group

from vesuvius.fix_airgaps import (
    CorridorConfig,
    check_pr2686_scale_guard,
    collect_sparse_tiles,
    compute_masked_normals,
    compute_non_valley_corridor,
    compute_valley_crossing_pct,
    detect_fiber_tilt_deg,
    ensure_uint8_ct_scale,
    export_repaired_tifxyz,
    g3_hv_corridor_refine,
    smooth_dz_slope_limited,
    upsample_tifxyz_to_native,
    valid_tifxyz_mask,
    verify_and_repair_tifxyz,
)
from vesuvius.fix_airgaps.cli import main as cli_main


def _make_mesh(
    tdir: Path,
    shape: tuple[int, int] = (20, 20),
    step: float | tuple[float, float] = 20.0,
    scale: list[float] | float | None = None,
    with_normals: bool = False,
    with_bbox: bool = False,
    add_holes: bool = False,
    mask: np.ndarray | None = None,
) -> Path:
    tdir.mkdir(parents=True, exist_ok=True)
    step_x, step_y = (step, step) if isinstance(step, (int, float)) else step
    yy, xx = np.indices(shape, dtype=np.float32)
    x = 100.0 + xx * float(step_x)
    y = 100.0 + yy * float(step_y)
    z = np.full_like(xx, 500.0)
    if add_holes:
        x[0:4, 0:4] = -1.0
        y[0:4, 0:4] = -1.0
        z[0:4, 0:4] = -1.0
        x[-3:, -3:] = np.nan
    tifffile.imwrite(tdir / "x.tif", x)
    tifffile.imwrite(tdir / "y.tif", y)
    tifffile.imwrite(tdir / "z.tif", z)
    if mask is not None:
        tifffile.imwrite(tdir / "mask.tif", np.asarray(mask, dtype=np.uint8))
    if with_normals:
        tifffile.imwrite(tdir / "nx.tif", np.zeros_like(xx))
        tifffile.imwrite(tdir / "ny.tif", np.zeros_like(xx))
        tifffile.imwrite(tdir / "nz.tif", np.ones_like(xx))
    meta: dict = {}
    if scale is not None:
        meta["scale"] = scale
    if with_bbox:
        meta["bbox"] = [
            [100.0, 100.0, 500.0],
            [100.0 + (shape[1] - 1) * float(step_x), 100.0 + (shape[0] - 1) * float(step_y), 500.0],
        ]
    (tdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return tdir


def test_pr2686_scale_guard_pass_fail_anisotropic_and_missing_meta(tmp_path: Path) -> None:
    m = _make_mesh(tmp_path / "good", step=20.0, scale=[0.05, 0.05])
    rep_ok = check_pr2686_scale_guard(m)
    assert rep_ok["pr2686_pass"] is True
    assert 0.99 <= rep_ok["ratio"][0] <= 1.01

    # Anisotropic scale: meta.json stores [scale_x, scale_y] = [0.1, 0.05] for (step_x=10, step_y=20)
    aniso = _make_mesh(tmp_path / "aniso", step=(10.0, 20.0), scale=[0.1, 0.05])
    rep_aniso = check_pr2686_scale_guard(aniso)
    assert rep_aniso["pr2686_pass"] is True
    assert rep_aniso["declared_step_vx"] == [10.0, 20.0]
    assert 0.99 <= rep_aniso["ratio"][0] <= 1.01 and 0.99 <= rep_aniso["ratio"][1] <= 1.01
    # Swapped axes must fail
    (aniso / "meta.json").write_text(json.dumps({"scale": [0.05, 0.1]}), encoding="utf-8")
    assert check_pr2686_scale_guard(aniso)["pr2686_pass"] is False

    # Corrupt meta.json scale by 2x
    (m / "meta.json").write_text(json.dumps({"scale": [0.10, 0.10]}), encoding="utf-8")
    assert check_pr2686_scale_guard(m)["pr2686_pass"] is False

    # Missing 'scale' key must FAIL (never silently default to [0.05, 0.05])
    (m / "meta.json").write_text(json.dumps({}), encoding="utf-8")
    rep_missing = check_pr2686_scale_guard(m)
    assert rep_missing["pr2686_pass"] is False and "error" in rep_missing

    # Zero / negative / wrong-length / non-numeric / non-object meta must FAIL cleanly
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
    assert compute_valley_crossing_pct(b_drift, dz_d, np.ones((H, W), dtype=bool), max_off=8) == 0.0

    # Case 3: Hole half-plane (b_stack == 0 on right half) must NEVER poison adjacent valid vertices
    b_hole = np.zeros((D, 64, 128), dtype=np.float32)
    b_hole[:, :, :64] = (0.85 * np.exp(-0.5 * ((offs - 0.0) / 1.2) ** 2)).astype(np.float32)
    dz_h, _, _ = compute_non_valley_corridor(b_hole, max_off=8, vx_per_px=1.0)
    assert float(np.max(np.abs(dz_h[:, :64]))) < 0.05

    # Case 4: Off-sheet air gap between closer Sheet A (-4 vx) and brighter Sheet B (+6 vx)
    b_two = (
        0.82 * np.exp(-0.5 * ((offs + 4.0) / 1.1) ** 2)
        + 0.96 * np.exp(-0.5 * ((offs - 6.0) / 1.1) ** 2)
    ).astype(np.float32)
    b_two = np.broadcast_to(b_two, (D, H, W)).copy()
    dz_two, _, hi_two = compute_non_valley_corridor(b_two, max_off=8, vx_per_px=1.0)
    assert -4.3 <= float(np.median(dz_two)) <= -3.7
    assert float(np.max(hi_two)) <= -1.0

    # Case 5: Localized off-sheet blister surrounded by on-sheet rim holds continuous Sheet A
    yy, xx = np.indices((128, 128), dtype=np.float32)
    r = np.hypot(yy - 64.0, xx - 64.0)
    z_sheet_a = -4.0 * np.exp(-0.5 * (r / 24.0) ** 2)
    b_blister = (
        0.85 * np.exp(-0.5 * ((offs - z_sheet_a[None]) / 1.15) ** 2)
        + 0.90 * np.exp(-0.5 * ((offs - 3.5) / 1.15) ** 2)
    ).astype(np.float32)
    dz_b, _, _ = compute_non_valley_corridor(b_blister, max_off=8, vx_per_px=1.0)
    assert float(np.median(dz_b[56:72, 56:72])) <= -3.0
    assert compute_valley_crossing_pct(b_blister, dz_b, np.ones((128, 128), dtype=bool), max_off=8) == 0.0


def test_dark_uint16_tile_does_not_trip_uint8_scale_guard() -> None:
    from vesuvius.fix_airgaps.repair import _to_uint8_ct

    for dt in (np.dtype("<u2"), np.dtype(">u2")):
        dark_u16 = np.full((8, 8, 8), 200, dtype=dt)
        conv = _to_uint8_ct(dark_u16)
        assert conv.dtype == np.uint8
        assert ensure_uint8_ct_scale(conv) is conv


def test_sparse_tile_seam_coverage_and_nondestructive_export_preserves_mask(tmp_path: Path) -> None:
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

    mask = np.full((16, 16), 255, dtype=np.uint8)
    mask[:3, :3] = 0
    src = _make_mesh(
        tmp_path / "src_mesh",
        shape=(16, 16),
        step=10.0,
        scale=[0.1, 0.1],
        with_normals=True,
        with_bbox=True,
        mask=mask,
    )
    dst = tmp_path / "repaired_mesh"
    dz = np.full((16, 16), 2.5, dtype=np.float32)
    export_repaired_tifxyz(src, dst, dz, {"verdict": "TEST_OK"})

    assert np.allclose(tifffile.imread(src / "z.tif"), 500.0)
    surf_dst = tifxyz.read(dst)
    assert not surf_dst.valid[:3, :3].any()
    assert surf_dst.valid[3:, 3:].all()
    assert np.allclose(surf_dst.xyz[surf_dst.valid, 2], 502.5, atol=1e-4)
    assert check_pr2686_scale_guard(dst)["pr2686_pass"] is True
    meta_dst = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
    assert abs(meta_dst["bbox"][0][2] - 502.5) < 1e-3
    assert np.allclose(tifffile.imread(dst / "nz.tif")[surf_dst.valid], 1.0, atol=1e-4)
    with pytest.raises(ValueError, match="in-place overwrite"):
        export_repaired_tifxyz(src, src, dz, {})


def test_cli_validation_and_check_only_lazy_imports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = _make_mesh(tmp_path / "mesh", step=20.0, scale=[0.05, 0.05])

    # Prove --check-only works without cv2, scipy, torch, tifffile, or safetensors
    blocked = {"cv2", "scipy", "torch", "tifffile", "safetensors"}
    for mod_name in list(sys.modules):
        if mod_name in {"vesuvius.fix_airgaps", "vesuvius.fix_airgaps.cli", "vesuvius.fix_airgaps.repair", "vesuvius.fix_airgaps.corridor_refine"}:
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    real_import = builtins.__import__

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".", 1)[0]
        if level == 0 and top in blocked:
            raise ImportError(f"blocked optional dependency: {name}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)
    import vesuvius.fix_airgaps.cli as fresh_cli

    assert fresh_cli.main([str(m), "--check-only"]) == 0
    monkeypatch.undo()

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

    z = np.arange(-8, 9, dtype=np.float32)[:, None, None]
    b_st = np.broadcast_to(np.exp(-0.5 * ((z - 2.5) / 1.4) ** 2), (17, 48, 48)).astype(np.float32).copy()
    dz_c, lo_c, hi_c = compute_non_valley_corridor(b_st, config=CorridorConfig(max_off=8, voxel_um=4.0))
    assert np.isfinite(dz_c).all() and abs(float(np.median(dz_c)) - 2.5) < 0.25
    assert (lo_c <= dz_c + 1e-5).all() and (dz_c <= hi_c + 1e-5).all()


def test_load_atlas_checkpoint_partial_and_full_backbone(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from torch import nn
    from vesuvius.fix_airgaps.repair import _load_atlas_checkpoint

    base_download_calls = {"count": 0}

    class _FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])

    class _FakeDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.band = nn.Linear(2, 2)

    class _FakeAtlasMiniH(nn.Module):
        def __init__(self, grad_checkpointing: bool = False) -> None:
            super().__init__()
            base_download_calls["count"] += 1
            self.backbone = _FakeBackbone()
            self.decoder = _FakeDecoder()

    fake_mod = SimpleNamespace(
        BACKBONE={},
        build_backbone=lambda cfg: _FakeBackbone(),
        Decoder=_FakeDecoder,
        AtlasMiniH=_FakeAtlasMiniH,
    )

    # 1. Partial Qualzz/atlas-mini-h checkpoint (decoder + last block only): must load with strict=False!
    ref = _FakeAtlasMiniH()
    base_download_calls["count"] = 0
    partial_sd = {
        k: v + 1.0
        for k, v in ref.state_dict().items()
        if k.startswith("decoder.") or k.startswith("backbone.blocks.1.")
    }
    p_partial = tmp_path / "atlas_partial.pt"
    torch.save(partial_sd, p_partial)
    model_p, is_plus_p, has_aff_p = _load_atlas_checkpoint(fake_mod, str(p_partial), torch.device("cpu"))
    assert not is_plus_p and not has_aff_p
    assert base_download_calls["count"] == 1
    assert torch.allclose(model_p.decoder.band.weight, partial_sd["decoder.band.weight"])

    # 2. Unexpected keys or missing non-backbone (decoder / head) keys must raise RuntimeError
    bad_sd = dict(partial_sd, **{"unexpected.weight": torch.zeros(2)})
    p_bad = tmp_path / "atlas_bad.pt"
    torch.save(bad_sd, p_bad)
    with pytest.raises(RuntimeError, match="Unexpected keys"):
        _load_atlas_checkpoint(fake_mod, str(p_bad), torch.device("cpu"))

    missing_dec_sd = {k: v for k, v in partial_sd.items() if k != "decoder.band.bias"}
    p_missing_dec = tmp_path / "atlas_missing_dec.pt"
    torch.save(missing_dec_sd, p_missing_dec)
    with pytest.raises(RuntimeError, match="Missing required non-backbone keys"):
        _load_atlas_checkpoint(fake_mod, str(p_missing_dec), torch.device("cpu"))

    # 3. Full-backbone plain AtlasMiniH checkpoint skips base download and loads strict=True
    base_download_calls["count"] = 0
    full_sd = {k: v + 2.0 for k, v in ref.state_dict().items()}
    p_full = tmp_path / "atlas_full.pt"
    torch.save(full_sd, p_full)
    model_f, is_plus_f, has_aff_f = _load_atlas_checkpoint(fake_mod, str(p_full), torch.device("cpu"))
    assert not is_plus_f and not has_aff_f
    assert base_download_calls["count"] == 0
    assert torch.allclose(model_f.backbone.blocks[0].weight, full_sd["backbone.blocks.0.weight"])

    # 4. Full-backbone and partial AtlasMiniHPlus checkpoints
    base_download_calls["count"] = 0
    from vesuvius.fix_airgaps.repair import _build_atlas_plus

    ref_plus = _build_atlas_plus(fake_mod, use_aff=True, use_off=False, load_base_weights=False)
    p_plus = tmp_path / "atlas_plus.pt"
    torch.save(ref_plus.state_dict(), p_plus)
    _, is_plus_ok, has_aff_ok = _load_atlas_checkpoint(fake_mod, str(p_plus), torch.device("cpu"))
    assert is_plus_ok and has_aff_ok
    assert base_download_calls["count"] == 0

    # Partial Plus missing base.decoder.* must raise RuntimeError (never silently keep random decoder!)
    partial_plus_missing = {
        k: v
        for k, v in ref_plus.state_dict().items()
        if k.startswith("aff_head.") or k.startswith("base.backbone.blocks.1.")
    }
    p_plus_missing = tmp_path / "atlas_plus_missing.pt"
    torch.save(partial_plus_missing, p_plus_missing)
    with pytest.raises(RuntimeError, match="Missing required non-backbone keys"):
        _load_atlas_checkpoint(fake_mod, str(p_plus_missing), torch.device("cpu"))


def test_verify_and_repair_tifxyz_end_to_end_cpu(tmp_path: Path) -> None:
    """End-to-end CPU integration test exercising vc_reader Zarr/tifxyz/grid/resident + --fix export."""
    pytest.importorskip("torch")

    # 1. Synthetic 128^3 Zarr volume with a single papyrus sheet at z = 64
    vol = np.full((128, 128, 128), 18, dtype=np.uint8)
    z_ax = np.arange(128, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((128, 128), dtype=np.float32)
    fiber = 1.0 + 0.25 * np.sin(2.0 * np.pi * yy / 6.0)
    sheet_ct = 18.0 + 185.0 * np.exp(-0.5 * ((z_ax - 64.0) / 1.4) ** 2) * fiber[None]
    vol = np.clip(np.rint(sheet_ct), 0, 255).astype(np.uint8)

    zarr_root = tmp_path / "scroll.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(64, 64, 64), dtype="u1")[:] = vol

    # 2. Drifted .tifxyz mesh sitting in dark air at z = 60 (4 vx off the z=64 sheet)
    rows, cols = 20, 20
    gy, gx = np.indices((rows, cols), dtype=np.float32)
    xyz = np.stack([20.0 + gx * 4.0, 20.0 + gy * 4.0, np.full_like(gx, 60.0)], axis=-1).astype(np.float32)
    mesh_dir = tmp_path / "drifted.tifxyz"
    tifxyz.write(mesh_dir, tifxyz.Surface(xyz, scale=(0.25, 0.25)))

    # 3. Lightweight pure-CPU stub atlas-mini-h/model.py
    atlas_dir = tmp_path / "stub_atlas"
    atlas_dir.mkdir()
    (atlas_dir / "model.py").write_text(
        "import torch\n"
        "from torch import nn\n"
        "class AtlasMiniH(nn.Module):\n"
        "    @classmethod\n"
        "    def from_pretrained(cls):\n"
        "        return cls()\n"
        "    def forward(self, ct):\n"
        "        # High band logit where CT intensity indicates papyrus (>100)\n"
        "        b_log = ((ct.float() - 100.0) / 15.0).unsqueeze(1)\n"
        "        nrm = torch.zeros((ct.shape[0], 3, *ct.shape[1:]), dtype=torch.float32, device=ct.device)\n"
        "        nrm[:, 2] = 1.0\n"
        "        return b_log, nrm\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_verified"
    rep = verify_and_repair_tifxyz(
        mesh_dir,
        str(zarr_root),
        out_dir=out_dir,
        atlas_dir=atlas_dir,
        max_off=8,
        voxel_um=9.362,
        device="cpu",
        fix=True,
    )

    assert rep["scale_guard"]["pr2686_pass"] is True
    assert rep["mean_sheet_prob_repaired"] > rep["mean_sheet_prob_raw"] + 0.35
    assert rep["repair_valley_crossing_pct"] == 0.0
    assert (out_dir / "same_sheet_verification.png").is_file()
    assert (out_dir / "same_sheet_report.json").is_file()
    rep_dir = out_dir / "repaired_tifxyz"
    assert (rep_dir / "meta.json").is_file()

    # Original mesh is untouched; repaired mesh snapped from z=60 to z~64
    src_back = tifxyz.read(mesh_dir)
    rep_back = tifxyz.read(rep_dir)
    assert np.allclose(src_back.xyz[..., 2], 60.0)
    med_z = float(np.median(rep_back.xyz[rep_back.valid, 2]))
    assert 63.0 <= med_z <= 65.0, f"Expected repaired z near 64.0, got {med_z:.2f}"

    # 4. Pyramid level 1 (2x downsampled Zarr): mesh in level-0 coords (z=60 -> lvl1 z=30, sheet at lvl1 z=32 -> level-0 z=64)
    vol_l1 = vol[::2, ::2, ::2]
    ZarrWriter.create(zarr_root / "1", shape=vol_l1.shape, chunks=(32, 32, 32), dtype="u1")[:] = vol_l1
    out_l1 = tmp_path / "out_verified_l1"
    rep_l1 = verify_and_repair_tifxyz(
        mesh_dir,
        str(zarr_root),
        out_dir=out_l1,
        atlas_dir=atlas_dir,
        zarr_level="1",
        max_off=6,
        voxel_um=9.362,
        device="cpu",
        fix=True,
    )
    assert rep_l1["scale_guard"]["pr2686_pass"] is True
    assert rep_l1["zarr_level"] == "1"
    rep_l1_back = tifxyz.read(out_l1 / "repaired_tifxyz")
    med_z_l1 = float(np.median(rep_l1_back.xyz[rep_l1_back.valid, 2]))
    assert 62.5 <= med_z_l1 <= 65.5, f"Expected level-1 repaired z near 64.0, got {med_z_l1:.2f}"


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


def test_benign_blister_endpoint_upsample_inward_normals_and_ct_resilience(tmp_path: Path) -> None:
    """Adversarial regression suite for fix_airgaps blind spots."""
    from vesuvius.fix_airgaps.repair import _to_uint8_ct

    # 1. Benign single-sheet blister
    D, H, W = 17, 128, 128
    z = np.arange(-8, 9, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((H, W), dtype=np.float32)
    z_sheet = 1.0 - 4.5 * np.exp(-0.5 * (((yy - 64.0) ** 2 + (xx - 64.0) ** 2) / (14.0**2)))
    b_blister = (0.90 * np.exp(-0.5 * ((z - z_sheet[None]) / 1.2) ** 2)).astype(np.float32)
    dz_b, _, _ = compute_non_valley_corridor(b_blister, max_off=8, voxel_um=9.362)
    assert float(dz_b[64, 64]) <= -2.5

    # 2. Endpoint-aligned native upsampling + NaN/Inf hole safety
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

    # 4. Signed int16 CT scaling & NaN-safe valley crossing
    s16 = np.array([-32768, 0, 32767], dtype=np.int16)
    u8 = _to_uint8_ct(s16)
    assert u8.dtype == np.uint8 and int(u8[0]) == 0 and 120 <= int(u8[1]) <= 135 and int(u8[2]) == 255
    b_nan = np.ones((17, 16, 16), dtype=np.float32)
    b_nan[10, :, :] = np.nan
    vc = compute_valley_crossing_pct(b_nan, np.full((16, 16), 4.0, dtype=np.float32), np.ones((16, 16), dtype=bool))
    assert vc == 100.0


def test_export_uv_step_narrow_pocket_crack_mask_and_pr2686_10pct(tmp_path: Path) -> None:
    """Verify endpoint-aligned export (uv_step & narrow pocket), 2-px crack isolation, and +-10% PR #2686 tolerance."""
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


def test_corridor_projected_smoothing_never_pulls_onband_offsheet() -> None:
    """Default slope diffusion must stay strictly inside [dz_lo, dz_hi] around sharp pockets."""
    D, H, W = 17, 64, 64
    max_off = 8
    z = np.arange(-max_off, max_off + 1, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((H, W), dtype=np.float32)
    pocket = (np.abs(yy - 32.0) <= 10.0) & (np.abs(xx - 32.0) <= 10.0)
    center = np.where(pocket, 4.0, 0.0).astype(np.float32)
    b_stack = np.exp(-0.5 * ((z - center[None]) / 1.1) ** 2).astype(np.float32)
    dz_a, dz_lo, dz_hi = compute_non_valley_corridor(b_stack, max_off=max_off, valley_thr=0.20, vx_per_px=1.0)
    vol_stack = np.clip(20.0 + 200.0 * b_stack, 0, 255).astype(np.uint8)
    dz_ref, _ = g3_hv_corridor_refine(vol_stack, dz_a, dz_lo, dz_hi, max_off=max_off, vx_per_px=1.0)
    sig_mask = b_stack.max(axis=0) >= 0.20
    dz_sm = smooth_dz_slope_limited(dz_ref, sig_mask, max_slope=0.10, vx_per_px=1.0, dz_lo=dz_lo, dz_hi=dz_hi)

    assert (dz_sm >= dz_lo - 1e-5).all() and (dz_sm <= dz_hi + 1e-5).all()
    # Zero initially on-band pixels may be pushed below the 0.20 band threshold by smoothing
    k_sm = np.clip(np.rint(dz_sm + max_off).astype(np.int32), 0, D - 1)
    y_idx, x_idx = np.indices((H, W))
    started_on = b_stack[max_off] >= 0.20
    assert int((started_on & (b_stack[k_sm, y_idx, x_idx] < 0.20)).sum()) == 0
    assert compute_valley_crossing_pct(b_stack, dz_sm, np.ones((H, W), dtype=bool), max_off=max_off) == 0.0


def _write_stub_atlas(atlas_dir: Path) -> Path:
    atlas_dir.mkdir(parents=True, exist_ok=True)
    (atlas_dir / "model.py").write_text(
        "import torch\n"
        "from torch import nn\n"
        "class AtlasMiniH(nn.Module):\n"
        "    @classmethod\n"
        "    def from_pretrained(cls):\n"
        "        return cls()\n"
        "    def forward(self, ct):\n"
        "        b_log = ((ct.float() - 100.0) / 15.0).unsqueeze(1)\n"
        "        nrm = torch.zeros((ct.shape[0], 3, *ct.shape[1:]), dtype=torch.float32, device=ct.device)\n"
        "        nrm[:, 2] = 1.0\n"
        "        return b_log, nrm\n",
        encoding="utf-8",
    )
    return atlas_dir


def test_audit_matches_exported_coarse_grid_no_subvertex_credit(tmp_path: Path) -> None:
    """Sub-vertex pocket between 20-vx stored vertices must not inflate audit lift when export is unchanged."""
    pytest.importorskip("torch")
    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas")

    # 128^3 volume with sheet at z=64 everywhere except a tiny 6-vx-radius blister at (x=50, y=50) -> z=68
    z_ax = np.arange(128, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((128, 128), dtype=np.float32)
    blister = np.hypot(yy - 50.0, xx - 50.0) <= 4.0
    z_sheet = np.where(blister, 69.0, 64.0).astype(np.float32)
    vol = np.clip(np.rint(18.0 + 190.0 * np.exp(-0.5 * ((z_ax - z_sheet[None]) / 1.3) ** 2)), 0, 255).astype(np.uint8)
    zarr_root = tmp_path / "subvx.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(64, 64, 64), dtype="u1")[:] = vol

    # Coarse 20-vx grid with vertices at x, y in {20, 40, 60, 80, 100}: (50, 50) lies strictly between vertices!
    gy, gx = np.indices((5, 5), dtype=np.float32)
    xyz = np.stack([20.0 + gx * 20.0, 20.0 + gy * 20.0, np.full_like(gx, 64.0)], axis=-1).astype(np.float32)
    mesh_dir = tmp_path / "coarse20.tifxyz"
    tifxyz.write(mesh_dir, tifxyz.Surface(xyz, scale=(0.05, 0.05)))

    out_dir = tmp_path / "out_subvx"
    rep = verify_and_repair_tifxyz(
        mesh_dir, str(zarr_root), out_dir=out_dir, atlas_dir=atlas_dir, max_off=8, device="cpu", fix=True
    )
    rep_back = tifxyz.read(out_dir / "repaired_tifxyz")
    # Since all stored vertices sit on-sheet at z=64, repaired mesh stays near z=64 and audit reports ~0 lift
    assert float(np.max(np.abs(rep_back.xyz[..., 2] - 64.0))) < 0.75
    assert abs(rep["band_prob_lift"]) < 0.03


def test_small_zarr_oob_zero_overlap_no_export_and_uv_step_scan_bounds(tmp_path: Path) -> None:
    """64^3 Zarr: planes at z=90 and z=200 must fail with 0% overlap, exit 2, no export; uv-step must not move OOB vertices."""
    pytest.importorskip("torch")
    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas")

    # 64^3 Zarr with papyrus sheet at z=34
    z_ax = np.arange(64, dtype=np.float32)[:, None, None]
    vol = np.clip(np.rint(18.0 + 190.0 * np.exp(-0.5 * ((z_ax - 34.0) / 1.4) ** 2)), 0, 255).astype(np.uint8)
    vol = np.broadcast_to(vol, (64, 64, 64)).copy()
    zarr_root = tmp_path / "small64.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(32, 32, 32), dtype="u1")[:] = vol

    # 1. Plane at z=90 (inside padded 128^3 tile, OUTSIDE 64^3 scan!) & z=200: must FAIL_NO_VOLUME_OVERLAP, no export, exit 2
    for z_oob in (90.0, 200.0):
        gy, gx = np.indices((8, 8), dtype=np.float32)
        xyz = np.stack([10.0 + gx * 4.0, 10.0 + gy * 4.0, np.full_like(gx, z_oob)], axis=-1).astype(np.float32)
        mdir = tmp_path / f"oob_{int(z_oob)}.tifxyz"
        tifxyz.write(mdir, tifxyz.Surface(xyz, scale=(0.25, 0.25)))
        odir = tmp_path / f"out_oob_{int(z_oob)}"
        rc = cli_main(
            [str(mdir), "--zarr", str(zarr_root), "--atlas-dir", str(atlas_dir), "--out-dir", str(odir), "--device", "cpu", "--fix"]
        )
        assert rc == 2
        rep = json.loads((odir / "same_sheet_report.json").read_text(encoding="utf-8"))
        assert rep["verdict"] == "FAIL_NO_VOLUME_OVERLAP"
        assert rep["valid_vertex_pct"] == 0.0
        assert not (odir / "repaired_tifxyz").exists()

    # 2. Mixed mesh with --uv-step 2 where an omitted odd vertex sits outside scan at z=90 and scan vertices sit at z=30
    gy, gx = np.indices((10, 10), dtype=np.float32)
    z_mix = np.full_like(gx, 30.0)
    z_mix[1, 1] = 90.0  # omitted by [::2, ::2] and outside 64^3 scan
    xyz_mix = np.stack([12.0 + gx * 4.0, 12.0 + gy * 4.0, z_mix], axis=-1).astype(np.float32)
    mix_dir = tmp_path / "mix_uv2.tifxyz"
    tifxyz.write(mix_dir, tifxyz.Surface(xyz_mix, scale=(0.25, 0.25)))
    out_mix = tmp_path / "out_mix"
    verify_and_repair_tifxyz(
        mix_dir, str(zarr_root), out_dir=out_mix, atlas_dir=atlas_dir, uv_step=2, max_off=8, device="cpu", fix=True
    )
    rep_mix = tifxyz.read(out_mix / "repaired_tifxyz")
    # Omitted OOB vertex must NOT move from z=90.0; all in-scan vertices stay within [0, 63]
    # and the full [0..9]x[0..9] surface (including trailing row/col 9) is audited and snaps to z=34
    assert float(rep_mix.xyz[1, 1, 2]) == pytest.approx(90.0, abs=1e-4)
    in_scan_mask = np.ones((10, 10), dtype=bool)
    in_scan_mask[1, 1] = False
    z_in = rep_mix.xyz[in_scan_mask, 2]
    assert float(z_in.min()) >= 0.0 and float(z_in.max()) <= 63.0
    assert float(np.median(rep_mix.xyz[5:10, 5:10, 2])) >= 33.0


def test_exported_reopened_surface_stays_inside_scan_bounds(tmp_path: Path) -> None:
    """Near top boundary of a 64^3 scan, reopened bicubic surface must stay inside [0, 63] with 0% valley crossing."""
    pytest.importorskip("torch")
    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas")

    z_ax = np.arange(64, dtype=np.float32)[:, None, None]
    vol = np.clip(np.rint(18.0 + 190.0 * np.exp(-0.5 * ((z_ax - 62.0) / 1.5) ** 2)), 0, 255).astype(np.uint8)
    vol = np.broadcast_to(vol, (64, 64, 64)).copy()
    zarr_root = tmp_path / "edge64.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(32, 32, 32), dtype="u1")[:] = vol

    gy, gx = np.indices((12, 12), dtype=np.float32)
    xyz = np.stack([8.0 + gx * 4.0, 8.0 + gy * 4.0, np.full_like(gx, 59.0)], axis=-1).astype(np.float32)
    mdir = tmp_path / "edge.tifxyz"
    tifxyz.write(mdir, tifxyz.Surface(xyz, scale=(0.25, 0.25)))
    odir = tmp_path / "out_edge"
    rep = verify_and_repair_tifxyz(
        mdir, str(zarr_root), out_dir=odir, atlas_dir=atlas_dir, max_off=8, device="cpu", fix=True
    )
    assert rep["repair_valley_crossing_pct"] == 0.0
    reopened = tifxyz.read(odir / "repaired_tifxyz")
    rows_q, cols_q = np.meshgrid(
        np.linspace(0.0, 11.0, 45, dtype=np.float32),
        np.linspace(0.0, 11.0, 45, dtype=np.float32),
        indexing="ij",
    )
    pts, ok_p = reopened.points_at(rows_q, cols_q)
    assert ok_p.any()
    assert float(pts[ok_p, 2].min()) >= 0.0 and float(pts[ok_p, 2].max()) <= 63.001


def test_curved_aligned_bicubic_surface_is_not_degraded(tmp_path: Path) -> None:
    """An already-aligned curved bicubic surface must stay aligned (zero linear-vs-bicubic drift)."""
    pytest.importorskip("torch")
    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas")

    # 128^3 Zarr with a smooth curved sheet z_true(y, x) = 52 + 0.008*(x-64)^2 + 0.005*(y-64)^2
    # carrying recto papyrus fiber contrast centered directly at z_true
    z_ax = np.arange(128, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((128, 128), dtype=np.float32)
    z_true = 52.0 + 0.008 * (xx - 64.0) ** 2 + 0.005 * (yy - 64.0) ** 2
    fibers = 1.0 + 0.22 * np.sin(2.0 * np.pi * xx / 4.0)
    vol = np.clip(
        np.rint(18.0 + 180.0 * fibers[None] * np.exp(-0.5 * ((z_ax - z_true[None]) / 1.4) ** 2)),
        0,
        255,
    ).astype(np.uint8)
    zarr_root = tmp_path / "curved.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(64, 64, 64), dtype="u1")[:] = vol

    # Coarse 12-vx grid lying exactly on z_true
    gy, gx = np.indices((8, 8), dtype=np.float32)
    xg = 22.0 + gx * 12.0
    yg = 22.0 + gy * 12.0
    zg = 52.0 + 0.008 * (xg - 64.0) ** 2 + 0.005 * (yg - 64.0) ** 2
    xyz = np.stack([xg, yg, zg], axis=-1).astype(np.float32)
    mdir = tmp_path / "curved_aligned.tifxyz"
    tifxyz.write(mdir, tifxyz.Surface(xyz, scale=(1.0 / 12.0, 1.0 / 12.0)))

    odir = tmp_path / "out_curved"
    rep = verify_and_repair_tifxyz(
        mdir, str(zarr_root), out_dir=odir, atlas_dir=atlas_dir, max_off=8, device="cpu", fix=True
    )
    assert rep["repair_valley_crossing_pct"] == 0.0
    reopened = tifxyz.read(odir / "repaired_tifxyz")
    rows_q, cols_q = np.meshgrid(
        np.linspace(0.0, 7.0, 85, dtype=np.float32),
        np.linspace(0.0, 7.0, 85, dtype=np.float32),
        indexing="ij",
    )
    pts, ok_p = reopened.points_at(rows_q, cols_q, interpolation="bicubic")
    z_expected = 52.0 + 0.008 * (pts[..., 0] - 64.0) ** 2 + 0.005 * (pts[..., 1] - 64.0) ** 2
    mae_z = float(np.mean(np.abs(pts[ok_p, 2] - z_expected[ok_p])))
    assert mae_z < 0.20, f"Curved aligned bicubic surface degraded: mean |dz|={mae_z:.3f} vx"


def test_uv_step_audits_and_protects_trailing_bicubic_patch(tmp_path: Path) -> None:
    """With --uv-step 2 on an 8-col mesh, trailing bicubic patch [6, 7] (e.g. col 6.5) must stay audited and on-sheet."""
    pytest.importorskip("torch")
    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas")

    # 64^3 Zarr: sheet at z=38 for x <= 39 (cols 0..6), z=32 at x > 39 (col 6.5 at x=40 and col 7 at x=42)
    z_ax = np.arange(64, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((64, 64), dtype=np.float32)
    z_sh = np.where(xx <= 39.0, 38.0, 32.0).astype(np.float32)
    vol = np.clip(np.rint(18.0 + 195.0 * np.exp(-0.5 * ((z_ax - z_sh[None]) / 1.3) ** 2)), 0, 255).astype(np.uint8)
    zarr_root = tmp_path / "trail64.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(32, 32, 32), dtype="u1")[:] = vol

    gy, gx = np.indices((8, 8), dtype=np.float32)
    xyz = np.stack([14.0 + gx * 4.0, 14.0 + gy * 4.0, np.full_like(gx, 32.0)], axis=-1).astype(np.float32)
    mdir = tmp_path / "trail8.tifxyz"
    tifxyz.write(mdir, tifxyz.Surface(xyz, scale=(0.25, 0.25)))

    odir = tmp_path / "out_trail"
    rep = verify_and_repair_tifxyz(
        mdir, str(zarr_root), out_dir=odir, atlas_dir=atlas_dir, uv_step=2, max_off=8, device="cpu", fix=True
    )
    assert rep["repair_valley_crossing_pct"] == 0.0
    reopened = tifxyz.read(odir / "repaired_tifxyz")
    # Reopened bicubic sample at col 6.5 (aligned at z=32) and col 7 must stay on the z=32 sheet (never jump into air!)
    pts_trail, ok_trail = reopened.points_at(
        np.full((6, 2), 3.0, dtype=np.float32),
        np.broadcast_to(np.array([[6.5, 7.0]], dtype=np.float32), (6, 2)).copy(),
        interpolation="bicubic",
    )
    assert ok_trail.all()
    assert float(pts_trail[:, 0, 2].max()) < 33.5, f"col 6.5 moved off z=32 sheet: {pts_trail[:, 0, 2]}"
    assert float(pts_trail[:, 1, 2].max()) < 33.5, f"col 7.0 moved off z=32 sheet: {pts_trail[:, 1, 2]}"
    # Meanwhile drifted left cols 0..4 snap cleanly to z=38
    assert float(np.median(reopened.xyz[:, :5, 2])) >= 36.5

    # Exact dense 8x/cell check when native == stored (--uv-step 4 -> native [8, 8]):
    # ZERO initially on-sheet sub-cell points (including 0.375..0.75) may drop below valley_thr!
    odir4 = tmp_path / "out_trail_uv4"
    rep4 = verify_and_repair_tifxyz(
        mdir, str(zarr_root), out_dir=odir4, atlas_dir=atlas_dir, uv_step=4, max_off=8, device="cpu", fix=True
    )
    assert rep4["native_shape"] == [8, 8]
    orig_s = tifxyz.read(mdir)
    reopened4 = tifxyz.read(odir4 / "repaired_tifxyz")
    r8, c8 = np.meshgrid(
        np.linspace(0.0, 7.0, 57, dtype=np.float32),
        np.linspace(0.0, 7.0, 57, dtype=np.float32),
        indexing="ij",
    )
    p_in8, ok_in8 = orig_s.points_at(r8, c8, interpolation="bicubic")
    p_out8, ok_out8 = reopened4.points_at(r8, c8, interpolation="bicubic")
    both8 = np.asarray(ok_in8, dtype=bool) & np.asarray(ok_out8, dtype=bool)
    from vc_reader import resident as _res

    b_vol = 1.0 / (1.0 + np.exp(-((vol.astype(np.float32) - 100.0) / 15.0)))
    b_in8 = _res.sample_array(
        b_vol.astype(np.float32),
        np.ascontiguousarray(np.stack([p_in8[..., 2], p_in8[..., 1], p_in8[..., 0]], axis=-1), dtype=np.float32),
        order=1,
        boundary="border",
    )
    b_out8 = _res.sample_array(
        b_vol.astype(np.float32),
        np.ascontiguousarray(np.stack([p_out8[..., 2], p_out8[..., 1], p_out8[..., 0]], axis=-1), dtype=np.float32),
        order=1,
        boundary="border",
    )
    dropped8 = int((both8 & (b_in8 >= 0.20) & (b_out8 < 0.20)).sum())
    assert dropped8 == 0, f"Sub-cell points dropped off-sheet on uv_step=4 (native==stored): {dropped8}"
    assert rep4["mean_sheet_prob_repaired"] == pytest.approx(float(b_out8[both8].mean()), abs=0.02)


def test_export_preserves_hidden_mask_xyz_and_active_bbox(tmp_path: Path) -> None:
    """Export must keep XYZ hidden by mask.tif recoverable while excluding it from active valid mask and meta bbox."""
    gy, gx = np.indices((6, 6), dtype=np.float32)
    x = 40.0 + gx * 8.0
    y = 40.0 + gy * 8.0
    z = np.full_like(gx, 50.0)
    # Vertex (0, 0) has valid hidden geometry at (20, 20, 32) excluded by mask.tif
    x[0, 0], y[0, 0], z[0, 0] = 20.0, 20.0, 32.0
    src = tmp_path / "hidden_src"
    src.mkdir()
    tifffile.imwrite(src / "x.tif", x)
    tifffile.imwrite(src / "y.tif", y)
    tifffile.imwrite(src / "z.tif", z)
    mask = np.full((6, 6), 255, dtype=np.uint8)
    mask[0, 0] = 0
    tifffile.imwrite(src / "mask.tif", mask)
    (src / "meta.json").write_text('{"scale": [0.125, 0.125]}', encoding="utf-8")

    dst = tmp_path / "hidden_dst"
    export_repaired_tifxyz(src, dst, np.full((6, 6), 2.0, dtype=np.float32), {"verdict": "OK"})

    surf_masked = tifxyz.read(dst, mask=True)
    surf_unmasked = tifxyz.read(dst, mask=False)
    assert not surf_masked.valid[0, 0]
    assert surf_masked.valid[1:, 1:].all()
    # Hidden vertex XYZ is preserved intact for VC3D recovery
    assert np.allclose(surf_unmasked.xyz[0, 0], [20.0, 20.0, 32.0], atol=1e-4)
    # Active vertices moved to z=52.0 and meta.json bbox excludes hidden (20, 20, 32)
    assert np.allclose(surf_masked.xyz[1:, 1:, 2], 52.0, atol=1e-4)
    meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
    assert meta["bbox"][0][0] >= 39.9 and meta["bbox"][0][2] >= 51.9
    # Export assigns a fresh UUID (distinct from source) and clears stale area
    assert meta.get("uuid") and meta["uuid"] != tifxyz.read(src, mask=False).uuid


def test_disk_tile_cache_matches_ram_and_publish_refuses_existing_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Disk-spilled tile cache matches RAM scoring, and publishing refuses any existing destination untouched."""
    pytest.importorskip("torch")
    from vesuvius.fix_airgaps.cli import main as cli_main

    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas")

    # 1. Multi-tile 64x160x160 Zarr verifying RAM vs disk-spilled _TileProbCache parity
    z_ax = np.arange(64, dtype=np.float32)[:, None, None]
    vol = np.clip(np.rint(18.0 + 195.0 * np.exp(-0.5 * ((z_ax - 35.0) / 1.4) ** 2)), 0, 255).astype(np.uint8)
    vol = np.broadcast_to(vol, (64, 160, 160)).copy()
    zarr_root = tmp_path / "multi.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(32, 64, 64), dtype="u1")[:] = vol

    gy, gx = np.indices((12, 12), dtype=np.float32)
    xyz = np.stack([14.0 + gx * 12.0, 14.0 + gy * 12.0, np.full_like(gx, 31.0)], axis=-1).astype(np.float32)
    mdir = tmp_path / "multi.tifxyz"
    tifxyz.write(mdir, tifxyz.Surface(xyz, scale=(1.0 / 12.0, 1.0 / 12.0)))

    out_ram = tmp_path / "out_ram"
    rep_ram = verify_and_repair_tifxyz(
        mdir, str(zarr_root), out_dir=out_ram, atlas_dir=atlas_dir, max_off=8, device="cpu", fix=True,
        tile_cache_ram_limit=64,
    )
    rep_disk = verify_and_repair_tifxyz(
        mdir, str(zarr_root), out_dir=tmp_path / "out_disk", atlas_dir=atlas_dir, max_off=8, device="cpu", fix=True,
        tile_cache_ram_limit=0,
    )
    assert rep_disk["sparse_tiles"] >= 4
    assert rep_disk["mean_sheet_prob_raw"] == pytest.approx(rep_ram["mean_sheet_prob_raw"], abs=2e-3)
    assert rep_disk["mean_sheet_prob_repaired"] == pytest.approx(rep_ram["mean_sheet_prob_repaired"], abs=2e-3)
    assert rep_disk["mean_sheet_prob_repaired"] > 0.90

    # 2. Refusing any existing destination: direct export, rerun verify_and_repair_tifxyz, and CLI (exit code 2)
    # must leave every file in out_ram (repaired_tifxyz, PNG, JSON) byte-for-byte untouched with zero staging leftovers.
    dst = out_ram / "repaired_tifxyz"
    prev_xyz = tifxyz.read(dst).xyz.copy()
    snap_before = {
        str(p.relative_to(out_ram)): p.read_bytes()
        for p in sorted(out_ram.rglob("*"))
        if p.is_file()
    }
    with pytest.raises(FileExistsError, match="existing export destination"):
        export_repaired_tifxyz(mdir, dst, np.full((12, 12), 5.0, dtype=np.float32), {"verdict": "NEW"})
    with pytest.raises(FileExistsError, match="existing export destination"):
        verify_and_repair_tifxyz(
            mdir, str(zarr_root), out_dir=out_ram, atlas_dir=atlas_dir, max_off=4, device="cpu", fix=True
        )
    # Verify-only into an out-dir that already holds a completed export is also refused untouched
    with pytest.raises(FileExistsError, match="existing export destination"):
        verify_and_repair_tifxyz(
            mdir, str(zarr_root), out_dir=out_ram, atlas_dir=atlas_dir, max_off=1, device="cpu", fix=False
        )
    rc = cli_main(
        [str(mdir), "--zarr", str(zarr_root), "--atlas-dir", str(atlas_dir), "--out-dir", str(out_ram), "--fix", "--device", "cpu"]
    )
    err_out = capsys.readouterr().err
    assert rc == 2
    assert "existing export destination" in err_out

    snap_after = {
        str(p.relative_to(out_ram)): p.read_bytes()
        for p in sorted(out_ram.rglob("*"))
        if p.is_file()
    }
    assert snap_after == snap_before
    assert not list(out_ram.glob(f".{dst.name}_stage_*"))
    assert np.allclose(tifxyz.read(dst).xyz, prev_xyz, atol=1e-5)

    # Empty directory, regular file, and symlink targets are also refused untouched
    dst_empty = tmp_path / "empty_dir"
    dst_empty.mkdir()
    with pytest.raises(FileExistsError):
        export_repaired_tifxyz(mdir, dst_empty, np.full((12, 12), 1.0, dtype=np.float32), {"verdict": "OK"})
    assert list(dst_empty.iterdir()) == []

    dst_file = tmp_path / "not_a_dir"
    dst_file.write_bytes(b"keep-me")
    with pytest.raises(FileExistsError):
        export_repaired_tifxyz(mdir, dst_file, np.full((12, 12), 1.0, dtype=np.float32), {"verdict": "OK"})
    assert dst_file.read_bytes() == b"keep-me"

    dst_link = tmp_path / "dangling_link"
    try:
        dst_link.symlink_to(tmp_path / "nonexistent_target")
    except OSError:
        dst_link = None
    if dst_link is not None:
        with pytest.raises(FileExistsError):
            export_repaired_tifxyz(mdir, dst_link, np.full((12, 12), 1.0, dtype=np.float32), {"verdict": "OK"})
        assert dst_link.is_symlink()

    # Fresh non-existing destination succeeds cleanly with zero staging leftovers
    dst_fresh = out_ram / "repaired_fresh"
    export_repaired_tifxyz(mdir, dst_fresh, np.full((12, 12), 5.0, dtype=np.float32), {"verdict": "FRESH"})
    assert float(np.median(tifxyz.read(dst_fresh).xyz[..., 2])) == pytest.approx(36.0, abs=0.1)
    assert not list(out_ram.glob(f".{dst_fresh.name}_stage_*"))


def test_origin_zero_parity_normalized_hole_blur_ome_level1_and_scale_mismatch_no_export(tmp_path: Path) -> None:
    """Verify (0,0,0) mask parity, hole-safe corridor blur, OME level-1 offset placement, and no export on scale fail."""
    pytest.importorskip("torch")
    from vc_reader.reader import write_pyramid

    # 1. Normalized hole blur: weak on-sheet rim (b=0.28) next to ~valid hole must NOT flip off-sheet & jump wraps
    max_off = 8
    D, H, W = 2 * max_off + 1, 32, 32
    z_i = np.arange(-max_off, max_off + 1, dtype=np.float32)[:, None, None]
    b_stack = np.zeros((D, H, W), dtype=np.float32)
    valid = np.ones((H, W), dtype=bool)
    valid[:, :16] = False
    b_valid = 0.28 * np.exp(-0.5 * (z_i / 1.1) ** 2) + 0.90 * np.exp(-0.5 * ((z_i - 5.0) / 1.1) ** 2)
    b_stack[:, valid] = np.broadcast_to(b_valid, (D, H, W))[:, valid]
    dz_a, dz_lo, dz_hi = compute_non_valley_corridor(
        b_stack, max_off=max_off, valley_thr=0.20, vx_per_px=1.0, valid=valid
    )
    assert float(np.abs(dz_a[16, 16])) < 1.0
    assert float(dz_hi[16, 16]) < 2.5

    # 2. OME-Zarr level-1 placement ((scale=2, offset=0.5)) + (0,0,0) unpopulated cell parity
    # Sheet sits at exact level-1 voxel center z=60.5 (= 30*2 + 0.5) so a 0.5-vx offset error fails abs=0.25!
    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas")
    z_ax = np.arange(128, dtype=np.float32)[:, None, None]
    vol = np.clip(np.rint(18.0 + 195.0 * np.exp(-0.5 * ((z_ax - 60.5) / 1.8) ** 2)), 0, 255).astype(np.uint8)
    vol = np.broadcast_to(vol, (128, 128, 128)).copy()
    zarr_root = tmp_path / "ome.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(64, 64, 64), dtype="u1")[:] = vol
    write_pyramid(zarr_root, levels=2)

    gy, gx = np.indices((8, 8), dtype=np.float32)
    x = 20.0 + gx * 8.0
    y = 20.0 + gy * 8.0
    z = np.full_like(gx, 56.5)
    x[0, 0], y[0, 0], z[0, 0] = 0.0, 0.0, 0.0
    mdir = tmp_path / "origin0.tifxyz"
    mdir.mkdir()
    tifffile.imwrite(mdir / "x.tif", x)
    tifffile.imwrite(mdir / "y.tif", y)
    tifffile.imwrite(mdir / "z.tif", z)
    (mdir / "meta.json").write_text('{"scale": [0.125, 0.125]}', encoding="utf-8")

    odir = tmp_path / "out_ome1"
    rep = verify_and_repair_tifxyz(
        mdir, str(zarr_root), out_dir=odir, atlas_dir=atlas_dir, zarr_level="1", max_off=8, device="cpu", fix=True
    )
    assert rep["verdict"] != "FAIL_NO_VOLUME_OVERLAP"
    reopened = tifxyz.read(odir / "repaired_tifxyz")
    assert not reopened.valid[0, 0]
    assert float(np.median(reopened.xyz[2:, 2:, 2])) == pytest.approx(60.5, abs=0.25)

    # 3. Scale mismatch with fix=True must NOT export repaired_tifxyz
    bad_scale = tmp_path / "bad_scale.tifxyz"
    tifxyz.write(
        bad_scale,
        tifxyz.Surface(np.stack([20.0 + gx * 8.0, 20.0 + gy * 8.0, np.full_like(gx, 54.0)], axis=-1), scale=(0.25, 0.25)),
    )
    odir_bad = tmp_path / "out_bad_scale"
    rep_bad = verify_and_repair_tifxyz(
        bad_scale, str(zarr_root), out_dir=odir_bad, atlas_dir=atlas_dir, max_off=8, device="cpu", fix=True
    )
    assert rep_bad["verdict"] == "FAIL_PR2686_SCALE_MISMATCH"
    assert not (odir_bad / "repaired_tifxyz").exists()


def test_coarse_integer_grid_catches_interior_bicubic_overshoot_and_rejects_anisotropic_zarr(tmp_path: Path) -> None:
    """When uv_step makes H==H_orig, midpoint check still prevents bicubic OOB overshoot; anisotropic Zarr raises ValueError."""
    pytest.importorskip("torch")

    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas")

    # 1. 64^3 Zarr with a sharp step at x=28 (sheet at z=62.8 left, z=55.0 right); uv_step=4 on 4-vx grid gives H==H_orig
    z_ax = np.arange(64, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((64, 64), dtype=np.float32)
    z_sh = np.where(xx <= 28.0, 62.8, 55.0).astype(np.float32)
    vol = np.clip(np.rint(18.0 + 195.0 * np.exp(-0.5 * ((z_ax - z_sh[None]) / 1.4) ** 2)), 0, 255).astype(np.uint8)
    zarr_root = tmp_path / "step64.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(32, 32, 32), dtype="u1")[:] = vol

    gy, gx = np.indices((8, 8), dtype=np.float32)
    z0 = np.where(gx <= 3, 58.0, 55.0).astype(np.float32)
    xyz = np.stack([16.0 + gx * 4.0, 16.0 + gy * 4.0, z0], axis=-1).astype(np.float32)
    mdir = tmp_path / "step4.tifxyz"
    tifxyz.write(mdir, tifxyz.Surface(xyz, scale=(0.25, 0.25)))

    odir = tmp_path / "out_step4"
    rep = verify_and_repair_tifxyz(
        mdir, str(zarr_root), out_dir=odir, atlas_dir=atlas_dir, uv_step=4, max_off=8, max_slope=0.0, device="cpu", fix=True
    )
    assert rep["native_shape"] == [8, 8]
    reopened = tifxyz.read(odir / "repaired_tifxyz")
    rows_f, cols_f = np.meshgrid(
        np.linspace(0.0, 7.0, 57, dtype=np.float32),
        np.linspace(0.0, 7.0, 57, dtype=np.float32),
        indexing="ij",
    )
    pts, ok_p = reopened.points_at(rows_f, cols_f, interpolation="bicubic")
    assert ok_p.all()
    assert float(pts[ok_p, 2].max()) <= 63.01, f"Interior bicubic overshoot escaped uv_step=4: {pts[ok_p, 2].max()}"

    # 2. Anisotropic OME-Zarr level-1 scale_zyx=(1, 2, 2) relative to level-0 (1, 1, 1) must raise ValueError
    aniso_root = tmp_path / "aniso.zarr"
    create_group(
        aniso_root,
        attrs={
            "multiscales": [
                {
                    "version": "0.4",
                    "axes": [{"name": "z", "type": "space"}, {"name": "y", "type": "space"}, {"name": "x", "type": "space"}],
                    "datasets": [
                        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]},
                        {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 2.0, 2.0]}]},
                    ],
                }
            ]
        },
    )
    ZarrWriter.create(aniso_root / "0", shape=(32, 32, 32), chunks=(32, 32, 32), dtype="u1")[:] = 0
    ZarrWriter.create(aniso_root / "1", shape=(32, 16, 16), chunks=(32, 16, 16), dtype="u1")[:] = 0
    with pytest.raises(ValueError, match="isotropic"):
        verify_and_repair_tifxyz(
            mdir, str(aniso_root), out_dir=tmp_path / "out_aniso", atlas_dir=atlas_dir, zarr_level="1", max_off=8, device="cpu", fix=False
        )


def test_scan_edge_subcell_patch_and_sigkill_atomic_publish(tmp_path: Path) -> None:
    """In-scan sub-cell points near a scan edge stay on-sheet under uv_step 2/4, and SIGKILL around os.rename never leaves a partial export."""
    pytest.importorskip("torch")
    import os
    import signal
    import subprocess
    import sys
    from vc_reader import resident as _res

    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas")

    # 1. Exact 40-voxel-wide scan-edge fixture: col 6 at x=38 (sheet z=38), col 6.25 at x=39 (sheet z=32),
    # col 7 at x=42 (outside 40-vx scan!). Under uv_step=2 and uv_step=4, col 6.25 must stay on-sheet!
    z_ax = np.arange(64, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((64, 40), dtype=np.float32)
    z_sh = np.where(xx <= 38.0, 38.0, 32.0).astype(np.float32)
    vol = np.clip(np.rint(18.0 + 195.0 * np.exp(-0.5 * ((z_ax - z_sh[None]) / 1.3) ** 2)), 0, 255).astype(np.uint8)
    zarr_root = tmp_path / "edge40.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(32, 32, 40), dtype="u1")[:] = vol

    gy, gx = np.indices((8, 8), dtype=np.float32)
    xyz = np.stack([14.0 + gx * 4.0, 14.0 + gy * 4.0, np.full_like(gx, 32.0)], axis=-1).astype(np.float32)
    mdir = tmp_path / "edge40.tifxyz"
    tifxyz.write(mdir, tifxyz.Surface(xyz, scale=(0.25, 0.25)))
    orig_s = tifxyz.read(mdir)
    b_vol = (1.0 / (1.0 + np.exp(-((vol.astype(np.float32) - 100.0) / 15.0)))).astype(np.float32)
    r8, c8 = np.meshgrid(
        np.linspace(0.0, 7.0, 57, dtype=np.float32),
        np.linspace(0.0, 7.0, 57, dtype=np.float32),
        indexing="ij",
    )
    p_in8, ok_in8 = orig_s.points_at(r8, c8, interpolation="bicubic")
    in_scan8 = (
        np.asarray(ok_in8, dtype=bool)
        & (p_in8[..., 0] >= 0.0) & (p_in8[..., 0] <= 39.0)
        & (p_in8[..., 1] >= 0.0) & (p_in8[..., 1] <= 63.0)
        & (p_in8[..., 2] >= 0.0) & (p_in8[..., 2] <= 63.0)
    )
    b_in8 = _res.sample_array(
        b_vol,
        np.ascontiguousarray(np.stack([p_in8[..., 2], p_in8[..., 1], p_in8[..., 0]], axis=-1), dtype=np.float32),
        order=1,
        boundary="border",
    )

    for step in (2, 4):
        odir = tmp_path / f"out_edge_uv{step}"
        verify_and_repair_tifxyz(
            mdir, str(zarr_root), out_dir=odir, atlas_dir=atlas_dir, uv_step=step, max_off=8, device="cpu", fix=True
        )
        reopened = tifxyz.read(odir / "repaired_tifxyz")
        p_out8, ok_out8 = reopened.points_at(r8, c8, interpolation="bicubic")
        both8 = in_scan8 & np.asarray(ok_out8, dtype=bool)
        b_out8 = _res.sample_array(
            b_vol,
            np.ascontiguousarray(np.stack([p_out8[..., 2], p_out8[..., 1], p_out8[..., 0]], axis=-1), dtype=np.float32),
            order=1,
            boundary="border",
        )
        dropped = int((both8 & (b_in8 >= 0.20) & (b_out8 < 0.20)).sum())
        assert dropped == 0, f"Scan-edge sub-cell points dropped off-sheet under uv_step={step}: {dropped}"
        # Specifically verify col 6.25 (x=39) stayed on the z=32 sheet
        pts_625, _ = reopened.points_at(
            np.full((4, 1), 3.0, dtype=np.float32),
            np.full((4, 1), 6.25, dtype=np.float32),
            interpolation="bicubic",
        )
        assert float(pts_625[..., 2].max()) < 33.5

    # 2. Real child-process SIGKILL immediately before and after os.rename:
    # destination either does not exist yet (before) or reopens as one complete export (after), never partial.
    if hasattr(signal, "SIGKILL"):
        for phase in ("before", "after"):
            dst_kill = tmp_path / f"sigkill_dst_{phase}"
            script = (
                "import os, signal, numpy as np\n"
                "from pathlib import Path\n"
                "from vesuvius.fix_airgaps import repair as R\n"
                "real_ren = R.os.rename\n"
                "def _wrapped(a, b):\n"
                "    if os.environ['KILL_PHASE'] == 'before':\n"
                "        os.kill(os.getpid(), signal.SIGKILL)\n"
                "    real_ren(a, b)\n"
                "    os.kill(os.getpid(), signal.SIGKILL)\n"
                "R.os.rename = _wrapped\n"
                "R.export_repaired_tifxyz(Path(os.environ['TEST_SRC']), Path(os.environ['TEST_DST']), "
                "np.full((8, 8), 5.0, dtype=np.float32), {'verdict': 'NEW'})\n"
            )
            env = dict(os.environ, TEST_SRC=str(mdir), TEST_DST=str(dst_kill), KILL_PHASE=phase)
            proc = subprocess.run([sys.executable, "-c", script], env=env, check=False)
            assert proc.returncode == -signal.SIGKILL
            if phase == "before":
                assert not dst_kill.exists()
            else:
                reopened_kill = tifxyz.read(dst_kill)
                assert np.allclose(reopened_kill.xyz[..., 2], 37.0, atol=1e-4)
                assert json.loads((dst_kill / "meta.json").read_text(encoding="utf-8"))["fix_airgaps"]["verdict"] == "NEW"


def test_interrupted_fix_after_verify_keeps_matching_outputs_and_allows_retry(tmp_path: Path) -> None:
    """Killing --fix right after mesh rename leaves matching PNG/JSON; killing before rename lets retry finish."""
    pytest.importorskip("torch")
    import os
    import signal
    import subprocess
    import sys
    from vesuvius.fix_airgaps.cli import main as cli_main

    if not hasattr(signal, "SIGKILL"):
        pytest.skip("SIGKILL unavailable on this platform")

    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas")

    z_ax = np.arange(64, dtype=np.float32)[:, None, None]
    vol = np.clip(np.rint(18.0 + 195.0 * np.exp(-0.5 * ((z_ax - 38.0) / 1.3) ** 2)), 0, 255).astype(np.uint8)
    vol = np.broadcast_to(vol, (64, 64, 64)).copy()
    zarr_root = tmp_path / "drift6.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(32, 32, 32), dtype="u1")[:] = vol

    gy, gx = np.indices((8, 8), dtype=np.float32)
    xyz = np.stack([16.0 + gx * 4.0, 16.0 + gy * 4.0, np.full_like(gx, 32.0)], axis=-1).astype(np.float32)
    mdir = tmp_path / "drift6.tifxyz"
    tifxyz.write(mdir, tifxyz.Surface(xyz, scale=(0.25, 0.25)))

    child_script = (
        "import os, signal\n"
        "from pathlib import Path\n"
        "from vesuvius.fix_airgaps import repair as R\n"
        "real_ren = R.os.rename\n"
        "target_dst = Path(os.environ['TEST_DST'])\n"
        "def _wrapped(a, b):\n"
        "    if Path(b) == target_dst:\n"
        "        if os.environ['KILL_PHASE'] == 'before':\n"
        "            os.kill(os.getpid(), signal.SIGKILL)\n"
        "        real_ren(a, b)\n"
        "        os.kill(os.getpid(), signal.SIGKILL)\n"
        "    return real_ren(a, b)\n"
        "R.os.rename = _wrapped\n"
        "R.verify_and_repair_tifxyz(\n"
        "    Path(os.environ['TEST_SRC']), os.environ['TEST_ZARR'],\n"
        "    out_dir=Path(os.environ['TEST_OUT']), atlas_dir=Path(os.environ['TEST_ATLAS']),\n"
        "    max_off=8, device='cpu', fix=True,\n"
        ")\n"
    )

    # 1. Verify (--max-off 1, no --fix), then --fix (--max-off 8) killed right AFTER mesh rename:
    # PNG and JSON must already match the newly published mesh (not the earlier --max-off 1 verification).
    out_after = tmp_path / "out_after"
    rep_v1 = verify_and_repair_tifxyz(
        mdir, str(zarr_root), out_dir=out_after, atlas_dir=atlas_dir, max_off=1, device="cpu", fix=False
    )
    assert rep_v1["mean_sheet_prob_repaired"] < 0.15
    png_v1 = (out_after / "same_sheet_verification.png").read_bytes()

    dst_after = out_after / "repaired_tifxyz"
    env_after = dict(
        os.environ,
        TEST_SRC=str(mdir),
        TEST_ZARR=str(zarr_root),
        TEST_OUT=str(out_after),
        TEST_ATLAS=str(atlas_dir),
        TEST_DST=str(dst_after),
        KILL_PHASE="after",
    )
    proc_after = subprocess.run([sys.executable, "-c", child_script], env=env_after, check=False)
    assert proc_after.returncode == -signal.SIGKILL
    assert dst_after.is_dir()
    reopened_after = tifxyz.read(dst_after)
    assert float(np.median(reopened_after.xyz[..., 2])) == pytest.approx(38.0, abs=0.4)
    rep_after = json.loads((out_after / "same_sheet_report.json").read_text(encoding="utf-8"))
    mesh_meta = json.loads((dst_after / "meta.json").read_text(encoding="utf-8"))["fix_airgaps"]
    assert rep_after["mean_sheet_prob_repaired"] > 0.85
    assert rep_after["mean_sheet_prob_repaired"] == pytest.approx(mesh_meta["mean_sheet_prob_repaired"], abs=1e-6)
    assert rep_after["repaired_tifxyz"] == str(dst_after)
    assert (out_after / "same_sheet_verification.png").read_bytes() != png_v1

    # 2. Verify (--max-off 1), then --fix (--max-off 8) killed right BEFORE mesh rename (after PNG/JSON written):
    # repaired_tifxyz does not exist yet, so retrying via CLI finishes cleanly (exit 0) with matching outputs.
    out_before = tmp_path / "out_before"
    verify_and_repair_tifxyz(
        mdir, str(zarr_root), out_dir=out_before, atlas_dir=atlas_dir, max_off=1, device="cpu", fix=False
    )
    dst_before = out_before / "repaired_tifxyz"
    env_before = dict(env_after, TEST_OUT=str(out_before), TEST_DST=str(dst_before), KILL_PHASE="before")
    proc_before = subprocess.run([sys.executable, "-c", child_script], env=env_before, check=False)
    assert proc_before.returncode == -signal.SIGKILL
    assert not dst_before.exists()

    rc = cli_main(
        [
            str(mdir), "--zarr", str(zarr_root), "--atlas-dir", str(atlas_dir),
            "--out-dir", str(out_before), "--max-off", "8", "--fix", "--device", "cpu",
        ]
    )
    assert rc == 0
    assert dst_before.is_dir()
    assert not list(out_before.glob(".repaired_tifxyz_stage_*"))
    rep_retry = json.loads((out_before / "same_sheet_report.json").read_text(encoding="utf-8"))
    mesh_retry = json.loads((dst_before / "meta.json").read_text(encoding="utf-8"))["fix_airgaps"]
    assert rep_retry["mean_sheet_prob_repaired"] > 0.85
    assert rep_retry["mean_sheet_prob_repaired"] == pytest.approx(mesh_retry["mean_sheet_prob_repaired"], abs=1e-6)
    assert rep_retry["repaired_tifxyz"] == str(dst_before)

    # 3. Overlapping --fix runs targeting the same out_dir: pausing run 1 at its first diagnostic write must
    # cause run 2 to exit 2 cleanly via the kernel out_dir lock without clobbering run 1's outputs.
    import time

    out_overlap = tmp_path / "out_overlap"
    ready_file = tmp_path / "run1.ready"
    go_file = tmp_path / "run1.go"
    pause_script = (
        "import os, time\n"
        "from pathlib import Path\n"
        "from vesuvius.fix_airgaps import repair as R\n"
        "real_aw = R.atomic_write\n"
        "paused = {'done': False}\n"
        "def _pause_once(p, data):\n"
        "    if Path(p).name == 'same_sheet_verification.png' and not paused['done']:\n"
        "        paused['done'] = True\n"
        "        Path(os.environ['READY_FILE']).write_text('ready', encoding='utf-8')\n"
        "        deadline = time.time() + 15.0\n"
        "        while not Path(os.environ['GO_FILE']).exists() and time.time() < deadline:\n"
        "            time.sleep(0.02)\n"
        "    return real_aw(p, data)\n"
        "R.atomic_write = _pause_once\n"
        "R.verify_and_repair_tifxyz(\n"
        "    Path(os.environ['TEST_SRC']), os.environ['TEST_ZARR'],\n"
        "    out_dir=Path(os.environ['TEST_OUT']), atlas_dir=Path(os.environ['TEST_ATLAS']),\n"
        "    max_off=8, device='cpu', fix=True,\n"
        ")\n"
    )
    env_ov = dict(
        os.environ,
        TEST_SRC=str(mdir),
        TEST_ZARR=str(zarr_root),
        TEST_OUT=str(out_overlap),
        TEST_ATLAS=str(atlas_dir),
        READY_FILE=str(ready_file),
        GO_FILE=str(go_file),
    )
    p1 = subprocess.Popen([sys.executable, "-c", pause_script], env=env_ov)
    try:
        deadline = time.time() + 15.0
        while not ready_file.exists() and p1.poll() is None and time.time() < deadline:
            time.sleep(0.02)
        assert ready_file.exists(), "run 1 did not reach diagnostic write pause point"
        rc2 = cli_main(
            [
                str(mdir), "--zarr", str(zarr_root), "--atlas-dir", str(atlas_dir),
                "--out-dir", str(out_overlap), "--max-off", "1", "--fix", "--device", "cpu",
            ]
        )
        assert rc2 == 2
    finally:
        go_file.write_text("go", encoding="utf-8")
        p1.wait(timeout=30)
    assert p1.returncode == 0
    rep_ov = json.loads((out_overlap / "same_sheet_report.json").read_text(encoding="utf-8"))
    mesh_ov = json.loads((out_overlap / "repaired_tifxyz" / "meta.json").read_text(encoding="utf-8"))["fix_airgaps"]
    assert rep_ov["mean_sheet_prob_repaired"] > 0.85
    assert rep_ov["mean_sheet_prob_repaired"] == pytest.approx(mesh_ov["mean_sheet_prob_repaired"], abs=1e-6)


def test_v12_tile_cache_lru_eviction_disk_spill_and_enospc_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """uint8 _TileProbCache spills under spill_parent with bounded mmap LRU, parity vs RAM, and clean ENOSPC cleanup."""
    import errno
    import shutil
    from vesuvius.fix_airgaps import repair as R

    rng = np.random.default_rng(123)
    spill_root = tmp_path / "spill"
    with (
        R._TileProbCache(ram_limit=128, side=16, spill_parent=spill_root) as tc_ram,
        R._TileProbCache(ram_limit=4, side=16, spill_parent=spill_root, max_open_mmaps=8) as tc_disk,
    ):
        for gz in range(4):
            for gy in range(4):
                for gx in range(4):
                    cube = rng.uniform(0.0, 1.0, size=(16, 16, 16)).astype(np.float32)
                    tc_ram.add(gz * 12, gy * 12, gx * 12, cube)
                    tc_disk.add(gz * 12, gy * 12, gx * 12, cube)
        assert tc_disk.spilled_tiles == 60
        assert tc_disk.spilled_bytes == 60 * 16 * 16 * 16
        assert tc_disk._tmp_dir is not None and Path(tc_disk._tmp_dir.name).parent == spill_root
        tmp_path_seen = Path(tc_disk._tmp_dir.name)

        pts = rng.uniform(2.0, 48.0, size=(32, 32, 3)).astype(np.float32)
        m = np.ones((32, 32), dtype=bool)
        b_ram, c_ram = R._sample_b_at_world_xyz(pts, m, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (56, 56, 56), tc_ram, side=16, ray_m=2)
        b_disk, c_disk = R._sample_b_at_world_xyz(pts, m, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (56, 56, 56), tc_disk, side=16, ray_m=2)
        assert np.array_equal(c_ram, c_disk)
        assert float(np.max(np.abs(b_ram - b_disk))) < 1e-6
        assert len(tc_disk._mmap_lru) <= 8
    assert not tmp_path_seen.exists()

    # Low-disk warning (<5 GiB) fires once without failing; <1 GiB raises ENOSPC and cleans up spill dir
    du_warn = SimpleNamespace(total=100 * 1024**3, used=97 * 1024**3, free=3 * 1024**3)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: du_warn)
    with R._TileProbCache(ram_limit=0, side=16, spill_parent=spill_root, disk_check_interval=1) as tc_w:
        tc_w.add(0, 0, 0, np.zeros((16, 16, 16), dtype=np.float32))
        tc_w.add(12, 0, 0, np.zeros((16, 16, 16), dtype=np.float32))
    err_w = capsys.readouterr().err
    assert err_w.count("low free disk space") == 1

    du_low = SimpleNamespace(total=100 * 1024**3, used=100 * 1024**3, free=512 * 1024**2)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: du_low)
    with pytest.raises(OSError) as exc_info:
        with R._TileProbCache(ram_limit=0, side=16, spill_parent=spill_root) as tc_e:
            tc_e.add(0, 0, 0, np.zeros((16, 16, 16), dtype=np.float32))
    assert exc_info.value.errno == errno.ENOSPC
    assert list(spill_root.glob(".fix_airgaps_tiles_*")) == []

    # CLI catches ENOSPC cleanly (exit 2) and sweeps stale .fix_airgaps_tiles_* in locked out_dir on retry
    pytest.importorskip("torch")
    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas_enospc")
    vol = np.full((64, 64, 64), 180, dtype=np.uint8)
    zarr_root = tmp_path / "enospc64.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(32, 32, 32), dtype="u1")[:] = vol
    gy, gx = np.indices((6, 6), dtype=np.float32)
    mdir = tmp_path / "enospc.tifxyz"
    tifxyz.write(mdir, tifxyz.Surface(np.stack([16.0 + gx * 6.0, 16.0 + gy * 6.0, np.full_like(gx, 32.0)], axis=-1), scale=(1.0 / 6.0, 1.0 / 6.0)))
    out_enospc = tmp_path / "out_enospc"
    stale_spill = out_enospc / ".fix_airgaps_tiles_stale"
    stale_spill.mkdir(parents=True)
    (stale_spill / "t_0.u8").write_bytes(b"1234")
    real_tpc = R._TileProbCache
    monkeypatch.setattr(R, "_TileProbCache", lambda **kw: real_tpc(**{**kw, "ram_limit": 0}))
    rc_e = cli_main([str(mdir), "--zarr", str(zarr_root), "--atlas-dir", str(atlas_dir), "--out-dir", str(out_enospc), "--fix", "--device", "cpu"])
    err_e = capsys.readouterr().err
    assert rc_e == 2
    assert "Insufficient free disk space" in err_e
    assert not stale_spill.exists()
    assert list(out_enospc.glob(".fix_airgaps_tiles_*")) == []


def test_v12_multistrip_8x_subcell_parity_chord_valley_and_phase2_oob(tmp_path: Path) -> None:
    """Verify bit-for-bit 8x/cell strip parity, 3D chord wrap-jump guard, and guaranteed-clean Phase 2 OOB zeroing."""
    from vesuvius.fix_airgaps import repair as R

    # 1. Multi-strip vs single-strip bit-for-bit parity + 3D chord wrap-jump guard on two-sheet volume
    # Sheet A at z=24, air valley at z=28 (b<0.05), Sheet B at z=32.
    z_ax = np.arange(64, dtype=np.float32)[:, None, None]
    b_cube = (
        0.92 * np.exp(-0.5 * ((z_ax - 24.0) / 1.1) ** 2)
        + 0.95 * np.exp(-0.5 * ((z_ax - 32.0) / 1.1) ** 2)
    ).astype(np.float32)
    b_cube = np.broadcast_to(b_cube, (64, 64, 64)).copy()

    gy, gx = np.indices((10, 10), dtype=np.float32)
    x_o = 10.0 + gx * 4.0
    y_o = 10.0 + gy * 4.0
    z_o = np.full_like(gx, 24.0)
    ok_o = np.ones((10, 10), dtype=bool)
    surf_o = tifxyz.Surface(np.stack([x_o, y_o, z_o], axis=-1), scale=(0.25, 0.25))
    # Coarse native grid (10x10) triggers 8x/cell sub-cell strips; propose a jump of +8.0 across the air valley!
    rq, cq = np.indices((10, 10), dtype=np.float32)
    orig_bic = np.stack([x_o, y_o, z_o], axis=-1).astype(np.float32)
    nx0 = np.zeros((10, 10), dtype=np.float32)
    ny0 = np.zeros((10, 10), dtype=np.float32)
    nz0 = np.ones((10, 10), dtype=np.float32)
    dz_jump = np.zeros((10, 10), dtype=np.float32)
    dz_jump[3:7, 3:7] = 8.0

    with R._TileProbCache(ram_limit=8, side=64, spill_parent=tmp_path) as tc:
        tc.add(0, 0, 0, b_cube)
        b_raw, _ = R._sample_b_at_world_xyz(orig_bic, ok_o, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (64, 64, 64), tc, side=64, ray_m=0)
        lobe_lo = np.full((10, 10), -8.0, dtype=np.float32)
        lobe_hi = np.full((10, 10), 8.0, dtype=np.float32)
        res_single = R._damp_stored_offsets_bicubic(
            dz_jump,
            surf_orig=surf_o, x_orig=x_o, y_orig=y_o, z_orig=z_o,
            nx_orig=nx0, ny_orig=ny0, nz_orig=nz0, ok_orig=ok_o, in_scan_v=ok_o,
            orig_bic_xyz=orig_bic, rows_q=rq, cols_q=cq, nx=nx0, ny=ny0, nz=nz0,
            b_raw_map=b_raw, lobe_lo=lobe_lo, lobe_hi=lobe_hi, valid=ok_o,
            max_off=8, valley_thr=0.20, scale_zyx=(1.0, 1.0, 1.0), offset_zyx=(0.0, 0.0, 0.0),
            vol_shape=(64, 64, 64), vol_min_l0=(0.0, 0.0, 0.0), vol_max_l0=(63.0, 63.0, 63.0),
            tile_cache=tc, side=64, ray_m=0, strip_max_samples=10_000_000,
        )
        res_multi = R._damp_stored_offsets_bicubic(
            dz_jump,
            surf_orig=surf_o, x_orig=x_o, y_orig=y_o, z_orig=z_o,
            nx_orig=nx0, ny_orig=ny0, nz_orig=nz0, ok_orig=ok_o, in_scan_v=ok_o,
            orig_bic_xyz=orig_bic, rows_q=rq, cols_q=cq, nx=nx0, ny=ny0, nz=nz0,
            b_raw_map=b_raw, lobe_lo=lobe_lo, lobe_hi=lobe_hi, valid=ok_o,
            max_off=8, valley_thr=0.20, scale_zyx=(1.0, 1.0, 1.0), offset_zyx=(0.0, 0.0, 0.0),
            vol_shape=(64, 64, 64), vol_min_l0=(0.0, 0.0, 0.0), vol_max_l0=(63.0, 63.0, 63.0),
            tile_cache=tc, side=64, ray_m=0, strip_max_samples=512,
        )
        # Caching the offset-independent strip fields (none, some, all) must not change a single bit.
        for cache_bytes in (0, 40_000):
            res_cache = R._damp_stored_offsets_bicubic(
                dz_jump,
                surf_orig=surf_o, x_orig=x_o, y_orig=y_o, z_orig=z_o,
                nx_orig=nx0, ny_orig=ny0, nz_orig=nz0, ok_orig=ok_o, in_scan_v=ok_o,
                orig_bic_xyz=orig_bic, rows_q=rq, cols_q=cq, nx=nx0, ny=ny0, nz=nz0,
                b_raw_map=b_raw, lobe_lo=lobe_lo, lobe_hi=lobe_hi, valid=ok_o,
                max_off=8, valley_thr=0.20, scale_zyx=(1.0, 1.0, 1.0), offset_zyx=(0.0, 0.0, 0.0),
                vol_shape=(64, 64, 64), vol_min_l0=(0.0, 0.0, 0.0), vol_max_l0=(63.0, 63.0, 63.0),
                tile_cache=tc, side=64, ray_m=0, strip_max_samples=512, strip_const_cache_bytes=cache_bytes,
            )
            assert res_cache[0].tobytes() == res_multi[0].tobytes() and res_cache[6] == res_multi[6]
            assert res_cache[4] == res_multi[4] and res_cache[5] == res_multi[5]
        assert np.array_equal(res_single[0], res_multi[0])
        assert res_single[5] == pytest.approx(res_multi[5], abs=1e-7)
        assert res_single[6] == res_multi[6]
        assert res_single[6]["subcell_checked"] is True
        assert res_single[6]["subcell_steps_per_cell"] == 8
        assert res_single[6]["residual_vcross_violations"] == 0
        assert res_single[6]["hard_bounds_clean"] is True
        assert float(res_single[0].max()) < 4.0

    # 2. Phase 2 cascading OOB chain near z_max=63.0 terminates cleanly with 0 OOB violations
    z_edge = np.full_like(gx, 62.6)
    z_edge[:, 5:] = 52.0
    orig_edge = np.stack([x_o, y_o, z_edge], axis=-1).astype(np.float32)
    surf_edge = tifxyz.Surface(orig_edge, scale=(0.25, 0.25))
    dz_oob = np.where(gx <= 4, 0.4, -7.5).astype(np.float32)
    with R._TileProbCache(ram_limit=8, side=64, spill_parent=tmp_path) as tc2:
        tc2.add(0, 0, 0, np.ones((64, 64, 64), dtype=np.float32))
        b_all = np.ones((10, 10), dtype=np.float32)
        dz_clean, _, _, _, _, _, st_oob = R._damp_stored_offsets_bicubic(
            dz_oob,
            surf_orig=surf_edge, x_orig=x_o, y_orig=y_o, z_orig=z_edge,
            nx_orig=nx0, ny_orig=ny0, nz_orig=nz0, ok_orig=ok_o, in_scan_v=ok_o,
            orig_bic_xyz=orig_edge, rows_q=rq, cols_q=cq, nx=nx0, ny=ny0, nz=nz0,
            b_raw_map=b_all, lobe_lo=np.full((10, 10), -8.0, np.float32), lobe_hi=np.full((10, 10), 8.0, np.float32),
            valid=ok_o, max_off=8, valley_thr=0.20, scale_zyx=(1.0, 1.0, 1.0), offset_zyx=(0.0, 0.0, 0.0),
            vol_shape=(64, 64, 64), vol_min_l0=(0.0, 0.0, 0.0), vol_max_l0=(63.0, 63.0, 63.0),
            tile_cache=tc2, side=64, ray_m=0, max_quality_iters=0, max_hard_iters=16,
        )
        assert st_oob["hard_bounds_clean"] is True
        assert st_oob["residual_oob_violations"] == 0
        assert st_oob["residual_uncovered_violations"] == 0


def test_v12_lobe_damping_recovers_full_curved_repair_without_overdamping(tmp_path: Path) -> None:
    """Smoothly curving pocket shifted +4.5 vx must retain real repair under v1.2 lobe damping (no tight-box erasure)."""
    pytest.importorskip("torch")
    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas")

    # 64x128x128 Zarr with smoothly curved papyrus sheet rising +4.5 vx at center
    z_ax = np.arange(64, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((128, 128), dtype=np.float32)
    z_sheet = 28.0 + 4.5 * np.exp(-0.5 * (((xx - 64.0) ** 2 + (yy - 64.0) ** 2) / (26.0**2)))
    vol = np.clip(np.rint(18.0 + 195.0 * np.exp(-0.5 * ((z_ax - z_sheet[None]) / 1.5) ** 2)), 0, 255).astype(np.uint8)
    zarr_root = tmp_path / "curve.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(32, 64, 64), dtype="u1")[:] = vol

    gy, gx = np.indices((12, 12), dtype=np.float32)
    xyz = np.stack([16.0 + gx * 8.0, 16.0 + gy * 8.0, np.full_like(gx, 28.0)], axis=-1).astype(np.float32)
    mdir = tmp_path / "curve.tifxyz"
    tifxyz.write(mdir, tifxyz.Surface(xyz, scale=(0.125, 0.125)))

    odir = tmp_path / "out_curve"
    rep = verify_and_repair_tifxyz(
        mdir, str(zarr_root), out_dir=odir, atlas_dir=atlas_dir, max_off=8, max_slope=0.10, device="cpu", fix=True
    )
    assert rep["damping"]["hard_bounds_clean"] is True
    assert rep["damping"]["within_checked_limits"] is True
    assert rep["damping"]["residual_oob_violations"] == 0
    assert rep["damping"]["residual_vcross_violations"] == 0
    assert list(odir.glob(".fix_airgaps_tiles_*")) == []

    reopened = tifxyz.read(odir / "repaired_tifxyz")
    center_z = float(reopened.xyz[5:7, 5:7, 2].mean())
    assert center_z >= 30.8, f"Curved pocket repair was over-damped: center_z={center_z:.2f} (expected >= 30.8)"
    assert rep["mean_sheet_prob_repaired"] > rep["mean_sheet_prob_raw"] + 0.10


def test_v12_refuses_export_and_exits_2_when_hard_bounds_unclean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """If damping reports hard_bounds_clean=False, verify_and_repair_tifxyz refuses export and CLI exits 2."""
    pytest.importorskip("torch")
    from vesuvius.fix_airgaps import repair as R

    atlas_dir = _write_stub_atlas(tmp_path / "stub_atlas")
    vol = np.full((64, 64, 64), 180, dtype=np.uint8)
    zarr_root = tmp_path / "clean64.zarr"
    create_group(zarr_root)
    ZarrWriter.create(zarr_root / "0", shape=vol.shape, chunks=(32, 32, 32), dtype="u1")[:] = vol

    gy, gx = np.indices((6, 6), dtype=np.float32)
    xyz = np.stack([16.0 + gx * 6.0, 16.0 + gy * 6.0, np.full_like(gx, 32.0)], axis=-1).astype(np.float32)
    mdir = tmp_path / "m6.tifxyz"
    tifxyz.write(mdir, tifxyz.Surface(xyz, scale=(1.0 / 6.0, 1.0 / 6.0)))

    real_damp = R._damp_stored_offsets_bicubic

    def _fake_unclean(*args, **kwargs):
        dz_s, dz_e, rxyz, brep, mr, mp, st = real_damp(*args, **kwargs)
        st = dict(st, hard_bounds_clean=False, within_checked_limits=False, residual_oob_violations=3)
        return dz_s, dz_e, rxyz, brep, mr, mp, st

    monkeypatch.setattr(R, "_damp_stored_offsets_bicubic", _fake_unclean)
    odir = tmp_path / "out_unclean"
    rc = cli_main([str(mdir), "--zarr", str(zarr_root), "--atlas-dir", str(atlas_dir), "--out-dir", str(odir), "--fix", "--device", "cpu"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "refusing to export" in err
    assert not (odir / "repaired_tifxyz").exists()
    rep = json.loads((odir / "same_sheet_report.json").read_text(encoding="utf-8"))
    assert rep["damping"]["hard_bounds_clean"] is False
    assert "repaired_tifxyz" not in rep

    # Even when hard_bounds_clean=True, within_checked_limits=False (e.g. band/lobe drops) must also refuse export & exit 2
    def _fake_limits_fail(*args, **kwargs):
        dz_s, dz_e, rxyz, brep, mr, mp, st = real_damp(*args, **kwargs)
        st = dict(
            st,
            hard_bounds_clean=True,
            within_checked_limits=False,
            residual_band_violations=29,
            checked_sample_on20_drop_pct=2.5,
        )
        return dz_s, dz_e, rxyz, brep, mr, mp, st

    monkeypatch.setattr(R, "_damp_stored_offsets_bicubic", _fake_limits_fail)
    odir2 = tmp_path / "out_limits_fail"
    rc2 = cli_main([str(mdir), "--zarr", str(zarr_root), "--atlas-dir", str(atlas_dir), "--out-dir", str(odir2), "--fix", "--device", "cpu"])
    err2 = capsys.readouterr().err
    assert rc2 == 2
    assert "refusing to export" in err2
    assert not (odir2 / "repaired_tifxyz").exists()
    rep2 = json.loads((odir2 / "same_sheet_report.json").read_text(encoding="utf-8"))
    assert rep2["damping"]["hard_bounds_clean"] is True
    assert rep2["damping"]["within_checked_limits"] is False
    assert "repaired_tifxyz" not in rep2


def test_v12_phase2b_recovers_failing_patch_locally_and_keeps_safe_patch(tmp_path: Path) -> None:
    """When Phase 1 cannot clear band drops within checked limits, Phase 2b zeroes only failing 4x4 patches while preserving safe ones."""
    from vesuvius.fix_airgaps import repair as R

    # Sheet stays at z=24 on left half (cols 0..4), rises smoothly to z=28 on right half (cols 7..11)
    z_ax = np.arange(64, dtype=np.float32)[:, None, None]
    yy, xx = np.indices((128, 128), dtype=np.float32)
    z_sh = np.where(xx < 60.0, 24.0, 28.0).astype(np.float32)
    b_cube = (0.95 * np.exp(-0.5 * ((z_ax - z_sh[None]) / 1.1) ** 2)).astype(np.float32)

    gy, gx = np.indices((10, 12), dtype=np.float32)
    x_o = 12.0 + gx * 8.0
    y_o = 12.0 + gy * 8.0
    z_o = np.full_like(gx, 24.0)
    ok_o = np.ones((10, 12), dtype=bool)
    surf_o = tifxyz.Surface(np.stack([x_o, y_o, z_o], axis=-1), scale=(0.125, 0.125))
    rq, cq = np.indices((10, 12), dtype=np.float32)
    orig_bic = np.stack([x_o, y_o, z_o], axis=-1).astype(np.float32)
    nx0 = np.zeros((10, 12), dtype=np.float32)
    ny0 = np.zeros((10, 12), dtype=np.float32)
    nz0 = np.ones((10, 12), dtype=np.float32)

    # Propose a bad +6.0 shift on already-aligned left patch (cols 1..3 -> pulls off z=24 into air!)
    # AND a valid +4.0 shift on right patch (cols 8..10 -> snaps from air z=24 onto z=28 sheet!)
    dz_prop = np.zeros((10, 12), dtype=np.float32)
    dz_prop[2:8, 1:4] = 6.0
    dz_prop[2:8, 8:11] = 4.0

    with R._TileProbCache(ram_limit=8, side=128, spill_parent=tmp_path) as tc:
        cube_pad = np.zeros((128, 128, 128), dtype=np.float32)
        cube_pad[:64] = b_cube
        tc.add(0, 0, 0, cube_pad)
        b_raw, _ = R._sample_b_at_world_xyz(orig_bic, ok_o, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (128, 128, 128), tc, side=128, ray_m=0)
        dz_out, _, _, _, _, _, st = R._damp_stored_offsets_bicubic(
            dz_prop,
            surf_orig=surf_o, x_orig=x_o, y_orig=y_o, z_orig=z_o,
            nx_orig=nx0, ny_orig=ny0, nz_orig=nz0, ok_orig=ok_o, in_scan_v=ok_o,
            orig_bic_xyz=orig_bic, rows_q=rq, cols_q=cq, nx=nx0, ny=ny0, nz=nz0,
            b_raw_map=b_raw,
            lobe_lo=np.full((10, 12), -8.0, np.float32),
            lobe_hi=np.full((10, 12), 8.0, np.float32),
            valid=ok_o, max_off=8, valley_thr=0.20, scale_zyx=(1.0, 1.0, 1.0), offset_zyx=(0.0, 0.0, 0.0),
            vol_shape=(128, 128, 128), vol_min_l0=(0.0, 0.0, 0.0), vol_max_l0=(127.0, 127.0, 127.0),
            tile_cache=tc, side=128, ray_m=0, max_quality_iters=0, max_hard_iters=16,
        )
        assert st["within_checked_limits"] is True
        assert st["hard_bounds_clean"] is True
        assert st["limit_recovery_iters"] > 0
        assert st["checked_sample_on20_drop_pct"] <= 0.5
        # Bad left patch damped back onto z=24 sheet (0 drops!) while valid right patch preserved at +4.0!
        assert st["residual_band_violations"] == 0
        assert float(np.abs(dz_out[3:7, 1:3]).max()) <= 1.6
        assert float(dz_out[3:7, 9].mean()) == pytest.approx(4.0, abs=1e-4)


def test_trilinear_u8_flat_gather_matches_eight_corner_formula_on_non_cubic_tiles() -> None:
    from vesuvius.fix_airgaps import repair as R

    rng = np.random.default_rng(7)
    cube = rng.integers(0, 256, size=(9, 13, 17), dtype=np.uint8)
    sz = rng.uniform(-1.0, 9.5, 4000).astype(np.float32)
    sy = rng.uniform(-1.0, 13.5, 4000).astype(np.float32)
    sx = rng.uniform(-1.0, 17.5, 4000).astype(np.float32)
    zc, yc, xc = np.clip(sz, 0.0, 8.0), np.clip(sy, 0.0, 12.0), np.clip(sx, 0.0, 16.0)
    z0, y0, x0 = (np.floor(v).astype(np.int32) for v in (zc, yc, xc))
    z1, y1, x1 = np.minimum(z0 + 1, 8), np.minimum(y0 + 1, 12), np.minimum(x0 + 1, 16)
    fz, fy, fx = (zc - z0).astype(np.float32), (yc - y0).astype(np.float32), (xc - x0).astype(np.float32)
    gz, gy, gx = 1.0 - fz, 1.0 - fy, 1.0 - fx
    want = (
        cube[z0, y0, x0].astype(np.float32) * (gz * gy * gx)
        + cube[z0, y0, x1].astype(np.float32) * (gz * gy * fx)
        + cube[z0, y1, x0].astype(np.float32) * (gz * fy * gx)
        + cube[z0, y1, x1].astype(np.float32) * (gz * fy * fx)
        + cube[z1, y0, x0].astype(np.float32) * (fz * gy * gx)
        + cube[z1, y0, x1].astype(np.float32) * (fz * gy * fx)
        + cube[z1, y1, x0].astype(np.float32) * (fz * fy * gx)
        + cube[z1, y1, x1].astype(np.float32) * (fz * fy * fx)
    )
    got = R._trilinear_u8(cube, sz, sy, sx)
    assert got.dtype == np.float32 and got.tobytes() == (want * (1.0 / 255.0)).astype(np.float32).tobytes()


def test_tile_sampler_is_identical_on_masked_grid_and_compacted_queries(tmp_path: Path) -> None:
    """The query layout (full grid with a mask vs only the masked points) must not change a single bit."""
    from vesuvius.fix_airgaps import repair as R

    rng = np.random.default_rng(11)
    vol_shape = (56, 56, 56)
    with R._TileProbCache(ram_limit=3, side=16, spill_parent=tmp_path, max_open_mmaps=4) as tc:
        for gz in range(4):
            for gy in range(4):
                for gx in range(4):
                    tc.add(gz * 12, gy * 12, gx * 12, rng.uniform(0.0, 1.0, size=(16, 16, 16)).astype(np.float32))
        assert tc.spilled_tiles == 61
        pts = rng.uniform(-3.0, 58.0, size=(48, 40, 3)).astype(np.float32)
        pts[5, 7] = np.nan
        mask = rng.random((48, 40)) < 0.7
        args = ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0), vol_shape, tc)
        b_serial, c_serial = R._sample_b_at_world_xyz(pts, mask, *args, side=16, ray_m=2)
        b_cmp, c_cmp = R._sample_b_at_world_xyz(
            pts[mask][None], np.ones((1, int(mask.sum())), dtype=bool), *args, side=16, ray_m=2
        )
    assert c_serial.any() and not c_serial[~mask].any() and not c_serial[5, 7]
    assert b_cmp[0].tobytes() == b_serial[mask].tobytes() and np.array_equal(c_cmp[0], c_serial[mask])


@pytest.mark.parametrize(
    "shape, vol_shape, max_off",
    [((61, 97), (200, 333, 417), 8), ((40, 70), (97, 300, 150), 24), ((33, 45), (260, 290, 300), 56), ((24, 24), (128, 128, 128), 4)],
)
def test_tile_pixel_assignment_matches_brute_force_full_image_masks(shape, vol_shape, max_off) -> None:
    from vesuvius.fix_airgaps import repair as R

    rng = np.random.default_rng(shape[0] * 100 + max_off)
    side = 128
    stride_tile = min(96, max(16, side - 2 * max_off))
    ray_m = min(max_off, (side - stride_tile) // 2)
    hi = np.array(vol_shape, dtype=np.float64) - 1.0
    r, c = np.indices(shape, dtype=np.float64)
    z = 0.35 * hi[0] + 0.3 * hi[0] * np.sin(c / shape[1] * 5.0) * np.cos(r / shape[0] * 3.0)
    y = r / (shape[0] - 1) * (hi[1] + 6.0) - 3.0
    x = c / (shape[1] - 1) * (hi[2] + 6.0) - 3.0
    on_seam = rng.random(shape) < 0.3
    z, y, x = (np.where(on_seam, np.round(v), v) for v in (z, y, x))
    ok = rng.random(shape) >= 0.1
    z, y, x = (np.where(ok, v, -1.0) for v in (z, y, x))
    in_vol = ok & (x >= 0.0) & (x <= hi[2]) & (y >= 0.0) & (y <= hi[1]) & (z >= 0.0) & (z <= hi[0])
    tiles = collect_sparse_tiles(
        z[in_vol].astype(np.float32), y[in_vol].astype(np.float32), x[in_vol].astype(np.float32),
        vol_shape, side=side, stride_tile=stride_tile, ray_margin=ray_m,
    ) + [(vol_shape[0] + 4096, 0, 0)]

    want = []
    for z0, y0, x0 in tiles:
        owned = in_vol.copy()
        for v, v0, n_vol in ((z, z0, vol_shape[0]), (y, y0, vol_shape[1]), (x, x0, vol_shape[2])):
            owned &= v >= float(v0 + (0 if v0 == 0 else ray_m))
            owned &= (v <= float(n_vol - 1)) if v0 + side >= n_vol else (v < float(v0 + side - ray_m))
        if owned.any():
            want.append((z0, y0, x0, *np.where(owned)))

    got = R._assign_pixels_to_tiles(tiles, z, y, x, in_vol, vol_shape, side=side, ray_m=ray_m)
    assert len(want) >= 1 and sum(t[3].size for t in want) >= int(in_vol.sum())
    assert [t[:3] for t in got] == [t[:3] for t in want]
    for (_, _, _, vi_g, ui_g), (_, _, _, vi_w, ui_w) in zip(got, want):
        assert vi_g.dtype == vi_w.dtype and np.array_equal(vi_g, vi_w) and np.array_equal(ui_g, ui_w)


def test_subcell_strips_stay_within_cv2_remap_size_limit_on_wide_and_tall_meshes() -> None:
    """A stored side >= 4097 makes an 8x/cell strip >= 32767 samples long, which `cv2.remap` rejects."""
    from vesuvius.fix_airgaps import repair as R

    for n_cells_r, n_cells_c, sub_r, sub_c in ((2, 4099, 1, 8), (2, 7299, 8, 8), (4099, 2, 8, 1), (9000, 9000, 8, 8)):
        step_r, step_c = R._subcell_strip_steps(n_cells_r, n_cells_c, sub_c * n_cells_c + 1, sub_r, sub_c, 524_288)
        assert 1 <= step_r <= n_cells_r and 1 <= step_c <= n_cells_c
        assert step_r * sub_r + 1 < 32767 and step_c * sub_c + 1 < 32767
    assert R._subcell_strip_steps(9, 9, 73, 8, 8, 10_000_000) == (9, 9)
    assert R._subcell_strip_steps(9, 9, 73, 8, 8, 512) == (1, 7)

    gy, gx = np.indices((3, 33000), dtype=np.float32)
    flat = np.zeros((3, 33000), dtype=np.float32)
    with pytest.raises(ValueError, match="subsample or split the stored mesh"):
        upsample_tifxyz_to_native(8.0 + gx, gy, flat + 9.0, flat, flat, flat + 1.0, np.ones((3, 33000), dtype=bool), max_native_side=0)
    gy, gx = np.indices((3, 5000), dtype=np.float32)
    flat = np.zeros((3, 5000), dtype=np.float32)
    long_x = upsample_tifxyz_to_native(
        8.0 + gx * 7.0, 8.0 + gy * 7.0, flat + 9.0, flat, flat, flat + 1.0, np.ones((3, 5000), dtype=bool), max_native_side=0
    )[0]
    assert long_x.shape[1] == 32766


@pytest.mark.parametrize(
    "stored, spacing, uv_step, cap, native, blamed",
    [
        ((30, 30), 1.0, 1, 4096, (30, 30), []),
        ((30, 30), 2.0, 2, 4096, (30, 30), []),
        ((15, 20), 20.0, 2, 20, (15, 20), []),
        ((9, 31), 20.0, 2, 200, (54, 200), []),
        ((30, 30), 1.0, 4, 4096, (30, 30), ["--uv-step 4"]),
        ((30, 30), 1.0, 1, 16, (30, 30), ["--max-native-side 16"]),
        ((30, 30), 1.0, 1, 0, (30, 30), []),
    ],
)
def test_floored_native_grid_warns_only_when_a_flag_is_overridden(
    capsys: pytest.CaptureFixture[str], stored, spacing, uv_step, cap, native, blamed
) -> None:
    gy, gx = np.indices(stored, dtype=np.float32)
    flat = np.zeros(stored, dtype=np.float32)
    out = upsample_tifxyz_to_native(
        8.0 + gx * spacing, 8.0 + gy * spacing, flat + 9.0, flat, flat, flat + 1.0, np.ones(stored, dtype=bool),
        target_vx_per_px=float(uv_step), max_native_side=cap, uv_step=uv_step,
    )
    assert out[0].shape == native
    err = capsys.readouterr().err
    assert ("WARNING" in err) is bool(blamed)
    for flag in ("--uv-step", "--max-native-side"):
        assert (flag in err) is any(b.startswith(flag) for b in blamed)


def test_cli_rejects_unavailable_device_and_fails_fast_when_fix_cannot_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    torch = pytest.importorskip("torch")
    from vesuvius.fix_airgaps import repair as R

    good = _make_mesh(tmp_path / "good", step=20.0, scale=[0.05, 0.05])
    bad_scale = _make_mesh(tmp_path / "bad_scale", step=20.0, scale=[0.5, 0.5])
    seen: list[dict] = []

    def _fake_run(tdir, zarr_url, **kw):
        seen.append(kw)
        return {"scale_guard": {"pr2686_pass": True}, "verdict": "PASS_VERIFIED_SINGLE_SHEET", "damping": {"within_checked_limits": True}}

    monkeypatch.setattr(R, "verify_and_repair_tifxyz", _fake_run)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base = [str(good), "--zarr", str(tmp_path / "never_opened.zarr"), "--out-dir", str(tmp_path / "out")]

    for device, message in (("cuda", "CUDA is not available"), (" CUDA:0 ", "CUDA is not available"), ("gpu", "unknown --device"), ("cuda:x", "unknown --device")):
        assert cli_main(base + ["--device", device]) == 2
        assert message in capsys.readouterr().err
    assert not seen and not (tmp_path / "out").exists()

    assert cli_main(base) == 0 and seen[-1]["device"] == "cpu"
    assert "running on CPU" in capsys.readouterr().err
    assert cli_main(base + ["--device", " CPU "]) == 0 and seen[-1]["device"] == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert cli_main(base + ["--device", "cuda:1"]) == 0 and seen[-1]["device"] == "cuda:1"
    n_before = len(seen)
    assert cli_main(base + ["--device", "cuda:2"]) == 2 and len(seen) == n_before
    assert "only 2 CUDA device(s) are visible" in capsys.readouterr().err
    assert cli_main(base) == 0 and seen[-1]["device"] == "cuda"

    n_runs = len(seen)
    capsys.readouterr()
    assert cli_main([str(bad_scale), "--zarr", str(tmp_path / "never_opened.zarr"), "--out-dir", str(tmp_path / "out_bad"), "--fix"]) == 2
    captured = capsys.readouterr()
    assert "scale guard failed" in captured.err and '"pr2686_pass": false' in captured.out
    assert len(seen) == n_runs and not (tmp_path / "out_bad").exists()
    assert cli_main([str(bad_scale), "--zarr", str(tmp_path / "never_opened.zarr"), "--out-dir", str(tmp_path / "out_bad")]) == 0

    def _oversized(tdir, zarr_url, **kw):
        R.require_evaluable_grid(3, 33000)

    monkeypatch.setattr(R, "verify_and_repair_tifxyz", _oversized)
    capsys.readouterr()
    assert cli_main(base) == 2
    assert "error: Stored grid 3x33000 exceeds" in capsys.readouterr().err
    monkeypatch.setattr(R, "verify_and_repair_tifxyz", _fake_run)
    assert len(seen) == n_runs + 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for requested in (None, "auto", " AUTO ", "cuda"):
        assert R._select_device_and_amp(requested)[0].type == "cpu"


def test_spilled_tile_cache_keeps_file_descriptors_within_the_process_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A large spilled cache must not exhaust open files: evict before opening, and budget against RLIMIT_NOFILE."""
    import errno

    from vesuvius.fix_airgaps import repair as R

    monkeypatch.setattr(R, "_open_mmap_budget", lambda: 6)
    real_memmap = np.memmap
    state = {"max_live_at_open": 0, "fail_next": False}
    with R._TileProbCache(ram_limit=0, side=8, spill_parent=tmp_path, max_open_mmaps=256) as tc:

        def _counting_memmap(*args, **kwargs):
            state["max_live_at_open"] = max(state["max_live_at_open"], len(tc._mmap_lru))
            if state["fail_next"]:
                state["fail_next"] = False
                raise OSError(errno.EMFILE, "Too many open files")
            return real_memmap(*args, **kwargs)

        monkeypatch.setattr(R.np, "memmap", _counting_memmap)
        cubes = [np.full((8, 8, 8), i / 40.0, dtype=np.float32) for i in range(40)]
        for i, cube in enumerate(cubes):
            tc.add(i * 8, 0, 0, cube)
        for tid in list(range(40)) + list(range(39, -1, -1)):
            assert int(tc.get_tile(tid)[3][0, 0, 0]) == int(np.rint(cubes[tid][0, 0, 0] * 255.0))
        assert state["max_live_at_open"] == 5 and len(tc._mmap_lru) == 6
        latest = tc.get_tile(0)[3]
        state["fail_next"] = True
        assert tc.get_tile(20)[3].shape == (8, 8, 8) and len(tc._mmap_lru) == 2
        assert int(latest[0, 0, 0]) == 0 and tc._max_open_mmaps == 4

    resource = pytest.importorskip("resource")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    monkeypatch.undo()
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
        assert R._open_mmap_budget() == 64
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
