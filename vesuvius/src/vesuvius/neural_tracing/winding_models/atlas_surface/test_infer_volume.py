"""End-to-end unit & integration tests for full-volume overlapping Atlas v14 inference."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from vc_reader import tifxyz as vc_tifxyz
from vc_reader.reader import ZarrWriter, create_group, open_zarr
from vesuvius.neural_tracing.winding_models.atlas_surface import infer_volume as IV
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    DEFAULT_CT_NORM,
    AtlasV9Model,
    normalize_ct,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import (
    extract_cube_sheet_surfaces,
)


def test_extract_cube_sheet_surfaces_handles_u_fold(tmp_path):
    """Verify fold-safe contour tracking preserves >180-deg U-bent sheets and roundtrips via vc_reader.tifxyz."""
    s = 64
    zz, yy, xx = np.meshgrid(
        np.arange(s, dtype=np.float32),
        np.arange(s, dtype=np.float32),
        np.arange(s, dtype=np.float32),
        indexing="ij",
    )
    # Concentric cylindrical U-fold centered at (y=32, x=48) wrapping >180 degrees inside the cube!
    cy, cx = 32.0, 44.0
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    phi = r / 8.0  # wraps at r = 8, 16, 24, 32
    band_p = np.exp(-0.5 * ((np.sin(math.pi * phi) / 0.25) ** 2)).astype(np.float32)
    fg = (xx >= 4.0) & (xx <= 60.0) & (yy >= 4.0) & (yy <= 60.0)
    origin = (100, 200, 300)

    surfs = extract_cube_sheet_surfaces(
        phi,
        band_p_np=band_p,
        fg_mask_np=fg,
        origin_zyx=origin,
        grid_step=2,
        min_band_mean=0.30,
    )
    assert len(surfs) >= 3, f"Expected >=3 U-folded sheets, got {len(surfs)}"

    # Verify the r=16 (k=2) sheet wraps cleanly around >180 deg of angle around (cy, cx)
    k2_surfs = [sf for sf in surfs if sf["k"] == 2]
    assert k2_surfs, "Missing k=2 U-fold sheet"
    sf = k2_surfs[0]
    xyz = sf["xyz"]
    mask = sf["mask"]
    pts = xyz[mask]
    # Exact coordinate space check: global XYZ = origin_xyz + local
    lx = pts[:, 0] - origin[2]
    ly = pts[:, 1] - origin[1]
    lz = pts[:, 2] - origin[0]
    r_err = np.abs(np.sqrt((ly - cy) ** 2 + (lx - cx) ** 2) - 16.0)
    assert float(r_err.max()) < 0.25, f"Contour radius error too large: {r_err.max()}"
    assert float(lz.max() - lz.min()) >= 40.0
    # Angular span around center must exceed 180 degrees (handles bends/folds cleanly!)
    ang = np.arctan2(ly - cy, lx - cx)
    # Unwrap angular span on the full circle
    ang_sorted = np.sort(ang)
    max_gap = float(np.max(np.diff(np.concatenate([ang_sorted, [ang_sorted[0] + 2 * math.pi]]))))
    ang_span_deg = math.degrees(2 * math.pi - max_gap)
    assert ang_span_deg > 180.0, f"Expected >180 deg U-fold span, got {ang_span_deg:.1f} deg"

    # Roundtrip through vc_reader.tifxyz.write + read
    sdir = tmp_path / "k+002_b00"
    vc_tifxyz.write(
        str(sdir),
        vc_tifxyz.Surface(xyz, mask=mask, scale=list(sf["scale"]), extra={"k": 2}),
        overwrite=True,
        pixel_um=9.6,
        channels={"band": sf["band_u8"]},
    )
    rd = vc_tifxyz.read(str(sdir))
    assert rd.xyz.shape == xyz.shape
    assert int(rd.valid.sum()) == int(mask.sum())
    assert (sdir / "band.tif").is_file()


class _SyntheticAtlasModel(nn.Module):
    """Deterministic analytic model whose output depends on CT-encoded global coords + per-tile sign/offset."""

    def __init__(self, vol_shape: tuple[int, int, int], flip_by_origin: dict[tuple[int, int, int], tuple[int, float]]):
        super().__init__()
        self.vol_shape = vol_shape
        self.flip_by_origin = flip_by_origin
        self._channels_last_3d = False
        # Unused dummy parameter so .to(device) works
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # Recover tile global origin from our deterministic CT encoding (non-zero inside mask)
        b, _, s, _, _ = x.shape
        device = x.device
        # For each tile, decode (oz, oy, ox) stored in the unique intensity signature
        # Here we instead use a counter aligned with tile order or match via exact pattern
        raise NotImplementedError("Use _SyntheticCoordsAtlasModel with exact global lookup")


class _AnalyticScrollModel(nn.Module):
    """Synthetic Atlas v14 model returning exact analytic (band, Q, phi_96, phi_192) with tile-varying signs/offsets."""

    def __init__(self, true_ct: np.ndarray, true_phi: np.ndarray, true_band: np.ndarray, true_Q: np.ndarray):
        super().__init__()
        self.true_ct = true_ct
        self.true_phi = true_phi
        self.true_band = true_band
        self.true_Q = true_Q
        self._channels_last_3d = False
        self.dummy = nn.Parameter(torch.zeros(1))
        self.tile_call = 0

    def _locate_tile(self, ct_tile: np.ndarray) -> tuple[int, int, int]:
        # Each non-zero voxel in true_ct encodes a unique hash; locate exact origin cleanly
        d, h, w = self.true_ct.shape
        s = ct_tile.shape[0]
        # Find first nonzero voxel inside ct_tile and match against candidate origins
        nz = np.argwhere(ct_tile > 0)
        assert len(nz) > 0
        # Compare valid subblock against true_ct
        for oz in range(0, d, 2):
            for oy in range(0, h, 2):
                for ox in range(0, w, 2):
                    vd, vh, vw = min(s, d - oz), min(s, h - oy), min(s, w - ox)
                    if np.array_equal(ct_tile[:vd, :vh, :vw], self.true_ct[oz:oz+vd, oy:oy+vh, ox:ox+vw]):
                        if (vd == s or not ct_tile[vd:].any()) and (vh == s or not ct_tile[:, vh:].any()) and (vw == s or not ct_tile[:, :, vw:].any()):
                            return (oz, oy, ox)
        raise RuntimeError("Could not match synthetic tile origin")

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, s, _, _ = x.shape
        s2 = s // 2
        d, h, w = self.true_ct.shape
        ct_raw = x[:, 0].detach().cpu().numpy()
        ct_u8 = ct_raw.astype(np.uint8, copy=False) if ct_raw.dtype == np.uint8 else np.rint(ct_raw).astype(np.uint8)
        bands, qs, b96s, d96s, p192s = [], [], [], [], []
        for bi in range(b):
            oz, oy, ox = self._locate_tile(ct_u8[bi])
            vd, vh, vw = min(s, d - oz), min(s, h - oy), min(s, w - ox)

            bp = np.zeros((s, s, s), dtype=np.float32)
            bp[:vd, :vh, :vw] = self.true_band[oz:oz+vd, oy:oy+vh, ox:ox+vw]
            # Convert prob -> logit safely
            bp_c = np.clip(bp, 1e-4, 1.0 - 1e-4)
            band_logit = np.log(bp_c / (1.0 - bp_c))

            q = np.zeros((5, s, s, s), dtype=np.float32)
            q[:, :vd, :vh, :vw] = self.true_Q[:, oz:oz+vd, oy:oy+vh, ox:ox+vw]

            phi = np.zeros((s, s, s), dtype=np.float32)
            phi[:vd, :vh, :vw] = self.true_phi[oz:oz+vd, oy:oy+vh, ox:ox+vw]
            # Pad out-of-bounds smoothly by nearest edge so 2x down/up has no boundary jump
            if vd < s:
                phi[vd:] = phi[vd - 1 : vd]
            if vh < s:
                phi[:, vh:] = phi[:, vh - 1 : vh]
            if vw < s:
                phi[:, :, vw:] = phi[:, :, vw - 1 : vw]

            # Deliberately flip sign on alternating tiles AND add arbitrary continuous offset!
            sign = -1.0 if ((oz // 24 + oy // 24 + ox // 24) % 2 == 1) else 1.0
            offset = 3.7 * (oz // 24) - 2.3 * (oy // 24) + 5.1 * (ox // 24) + 0.35
            phi_tile = sign * phi + offset
            # Downsample to 96-equiv (s2^3) cleanly via box average (exact for linear/smooth fields)
            phi_s2 = phi_tile.reshape(s2, 2, s2, 2, s2, 2).mean(axis=(1, 3, 5))
            phi_up = torch.nn.functional.interpolate(
                torch.from_numpy(phi_s2)[None, None], size=(s, s, s), mode="trilinear", align_corners=False
            )[0, 0].numpy()

            bands.append(band_logit)
            qs.append(q)
            b96s.append(phi_s2)
            d96s.append(np.zeros_like(phi_s2))
            p192s.append(phi_up)
            self.tile_call += 1

        return {
            "band": torch.from_numpy(np.stack(bands, axis=0))[:, None],
            "Q": torch.from_numpy(np.stack(qs, axis=0)),
            "base_96": torch.from_numpy(np.stack(b96s, axis=0))[:, None],
            "phasor_delta_96": torch.from_numpy(np.stack(d96s, axis=0))[:, None],
            "phi_192": torch.from_numpy(np.stack(p192s, axis=0))[:, None],
        }


def _make_synthetic_zarr_volume(root: Path, vol_shape: tuple[int, int, int]):
    d, h, w = vol_shape
    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    # Genuine outer cylinder mask (ct == 0 outside radius)
    cy, cx = h * 0.5, w * 0.5
    rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    fg = rad <= (min(h, w) * 0.45)

    # Smooth curved phase field across the whole volume (~6 wraps)
    phi_true = (0.12 * xx + 0.04 * yy + 0.35 * np.sin(yy / 14.0) + 0.15 * np.cos(zz / 18.0)).astype(np.float32)
    # Narrow band peaking on integer wraps (so plenty of fg voxels have band_p < 0.05 -> tests unmasked Q/phase!)
    band_true = np.exp(-0.5 * ((np.sin(math.pi * phi_true) / 0.18) ** 2)).astype(np.float32)

    # Smooth spatially varying normal -> traceless Q = n n^T - (1/3) I (full unmasked field!)
    gz, gy, gx = np.gradient(phi_true)
    gn = np.sqrt(gz * gz + gy * gy + gx * gx) + 1e-6
    nz, ny, nx = gz / gn, gy / gn, gx / gn
    Q_true = np.stack(
        [
            nz * nz - 1.0 / 3.0,
            ny * ny - 1.0 / 3.0,
            nz * ny,
            nz * nx,
            ny * nx,
        ],
        axis=0,
    ).astype(np.float32)

    # Unique deterministic uint8 CT texture inside fg, strictly 0 outside fg
    rng = np.random.default_rng(12345)
    ct = np.zeros(vol_shape, dtype=np.uint8)
    ct[fg] = rng.integers(30, 230, size=int(fg.sum()), dtype=np.uint8)

    # Write OME-Zarr group with level 0 (the level we infer)
    zpath = root / "synth.zarr"
    create_group(zpath, attrs={"multiscales": [{"datasets": [{"path": "0"}]}]}, version=2, overwrite=True)
    zw = ZarrWriter.create(zpath / "0", shape=vol_shape, chunks=(32, 32, 32), dtype="uint8", version=2, overwrite=True)
    zw[:] = ct
    return zpath, ct, fg, phi_true, band_true, Q_true


def test_infer_volume_end_to_end_blending_spill_and_tifxyz(tmp_path):
    """End-to-end test on odd-shaped 2x2x2 overlapping tiles: verifies unmasked Q/phase, uint8 band,
    sign+offset sync, bit-exact spill/merge equivalence, and per-cube tifxyz export."""
    vol_shape = (55, 57, 59)  # intentionally odd on all 3 axes (like PHercParis4 /4 = 18946x8173x8173!)
    zpath, ct, fg, phi_true, band_true, Q_true = _make_synthetic_zarr_volume(tmp_path, vol_shape)

    model_a = _AnalyticScrollModel(ct, phi_true, band_true, Q_true)
    out_ram = tmp_path / "out_ram"
    summary_ram = IV.run_volume_inference(
        volume=str(zpath),
        out_dir=out_ram,
        model_override=model_a,
        volume_scale=0,
        side=32,
        overlap=8,  # 25% overlap, stride=24 -> 2x2x2 = 8 overlapping tiles
        chunk_size=32,
        q_phase_half_res=False,
        q_dtype="float16",
        phase_dtype="float32",
        gpus=None,
        batch_size=2,
        emit_tifxyz=True,
        tifxyz_step=2,
        tifxyz_min_band=0.25,
        tifxyz_workers=2,
        max_ram_chunks=64,
        keep_scratch=True,
        overwrite=True,
    )
    assert summary_ram["stage2_sync"]["z2_stats"]["frustrated"] == 0
    assert summary_ram["stage2_sync"]["offset_stats"]["edge_residual_median_abs"] < 0.02

    # Read back Zarr arrays
    rb = np.asarray(open_zarr(str(out_ram / "fields.zarr/band"))[:])
    rq = np.asarray(open_zarr(str(out_ram / "fields.zarr/Q"))[:])
    rp = np.asarray(open_zarr(str(out_ram / "fields.zarr/phase"))[:])

    # 1) Exact dtypes & shapes
    assert rb.dtype == np.uint8 and rb.shape == vol_shape
    assert rq.dtype == np.float16 and rq.shape == (5, *vol_shape)
    assert rp.dtype == np.float32 and rp.shape == vol_shape

    # 2) Genuine CT mask respected strictly (0 outside fg)
    assert not (rb[~fg] != 0).any()
    assert not (rq[:, ~fg] != 0).any()
    assert not (rp[~fg] != 0).any()

    # 3) Band probabilities match smoothly across overlaps
    b_err = np.abs(rb[fg].astype(np.float32) / 255.0 - band_true[fg])
    assert float(b_err.max()) < 0.015

    # 4) Q is FULL unmasked field inside fg — explicitly check low-band (band_p < 0.05) voxels!
    low_band_fg = fg & (band_true < 0.05)
    assert int(low_band_fg.sum()) > 1000
    q_err = np.abs(rq[:, low_band_fg].astype(np.float32) - Q_true[:, low_band_fg])
    assert float(q_err.max()) < 0.01, f"Q mismatch in low-band region: {q_err.max()}"

    # 5) Phase is FULL unmasked field inside fg, globally sign+offset synced with zero seam jumps!
    # Determine global sign (+1 or -1) and constant shift against phi_true
    p_fg = rp[fg]
    t_fg = phi_true[fg]
    corr = float(np.corrcoef(p_fg, t_fg)[0, 1])
    g_sign = 1.0 if corr >= 0.0 else -1.0
    diff = g_sign * p_fg - t_fg
    resid = np.abs(diff - float(np.median(diff)))
    assert float(resid.max()) < 0.04, f"Phase seam jump detected: max_resid={resid.max()}"
    # Specifically verify low-band foreground voxels have valid synced phase too!
    p_low = rp[low_band_fg]
    t_low = phi_true[low_band_fg]
    resid_low = np.abs((g_sign * p_low - t_low) - float(np.median(diff)))
    assert float(resid_low.max()) < 0.04

    # 6) Per-cube tifxyz surfaces were emitted & are readable by vc_reader.tifxyz
    tif_dirs = sorted(p.parent for p in (out_ram / "tifxyz").rglob("meta.json"))
    assert len(tif_dirs) >= 8, f"Expected >=8 tifxyz surfaces across 8 tiles, got {len(tif_dirs)}"
    sample_surf = vc_tifxyz.read(str(tif_dirs[0]))
    assert sample_surf.xyz.ndim == 3 and sample_surf.xyz.shape[2] == 3
    assert int(sample_surf.valid.sum()) >= 48
    assert (tif_dirs[0] / "band.tif").is_file()

    # 7) Forced chunk spilling (max_ram_chunks=1) must produce IDENTICAL outputs to in-RAM accumulation!
    model_b = _AnalyticScrollModel(ct, phi_true, band_true, Q_true)
    out_spill = tmp_path / "out_spill"
    IV.run_volume_inference(
        volume=str(zpath),
        out_dir=out_spill,
        model_override=model_b,
        volume_scale=0,
        side=32,
        overlap=8,
        chunk_size=32,
        q_phase_half_res=False,
        q_dtype="float16",
        phase_dtype="float32",
        gpus=None,
        batch_size=2,
        emit_tifxyz=False,
        max_ram_chunks=1,
        overwrite=True,
    )
    rb_s = np.asarray(open_zarr(str(out_spill / "fields.zarr/band"))[:])
    rq_s = np.asarray(open_zarr(str(out_spill / "fields.zarr/Q"))[:])
    rp_s = np.asarray(open_zarr(str(out_spill / "fields.zarr/phase"))[:])
    assert np.array_equal(rb, rb_s)
    assert np.allclose(rq.astype(np.float32), rq_s.astype(np.float32), atol=1e-3)
    assert np.allclose(rp, rp_s, atol=1e-4)

    # 8) Stage-2 resume re-run from kept scratch works without re-running Stage 1
    summary_res = IV.run_volume_inference(
        volume=str(zpath),
        out_dir=out_ram,
        volume_scale=0,
        side=32,
        overlap=8,
        chunk_size=32,
        q_phase_half_res=False,
        phase_dtype="float16",
        resume_from_stage2=True,
        keep_scratch=False,
    )
    assert not (out_ram / "scratch").exists()
    rp_f16 = np.asarray(open_zarr(str(out_ram / "fields.zarr/phase"))[:])
    assert rp_f16.dtype == np.float16
    assert np.allclose(rp_f16[fg].astype(np.float32), rp[fg], atol=2e-2)


def test_infer_volume_default_half_res_q_int8_and_phase(tmp_path):
    """Verify default mode: band @ full res uint8, Q @ half res int8, phase @ half res float32 + spill parity."""
    vol_shape = (55, 57, 59)
    half_shape = tuple((v + 1) // 2 for v in vol_shape)
    zpath, ct, fg, phi_true, band_true, Q_true = _make_synthetic_zarr_volume(tmp_path, vol_shape)

    out_half = tmp_path / "out_half"
    model = _AnalyticScrollModel(ct, phi_true, band_true, Q_true)
    summary = IV.run_volume_inference(
        volume=str(zpath),
        out_dir=out_half,
        model_override=model,
        volume_scale=0,
        side=32,
        overlap=8,
        chunk_size=16,
        gpus=None,
        batch_size=2,
        emit_tifxyz=False,
        max_ram_chunks=2,  # exercise spilling at half-res too!
        overwrite=True,
    )
    assert summary["q_phase_half_res"] is True
    assert tuple(summary["q_phase_shape"]) == half_shape

    rb = np.asarray(open_zarr(str(out_half / "fields.zarr/band"))[:])
    rq = np.asarray(open_zarr(str(out_half / "fields.zarr/Q"))[:])
    rp = np.asarray(open_zarr(str(out_half / "fields.zarr/phase"))[:])
    assert rb.shape == vol_shape and rb.dtype == np.uint8
    assert rq.shape == (5, *half_shape) and rq.dtype == np.int8
    assert rp.shape == half_shape and rp.dtype == np.float32

    # Check interior foreground voxels on half-res grid (2x2x2 interior of cylinder)
    fg_pad = np.pad(fg, [(0, v % 2) for v in vol_shape])
    fg_half = fg_pad.reshape(half_shape[0], 2, half_shape[1], 2, half_shape[2], 2).any(axis=(1, 3, 5))
    fg_half_all = fg_pad.reshape(half_shape[0], 2, half_shape[1], 2, half_shape[2], 2).all(axis=(1, 3, 5))
    assert not (rq[:, ~fg_half] != 0).any()
    assert not (rp[~fg_half] != 0).any()

    # Check Q int8 accuracy against box-averaged ground-truth Q on interior half-res voxels
    q_pad = np.pad(Q_true, [(0, 0)] + [(0, v % 2) for v in vol_shape], mode="edge")
    q_half_true = q_pad.reshape(5, half_shape[0], 2, half_shape[1], 2, half_shape[2], 2).mean(axis=(2, 4, 6))
    q_dec = rq.astype(np.float32) / 127.0
    assert float(np.abs(q_dec[:, fg_half_all] - q_half_true[:, fg_half_all]).max()) < 0.02

    # Check synced half-res phase accuracy against box-averaged ground-truth phase (zero seam jumps!)
    p_pad = np.pad(phi_true, [(0, v % 2) for v in vol_shape], mode="edge")
    p_half_true = p_pad.reshape(half_shape[0], 2, half_shape[1], 2, half_shape[2], 2).mean(axis=(1, 3, 5))
    p_i = rp[fg_half_all]
    t_i = p_half_true[fg_half_all]
    g_sign = 1.0 if float(np.corrcoef(p_i, t_i)[0, 1]) >= 0.0 else -1.0
    diff = g_sign * p_i - t_i
    resid = np.abs(diff - float(np.median(diff)))
    assert float(resid.max()) < 0.03, f"Half-res phase seam jump: {resid.max()}"


def test_infer_volume_real_atlas_v14_ckpt_and_int8_q(tmp_path):
    """Smoke test loading a real AtlasV9Model (v14 plane_axial_g3) checkpoint and writing int8 Q."""
    vol_shape = (32, 32, 32)
    zpath, ct, fg, _, _, _ = _make_synthetic_zarr_volume(tmp_path, vol_shape)

    net = AtlasV9Model(init_backbone="none", pooled_phasor_grid=8, vit_attention_mode="plane_axial_g3")
    ckpt_path = tmp_path / "v14_g3_test.pt"
    torch.save(
        {
            "step": 100,
            "cfg": {
                "side": 32,
                "pooled_phasor_grid": 8,
                "pooled_phasor_max_turns": 0.55,
                "vit_attention_mode": "plane_axial_g3",
                "channels_last_3d": False,
            },
            "ema_model": net.state_dict(),
        },
        ckpt_path,
    )

    out_dir = tmp_path / "out_v14"
    summary = IV.run_volume_inference(
        volume=str(zpath),
        out_dir=out_dir,
        ckpt=ckpt_path,
        volume_scale=0,
        side=32,
        overlap=8,
        chunk_size=32,
        q_dtype="int8",
        phase_dtype="float32",
        gpus=None,
        batch_size=1,
        emit_tifxyz=False,
        overwrite=True,
    )
    assert summary["stage1"][0]["inferred"] == 1
    rq = np.asarray(open_zarr(str(out_dir / "fields.zarr/Q"))[:])
    half_shape = tuple((v + 1) // 2 for v in vol_shape)
    assert rq.dtype == np.int8 and rq.shape == (5, *half_shape)
    fg_half = fg.reshape(half_shape[0], 2, half_shape[1], 2, half_shape[2], 2).any(axis=(1, 3, 5))
    assert not (rq[:, ~fg_half] != 0).any()


def test_mst_robust_graph_solver_converges_on_large_span():
    """Verify MST-initialized sparse IRLS converges cleanly on a large 3D grid spanning >100 wraps."""
    from vesuvius.neural_tracing.winding_models._robust_graph_solver import solve_robust_graph_offsets

    # 30 x 12 x 12 = 4,320 nodes with true offsets spanning 120 wraps + 1% outlier edges
    gz, gy, gx = 30, 12, 12
    n = gz * gy * gx
    zz, yy, xx = np.meshgrid(np.arange(gz), np.arange(gy), np.arange(gx), indexing="ij")
    true_off = (3.0 * zz + 2.5 * yy - 1.5 * xx).reshape(-1).astype(np.float64)

    eu, ev, ed, ew = [], [], [], []
    idx = np.arange(n).reshape(gz, gy, gx)
    for a, b in (
        (idx[:-1].ravel(), idx[1:].ravel()),
        (idx[:, :-1].ravel(), idx[:, 1:].ravel()),
        (idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()),
    ):
        eu.append(a)
        ev.append(b)
        ed.append(true_off[b] - true_off[a])
        ew.append(np.full_like(a, 100.0, dtype=np.float64))
    eu = np.concatenate(eu)
    ev = np.concatenate(ev)
    ed = np.concatenate(ed)
    ew = np.concatenate(ew)
    # Corrupt 1% of edges with +10 wrap outliers (low weight so MST avoids them)
    rng = np.random.default_rng(7)
    bad = rng.random(len(ed)) < 0.01
    ed[bad] += 10.0
    ew[bad] = 10.0

    solved, _, residual, _ = solve_robust_graph_offsets(
        np.zeros(n), eu, ev, ed, ew,
        iterations=6, huber=0.25, prior_weight=1e-7, max_correction=1e4, init_from_mst=True,
    )
    err = (solved - true_off)
    err -= float(np.median(err))
    assert float(np.abs(err).max()) < 0.05
    assert float(np.median(np.abs(residual[~bad]))) < 1e-3


def test_estimate_umbilicus_curve_from_q_zarr_curving_scroll_vs_flat(tmp_path):
    """Verify coarse-to-fine Q-normal ray intersection tracks a curving 3D umbilicus and skips flat slabs."""
    d, h, w = 8, 96, 96
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    q_arr = np.zeros((5, d, h, w), dtype=np.int8)
    b_arr = np.zeros((d, h, w), dtype=np.uint8)

    true_y = np.linspace(38.0, 58.0, d)
    true_x = np.linspace(54.0, 42.0, d)
    for z in range(d):
        dy = yy - true_y[z]
        dx = xx - true_x[z]
        r = np.hypot(dy, dx)
        ny = dy / np.maximum(r, 1e-4)
        nx = dx / np.maximum(r, 1e-4)
        # Traceless Q = n n^T - I/3 for in-plane normal (0, ny, nx)
        q_arr[0, z] = np.rint((-1.0 / 3.0) * 127.0).astype(np.int8)
        q_arr[1, z] = np.rint((ny * ny - 1.0 / 3.0) * 127.0).astype(np.int8)
        q_arr[4, z] = np.rint((ny * nx) * 127.0).astype(np.int8)
        ring = (r >= 6.0) & (r <= 34.0)
        b_arr[z, ring] = 200

    q_path = tmp_path / "Q.zarr"
    b_path = tmp_path / "band.zarr"
    zq = ZarrWriter.create(str(q_path), shape=q_arr.shape, chunks=q_arr.shape, dtype="int8", version=2, overwrite=True)
    zq[:] = q_arr
    zb = ZarrWriter.create(str(b_path), shape=b_arr.shape, chunks=b_arr.shape, dtype="uint8", version=2, overwrite=True)
    zb[:] = b_arr

    curve = IV.estimate_umbilicus_curve_from_q_zarr(q_path, b_path, q_half_res=False, n_samples=d, threads=1)
    assert curve is not None and len(curve) == d
    for z, (cz, cy, cx) in enumerate(curve):
        assert abs(cy - true_y[z]) < 2.0 and abs(cx - true_x[z]) < 2.0

    # Flat parallel sheets (constant normal along Y) must return None (no bogus branch cut)
    q_flat = np.zeros_like(q_arr)
    q_flat[0] = int(round((-1.0 / 3.0) * 127.0))
    q_flat[1] = int(round((2.0 / 3.0) * 127.0))
    qf_path = tmp_path / "Q_flat.zarr"
    zqf = ZarrWriter.create(str(qf_path), shape=q_flat.shape, chunks=q_flat.shape, dtype="int8", version=2, overwrite=True)
    zqf[:] = q_flat
    assert IV.estimate_umbilicus_curve_from_q_zarr(qf_path, b_path, q_half_res=False, n_samples=d, threads=1) is None


def test_sheet_graph_sync_3side_monodromy_and_convex_solver():
    """Verify 3-side branch extraction, overlap purity gating, and exact convex Min-Cut solve."""
    from vesuvius.neural_tracing.winding_models.atlas_surface import sheet_graph_sync as SGS

    # 1) Synthetic 3D spiral with known +1 monodromy around (uy=32, ux=32)
    d, h, w = 16, 64, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dy, dx = yy - 32.0, xx - 32.0
    r = np.hypot(dy, dx)
    theta = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)  # 0 at +x bot (side=2), 2pi at +x top (side=1)
    # Inward-increasing spiral: u = -r/6 + theta/(2*pi) -> continuous across +x cut ONLY mod 1;
    # wait: locally continuous across +x cut in a single tile means u_tile has NO cut jump,
    # e.g. radial rings -r/6 + 0.0 -> same k on side=1 and side=2, cut edge enforces W(top)-W(bot)=+1.
    u_tile = np.broadcast_to((-r / 6.0)[None, :, :], (d, h, w)).copy()
    qa = np.ones((d, h, w), dtype=np.float32)
    fg = np.broadcast_to(((r >= 9.0) & (r <= 27.0))[None, :, :], (d, h, w)).copy()
    sd = np.zeros((d, h, w), dtype=np.uint8)
    sd[:, :32, 32:] = 1
    sd[:, 32:, 32:] = 2

    nid, lnid, ledges = SGS.extract_tile_sheet_branches(u_tile, qa, fg, sd)
    assert lnid == 9  # 3 full wraps (-2, -3, -4) x 3 sides (0, 1, 2)
    types = {e[4] for e in ledges}
    assert types == {0, 1, 2}, f"Expected side0(0), wrap-step(1), and cut(2) edges, got {types}"
    # Every cut edge must enforce d=+1 and every side0 seam must enforce d=0
    assert all(e[2] == 1 for e in ledges if e[4] == 2)
    assert all(e[2] == 0 for e in ledges if e[4] == 0)

    # 2) Overlap sheet matching rejects impure cross-wrap welds and matches identical sheets cleanly
    edges_ov = SGS.match_tile_overlap_sheets(nid, u_tile, qa, 0, nid, u_tile + 3.0, qa, lnid, is_z_overlap=True)
    assert len(edges_ov) == lnid
    for u_e, v_e, ew, ci in edges_ov:
        assert v_e - u_e == lnid
        assert ew > 0.0 and ci >= 12

    # 3) Convex solver recovers exact integer ladder + rejects a corrupted fiber star outlier
    n_sh = 6
    nm_u = np.arange(0, n_sh - 1, dtype=np.int32)
    nm_v = np.arange(1, n_sh, dtype=np.int32)
    nm_d = np.ones(n_sh - 1, dtype=np.int32)
    nm_w = np.full(n_sh - 1, 120.0, dtype=np.float64)
    # Corrupted fiber star tries to pull node 0 and node 4 to the same winding!
    fib_u = np.array([n_sh, n_sh], dtype=np.int32)
    fib_v = np.array([0, 4], dtype=np.int32)
    fib_d = np.array([0, 0], dtype=np.int32)
    fib_w = np.array([60.0, 60.0], dtype=np.float64)
    fib_own = np.array([0, 0], dtype=np.int32)
    empty_i = np.zeros(0, dtype=np.int32)
    empty_f = np.zeros(0, dtype=np.float64)

    W_n, fib_drop, stats = SGS.solve_convex_sheet_graph(
        n_sh, empty_i, empty_i, empty_f, empty_i, empty_i, empty_i, empty_f,
        empty_i, empty_i, empty_i, empty_f, nm_u, nm_v, nm_d, nm_w,
        n_fib=1, fib_u=fib_u, fib_v=fib_v, fib_d=fib_d, fib_w=fib_w, fib_owner=fib_own,
        verbose=False,
    )
    assert np.all(np.diff(W_n) == 1), f"Expected exact +1 ladder, got {W_n}"
    assert bool(fib_drop[0]) is True
    assert stats["intra_merge_pct"] == 0.0 and stats["intra_inv_count"] == 0


def test_diffeo_phase_sync_stencil_kernels_cpu_and_triton():
    """Verify exact equivalence of diffeo_phase_sync stencil kernels on CPU (and Triton CUDA if available)."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface import diffeo_phase_sync as DPS

    torch.manual_seed(42)
    D, H, W = 4, 24, 28
    v = torch.randn(D, H, W, dtype=torch.float32)
    wz = torch.rand(D - 1, H, W, dtype=torch.float32)
    wy = torch.rand(D, H - 1, W, dtype=torch.float32)
    wx = torch.rand(D, H, W - 1, dtype=torch.float32)
    diag = torch.rand(D, H, W, dtype=torch.float32) + 0.1
    dth_y = (torch.rand(D, H - 1, W) - 0.5) * 0.1
    dth_x = (torch.rand(D, H, W - 1) - 0.5) * 0.1
    mask = (torch.rand(D, H, W) > 0.3).to(torch.uint8)
    int8 = torch.zeros((D, H, W), dtype=torch.uint8)
    int8[:, 1:-1, 1:-1] = 1

    # Always exercise CPU fallback path
    out3_cpu = DPS.lap3d_mv(v, wz, wy, wx, diag, rho=12.0)
    out2_cpu = DPS.lap2d_mv_batch(v, wy, wx, diag)
    psi_cpu = v.clone()
    DPS.rb_sor_batch_step(psi_cpu, dth_y, dth_x, mask, 1.6, 0)
    DPS.rb_sor_batch_step(psi_cpu, dth_y, dth_x, mask, 1.6, 1)
    ext_cpu = DPS.extrema8_batch(psi_cpu, dth_y, dth_x, int8, 1e-5)

    assert out3_cpu.shape == (D, H, W) and torch.isfinite(out3_cpu).all()
    assert out2_cpu.shape == (D, H, W) and torch.isfinite(out2_cpu).all()
    assert ext_cpu.dtype == torch.uint8

    # When CUDA + Triton are available, assert bit-tight equivalence
    if torch.cuda.is_available() and DPS._HAS_TRITON:
        dev = torch.device("cuda")
        out3_gpu = DPS.lap3d_mv(v.to(dev), wz.to(dev), wy.to(dev), wx.to(dev), diag.to(dev), rho=12.0).cpu()
        out2_gpu = DPS.lap2d_mv_batch(v.to(dev), wy.to(dev), wx.to(dev), diag.to(dev)).cpu()
        assert float((out3_gpu - out3_cpu).abs().max()) < 5e-5
        assert float((out2_gpu - out2_cpu).abs().max()) < 5e-5
        psi_gpu = v.to(dev).clone()
        DPS.rb_sor_batch_step(psi_gpu, dth_y.to(dev), dth_x.to(dev), mask.to(dev), 1.6, 0)
        DPS.rb_sor_batch_step(psi_gpu, dth_y.to(dev), dth_x.to(dev), mask.to(dev), 1.6, 1)
        assert float((psi_gpu.cpu() - psi_cpu).abs().max()) < 5e-5
        ext_gpu = DPS.extrema8_batch(psi_gpu, dth_y.to(dev), dth_x.to(dev), int8.to(dev), 1e-5).cpu()
        assert int((ext_gpu != ext_cpu).sum()) == 0


def test_diffeo_phase_sync_3d_synthetic_scroll_and_chaining():
    """Verify solve_diffeo_slab_3d recovers exact monotone wraps across an air void and chains cleanly."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface import diffeo_phase_sync as DPS

    Dz, H, W = 4, 64, 64
    uy, ux = 32.0, 32.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot(yy - uy, xx - ux)
    # Inward-increasing spiral with exact +1 CCW monodromy: P_true = (30 - r)/4 - theta_ccw
    th_ccw = (np.mod(np.arctan2(uy - yy, xx - ux), 2.0 * np.pi) / (2.0 * np.pi)).astype(np.float32)
    P_true = np.empty((Dz, H, W), dtype=np.float32)
    for k in range(Dz):
        P_true[k] = (30.0 - r) / 4.0 - th_ccw + 0.05 * float(k)

    fg3 = np.broadcast_to(((r >= 18.0) & (r <= 30.0))[None], (Dz, H, W)).copy()
    phi3 = (((P_true + 0.5) % 1.0) - 0.5).astype(np.float32)
    coh3 = np.full((Dz, H, W), 0.95, dtype=np.float32)
    qa3 = np.full((Dz, H, W), 0.90, dtype=np.float32)
    # Carve an interior air void (low coherence & low qa) inside one quadrant
    air = (r >= 22.0) & (r <= 26.0) & (yy < uy - 3.0) & (xx < ux - 3.0)
    coh3[:, air] = 0.15
    qa3[:, air] = 0.20
    phi3[:, air] = 0.0

    umb = np.array([[0.0, uy * 2.0, ux * 2.0], [200.0, uy * 2.0, ux * 2.0]], dtype=np.float64)
    z_g1 = np.arange(10, 10 + Dz, dtype=np.int32)
    dev = torch.device("cpu")

    P1, psi1, _, st1 = DPS.solve_diffeo_slab_3d(
        phi3, coh3, qa3, fg3, z_g1, 0, 0, umb,
        device=dev, admm_iters=16, polish_iters=10, verbose=False,
    )
    assert st1["mono_pap_pct"] >= 99.0
    assert st1["mono_all_pct"] >= 98.0
    fg_ok = P1 > 0.0
    assert fg_ok.any() and float(P1[fg_ok].min()) >= 10.0
    pap = fg_ok & (~air[None])
    err = P1[pap] - P_true[pap]
    err = np.abs(err - np.median(err))
    assert float(np.median(err)) < 0.06

    # Verify chained overlap slab matches P1 on overlap slices!
    z_g2 = np.arange(10 + Dz - 2, 10 + 2 * Dz - 2, dtype=np.int32)
    P_true2 = np.empty((Dz, H, W), dtype=np.float32)
    for k in range(Dz):
        P_true2[k] = (30.0 - r) / 4.0 - th_ccw + 0.05 * float(k + Dz - 2)
    phi3_2 = (((P_true2 + 0.5) % 1.0) - 0.5).astype(np.float32)
    phi3_2[:, air] = 0.0
    P2, _, _, st2 = DPS.solve_diffeo_slab_3d(
        phi3_2, coh3, qa3, fg3, z_g2, 0, 0, umb,
        device=dev, overlap_psi=psi1[-2:].copy(), overlap_slices=slice(0, 2),
        admm_iters=14, polish_iters=10, verbose=False,
    )
    assert st2["mono_pap_pct"] >= 99.0
    m_ov = (P1[-2:] > 0.0) & (P2[:2] > 0.0)
    assert float(np.median(np.abs(P1[-2:][m_ov] - P2[:2][m_ov]))) < 0.05


def test_normalize_ct_and_infer_training_parity(tmp_path):
    """Verify vc_reader CT normalization is consistent across training, inference, uint8/uint16, and checkpoints."""
    rng = np.random.default_rng(1234)
    ct_u8 = rng.integers(20, 220, size=(2, 32, 32, 32), dtype=np.uint8)
    ct_u8[0, :, :, :16] = 0  # 50% exterior zero mask on sample 0
    ct_u16 = ct_u8.astype(np.uint16) * np.uint16(257)  # exact linear uint16 scaling

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        t_u8 = torch.from_numpy(ct_u8).to(dev)
        t_u16 = torch.from_numpy(ct_u16).to(dev)
        n_u8 = normalize_ct(t_u8, mode="zscore_nonzero")
        n_u16 = normalize_ct(t_u16, mode="zscore_nonzero")
        assert n_u8.shape == (2, 1, 32, 32, 32)
        assert n_u8.dtype == torch.float32
        assert n_u8.device.type == dev.type
        # Exact zero-padding preservation and unit stats over foreground
        fg0 = t_u8[0] > 0
        assert float(n_u8[0, 0][~fg0].abs().max()) == 0.0
        assert abs(float(n_u8[0, 0][fg0].mean())) < 1e-4
        assert abs(float(n_u8[0, 0][fg0].std(unbiased=False)) - 1.0) < 1e-4
        # Exact uint8 <-> uint16 scale invariance
        assert float((n_u8 - n_u16).abs().max()) < 1e-4

        # Verify masked/all-voxel modes also run cleanly
        n_all = normalize_ct(t_u8, mode="zscore")
        n_msk = normalize_ct(t_u8, mode="zscore_masked")
        assert abs(float(n_all[0, 0].mean())) < 1e-4
        assert float(n_msk[0, 0][~fg0].mean()) < -1.0

    # End-to-end training vs infer_volume.predict_tile_batch exact parity (uint8 AND uint16)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = AtlasV9Model(
        init_backbone="none",
        pooled_phasor_grid=4,
        vit_attention_mode="full",
        ct_norm=DEFAULT_CT_NORM,
    ).to(dev).eval()
    with torch.no_grad():
        train_out = net(torch.from_numpy(ct_u8).to(dev))
    inf_u8 = IV.predict_tile_batch(net, ct_u8, dev, use_bf16=False, q_half_res=False, emit_tifxyz=True)
    inf_u16 = IV.predict_tile_batch(net, ct_u16, dev, use_bf16=False, q_half_res=False, emit_tifxyz=True)

    train_band_u8 = np.clip(np.rint(train_out["band"].float().sigmoid()[:, 0].cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(inf_u8["band_u8"], train_band_u8)
    np.testing.assert_allclose(inf_u8["Q"], train_out["Q"].float().cpu().numpy(), atol=1e-5)
    np.testing.assert_allclose(inf_u8["Q"], inf_u16["Q"], atol=1e-4)
    np.testing.assert_allclose(inf_u8["phi_96"], inf_u16["phi_96"], atol=1e-4)

    # Checkpoint cfg ct_norm roundtrip + legacy checkpoint fallback ("zscore")
    ckpt_new = tmp_path / "new.pt"
    torch.save({"step": 10, "cfg": {"pooled_phasor_grid": 4, "ct_norm": "zscore_nonzero"}, "ema_model": net.state_dict()}, ckpt_new)
    loaded_new, meta_new = IV.load_atlas_checkpoint(ckpt_new, torch.device("cpu"))
    assert loaded_new.ct_norm == "zscore_nonzero" and meta_new["ct_norm"] == "zscore_nonzero"

    ckpt_legacy = tmp_path / "legacy.pt"
    torch.save({"step": 25000, "cfg": {"pooled_phasor_grid": 4}, "ema_model": net.state_dict()}, ckpt_legacy)
    loaded_old, meta_old = IV.load_atlas_checkpoint(ckpt_legacy, torch.device("cpu"))
    assert loaded_old.ct_norm == "zscore" and meta_old["ct_norm"] == "zscore"
    loaded_ovr, meta_ovr = IV.load_atlas_checkpoint(ckpt_legacy, torch.device("cpu"), ct_norm_override="zscore_nonzero")
    assert loaded_ovr.ct_norm == "zscore_nonzero" and meta_ovr["ct_norm"] == "zscore_nonzero"






class _GreyPhaseModel(nn.Module):
    """Reads the phase off the grey values: where the scan is a ramp, the phase is a plane at every scan scale.

    `passes` holds `(sign, offset, jump)` of each forward pass in turn, a jump puts the window one sheet on beyond its first third.
    """

    def __init__(self, *passes: tuple[float, float, float], grey_per_sheet: float = 16.0):
        super().__init__()
        self.passes = passes
        self.grey_per_sheet = grey_per_sheet
        self.inputs: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        sign, offset, jump = self.passes[len(self.inputs) % len(self.passes)]
        self.inputs.append(x.clone())
        v = x.float()
        phi = torch.nn.functional.avg_pool3d(v, 2) / self.grey_per_sheet
        phi[..., phi.shape[-1] // 3 :] += jump
        phi = sign * phi + offset
        return {
            "band": torch.where(v > 0, 4.0, -4.0),
            "Q": torch.zeros(len(v), 5, *v.shape[2:]),
            "base_96": phi,
            "phasor_delta_96": torch.zeros_like(phi),
            "phi_192": torch.nn.functional.interpolate(phi, scale_factor=2, mode="trilinear", align_corners=False),
        }


def _ramp(n: int, dtype=np.uint8) -> np.ndarray:
    z, y, x = np.meshgrid(*[np.arange(n)] * 3, indexing="ij")
    return (60 + z + 2 * y - x).astype(dtype)


def _half(v: np.ndarray) -> np.ndarray:
    n = v.shape[0] // 2
    return v.astype(np.float32).reshape(n, 2, n, 2, n, 2).mean(axis=(1, 3, 5))


def _window_positions(side: int, seen: int, scale: float) -> np.ndarray:
    return (seen - 1) / 2 + (np.arange(side) - (side - 1) / 2) / scale


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("scale", [0.85, 0.75])
def test_scan_scale_brings_a_plane_back_onto_the_tile(scale, dtype):
    """The window holds the scan at the scale asked for, and the phase read there lands on the tile's own grid."""
    side = 32
    view = IV.make_scan_scale(side, scale, torch.device("cpu"))
    piece = _ramp(view.seen, dtype)
    m = (view.seen - side) // 2
    plane = torch.from_numpy(_half(piece[m:-m, m:-m, m:-m]) / 16.0)

    model = _GreyPhaseModel((-1.0, 3.0, 0.0))
    phi = IV.read_at_scan_scale(model, torch.from_numpy(piece)[None], view)[0]

    window = model.inputs[0]
    assert window.shape == (1, 1, side, side, side)
    assert window.dtype == (torch.uint8 if dtype == np.uint8 else torch.float32)
    at = _window_positions(side, view.seen, scale)
    assert np.abs(window[0, 0].numpy() - (60 + at[:, None, None] + 2 * at[:, None] - at)).max() < 1.0

    assert float((phi - (3.0 - plane)).abs().max()) < 0.05
    laid = IV._lay_on(phi, plane, torch.ones_like(plane, dtype=torch.bool))
    assert float((laid - plane).abs().max()) < 0.05


@pytest.mark.parametrize("jumping", [0, 1, 2])
def test_middle_of_three_readings_drops_the_jump_of_one(jumping):
    side, cpu = 32, torch.device("cpu")
    views = [IV.make_scan_scale(side, s, cpu) for s in (0.85, 0.75)]
    piece = _ramp(views[1].seen)
    m = (views[1].seen - side) // 2
    tile = piece[m:-m, m:-m, m:-m]
    plane = _half(tile) / 16.0

    passes = [(1.0, 0.0, 0.0), (-1.0, 3.0, 0.0), (1.0, -5.0, 0.0)]
    passes[jumping] = (*passes[jumping][:2], 1.0)
    model = _GreyPhaseModel(*passes)
    plain = IV.predict_tile_batch(model, tile[None], cpu)
    out = IV.middle_phase_of_scan_scales(model, piece[None], views, plain, cpu)

    assert (np.ptp(plain["phi_96"][0] - plane) > 0.9) == (jumping == 0)
    assert np.ptp(out["phi_96"][0] - plane) < 0.1
    # The phase tifxyz surfaces are cut from is the same one
    assert np.abs(_half(out["phi_192_f16"][0]) - out["phi_96"][0]).max() < 0.1
    # The reading that jumps is laid on by its larger part, so it is the other part where the readings are a sheet apart
    assert out["spread_96_u8"][0][..., :2].min() > 240
    assert out["spread_96_u8"][0][..., -5:].max() < 26


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_resized_window_keeps_the_mask(dtype):
    side, scale = 32, 0.8  # no window voxel lies half way between two scan voxels here
    view = IV.make_scan_scale(side, scale, torch.device("cpu"))
    rng = np.random.default_rng(3)
    piece = rng.integers(1, 256, size=(view.seen,) * 3).astype(dtype)  # hard contrast, so the splines swing below 0
    if dtype == np.float32:
        piece /= 255.0
    piece[:7] = 0
    piece[20:23, 18:21] = 0
    piece[rng.random(piece.shape) < 0.05] = 0

    window = IV._resize_to_window(torch.from_numpy(piece)[None], view)[0].numpy()
    near = np.rint(_window_positions(side, view.seen, scale)).astype(int)
    np.testing.assert_array_equal(window > 0, piece[np.ix_(near, near, near)] > 0)


def _write_ramp_volume(root: Path) -> tuple[Path, np.ndarray]:
    """A ramp in a round scan with a hole in it. Tiles of 32 all lie at the rim of its 48 voxels."""
    ct = _ramp(48)
    y, x = np.ogrid[:48, :48]
    ct[:, (y - 23.5) ** 2 + (x - 23.5) ** 2 > 23.0**2] = 0
    ct[20:26, 20:26, 20:26] = 0
    create_group(root / "ramp.zarr", attrs={"multiscales": [{"datasets": [{"path": "0"}]}]}, version=2, overwrite=True)
    zw = ZarrWriter.create(root / "ramp.zarr/0", shape=ct.shape, chunks=(32, 32, 32), dtype="uint8", version=2, overwrite=True)
    zw[:] = ct
    return root / "ramp.zarr", ct


def _infer_ramp(volume: Path, out: Path, model: nn.Module | None, **kwargs) -> np.ndarray:
    IV.run_volume_inference(
        volume=str(volume), out_dir=out, model_override=model, volume_scale=0, side=32, overlap=8, chunk_size=16,
        batch_size=2, emit_tifxyz=False, overwrite=True, **kwargs,
    )
    return np.asarray(open_zarr(str(out / "fields.zarr/phase"))[:])


def _field_bytes(out: Path, field: str = "") -> dict[str, bytes]:
    root = out / "fields.zarr" / field
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_read_ct_piece_is_zero_outside_the_volume(tmp_path):
    volume, ct = _write_ramp_volume(tmp_path)
    reader = open_zarr(str(volume), level=0)
    for margin in (0, 6):
        padded = np.pad(ct, [(margin, margin + 32)] * 3)
        for origin in np.ndindex(3, 3, 3):
            o = [16 * v for v in origin]
            want = padded[tuple(slice(v, v + 32 + 2 * margin) for v in o)]
            np.testing.assert_array_equal(IV._read_ct_piece(reader, tuple(o), 32, margin), want)


def test_no_scan_scales_is_one_plain_reading_per_tile(tmp_path):
    volume, ct = _write_ramp_volume(tmp_path)
    model = _GreyPhaseModel((1.0, 0.0, 0.0))
    _infer_ramp(volume, tmp_path / "today", model)
    _infer_ramp(volume, tmp_path / "empty", _GreyPhaseModel((1.0, 0.0, 0.0)), scan_scales=())

    specs = IV.build_tile_specs(ct.shape, (0, 0, 0, *ct.shape), side=32, stride=24, chunk_size=16)
    tiles = np.stack([ct[tuple(slice(o, o + 32) for o in sp.origin_zyx)] for sp in specs])
    np.testing.assert_array_equal(torch.cat(model.inputs)[:, 0].numpy(), tiles)
    assert _field_bytes(tmp_path / "today") == _field_bytes(tmp_path / "empty")
    assert "scan_scales" not in json.loads(_field_bytes(tmp_path / "today")[".zattrs"])


def test_scan_scales_end_to_end_mend_the_phase_and_nothing_else(tmp_path):
    volume, ct = _write_ramp_volume(tmp_path)
    plain = _infer_ramp(volume, tmp_path / "plain", _GreyPhaseModel((1.0, 0.0, 1.0)))
    model = _GreyPhaseModel((1.0, 0.0, 1.0), (-1.0, 3.0, 0.0), (1.0, -5.0, 0.0))
    phase = _infer_ramp(volume, tmp_path / "scales", model, scan_scales=(0.85, 0.75))

    # Cells at least three away from the mask and from the rim of the volume, where the ramp ends
    inside = np.zeros((24, 24, 24), dtype=bool)
    inside[3:-3, 3:-3, 3:-3] = [
        [[(ct[2 * z : 2 * z + 14, 2 * y : 2 * y + 14, 2 * x : 2 * x + 14] > 0).all() for x in range(18)] for y in range(18)]
        for z in range(18)
    ]
    assert inside.sum() > 500
    plane = _half(ct) / 16.0

    def off(phi: np.ndarray) -> float:
        return min(float(np.ptp((sign * phi - plane)[inside])) for sign in (1.0, -1.0))

    assert off(plain) > 0.9
    assert off(phase) < 0.1

    assert not phase[_half(ct) == 0].any()
    for field in ("band", "Q"):
        assert _field_bytes(tmp_path / "plain", field) == _field_bytes(tmp_path / "scales", field)
    assert not (tmp_path / "plain/fields.zarr/spread").exists()
    spread = np.asarray(open_zarr(str(tmp_path / "scales/fields.zarr/spread"))[:])
    assert spread.shape == phase.shape and spread.dtype == np.uint8
    assert not spread[_half(ct) == 0].any()
    assert spread[inside].max() > 200
    calm = _GreyPhaseModel((1.0, 0.0, 0.0), (-1.0, 3.0, 0.0), (1.0, -5.0, 0.0))
    _infer_ramp(volume, tmp_path / "calm", calm, scan_scales=(0.85, 0.75))
    assert np.asarray(open_zarr(str(tmp_path / "calm/fields.zarr/spread"))[:])[inside].max() < 26
    # One shape and dtype for every pass, so `--compile` compiles once
    assert len(model.inputs) == 3 * 4
    assert {(tuple(x.shape), x.dtype, x.is_contiguous()) for x in model.inputs} == {((2, 1, 32, 32, 32), torch.uint8, True)}


def test_resume_refuses_tiles_read_at_other_scan_scales(tmp_path):
    volume, _ = _write_ramp_volume(tmp_path)
    out = tmp_path / "out"
    phase = _infer_ramp(volume, out, _GreyPhaseModel((1.0, 0.0, 0.0)), scan_scales=(0.85, 0.75), keep_scratch=True)
    before = _field_bytes(out)
    for other in ((), (0.9, 0.8)):
        with pytest.raises(ValueError, match="scan_scales"):
            _infer_ramp(volume, out, None, scan_scales=other, resume_from_stage2=True, keep_scratch=True)
        assert _field_bytes(out) == before
    again = _infer_ramp(volume, out, None, scan_scales=(0.75, 0.85), resume_from_stage2=True, keep_scratch=True)
    np.testing.assert_array_equal(again, phase)


def test_scan_scales_option(tmp_path, monkeypatch):
    for bad in ((0.85,), (0.85, 0.85), (1.0, 0.8), (0.75, 0.4)):
        with pytest.raises(ValueError, match="scan_scales"):
            IV.run_volume_inference(volume="none", out_dir=tmp_path, ckpt="none", scan_scales=bad)
    seen: dict = {}
    monkeypatch.setattr(IV, "run_volume_inference", lambda **kwargs: seen.update(kwargs))
    args = ["--volume", "v.zarr", "--ckpt", "c.pt", "--out", "o"]
    IV.main(args)
    assert seen["scan_scales"] == ()
    IV.main([*args, "--scan-scales", "0.85,0.75"])
    assert seen["scan_scales"] == (0.85, 0.75)
