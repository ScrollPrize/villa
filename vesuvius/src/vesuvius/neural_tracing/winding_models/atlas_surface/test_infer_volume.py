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
from vesuvius.neural_tracing.winding_models.atlas_surface import sheet_graph_sync as SGS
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


def _make_synthetic_zarr_volume(root: Path, vol_shape: tuple[int, int, int], z_tilt: float = 0.0):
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
    if z_tilt:
        phi_true = (phi_true + np.float32(z_tilt) * zz).astype(np.float32)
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


def test_infer_volume_sheet_graph_phase_runs_end_to_end(tmp_path):
    """sheet_graph_phase=True with default half-res Q/phase must finish Stage 3."""
    vol_shape = (55, 57, 59)
    half_shape = tuple((v + 1) // 2 for v in vol_shape)
    zpath, ct, _fg, phi_true, band_true, Q_true = _make_synthetic_zarr_volume(
        tmp_path, vol_shape
    )

    out_sg = tmp_path / "out_sg"
    model = _AnalyticScrollModel(ct, phi_true, band_true, Q_true)
    summary = IV.run_volume_inference(
        volume=str(zpath),
        out_dir=out_sg,
        model_override=model,
        volume_scale=0,
        side=48,
        overlap=22,
        chunk_size=16,
        gpus=None,
        batch_size=2,
        emit_tifxyz=False,
        sheet_graph_phase=True,
        overwrite=True,
    )
    assert summary["q_phase_half_res"] is True
    rp = np.asarray(open_zarr(str(out_sg / "fields.zarr/phase"))[:])
    assert rp.shape == half_shape and rp.dtype == np.float32
    # Stage 3 is the only writer of the phase zarr (created with fill 0.0).
    assert np.isfinite(rp).all() and np.count_nonzero(rp) > 0


@pytest.mark.parametrize(
    "vol_shape,bbox",
    [
        ((56, 58, 60), (20, 0, 0, 56, 58, 60)),  # even sizes, Z box thinner than a tile
        ((55, 57, 59), (20, 0, 0, 55, 57, 59)),  # odd sizes, same clip
        ((56, 58, 60), (54, 0, 0, 56, 58, 60)),  # two voxels at the scan end: the thinnest tiles
        ((55, 57, 59), (54, 0, 0, 55, 57, 59)),  # one voxel at an odd scan end: only the last half-res plane
    ],
    ids=["even", "odd", "thin", "odd_end"],
)
def test_infer_volume_sheet_graph_phase_clipped_tile_matches_blender(tmp_path, vol_shape, bbox):
    """A bbox clipping the last tile must not crash Stage 3; phase covers what the blender does."""
    zpath, ct, _fg, phi_true, band_true, Q_true = _make_synthetic_zarr_volume(tmp_path, vol_shape)
    model = _AnalyticScrollModel(ct, phi_true, band_true, Q_true)
    out = {}
    for name, sg in (("bl", False), ("sg", True)):
        IV.run_volume_inference(
            volume=str(zpath),
            out_dir=tmp_path / name,
            model_override=model,
            volume_scale=0,
            side=48,
            overlap=22,
            chunk_size=16,
            gpus=None,
            batch_size=2,
            emit_tifxyz=False,
            sheet_graph_phase=sg,
            overwrite=True,
            bbox_zyx=bbox,
        )
        out[name] = np.asarray(open_zarr(str(tmp_path / name / "fields.zarr/phase"))[:])
    blend, graph = out["bl"], out["sg"]
    assert graph.shape == blend.shape and np.isfinite(graph).all()
    assert not np.any((graph != 0) & (blend == 0))
    # Stage 3 covers the grid inference allocates, the last half-res plane of an odd scan included.
    assert np.count_nonzero(graph[-1]) >= 0.95 * np.count_nonzero(blend[-1]) > 0
    assert np.count_nonzero(graph) >= 0.95 * np.count_nonzero(blend) > 0
    # Every Z plane of the clipped box, the last tile's included, carries phase.
    nb, ng = np.count_nonzero(blend, axis=(1, 2)), np.count_nonzero(graph, axis=(1, 2))
    low = np.nonzero(ng < 0.95 * nb)[0]
    assert low.size == 0, f"Z planes {low.tolist()} graph {ng[low]} blend {nb[low]}"
def test_infer_volume_sheet_graph_phase_thin_tiles_keep_integer_winding_offset(tmp_path):
    """Thin clipped tiles (66-70 band samples each) must still have their phase aligned to the ridges."""
    vol_shape, bbox = (56, 58, 60), (54, 0, 0, 56, 58, 60)
    zpath, ct, _fg, phi_true, band_true, Q_true = _make_synthetic_zarr_volume(tmp_path, vol_shape, z_tilt=0.08)
    model = _AnalyticScrollModel(ct, phi_true, band_true, Q_true)
    IV.run_volume_inference(
        volume=str(zpath), out_dir=tmp_path / "sg", model_override=model, volume_scale=0, side=48, overlap=22,
        chunk_size=16, gpus=None, batch_size=2, emit_tifxyz=False, sheet_graph_phase=True, overwrite=True,
        bbox_zyx=bbox,
    )
    graph = np.asarray(open_zarr(str(tmp_path / "sg" / "fields.zarr/phase"))[:])
    d, h, w = (v // 2 for v in vol_shape)
    phi_half = phi_true[: 2 * d, : 2 * h, : 2 * w].reshape(d, 2, h, 2, w, 2).mean(axis=(1, 3, 5))
    m = graph[:d, :h, :w] != 0
    assert m.sum() > 200
    offs = []
    for s in (1.0, -1.0):
        r = graph[:d, :h, :w][m].astype(np.float64) - s * phi_half[m]
        offs.append(float(np.median(np.abs(r - np.round(r)))))
    # Before the fix the bot measured 0.250 cycles here; the blender gives 0.0002.
    assert min(offs) < 0.02, offs


@pytest.mark.parametrize("side,overlap", [(32, 8), (48, 20)])
def test_sheet_graph_phase_refuses_overlaps_without_shared_samples_before_inference(tmp_path, side, overlap):
    """Overlaps that the 5-sample border trim eats leave gaps or no overlap edges: refuse up front."""
    zpath, ct, _fg, phi_true, band_true, Q_true = _make_synthetic_zarr_volume(tmp_path, (55, 57, 59))
    model = _AnalyticScrollModel(ct, phi_true, band_true, Q_true)
    calls = []
    model.forward = lambda x, _f=model.forward: calls.append(1) or _f(x)
    with pytest.raises(ValueError, match="sheet_graph_phase needs overlap >= 22"):
        IV.run_volume_inference(
            volume=str(zpath), out_dir=tmp_path / "sg", model_override=model, volume_scale=0, side=side,
            overlap=overlap, chunk_size=16, gpus=None, batch_size=2, emit_tifxyz=False, sheet_graph_phase=True,
            overwrite=True,
        )
    assert not calls and not (tmp_path / "sg").exists()
    # The standalone rebuild refuses the same tiling before touching its destination.
    dest = tmp_path / "phase.zarr"
    with pytest.raises(ValueError, match="sheet_graph_phase needs overlap >= 22"):
        SGS.reconstruct_sheet_graph_phase_zarr(
            [], {"signs": {}, "active_tile_ids": []}, tmp_path, None, dest, vol_shape=(55, 57, 59), side=side,
            overlap=overlap, work_dir=tmp_path / "wd",
        )
    assert not dest.exists()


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







# --- Rebuilding into an existing phase array (PORTV2) ---------------------------------------------------------


def _sheet_graph_cli_fixture(tmp_path, vol_shape, chunk_size, **infer_kw):
    """Infer (blender, scratch kept) on the analytic scroll, then stage the tiles the sheet_graph_sync CLI reads."""
    import shutil

    zpath, ct, fg, phi, band, Q = _make_synthetic_zarr_volume(tmp_path, vol_shape)
    inf = tmp_path / "inf"
    IV.run_volume_inference(
        volume=str(zpath), out_dir=inf, model_override=_AnalyticScrollModel(ct, phi, band, Q), volume_scale=0,
        side=48, overlap=22, chunk_size=chunk_size, gpus=None, batch_size=2, emit_tifxyz=False,
        sheet_graph_phase=False, overwrite=True, keep_scratch=True, **infer_kw,
    )
    shutil.copytree(inf / "scratch" / "phase_tiles", inf / "phase_tiles_saved")
    return inf


def _run_sheet_graph_cli(monkeypatch, inf, *extra):
    from vesuvius.neural_tracing.winding_models.atlas_surface import sheet_graph_sync as SGS

    monkeypatch.setattr("sys.argv", ["sheet_graph_sync", "--infer-dir", str(inf), "--work-dir", str(inf / "work"), *extra])
    SGS.main()


class _WrappedWriter:
    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __getitem__(self, key):
        return self._inner[key]

    def __setitem__(self, key, value):
        self._inner[key] = value


class _WriterThatWaitsForItsPeer(_WrappedWriter):
    """Holds a Step-5 row writer at its first write until the other row's writer arrives, so parallel rows overlap."""

    def __init__(self, inner, barrier):
        super().__init__(inner)
        self._barrier, self._waited = barrier, False

    def __setitem__(self, key, value):
        import threading

        if not self._waited:
            self._waited = True
            try:
                self._barrier.wait(timeout=5)
            except threading.BrokenBarrierError:  # rows written one at a time never meet
                pass
        self._inner[key] = value


class _WriterThatFailsOnRow(_WrappedWriter):
    """Every write that starts at plane `z0` fails as a full disk would."""

    def __init__(self, inner, z0):
        super().__init__(inner)
        self._z0 = z0

    def __setitem__(self, key, value):
        if key[0].start == self._z0:
            raise OSError(28, "No space left on device")
        self._inner[key] = value


def _writer_class(make):
    return type("WrappedZarrWriter", (), {
        "open": staticmethod(lambda path, **kw: make(ZarrWriter.open(path, **kw))),
        "create": staticmethod(ZarrWriter.create),
    })


_SPIRAL_VOL, _SPIRAL_SIDE, _SPIRAL_OVERLAP = (192, 300, 300), 192, 38


def _spiral_phase_tiles(tmp_path):
    """Saved phase tiles of a spiral on a narrow ring, so whole 32-cubes inside the tiles have phase zero."""
    vol, side, overlap = _SPIRAL_VOL, _SPIRAL_SIDE, _SPIRAL_OVERLAP
    specs = IV.build_tile_specs(vol, (0, 0, 0) + vol, side=side, stride=side - overlap, chunk_size=128)
    h, w = vol[1] // 2, vol[2] // 2
    cy, cx = h / 2 + 0.3, w / 2 - 0.2
    tdir = tmp_path / "tiles"
    tdir.mkdir()
    for sp in specs:
        (oz, oy, ox), _ = IV._half_tile_geom(sp)
        zz, yy, xx = np.meshgrid(np.arange(96) + oz, np.arange(96) + oy, np.arange(96) + ox, indexing="ij")
        r = np.hypot(yy - cy, xx - cx)
        th = np.mod(np.arctan2(yy - cy, xx - cx), 2.0 * math.pi)
        u = (-r / 7.0 + th / (2.0 * math.pi) + 0.01 * zz / 96).astype(np.float32)
        band = np.exp(-0.5 * (np.sin(math.pi * u) / 0.25) ** 2)
        fg = (r >= 8) & (r <= 40)
        IV._save_phase_tile(tdir / f"t{sp.idx:07d}.bin", u, (band * 255).astype(np.uint8), fg)
    return specs, tdir


def _spiral_rebuild(tmp_path, specs, tdir, out, chunk_size=32, workers=1):
    from vesuvius.neural_tracing.winding_models.atlas_surface import sheet_graph_sync as SGS

    _spiral_rebuild.n = getattr(_spiral_rebuild, "n", 0) + 1
    SGS.reconstruct_sheet_graph_phase_zarr(
        specs, {"signs": {}, "active_tile_ids": []}, tdir, None, out, vol_shape=_SPIRAL_VOL, side=_SPIRAL_SIDE,
        overlap=_SPIRAL_OVERLAP, chunk_size=chunk_size, workers=workers, work_dir=tmp_path / f"wd{_spiral_rebuild.n}",
    )
    return np.asarray(open_zarr(str(out))[:])


def _half_boxes(specs, shape, shrink):
    """Union of the tiles' half-resolution boxes, shrunk by `shrink` on every face (inside every inner box)."""
    m = np.zeros(shape, bool)
    for sp in specs:
        o, vs = IV._half_tile_geom(sp)
        m[tuple(slice(o[a] + shrink, min(o[a] + vs[a] - shrink, shape[a])) for a in range(3))] = True
    return m


def _existing(path, shape, fill, dtype="float32", chunks=(32, 32, 32)):
    ZarrWriter.create(str(path), shape=shape, chunks=chunks, dtype=dtype, version=2)
    ZarrWriter.open(str(path))[:, :, :] = np.full(shape, fill, dtype)


def _top_and_rest(specs):
    top = [sp for sp in specs if IV._half_tile_geom(sp)[0][1] == 0]
    rest = [sp for sp in specs if IV._half_tile_geom(sp)[0][1] != 0]
    assert top and rest
    return top, rest


def test_rebuild_into_stale_array_replaces_the_rebuilt_tiles_and_nothing_else(tmp_path):
    # Step 5 skipped all-zero chunks, so old phase survived there inside the rebuilt tiles.
    specs, tdir = _spiral_phase_tiles(tmp_path)
    top, _ = _top_and_rest(specs)
    fresh = _spiral_rebuild(tmp_path, top, tdir, tmp_path / "fresh.zarr")
    inside, touched = _half_boxes(top, fresh.shape, 5), _half_boxes(top, fresh.shape, 0)
    zero_cubes = sum(
        1 for z in range(0, fresh.shape[0], 32) for y in range(0, fresh.shape[1], 32) for x in range(0, fresh.shape[2], 32)
        if inside[z:z + 32, y:y + 32, x:x + 32].any() and not fresh[z:z + 32, y:y + 32, x:x + 32].any()
    )
    assert zero_cubes > 0 and np.count_nonzero(fresh) > 0 and (~touched).any()
    for chunks in [(32, 32, 32), (128, 128, 128)]:
        existing = tmp_path / f"existing{chunks[0]}.zarr"
        _existing(existing, fresh.shape, 7.0, chunks=chunks)
        for _ in range(2):
            got = _spiral_rebuild(tmp_path, top, tdir, existing)
            assert int(np.count_nonzero(got[inside] != fresh[inside])) == 0, "old phase kept inside the rebuilt tiles"
            assert np.all(got[~touched] == 7.0), "phase outside the rebuilt tiles was changed"
            assert np.all((got == fresh) | (got == 7.0))


def test_rebuild_of_box_b_into_an_array_holding_box_a_keeps_all_of_a(tmp_path):
    specs, tdir = _spiral_phase_tiles(tmp_path)
    top, rest = _top_and_rest(specs)
    fresh_a = _spiral_rebuild(tmp_path, top, tdir, tmp_path / "a.zarr")
    fresh_b = _spiral_rebuild(tmp_path, rest, tdir, tmp_path / "b.zarr")
    inside_b, touched_b = _half_boxes(rest, fresh_a.shape, 5), _half_boxes(rest, fresh_a.shape, 0)
    assert np.count_nonzero(fresh_a[~touched_b]) > 0 and np.count_nonzero(fresh_a[inside_b] != fresh_b[inside_b]) > 0
    existing = tmp_path / "ab.zarr"
    _existing(existing, fresh_a.shape, 0.0)
    ZarrWriter.open(str(existing))[:, :, :] = fresh_a
    got = _spiral_rebuild(tmp_path, rest, tdir, existing)
    assert int(np.count_nonzero(got[~touched_b] != fresh_a[~touched_b])) == 0, "box A lost outside box B"
    assert int(np.count_nonzero(got[inside_b] != fresh_b[inside_b])) == 0
    assert np.all((got == fresh_a) | (got == fresh_b))


@pytest.mark.parametrize("shards", [(64, 64, 64), (96, 64, 64)])
def test_rebuild_into_a_sharded_array_with_workers_writes_rows_that_share_a_shard_serially(tmp_path, capsys, shards):
    # The serial check read the inner chunk (32), not the shard, so rows sharing a shard raced (stale phase, lost .tmp).
    specs, tdir = _spiral_phase_tiles(tmp_path)
    top, _ = _top_and_rest(specs)
    fresh = _spiral_rebuild(tmp_path, top, tdir, tmp_path / "fresh.zarr")
    inside, touched = _half_boxes(top, fresh.shape, 5), _half_boxes(top, fresh.shape, 0)
    existing = tmp_path / "sharded.zarr"
    ZarrWriter.create(str(existing), shape=fresh.shape, chunks=(32, 32, 32), dtype="float32", version=3, shards=shards)
    ZarrWriter.open(str(existing))[:, :, :] = np.full(fresh.shape, 5.0, np.float32)
    capsys.readouterr()
    got = _spiral_rebuild(tmp_path, top, tdir, existing, workers=4)
    assert f"stored z-block {shards[0]} is not a divisor of 32: writing rows serially" in capsys.readouterr().out
    assert int(np.count_nonzero(got[inside] != fresh[inside])) == 0, "old phase kept inside the rebuilt tiles"
    assert np.all(got[~touched] == 5.0)
    assert np.all((got == fresh) | (got == 5.0))


def test_rebuild_refuses_a_full_resolution_array_and_leaves_it_whole(tmp_path):
    specs, tdir = _spiral_phase_tiles(tmp_path)
    top, _ = _top_and_rest(specs)
    full = tmp_path / "full.zarr"
    _existing(full, _SPIRAL_VOL, 5.0, chunks=(64, 64, 64))
    with pytest.raises(ValueError, match="refusing to write into it"):
        _spiral_rebuild(tmp_path, top, tdir, full)
    assert np.all(np.asarray(open_zarr(str(full))[:]) == 5.0)


def test_rebuild_that_fails_in_one_row_leaves_that_row_as_it_was(tmp_path, monkeypatch):
    from vesuvius.neural_tracing.winding_models.atlas_surface import sheet_graph_sync as SGS

    specs, tdir = _spiral_phase_tiles(tmp_path)
    top, _ = _top_and_rest(specs)
    fresh = _spiral_rebuild(tmp_path, top, tdir, tmp_path / "fresh.zarr")
    assert np.count_nonzero(fresh[32:64] != 7.0) > 0
    existing = tmp_path / "existing.zarr"
    _existing(existing, fresh.shape, 7.0)
    monkeypatch.setattr(SGS, "ZarrWriter", _writer_class(lambda w: _WriterThatFailsOnRow(w, 32)))
    with pytest.raises(OSError, match="No space left"):
        _spiral_rebuild(tmp_path, top, tdir, existing)
    monkeypatch.setattr(SGS, "ZarrWriter", ZarrWriter)
    got = np.asarray(open_zarr(str(existing))[:])
    assert np.all(got[32:64] == 7.0), f"{np.count_nonzero(got[32:64] != 7.0)} samples of the failed row changed"
    assert np.all((got == fresh) | (got == 7.0))
    print(f"rows after the failed row: {np.count_nonzero(got[64:] != 7.0)} of {got[64:].size} samples rewritten")


def test_rebuild_into_a_float16_array_runs(tmp_path):
    specs, tdir = _spiral_phase_tiles(tmp_path)
    top, _ = _top_and_rest(specs)
    fresh = _spiral_rebuild(tmp_path, top, tdir, tmp_path / "fresh.zarr").astype(np.float16)
    inside, touched = _half_boxes(top, fresh.shape, 5), _half_boxes(top, fresh.shape, 0)
    existing = tmp_path / "existing16.zarr"
    _existing(existing, fresh.shape, 7.0, dtype="float16")
    got = _spiral_rebuild(tmp_path, top, tdir, existing)
    assert got.dtype == np.float16
    assert int(np.count_nonzero(got[inside] != fresh[inside])) == 0
    assert np.all(got[~touched] == 7.0)


def test_sheet_graph_sync_cli_rebuild_in_place_with_other_chunk_layout(tmp_path, monkeypatch):
    # Infer chunk 256 -> half-res phase (150, 28, 30) stored as one 256-plane chunk, while the CLI rebuilds in
    # 128-plane rows. Parallel rows read-modify-writing that one chunk would lose a whole row of planes.
    import multiprocessing as mp

    from vesuvius.neural_tracing.winding_models.atlas_surface import sheet_graph_sync as SGS

    inf = _sheet_graph_cli_fixture(tmp_path, (300, 56, 60), chunk_size=256)
    fresh = tmp_path / "fresh.zarr"
    _run_sheet_graph_cli(monkeypatch, inf, "--workers", "2", "--out-phase-zarr", str(fresh))
    want = np.asarray(open_zarr(str(fresh))[:])
    nz = want != 0
    assert np.count_nonzero(want[:128]) > 0 and np.count_nonzero(want[128:]) > 0

    existing = inf / "fields.zarr" / "phase"
    for _ in range(2):
        ZarrWriter.open(str(existing))[:, :, :] = np.full(want.shape, 7.0, np.float32)
        barrier = mp.get_context("fork").Barrier(2)  # inherited by the forked row workers
        monkeypatch.setattr(SGS, "ZarrWriter", _writer_class(lambda w: _WriterThatWaitsForItsPeer(w, barrier)))
        _run_sheet_graph_cli(monkeypatch, inf, "--workers", "2")
        monkeypatch.setattr(SGS, "ZarrWriter", ZarrWriter)
        got = np.asarray(open_zarr(str(existing))[:])
        assert int(np.count_nonzero(got[nz] != want[nz])) == 0
        assert np.all((got == want) | (got == 7.0))


def test_sheet_graph_sync_cli_covers_an_odd_scan_end_and_refuses_an_older_floor_shaped_array(tmp_path, monkeypatch):
    # Inference allocates ceil(size/2) half-res planes; the rebuild must fill the last one too. An array an
    # older rebuild made at floor(size/2) cannot hold it, so it is refused untouched instead of losing the plane.
    vol_shape = (55, 57, 59)
    inf = _sheet_graph_cli_fixture(tmp_path, vol_shape, chunk_size=16)
    up = tuple((v + 1) // 2 for v in vol_shape)
    dn = tuple(v // 2 for v in vol_shape)
    fresh = tmp_path / "fresh.zarr"
    _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(fresh))
    want = np.asarray(open_zarr(str(fresh))[:])
    blend = np.asarray(open_zarr(str(inf / "fields.zarr" / "phase"))[:])
    assert want.shape == up == blend.shape
    assert np.count_nonzero(want[-1]) >= 0.95 * np.count_nonzero(blend[-1]) > 0
    older = tmp_path / "older.zarr"
    _existing(older, dn, 7.0, chunks=(16, 16, 16))
    with pytest.raises(ValueError, match="older floor shape"):
        _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(older))
    got = np.asarray(open_zarr(str(older))[:])
    assert got.shape == dn and np.all(got == 7.0)
    print(f"dropped last-plane values avoided: {int(np.count_nonzero(want[-1]))}")


def test_sheet_graph_sync_cli_rebuilds_a_float16_phase_in_place(tmp_path, monkeypatch):
    inf = _sheet_graph_cli_fixture(tmp_path, (104, 56, 60), chunk_size=128, phase_dtype="float16")
    fresh = tmp_path / "fresh.zarr"
    _run_sheet_graph_cli(monkeypatch, inf, "--workers", "2", "--out-phase-zarr", str(fresh))
    want = np.asarray(open_zarr(str(fresh))[:]).astype(np.float16)
    existing = inf / "fields.zarr" / "phase"
    assert np.asarray(open_zarr(str(existing))[:]).dtype == np.float16
    _run_sheet_graph_cli(monkeypatch, inf, "--workers", "2")
    got = np.asarray(open_zarr(str(existing))[:])
    nz = want != 0
    assert np.count_nonzero(nz) > 0 and int(np.count_nonzero(got[nz] != want[nz])) == 0


def test_standalone_rebuild_uses_the_tiles_inference_made_when_chunk_size_is_not_128(tmp_path, monkeypatch):
    # Tile ids follow a macro-block sort that depends on --chunk-size; rebuilding them with 128 mislabels tiles.
    inf = _sheet_graph_cli_fixture(tmp_path, (103, 103, 33), chunk_size=16)
    fresh = tmp_path / "fresh.zarr"
    _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(fresh))
    got = np.asarray(open_zarr(str(fresh))[:])
    blend = np.asarray(open_zarr(str(inf / "fields.zarr" / "phase"))[:])
    outside = int(np.count_nonzero((got != 0) & (blend == 0)))
    print(f"nonzero values outside the original foreground: {outside}")
    assert np.count_nonzero(got) > 0
    assert outside == 0


def test_standalone_rebuild_refuses_old_output_without_the_tile_list_or_chunk_size(tmp_path, monkeypatch):
    import json

    inf = _sheet_graph_cli_fixture(tmp_path, (103, 103, 33), chunk_size=16)
    (inf / "tile_specs.json").unlink(missing_ok=True)
    s = json.loads((inf / "summary.json").read_text())
    s.pop("chunk_size", None)
    (inf / "summary.json").write_text(json.dumps(s))
    out = tmp_path / "fresh.zarr"
    with pytest.raises(SystemExit, match="chunk"):
        _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(out))
    assert not out.exists()
    _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(out), "--chunk-size", "16")
    assert out.exists()


def test_in_place_rebuild_clears_phase_of_selected_tiles_that_yield_no_nodes(tmp_path, monkeypatch, capsys):
    # The saved umbilicus covers the whole small volume, so the selected tile has no foreground left:
    # a fresh rebuild is empty, and an in-place rebuild must not keep the old phase there silently.
    import json

    inf = _sheet_graph_cli_fixture(tmp_path, (2, 35, 35), chunk_size=16)
    sync_p = inf / "phase_sync.json"
    sync = json.loads(sync_p.read_text())
    sync["umbilicus_curve"] = [[0.0, 35.0, 35.0], [1.0, 35.0, 35.0]]
    sync_p.write_text(json.dumps(sync))
    existing = inf / "fields.zarr" / "phase"
    before = np.asarray(open_zarr(str(existing))[:])
    capsys.readouterr()
    _run_sheet_graph_cli(monkeypatch, inf, "--gz-range", "0", "0")
    out = capsys.readouterr().out
    got = np.asarray(open_zarr(str(existing))[:])
    print(f"before nonzero={np.count_nonzero(before)} in-place nonzero={np.count_nonzero(got)}")
    assert np.count_nonzero(before) > 0
    assert np.count_nonzero(got) == 0
    assert "produced no sheet nodes" in out


def test_sheet_graph_sync_refuses_when_no_neighbouring_tile_pair_could_be_matched(tmp_path, monkeypatch, capsys):
    # Two thin tiles share one half-resolution row after trimming: no matching edge, a winding jump.
    inf = _sheet_graph_cli_fixture(tmp_path, (56, 96, 48), chunk_size=16, bbox_zyx=(54, 0, 0, 56, 96, 48))
    out = tmp_path / "fresh.zarr"
    capsys.readouterr()
    try:
        _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(out))
        result = "finished"
    except RuntimeError as e:
        result = f"refused: {e}"
    text = capsys.readouterr().out
    print(result)
    print([ln for ln in text.splitlines() if "Step 2" in ln or "DONE" in ln])
    assert result.startswith("refused") and "matching failed" in result
    assert not out.exists()


def test_ridge_alignment_gate_rejects_noise_tiles_at_minimum_size_and_keeps_real_ones():
    from vesuvius.neural_tracing.winding_models.atlas_surface.sheet_graph_sync import _tile_ridge_frac_ok

    rng = np.random.default_rng(0)
    passes = {}
    for n in (36, 50, 72, 79, 80):
        side = 1
        ok = 0
        trials = 400
        for _ in range(trials):
            u = rng.random((n, 1, 1)).astype(np.float32)
            ones = np.ones((n, 1, 1), np.float32)
            _, good = _tile_ridge_frac_ok(u, ones, ones > 0, ones, border_trim=0)
            ok += int(good)
        passes[n] = ok / trials
    print("noise pass share", passes)
    assert max(passes.values()) < 0.03, passes
    # a tile whose phases cluster on a ridge (shift 0.2) still aligns
    n = 60
    u = (0.2 + 0.02 * rng.standard_normal((n, 1, 1))).astype(np.float32)
    ones = np.ones((n, 1, 1), np.float32)
    shift, good = _tile_ridge_frac_ok(u, ones, ones > 0, ones, border_trim=0)
    assert good and abs(shift + 0.2) < 0.03, (shift, good)


def test_sheet_graph_sync_refuses_a_grid_where_most_tiles_have_no_matching_edge(tmp_path, monkeypatch, capsys):
    # 3x3 thin tiles: neighbours share nodes but no edge forms, so most tiles are not tied to the rest.
    inf = _sheet_graph_cli_fixture(tmp_path, (56, 96, 96), chunk_size=16, bbox_zyx=(54, 0, 0, 56, 96, 96))
    out = tmp_path / "fresh.zarr"
    capsys.readouterr()
    try:
        _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(out))
        result = "finished"
    except RuntimeError as e:
        result = f"refused: {e}"
    text = capsys.readouterr().out
    print(result)
    print([ln for ln in text.splitlines() if "Step 2" in ln or "DONE" in ln])
    assert result.startswith("refused") and "not tied" in result
    assert not out.exists()


def test_sheet_graph_sync_healthy_run_prints_no_matching_warning(tmp_path, monkeypatch, capsys):
    inf = _sheet_graph_cli_fixture(tmp_path, (104, 56, 60), chunk_size=128)
    capsys.readouterr()
    _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(tmp_path / "fresh.zarr"))
    text = capsys.readouterr().out
    lines = [ln for ln in text.splitlines() if "Step 2" in ln and ("WARNING" in ln or "note" in ln)]
    print(lines)
    assert not any("not tied" in ln for ln in lines)


def test_floor_shaped_destination_is_fine_when_the_run_never_reaches_the_last_plane(tmp_path, monkeypatch):
    vol_shape = (55, 56, 58)
    inf = _sheet_graph_cli_fixture(tmp_path, vol_shape, chunk_size=16, bbox_zyx=(0, 0, 0, 40, 56, 58))
    fresh = tmp_path / "fresh.zarr"
    _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(fresh))
    want = np.asarray(open_zarr(str(fresh))[:])
    older = tmp_path / "older.zarr"
    _existing(older, (27, 28, 29), 7.0, chunks=(16, 16, 16))
    _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(older))
    got = np.asarray(open_zarr(str(older))[:])
    nz = want[:27] != 0
    print("floor dest written cells:", int(nz.sum()), "mismatch:", int(np.count_nonzero(got[nz] != want[:27][nz])))
    assert got.shape == (27, 28, 29) and nz.any()
    assert np.all(got[nz] == want[:27][nz])


def test_a_zarr_group_given_as_the_output_is_refused_untouched(tmp_path, monkeypatch):
    inf = _sheet_graph_cli_fixture(tmp_path, (104, 56, 60), chunk_size=128)
    grp = tmp_path / "grp.zarr"
    (grp / "Q").mkdir(parents=True)
    (grp / ".zgroup").write_text('{"zarr_format": 2}')
    with pytest.raises(ValueError, match="non-empty folder"):
        _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(grp))
    assert (grp / "Q").is_dir() and (grp / ".zgroup").is_file() and not (grp / ".zarray").exists()
    # a folder that holds other data (here the inference folder itself) is refused untouched too
    with pytest.raises(ValueError, match="non-empty folder"):
        _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(inf))
    assert (inf / "summary.json").is_file() and (inf / "fields.zarr").is_dir()


def _untied_slab_case(tmp_path, monkeypatch, capsys, bbox):
    inf = _sheet_graph_cli_fixture(tmp_path, (56, 96, 96), chunk_size=16, bbox_zyx=bbox)
    out = tmp_path / "fresh.zarr"
    capsys.readouterr()
    _run_sheet_graph_cli(monkeypatch, inf, "--out-phase-zarr", str(out))
    text = capsys.readouterr().out
    got = np.asarray(open_zarr(str(out))[:]).astype(np.float64)
    warn = [ln for ln in text.splitlines() if "WARNING" in ln and "not tied" in ln]
    return got, warn


def test_untied_tiles_never_get_phase_thin_slab_split2(tmp_path, monkeypatch, capsys):
    # Known answer (line B botplay): 3 of 9 tiles (the y 0..19 band) have no tying edge; before the fix
    # they were written at arbitrary offsets (4363 of 6024 samples off the blender phase).
    got, warn = _untied_slab_case(tmp_path, monkeypatch, capsys, (48, 0, 0, 56, 96, 96))
    assert warn and "3 of 9 tiles" in warn[0]
    assert np.count_nonzero(got[:, :18, :]) == 0  # only untied tiles cover y < 18
    assert np.count_nonzero(got[:, 18:, :]) > 0  # tied tiles still written


def test_untied_tiles_never_get_phase_thin_slab_split4(tmp_path, monkeypatch, capsys):
    # Known answer: 2 of 6 tiles (the x 0..19 column) untied; before the fix 741 of 1077 samples were wrong.
    got, warn = _untied_slab_case(tmp_path, monkeypatch, capsys, (54, 0, 0, 56, 64, 96))
    assert warn and "2 of 6 tiles" in warn[0]
    assert np.count_nonzero(got[:, :, :18]) == 0  # only untied tiles cover x < 18
    assert np.count_nonzero(got[:, :, 18:]) > 0
