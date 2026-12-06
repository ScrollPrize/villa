"""Sparse surface evaluation, diagnostic rendering, and non-destructive .tifxyz repair (MIT License)."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from vc_reader import grid, images, resident, tifxyz
from vc_reader.reader import open_zarr

from .corridor_refine import (
    _fill_invalid_nearest,
    compute_masked_normals,
    compute_non_valley_corridor,
    compute_valley_crossing_pct,
    detect_fiber_tilt_deg,
    g3_hv_corridor_refine,
    smooth_dz_slope_limited,
    upsample_tifxyz_to_native,
)
from .scale_guard import check_pr2686_scale_guard, ensure_uint8_ct_scale, valid_tifxyz_mask

# Row-major 3x4 map from level-k XYZ points to ZYX array indices (identity up to axis reversal).
_LEVEL_XYZ_TO_ZYX_MAP = np.array(
    [[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    dtype=np.float64,
)


def collect_sparse_tiles(
    zv: np.ndarray,
    yv: np.ndarray,
    xv: np.ndarray,
    vol_shape: tuple[int, int, int],
    *,
    side: int = 128,
    stride_tile: int = 96,
    ray_margin: int = 16,
) -> list[tuple[int, int, int]]:
    """Collect unique 128^3 tile origins covering every vertex and its +-ray_margin normal corridor."""
    if zv.size == 0:
        return []
    Z_vol, Y_vol, X_vol = vol_shape
    max_z = max(0, Z_vol - side)
    max_y = max(0, Y_vol - side)
    max_x = max(0, X_vol - side)
    rm = max(0, int(ray_margin))

    zi, yi, xi = zv.astype(np.int32), yv.astype(np.int32), xv.astype(np.int32)
    tz_a = np.clip((zi // stride_tile) * stride_tile, 0, max_z)
    ty_a = np.clip((yi // stride_tile) * stride_tile, 0, max_y)
    tx_a = np.clip((xi // stride_tile) * stride_tile, 0, max_x)
    tz_b = np.clip(((zi - rm) // stride_tile) * stride_tile, 0, max_z)
    ty_b = np.clip(((yi - rm) // stride_tile) * stride_tile, 0, max_y)
    tx_b = np.clip(((xi - rm) // stride_tile) * stride_tile, 0, max_x)

    tiles_set: set[tuple[int, int, int]] = set()
    for tz in (tz_a, tz_b):
        for ty in (ty_a, ty_b):
            for tx in (tx_a, tx_b):
                packed = (tz.astype(np.int64) << 40) | (ty.astype(np.int64) << 20) | tx.astype(np.int64)
                for u in np.unique(packed).tolist():
                    tiles_set.add((int(u >> 40), int((u >> 20) & 0xFFFFF), int(u & 0xFFFFF)))
    return sorted(tiles_set)


def _load_surface_and_normals(
    tdir: Path,
    *,
    uv_step: int = 1,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Load a .tifxyz surface via ``vc_reader.tifxyz.read`` and return hole-safe unit normals."""
    tdir = Path(tdir)
    surf = tifxyz.read(tdir)
    xyz = surf.xyz
    x = np.asarray(xyz[..., 0][::uv_step, ::uv_step], dtype=np.float32)
    y = np.asarray(xyz[..., 1][::uv_step, ::uv_step], dtype=np.float32)
    z = np.asarray(xyz[..., 2][::uv_step, ::uv_step], dtype=np.float32)
    ok = np.asarray(surf.valid[::uv_step, ::uv_step], dtype=bool) & valid_tifxyz_mask(x, y, z)

    has_normals = (tdir / "nx.tif").is_file() and (tdir / "ny.tif").is_file() and (tdir / "nz.tif").is_file()
    if has_normals:
        nx = np.asarray(images.read(tdir / "nx.tif"), dtype=np.float32)[::uv_step, ::uv_step]
        ny = np.asarray(images.read(tdir / "ny.tif"), dtype=np.float32)[::uv_step, ::uv_step]
        nz = np.asarray(images.read(tdir / "nz.tif"), dtype=np.float32)[::uv_step, ::uv_step]
        n_fin = ok & np.isfinite(nx) & np.isfinite(ny) & np.isfinite(nz)
        nL = np.sqrt(np.where(n_fin, nx**2 + ny**2 + nz**2, 0.0))
        good_n = n_fin & (nL > 1e-6)
        if not good_n.all():
            fx, fy, fz = compute_masked_normals(x, y, z, ok)
            if good_n.any():
                nx_u = nx[good_n] / np.maximum(nL[good_n], 1e-6)
                ny_u = ny[good_n] / np.maximum(nL[good_n], 1e-6)
                nz_u = nz[good_n] / np.maximum(nL[good_n], 1e-6)
                if float(np.median(nx_u * fx[good_n] + ny_u * fy[good_n] + nz_u * fz[good_n])) < 0.0:
                    fx, fy, fz = -fx, -fy, -fz
            nx = np.where(good_n, nx / np.maximum(nL, 1e-6), fx)
            ny = np.where(good_n, ny / np.maximum(nL, 1e-6), fy)
            nz = np.where(good_n, nz / np.maximum(nL, 1e-6), fz)
        else:
            nx, ny, nz = nx / nL, ny / nL, nz / nL
        nx, ny, nz = np.where(ok, nx, 0.0), np.where(ok, ny, 0.0), np.where(ok, nz, 0.0)
    else:
        nx, ny, nz = compute_masked_normals(x, y, z, ok)

    return surf, x, y, z, nx, ny, nz, ok, has_normals


def _ray_aabb_dz_bounds(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    x_max: float,
    y_max: float,
    z_max: float,
    max_off: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact [dz_lo, dz_hi] keeping p + dz * n inside [0, x_max] x [0, y_max] x [0, z_max]."""
    in_box = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & (x >= 0.0)
        & (x <= float(x_max))
        & (y >= 0.0)
        & (y <= float(y_max))
        & (z >= 0.0)
        & (z <= float(z_max))
    )
    lo = np.full(x.shape, -float(max_off), dtype=np.float32)
    hi = np.full(x.shape, float(max_off), dtype=np.float32)
    feasible = in_box.copy()
    for p, d, hi_b in ((x, nx, float(x_max)), (y, ny, float(y_max)), (z, nz, float(z_max))):
        moving = np.abs(d) > 1e-6
        safe_d = np.where(moving, d, 1.0)
        t0 = (0.0 - p) / safe_d
        t1 = (hi_b - p) / safe_d
        ax_lo = np.minimum(t0, t1)
        ax_hi = np.maximum(t0, t1)
        lo = np.where(moving, np.maximum(lo, ax_lo), lo)
        hi = np.where(moving, np.minimum(hi, ax_hi), hi)
        feasible &= moving | ((p >= 0.0) & (p <= hi_b))
    feasible &= lo <= hi
    lo = np.where(feasible, lo, 0.0).astype(np.float32)
    hi = np.where(feasible, hi, 0.0).astype(np.float32)
    return lo, hi, in_box


def _sample_native_to_stored(dz_native: np.ndarray, H_orig: int, W_orig: int, uv_step: int) -> np.ndarray:
    """Endpoint-aligned (`align_corners=True`) inverse sampling from native `(H, W)` to stored `(H_orig, W_orig)`."""
    dz_f = np.asarray(dz_native, dtype=np.float32)
    H_nat, W_nat = dz_f.shape
    if (H_nat, W_nat) == (H_orig, W_orig) and uv_step == 1:
        return dz_f.copy()
    Hg = len(range(0, H_orig, uv_step))
    Wg = len(range(0, W_orig, uv_step))
    if Wg > 1 and W_nat > 1:
        col_u = np.minimum(np.arange(W_orig, dtype=np.float32) / float(uv_step), float(Wg - 1))
        mx_1d = col_u * (float(W_nat - 1) / float(Wg - 1))
    else:
        mx_1d = np.zeros(W_orig, dtype=np.float32)
    if Hg > 1 and H_nat > 1:
        row_v = np.minimum(np.arange(H_orig, dtype=np.float32) / float(uv_step), float(Hg - 1))
        my_1d = row_v * (float(H_nat - 1) / float(Hg - 1))
    else:
        my_1d = np.zeros(H_orig, dtype=np.float32)
    map_x = np.broadcast_to(mx_1d[None, :], (H_orig, W_orig)).astype(np.float32, copy=True)
    map_y = np.broadcast_to(my_1d[:, None], (H_orig, W_orig)).astype(np.float32, copy=True)
    return cv2.remap(dz_f, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _upsample_stored_to_native(
    arr_orig: np.ndarray,
    ok_orig: np.ndarray,
    H_nat: int,
    W_nat: int,
    uv_step: int,
) -> np.ndarray:
    """Exact endpoint-aligned upsampling from stored `(H_orig, W_orig)` matching `upsample_tifxyz_to_native`."""
    arr_g = arr_orig[::uv_step, ::uv_step]
    ok_g = ok_orig[::uv_step, ::uv_step]
    Hg, Wg = arr_g.shape
    if (H_nat, W_nat) == (Hg, Wg):
        return arr_g.astype(np.float32, copy=True)
    filled = _fill_invalid_nearest(arr_g, ok_g)
    map_x = np.linspace(0.0, float(max(Wg - 1, 0)), W_nat, dtype=np.float32)[None, :].repeat(H_nat, axis=0)
    map_y = np.linspace(0.0, float(max(Hg - 1, 0)), H_nat, dtype=np.float32)[:, None].repeat(W_nat, axis=1)
    return cv2.remap(filled.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def export_repaired_tifxyz(
    src_tdir: Path,
    dst_tdir: Path,
    dz_grid: np.ndarray,
    report: dict,
    *,
    uv_step: int = 1,
    vol_bounds_l0: tuple[float, float, float] | None = None,
) -> None:
    """Apply smooth normal offset `dz_grid` and write a new VC3D-compatible .tifxyz (never overwrites source).

    Uses exact endpoint-aligned (`align_corners=True`) inverse sampling matching `upsample_tifxyz_to_native`
    and `x[::uv_step, ::uv_step]`, preventing half-cell shift, narrow-pocket attenuation, and `--uv-step > 1` drift.
    When `vol_bounds_l0=(z_max, y_max, x_max)` is provided, vertices outside CT bounds are left untouched and
    displaced in-scan vertices are clipped strictly inside `[0, x_max] x [0, y_max] x [0, z_max]`.
    """
    src_tdir = Path(src_tdir)
    dst_tdir = Path(dst_tdir)
    if src_tdir.resolve() == dst_tdir.resolve():
        raise ValueError("Refusing in-place overwrite: dst_tdir must be distinct from src_tdir.")
    step = int(uv_step)
    if step < 1:
        raise ValueError(f"uv_step must be >= 1, got {uv_step}")

    surf, x, y, z, nx, ny, nz, ok, has_normals = _load_surface_and_normals(src_tdir, uv_step=1)
    H_orig, W_orig = x.shape
    dz_g = _sample_native_to_stored(dz_grid, H_orig, W_orig, step)

    if vol_bounds_l0 is not None:
        z_max_l0, y_max_l0, x_max_l0 = (float(vol_bounds_l0[0]), float(vol_bounds_l0[1]), float(vol_bounds_l0[2]))
        max_step = float(np.max(np.abs(dz_g))) + 1.0 if dz_g.size else 1.0
        s_lo, s_hi, in_scan = _ray_aabb_dz_bounds(x, y, z, nx, ny, nz, x_max_l0, y_max_l0, z_max_l0, max_step)
        dz_g = np.where(ok & in_scan, np.clip(dz_g, s_lo, s_hi), 0.0).astype(np.float32)
        x_disp = np.clip(x + dz_g * nx, 0.0, x_max_l0)
        y_disp = np.clip(y + dz_g * ny, 0.0, y_max_l0)
        z_disp = np.clip(z + dz_g * nz, 0.0, z_max_l0)
        x_new = np.where(ok, np.where(in_scan, x_disp, x), -1.0).astype(np.float32)
        y_new = np.where(ok, np.where(in_scan, y_disp, y), -1.0).astype(np.float32)
        z_new = np.where(ok, np.where(in_scan, z_disp, z), -1.0).astype(np.float32)
    else:
        x_new = np.where(ok, np.maximum(x + dz_g * nx, 0.0), -1.0).astype(np.float32)
        y_new = np.where(ok, np.maximum(y + dz_g * ny, 0.0), -1.0).astype(np.float32)
        z_new = np.where(ok, np.maximum(z + dz_g * nz, 0.0), -1.0).astype(np.float32)
    xyz_new = np.ascontiguousarray(np.stack([x_new, y_new, z_new], axis=-1), dtype=np.float32)

    channels: dict[str, np.ndarray] | None = None
    if has_normals:
        nx_new, ny_new, nz_new = compute_masked_normals(x_new, y_new, z_new, ok)
        dot = nx_new * nx + ny_new * ny + nz_new * nz
        flip = np.where(dot < 0.0, -1.0, 1.0).astype(np.float32)
        channels = {
            "nx": np.ascontiguousarray(nx_new * flip, dtype=np.float32),
            "ny": np.ascontiguousarray(ny_new * flip, dtype=np.float32),
            "nz": np.ascontiguousarray(nz_new * flip, dtype=np.float32),
        }

    extra = dict(surf.extra) if isinstance(surf.extra, dict) else {}
    extra["fix_airgaps"] = report
    repaired = tifxyz.Surface(
        xyz_new,
        mask=np.ascontiguousarray(ok, dtype=np.uint8),
        scale=surf.scale,
        uuid=surf.uuid,
        area=surf.area,
        extra=extra,
    )
    tifxyz.write(dst_tdir, repaired, mask=True, overwrite=True, channels=channels)


def _load_atlas_module(atlas_dir: Path) -> Any:
    atlas_dir = Path(atlas_dir).expanduser().resolve()
    dinovol_dir = atlas_dir / "villa" / "dinovol"
    if dinovol_dir.is_dir() and str(dinovol_dir) not in sys.path:
        sys.path.insert(0, str(dinovol_dir))
    model_py = atlas_dir / "model.py"
    if not model_py.is_file():
        raise FileNotFoundError(
            f"atlas-mini-h/model.py not found at {model_py}. "
            "Clone https://github.com/Qualzz/atlas-mini-h (plus ScrollPrize/villa dinovol) "
            "and pass --atlas-dir or set ATLAS_MINI_H_DIR."
        )
    spec = importlib.util.spec_from_file_location("_villa_fa_atlas_model", str(model_py))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _can_build_base_shell(atlas_mod: Any) -> bool:
    return (
        hasattr(atlas_mod, "build_backbone")
        and hasattr(atlas_mod, "BACKBONE")
        and hasattr(atlas_mod, "Decoder")
    )


def _build_atlas_base_shell(atlas_mod: Any) -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class _BaseShell(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = atlas_mod.build_backbone(dict(atlas_mod.BACKBONE, grad_checkpointing=False))
            self.backbone.return_embed_skips = True
            self.backbone.embed_skip_grid_start = 0
            self.decoder = atlas_mod.Decoder()

        def forward(self, ct: torch.Tensor):
            x_in = atlas_mod.standardise(ct)
            b, _, d, h, w = x_in.shape
            features = self.backbone.forward_features(x_in)
            tokens = features["x_norm_patchtokens"].transpose(1, 2).reshape(b, 480, d // 8, h // 8, w // 8)
            skips = features["embed_skips"][:3]
            dec = self.decoder
            x = dec.bottom(dec.tokens(tokens))
            x = dec.block2(torch.cat((dec.up2(x), dec.skip2(skips[2])), 1))
            x = dec.block1(torch.cat((dec.up1(x), dec.skip1(skips[1])), 1))
            x = dec.block0(torch.cat((dec.up0(x), dec.skip0(skips[0]), x_in.to(x.dtype)), 1))
            x = dec.refine(x)
            band = dec.band(x).float()
            norm = F.normalize(dec.normal(x).float(), dim=1, eps=1e-6)
            return band, norm

    return _BaseShell()


def _build_atlas_plus(atlas_mod: Any, use_aff: bool, use_off: bool, load_base_weights: bool = True) -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class _AtlasPlus(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            can_skip_base = (not load_base_weights) and _can_build_base_shell(atlas_mod)
            self.base = _build_atlas_base_shell(atlas_mod) if can_skip_base else atlas_mod.AtlasMiniH(grad_checkpointing=False)
            self.use_aff = use_aff
            self.use_off = use_off
            if use_aff:
                self.aff_head = nn.Sequential(
                    nn.Conv3d(32, 32, 3, padding=1, bias=False),
                    nn.GroupNorm(8, 32),
                    nn.SiLU(),
                    nn.Conv3d(32, 18, 1),
                )
            if use_off:
                self.off_head = nn.Sequential(
                    nn.Conv3d(32, 32, 3, padding=1, bias=False),
                    nn.GroupNorm(8, 32),
                    nn.SiLU(),
                    nn.Conv3d(32, 3, 1),
                )

        def forward(self, ct: torch.Tensor):
            x_in = atlas_mod.standardise(ct)
            b, _, d, h, w = x_in.shape
            features = self.base.backbone.forward_features(x_in)
            tokens = features["x_norm_patchtokens"].transpose(1, 2).reshape(b, 480, d // 8, h // 8, w // 8)
            skips = features["embed_skips"][:3]
            dec = self.base.decoder
            x = dec.bottom(dec.tokens(tokens))
            x = dec.block2(torch.cat((dec.up2(x), dec.skip2(skips[2])), 1))
            x = dec.block1(torch.cat((dec.up1(x), dec.skip1(skips[1])), 1))
            x = dec.block0(torch.cat((dec.up0(x), dec.skip0(skips[0]), x_in.to(x.dtype)), 1))
            x = dec.refine(x)
            band = dec.band(x).float()
            norm = F.normalize(dec.normal(x).float(), dim=1, eps=1e-6)
            aff = self.aff_head(x).float() if self.use_aff else None
            off = self.off_head(x).float() if self.use_off else None
            return band, norm, aff, off

    return _AtlasPlus()


def _load_atlas_checkpoint(atlas_mod: Any, ckpt_path: str, dev: Any) -> tuple[Any, bool, bool]:
    """Load an AtlasMiniH / AtlasMiniHPlus checkpoint (full-backbone or official partial overlay)."""
    import torch

    if not ckpt_path:
        return atlas_mod.AtlasMiniH.from_pretrained().to(dev).eval(), False, False

    ckp = Path(ckpt_path).expanduser()
    if not ckp.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckp}")
    with open(ckp, "rb") as fh:
        hdr = fh.read(10)
    is_st = ckp.suffix.lower() == ".safetensors" or (
        len(hdr) >= 10 and 2 <= int.from_bytes(hdr[:8], "little") <= 100_000_000 and hdr[8:9] == b"{"
    )
    if is_st:
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "Loading .safetensors checkpoints requires `safetensors` (`pip install safetensors`)."
            ) from exc
        sd = load_file(str(ckp), device="cpu")
    else:
        ck = torch.load(str(ckp), map_location="cpu", weights_only=True)
        sd = ck.get("ema") or ck.get("model") or ck.get("state_dict") or ck if isinstance(ck, dict) else ck

    if not isinstance(sd, dict) or not sd:
        raise ValueError(f"Checkpoint at {ckp} does not contain a non-empty state_dict.")

    if any(k.startswith("base.") for k in sd):
        has_aff = any(k.startswith("aff_head.") for k in sd)
        has_off = any(k.startswith("off_head.") for k in sd)
        has_full_bb = any(k.startswith("base.backbone.blocks.0.") for k in sd)
        model = _build_atlas_plus(
            atlas_mod,
            use_aff=has_aff,
            use_off=has_off,
            load_base_weights=not has_full_bb,
        ).to(dev)
        if has_full_bb:
            model.load_state_dict(sd, strict=True)
        else:
            incompatible = model.load_state_dict(sd, strict=False)
            if incompatible.unexpected_keys:
                raise RuntimeError(
                    f"Unexpected keys in partial AtlasMiniHPlus checkpoint: {incompatible.unexpected_keys[:8]}"
                )
            bad_missing = [k for k in incompatible.missing_keys if not k.startswith("base.backbone.")]
            if bad_missing:
                raise RuntimeError(
                    f"Missing required non-backbone keys in partial AtlasMiniHPlus checkpoint: {bad_missing[:8]}"
                )
        return model.eval(), True, has_aff

    has_full_bb = any(k.startswith("backbone.blocks.0.") for k in sd)
    if has_full_bb and _can_build_base_shell(atlas_mod):
        model = _build_atlas_base_shell(atlas_mod).to(dev)
        model.load_state_dict(sd, strict=True)
    else:
        # Upstream Qualzz/atlas-mini-h checkpoints release only the decoder and last four backbone
        # blocks and load onto the base DINOvol backbone with strict=False.
        model = atlas_mod.AtlasMiniH(grad_checkpointing=False).to(dev)
        incompatible = model.load_state_dict(sd, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected keys in AtlasMiniH checkpoint: {incompatible.unexpected_keys[:8]}"
            )
        bad_missing = [k for k in incompatible.missing_keys if not k.startswith("backbone.")]
        if bad_missing:
            raise RuntimeError(
                f"Missing required non-backbone keys in AtlasMiniH checkpoint: {bad_missing[:8]}"
            )
    return model.eval(), False, False


def _select_device_and_amp(device_str: str):
    import torch

    if device_str.startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(device_str)
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return dev, True, amp_dtype
    if device_str == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps"), False, torch.float32
    return torch.device("cpu"), False, torch.float32


def _to_uint8_ct(sub: np.ndarray) -> np.ndarray:
    """Convert raw Zarr chunk (uint8/uint16/int16, any endianness) to uint8 [0..255] without scale collapse."""
    if sub.dtype.kind == "u" and sub.dtype.itemsize == 1:
        return np.ascontiguousarray(sub, dtype=np.uint8)
    if sub.dtype.kind == "u" and sub.dtype.itemsize == 2:
        return np.rint(sub.astype(np.float32) * (255.0 / 65535.0)).clip(0.0, 255.0).astype(np.uint8)
    if sub.dtype.kind == "i" and sub.dtype.itemsize == 2:
        sf = sub.astype(np.float32)
        if float(sf.min()) < 0.0:
            sf = (sf + 32768.0) * (255.0 / 65535.0)
            return np.rint(sf).clip(0.0, 255.0).astype(np.uint8)
        if float(sf.max()) <= 255.0:
            return np.rint(sf).clip(0.0, 255.0).astype(np.uint8)
        return sf
    return sub.astype(np.float32)


def _ct_stack_to_uint8(ct_raw: np.ndarray, src_dtype: np.dtype) -> np.ndarray:
    """Convert float32 normal-stack samples from ``vc_reader.grid.sample_grid`` to uint8 [0..255]."""
    ct_f = np.nan_to_num(np.asarray(ct_raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if src_dtype.kind == "u" and src_dtype.itemsize == 2:
        ct_f = ct_f * (255.0 / 65535.0)
    elif src_dtype.kind == "i" and src_dtype.itemsize == 2 and ct_f.size and float(ct_f.min()) < 0.0:
        ct_f = (ct_f + 32768.0) * (255.0 / 65535.0)
    return np.clip(np.rint(ct_f), 0.0, 255.0).astype(np.uint8)


def _open_zarr_volume(zarr_url: str, zarr_level: str, cache_dir: Path | None):
    """Open a Zarr v2/v3 multiscale level (or single-array store at level 0) via ``vc_reader``."""
    try:
        return open_zarr(zarr_url, level=zarr_level, cache_dir=cache_dir)
    except (FileNotFoundError, OSError, ValueError, RuntimeError):
        if zarr_level != "0":
            raise
        return open_zarr(zarr_url, cache_dir=cache_dir)


def verify_and_repair_tifxyz(
    tdir: Path,
    zarr_url: str,
    *,
    out_dir: Path,
    atlas_dir: Path,
    ckpt_path: str = "",
    zarr_level: str = "0",
    cache_dir: Path | None = None,
    max_off: int = 8,
    voxel_um: float = 9.362,
    valley_thr: float = 0.20,
    max_slope: float = 0.10,
    uv_step: int = 1,
    max_native_side: int = 4096,
    device: str = "cuda",
    fix: bool = False,
) -> dict:
    """Run full sparse surface verification, render 3-panel audit PNG, and optionally export repaired .tifxyz."""
    import torch

    if max_off < 1:
        raise ValueError(f"max_off must be >= 1, got {max_off}")
    if not (math.isfinite(voxel_um) and voxel_um > 0.0):
        raise ValueError(f"voxel_um must be finite > 0, got {voxel_um}")
    if not (math.isfinite(valley_thr) and 0.0 < valley_thr < 1.0):
        raise ValueError(f"valley_thr must be finite in (0, 1), got {valley_thr}")
    if not (math.isfinite(max_slope) and max_slope >= 0.0):
        raise ValueError(f"max_slope must be finite >= 0, got {max_slope}")
    if uv_step < 1:
        raise ValueError(f"uv_step must be >= 1, got {uv_step}")
    try:
        lvl_int = int(zarr_level)
        if lvl_int < 0:
            raise ValueError
    except ValueError as exc:
        raise ValueError(f"zarr_level must be a non-negative integer string, got {zarr_level!r}") from exc
    level_scale = float(2 ** lvl_int)

    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scale_res = check_pr2686_scale_guard(tdir)
    atlas_mod = _load_atlas_module(atlas_dir)

    surf_orig, x_orig, y_orig, z_orig, nx_orig, ny_orig, nz_orig, ok_orig, _ = _load_surface_and_normals(
        tdir, uv_step=1
    )
    H_orig, W_orig = x_orig.shape
    x_g = x_orig[::uv_step, ::uv_step]
    y_g = y_orig[::uv_step, ::uv_step]
    z_g = z_orig[::uv_step, ::uv_step]
    nx_g = nx_orig[::uv_step, ::uv_step]
    ny_g = ny_orig[::uv_step, ::uv_step]
    nz_g = nz_orig[::uv_step, ::uv_step]
    ok_g = ok_orig[::uv_step, ::uv_step]
    Hg, Wg = x_g.shape
    x, y, z, nx, ny, nz, ok, eff_vx_per_px = upsample_tifxyz_to_native(
        x_g, y_g, z_g, nx_g, ny_g, nz_g, ok_g, target_vx_per_px=level_scale, max_native_side=max_native_side
    )
    H, W = x.shape

    dev, use_amp, amp_dtype = _select_device_and_amp(device)
    model, is_plus, has_aff = _load_atlas_checkpoint(atlas_mod, ckpt_path, dev)

    with _open_zarr_volume(zarr_url, zarr_level, cache_dir) as reader:
        if len(reader.shape) != 3:
            raise ValueError(f"Expected 3D ZYX Zarr array, got shape {reader.shape}.")
        Z_vol, Y_vol, X_vol = (int(reader.shape[0]), int(reader.shape[1]), int(reader.shape[2]))
        z_max_lvl, y_max_lvl, x_max_lvl = float(Z_vol - 1), float(Y_vol - 1), float(X_vol - 1)
        z_max_l0, y_max_l0, x_max_l0 = z_max_lvl * level_scale, y_max_lvl * level_scale, x_max_lvl * level_scale

        # Scale mesh coordinates into pyramid level space when zarr_level != "0"
        x_lvl = np.where(ok, x / level_scale, -1.0)
        y_lvl = np.where(ok, y / level_scale, -1.0)
        z_lvl = np.where(ok, z / level_scale, -1.0)
        in_vol = (
            ok
            & (x_lvl >= 0.0)
            & (x_lvl <= x_max_lvl)
            & (y_lvl >= 0.0)
            & (y_lvl <= y_max_lvl)
            & (z_lvl >= 0.0)
            & (z_lvl <= z_max_lvl)
        )

        # Sample raw CT normal stack directly via vc_reader.grid.sample_grid
        xyz_lvl = np.ascontiguousarray(np.stack([x_lvl, y_lvl, z_lvl], axis=-1), dtype=np.float32)
        nrm_xyz = np.ascontiguousarray(np.stack([nx, ny, nz], axis=-1), dtype=np.float32)
        offsets = tuple(float(o) for o in range(-max_off, max_off + 1))
        glevel = reader.grid_level(map=_LEVEL_XYZ_TO_ZYX_MAP)
        ct_raw = grid.sample_grid(
            [glevel],
            xyz=xyz_lvl,
            normals=nrm_xyz,
            order=1,
            offsets=offsets,
            pixels=in_vol.astype(np.uint8),
        ).values
        ct_stack = _ct_stack_to_uint8(ct_raw, reader.dtype)

        side = 128
        stride_tile = min(96, max(16, side - 2 * max_off))
        ray_m = min(max_off, (side - stride_tile) // 2)
        tiles = collect_sparse_tiles(
            z_lvl[in_vol], y_lvl[in_vol], x_lvl[in_vol], (Z_vol, Y_vol, X_vol), side=side, stride_tile=stride_tile, ray_margin=ray_m
        )

        D_b = 2 * max_off + 1
        b_sum = np.zeros((D_b, H, W), dtype=np.float32)
        aff_sum = np.zeros((H, W), dtype=np.float32)
        w_sum = np.zeros((H, W), dtype=np.float32)

        active_tiles: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
        for z0, y0, x0 in tiles:
            z1, y1, x1 = z0 + side, y0 + side, x0 + side
            in_tile = (
                in_vol
                & (z_lvl >= z0 + (0 if z0 == 0 else ray_m))
                & (z_lvl <= min(float(z1 - (0 if z1 >= Z_vol else ray_m)) - 1e-6, z_max_lvl))
                & (y_lvl >= y0 + (0 if y0 == 0 else ray_m))
                & (y_lvl <= min(float(y1 - (0 if y1 >= Y_vol else ray_m)) - 1e-6, y_max_lvl))
                & (x_lvl >= x0 + (0 if x0 == 0 else ray_m))
                & (x_lvl <= min(float(x1 - (0 if x1 >= X_vol else ray_m)) - 1e-6, x_max_lvl))
            )
            if not in_tile.any():
                continue
            vi, ui = np.where(in_tile)
            active_tiles.append((z0, y0, x0, vi, ui))

        offs_col = np.arange(-max_off, max_off + 1, dtype=np.float32)[:, None]
        eff_bs = 4 if dev.type == "cuda" else 1
        for bi in range(0, len(active_tiles), eff_bs):
            batch = active_tiles[bi : bi + eff_bs]
            regions = [((z0, y0, x0), (side, side, side)) for z0, y0, x0, _, _ in batch]
            subs = [_to_uint8_ct(blk) for blk in reader.read_regions(regions)]
            t_in = ensure_uint8_ct_scale(torch.from_numpy(np.stack(subs, axis=0)).to(dev))
            amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()
            with torch.inference_mode(), amp_ctx:
                if is_plus:
                    b_log, _, aff_log, _ = model(t_in)
                else:
                    b_log, _ = model(t_in)
                    aff_log = None
            b_probs = torch.sigmoid(b_log)[:, 0].float().cpu().numpy()
            aff_maps = torch.sigmoid(aff_log)[:, :6].mean(dim=1).float().cpu().numpy() if aff_log is not None else None
            for idx_b, (z0, y0, x0, vi, ui) in enumerate(batch):
                b_prob = b_probs[idx_b]
                aff_map = aff_maps[idx_b] if aff_maps is not None else None
                wt = np.clip(
                    (1.0 - np.abs((z_lvl[vi, ui] - z0) / (side / 2.0) - 1.0))
                    * (1.0 - np.abs((y_lvl[vi, ui] - y0) / (side / 2.0) - 1.0))
                    * (1.0 - np.abs((x_lvl[vi, ui] - x0) / (side / 2.0) - 1.0)),
                    0.05,
                    1.0,
                ).astype(np.float32)
                rz = z_lvl[vi, ui][None, :] + offs_col * nz[vi, ui][None, :]
                ry = y_lvl[vi, ui][None, :] + offs_col * ny[vi, ui][None, :]
                rx = x_lvl[vi, ui][None, :] + offs_col * nx[vi, ui][None, :]
                ray_in_vol = (
                    (rz >= 0.0)
                    & (rz <= z_max_lvl)
                    & (ry >= 0.0)
                    & (ry <= y_max_lvl)
                    & (rx >= 0.0)
                    & (rx <= x_max_lvl)
                )
                sz = np.clip(rz - float(z0), 0.0, float(side - 1))
                sy = np.clip(ry - float(y0), 0.0, float(side - 1))
                sx = np.clip(rx - float(x0), 0.0, float(side - 1))
                pts = np.ascontiguousarray(np.stack([sz, sy, sx], axis=-1), dtype=np.float32)
                b_vals = resident.sample_array(b_prob, pts, order=1, boundary="border")
                b_vals = np.where(ray_in_vol, b_vals, 0.0)
                b_sum[:, vi, ui] += b_vals * wt[None, :]
                if aff_map is not None:
                    aff_vals = resident.sample_array(aff_map, pts[max_off], order=1, boundary="border")
                    aff_sum[vi, ui] += aff_vals * wt
                w_sum[vi, ui] += wt

        valid = in_vol & (w_sum > 0)
        if not valid.all():
            ct_stack[:, ~valid] = 0
        denom = np.maximum(w_sum, 1e-6)
        b_stack = b_sum / denom[None]
        if not valid.all():
            b_stack[:, ~valid] = 0.0

        # eff_vx_per_px is measured on level-0 coordinates, so 2D physical spacing is always eff_vx_per_px * voxel_um
        dz_atlas, dz_lo, dz_hi = compute_non_valley_corridor(
            b_stack,
            max_off=max_off,
            valley_thr=valley_thr,
            vx_per_px=eff_vx_per_px,
            voxel_um=float(voxel_um),
        )
        scan_lo_nat, scan_hi_nat, _ = _ray_aabb_dz_bounds(
            x_lvl, y_lvl, z_lvl, nx, ny, nz, x_max_lvl, y_max_lvl, z_max_lvl, float(max_off)
        )
        dz_lo = np.where(valid, np.clip(dz_lo, scan_lo_nat, scan_hi_nat), 0.0).astype(np.float32)
        dz_hi = np.where(valid, np.clip(dz_hi, scan_lo_nat, scan_hi_nat), 0.0).astype(np.float32)
        dz_lo = np.minimum(dz_lo, dz_hi)
        dz_atlas = np.where(valid, np.clip(dz_atlas, dz_lo, dz_hi), 0.0).astype(np.float32)

        dz_final, hv_span = g3_hv_corridor_refine(
            ct_stack,
            dz_atlas,
            dz_lo,
            dz_hi,
            max_off=max_off,
            vx_per_px=eff_vx_per_px,
            voxel_um=float(voxel_um),
        )
        if max_slope > 0.0:
            # Project every diffusion step back onto [dz_lo, dz_hi] so smoothing never pushes a valid
            # vertex outside its selected corridor or pulls initially on-band samples off-sheet.
            sig_mask = valid & (b_stack.max(axis=0) >= valley_thr)
            dz_final = smooth_dz_slope_limited(
                dz_final,
                sig_mask,
                max_slope=max_slope,
                vx_per_px=eff_vx_per_px / level_scale,
                dz_lo=dz_lo,
                dz_hi=dz_hi,
            )
        dz_final = np.where(valid, np.clip(dz_final, dz_lo, dz_hi), 0.0).astype(np.float32)

        # Project dense offsets onto the actual stored .tifxyz vertex grid and damp any coarse vertex
        # whose linear or bicubic interpolation would leave CT scan bounds or the safe corridor.
        dz_stored_lvl = np.zeros((H_orig, W_orig), dtype=np.float32)
        dz_eff_lvl = np.zeros((H, W), dtype=np.float32)
        ct_rep = ct_stack[max_off].copy()
        if valid.any():
            dz_stored_lvl = _sample_native_to_stored(
                np.where(valid, dz_final, 0.0).astype(np.float32), H_orig, W_orig, uv_step
            )
            s_lo_v, s_hi_v, in_scan_v = _ray_aabb_dz_bounds(
                x_orig, y_orig, z_orig, nx_orig, ny_orig, nz_orig, x_max_l0, y_max_l0, z_max_l0, float(max_off) * level_scale
            )
            dz_stored_lvl = np.where(
                ok_orig & in_scan_v,
                np.clip(dz_stored_lvl, s_lo_v / level_scale, s_hi_v / level_scale),
                0.0,
            ).astype(np.float32)

            safe_lo = np.minimum(dz_lo, 0.0)
            safe_hi = np.maximum(dz_hi, 0.0)
            rows_q = np.linspace(0.0, float((Hg - 1) * uv_step), H, dtype=np.float32)[:, None].repeat(W, axis=1)
            cols_q = np.linspace(0.0, float((Wg - 1) * uv_step), W, dtype=np.float32)[None, :].repeat(H, axis=0)
            orig_bic_xyz, orig_bic_ok = surf_orig.points_at(
                np.ascontiguousarray(rows_q, dtype=np.float32),
                np.ascontiguousarray(cols_q, dtype=np.float32),
            )
            orig_bic_in_box = (
                orig_bic_ok
                & (orig_bic_xyz[..., 0] >= -1e-3)
                & (orig_bic_xyz[..., 0] <= x_max_l0 + 1e-3)
                & (orig_bic_xyz[..., 1] >= -1e-3)
                & (orig_bic_xyz[..., 1] <= y_max_l0 + 1e-3)
                & (orig_bic_xyz[..., 2] >= -1e-3)
                & (orig_bic_xyz[..., 2] <= z_max_l0 + 1e-3)
            )
            mask_orig_u8 = np.ascontiguousarray(ok_orig, dtype=np.uint8)
            x_rep_nat, y_rep_nat, z_rep_nat = x.copy(), y.copy(), z.copy()

            for it_damp in range(8):
                dz_l0 = dz_stored_lvl * level_scale
                x_rep_o = np.where(ok_orig, np.where(in_scan_v, np.clip(x_orig + dz_l0 * nx_orig, 0.0, x_max_l0), x_orig), -1.0).astype(np.float32)
                y_rep_o = np.where(ok_orig, np.where(in_scan_v, np.clip(y_orig + dz_l0 * ny_orig, 0.0, y_max_l0), y_orig), -1.0).astype(np.float32)
                z_rep_o = np.where(ok_orig, np.where(in_scan_v, np.clip(z_orig + dz_l0 * nz_orig, 0.0, z_max_l0), z_orig), -1.0).astype(np.float32)

                x_lin = _upsample_stored_to_native(x_rep_o, ok_orig, H, W, uv_step)
                y_lin = _upsample_stored_to_native(y_rep_o, ok_orig, H, W, uv_step)
                z_lin = _upsample_stored_to_native(z_rep_o, ok_orig, H, W, uv_step)
                dz_lin_lvl = np.where(
                    valid, ((x_lin - x) * nx + (y_lin - y) * ny + (z_lin - z) * nz) / level_scale, 0.0
                ).astype(np.float32)

                xyz_rep_o = np.ascontiguousarray(np.stack([x_rep_o, y_rep_o, z_rep_o], axis=-1), dtype=np.float32)
                rep_surf = tifxyz.Surface(xyz_rep_o, mask=mask_orig_u8, scale=surf_orig.scale)
                rep_bic_xyz, rep_bic_ok = rep_surf.points_at(
                    np.ascontiguousarray(rows_q, dtype=np.float32),
                    np.ascontiguousarray(cols_q, dtype=np.float32),
                )
                use_bic = valid & orig_bic_in_box & rep_bic_ok
                dz_bic_lvl = np.where(
                    use_bic,
                    (
                        (rep_bic_xyz[..., 0] - orig_bic_xyz[..., 0]) * nx
                        + (rep_bic_xyz[..., 1] - orig_bic_xyz[..., 1]) * ny
                        + (rep_bic_xyz[..., 2] - orig_bic_xyz[..., 2]) * nz
                    )
                    / level_scale,
                    dz_lin_lvl,
                ).astype(np.float32)

                x_rep_nat = np.where(use_bic, rep_bic_xyz[..., 0], x_lin).astype(np.float32)
                y_rep_nat = np.where(use_bic, rep_bic_xyz[..., 1], y_lin).astype(np.float32)
                z_rep_nat = np.where(use_bic, rep_bic_xyz[..., 2], z_lin).astype(np.float32)
                dz_eff_lvl = np.where(use_bic, dz_bic_lvl, dz_lin_lvl).astype(np.float32)

                bad_corr = valid & (
                    (dz_lin_lvl < safe_lo - 1e-3)
                    | (dz_lin_lvl > safe_hi + 1e-3)
                    | (dz_bic_lvl < safe_lo - 1e-3)
                    | (dz_bic_lvl > safe_hi + 1e-3)
                )
                bad_oob = valid & (
                    (x_rep_nat < -1e-3)
                    | (x_rep_nat > x_max_l0 + 1e-3)
                    | (y_rep_nat < -1e-3)
                    | (y_rep_nat > y_max_l0 + 1e-3)
                    | (z_rep_nat < -1e-3)
                    | (z_rep_nat > z_max_l0 + 1e-3)
                )
                bad = bad_corr | bad_oob
                if not bad.any():
                    break
                bi, bj = np.where(bad)
                rf = rows_q[bi, bj]
                cf = cols_q[bi, bj]
                bad_v = np.zeros((H_orig, W_orig), dtype=bool)
                r0 = np.clip(np.floor(rf).astype(np.int32), 0, H_orig - 1)
                c0 = np.clip(np.floor(cf).astype(np.int32), 0, W_orig - 1)
                for dr in (0, 1):
                    rr = np.clip(r0 + dr, 0, H_orig - 1)
                    for dc in (0, 1):
                        cc = np.clip(c0 + dc, 0, W_orig - 1)
                        bad_v[rr, cc] = True
                if it_damp < 7:
                    dz_stored_lvl = np.where(bad_v, dz_stored_lvl * 0.5, dz_stored_lvl).astype(np.float32)
                else:
                    dz_stored_lvl = np.where(bad_v, 0.0, dz_stored_lvl).astype(np.float32)

            # Finalize reopened native surface after any final zeroing on iteration 7
            dz_l0 = dz_stored_lvl * level_scale
            x_rep_o = np.where(ok_orig, np.where(in_scan_v, np.clip(x_orig + dz_l0 * nx_orig, 0.0, x_max_l0), x_orig), -1.0).astype(np.float32)
            y_rep_o = np.where(ok_orig, np.where(in_scan_v, np.clip(y_orig + dz_l0 * ny_orig, 0.0, y_max_l0), y_orig), -1.0).astype(np.float32)
            z_rep_o = np.where(ok_orig, np.where(in_scan_v, np.clip(z_orig + dz_l0 * nz_orig, 0.0, z_max_l0), z_orig), -1.0).astype(np.float32)
            x_lin = _upsample_stored_to_native(x_rep_o, ok_orig, H, W, uv_step)
            y_lin = _upsample_stored_to_native(y_rep_o, ok_orig, H, W, uv_step)
            z_lin = _upsample_stored_to_native(z_rep_o, ok_orig, H, W, uv_step)
            xyz_rep_o = np.ascontiguousarray(np.stack([x_rep_o, y_rep_o, z_rep_o], axis=-1), dtype=np.float32)
            rep_surf = tifxyz.Surface(xyz_rep_o, mask=mask_orig_u8, scale=surf_orig.scale)
            rep_bic_xyz, rep_bic_ok = rep_surf.points_at(
                np.ascontiguousarray(rows_q, dtype=np.float32),
                np.ascontiguousarray(cols_q, dtype=np.float32),
            )
            use_bic = valid & orig_bic_in_box & rep_bic_ok
            x_rep_nat = np.where(use_bic, rep_bic_xyz[..., 0], x_lin).astype(np.float32)
            y_rep_nat = np.where(use_bic, rep_bic_xyz[..., 1], y_lin).astype(np.float32)
            z_rep_nat = np.where(use_bic, rep_bic_xyz[..., 2], z_lin).astype(np.float32)
            dz_eff_lvl = np.where(
                use_bic,
                (
                    (rep_bic_xyz[..., 0] - orig_bic_xyz[..., 0]) * nx
                    + (rep_bic_xyz[..., 1] - orig_bic_xyz[..., 1]) * ny
                    + (rep_bic_xyz[..., 2] - orig_bic_xyz[..., 2]) * nz
                )
                / level_scale,
                np.where(valid, ((x_lin - x) * nx + (y_lin - y) * ny + (z_lin - z) * nz) / level_scale, 0.0),
            ).astype(np.float32)

            xyz_rep_lvl = np.ascontiguousarray(
                np.stack([x_rep_nat / level_scale, y_rep_nat / level_scale, z_rep_nat / level_scale], axis=-1),
                dtype=np.float32,
            )
            ct_rep_raw = grid.sample_grid(
                [glevel],
                xyz=xyz_rep_lvl,
                order=1,
                offsets=(0.0,),
                pixels=valid.astype(np.uint8),
            ).values[0]
            ct_rep = _ct_stack_to_uint8(ct_rep_raw, reader.dtype)

    tilt_deg = detect_fiber_tilt_deg(ct_stack[max_off], voxel_um=float(voxel_um) * eff_vx_per_px)
    valley_cross_pct = compute_valley_crossing_pct(
        b_stack, dz_eff_lvl, valid, max_off=max_off, valley_thr=valley_thr
    )

    # Convert level-k voxel drift to physical level-0 voxels before applying 2.0 / 4.5 vx thresholds
    abs_drift = np.abs(dz_atlas[valid]) * level_scale
    valid_vertex_pct = float(valid.sum() / max(int(ok.sum()), 1) * 100.0)
    pct_on_sheet_2vx = float((abs_drift <= 2.0).mean() * 100.0) if valid.any() else 0.0
    pct_drifted_45vx = float((abs_drift > 4.5).mean() * 100.0) if valid.any() else 0.0
    yy, xx = np.indices((H, W))
    kf_rep = np.clip(dz_eff_lvl + float(max_off), 0.0, float(D_b - 1))
    k0_rep = np.floor(kf_rep).astype(np.int32)
    k1_rep = np.minimum(k0_rep + 1, D_b - 1)
    w1_rep = (kf_rep - k0_rep).astype(np.float32)
    b_rep_map = (1.0 - w1_rep) * b_stack[k0_rep, yy, xx] + w1_rep * b_stack[k1_rep, yy, xx]
    mean_band_raw = float(b_stack[max_off][valid].mean()) if valid.any() else 0.0
    mean_band_rep = float(b_rep_map[valid].mean()) if valid.any() else 0.0
    aff_mean = float((aff_sum / denom)[valid].mean()) if (has_aff and valid.any()) else None

    if not scale_res["pr2686_pass"]:
        verdict = "FAIL_PR2686_SCALE_MISMATCH"
    elif not valid.any():
        verdict = "FAIL_NO_VOLUME_OVERLAP"
    elif pct_drifted_45vx > 5.0:
        verdict = "SHEET_JUMP_OR_DRIFT_DETECTED_NEEDS_FIX"
    elif pct_drifted_45vx > 1.0 or mean_band_raw < 0.40:
        verdict = "MINOR_DRIFT_REPAIR_RECOMMENDED"
    else:
        verdict = "PASS_VERIFIED_SINGLE_SHEET"

    report = {
        "tifxyz": str(tdir),
        "verdict": verdict,
        "scale_guard": scale_res,
        "zarr_level": zarr_level,
        "voxel_um": round(float(voxel_um), 3),
        "native_shape": [H, W],
        "effective_vx_per_px": round(eff_vx_per_px, 3),
        "valid_vertex_pct": round(valid_vertex_pct, 2),
        "sparse_tiles": len(tiles),
        "elapsed_s": round(time.time() - t0, 1),
        "pct_within_2vx_of_sheet": round(pct_on_sheet_2vx, 2),
        "pct_drifted_gt_4_5vx": round(pct_drifted_45vx, 2),
        "mean_sheet_prob_raw": round(mean_band_raw, 4),
        "mean_sheet_prob_repaired": round(mean_band_rep, 4),
        "band_prob_lift": round(mean_band_rep - mean_band_raw, 4),
        "repair_valley_crossing_pct": round(valley_cross_pct, 2),
        "mean_3d_same_sheet_affinity": round(aff_mean, 4) if aff_mean is not None else None,
        "g3_hv_recto_span": round(hv_span, 2),
        "dominant_fiber_tilt_deg": round(tilt_deg, 1),
    }

    def _norm8(a: np.ndarray) -> np.ndarray:
        nz_a = a[a > 0]
        p1, p99 = np.percentile(nz_a, [1, 99]) if nz_a.size > 100 else (0.0, 255.0)
        return np.clip((a.astype(np.float32) - p1) / max(p99 - p1, 1.0) * 255.0, 0, 255).astype(np.uint8)

    raw_rgb = cv2.cvtColor(_norm8(ct_stack[max_off]), cv2.COLOR_GRAY2BGR)
    rep_rgb = cv2.cvtColor(_norm8(ct_rep), cv2.COLOR_GRAY2BGR)
    drift_rgb = cv2.applyColorMap(
        np.clip((dz_atlas + max_off) / (2.0 * max_off) * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO
    )
    sc_v = min(1400.0 / max(W, 1), 1400.0 / max(H, 1), 4.0)
    nh, nw = max(256, int(round(H * sc_v))), max(256, int(round(W * sc_v)))

    def _lbl(im: np.ndarray, txt: str) -> np.ndarray:
        r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR if nw > W else cv2.INTER_AREA)
        cv2.rectangle(r, (0, 0), (nw, 26), (15, 15, 15), -1)
        cv2.putText(r, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        return r

    diag = np.vstack(
        [
            _lbl(
                raw_rgb,
                f"RAW CT | verdict={verdict} | band={mean_band_raw:.3f} | drift>4.5vx={pct_drifted_45vx:.1f}% | tilt={tilt_deg:+.1f}deg",
            ),
            _lbl(drift_rgb, f"ATLAS DRIFT MAP dz in [-{max_off}..+{max_off}] (level {zarr_level})"),
            _lbl(
                rep_rgb,
                f"REPAIRED CT | band={mean_band_rep:.3f} ({mean_band_rep - mean_band_raw:+.3f}) | valley_cross={valley_cross_pct:.2f}%",
            ),
        ]
    )
    cv2.imwrite(str(out_dir / "same_sheet_verification.png"), diag)

    if fix and valid.any():
        export_repaired_tifxyz(
            tdir,
            out_dir / "repaired_tifxyz",
            dz_stored_lvl * level_scale,
            report,
            uv_step=1,
            vol_bounds_l0=(z_max_l0, y_max_l0, x_max_l0),
        )
        report["repaired_tifxyz"] = str(out_dir / "repaired_tifxyz")
    (out_dir / "same_sheet_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
