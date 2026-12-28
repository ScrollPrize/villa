"""Dense fibre labels for atlas_surface training: storage encoding, decoding, O_h transforms and reading.

Labels come from the AFV v2 fibre model (Qualzz20/afv_fiber_9um_v2) and are written by `build_fiber_labels.py`.
Each voxel stores four uint8 channels (CZYX):

  0  P(horizontal fibre), quantised to 32 levels: round(31 p) * 8, so 0..248;  MISSING (255) = no label here
  1  P(vertical fibre), same quantisation
     These are the AFV model's horizontal and vertical classes. Its 'intersection' class is not used: voxels where it
     is the most likely class are stored as MISSING in all four channels, so they carry no label.
  2  fibre axis u  } octahedral code of the sign-free unit axis d (z, y, x), sign chosen so that d_z >= 0:
  3  fibre axis v  } u = d_y / |d|_1, v = d_x / |d|_1, each mapped to 1..255; 0 where P(H) + P(V) < 0.5

The axis is the AFV model's one fibre direction per voxel (it does not give one per family). Decoding the 2-byte axis
is within 1 degree of the model's output (measured median 0.26 degrees).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MISSING = 255
CHANNELS = ("p_h", "p_v", "axis_u", "axis_v")  # array names of the four channels in a legacy label group
CLEAN_CHANNELS = ("p_h", "p_v", "axis_u", "axis_v", "cl_h", "cl_v")  # 6-ch clean dual-masked concentric store
PROB_LEVELS = 31
AXIS_MIN_PRESENCE = 0.5


def encode_clean_fiber_labels(
    p_h: torch.Tensor,
    p_v: torch.Tensor,
    cl_h: torch.Tensor,
    cl_v: torch.Tensor,
    axis_zyx: torch.Tensor,
    valid_h: torch.Tensor,
    valid_v: torch.Tensor,
) -> torch.Tensor:
    """Encode clean dual-masked concentric H/V fiber labels into `(6, Z, Y, X)` uint8:
      0: p_h  (0..248 on `valid_h`, MISSING=255 elsewhere)
      1: p_v  (0..248 on `valid_v`, MISSING=255 elsewhere)
      2, 3: axis_u, axis_v octahedral unit tangent where strictly ONE family is positive (>=0.5), 0 elsewhere
      4: cl_h (0..248 centerline tent on `valid_h`, MISSING=255 elsewhere)
      5: cl_v (0..248 centerline tent on `valid_v`, MISSING=255 elsewhere)
    """
    vh = valid_h.bool()
    vv = valid_v.bool()
    d = axis_zyx.float()
    d_norm = d.norm(dim=0, keepdim=True)
    d = d / d_norm.clamp_min(1e-8)
    d = d * torch.where(d[0:1] < 0, -1.0, 1.0)
    l1 = d.abs().sum(0).clamp_min(1e-8)
    pos_h = vh & (p_h >= AXIS_MIN_PRESENCE)
    pos_v = vv & (p_v >= AXIS_MIN_PRESENCE)
    has_axis = (pos_h ^ pos_v) & (d_norm[0] > 1e-4)
    u = torch.where(has_axis, ((d[1] / l1 + 1.0) * 127.5).round().clamp(1, 255), 0.0)
    v = torch.where(has_axis, ((d[2] / l1 + 1.0) * 127.5).round().clamp(1, 255), 0.0)
    q = lambda x: (x.float().clamp(0, 1) * PROB_LEVELS).round() * 8
    c0 = torch.where(vh, q(p_h), float(MISSING))
    c1 = torch.where(vv, q(p_v), float(MISSING))
    c4 = torch.where(vh, q(cl_h), float(MISSING))
    c5 = torch.where(vv, q(cl_v), float(MISSING))
    return torch.stack([c0, c1, u, v, c4, c5]).to(torch.uint8)


def encode_fiber_labels(
    p_h: torch.Tensor, p_v: torch.Tensor, axis_zyx: torch.Tensor, *, ignore: torch.Tensor | None = None
) -> torch.Tensor:
    """(Z,Y,X) probabilities and a (3,Z,Y,X) axis (any length, any sign) -> (4,Z,Y,X) uint8 code.
    Voxels in `ignore` (bool, Z,Y,X) are stored as MISSING: unlabelled."""
    d = axis_zyx.float()
    d = d / d.norm(dim=0, keepdim=True).clamp_min(1e-8)
    d = d * torch.where(d[0:1] < 0, -1.0, 1.0)
    l1 = d.abs().sum(0).clamp_min(1e-8)
    has_axis = (p_h + p_v) >= AXIS_MIN_PRESENCE
    u = torch.where(has_axis, ((d[1] / l1 + 1.0) * 127.5).round().clamp(1, 255), 0.0)
    v = torch.where(has_axis, ((d[2] / l1 + 1.0) * 127.5).round().clamp(1, 255), 0.0)
    q = lambda p: (p.float().clamp(0, 1) * PROB_LEVELS).round() * 8
    code = torch.stack([q(p_h), q(p_v), u, v])
    if ignore is not None:
        code = torch.where(ignore.unsqueeze(0), float(MISSING), code)
    return code.to(torch.uint8)


def decode_fiber_labels(code: torch.Tensor) -> dict[str, torch.Tensor]:
    """(..., 4 or 6, Z, Y, X) uint8 -> p_h, p_v (float, 0 where missing), axis (..., 3, Z, Y, X) unit zyx,
    valid (bool: labelled voxel), valid_h (bool), valid_v (bool), has_axis (bool),
    and for 6-ch clean stores also `cl_h`, `cl_v` (float centerline tents)."""
    c = code.to(torch.int16)
    is_clean6 = code.shape[-4] >= 6
    if is_clean6:
        valid_h = c[..., 0, :, :, :] != MISSING
        valid_v = c[..., 1, :, :, :] != MISSING
        valid = valid_h | valid_v
    else:
        valid = c[..., 0, :, :, :] != MISSING
        valid_h = valid
        valid_v = valid
    p_h = torch.where(valid_h, c[..., 0, :, :, :].float() / (8 * PROB_LEVELS), 0.0)
    p_v = torch.where(valid_v, c[..., 1, :, :, :].float() / (8 * PROB_LEVELS), 0.0)
    has_axis = valid & (c[..., 2, :, :, :] > 0) & (c[..., 2, :, :, :] != MISSING)
    u = c[..., 2, :, :, :].float() / 127.5 - 1.0
    v = c[..., 3, :, :, :].float() / 127.5 - 1.0
    z = (1.0 - u.abs() - v.abs()).clamp_min(0.0)
    axis = torch.stack([z, u, v], dim=-4)
    axis = axis / axis.norm(dim=-4, keepdim=True).clamp_min(1e-8)
    axis = torch.where(has_axis.unsqueeze(-4), axis, 0.0)
    out = {
        "p_h": p_h,
        "p_v": p_v,
        "axis": axis,
        "valid": valid,
        "valid_h": valid_h,
        "valid_v": valid_v,
        "has_axis": has_axis,
    }
    if is_clean6:
        vh_cl = valid_h & (c[..., 4, :, :, :] != MISSING)
        vv_cl = valid_v & (c[..., 5, :, :, :] != MISSING)
        out["cl_h"] = torch.where(vh_cl, c[..., 4, :, :, :].float() / (8 * PROB_LEVELS), 0.0)
        out["cl_v"] = torch.where(vv_cl, c[..., 5, :, :, :].float() / (8 * PROB_LEVELS), 0.0)
    return out


def _decode_and_oh_batch_4(
    code: torch.Tensor, flips: torch.Tensor, perm: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t = decode_fiber_labels(code)
    axis = t["axis"]
    b = axis.shape[0]
    sign = torch.where(flips, -1.0, 1.0).to(axis.dtype).view(b, 3, 1, 1, 1)
    signed = axis * sign
    idx = perm.to(torch.long).view(b, 3, 1, 1, 1).expand_as(signed)
    axis_oh = signed.gather(1, idx)
    return t["p_h"], t["p_v"], axis_oh, t["valid"], t["valid_h"], t["valid_v"], t["has_axis"]


def _decode_and_oh_batch_6(
    code: torch.Tensor, flips: torch.Tensor, perm: torch.Tensor
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    t = decode_fiber_labels(code)
    axis = t["axis"]
    b = axis.shape[0]
    sign = torch.where(flips, -1.0, 1.0).to(axis.dtype).view(b, 3, 1, 1, 1)
    signed = axis * sign
    idx = perm.to(torch.long).view(b, 3, 1, 1, 1).expand_as(signed)
    axis_oh = signed.gather(1, idx)
    return (
        t["p_h"], t["p_v"], axis_oh, t["valid"], t["valid_h"], t["valid_v"],
        t["has_axis"], t["cl_h"], t["cl_v"],
    )


_decode_and_oh_batch_4_compiled = None
_decode_and_oh_batch_6_compiled = None


@torch.no_grad()
def decode_fiber_labels_oh(code: torch.Tensor, flips, perm) -> dict[str, torch.Tensor]:
    """Batched decode + O_h axis component transform, compiled on CUDA (zero Python per-cube loop)."""
    global _decode_and_oh_batch_4_compiled, _decode_and_oh_batch_6_compiled
    dev = code.device
    flips_t = (
        flips.to(device=dev, dtype=torch.bool, non_blocking=True)
        if torch.is_tensor(flips)
        else torch.tensor(flips, device=dev, dtype=torch.bool)
    )
    perm_t = (
        perm.to(device=dev, dtype=torch.long, non_blocking=True)
        if torch.is_tensor(perm)
        else torch.tensor(perm, device=dev, dtype=torch.long)
    )
    if code.shape[-4] >= 6:
        if code.is_cuda:
            if _decode_and_oh_batch_6_compiled is None:
                _decode_and_oh_batch_6_compiled = torch.compile(_decode_and_oh_batch_6, dynamic=False)
            p_h, p_v, axis, valid, valid_h, valid_v, has_axis, cl_h, cl_v = _decode_and_oh_batch_6_compiled(
                code, flips_t, perm_t
            )
        else:
            p_h, p_v, axis, valid, valid_h, valid_v, has_axis, cl_h, cl_v = _decode_and_oh_batch_6(
                code, flips_t, perm_t
            )
        return {
            "p_h": p_h, "p_v": p_v, "axis": axis, "valid": valid,
            "valid_h": valid_h, "valid_v": valid_v, "has_axis": has_axis,
            "cl_h": cl_h, "cl_v": cl_v,
        }
    if code.is_cuda:
        if _decode_and_oh_batch_4_compiled is None:
            _decode_and_oh_batch_4_compiled = torch.compile(_decode_and_oh_batch_4, dynamic=False)
        p_h, p_v, axis, valid, valid_h, valid_v, has_axis = _decode_and_oh_batch_4_compiled(code, flips_t, perm_t)
    else:
        p_h, p_v, axis, valid, valid_h, valid_v, has_axis = _decode_and_oh_batch_4(code, flips_t, perm_t)
    return {
        "p_h": p_h, "p_v": p_v, "axis": axis, "valid": valid,
        "valid_h": valid_h, "valid_v": valid_v, "has_axis": has_axis,
    }


def oh_vector_components(vec: torch.Tensor, flips, perm, *, dim: int = -4) -> torch.Tensor:
    """The component part of the O_h transform `dataset.apply_oh_np_crop` applies to normals, for a zyx vector field
    whose voxels were already transformed: negate the flipped axes' components, then reorder the components by perm."""
    dim = dim % vec.dim()
    shape = [1] * vec.dim()
    shape[dim] = 3
    sign = torch.tensor([-1.0 if bool(f) else 1.0 for f in flips], device=vec.device, dtype=vec.dtype).view(shape)
    out = vec * sign
    perm = [int(p) for p in perm]
    if perm != [0, 1, 2]:
        out = out.index_select(dim, torch.tensor(perm, device=vec.device))
    return out


def oh_code_np(code: np.ndarray, flips, perm) -> np.ndarray:
    """The voxel part of the O_h transform (as `dataset.apply_oh_np_vol`) for a (4, Z, Y, X) label code. The axis
    components are transformed after decoding, by `oh_vector_components`."""
    out = code
    flip_axes = [a + 1 for a, f in enumerate(flips) if f]
    if flip_axes:
        out = np.flip(out, axis=flip_axes)
    if tuple(int(p) for p in perm) != (0, 1, 2):
        out = np.transpose(out, (0, *(int(p) + 1 for p in perm)))
    return np.ascontiguousarray(out)


def _blur_stencil(x: torch.Tensor, taps: tuple[float, ...]) -> torch.Tensor:
    """Separable 1-D filter `taps` (odd length, centred) along the last three dims, zero padded: shifted-slice sums,
    which torch.compile fuses into one stencil kernel per axis (~8x faster than conv3d's fp32 kernel at 192³)."""
    r = len(taps) // 2
    for d in range(x.ndim - 3, x.ndim):
        pad = [0, 0] * 3
        pad[2 * (x.ndim - 1 - d)] = r
        pad[2 * (x.ndim - 1 - d) + 1] = r
        xp = torch.nn.functional.pad(x, pad)
        n = x.shape[d]
        acc = xp.narrow(d, 0, n) * taps[0]
        for i in range(1, len(taps)):
            acc = acc + xp.narrow(d, i, n) * taps[i]
        x = acc
    return x


_blur_stencil_compiled = None


def _blur_zero(t: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur over the last three dims of a (..., Z, Y, X) tensor, zero outside (no fibre is assumed
    beyond the crop); radius ceil(3 sigma), taps normalised to sum 1."""
    global _blur_stencil_compiled
    taps = _gauss_taps(sigma)
    x = t.float()
    if x.is_cuda:
        if _blur_stencil_compiled is None:
            _blur_stencil_compiled = torch.compile(_blur_stencil, dynamic=False)
        return _blur_stencil_compiled(x, taps)
    return _blur_stencil(x, taps)


@torch.no_grad()
def line_heatmap(line: torch.Tensor, body: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian ridge on centre lines: exp(-d^2 / 2 sigma^2) with d the distance to the nearest `line` voxel (exact GPU
    EDT, vc_reader), zero outside the fibre `body`. line, body: bool (Z, Y, X); returns float32 (Z, Y, X)."""
    if not line.is_cuda and not bool(line.any()):
        return torch.zeros(line.shape, dtype=torch.float32, device=line.device)
    from vc_reader import transforms as vt

    has_line = line.any()
    d = vt.DistanceTransform(mode="inside")((~line)[None])[0].float()
    h = torch.exp(-0.5 * (d / float(sigma)).square()) * (body | line).float()
    return torch.where(has_line, h, 0.0)


@torch.no_grad()
def line_tent(line: torch.Tensor, known: torch.Tensor, reach: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Tent around centre lines, max(0, 1 - d / reach) with d the distance to the nearest `line` voxel (exact GPU EDT,
    vc_reader): a truncated distance transform scaled to [0, 1], 1 on the line. Also returns `unsure`, the voxels whose
    value is not certain because a line could lie closer than min(d, reach) in a voxel that is not `known` (unlabelled,
    ignored, or outside the crop). line, known: bool (Z, Y, X); returns (float32 target, bool unsure). Zero CUDA sync."""
    from vc_reader import transforms as vt

    edt = vt.DistanceTransform(mode="inside")
    r = float(reach)
    has_line = line.any()
    d_raw = edt((~line)[None])[0].float()
    d = torch.where(has_line, d_raw, r).clamp(max=r)
    k = torch.nn.functional.pad(known.to(torch.uint8), (1, 1, 1, 1, 1, 1)).bool()  # outside the crop is unknown
    to_unknown = edt(k[None])[0][1:-1, 1:-1, 1:-1].float()
    return 1.0 - d / r, to_unknown < d


@torch.no_grad()
def thin_fiber_mask(
    p: torch.Tensor, axis: torch.Tensor, *, sigma: float = 2.0, half_width: float = 0.6, min_voxels: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Thin one family's fibre labels to ~1-voxel centre lines: returns (line, ignore), bool (Z, Y, X).

    p: (Z, Y, X) label probability of the family; axis: (3, Z, Y, X) unit fibre axis in the same frame (after O_h).
    The fibre mask is P > 0.5. Its Gaussian-weighted local centroid (`sigma`) gives an offset field pointing back to the
    fibre centre; a mask voxel is on the line if, along both directions perpendicular to the axis, that offset changes
    sign within +-`half_width` of the voxel. Nothing is compared along the axis, so lines keep the fibre's length.
    26-connected line pieces with fewer than `min_voxels` voxels are dropped from the line and returned as `ignore`.
    On 24 crops (local e76): ~1.5 line voxels per voxel of fibre length, median 95% of each fibre's length kept."""
    line, ignore = thin_fiber_masks(p[None], axis[None], sigma=sigma, half_width=half_width, min_voxels=min_voxels)
    return line[0], ignore[0]


def _gauss_taps(sigma: float) -> tuple[float, ...]:
    r = max(1, int(np.ceil(3.0 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1, dtype=np.float64) / sigma) ** 2)
    return tuple(float(v) for v in (k / k.sum()).astype(np.float32))


def _thin_core(p: torch.Tensor, axis: torch.Tensor, taps: tuple[float, ...], half_width: float) -> torch.Tensor:
    """The centre-line test of `thin_fiber_masks` without the small-piece step: bool (N, Z, Y, X)."""
    fat = (p > 0.5).float()
    shape = tuple(int(v) for v in p.shape[1:])
    base = torch.stack(torch.meshgrid(*(torch.arange(v, device=p.device, dtype=torch.float32) for v in shape),
                                      indexing="ij"))
    blurred = _blur_stencil(torch.cat([fat[:, None], fat[:, None] * base[None]], dim=1), taps)  # (N, 4, Z, Y, X)
    m0 = blurred[:, :1].clamp_min(1e-6)
    off = blurred[:, 1:] / m0 - base[None]
    a = axis.float()
    e = torch.nn.functional.one_hot(a.abs().argmin(1), 3).permute(0, 4, 1, 2, 3).float()
    u = torch.nn.functional.normalize(torch.cross(a, e, dim=1), dim=1)
    w = torch.cross(a, u, dim=1)
    scale = torch.tensor([2.0 / max(v - 1, 1) for v in shape], device=p.device).view(1, 3, 1, 1, 1)
    line = fat > 0
    for d in (u, w):
        for sg in (-1.0, 1.0):
            grid = ((base[None] + sg * half_width * d) * scale - 1.0).flip(1).permute(0, 2, 3, 4, 1)
            o = torch.nn.functional.grid_sample(off, grid, mode="bilinear", padding_mode="border", align_corners=True)
            c = (o * d).sum(1)
            line = line & ((c >= 0) if sg < 0 else (c <= 0))
    return line


_thin_core_compiled = None


@torch.no_grad()
def thin_fiber_masks(
    p: torch.Tensor, axis: torch.Tensor, *, sigma: float = 2.0, half_width: float = 0.6, min_voxels: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`thin_fiber_mask` for a batch: p (N, Z, Y, X), axis (N, 3, Z, Y, X); returns (line, ignore), bool (N, Z, Y, X).
    On CUDA the line test runs as one torch.compile'd graph (fused stencils and elementwise work)."""
    global _thin_core_compiled
    from vc_reader import transforms as vt

    taps = _gauss_taps(sigma)
    if p.is_cuda:
        if _thin_core_compiled is None:
            _thin_core_compiled = torch.compile(_thin_core, dynamic=False)
        line = _thin_core_compiled(p, axis, taps, float(half_width))
    else:
        line = _thin_core(p, axis, taps, float(half_width))
    n = line.shape[0]
    if min_voxels > 1:
        from vesuvius.neural_tracing.winding_models.kernels.components import filter_small_cc_3d

        lab = vt.ConnectedComponents(connectivity=26)(line.to(torch.uint8))  # labels restart per volume
        return filter_small_cc_3d(lab, int(min_voxels))
    return line, torch.zeros_like(line)


class FiberLabelStore:
    """Reads label crops from a `build_fiber_labels.py` (4-ch) or clean concentric H/V (6-ch) output folder:
    `grid/<scroll>.zarr` for training/validation windows and `pseudo/<key>.zarr` for pseudo cubes.
    Each reader process should own its own store."""

    def __init__(self, root: str | Path, cache_mb: int = 64, channels: tuple[str, ...] | None = None):
        """`channels`: read only these arrays (default: all channels of the store's format)."""
        self.root = Path(root)
        self.cache_mb = int(cache_mb)
        self._arrays: dict[str, list | None] = {}
        self._mem = None
        self.channels = tuple(channels) if channels else self._detect_channels()

    def _detect_channels(self) -> tuple[str, ...]:
        meta_p = self.root / "meta.json"
        if meta_p.is_file():
            import json
            try:
                m = json.loads(meta_p.read_text())
                if m.get("channels"):
                    return tuple(str(c) for c in m["channels"])
            except Exception:
                pass
        grid_dir = self.root / "grid"
        if grid_dir.is_dir():
            for zp in sorted(grid_dir.glob("*.zarr")):
                if all((zp / name / ".zarray").is_file() for name in CLEAN_CHANNELS):
                    return CLEAN_CHANNELS
                if all((zp / name / ".zarray").is_file() for name in CHANNELS):
                    return CHANNELS
        return CHANNELS

    def _open(self, rel: str) -> list | None:
        if rel not in self._arrays:
            from vc_reader.reader import MemoryCache, open_zarr

            path = self.root / rel
            if all((path / name / ".zarray").is_file() for name in self.channels):
                if self._mem is None:
                    self._mem = MemoryCache(self.cache_mb << 20)
                self._arrays[rel] = [
                    open_zarr(str(path / name), memory_cache=self._mem, threads=1) for name in self.channels
                ]
            else:
                self._arrays[rel] = None
        return self._arrays[rel]

    def _read(self, rel: str, low_zyx, side: int) -> np.ndarray:
        """(C, side, side, side) uint8 (C=4 or 6); MISSING outside the stored region or where nothing was computed."""
        n_ch = len(self.channels)
        out = np.full((n_ch, side, side, side), MISSING, np.uint8)
        arrays = self._open(rel)
        if arrays is None:
            return out
        lo = np.asarray(low_zyx, dtype=np.int64)
        shape = np.asarray(arrays[0].shape, dtype=np.int64)
        a = np.maximum(lo, 0)
        b = np.minimum(lo + side, shape)
        if (b <= a).any():
            return out
        d = a - lo
        e = d + (b - a)
        for ch, arr in enumerate(arrays):
            out[ch, d[0]:e[0], d[1]:e[1], d[2]:e[2]] = np.asarray(arr[a[0]:b[0], a[1]:b[1], a[2]:b[2]])
        return out

    def read_window(self, scroll: str, low_zyx, side: int) -> np.ndarray:
        return self._read(f"grid/{scroll}.zarr", low_zyx, side)

    def read_pseudo(self, key: str, offset_zyx, side: int) -> np.ndarray:
        return self._read(f"pseudo/{key}.zarr", offset_zyx, side)


# ---------------------------------------------------------------------------------------------------------------------
# Clean concentric 3-shell H-fiber (ATLAS-30K) and thin-oval border-to-border V-fiber (Atlas-Q + AFV) builders
# ---------------------------------------------------------------------------------------------------------------------


def rasterize_concentric_hfiber_box(
    spans_3d: list[tuple[np.ndarray, np.ndarray, float]],
    links_3d: list[tuple[np.ndarray, np.ndarray, float]],
    patch_pts_zyx: np.ndarray,
    box_lo_zyx: np.ndarray,
    shape_zyx: tuple[int, int, int],
    *,
    half_n: float = 2.0,
    amb_pad_b: float = 4.0,
    amb_pad_n: float = 2.8,
    neg_width_b: float = 4.5,
    neg_max_dn: float = 2.2,
    tent_reach: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize approved along-sheet concentric 3-shell H-fiber mask inside a local bounding box.

    Args:
        spans_3d: list of `(pts_zyx (N,3), nrms_zyx (N,3), width_vx)` observed H-fiber spans in global ZYX.
        links_3d: list of `(pts_zyx (N,3), nrms_zyx (N,3), width_vx)` gap-bridging links (marked Amber ignore).
        patch_pts_zyx: `(M, 3)` global ZYX vertices of labeled patches (defines `on_patch` for Cyan along-sheet neg).
        box_lo_zyx: `(3,)` integer global ZYX origin of the output box.
        shape_zyx: `(D, H, W)` output box dimensions.

    Returns:
        `(pos_mask, amb_mask, neg_mask, cl_tent, axis_zyx)` where masks are bool `(D,H,W)`,
        `cl_tent` is float32 `[0, 1]`, and `axis_zyx` is float32 `(3, D, H, W)` unit tangent on `pos_mask`.
    """
    import math
    from scipy import ndimage as ndi

    D, H, W = (int(v) for v in shape_zyx)
    lo_g = np.asarray(box_lo_zyx, dtype=np.float32)

    # Dilated labeled-patch occupancy so Cyan along-sheet negatives stay strictly on a labeled patch
    on_patch = np.zeros((D, H, W), dtype=bool)
    if patch_pts_zyx.shape[0] > 0:
        pl = np.rint(patch_pts_zyx - lo_g[None, :]).astype(np.int32)
        inb = (pl[:, 0] >= 0) & (pl[:, 0] < D) & (pl[:, 1] >= 0) & (pl[:, 1] < H) & (pl[:, 2] >= 0) & (pl[:, 2] < W)
        if inb.any():
            on_patch[pl[inb, 0], pl[inb, 1], pl[inb, 2]] = True
            on_patch = ndi.binary_dilation(on_patch, iterations=3)

    cl_dist = np.full((D, H, W), 99.0, dtype=np.float32)
    pos_mask = np.zeros((D, H, W), dtype=bool)
    amb_mask = np.zeros((D, H, W), dtype=bool)
    neg_cand = np.zeros((D, H, W), dtype=bool)
    axis_zyx = np.zeros((3, D, H, W), dtype=np.float32)

    def _stamp(pts_g: np.ndarray, nrms: np.ndarray, width_vx: float, is_link: bool) -> None:
        if pts_g.shape[0] < 2:
            return
        pts = pts_g - lo_g[None, :]
        hw_b = max(1.5, 0.5 * float(width_vx))
        rad_b = hw_b + amb_pad_b + (0.0 if is_link else neg_width_b) + 1.5
        rad_n = half_n + amb_pad_n + 1.5
        rad_box = int(math.ceil(max(rad_b, rad_n, 4.0)))
        # Fast span-level AABB reject: skip entire spans outside the local macro-tile
        if (
            float(pts[:, 0].max()) < -rad_box or float(pts[:, 0].min()) >= D + rad_box
            or float(pts[:, 1].max()) < -rad_box or float(pts[:, 1].min()) >= H + rad_box
            or float(pts[:, 2].max()) < -rad_box or float(pts[:, 2].min()) >= W + rad_box
        ):
            return
        shape_hi = np.array([D, H, W], dtype=np.int32)
        step = max(1, min(4, len(pts) - 1))
        for k0 in range(0, len(pts) - 1, step):
            k1 = min(len(pts) - 1, k0 + step)
            a, b_pt = pts[k0], pts[k1]
            # Fast segment-level AABB reject before vector math
            lo = np.maximum(0, np.floor(np.minimum(a, b_pt) - rad_box).astype(np.int32))
            hi = np.minimum(shape_hi, np.ceil(np.maximum(a, b_pt) + rad_box + 1).astype(np.int32))
            if (hi <= lo).any():
                continue
            seg = b_pt - a
            L = float(np.linalg.norm(seg))
            if L < 1e-4 or L > 60.0:
                continue
            t_vec = (seg / L).astype(np.float32)
            n_avg = 0.5 * (nrms[k0] + nrms[k1])
            n_avg = n_avg - float(np.dot(n_avg, t_vec)) * t_vec
            nn = float(np.linalg.norm(n_avg))
            if nn < 1e-4:
                continue
            n_avg = (n_avg / nn).astype(np.float32)
            b_vec = np.cross(n_avg, t_vec).astype(np.float32)
            bn = float(np.linalg.norm(b_vec))
            if bn < 1e-5:
                continue
            b_vec /= bn
            # Broadcast 1D axes instead of allocating 3 full 3D meshgrid copies
            rz = (np.arange(lo[0], hi[0], dtype=np.float32) - a[0])[:, None, None]
            ry = (np.arange(lo[1], hi[1], dtype=np.float32) - a[1])[None, :, None]
            rx = (np.arange(lo[2], hi[2], dtype=np.float32) - a[2])[None, None, :]
            s_proj = rz * t_vec[0] + ry * t_vec[1] + rx * t_vec[2]
            s_cl = np.clip(s_proj, 0.0, L)
            dz, dy, dx = rz - s_cl * t_vec[0], ry - s_cl * t_vec[1], rx - s_cl * t_vec[2]
            d_n = np.abs(dz * n_avg[0] + dy * n_avg[1] + dx * n_avg[2])
            d_b = np.abs(dz * b_vec[0] + dy * b_vec[1] + dx * b_vec[2])
            d_cap = np.maximum(0.0, np.maximum(-s_proj, s_proj - L))

            ell_amb = np.sqrt((d_b / (hw_b + amb_pad_b)) ** 2 + (d_n / (half_n + amb_pad_n)) ** 2 + (d_cap / 3.5) ** 2)
            sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
            if is_link:
                amb_mask[sl] |= ell_amb <= 1.0
                continue
            ell_pos = np.sqrt((d_b / hw_b) ** 2 + (d_n / half_n) ** 2 + (d_cap / 1.5) ** 2)
            d_cl = np.sqrt(dz * dz + dy * dy + dx * dx)
            in_pos = ell_pos <= 1.0
            in_amb = ell_amb <= 1.0
            better = in_pos & (d_cl < cl_dist[sl])
            cl_dist[sl] = np.where(better, d_cl, cl_dist[sl])
            if better.any():
                axis_zyx[0][sl][better] = t_vec[0]
                axis_zyx[1][sl][better] = t_vec[1]
                axis_zyx[2][sl][better] = t_vec[2]
            pos_mask[sl] |= in_pos
            amb_mask[sl] |= in_amb
            neg_cand[sl] |= (
                (ell_amb > 1.0)
                & (d_b <= hw_b + amb_pad_b + neg_width_b)
                & (d_n <= neg_max_dn)
                & (d_cap <= 1.5)
            )

    for pts_g, nrms, wvx in spans_3d:
        _stamp(pts_g, nrms, wvx, is_link=False)
    for pts_g, nrms, wvx in links_3d:
        _stamp(pts_g, nrms, wvx, is_link=True)

    ign_amb = amb_mask & (~pos_mask)
    neg_mask = neg_cand & on_patch & (~pos_mask) & (~ign_amb)
    cl_tent = np.where(pos_mask, np.clip(1.0 - cl_dist / float(tent_reach), 0.0, 1.0), 0.0).astype(np.float32)
    return pos_mask, ign_amb, neg_mask, cl_tent, axis_zyx


def _gauss_kernel_1d(sigma: float, device: torch.device, truncate: float = 4.0) -> torch.Tensor:
    rad = int(truncate * float(sigma) + 0.5)
    x = torch.arange(-rad, rad + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / float(sigma)) ** 2)
    return k / k.sum()


_GAUSS_K_CACHE: dict[tuple[str, float, float, float], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


@torch.inference_mode()
def extract_vfiber_peaks_gpu(
    afv_code_gpu: torch.Tensor,
    *,
    min_peak: float = 0.25,
    seed_min_pv: float = 0.45,
) -> list[list[tuple[float, float, float, float, float]]] | None:
    """GPU-accelerated 3D separable Gaussian + 2D XY 5x5 local-max + 3x3 subpixel centroid + sparse axis decode.

    Runs in ~5 ms on CUDA instead of ~450 ms on CPU. Returns `peaks_by_z` or `None` when fewer than 200
    voxels reach `seed_min_pv`.
    """
    dev = afv_code_gpu.device
    c1 = afv_code_gpu[1]
    S = int(c1.shape[0])
    pv = torch.where(c1 != MISSING, c1.float() * (1.0 / (8.0 * PROB_LEVELS)), 0.0)
    if int((pv >= float(seed_min_pv)).sum().item()) < 200:
        return None

    key = (str(dev), 0.8, 1.2, 1.2)
    ks = _GAUSS_K_CACHE.get(key)
    if ks is None:
        kz = _gauss_kernel_1d(0.8, dev).view(1, 1, -1, 1, 1)
        ky = _gauss_kernel_1d(1.2, dev).view(1, 1, 1, -1, 1)
        kx = _gauss_kernel_1d(1.2, dev).view(1, 1, 1, 1, -1)
        ks = _GAUSS_K_CACHE[key] = (kz, ky, kx)
    kz, ky, kx = ks
    rz, ry, rx = kz.shape[2] // 2, ky.shape[3] // 2, kx.shape[4] // 2

    x = pv[None, None]
    x = F.conv3d(F.pad(x, (0, 0, 0, 0, rz, rz), mode="reflect"), kz)
    x = F.conv3d(F.pad(x, (0, 0, ry, ry, 0, 0), mode="reflect"), ky)
    x = F.conv3d(F.pad(x, (rx, rx, 0, 0, 0, 0), mode="reflect"), kx)
    pv_sm = x[0, 0]  # (S, S, S)

    # 2D XY 5x5 local max per Z slice (matches scipy maximum_filter size=(1, 5, 5))
    mx = F.max_pool2d(F.pad(pv_sm[:, None], (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)[:, 0]
    loc_max = (pv_sm == mx) & (pv_sm >= float(min_peak)) & (pv >= float(min_peak) * 0.8)

    nz = torch.nonzero(loc_max, as_tuple=False)  # (N, 3)
    if nz.shape[0] == 0:
        return [[] for _ in range(S)]

    pz, py, px = nz[:, 0], nz[:, 1], nz[:, 2]
    pad = F.pad(pv_sm, (1, 1, 1, 1), mode="constant", value=0.0)
    ws = torch.zeros(pz.shape[0], device=dev, dtype=torch.float32)
    wy = torch.zeros_like(ws)
    wx = torch.zeros_like(ws)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            w = pad[pz, py + (1 + dy), px + (1 + dx)]
            ws += w
            if dy != 0:
                wy += float(dy) * w
            if dx != 0:
                wx += float(dx) * w
    good_w = ws > 1e-6
    yc_all = torch.where(good_w, py.float() + wy / ws.clamp_min(1e-6), py.float())
    xc_all = torch.where(good_w, px.float() + wx / ws.clamp_min(1e-6), px.float())

    is_c6 = afv_code_gpu.shape[0] >= 6
    valid_p = afv_code_gpu[0, pz, py, px] != MISSING
    if is_c6:
        valid_p = valid_p | (afv_code_gpu[1, pz, py, px] != MISSING)
    c2_p = afv_code_gpu[2, pz, py, px]
    c3_p = afv_code_gpu[3, pz, py, px]
    has_ax = valid_p & (c2_p > 0) & (c2_p != MISSING)
    u_p = c2_p.float() / 127.5 - 1.0
    v_p = c3_p.float() / 127.5 - 1.0
    z_p = (1.0 - u_p.abs() - v_p.abs()).clamp_min(0.0)
    n_p = torch.sqrt(z_p * z_p + u_p * u_p + v_p * v_p).clamp_min(1e-8)
    az_all = torch.where(has_ax, z_p / n_p, 0.0)
    ay_all = torch.where(has_ax, u_p / n_p, 0.0)
    ax_all = torch.where(has_ax, v_p / n_p, 0.0)
    good_az = az_all >= 0.45
    az_safe = torch.where(good_az, az_all, 1.0)
    vy_all = torch.where(good_az, ay_all / az_safe, 0.0)
    vx_all = torch.where(good_az, ax_all / az_safe, 0.0)
    pv_all = pv[pz, py, px]

    # Single compact D2H transfer for all peaks
    packed = torch.stack((pz.float(), yc_all, xc_all, vy_all, vx_all, pv_all), dim=1).cpu().numpy()
    peaks_by_z: list[list[tuple[float, float, float, float, float]]] = [[] for _ in range(S)]
    for zi, yci, xci, vyi, vxi, pvi in zip(
        packed[:, 0].astype(np.int32).tolist(),
        packed[:, 1].tolist(),
        packed[:, 2].tolist(),
        packed[:, 3].tolist(),
        packed[:, 4].tolist(),
        packed[:, 5].tolist(),
    ):
        peaks_by_z[zi].append((yci, xci, vyi, vxi, pvi))
    return peaks_by_z


def track_clean_vfibers_cube(
    pv_raw: np.ndarray,
    axis_zyx: np.ndarray | None,
    normal_zyx: np.ndarray,
    *,
    afv_code: np.ndarray | None = None,
    precomputed_peaks: list[list[tuple[float, float, float, float, float]]] | None = None,
    min_peak: float = 0.25,
    seed_min_pv: float = 0.45,
    max_gap: int = 40,
    border_margin: float = 10.0,
    min_span_vx: float = 75.0,
    min_obs_frac: float = 0.55,
    hw_b_bounds: tuple[float, float] = (3.0, 5.2),
) -> list[dict[str, np.ndarray | float]]:
    """Extract border-to-border vertical fiber 1-vx centerlines + Atlas-Q sheet normals + measured along-sheet width.

    Splits merged AFV vertical blobs via 2D XY local-max peak tracking along Z (`linear_sum_assignment`),
    bridges wide H-fiber crossing dips (`max_gap=40` marked `obs=False` -> Amber links), and keeps ONLY tracks
    entering one cube face and exiting a different cube face (lateral exits allowed for tilted fibers).
    Accepts either dense `axis_zyx`, raw uint8 `afv_code`, or GPU `precomputed_peaks` + uint8 `pv_raw` (`c1`).
    """
    from scipy import ndimage as ndi
    from scipy.optimize import linear_sum_assignment

    S = int(pv_raw.shape[0])
    is_u8 = pv_raw.dtype == np.uint8
    if precomputed_peaks is not None:
        peaks_by_z = precomputed_peaks
    else:
        pv_f = (
            np.where(pv_raw != MISSING, pv_raw.astype(np.float32) * (1.0 / (8.0 * PROB_LEVELS)), 0.0)
            if is_u8
            else np.asarray(pv_raw, dtype=np.float32)
        )
        pv_sm = ndi.gaussian_filter(pv_f, sigma=(0.8, 1.2, 1.2))
        loc_max = (pv_sm == ndi.maximum_filter(pv_sm, size=(1, 5, 5))) & (pv_sm >= min_peak) & (pv_f >= min_peak * 0.8)

        pz, py, px = np.nonzero(loc_max)
        peaks_by_z = [[] for _ in range(S)]
        if pz.size > 0:
            pad = np.pad(pv_sm, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
            ws = np.zeros(pz.size, dtype=np.float32)
            wy = np.zeros(pz.size, dtype=np.float32)
            wx = np.zeros(pz.size, dtype=np.float32)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    w = pad[pz, py + (1 + dy), px + (1 + dx)]
                    ws += w
                    if dy != 0:
                        wy += float(dy) * w
                    if dx != 0:
                        wx += float(dx) * w
            good_w = ws > 1e-6
            yc_all = np.where(good_w, py.astype(np.float32) + wy / np.where(good_w, ws, 1.0), py.astype(np.float32))
            xc_all = np.where(good_w, px.astype(np.float32) + wx / np.where(good_w, ws, 1.0), px.astype(np.float32))
            if axis_zyx is not None:
                az_all = axis_zyx[0, pz, py, px].astype(np.float32)
                ay_all = axis_zyx[1, pz, py, px].astype(np.float32)
                ax_all = axis_zyx[2, pz, py, px].astype(np.float32)
            elif afv_code is not None:
                is_c6 = afv_code.shape[0] >= 6
                valid_p = (afv_code[0, pz, py, px] != MISSING) | ((afv_code[1, pz, py, px] != MISSING) if is_c6 else False)
                c2_p = afv_code[2, pz, py, px]
                c3_p = afv_code[3, pz, py, px]
                has_ax = valid_p & (c2_p > 0) & (c2_p != MISSING)
                u_p = c2_p.astype(np.float32) / 127.5 - 1.0
                v_p = c3_p.astype(np.float32) / 127.5 - 1.0
                z_p = np.maximum(0.0, 1.0 - np.abs(u_p) - np.abs(v_p))
                n_p = np.maximum(np.sqrt(z_p * z_p + u_p * u_p + v_p * v_p), 1e-8)
                az_all = np.where(has_ax, z_p / n_p, 0.0)
                ay_all = np.where(has_ax, u_p / n_p, 0.0)
                ax_all = np.where(has_ax, v_p / n_p, 0.0)
            else:
                raise ValueError("track_clean_vfibers_cube requires either axis_zyx, afv_code, or precomputed_peaks")
            good_az = az_all >= 0.45
            az_safe = np.where(good_az, az_all, 1.0)
            vy_all = np.where(good_az, ay_all / az_safe, 0.0)
            vx_all = np.where(good_az, ax_all / az_safe, 0.0)
            pv_all = pv_f[pz, py, px]
            for zi, yci, xci, vyi, vxi, pvi in zip(
                pz.tolist(), yc_all.tolist(), xc_all.tolist(), vy_all.tolist(), vx_all.tolist(), pv_all.tolist()
            ):
                peaks_by_z[zi].append((yci, xci, vyi, vxi, pvi))

    active, finished = [], []
    for z in range(S):
        pks = peaks_by_z[z]
        preds = [(tr["pts"][-1][1] + tr["vy"], tr["pts"][-1][2] + tr["vx"]) for tr in active]
        matched_tr, matched_pk = set(), set()
        if active and pks:
            py_a = np.fromiter((p[0] for p in preds), dtype=np.float32, count=len(preds))
            px_a = np.fromiter((p[1] for p in preds), dtype=np.float32, count=len(preds))
            r_max = np.fromiter(
                (3.5 if tr["gap"] == 0 else min(7.0, 3.5 + 0.12 * tr["gap"]) for tr in active),
                dtype=np.float32,
                count=len(active),
            )
            yc_p = np.fromiter((pk[0] for pk in pks), dtype=np.float32, count=len(pks))
            xc_p = np.fromiter((pk[1] for pk in pks), dtype=np.float32, count=len(pks))
            d_mat = np.hypot(py_a[:, None] - yc_p[None, :], px_a[:, None] - xc_p[None, :])
            ok_mat = d_mat <= r_max[:, None]
            r_keep = np.flatnonzero(ok_mat.any(axis=1))
            c_keep = np.flatnonzero(ok_mat.any(axis=0))
            if r_keep.size > 0 and c_keep.size > 0:
                sub_ok = ok_mat[np.ix_(r_keep, c_keep)]
                sub_d = d_mat[np.ix_(r_keep, c_keep)]
                # Exact 1-to-1 isolated component fast-path (avoids Hungarian on trivial non-conflicting pairs)
                r_deg = sub_ok.sum(axis=1)
                c_deg = sub_ok.sum(axis=0)
                pairs: list[tuple[int, int]] = []
                rem_r_mask = np.ones(r_keep.size, dtype=bool)
                rem_c_mask = np.ones(c_keep.size, dtype=bool)
                one_r = np.flatnonzero(r_deg == 1)
                if one_r.size > 0:
                    one_c = np.argmax(sub_ok[one_r], axis=1)
                    iso = c_deg[one_c] == 1
                    if iso.any():
                        ir = one_r[iso]
                        ic = one_c[iso]
                        for rl, cl in zip(ir.tolist(), ic.tolist()):
                            pairs.append((int(r_keep[rl]), int(c_keep[cl])))
                        rem_r_mask[ir] = False
                        rem_c_mask[ic] = False
                if rem_r_mask.any() and rem_c_mask.any():
                    rr = np.flatnonzero(rem_r_mask)
                    cc = np.flatnonzero(rem_c_mask)
                    rem_ok = sub_ok[np.ix_(rr, cc)]
                    if rem_ok.any():
                        rem_cost = np.where(rem_ok, sub_d[np.ix_(rr, cc)], np.float32(1e6))
                        ri, ci = linear_sum_assignment(rem_cost)
                        for r_loc, c_loc in zip(ri.tolist(), ci.tolist()):
                            if rem_cost[r_loc, c_loc] < 1e5:
                                pairs.append((int(r_keep[rr[r_loc]]), int(c_keep[cc[c_loc]])))
                for ti, pi in pairs:
                    matched_tr.add(ti)
                    matched_pk.add(pi)
                    yc, xc, vy, vx, _ = pks[pi]
                    tr = active[ti]
                    if tr["gap"] > 0:
                        zp, yp, xp, _ = tr["last_obs"]
                        tr["pts"] = [pt for pt in tr["pts"] if pt[0] <= zp]
                        for k in range(1, z - zp):
                            f = k / float(z - zp)
                            tr["pts"].append((zp + k, yp + f * (yc - yp), xp + f * (xc - xp), False))
                    tr["pts"].append((z, yc, xc, True))
                    tr["last_obs"] = (z, yc, xc, True)
                    tr["gap"] = 0
                    if len(tr["pts"]) >= 5:
                        z0, y0, x0, _ = tr["pts"][-5]
                        dz = max(z - z0, 1)
                        tr["vy"] = 0.55 * ((yc - y0) / dz) + 0.45 * vy
                        tr["vx"] = 0.55 * ((xc - x0) / dz) + 0.45 * vx
                    else:
                        tr["vy"], tr["vx"] = vy, vx
        next_active = []
        for ti, tr in enumerate(active):
            if ti in matched_tr:
                next_active.append(tr)
            else:
                py, px = preds[ti]
                tr["gap"] += 1
                if py < 0 or py > S - 1 or px < 0 or px > S - 1 or tr["gap"] > max_gap:
                    zl = tr["last_obs"][0]
                    tr["pts"] = [pt for pt in tr["pts"] if pt[0] <= zl]
                    finished.append(tr)
                else:
                    tr["pts"].append((z, py, px, False))
                    next_active.append(tr)
        for pi, (yc, xc, vy, vx, pv_val) in enumerate(pks):
            if pi not in matched_pk and pv_val >= seed_min_pv:
                next_active.append({"pts": [(z, yc, xc, True)], "last_obs": (z, yc, xc, True), "vy": vy, "vx": vx, "gap": 0})
        active = next_active
    for tr in active:
        zl = tr["last_obs"][0]
        tr["pts"] = [pt for pt in tr["pts"] if pt[0] <= zl]
        finished.append(tr)

    def _fflags(pt: np.ndarray) -> list[bool]:
        m = float(border_margin)
        return [pt[0] <= m, pt[0] >= S - 1 - m, pt[1] <= m, pt[1] >= S - 1 - m, pt[2] <= m, pt[2] >= S - 1 - m]

    # Exact uint8 threshold equivalent to pv >= 0.35: 80/248=0.3226 < 0.35 < 88/248=0.3548
    walk_steps = np.linspace(0.5, 9.0, 18, dtype=np.float32)  # (18,)
    s_hi_f = float(S - 1)

    def _measure_half_spans_batch(pts_m: np.ndarray, bvs_m: np.ndarray) -> np.ndarray:
        """Vectorized bidirectional half-span walk along `bvs_m` for M track points (exact match to scalar walk)."""
        if pts_m.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        out_r = np.zeros((pts_m.shape[0],), dtype=np.float32)
        for sgn in (1.0, -1.0):
            # (M, 18, 3)
            p = pts_m[:, None, :] + (sgn * walk_steps)[None, :, None] * bvs_m[:, None, :]
            in_b = (p >= 0.0).all(axis=-1) & (p <= s_hi_f).all(axis=-1)
            pi = np.clip(np.rint(p).astype(np.int32), 0, S - 1)
            vals = pv_raw[pi[..., 0], pi[..., 1], pi[..., 2]]
            if is_u8:
                ok = in_b & (vals >= 88) & (vals != MISSING)
            else:
                ok = in_b & (vals >= 0.35)
            # First False terminates walk; count contiguous leading True steps
            n_ok = np.cumprod(ok, axis=1).sum(axis=1)
            out_r += 0.5 * (n_ok.astype(np.float32) * 0.5)
        return out_r

    tracks_out: list[dict[str, np.ndarray | float]] = []
    for tr in finished:
        raw_pts = tr["pts"]
        if len(raw_pts) < 35:
            continue
        ps = np.array(raw_pts[0][:3], np.float32)
        pe = np.array(raw_pts[-1][:3], np.float32)
        fs, fe = _fflags(ps), _fflags(pe)
        if not (any(fs) and any(fe)) or any(a and b for a, b in zip(fs, fe)):
            continue
        sp = float(np.linalg.norm(pe - ps))
        of = sum(1 for p in raw_pts if p[3]) / float(len(raw_pts))
        if sp < float(min_span_vx) or of < float(min_obs_frac):
            continue

        zs = np.array([p[0] for p in raw_pts], np.float32)
        ys = ndi.gaussian_filter1d(np.array([p[1] for p in raw_pts], np.float32), sigma=1.8, mode="nearest")
        xs = ndi.gaussian_filter1d(np.array([p[2] for p in raw_pts], np.float32), sigma=1.8, mode="nearest")
        obs = np.array([p[3] for p in raw_pts], bool)
        pts = np.stack([zs, ys, xs], axis=-1)

        # Sample Atlas-Q sheet normal along track and enforce consistent sign + smooth
        zi = np.clip(np.rint(zs).astype(np.int32), 0, S - 1)
        yi = np.clip(np.rint(ys).astype(np.int32), 0, S - 1)
        xi = np.clip(np.rint(xs).astype(np.int32), 0, S - 1)
        n3 = normal_zyx[:, zi, yi, xi].T.astype(np.float32)  # (L, 3)
        nlen = np.linalg.norm(n3, axis=-1, keepdims=True)
        n3 = np.where(nlen > 1e-4, n3 / np.maximum(nlen, 1e-6), np.array([0.0, 1.0, 0.0], np.float32))
        for i in range(1, len(n3)):
            if float(np.dot(n3[i], n3[i - 1])) < 0.0:
                n3[i] = -n3[i]
        n3 = np.stack([ndi.gaussian_filter1d(n3[:, c], sigma=2.5, mode="nearest") for c in range(3)], axis=-1)
        n3 /= np.maximum(np.linalg.norm(n3, axis=-1, keepdims=True), 1e-6)

        L = len(pts)
        idx_s = np.arange(0, L, 4, dtype=np.int32)
        idx_s = idx_s[obs[idx_s]]
        if idx_s.size > 0:
            i0 = np.maximum(0, idx_s - 2)
            i1 = np.minimum(L - 1, idx_s + 2)
            t_v = pts[i1] - pts[i0]
            tl = np.linalg.norm(t_v, axis=-1)
            ok_t = tl >= 1e-4
            if ok_t.any():
                idx_s = idx_s[ok_t]
                t_v = t_v[ok_t] / tl[ok_t, None]
                ns = n3[idx_s]
                nv = ns - (ns * t_v).sum(axis=-1, keepdims=True) * t_v
                nl = np.linalg.norm(nv, axis=-1)
                ok_n = nl >= 1e-4
                if ok_n.any():
                    idx_s = idx_s[ok_n]
                    t_v = t_v[ok_n]
                    nv = nv[ok_n] / nl[ok_n, None]
                    bv = np.cross(nv, t_v)
                    bn = np.linalg.norm(bv, axis=-1)
                    ok_b = bn >= 1e-5
                    if ok_b.any():
                        wbs = _measure_half_spans_batch(pts[idx_s[ok_b]], bv[ok_b] / bn[ok_b, None])
                        med_wb = float(np.median(wbs))
                    else:
                        med_wb = 3.8
                else:
                    med_wb = 3.8
            else:
                med_wb = 3.8
        else:
            med_wb = 3.8
        hw_b = float(np.clip(med_wb, hw_b_bounds[0], hw_b_bounds[1]))
        tracks_out.append({"pts_zyx": pts, "nrms_zyx": n3, "obs": obs, "hw_b": hw_b})
    return tracks_out


def rasterize_concentric_vfiber_cube(
    tracks: list[dict[str, np.ndarray | float]],
    pv_raw: np.ndarray,
    shape_zyx: tuple[int, int, int],
    *,
    half_n: float = 1.15,
    amb_pad_b: float = 2.6,
    amb_pad_n: float = 1.65,
    neg_width_b: float = 4.2,
    neg_max_dn: float = 1.35,
    neg_max_pv: float = 0.15,
    tent_reach: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize approved Atlas-Q thin-oval concentric 3-shell V-fiber mask inside one cube."""
    import math

    D, H, W = (int(v) for v in shape_zyx)
    cl_dist = np.full((D, H, W), 99.0, dtype=np.float32)
    pos_mask = np.zeros((D, H, W), dtype=bool)
    amb_mask = np.zeros((D, H, W), dtype=bool)
    neg_cand = np.zeros((D, H, W), dtype=bool)
    axis_zyx = np.zeros((3, D, H, W), dtype=np.float32)

    shape_hi = np.array([D, H, W], dtype=np.int32)
    for tr in tracks:
        pts = np.asarray(tr["pts_zyx"], dtype=np.float32)
        n3 = np.asarray(tr["nrms_zyx"], dtype=np.float32)
        obs = np.asarray(tr["obs"], dtype=bool)
        hw_b = float(tr["hw_b"])
        rad_box = int(math.ceil(max(hw_b + amb_pad_b + neg_width_b + 1.5, half_n + amb_pad_n + 1.5)))
        if (
            pts.shape[0] < 2
            or float(pts[:, 0].max()) < -rad_box or float(pts[:, 0].min()) >= D + rad_box
            or float(pts[:, 1].max()) < -rad_box or float(pts[:, 1].min()) >= H + rad_box
            or float(pts[:, 2].max()) < -rad_box or float(pts[:, 2].min()) >= W + rad_box
        ):
            continue
        for k0 in range(0, len(pts) - 1, 4):
            k1 = min(len(pts) - 1, k0 + 4)
            a, b_pt = pts[k0], pts[k1]
            lo = np.maximum(0, np.floor(np.minimum(a, b_pt) - rad_box).astype(np.int32))
            hi = np.minimum(shape_hi, np.ceil(np.maximum(a, b_pt) + rad_box + 1).astype(np.int32))
            if (hi <= lo).any():
                continue
            is_link = not bool(obs[k0 : k1 + 1].any())
            seg = b_pt - a
            L = float(np.linalg.norm(seg))
            if L < 1e-4 or L > 25.0:
                continue
            t_vec = (seg / L).astype(np.float32)
            n_avg = 0.5 * (n3[k0] + n3[k1])
            n_avg = n_avg - float(np.dot(n_avg, t_vec)) * t_vec
            nn = float(np.linalg.norm(n_avg))
            if nn < 1e-4:
                continue
            n_avg = (n_avg / nn).astype(np.float32)
            b_vec = np.cross(n_avg, t_vec).astype(np.float32)
            bn = float(np.linalg.norm(b_vec))
            if bn < 1e-5:
                continue
            b_vec /= bn
            rz = (np.arange(lo[0], hi[0], dtype=np.float32) - a[0])[:, None, None]
            ry = (np.arange(lo[1], hi[1], dtype=np.float32) - a[1])[None, :, None]
            rx = (np.arange(lo[2], hi[2], dtype=np.float32) - a[2])[None, None, :]
            s_proj = rz * t_vec[0] + ry * t_vec[1] + rx * t_vec[2]
            s_cl = np.clip(s_proj, 0.0, L)
            dz, dy, dx = rz - s_cl * t_vec[0], ry - s_cl * t_vec[1], rx - s_cl * t_vec[2]
            d_n = np.abs(dz * n_avg[0] + dy * n_avg[1] + dx * n_avg[2])
            d_b = np.abs(dz * b_vec[0] + dy * b_vec[1] + dx * b_vec[2])
            d_cap = np.maximum(0.0, np.maximum(-s_proj, s_proj - L))

            ell_amb = np.sqrt((d_b / (hw_b + amb_pad_b)) ** 2 + (d_n / (half_n + amb_pad_n)) ** 2 + (d_cap / 2.5) ** 2)
            sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
            if is_link:
                amb_mask[sl] |= ell_amb <= 1.0
                continue
            ell_pos = np.sqrt((d_b / hw_b) ** 2 + (d_n / half_n) ** 2 + (d_cap / 1.5) ** 2)
            d_cl = np.sqrt(dz * dz + dy * dy + dx * dx)
            in_pos = ell_pos <= 1.0
            in_amb = ell_amb <= 1.0
            better = in_pos & (d_cl < cl_dist[sl])
            cl_dist[sl] = np.where(better, d_cl, cl_dist[sl])
            if better.any():
                axis_zyx[0][sl][better] = t_vec[0]
                axis_zyx[1][sl][better] = t_vec[1]
                axis_zyx[2][sl][better] = t_vec[2]
            pos_mask[sl] |= in_pos
            amb_mask[sl] |= in_amb
            neg_cand[sl] |= (
                (ell_amb > 1.0)
                & (d_b <= hw_b + amb_pad_b + neg_width_b)
                & (d_n <= neg_max_dn)
                & (d_cap <= 1.5)
            )

    ign_amb = amb_mask & (~pos_mask)
    neg_mask = neg_cand & (~pos_mask) & (~ign_amb) & (pv_raw < float(neg_max_pv))
    cl_tent = np.where(pos_mask, np.clip(1.0 - cl_dist / float(tent_reach), 0.0, 1.0), 0.0).astype(np.float32)
    return pos_mask, ign_amb, neg_mask, cl_tent, axis_zyx
