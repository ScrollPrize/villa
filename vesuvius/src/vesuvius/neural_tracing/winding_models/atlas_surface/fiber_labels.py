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

MISSING = 255
CHANNELS = ("p_h", "p_v", "axis_u", "axis_v")  # array names of the four channels in a label group
PROB_LEVELS = 31
AXIS_MIN_PRESENCE = 0.5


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
    """(..., 4, Z, Y, X) uint8 -> p_h, p_v (float, 0 where missing), axis (..., 3, Z, Y, X) unit zyx (0 where absent),
    valid (bool: labelled voxel), has_axis (bool)."""
    c = code.to(torch.int16)
    valid = c[..., 0, :, :, :] != MISSING
    p_h = torch.where(valid, c[..., 0, :, :, :].float() / (8 * PROB_LEVELS), 0.0)
    p_v = torch.where(valid, c[..., 1, :, :, :].float() / (8 * PROB_LEVELS), 0.0)
    has_axis = valid & (c[..., 2, :, :, :] > 0)
    u = c[..., 2, :, :, :].float() / 127.5 - 1.0
    v = c[..., 3, :, :, :].float() / 127.5 - 1.0
    z = (1.0 - u.abs() - v.abs()).clamp_min(0.0)
    axis = torch.stack([z, u, v], dim=-4)
    axis = axis / axis.norm(dim=-4, keepdim=True).clamp_min(1e-8)
    axis = torch.where(has_axis.unsqueeze(-4), axis, 0.0)
    return {"p_h": p_h, "p_v": p_v, "axis": axis, "valid": valid, "has_axis": has_axis}


def _decode_and_oh_batch(
    code: torch.Tensor, flips: torch.Tensor, perm: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched decode + O_h component transform: (B, 4, Z, Y, X) -> (p_h, p_v, axis, valid, has_axis)."""
    t = decode_fiber_labels(code)
    axis = t["axis"]
    b = axis.shape[0]
    sign = torch.where(flips, -1.0, 1.0).to(axis.dtype).view(b, 3, 1, 1, 1)
    signed = axis * sign
    idx = perm.to(torch.long).view(b, 3, 1, 1, 1).expand_as(signed)
    axis_oh = signed.gather(1, idx)
    return t["p_h"], t["p_v"], axis_oh, t["valid"], t["has_axis"]


_decode_and_oh_batch_compiled = None


@torch.no_grad()
def decode_fiber_labels_oh(code: torch.Tensor, flips, perm) -> dict[str, torch.Tensor]:
    """Batched decode + O_h axis component transform, compiled on CUDA (zero Python per-cube loop)."""
    global _decode_and_oh_batch_compiled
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
    if code.is_cuda:
        if _decode_and_oh_batch_compiled is None:
            _decode_and_oh_batch_compiled = torch.compile(_decode_and_oh_batch, dynamic=False)
        p_h, p_v, axis, valid, has_axis = _decode_and_oh_batch_compiled(code, flips_t, perm_t)
    else:
        p_h, p_v, axis, valid, has_axis = _decode_and_oh_batch(code, flips_t, perm_t)
    return {"p_h": p_h, "p_v": p_v, "axis": axis, "valid": valid, "has_axis": has_axis}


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
        from vesuvius.neural_tracing.winding_models.triton_kernels import filter_small_cc_3d

        lab = vt.ConnectedComponents(connectivity=26)(line.to(torch.uint8))  # labels restart per volume
        return filter_small_cc_3d(lab, int(min_voxels))
    return line, torch.zeros_like(line)


class FiberLabelStore:
    """Reads label crops from a `build_fiber_labels.py` output folder: `grid/<scroll>.zarr` for training/validation
    windows and `pseudo/<key>.zarr` for pseudo cubes. Each reader process should own its own store."""

    def __init__(self, root: str | Path, cache_mb: int = 64):
        self.root = Path(root)
        self.cache_mb = int(cache_mb)
        self._arrays: dict[str, list | None] = {}
        self._mem = None

    def _open(self, rel: str) -> list | None:
        if rel not in self._arrays:
            from vc_reader.reader import MemoryCache, open_zarr

            path = self.root / rel
            if all((path / name / ".zarray").is_file() for name in CHANNELS):
                if self._mem is None:
                    self._mem = MemoryCache(self.cache_mb << 20)
                self._arrays[rel] = [open_zarr(str(path / name), memory_cache=self._mem) for name in CHANNELS]
            else:
                self._arrays[rel] = None
        return self._arrays[rel]

    def _read(self, rel: str, low_zyx, side: int) -> np.ndarray:
        """(4, side, side, side) uint8; MISSING outside the stored region or where nothing was computed."""
        out = np.full((4, side, side, side), MISSING, np.uint8)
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
