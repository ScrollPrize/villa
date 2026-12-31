"""Run `AtlasV9Model` with a smaller memory peak, for inference on a small computer.

`enable_low_memory(model)` replaces the `forward` of the modules that need the most memory. The model's own `forward`,
`decode`, and `_heads_forward`, and the backbone's `forward_features`, still run as they are:

* The convolutional embedding and the decoder work on slabs of depth planes. A slab reads one more plane on each side
  for each 3^3 convolution, so slab borders leave no trace.
* `GroupNorm` takes its mean and variance over the whole cube in a first pass.
* The full-resolution decoder map waits in memory between two layers in `float16`, or in `float32` with `fp32=True`.
  This type is what "storage" means below. No file on disk uses it.
* The heads that read a whole feature map run in the decoder, so that it can release its maps.
* The full-resolution skip isn't kept. It is computed again for each slab that reads it.
* Attention runs on a part of the queries at a time, and the MLP on a part of the tokens.

The result isn't equal to the bit. The sums run in another order, and `float16` storage rounds the full-resolution map
four times. `configs/README.md` gives the measured differences, with `float32` arithmetic. Under `bfloat16`
autocast, the default for CUDA, the two paths also round to `bfloat16` at different places, because `_group_norm` always
computes and returns `float32`.

These functions repeat the order of the steps in other files, so a change there needs the same change here:
`_embedding` (`PatchEmbedDeeper.forward`), `_decoder` (`CleanTrilinearDecoder.forward` and `ConvGNSiLUConv3d.forward`),
`_conv_norm_silu` (`ConvGNSiLU3d.forward`), `_block` (`backbone.Block.forward`), and `_demodulate`
(`phasor_demod_pool_3d`). `enable_low_memory` compares both paths on a small cube and stops if they differ.
"""
from __future__ import annotations

import gc
import math
import sys
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from dinovol_2.model.patch_encode_decode import LayerNormNd
from vesuvius.models.utilities.mps_conv3d import conv3d_as_conv2d
from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d


class Limits:
    """How large one step is."""

    # Values in one slab: 3 planes of 64 channels at 192^2. The planes that a slab reads on each side (`_halo`) aren't
    # counted. They add up through the embedding: for 3 planes of its second stage, at half resolution, the first
    # convolutions read up to 28 planes.
    slab: int = 1 << 23
    planes: int | None = None  # if set, each slab has this many planes, and `slab` has no effect
    tokens: int = 1024  # attention queries for one step; the MLP takes four times as many tokens
    # Input of one 2-D convolution. One plane of 64 channels at 192^2 fits. The unfolded copy is 9 times as large.
    conv_bytes: int = 10 << 20
    norm_bytes: int = 16 << 20  # input of one channel norm, which makes four temporary copies


LIMITS = Limits()
# The limits of the self-check. On the smallest cube, 32^3, they split every step that works in slabs. Each slab has
# 3 planes, as in `block_192` of a real tile:
#     step                                         planes   slabs
#     `proj_24`                                         4       2
#     `block_48`, `proj_48`, third embedding stage      8       3
#     `block_96`, `proj_96`, second embedding stage    16       6
#     `block_192`, band, `Q`, and snap head            32      11
#     `_upsample` to 8, 16, and 32 planes                       3, 6, 11
# No value of `slab` does this. One plane of `block_192` has 64 * 32^2 = 65536 values, so a slab of one plane needs a
# `slab` of 65536 or more. All 4 planes of `proj_24` have 4 * 256 * 4^2 = 16384 values, so a split needs less than that.
# `planes` doesn't split `bottom1`, `bottom2`, the last embedding stage, and the phasor head, because they run whole.
# There are 4^3 + 5 = 69 tokens, so 5 parts for the attention and 2 for the MLP. The smallest channel norm, in the last
# embedding stage, has 4 planes of 256 * 4^2 * 4 = 16384 bytes in `float32`, so 2 parts.
CHECK_LIMITS = {"planes": 3, "tokens": 16, "conv_bytes": 1 << 15, "norm_bytes": 1 << 15}
CHECK_TOLERANCE = 0.01  # band probability, Q, and phase in turns
# Under `bfloat16` autocast, both paths differ from the `float32` result. The slabs can differ by this many times the
# largest difference of the usual path, and always by `CHECK_TOLERANCE`. Chosen, not derived, and not tested on CUDA.
BFLOAT16_FACTOR = 3


def check_supported(model) -> None:
    """Refuse the parts of `AtlasV9Model` that the functions below don't repeat. `load_atlas_checkpoint` builds none of
    them."""
    dec = model.decoder
    parts = {
        "the v15 geometry": model.geometry_v15,
        "decoder_ctx_48": dec.ctx_48 is not None,
        "decoder_ctx_96": dec.ctx_96 is not None,
        "a wider 96^3 decoder stage": dec.block_96_ext is not None,
    }
    if any(parts.values()):
        raise ValueError(
            f"--low-memory doesn't support this model: it has {', '.join(k for k, v in parts.items() if v)}. "
            "Run without --low-memory."
        )


# --- Slabs. `get(a, b)` always means a function that gives the depth planes a to b of a feature map. ---


def _slabs(depth: int, step: int) -> list[tuple[int, int]]:
    step = max(1, step)
    return [(a, min(a + step, depth)) for a in range(0, depth, step)]


def _step(channels: int, x: torch.Tensor, scale: float = 1) -> int:
    """How many planes a slab has, if each reads `channels` channels at `scale` times the height and width of `x`. The
    halo comes on top."""
    return LIMITS.planes or int(LIMITS.slab / (channels * scale**2 * x.shape[3] * x.shape[4]))


def _halo(*modules) -> int:
    convs = [m for part in modules for m in part.modules() if isinstance(m, torch.nn.Conv3d)]
    return sum(m.dilation[0] * (m.kernel_size[0] // 2) for m in convs)


def _slab(f, get, a: int, b: int, depth: int, halo: int, stride: int = 1) -> torch.Tensor:
    """Planes a to b of `f(x)`, where `f` gives `depth` planes. Planes that depend on a cut edge are dropped."""
    lo, hi = max(a - halo, 0), min(b + halo, depth)
    return f(get(stride * lo, stride * hi))[:, :, a - lo : b - lo]


def _join(get, depth: int, step: int, dtype: torch.dtype | None = None) -> torch.Tensor:
    out = None
    for a, b in _slabs(depth, step):
        part = get(a, b)
        if out is None:
            out = part.new_empty((*part.shape[:2], depth, *part.shape[3:]), dtype=dtype or part.dtype)
        out[:, :, a:b] = part
        del part
    return out


def _cat(parts, dim: int) -> torch.Tensor:
    """`torch.cat` without autocast. Under `bfloat16` autocast, `torch.cat` stops at a `float16` map, and the maps wait
    in `float16`. Without autocast, `torch.cat` gives the usual type: the wider one, or `float32` for `float16` with
    `bfloat16`."""
    with torch.amp.autocast(parts[0].device.type, enabled=False):
        return torch.cat(parts, dim)


def _planes(x: torch.Tensor):
    return lambda a, b: x[:, :, a:b]


def _by_part(f, x: torch.Tensor, n: int, dim: int) -> torch.Tensor:
    out = []
    for part in x.split(n, dim):
        out.append(f(part))
    return _cat(out, dim)


# --- Layers ---


def _conv3d(conv: torch.nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
    """`conv(x)` through villa's 2-D form. One step takes a few output planes, and a part of the input channels if one
    plane is large. The parts add up."""
    s, p, channels, depth = conv.stride[0], conv.padding[0], x.shape[1], x.shape[2]
    k = conv.dilation[0] * (conv.kernel_size[0] - 1) + 1  # the planes from the first one that is read to the last
    same = {n: getattr(conv, n) for n in ("kernel_size", "stride", "dilation", "groups", "out_channels")}
    one = x[:, 0, 0].numel() * x.element_size()
    some = channels if conv.groups > 1 else max(1, LIMITS.conv_bytes // one)

    def planes(a, b):
        # Output planes a to b read the input planes lo to hi. Planes outside the input are zeros.
        lo, hi, out = a * s - p, (b - 1) * s + k - p, None
        zeros = (0, 0, 0, 0, max(-lo, 0), max(hi - depth, 0))
        for c in range(0, channels, some):
            part = F.pad(x[:, c : c + some, max(lo, 0) : min(hi, depth)], zeros)
            weight, bias = conv.weight[:, c : c + some], None if c else conv.bias
            unpadded = SimpleNamespace(**same, weight=weight, bias=bias, padding=(0, *conv.padding[1:]))
            y = conv3d_as_conv2d(unpadded, part, LIMITS.conv_bytes)
            out = y if out is None else out.add_(y)
        return out

    return _join(planes, (depth + 2 * p - k) // s + 1, LIMITS.conv_bytes // (channels * one * s))


def _group_norm(gn: torch.nn.GroupNorm, get, depth: int, step: int, store: torch.dtype | None = None):
    """`gn(x)` for a slab `v` of `x`, with the statistics of all of `x`, which waits in the type `store`.

    The merge of slab statistics follows Chan, Golub, and LeVeque, "Algorithms for Computing the Sample Variance"
    (1983).
    """
    n, mean, square = 0, 0.0, 0.0
    for a, b in _slabs(depth, step):
        v = get(a, b).float()
        v = v.reshape(v.shape[0], gn.num_groups, -1)
        k = v.shape[2]
        var, m = torch.var_mean(v, 2, correction=0)
        square = square + k * var + (m - mean).square() * (n * k / (n + k))
        mean = mean + (m - mean) * (k / (n + k))
        n += k
        del v
    if store == torch.float16 and not mean.isfinite().all():
        raise RuntimeError(
            "--low-memory: a full-resolution map holds a value that isn't finite. There are two possible "
            "causes. Either a value is too large for float16, which ends at 65504: add --fp32 to keep the map in "
            "float32, or run without --low-memory. Or the volume already holds NaN or infinity: correct the volume. "
            "--fp32 doesn't correct it, and only hides this message."
        )
    each = gn.num_channels // gn.num_groups
    mean, sd = (t.repeat_interleave(each, 1)[:, :, None, None, None] for t in (mean, (square / n + gn.eps).sqrt()))
    weight, bias = (t[None, :, None, None, None] for t in (gn.weight, gn.bias))
    return lambda v: (v.float() - mean) / sd * weight + bias


def _conv_norm_silu(conv: torch.nn.Conv3d, gn: torch.nn.GroupNorm, get, depth: int, step: int, store=None):
    """`F.silu(gn(conv(x)))` as a function that gives planes. If `x` waits in the type `store`, a value in it that isn't
    finite reaches the statistics through `conv`, so `_group_norm` stops the run."""
    hidden = lambda a, b: _slab(conv, get, a, b, depth, _halo(conv))
    norm = _group_norm(gn, hidden, depth, step, store)
    return lambda a, b: F.silu(norm(hidden(a, b)))


def _proj(proj, x: torch.Tensor) -> torch.Tensor:
    """`ConvGNSiLU3d.forward`"""
    depth, step = x.shape[2], _step(x.shape[1], x)
    return _join(_conv_norm_silu(proj[0], proj[1], _planes(x), depth, step), depth, step)


def _up2(x: torch.Tensor):
    """`trilinear_upsample_3d` to twice the size, as a function that gives planes. It calls `F.interpolate` directly:
    `trilinear_upsample_3d` takes a map of one channel for channels-last, and uses its form with matrix products."""
    d, h, w = x.shape[2:]

    def get(a, b):
        lo, hi = max(a // 2 - 1, 0), min((b + 1) // 2 + 1, d)
        y = F.interpolate(x[:, :, lo:hi], size=(2 * (hi - lo), 2 * h, 2 * w), mode="trilinear", align_corners=False)
        return y[:, :, a - 2 * lo : b - 2 * lo]

    return get


def _upsample(x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    """`trilinear_upsample_3d` in slabs, if the size doubles."""
    if tuple(size) != tuple(2 * n for n in x.shape[2:]):
        return trilinear_upsample_3d(x, size)
    return _join(_up2(x), size[0], _step(32, x, 2))


def _channel_norm(f, x: torch.Tensor, residual=None, relu: bool = False) -> torch.Tensor:
    if x.ndim != 5:
        return f(x, residual=residual, relu=relu)

    def planes(a, b):
        return f(x[:, :, a:b], residual=None if residual is None else residual[:, :, a:b], relu=relu)

    return _join(planes, x.shape[2], LIMITS.norm_bytes // (x[:, :, 0].numel() * x.element_size()))


def _conv_(x: torch.Tensor, conv: torch.nn.Conv3d, step: int, dtype: torch.dtype) -> None:
    """`x = conv(x)` in place, for a 3^3 convolution with as many outputs as inputs."""
    depth = x.shape[2]
    above = x[:, :, :0].clone()  # the input plane that the slab before has overwritten
    for a, b in _slabs(depth, step):
        part = _cat((above, x[:, :, a : min(b + 1, depth)]), 2).to(dtype)
        above = x[:, :, b - 1 : b].clone()
        x[:, :, a:b] = conv(part)[:, :, min(a, 1) : min(a, 1) + b - a]


def _block(block, get, depth: int, step: int, store: torch.dtype | None) -> torch.Tensor:
    """`Block.forward` with one feature map in memory. It waits in the type `store` between the layers."""
    y = _join(lambda a, b: _slab(block.first, get, a, b, depth, 1), depth, step, store)
    dtype = block.first.weight.dtype
    norm = _group_norm(block.norm_first, _planes(y), depth, step, store)
    for a, b in _slabs(depth, step):
        y[:, :, a:b] = F.silu(norm(y[:, :, a:b]))
    _conv_(y, block.second, step, dtype)
    norm = _group_norm(block.norm_second, _planes(y), depth, step, store)
    for a, b in _slabs(depth, step):
        y[:, :, a:b] = F.silu(norm(y[:, :, a:b]) + block.skip(get(a, b)))
    return y


def _attention(f, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw) -> torch.Tensor:
    """Each part of the queries reads all keys."""
    return _by_part(lambda p: f(p, k, v, **kw), q, LIMITS.tokens, 2)


def _mlp(f, x: torch.Tensor) -> torch.Tensor:
    return _by_part(f, x, 4 * LIMITS.tokens, 1)


# --- The three parts of the model ---


class _Skip:
    """A skip that the decoder can release, although the backbone's dictionary still holds a reference to it."""

    def __init__(self, get):
        self.get = get

    def __call__(self, a: int, b: int) -> torch.Tensor:
        return self.get(a, b)

    def free(self) -> None:
        self.get = None


def _embedding(emb, x: torch.Tensor, return_skips: bool = False):
    """`PatchEmbedDeeper.forward`. The first skip is a function, and the last stage and the projection run whole."""
    d, h, w = x.shape[2:]
    first = lambda t: emb.stages[0](emb.stem(t))
    get = lambda a, b: _slab(first, _planes(x), a, b, d, _halo(emb.stem, emb.stages[0]))
    skips = [_Skip(get)]
    for i, stage in enumerate(emb.stages[1:-1], 1):
        depth = d >> i
        step = _step(2 * emb.stage_channels[i - 1], x, 0.5 ** (i - 1))  # a plane reads two planes
        s = _join(lambda a, b: _slab(stage, get, a, b, depth, _halo(stage), 2), depth, step)
        get = _planes(s)
        skips.append(_Skip(get))
    tokens = emb.final_proj(emb.stages[-1](s))
    return (tokens, skips) if return_skips else tokens


def _stage(low: torch.Tensor, skip, proj, block, store: torch.dtype | None = None) -> torch.Tensor:
    """`block(torch.cat((trilinear_upsample_3d(low, size), proj(skip)), 1))`, where `size` is twice that of `low`."""
    depth, step = 2 * low.shape[2], _step(block.first.in_channels, low, 2)
    up, side = _up2(low), _conv_norm_silu(proj[0], proj[1], skip, depth, step)
    return _block(block, lambda a, b: _cat((up(a, b), side(a, b)), 1), depth, step, store)


@dataclass
class _Results:
    """What the decoder gives to the heads: two finished heads, and the full-resolution map for the other heads."""

    band: torch.Tensor
    Q: torch.Tensor
    feat: torch.Tensor


def _decoder(
    dec, heads, store, ct_std, tokens, skips, *, use_ckpt: bool = False, phase_only: bool = False, neighbor=None
):
    """`CleanTrilinearDecoder.forward`. It also runs the band, orientation, and phase heads, and returns their results
    in place of the maps. `heads` holds the original `forward` of these heads, and the layers of the orientation head.
    The full-resolution map waits in the type `store`."""
    if neighbor is not None:
        raise ValueError("This model does not accept neighbor predictions")

    def phase(name, y):
        with torch.amp.autocast(y.device.type, enabled=False):
            return heads[name](y.float())

    y_24 = dec.token_features(tokens)
    y_48 = _stage(_proj(dec.proj_24, y_24), skips[2], dec.skip2_proj, dec.block_48)
    skips[2].free()
    y_96 = _stage(_proj(dec.proj_48, y_48), skips[1], dec.skip1_proj, dec.block_96)
    skips[1].free()
    up = None if phase_only else _proj(dec.proj_96, y_96)
    phases = phase("phi_24", y_24), phase("delta_phi_48", y_48), phase("delta_phi_96", y_96)
    if phase_only:
        return *phases, None
    del y_24, y_48, y_96

    def skip_0(a, b):
        s = skips[0](a, b)
        return _cat((s, ct_std[:, :, a:b].to(s.dtype)), 1)

    y = _stage(up, skip_0, dec.skip0_proj, dec.block_192, store)
    del up
    depth, step, full = y.shape[2], _step(64, y), lambda a, b: y[:, :, a:b].float()
    q = heads["Q"]
    hidden = _conv_norm_silu(q[0], q[1], full, depth, step, store)  # also checks the last write to `y`

    def orientation(a, b):  # `ConvGNSiLUConv3d.forward` with `fp32_out=True`
        h = hidden(a, b).float()
        with torch.amp.autocast(h.device.type, enabled=False):
            return q[3](h)

    band = _join(lambda a, b: heads["band"](full(a, b)), depth, step)
    Q = _join(orientation, depth, step)
    return *phases, _Results(band, Q, y)


def _demodulate(feat, ct_std, ct_raw, base, band_p, grid: int):
    """`phasor_demod_pool_3d`, the first step of the phasor head, in plain PyTorch for one layer of grid cells at a
    time. `LIMITS` doesn't split a layer: at 192^3, it has 12 planes with a grid of 16, and 48 with a grid of 4."""
    s, layers = feat.shape[2] // grid, []
    for z in range(0, grid * s, s):
        f, ct, p, angle = (x[:, :, z : z + s].float() for x in (feat, ct_std, band_p, base))
        angle = math.tau * angle
        cos, sin = angle.cos(), angle.sin()
        basic = torch.cat(((p - 0.5).clamp_min(0.0).square(), p, ct, torch.ones_like(p)), 1)
        inside = (ct_raw[:, :, z : z + s] > 0).float()
        del p, ct, angle
        layer = []
        for v, w in ((basic, cos), (basic, sin), (basic, 1.0), (inside, 1.0), (f, cos), (f, sin)):
            layer.append(F.avg_pool3d(v * w, s, s))
        layers.append(layer)
        del f, cos, sin, basic, inside, v, w
    return tuple(torch.cat(parts, 2) for parts in zip(*layers))


def _phasor(forward, results: _Results, *args) -> torch.Tensor:
    return forward(results.feat, *args)


def _snap(snap, forward, results: _Results, phi: torch.Tensor, bp: torch.Tensor) -> torch.Tensor:
    """`SheetSnapHead.forward`, which `forward` runs on slabs of the three maps."""
    depth, halo = phi.shape[2], _halo(snap)

    def planes(a, b):
        lo, hi = max(a - halo, 0), min(b + halo, depth)
        part = forward(results.feat[:, :, lo:hi].float(), phi[:, :, lo:hi], bp[:, :, lo:hi])
        return part[:, :, a - lo : b - lo]

    # `width` instead of the 64 channels of the map: with more planes in a slab, the planes of the halo cost less time.
    return _join(planes, depth, _step(snap.width, phi))


def _forward(forward, ct: torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
    if torch.is_grad_enabled():
        raise RuntimeError("low memory is for inference only: call the model under torch.no_grad()")
    return forward(ct, **kwargs)


# --- The switch and its self-check ---


def enable_low_memory(
    model, fp32: bool = False, self_check: bool = True, autocast: torch.dtype | None = None
) -> str:
    """Make `model(ct)` use less memory, for inference, and return the type in which the full-resolution map waits in
    memory: `float32` with `fp32`, otherwise `float16`. `autocast` is the autocast type of the tiles, or None. Only the
    self-check uses it.

    Only this model changes. A second call does nothing, and another storage type is an error. To go back, load the
    model again.
    """
    now = getattr(model, "_low_memory", None)
    if now:
        if now != ("float32" if fp32 else "float16"):
            raise ValueError(f"this model already stores its map in {now}. To change the type, load the model again.")
        return now
    check_supported(model)
    device, side = next(model.parameters()).device, _check_side(model.pooled_phasor_grid)
    noise = torch.Generator().manual_seed(0)
    ct = torch.randint(0, 256, (1, 1, side, side, side), dtype=torch.uint8, generator=noise).to(device)
    if self_check:
        exact = _outputs(model, ct)
        rounded = None if autocast is None else _outputs(model, ct, autocast)

    if device.type == "cpu" and sys.platform == "darwin":
        # On a Mac, PyTorch's own `Conv3d` makes a copy that is up to 27 times as large as its input.
        for m in model.modules():
            if isinstance(m, torch.nn.Conv3d) and m.kernel_size[0] > 1:
                m.forward = partial(_conv3d, m)
    model._channels_last_3d = False  # `decode` would convert the skips
    emb, heads = model.backbone.down_projection, model.heads
    for m in emb.modules():
        if isinstance(m, LayerNormNd):
            m.forward = partial(_channel_norm, m.forward)
    for block in model.backbone.blocks:
        block.attn._attention = partial(_attention, block.attn._attention)
        block.mlp.forward = partial(_mlp, block.mlp.forward)
    model.forward = partial(_forward, model.forward)
    model._atlas_upsample = _upsample
    emb.forward = partial(_embedding, emb)
    originals = {name: heads[name].forward for name in ("band", "phi_24", "delta_phi_48", "delta_phi_96")}
    originals["Q"] = heads["Q"]
    store = torch.float32 if fp32 else torch.float16
    model.decoder.forward = partial(_decoder, model.decoder, originals, store)
    for name in ("phi_24", "delta_phi_48", "delta_phi_96"):
        heads[name].forward = lambda y: y  # the decoder has applied it
    heads["band"].forward = lambda y: y.band
    heads["Q"].forward = lambda y: y.Q
    if model.pooled_phasor_grid:
        heads["phasor"].forward = partial(_phasor, heads["phasor"].forward)
        heads["phasor"].demod_pool = _demodulate
    if "snap" in heads:
        heads["snap"].forward = partial(_snap, heads["snap"], heads["snap"].forward)
    model._low_memory = "float32" if fp32 else "float16"
    if self_check:
        _self_check(model, ct, exact, rounded, autocast)
    return model._low_memory


def free_models() -> None:
    """Free the models that no variable holds. The functions that `enable_low_memory` sets refer to their model, so
    only Python's cycle collector frees it."""
    gc.collect()
    torch.cuda.empty_cache()


def _check_side(grid: int) -> int:
    """The side of the cube for the self-check: the smallest side of 32 or more that the model accepts. The three
    halvings before the tokens need a multiple of 8. `AtlasV9Model.forward` needs a multiple of `pooled_phasor_grid`,
    if that isn't 0."""
    multiple = math.lcm(8, grid or 1)
    return multiple * math.ceil(32 / multiple)


@torch.no_grad()
def _outputs(model, ct: torch.Tensor, autocast: torch.dtype | None = None) -> dict[str, torch.Tensor]:
    with torch.autocast(ct.device.type, dtype=autocast, enabled=autocast is not None):
        out = model(ct)
    keys = [k for k in ("band", "Q", "phi_96", "phi_192") if k in out]
    return {k: (out[k].sigmoid() if k == "band" else out[k]).float().cpu() for k in keys}


def _differences(got: dict[str, torch.Tensor], want: dict[str, torch.Tensor]) -> dict[str, float]:
    diff = {k: got[k] - want[k] for k in want}
    if "phi_192" in diff:  # next to a branch cut, rounding can shift the phase of the whole cube by one turn
        diff["phi_192"] -= diff["phi_192"].median().round()
    return {k: float(d.abs().max()) for k, d in diff.items()}


def _self_check(model, ct: torch.Tensor, exact, rounded, autocast: torch.dtype | None) -> None:
    """Compare the slabs with `exact`, the usual `float32` result. The slabs run with the storage type and the autocast
    of the tiles. `rounded` is the usual result with the same autocast. Its difference from `exact` sets the limit.

    The check doesn't use the side or the limits of a real tile, or the CUDA settings (TF32) that the worker sets later.

    The cube is random noise, which sets another limit. If the model finds no band in it, `align_phase_circular_3d`
    doesn't shift the phase, and the check doesn't test that step. If the band weight is close to the threshold of that
    function, or its circular sum is close to zero, rounding can change the shift by a part of a turn. Then the check
    can stop a correct run.
    """
    precision = "float32 arithmetic" if autocast is None else f"{str(autocast).removeprefix('torch.')} autocast"
    where = f"on {ct.shape[-1]}^3 with {model._low_memory} storage and {precision}"
    leave_out = "To run this checkpoint now, leave out --low-memory."
    usual = dict(vars(LIMITS))
    vars(LIMITS).update(CHECK_LIMITS)
    try:
        got = _outputs(model, ct, autocast)
    except Exception as e:
        raise RuntimeError(f"The self-check of --low-memory failed {where}: {e} {leave_out}") from e
    finally:
        vars(LIMITS).clear()
        vars(LIMITS).update(usual)
    worst, limits = _differences(got, exact), dict.fromkeys(exact, CHECK_TOLERANCE)
    if autocast is not None:
        limits = {k: max(CHECK_TOLERANCE, BFLOAT16_FACTOR * v) for k, v in _differences(rounded, exact).items()}
    text = ", ".join(f"{k} {v:.1e} (limit {limits[k]:.1e})" for k, v in worst.items())
    if "phi_192" in worst:
        text += " (without a shift of the whole cube by whole turns)"
    if not all(v <= limits[k] for k, v in worst.items()):
        raise RuntimeError(
            f"The self-check of --low-memory failed {where}: the largest differences from the usual float32 result are "
            f"{text}. Either low_memory.py no longer matches the model, or this checkpoint needs float32 storage "
            f"(--fp32). {leave_out}"
        )
    print(f"[low memory] self-check {where}: largest difference from the usual float32 result {text}", flush=True)
