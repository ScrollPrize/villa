"""Snapshot a fixed 25.57M linear STOS teacher for CUDA surface inference."""

import numpy as np
import torch
from torch.nn import functional as F

from vesuvius.ink_detection.stos.model import stos, stos_config

from . import windows

PRECISIONS = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
LAYOUT = torch.channels_last_3d


def inputs(xyz, normals, mask, offsets, batch_size, cache_mib):
    if mask.ndim != 2 or mask.dtype != bool or xyz.shape != (*mask.shape, 3) or not mask.any():
        raise ValueError("Expected XYZ positions and a nonempty boolean selection")
    if not len(offsets) or np.ndim(offsets) != 1 or not np.isfinite(offsets).all():
        raise ValueError("Supply one or more finite depth offsets")
    if type(batch_size) is not int or not 1 <= batch_size <= 64:
        raise ValueError("Batch size must be between 1 and 64")
    if type(cache_mib) is not int or cache_mib < 0:
        raise ValueError("Cache budget must be a nonnegative integer in MiB")
    if any(offsets) and (normals is None or normals.shape != xyz.shape):
        raise ValueError("Nonzero depth requires a normal at each point")
    return xyz[mask], normals[mask] if any(offsets) else None


class Conv:
    """Spacing one gives the FiLM MLP a constant zero input at every depth."""

    def __init__(self, layer, dtype):
        conv = layer.conv
        self.weight = conv.weight.to(dtype=dtype, memory_format=LAYOUT, copy=True)
        self.stride = conv.stride
        self.padding = conv.padding
        zero = conv.weight.new_zeros((1, 1))
        gain, bias = layer.norm.film(zero).chunk(2, dim=1)
        self.gain, self.bias = gain[0] + 1.0, bias[0]

    def __call__(self, x, skip=None, activate=True):
        from . import _ops

        # Subtracting the per-channel mean cancels a spatially constant bias
        # in real arithmetic. This path intentionally has different rounding.
        y = F.conv3d(x, self.weight, None, self.stride, self.padding)
        return _ops.normalize(y.contiguous(memory_format=LAYOUT), self.gain, self.bias, skip, activate)


class Engine:
    """Immutable weights copied from an evaluation-mode teacher.

    Rebuild after training or changing the model. No model or volume cache
    survives outside this instance. Predictions are approximate relative to
    the original bfloat16 teacher, even with the same convolution dtype.
    """

    @torch.no_grad()
    def __init__(self, model, *, precision):
        if not isinstance(model, stos) or model.config != stos_config(ink_head="linear"):
            raise ValueError("Use the 25.57M strided linear STOS teacher")
        if model.training:
            raise ValueError("Use model.eval()")
        if precision not in PRECISIONS:
            raise ValueError("Choose precision fp16, bf16 or fp32")
        self.dtype = PRECISIONS[precision]
        self.device = next(model.parameters()).device
        if self.device.type != "cuda" or any(
            p.device != self.device or p.dtype != torch.float32 for p in model.parameters()
        ):
            raise ValueError("Load the float32 checkpoint on one CUDA device")
        with torch.cuda.device(self.device), torch.autocast("cuda", enabled=False):
            if torch.cuda.get_device_capability(self.device)[0] < 8:
                raise ValueError("Use an Ampere or newer CUDA device")
            self._snapshot(model)

    def _snapshot(self, m):
        def block(c):
            return Conv(c, self.dtype)

        def copy(w):
            return w.to(dtype=self.dtype, memory_format=LAYOUT, copy=True)

        self.stem = [block(b.convolution) for b in m.encoder.stem]
        self.stages = [
            [
                (
                    b.stride,
                    block(b.projection) if b.projection is not None else None,
                    block(b.first),
                    block(b.second),
                )
                for b in stage
            ]
            for stage in m.encoder.stages
        ]
        self.joins = [
            (copy(j.up.weight), j.up.bias.to(dtype=self.dtype, copy=True), block(j.blocks[0].convolution))
            for j in m.decoder.joins
        ]
        # The two affine maps commute with trilinear interpolation. Emit one
        # logit rather than 48 temporary features per field location.
        head = m.ink.linear
        field = m.decoder.field
        self.kernel = copy((head.weight @ field.weight.flatten(1)).reshape(1, -1, 1, 1, 1))
        self.bias = (head.weight @ field.bias + head.bias).to(self.dtype)

    def _forward(self, raw):
        from . import _ops

        x, valid = _ops.prepare(raw, self.dtype)
        for conv in self.stem:
            x = conv(x)
        maps = []
        for stage in self.stages:
            for stride, project, first, second in stage:
                skip = x if stride == 1 else F.avg_pool3d(x, stride).contiguous(memory_format=LAYOUT)
                if project is not None:
                    skip = project(skip, activate=False)
                x = second(first(x), skip)
            maps.append(x)
        for (w, b, conv), skip in zip(self.joins, maps[-2::-1], strict=True):
            up = F.conv_transpose3d(x, w, b, stride=2)
            x = conv(torch.cat([up, skip], dim=1).contiguous(memory_format=LAYOUT))
        return F.conv3d(x, self.kernel, self.bias).float().contiguous(), valid

    @torch.no_grad()
    def predict(self, volume, xyz, normals, mask, offsets, *, batch_size=16, cache_mib=512):
        """Return float32 probabilities shaped (depth, height, width).

        Shift in float64, then round each plane (including zero) to float32
        as a scale-one TIFXYZ. Keep exactly the covering windows at step 64.
        Unselected points, invalid shifts and unseen locations remain NaN.
        """
        x, n = inputs(xyz, normals, mask, offsets, batch_size, cache_mib)
        with torch.cuda.device(self.device), torch.autocast("cuda", enabled=False):
            p = windows.plan(x, n, offsets, batch_size, self.device)
            total = torch.zeros(len(offsets) * len(x), dtype=torch.float64, device=self.device)
            weight = torch.zeros_like(total)
            batches = windows.stream(volume, p.origins, batch_size, self.device, cache_mib)
            for raw, desc in zip(batches, p.blocks, strict=True):
                from . import _ops

                field, valid = self._forward(raw)
                _ops.accumulate(field, valid, p.points, p.dst, desc, total, weight)
            # For unsupported points 0/0 yields the NaN sentinel. Reject
            # numerical failures on supported points separately.
            logits = total / weight
            if bool(((weight > 0) & ~torch.isfinite(logits)).any()):
                raise ValueError("Nonfinite STOS output at a supported point")
            prob = torch.sigmoid(logits.clamp(-40, 40)).float()
            output = np.full((len(offsets), *mask.shape), np.nan, np.float32)
            output[:, mask] = prob.view(len(offsets), len(x)).cpu().numpy()
            return output
