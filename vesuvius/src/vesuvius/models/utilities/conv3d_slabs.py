"""Large 3x3x3 convolutions in depth slabs, for AMD GPUs whose MIOpen cannot run them in one call.

On ROCm, MIOpen runs a 3x3x3 ``nn.Conv3d`` fastest as a matrix product over a workspace 27 times the size of the
input. For the full-resolution layers of a 3D U-Net that workspace does not fit on a Radeon Instinct MI50 (gfx906),
and MIOpen falls back to a naive direct kernel that is many times slower. :func:`apply_conv3d_slabs` changes the
class of every 3x3x3, stride 1, padding 1 ``nn.Conv3d`` in a model, in place, to a subclass that convolves a large
input a slab of depth planes at a time into one output tensor: the same convolution, with a workspace that
fits. Inputs under ``MIN_ELEMENTS`` still take one call.

The modules keep their parameters and their ``state_dict`` keys, so checkpoints load and save unchanged.
"""
import torch
import torch.nn.functional as F
from torch import nn

MIN_ELEMENTS = 2**27  # 64 channels at 128^3


class SlabConv3d(nn.Conv3d):
    """3x3x3, stride 1, padding 1 ``nn.Conv3d`` that convolves a large input in at most ``slabs`` depth slabs."""

    slabs = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.slabs < 2 or x.numel() < MIN_ELEMENTS:
            return super().forward(x)
        depth = x.shape[-3]
        step = -(-depth // self.slabs)
        out = None
        for d in range(0, depth, step):
            e = min(d + step, depth)
            # Each slab reads one plane either side of its own, zero-padded at the ends, like the single call.
            s = F.pad(x[..., max(d - 1, 0):min(e + 1, depth), :, :], (0, 0, 0, 0, int(d == 0), int(e == depth)))
            y = F.conv3d(s, self.weight, self.bias, padding=(0, 1, 1))
            if out is None:
                # Write each slab into one output, so a full copy of the input or output is never held twice.
                out = y.new_empty((*y.shape[:-3], depth, *y.shape[-2:]))
            out[..., d:e, :, :] = y
        return out


def _eligible(m: nn.Module) -> bool:
    return (type(m) is nn.Conv3d and m.kernel_size == (3, 3, 3) and m.stride == (1, 1, 1) and m.padding == (1, 1, 1)
            and m.dilation == (1, 1, 1) and m.groups == 1 and m.padding_mode == "zeros")


def apply_conv3d_slabs(model: nn.Module, slabs: int) -> int:
    """Swap the eligible 3-D convolutions in ``model`` to :class:`SlabConv3d` with ``slabs`` slabs; returns how many."""
    n = 0
    for m in model.modules():
        if _eligible(m):
            m.__class__ = SlabConv3d
            m.slabs = slabs
            n += 1
    return n
