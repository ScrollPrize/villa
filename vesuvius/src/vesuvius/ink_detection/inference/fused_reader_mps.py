"""Pool the 17 depth slices of one flat Reader V3 tile on Apple GPUs."""

import os
from contextlib import contextmanager
from platform import machine
from sys import platform

import torch

from vesuvius.ink_detection.inference.inference_runtime import TargetModel
from vesuvius.ink_detection.models.hybrid_3d2d import (
    Local3DStem2DUNet,
    LocalDepthFusionStem,
)

# Keep the shader in the module so it is available in installed wheels.
_POOL_17 = r"""#include <metal_stdlib>
using namespace metal;

// Specialized for one contiguous NCDHW tensor [1,16,17,384,384].
// The first half is the weighted result. The second half holds the maximum.
constant uint P = 384u * 384u;
constant uint C = 16u;
constant uint Z = 17u;

kernel void pool17(device float *out [[buffer(0)]],
                   device const float *features [[buffer(1)]],
                   device const float *weights [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    if (i >= C * P) return;
    uint p = i % P;
    uint base = (i / P) * Z * P + p;
    // Match the M4 reduction order measured by probe.py, including depth 16.
    float maximum = features[base + 16 * P];
    float last = maximum * weights[p + 16 * P];
    float total = 0.0f;
    #pragma unroll
    for (uint z = 0; z < 8; ++z) {
        float a = features[base + z * P];
        float b = features[base + (z + 8) * P];
        maximum = max(maximum, max(a, b));
        float left = a * weights[p + z * P];
        float right = b * weights[p + (z + 8) * P];
        float pair = left + right;
        total = z == 0 ? pair + last : total + pair;
    }
    out[i] = total;
    out[i + C * P] = maximum;
}
"""


def _check_tensor(tensor: torch.Tensor, shape: tuple[int, ...]) -> None:
    if (
        tensor.device.type != "mps"
        or tensor.dtype != torch.float32
        or tuple(tensor.shape) != shape
        or not tensor.is_contiguous()
        or tensor.storage_offset() != 0
        or tensor.is_neg()
    ):
        raise ValueError(f"Expected contiguous float32 MPS tensor {shape} at offset zero")


def _require_runtime() -> None:
    # The shader follows the float32 reduction order measured with this release.
    # Other versions, including Villa's locked 2.12.1, may group sums differently.
    if platform != "darwin" or machine() != "arm64":
        reason = "requires macOS on Apple silicon (arm64)"
    elif str(torch.__version__) != "2.15.0":
        reason = f"requires PyTorch 2.15.0 (found {torch.__version__})"
    elif not torch.backends.mps.is_available():
        reason = "requires an available MPS device"
    elif not callable(getattr(getattr(torch, "mps", None), "compile_shader", None)):
        reason = "requires torch.mps.compile_shader"
    elif any(os.getenv(key, "0") != "0" for key in ("PYTORCH_MPS_FAST_MATH", "PYTORCH_ENABLE_MPS_FALLBACK")):
        reason = "requires MPS fast math and CPU fallback to be off"
    else:
        return
    raise ValueError(f"--fused-reader-mps {reason}. Omit the flag for standard inference.")


def validate_options(args) -> None:
    if args.device != "mps" or args.gpus or args.compile_model:
        raise ValueError("--fused-reader-mps requires --device mps --no-compile and no GPU IDs")
    if args.batch_size != 1 or args.ensemble_checkpoint or args.tta_mirror:
        raise ValueError("Use one checkpoint, batch size one and no mirror TTA")
    _require_runtime()


@contextmanager
def fused_reader(model: TargetModel):
    """Use one uncompiled model exclusively and release the override on exit."""
    if type(model) is not TargetModel or type(model.model) is not Local3DStem2DUNet:
        raise ValueError("Expected one flat Reader V3 model")
    stem = model.model.depth_fusion
    if (
        type(stem) is not LocalDepthFusionStem
        or stem.channels != 16
        or model.model.input_depth != 17
        or "forward" in vars(stem)
    ):
        raise ValueError("Expected the original 16-channel Reader V3 stem at depth 17")
    if any(m.training for m in model.modules()) or not torch.is_inference_mode_enabled():
        raise ValueError("Use eval() and inference_mode()")
    if torch.is_autocast_enabled("mps"):
        raise ValueError("Turn off MPS autocast")
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.device.type != "mps" or (tensor.is_floating_point() and tensor.dtype != torch.float32):
            raise ValueError("Expected a float32 model on MPS")
    _require_runtime()
    library = torch.mps.compile_shader(_POOL_17)

    def forward(image_BCZYX: torch.Tensor) -> torch.Tensor:
        if stem.training or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled("mps"):
            raise ValueError("Keep the stem in float32 inference mode")
        _check_tensor(image_BCZYX, (1, 1, 17, 384, 384))
        features = stem.features(image_BCZYX)
        _check_tensor(features, (1, 16, 17, 384, 384))
        weights = torch.softmax(stem.attention_logits(features).float(), dim=2)
        _check_tensor(weights, (1, 1, 17, 384, 384))
        output = features.new_empty((1, 32, 384, 384))
        library.pool17(output, features, weights, threads=16 * 384 * 384)
        return output

    stem.forward = forward
    try:
        yield model
    finally:
        del stem.forward
