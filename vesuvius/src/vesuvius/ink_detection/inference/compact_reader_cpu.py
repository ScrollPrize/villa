"""Run the largest Reader V3 convolutions in blocks on a CPU."""

from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F


def check_layer(layer):
    if not isinstance(layer, torch.nn.Conv3d):
        raise TypeError("Expected nn.Conv3d")
    if (layer.training or layer.kernel_size != (3, 3, 3) or layer.groups != 1 or
        layer.stride != (1, 1, 1) or layer.padding != (1, 1, 1) or
        layer.dilation != (1, 1, 1) or layer.padding_mode != 'zeros'):
        raise ValueError("Use an evaluation-mode 3x3x3 layer with unit padding, stride and dilation")
    if layer.weight.device.type != 'cpu' or layer.weight.dtype != torch.float32:
        raise ValueError("Only CPU float32 weights are supported")


def block_shape(shape):
    """Choose a full-width block with at most 32 MiB of im2col entries."""
    n, c, d, h, w = shape
    dz = min(d, 2)
    rows = (32 * 1024**2) // (4 * n * c * 27 * dz * w)
    if rows < 1:
        raise ValueError('One row exceeds the column budget')
    return dz, h if h <= rows else (rows // 8 * 8 if rows >= 8 else rows)


def stripes(layer, x):
    """Split depth and height. Keep all channels and one neighbour at each edge."""
    check_layer(layer)
    if torch.is_grad_enabled() or torch.is_autocast_enabled('cpu'):
        raise ValueError('Disable gradients and CPU autocast')
    if x.ndim != 5 or x.shape[1] != layer.in_channels or min(x.shape) < 1:
        raise ValueError('Invalid NCDHW input')
    if x.device.type != 'cpu' or x.dtype != torch.float32:
        raise ValueError('Only CPU float32 input is supported')
    n, c, d, h, w = x.shape
    dz, dy = block_shape(x.shape)
    out = x.new_empty((n, layer.out_channels, d, h, w))
    # Reuse one buffer. A short last block still needs contiguous memory.
    arena = x.new_empty(n * c * (dz + 2) * (dy + 2) * w)
    for z in range(0, d, dz):
        end = min(z + dz, d)
        za, zb = max(z - 1, 0), min(end + 1, d)
        top = int(z == 0)
        for y in range(0, h, dy):
            stop = min(y + dy, h)
            ya, yb = max(y - 1, 0), min(stop + 1, h)
            left = int(y == 0)
            dep, rows = end - z + 2, stop - y + 2
            # Borrow one real plane or row on each side of an internal seam.
            buf = arena[:n * c * dep * rows * w].view(n, c, dep, rows, w)
            if top:
                buf[:, :, 0].zero_()
            if end == d:
                buf[:, :, -1].zero_()
            if left:
                buf[:, :, :, 0].zero_()
            if stop == h:
                buf[:, :, :, -1].zero_()
            buf[:, :, top:top + zb - za, left:left + yb - ya].copy_(x[:, :, za:zb, ya:yb])
            out[:, :, z:end, y:stop] = F.conv3d(buf, layer.weight, layer.bias, padding=(0, 0, 1))
    return out


def layers(model):
    stems = [m for m in model.modules() if type(m).__name__ == 'LocalDepthFusionStem']
    if len(stems) != 1:
        raise ValueError('Expected one Reader V3 stem')
    seq = getattr(stems[0], 'features', None)
    if type(seq) is not torch.nn.Sequential or len(seq) != 6:
        raise ValueError('Unexpected stem layout')
    for i, channels in ((0, 1), (3, 16)):
        layer = seq[i]
        if (type(layer) is not torch.nn.Conv3d or layer.in_channels != channels
            or layer.out_channels != 16 or 'forward' in vars(layer) or '_conv_forward' in vars(layer)
            or type(seq[i + 1]) is not torch.nn.InstanceNorm3d
            or type(seq[i + 2]) is not torch.nn.LeakyReLU):
            raise ValueError('Expected stock Conv3d, InstanceNorm3d and LeakyReLU')
        check_layer(layer)
    return seq


def check_2d(layer):
    if (type(layer) is not torch.nn.Conv2d or layer.training or
        layer.kernel_size != (3, 3) or layer.groups != 1 or layer.stride != (1, 1) or
        layer.padding != (1, 1) or layer.padding_mode != 'zeros' or layer.dilation != (1, 1)):
        raise ValueError('Expected a stock evaluation Conv2d with 3x3 kernel and unit stride, padding and dilation')
    if any(v.device.type != 'cpu' or v.dtype != torch.float32 for v in layer.parameters()):
        raise ValueError('CPU float32 parameters required')


def flat_layers(model):
    """Find five unique layers and check both paths to each convolution."""
    roots = [m.network for m in model.modules()
             if type(m).__name__ == 'Local3DStem2DUNet' and hasattr(m, 'network')]
    if len(roots) != 1:
        raise ValueError('Expected one Reader V3 network')
    paths = [
        ('shared_encoder.stem.convs.0', 32, 32),
        ('shared_encoder.stages.0.blocks.0.conv1', 32, 32),
        ('shared_encoder.stages.0.blocks.0.conv2', 32, 32),
        ('shared_decoder.stages.3.convs.0', 128, 64),
        ('shared_decoder.stages.4.convs.0', 64, 32),
    ]
    layers2d = {}
    for path, cin, cout in paths:
        try:
            block = roots[0].get_submodule(path)
            conv = block.conv
            alias = block.all_modules[0]
        except (AttributeError, IndexError, TypeError) as err:
            raise ValueError('Unknown Reader block ' + path) from err
        check_2d(conv)
        if (alias is not conv or 'forward' in vars(conv) or '_conv_forward' in vars(conv)
            or conv.in_channels != cin or conv.out_channels != cout or conv in layers2d.values()):
            raise ValueError('Incompatible convolution at ' + path)
        layers2d[path] = conv
    return layers2d


def row_count(shape):
    n, c, h, w = shape
    cap = (32 * 1024**2) // (4 * n * c * 9 * w)
    if cap == 0:
        raise ValueError('One 2D row exceeds the column budget')
    return h if h <= cap else max(cap // 8 * 8, min(7, cap))


def rows_2d(layer, x):
    """Run a 2D convolution in groups of rows, keeping the full width and all channels."""
    check_2d(layer)
    if (torch.is_grad_enabled() or torch.is_autocast_enabled('cpu') or
        x.ndim != 4 or min(x.shape) < 1 or x.shape[1] != layer.in_channels or
        x.dtype != torch.float32 or x.device.type != 'cpu' or not x.is_contiguous()):
        raise ValueError('Expected contiguous NCHW CPU float32 in inference mode')
    n, c, h, w = x.shape
    rows = row_count(x.shape)
    if h == rows:
        return F.conv2d(x, layer.weight, layer.bias, padding=1)
    out = x.new_empty((n, layer.out_channels, h, w))
    space = x.new_empty(n * c * (rows + 2) * w)
    for y in range(0, h, rows):
        end = min(h, y + rows)
        a, b = max(y - 1, 0), min(h, end + 1)
        size = end - y + 2
        buf = space[:n * c * size * w].view(n, c, size, w)
        offset = int(y == 0)
        if offset:
            buf[:, :, 0].zero_()
        if end == h:
            buf[:, :, -1].zero_()
        buf[:, :, offset:offset + b - a].copy_(x[:, :, a:b])
        out[:, :, y:end] = F.conv2d(buf, layer.weight, layer.bias, padding=(0, 1))
    return out


def validate_options(args):
    """Report unsupported settings before loading a model."""
    if args.device != "cpu" or args.gpus:
        raise ValueError("--compact-reader-cpu needs --device cpu and no GPU IDs")
    if args.compile_model:
        raise ValueError("--compact-reader-cpu needs --no-compile")
    if args.batch_size != 1 or args.ensemble_checkpoint or args.tta_mirror:
        raise ValueError("Use one checkpoint, batch size one and no mirror TTA")
    if torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled:
        # Blocked convolutions would replace oneDNN, which already avoids im2col, with a slower kernel.
        raise ValueError("--compact-reader-cpu needs a PyTorch build without oneDNN")


@contextmanager
def compact_reader(model):
    """Run one uncompiled Reader V3 model. Restore its methods on exit."""
    if torch.is_grad_enabled() or torch.is_autocast_enabled("cpu"):
        raise ValueError("Disable gradients and CPU autocast")
    if any(m.training for m in model.modules()):
        raise ValueError("Call eval() first")
    for value in (*model.parameters(), *model.buffers()):
        if value.device.type != "cpu" or value.is_floating_point() and value.dtype != torch.float32:
            raise ValueError("Expected CPU float32")
    stem = layers(model)
    ops = [(stem[0], stripes), (stem[3], stripes)]
    ops.extend((layer, rows_2d) for layer in flat_layers(model).values())
    with ExitStack() as cleanup:
        for layer, op in ops:
            layer.forward = lambda x, op=op, layer=layer: op(layer, x)
            cleanup.callback(delattr, layer, "forward")
        yield model
