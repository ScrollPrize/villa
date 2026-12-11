import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

_HAS_CUDNN_FUSED_CONV = hasattr(torch.ops.aten, "cudnn_convolution_relu") and hasattr(
    torch.ops.aten, "cudnn_convolution_add_relu"
)

try:
    _is_compiling = torch.compiler.is_compiling
except AttributeError:  # torch < 2.3
    import torch._dynamo

    _is_compiling = torch._dynamo.is_compiling


def _active_cudnn_lowp_dtype(x: torch.Tensor):
    """Return bf16/fp16 dtype if fused CUDA cuDNN epilogue kernels should run, else None."""
    # Checked first: Dynamo cannot trace torch.backends.cudnn.is_available()
    # (torch.compile(fullgraph=True) raises Unsupported), so compiled graphs must
    # return before it and use the plain folded Conv3d path.
    if _is_compiling():
        return None
    if not _HAS_CUDNN_FUSED_CONV or not x.is_cuda:
        return None
    # ROCm builds report MIOpen through torch.backends.cudnn; the fused cuDNN
    # epilogue ops are validated on NVIDIA cuDNN only.
    if getattr(torch.version, "hip", None):
        return None
    if not (torch.backends.cudnn.is_available() and torch.backends.cudnn.enabled):
        return None
    if hasattr(torch, "get_autocast_dtype"):
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
    else:  # torch < 2.4
        dt = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else x.dtype
    if dt in (torch.bfloat16, torch.float16):
        return dt
    return None


def fuse_conv3d_bn3d_eval(conv: nn.Conv3d, bn: nn.BatchNorm3d) -> nn.Conv3d:
    """Fold an eval-mode Conv3d -> BatchNorm3d pair into a single Conv3d(bias=True) in float64."""
    if conv.training or bn.training:
        raise RuntimeError("Conv3d + BatchNorm3d folding is evaluation-only; call .eval() first")
    if not bn.track_running_stats or bn.running_mean is None or bn.running_var is None:
        raise RuntimeError("BatchNorm3d must track running statistics to fold into Conv3d")

    with torch.no_grad():
        w = conv.weight.detach().to(torch.float64)
        if conv.bias is not None:
            b_conv = conv.bias.detach().to(torch.float64)
        else:
            b_conv = torch.zeros(w.shape[0], dtype=torch.float64, device=w.device)

        mean = bn.running_mean.detach().to(torch.float64)
        var = bn.running_var.detach().to(torch.float64)
        inv_std = torch.rsqrt(var + bn.eps)
        if bn.affine:
            scale = bn.weight.detach().to(torch.float64) * inv_std
            shift = bn.bias.detach().to(torch.float64) - mean * scale
        else:
            scale = inv_std
            shift = -mean * scale

        fused = nn.Conv3d(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True,
            padding_mode=conv.padding_mode,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
        )
        fused.weight.copy_((w * scale.view(-1, 1, 1, 1, 1)).to(dtype=conv.weight.dtype))
        fused.bias.copy_((b_conv * scale + shift).to(dtype=conv.weight.dtype))
        fused.requires_grad_(False)
        fused.eval()
        return fused


def fuse_resnet_bn_eval(backbone: "ResNet") -> int:
    """Fold all eval-mode Conv3d + BatchNorm3d pairs inside a ResNet backbone.

    Note: Caller-level input normalization before a padded stem Conv3d is
    deliberately NOT folded here because zero-padding breaks pre-conv affine
    equivalence at volume boundaries.
    """
    if backbone.training:
        raise RuntimeError("fuse_resnet_bn_eval requires the backbone to be in eval() mode")

    folded = 0
    if isinstance(backbone.conv1, nn.Conv3d) and isinstance(backbone.bn1, nn.BatchNorm3d):
        backbone.conv1 = fuse_conv3d_bn3d_eval(backbone.conv1, backbone.bn1)
        backbone.bn1 = nn.Identity()
        folded += 1

    for module in backbone.modules():
        if module is backbone:
            continue
        for conv_attr, bn_attr in (("conv1", "bn1"), ("conv2", "bn2"), ("conv3", "bn3")):
            conv = getattr(module, conv_attr, None)
            bn = getattr(module, bn_attr, None)
            if isinstance(conv, nn.Conv3d) and isinstance(bn, nn.BatchNorm3d):
                setattr(module, conv_attr, fuse_conv3d_bn3d_eval(conv, bn))
                setattr(module, bn_attr, nn.Identity())
                folded += 1
        ds = getattr(module, "downsample", None)
        if isinstance(ds, nn.Sequential) and len(ds) == 2:
            if isinstance(ds[0], nn.Conv3d) and isinstance(ds[1], nn.BatchNorm3d):
                ds[0] = fuse_conv3d_bn3d_eval(ds[0], ds[1])
                ds[1] = nn.Identity()
                folded += 1

    if folded > 0:
        backbone._eval_bn_fused = True
    return folded


def get_inplanes():
    return [64, 128, 256, 512]


def conv3x3x3(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes,
                     out_planes,
                     kernel_size=3,
                     stride=stride,
                     padding=1,
                     bias=False)


def conv1x1x1(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes,
                     out_planes,
                     kernel_size=1,
                     stride=stride,
                     bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv3x3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv1x1x1(in_planes, planes)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = conv3x3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = conv1x1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        if (
            not self.training
            and not torch.is_grad_enabled()
            and isinstance(self.bn1, nn.Identity)
            and isinstance(self.bn2, nn.Identity)
            and isinstance(self.bn3, nn.Identity)
            and self.conv1.bias is not None
            and self.conv2.bias is not None
            and self.conv3.bias is not None
        ):
            dt = _active_cudnn_lowp_dtype(x)
            if dt is not None:
                mf = torch.channels_last_3d
                xin = x.to(dtype=dt, memory_format=mf)
                out = torch.ops.aten.cudnn_convolution_relu(
                    xin,
                    self.conv1.weight.detach().to(dtype=dt, memory_format=mf),
                    self.conv1.bias.detach().to(dtype=dt),
                    list(self.conv1.stride),
                    list(self.conv1.padding),
                    list(self.conv1.dilation),
                    self.conv1.groups,
                )
                out = torch.ops.aten.cudnn_convolution_relu(
                    out,
                    self.conv2.weight.detach().to(dtype=dt, memory_format=mf),
                    self.conv2.bias.detach().to(dtype=dt),
                    list(self.conv2.stride),
                    list(self.conv2.padding),
                    list(self.conv2.dilation),
                    self.conv2.groups,
                )
                if self.downsample is not None:
                    if (
                        isinstance(self.downsample, nn.Sequential)
                        and len(self.downsample) == 2
                        and isinstance(self.downsample[0], nn.Conv3d)
                        and isinstance(self.downsample[1], nn.Identity)
                    ):
                        ds_conv = self.downsample[0]
                        ds_bias = ds_conv.bias.detach().to(dtype=dt) if ds_conv.bias is not None else None
                        residual = F.conv3d(
                            xin,
                            ds_conv.weight.detach().to(dtype=dt, memory_format=mf),
                            ds_bias,
                            ds_conv.stride,
                            ds_conv.padding,
                            ds_conv.dilation,
                            ds_conv.groups,
                        )
                    else:
                        residual = self.downsample(xin).to(dtype=dt, memory_format=mf)
                else:
                    residual = xin
                return torch.ops.aten.cudnn_convolution_add_relu(
                    out,
                    self.conv3.weight.detach().to(dtype=dt, memory_format=mf),
                    residual,
                    1.0,
                    self.conv3.bias.detach().to(dtype=dt),
                    list(self.conv3.stride),
                    list(self.conv3.padding),
                    list(self.conv3.dilation),
                    self.conv3.groups,
                )

        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self,
                 block,
                 layers,
                 block_inplanes,
                 n_input_channels=3,
                 conv1_t_size=7,
                 conv1_t_stride=1,
                 no_max_pool=False,
                 shortcut_type='B',
                 widen_factor=1.0,
                 n_classes=400,
                forward_features=False,
                ):
        super().__init__()
        self.forward_features=forward_features
        block_inplanes = [int(x * widen_factor) for x in block_inplanes]

        self.in_planes = block_inplanes[0]
        self.no_max_pool = no_max_pool

        self.conv1 = nn.Conv3d(n_input_channels,
                               self.in_planes,
                               kernel_size=(conv1_t_size, 7, 7),
                               stride=(conv1_t_stride, 2, 2),
                               padding=(conv1_t_size // 2, 3, 3),
                               bias=False)
        self.bn1 = nn.BatchNorm3d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        # self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, block_inplanes[0], layers[0],
                                       shortcut_type)
        self.layer2 = self._make_layer(block,
                                       block_inplanes[1],
                                       layers[1],
                                       shortcut_type,
                                       stride=2)
        self.layer3 = self._make_layer(block,
                                       block_inplanes[2],
                                       layers[2],
                                       shortcut_type,
                                       stride=2)
        self.layer4 = self._make_layer(block,
                                       block_inplanes[3],
                                       layers[3],
                                       shortcut_type,
                                       stride=2)

        self.avgpool = nn.AdaptiveMaxPool3d((1, 1, 1))
        self.fc = nn.Linear(block_inplanes[3] * block.expansion, n_classes)

        self._eval_bn_fused = False
        self._eval_stem_chunk_size = 4

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight,
                                        mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _downsample_basic_block(self, x, planes, stride):
        out = F.avg_pool3d(x, kernel_size=1, stride=stride)
        zero_pads = torch.zeros(out.size(0), planes - out.size(1), out.size(2),
                                out.size(3), out.size(4))
        if isinstance(out.data, torch.cuda.FloatTensor):
            zero_pads = zero_pads.cuda()

        out = torch.cat([out.data, zero_pads], dim=1)

        return out

    def _make_layer(self, block, planes, blocks, shortcut_type, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            if shortcut_type == 'A':
                downsample = partial(self._downsample_basic_block,
                                     planes=planes * block.expansion,
                                     stride=stride)
            else:
                downsample = nn.Sequential(
                    conv1x1x1(self.in_planes, planes * block.expansion, stride),
                    nn.BatchNorm3d(planes * block.expansion))

        layers = []
        layers.append(
            block(in_planes=self.in_planes,
                  planes=planes,
                  stride=stride,
                  downsample=downsample))
        self.in_planes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)

    def train(self, mode: bool = True):
        if mode and getattr(self, "_eval_bn_fused", False):
            raise RuntimeError(
                "Cannot switch a BatchNorm-folded inference ResNet back to train() mode"
            )
        return super().train(mode)

    def _forward_stem_chunk(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not self.training
            and not torch.is_grad_enabled()
            and isinstance(self.bn1, nn.Identity)
            and self.conv1.bias is not None
        ):
            dt = _active_cudnn_lowp_dtype(x)
            if dt is not None:
                mf = torch.channels_last_3d
                y = torch.ops.aten.cudnn_convolution_relu(
                    x.to(dtype=dt, memory_format=mf),
                    self.conv1.weight.detach().to(dtype=dt, memory_format=mf),
                    self.conv1.bias.detach().to(dtype=dt),
                    list(self.conv1.stride),
                    list(self.conv1.padding),
                    list(self.conv1.dilation),
                    self.conv1.groups,
                )
                return y if self.no_max_pool else self.maxpool(y)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        if not self.no_max_pool:
            x = self.maxpool(x)
        return x

    def forward(self, x):
        stem_chunk = getattr(self, "_eval_stem_chunk_size", 0)
        if (
            not self.training
            and not torch.is_grad_enabled()
            and not self.no_max_pool
            and stem_chunk > 0
            and x.shape[0] > stem_chunk
        ):
            # Stem ops are strictly per-sample in eval mode; micro-chunking avoids
            # cuDNN's multi-GB full-batch 7x7x7 workspace and full-res conv1 buffer.
            # Don't reference x inside the comprehension: on Python < 3.12 that makes
            # `del x` below a DELETE_DEREF, which Dynamo cannot compile.
            chunks = [self._forward_stem_chunk(c) for c in x.split(stem_chunk)]
            x = torch.cat(chunks, dim=0)
            del chunks
        else:
            x = self._forward_stem_chunk(x)

        x1 = self.layer1(x)
        del x
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        if self.forward_features:
            return [x1,x2,x3,x4]
        else:
            x = self.avgpool(x4)

            x = x.view(x.size(0), -1)
            x = self.fc(x)

            return x


def generate_model(model_depth, **kwargs):
    assert model_depth in [10, 18, 34, 50, 101, 152, 200]

    if model_depth == 10:
        model = ResNet(BasicBlock, [1, 1, 1, 1], get_inplanes(), **kwargs)
    elif model_depth == 18:
        model = ResNet(BasicBlock, [2, 2, 2, 2], get_inplanes(), **kwargs)
    elif model_depth == 34:
        model = ResNet(BasicBlock, [3, 4, 6, 3], get_inplanes(), **kwargs)
    elif model_depth == 50:
        model = ResNet(Bottleneck, [3, 4, 6, 3], get_inplanes(), **kwargs)
    elif model_depth == 101:
        model = ResNet(Bottleneck, [3, 4, 23, 3], get_inplanes(), **kwargs)
    elif model_depth == 152:
        model = ResNet(Bottleneck, [3, 8, 36, 3], get_inplanes(), **kwargs)
    elif model_depth == 200:
        model = ResNet(Bottleneck, [3, 24, 36, 3], get_inplanes(), **kwargs)

    return model