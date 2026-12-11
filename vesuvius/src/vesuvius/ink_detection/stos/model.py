from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

STAGES = 6
KINDS = ("residual", "plain")
BLOCKS = {"residual": (1, 3, 4, 6, 6, 6), "plain": (2, 2, 2, 2, 2, 2)}
JOIN_CONVOLUTIONS = {"residual": 1, "plain": 2}
STEMS = ("unet", "strided")
NORMS = ("spacing", "plain")
STANDARDIZATIONS = ("none", "view")
FIELD_STRIDES = (1, 2, 4)
INK_HEADS = ("prototypes", "linear")
DEEPEST_STRIDE = 2 ** (STAGES - 1)
BLOCK = DEEPEST_STRIDE // 2
FILM_HIDDEN = 16
SLOPE = 0.01
SPREAD_EPSILON = 1e-6
ATTENTION_HEADS = 4
MLP_RATIO = 4
TEMPERATURE = 0.1
INK_WIDTH = 64
INK_PROTOTYPES = 8


@dataclass(frozen=True)
class stos_config:
    net: str = "residual"
    widths: tuple[int, ...] = (16, 32, 64, 128, 160, 160)
    blocks: tuple[int, ...] | None = None
    stem: str = "strided"
    norm: str = "spacing"
    field_width: int = 48
    field_stride: int = 4
    attention: int = 0
    standardization: str = "none"
    ink_head: str = "prototypes"
    view_side: int = 128

    def resolved_blocks(self) -> tuple[int, ...]:
        if self.blocks is not None:
            return tuple(int(v) for v in self.blocks)
        return BLOCKS[self.net]

    def validate(self) -> None:
        if self.net not in KINDS:
            raise ValueError(f"net {self.net!r}: expected one of {KINDS}")
        if self.stem not in STEMS:
            raise ValueError(f"stem {self.stem!r}: expected one of {STEMS}")
        if self.norm not in NORMS:
            raise ValueError(f"norm {self.norm!r}: expected one of {NORMS}")
        if self.standardization not in STANDARDIZATIONS:
            raise ValueError(f"standardization {self.standardization!r}: expected one of {STANDARDIZATIONS}")
        if self.field_stride not in FIELD_STRIDES:
            raise ValueError(f"field_stride {self.field_stride}: expected one of {FIELD_STRIDES}")
        if self.stem == "strided" and self.field_stride != 4:
            raise ValueError("strided stem requires field_stride == 4")
        if self.ink_head not in INK_HEADS:
            raise ValueError(f"ink_head {self.ink_head!r}: expected one of {INK_HEADS}")
        blocks = self.resolved_blocks()
        if len(self.widths) != STAGES or any(int(v) < 1 for v in self.widths):
            raise ValueError(f"widths {self.widths}: expected {STAGES} positive integers")
        if len(blocks) != STAGES or any(int(v) < 1 for v in blocks):
            raise ValueError(f"blocks {blocks}: expected {STAGES} positive integers")
        if self.field_width < 1:
            raise ValueError(f"field_width {self.field_width}: expected positive integer")
        if self.attention < 0:
            raise ValueError(f"attention {self.attention}: expected non-negative integer")
        if self.view_side <= 0 or self.view_side % DEEPEST_STRIDE != 0:
            raise ValueError(f"view_side {self.view_side}: expected positive multiple of {DEEPEST_STRIDE}")


def shown_ct(ct_VDHW: torch.Tensor, valid_VDHW: torch.Tensor, standardization: str) -> torch.Tensor:
    if standardization == "none":
        return torch.where(valid_VDHW, ct_VDHW, 0)
    seen_VDHW = valid_VDHW.to(ct_VDHW.dtype)
    count_V111 = seen_VDHW.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1)
    mean_V111 = (ct_VDHW * seen_VDHW).sum(dim=(1, 2, 3), keepdim=True) / count_V111
    variance_V111 = ((ct_VDHW - mean_V111).square() * seen_VDHW).sum(dim=(1, 2, 3), keepdim=True) / count_V111
    return torch.where(valid_VDHW, (ct_VDHW - mean_V111) / (variance_V111 + SPREAD_EPSILON).sqrt(), 0)


class Norm(nn.Module):
    def __init__(self, channels: int, norm: str, gain: float) -> None:
        super().__init__()
        self.norm = norm
        if norm == "plain":
            self.gain_C = nn.Parameter(torch.full((channels,), gain))
            self.offset_C = nn.Parameter(torch.zeros(channels))
        else:
            self.film = nn.Sequential(
                nn.Linear(1, FILM_HIDDEN),
                nn.GELU(),
                nn.Linear(FILM_HIDDEN, 2 * channels),
            )
            nn.init.normal_(self.film[0].weight, std=0.25)
            nn.init.zeros_(self.film[0].bias)
            nn.init.zeros_(self.film[2].weight)
            nn.init.zeros_(self.film[2].bias)
            with torch.no_grad():
                self.film[2].bias[:channels] = gain - 1.0

    def forward(self, x_VCDHW: torch.Tensor, spacing_V: torch.Tensor) -> torch.Tensor:
        mean_VC111 = x_VCDHW.mean(dim=(2, 3, 4), keepdim=True)
        variance_VC111 = (x_VCDHW - mean_VC111).square().mean(dim=(2, 3, 4), keepdim=True)
        normalized_VCDHW = (x_VCDHW - mean_VC111) / torch.sqrt(variance_VC111 + 1e-5)
        if self.norm == "plain":
            return self.gain_C[:, None, None, None] * normalized_VCDHW + self.offset_C[:, None, None, None]
        gain_VC, offset_VC = self.film(torch.log2(spacing_V[:, None]).to(x_VCDHW.dtype)).chunk(2, dim=1)
        return (1 + gain_VC[:, :, None, None, None]) * normalized_VCDHW + offset_VC[:, :, None, None, None]


class Convolution(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: int,
        stride: int,
        norm: str,
        bias: bool = True,
        gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel, stride=stride, padding=kernel // 2, bias=bias)
        nn.init.kaiming_normal_(self.conv.weight, a=SLOPE)
        if bias:
            nn.init.zeros_(self.conv.bias)
        self.norm = Norm(out_channels, norm, gain)

    def forward(self, x_VCDHW: torch.Tensor, spacing_V: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x_VCDHW), spacing_V)


def activated(x_VCDHW: torch.Tensor) -> torch.Tensor:
    return F.leaky_relu(x_VCDHW, SLOPE)


class PlainBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, norm: str) -> None:
        super().__init__()
        self.convolution = Convolution(in_channels, out_channels, 3, stride, norm)

    def forward(self, x_VCDHW: torch.Tensor, spacing_V: torch.Tensor) -> torch.Tensor:
        return activated(self.convolution(x_VCDHW, spacing_V))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, norm: str) -> None:
        super().__init__()
        self.stride = stride
        self.first = Convolution(in_channels, out_channels, 3, stride, norm)
        self.second = Convolution(out_channels, out_channels, 3, 1, norm, gain=0.0)
        self.projection = None
        if in_channels != out_channels:
            self.projection = Convolution(in_channels, out_channels, 1, 1, norm, bias=False)

    def forward(self, x_VCDHW: torch.Tensor, spacing_V: torch.Tensor) -> torch.Tensor:
        skip_VCDHW = x_VCDHW if self.stride == 1 else F.avg_pool3d(x_VCDHW, self.stride)
        if self.projection is not None:
            skip_VCDHW = self.projection(skip_VCDHW, spacing_V)
        first_VCDHW = activated(self.first(x_VCDHW, spacing_V))
        branch_VCDHW = self.second(first_VCDHW, spacing_V)
        return activated(branch_VCDHW + skip_VCDHW)


class Encoder(nn.Module):
    def __init__(
        self,
        kind: str,
        widths: tuple[int, ...],
        blocks: tuple[int, ...],
        stem: str,
        norm: str,
        standardization: str,
    ) -> None:
        super().__init__()
        self.standardization = standardization
        block_cls = ResidualBlock if kind == "residual" else PlainBlock
        if stem == "strided":
            strides, first = [2, 2], 2
        else:
            strides, first = [1] if kind == "residual" else [], 0
        channels = 2
        stem_layers = []
        for index, stride in enumerate(strides):
            stem_layers.append(PlainBlock(channels, widths[index], stride, norm))
            channels = widths[index]
        self.stem = nn.ModuleList(stem_layers)
        stages = []
        for stage in range(first, STAGES):
            stage_layers = [block_cls(channels, widths[stage], 1 if stage == first else 2, norm)]
            stage_layers.extend(block_cls(widths[stage], widths[stage], 1, norm) for _ in range(blocks[stage] - 1))
            stages.append(nn.ModuleList(stage_layers))
            channels = widths[stage]
        self.stages = nn.ModuleList(stages)

    def forward(
        self, ct_VDHW: torch.Tensor, valid_VDHW: torch.Tensor, spacing_V: torch.Tensor
    ) -> list[torch.Tensor]:
        shown_VDHW = shown_ct(ct_VDHW, valid_VDHW, self.standardization)
        x_VCDHW = torch.stack([shown_VDHW, valid_VDHW.to(ct_VDHW.dtype)], dim=1)
        for layer in self.stem:
            x_VCDHW = layer(x_VCDHW, spacing_V)
        maps = []
        for stage in self.stages:
            for layer in stage:
                x_VCDHW = layer(x_VCDHW, spacing_V)
            maps.append(x_VCDHW)
        return maps


class Join(nn.Module):
    def __init__(self, deep: int, shallow: int, convolutions: int, norm: str) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(deep, shallow, 2, stride=2)
        nn.init.kaiming_normal_(self.up.weight, a=SLOPE)
        nn.init.zeros_(self.up.bias)
        self.blocks = nn.ModuleList(
            [PlainBlock(2 * shallow if index == 0 else shallow, shallow, 1, norm) for index in range(convolutions)]
        )

    def forward(
        self, deep_VCDHW: torch.Tensor, skip_VCDHW: torch.Tensor, spacing_V: torch.Tensor
    ) -> torch.Tensor:
        x_VCDHW = torch.cat([self.up(deep_VCDHW), skip_VCDHW], dim=1)
        for block in self.blocks:
            x_VCDHW = block(x_VCDHW, spacing_V)
        return x_VCDHW


def cell_encoding(sides: tuple[int, ...], width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    freq_count = width // 6
    # MPS cannot construct float64 tensors. Keep CUDA's calculation on CUDA.
    encoding_device = device if device.type == "cuda" else torch.device("cpu")
    frequency_F = 10_000.0 ** (-torch.arange(freq_count, device=encoding_device, dtype=torch.float64) / freq_count)
    axes = torch.meshgrid(*[torch.arange(n, device=encoding_device, dtype=torch.float64) for n in sides], indexing="ij")
    angle_N3F = torch.stack([axis.flatten() for axis in axes], dim=1)[:, :, None] * frequency_F
    encoding_NC = torch.cat([angle_N3F.sin().flatten(1), angle_N3F.cos().flatten(1)], dim=1)
    return F.pad(encoding_NC, (0, width - 6 * freq_count)).to(device=device, dtype=dtype)


class AttentionBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        if width % ATTENTION_HEADS != 0:
            raise ValueError(f"deepest width {width}: expected multiple of {ATTENTION_HEADS}")
        self.attention_norm = nn.LayerNorm(width)
        self.query_key_value = nn.Linear(width, 3 * width)
        self.mixed = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, MLP_RATIO * width), nn.GELU(), nn.Linear(MLP_RATIO * width, width))
        for last in (self.mixed, self.mlp[2]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, x_VNC: torch.Tensor, encoding_NC: torch.Tensor) -> torch.Tensor:
        V, N, C = x_VNC.shape
        read_VNC = self.attention_norm(x_VNC) + encoding_NC
        query_VHNK, key_VHNK, value_VHNK = (
            self.query_key_value(read_VNC)
            .view(V, N, 3, ATTENTION_HEADS, C // ATTENTION_HEADS)
            .permute(2, 0, 3, 1, 4)
        )
        attended_VHNK = F.scaled_dot_product_attention(query_VHNK, key_VHNK, value_VHNK)
        x_VNC = x_VNC + self.mixed(attended_VHNK.transpose(1, 2).reshape(V, N, C))
        return x_VNC + self.mlp(self.mlp_norm(x_VNC))


class Decoder(nn.Module):
    def __init__(
        self, kind: str, widths: tuple[int, ...], norm: str, field_width: int, field_stride: int
    ) -> None:
        super().__init__()
        self.field_stride = field_stride
        joins = 1 + int(math.log2(BLOCK // field_stride))
        self.joins = nn.ModuleList(
            [
                Join(widths[STAGES - 1 - index], widths[STAGES - 2 - index], JOIN_CONVOLUTIONS[kind], norm)
                for index in range(joins)
            ]
        )
        self.field = nn.Conv3d(widths[STAGES - 1 - joins], field_width, 1)
        nn.init.kaiming_normal_(self.field.weight, a=SLOPE)
        nn.init.zeros_(self.field.bias)

    def forward(self, maps: list[torch.Tensor], spacing_V: torch.Tensor) -> torch.Tensor:
        x_VCDHW = self.joins[0](maps[-1], maps[-2], spacing_V)
        for join, skip_VCDHW in zip(self.joins[1:], maps[-3 : -2 - len(self.joins) : -1], strict=True):
            x_VCDHW = join(x_VCDHW, skip_VCDHW, spacing_V)
        return self.field(x_VCDHW)


class InkVectors(nn.Module):
    def __init__(self, field_width: int) -> None:
        super().__init__()
        self.map = nn.Linear(field_width, INK_WIDTH, bias=False)
        self.prototype_SLK = nn.Parameter(torch.randn(2, INK_PROTOTYPES, INK_WIDTH) / math.sqrt(INK_WIDTH))

    def forward(self, features_QC: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.map(features_QC), dim=1)


class LinearInk(nn.Module):
    def __init__(self, field_width: int) -> None:
        super().__init__()
        self.linear = nn.Linear(field_width, 1)

    def forward(self, features_QC: torch.Tensor) -> torch.Tensor:
        return self.linear(features_QC)[:, 0]


class stos(nn.Module):
    def __init__(self, config: stos_config) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.field_stride = config.field_stride
        self.ink_head = config.ink_head
        blocks = config.resolved_blocks()
        self.encoder = Encoder(config.net, config.widths, blocks, config.stem, config.norm, config.standardization)
        self.attention = nn.ModuleList([AttentionBlock(config.widths[-1]) for _ in range(config.attention)])
        self.decoder = Decoder(config.net, config.widths, config.norm, config.field_width, config.field_stride)
        self.ink: nn.Module = (
            LinearInk(config.field_width) if config.ink_head == "linear" else InkVectors(config.field_width)
        )

    def forward(
        self,
        ct_VDHW: torch.Tensor,
        valid_VDHW: torch.Tensor,
        spacing_V: torch.Tensor | None = None,
    ) -> torch.Tensor:
        V, *sides = ct_VDHW.shape
        if ct_VDHW.ndim != 4 or not ct_VDHW.is_floating_point() or any(n <= 0 or n % DEEPEST_STRIDE != 0 for n in sides):
            raise ValueError(f"ct shape {tuple(ct_VDHW.shape)}: expected floating V x D x H x W multiples of {DEEPEST_STRIDE}")
        if valid_VDHW.dtype != torch.bool or valid_VDHW.shape != ct_VDHW.shape:
            raise ValueError(f"valid {valid_VDHW.dtype} {tuple(valid_VDHW.shape)}: expected bool matching CT")
        if spacing_V is None:
            spacing_V = torch.ones(V, dtype=torch.float32 if ct_VDHW.device.type == "mps" else torch.float64, device=ct_VDHW.device)
        maps = self.encoder(ct_VDHW, valid_VDHW, spacing_V)
        if len(self.attention) > 0:
            deep_VCDHW = maps[-1]
            _, C, *deep_sides = deep_VCDHW.shape
            x_VNC = deep_VCDHW.flatten(2).transpose(1, 2)
            encoding_NC = cell_encoding(tuple(deep_sides), C, deep_VCDHW.device, x_VNC.dtype)
            for block in self.attention:
                x_VNC = block(x_VNC, encoding_NC)
            maps[-1] = x_VNC.transpose(1, 2).reshape(V, C, *deep_sides)
        return self.decoder(maps, spacing_V)


def field_reach(field_CDHW: torch.Tensor, field_stride: int) -> torch.Tensor:
    return field_stride * (torch.tensor(field_CDHW.shape[1:], device=field_CDHW.device, dtype=torch.float32) - 1.0)


def sample_field(field_CDHW: torch.Tensor, voxel_Q3: torch.Tensor, field_stride: int) -> torch.Tensor:
    dtype = torch.promote_types(field_CDHW.dtype, torch.float32)
    reach_3 = field_reach(field_CDHW, field_stride).to(dtype)
    grid_zyx_Q3 = 2.0 * voxel_Q3.to(dtype) / reach_3 - 1.0
    grid_xyz_1Q113 = grid_zyx_Q3.flip(1)[None, :, None, None]
    read_1CQ11 = F.grid_sample(field_CDHW[None].to(dtype), grid_xyz_1Q113, align_corners=True)
    return read_1CQ11[0, :, :, 0, 0].T


def sample_field_batch(field_VCDHW: torch.Tensor, voxel_VQ3: torch.Tensor, field_stride: int) -> torch.Tensor:
    dtype = torch.promote_types(field_VCDHW.dtype, torch.float32)
    reach_3 = field_stride * (
        torch.tensor(field_VCDHW.shape[2:], device=field_VCDHW.device, dtype=dtype) - 1.0
    )
    grid_zyx_VQ3 = 2.0 * voxel_VQ3.to(dtype) / reach_3 - 1.0
    grid_xyz_VQ113 = grid_zyx_VQ3.flip(2)[:, :, None, None]
    read_VCQ11 = F.grid_sample(field_VCDHW.to(dtype), grid_xyz_VQ113, align_corners=True)
    return read_VCQ11[:, :, :, 0, 0].transpose(1, 2)


def ink_logits(ink: nn.Module, features_QC: torch.Tensor) -> torch.Tensor:
    if isinstance(ink, LinearInk):
        return ink(features_QC.to(ink.linear.weight.dtype)).float()
    features_QC = features_QC.to(ink.prototype_SLK.dtype)
    u_QK = ink(features_QC)
    prototype_SLK = F.normalize(ink.prototype_SLK, dim=2)
    logit_QSL = (u_QK @ prototype_SLK.flatten(0, 1).mT / TEMPERATURE).unflatten(1, prototype_SLK.shape[:2])
    logit_QS = logit_QSL.logsumexp(dim=2)
    return (logit_QS[:, 1] - logit_QS[:, 0]).float()


def ink_loss(
    ink: nn.Module,
    features_QC: torch.Tensor,
    target_Q: torch.Tensor,
    weight_Q: torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(ink, LinearInk):
        logit_Q = ink(features_QC.to(ink.linear.weight.dtype))
        loss_Q = F.binary_cross_entropy_with_logits(logit_Q, target_Q.to(logit_Q.dtype), reduction="none")
    else:
        u_QK = ink(features_QC.to(ink.prototype_SLK.dtype))
        prototype_SLK = F.normalize(ink.prototype_SLK, dim=2)
        logit_QS = (u_QK @ prototype_SLK.flatten(0, 1).mT / TEMPERATURE).unflatten(1, prototype_SLK.shape[:2]).logsumexp(dim=2)
        if target_Q.dtype == torch.bool:
            loss_Q = F.cross_entropy(logit_QS, target_Q.to(torch.int64), reduction="none")
        else:
            log_p_QS = F.log_softmax(logit_QS, dim=1)
            prob_Q = target_Q.to(log_p_QS.dtype)
            loss_Q = -(prob_Q * log_p_QS[:, 1] + (1.0 - prob_Q) * log_p_QS[:, 0])
    if weight_Q is None:
        return loss_Q.mean()
    total = weight_Q.sum().to(loss_Q.dtype)
    return (loss_Q * weight_Q.to(loss_Q.dtype)).sum() / total


def decayed_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [
        module.weight
        for module in model.modules()
        if isinstance(module, (nn.Linear, nn.Conv3d, nn.ConvTranspose3d))
    ]


def teacher_copy(student: stos) -> stos:
    return copy.deepcopy(student).requires_grad_(False)


def update_ema(teacher: stos, student: stos, momentum: float = 0.994) -> None:
    with torch.no_grad():
        t_params = list(teacher.parameters())
        s_params = list(student.parameters())
        torch._foreach_mul_(t_params, momentum)
        torch._foreach_add_(t_params, s_params, alpha=1.0 - momentum)


def config_from_settings(settings: dict[str, Any]) -> stos_config:
    net = settings.get("net", settings.get("kind", "residual"))
    widths = tuple(int(v) for v in settings.get("widths", (16, 32, 64, 128, 160, 160)))
    raw_blocks = settings.get("blocks")
    blocks = None if raw_blocks is None else tuple(int(v) for v in raw_blocks)
    return stos_config(
        net=str(net),
        widths=widths,
        blocks=blocks,
        stem=str(settings.get("stem", "strided")),
        norm=str(settings.get("norm", "spacing")),
        field_width=int(settings.get("field_width", 48)),
        field_stride=int(settings.get("field_stride", 4)),
        attention=int(settings.get("attention", 0)),
        standardization=str(settings.get("standardization", "none")),
        ink_head=str(settings.get("ink_head", "prototypes")),
        view_side=int(settings.get("view_side", 128)),
    )


def save_checkpoint(
    path: Path,
    student: stos,
    teacher: stos,
    optimizer: torch.optim.Optimizer,
    update: int,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "student": student.state_dict(),
        "teacher": teacher.state_dict(),
        "optimizer": optimizer.state_dict(),
        "update": int(update),
        "settings": asdict(student.config),
    }
    if extra is not None:
        payload.update(extra)
    partial = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, partial)
    partial.replace(path)


def default_device() -> torch.device:
    """CUDA if available, else Apple's MPS, else the CPU: the device ``stos infer`` and ``stos grow`` use without ``--device``."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(
    path: str | Path,
    *,
    weights: str = "teacher",
    device: str | torch.device = "cpu",
) -> tuple[stos, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "settings" not in checkpoint:
        raise ValueError(f"checkpoint {path} is missing 'settings'")
    if weights not in checkpoint:
        raise ValueError(f"checkpoint {path} has no '{weights}' state dict")
    config = config_from_settings(checkpoint["settings"])
    model = stos(config)
    raw_state = checkpoint[weights]
    state = {k.removeprefix("_orig_mod."): v for k, v in raw_state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device), checkpoint
