"""Checked WSM v3 prediction. One instance per dedicated CUDA worker."""

import copy
import math
import warnings

import numpy as np
import torch
from torch.nn import functional as F


_TESTED_BUILDS = ("2.5.1+cu124", "2.12.1+cu130")


def _check_outputs(expected, actual):
    if expected.keys() != actual.keys():
        raise ValueError("CUDA replay output keys changed")
    for key, x in expected.items():
        y = actual[key]
        if x is None and y is None:
            continue
        if (
            x is None
            or y is None
            or x.shape != y.shape
            or x.dtype != y.dtype
            or x.tobytes() != y.tobytes()
        ):
            raise ValueError(f"CUDA replay failed byte comparison for {key}")


def checked_predictor(model, device, eager, project, cfg):
    """Check the first full batch once per worker. Only auto may fall back on failure."""
    mode = cfg["cuda_replay"]
    if mode == "off":
        return eager
    auto = mode == "auto"
    if (
        device.type != "cuda"
        or cfg["fp32"]
        or cfg["compile_model"]
        or cfg["emit_tifxyz"]
        or not cfg["q_phase_half_res"]
        or cfg["batch_size"] != 4
        or cfg["side"] != 192
    ):
        if auto:
            return eager
        raise ValueError(
            "CUDA replay needs BF16, batch 4, side 192, half-resolution Q, --no-tifxyz and no --compile"
        )
    if auto and (
        torch.__version__ not in _TESTED_BUILDS
        or torch.cuda.get_device_name(device) != "NVIDIA GeForce RTX 4090"
        or cfg.get("use_raw_model", False)
        or getattr(model, "pooled_phasor_grid", None) != 16
        or getattr(model, "ct_norm", None) != "zscore_nonzero"
    ):
        return eager
    if (
        model.training
        or not model._channels_last_3d
        or not model.pooled_phasor_grid
        or model.decoder_96_only
        or model.vit_attention_mode != "full"
        or len(model.backbone.blocks) != 10
        or not model.heads["Q"].fp32_out
    ):
        if auto:
            return eager
        raise ValueError("CUDA replay requires the full WSM v3 evaluation model")
    replay = None
    disabled = False

    def predict(batch):
        nonlocal replay, disabled
        if disabled:
            return eager(batch)
        if batch.shape != (4, 192, 192, 192) or batch.dtype != np.uint8:
            if not auto and len(batch) == 4:
                raise ValueError(
                    "CUDA replay requires uint8 batches of four 192³ tiles"
                )
            # Release graph storage before running the high-memory eager path.
            replay = None
            return eager(batch)
        if replay is None:
            expected = eager(batch)
            # Keep eager failures and errors on subsequent replays visible.
            # A backend may raise its own compiler exception during setup.
            # Only here do we already have a valid result to return.
            try:
                candidate = _Replay(model, device, project, batch)
                result = candidate(batch)
                _check_outputs(expected, result)
            except Exception as exc:
                if not auto:
                    raise
                disabled = True
                warnings.warn(
                    f"CUDA replay disabled for this worker after first-batch check: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return expected
            replay = candidate
            return result
        return replay(batch)

    return predict


def _specialize(model, kernels, table):
    """Only specialize a worker-local copy. Share weights, never change the caller's model."""
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from ..triton_kernels import trilinear_upsample_3d

    tensors = (*model.parameters(), *model.buffers())
    fast = copy.deepcopy(model, {id(x): x for x in tensors})
    for pool in fast.backbone.down_projection.modules():
        if isinstance(pool, torch.nn.AvgPool3d):
            if (
                pool.kernel_size not in (2, (2, 2, 2))
                or pool.stride not in (2, (2, 2, 2))
                or pool.padding not in (0, (0, 0, 0))
                or pool.ceil_mode
                or pool.divisor_override is not None
            ):
                raise ValueError("Unexpected WSM skip pooling")
            pool.forward = kernels.avg

    def transformer(block):
        a = block.attn
        mlp = block.mlp
        if (
            len(block.axial_attns)
            or a.qkv is None
            or a.q_bias is not None
            or a.num_heads != 10
            or a.num_prefix_tokens != 5
            or not a.fused_attn
            or getattr(a, "inference_precision", "bf16") != "bf16"
            or block.gamma_1 is None
            or block.gamma_2 is None
            or mlp.chunk_dim not in (-1, 2)
            or not isinstance(mlp.act, torch.nn.SiLU)
        ):
            raise ValueError("Unexpected WSM transformer block")

        def forward(x, rope=None, attn_mask=None, rope_shape=None, rope_coords=None):
            if x.shape != (4, 13829, 480) or attn_mask is not None:
                raise ValueError("Expected unmasked full WSM attention")
            if rope is None:
                rope = (
                    block.rope_embed.get_embed(rope_shape)
                    if rope_coords is None
                    else block.rope_embed.get_embed_from_coords(rope_coords)
                )
            raw = a.qkv(block.norm1(x))
            # Enable fused Q/K preparation only on the tested SM89 builds.
            if (
                torch.__version__ in _TESTED_BUILDS
                and torch.cuda.get_device_capability(raw.device) == (8, 9)
                and all(
                    isinstance(n, torch.nn.RMSNorm) and n.eps == 1e-6
                    for n in (a.q_norm, a.k_norm)
                )
            ):
                q, k, v = kernels.assemble(
                    raw, rope, (a.q_norm.weight, a.k_norm.weight)
                )
            else:
                q, k, v = (
                    raw.reshape(4, 13829, 3, 10, 48).permute(2, 0, 3, 1, 4).unbind()
                )
                q = kernels.pad_rotate(a.q_norm(q).type_as(v), rope)
                k = kernels.pad_rotate(a.k_norm(k).type_as(v), rope)
                v = F.pad(v, (0, 16))
            del raw
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                y = F.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(48))[
                    ..., :48
                ]
            y = a.proj_drop(a.proj(a.norm(y.transpose(1, 2).reshape_as(x))))
            x = kernels.residual(x, y, block.gamma_1)
            z = kernels.gated(mlp.fc1(block.norm2(x)), table, mlp.gate_last)
            z = mlp.drop2(mlp.fc2(mlp.norm(mlp.drop1(z))))
            return kernels.residual(x, z, block.gamma_2)

        return forward

    for block in fast.backbone.blocks:
        block.forward = transformer(block)

    def residual(block, x):
        gn = block.norm_first
        y = kernels.villa.group_norm_3d(
            block.first(x), gn.num_groups, gn.weight, gn.bias, gn.eps, apply_silu=True
        )
        z = block.second(y)
        del y
        return kernels.normalize(
            z, block.norm_second, residual=block.skip(x), table=table
        )

    dec = fast.decoder

    def decoder(ct, tokens, skips, *, use_ckpt=False, phase_only=False):
        if use_ckpt or phase_only:
            raise ValueError("Expected full WSM inference")
        y24 = dec.bottom2(dec.bottom1(dec.tokens_proj(tokens)))
        up = trilinear_upsample_3d(dec.proj_24(y24), skips[2].shape[-3:])
        y48 = dec.block_48(torch.cat((up, dec.skip2_proj(skips[2])), dim=1))
        s1 = dec.skip1_proj[0](skips[1])
        y96 = residual(
            dec.block_96, kernels.join(dec.proj_48(y48), s1, dec.skip1_proj[1])
        )
        del s1
        s0 = dec.skip0_proj[0](kernels.pack(skips[0], ct.to(skips[0].dtype)))
        joined = kernels.join(dec.proj_96(y96), s0, dec.skip0_proj[1])
        del s0
        return y24, y48, y96, residual(dec.block_192, joined)

    head = fast.heads["Q"]

    def project_q(x):
        z = kernels.normalize(head[0](x), head[1])
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return head[3](z)

    dec.forward = decoder
    head.forward = project_q
    return fast


class _Replay:
    @torch.no_grad()
    def __init__(self, model, device, project, batch):
        if torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError(
                "CUDA replay needs an Ampere or newer GPU for BF16 FlashAttention"
            )
        from . import _replay_kernels

        self.model = model
        self.device = device
        self.raw = torch.empty(batch.shape, device=device, dtype=torch.uint8)
        self.normalized = torch.empty_like(self.raw[:, None], dtype=torch.float32)
        self._copy(batch)
        # Exhaustive BF16 SiLU table computed by the same torch operator.
        values = (
            torch.arange(65536, device=device, dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16)
        )
        self.table = F.silu(values)
        self.fast = _specialize(model, _replay_kernels, self.table)

        def run():
            fg = (self.raw > 0).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x, skips, features = self.fast._decode_normalized(
                    self.normalized, phase_only=False
                )
                out = self.fast._heads_forward(
                    self.raw[:, None], x, x, skips, *features, False
                )
            return project(
                out,
                fg,
                q_half_res=True,
                emit_tifxyz=False,
                pool_q=_replay_kernels.project_q,
            )

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = run()
        torch.cuda.current_stream(device).wait_stream(stream)

    def _copy(self, batch):
        from .model import normalize_ct

        self.raw.copy_(torch.from_numpy(np.ascontiguousarray(batch)))
        self.normalized.copy_(normalize_ct(self.raw[:, None], mode=self.model.ct_norm))

    @torch.no_grad()
    def __call__(self, batch):
        self._copy(batch)
        self.graph.replay()
        # A writer may retain an earlier batch while the graph reuses its outputs.
        host = {}
        for name, value in self.outputs.items():
            if value is not None:
                host[name] = torch.empty_like(value, device="cpu", pin_memory=True)
                host[name].copy_(value, non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()
        return {
            name: host[name].numpy() if name in host else None for name in self.outputs
        }
