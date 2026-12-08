"""AtlasSurfaceModel: winding-conditioned direct full-surface decoder on AtlasWindingModel.

Supports both 128^3 (17x17 -> 33x33 @ 4 vx) and 192^3 (25x25 -> 49x49 @ 4 vx), frozen or joint
end-to-end training, multi-radius normal-profile refinement, and cross-resolution uv_query warm-start.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import standardise
from vesuvius.neural_tracing.winding_models.atlas_winding.model import AtlasWindingModel
from vesuvius.neural_tracing.winding_models.triton_kernels import (
    ConvGNSiLU3d,
    convert_conv3d_to_channels_last_3d,
    trilinear_upsample_3d,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import (
    discover_windings_in_cube,
    grid_normals_torch,
    make_plane_grid_torch,
    rasterize_surfaces_occupancy,
)


def _sample_grouped_3d(
    vol_b: torch.Tensor,
    cube_idx: torch.Tensor,
    pts_zyx: torch.Tensor,
    *,
    padding_mode: str = "border",
) -> torch.Tensor:
    """Trilinearly sample vol_b (B, C, Z, Y, X) at pts_zyx (M, N, 3) without duplicating 3D volumes."""
    b, c, d, h, w = vol_b.shape
    m, n, _ = pts_zyx.shape
    z = pts_zyx[..., 0] / max(d - 1, 1) * 2.0 - 1.0
    y = pts_zyx[..., 1] / max(h - 1, 1) * 2.0 - 1.0
    x = pts_zyx[..., 2] / max(w - 1, 1) * 2.0 - 1.0
    grid_all = torch.stack((x, y, z), dim=-1)

    if b == 1:
        g = grid_all.reshape(1, m * n, 1, 1, 3)
        samp = F.grid_sample(
            vol_b.float(), g, mode="bilinear", padding_mode=padding_mode, align_corners=True
        )
        return samp[0, :, :, 0, 0].transpose(0, 1).reshape(m, n, c)

    out = vol_b.new_empty((m, n, c), dtype=torch.float32)
    for bi in range(b):
        sel = torch.nonzero(cube_idx == bi, as_tuple=False)[:, 0]
        if sel.numel() == 0:
            continue
        k = sel.numel()
        g = grid_all[sel].reshape(1, k * n, 1, 1, 3)
        samp = F.grid_sample(
            vol_b[bi : bi + 1].float(), g, mode="bilinear", padding_mode=padding_mode, align_corners=True
        )
        out[sel] = samp[0, :, :, 0, 0].transpose(0, 1).reshape(k, n, c)
    return out


class _CrossAttnBlock(nn.Module):
    def __init__(self, dim: int = 256, heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.self_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.self_out = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_q = nn.Linear(dim, dim, bias=False)
        self.cross_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.cross_out = nn.Linear(dim, dim)

        self.norm3 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Linear(hid, dim),
        )

    def zero_init_residual(self) -> None:
        """Zero residual output projections so this block starts as an exact identity (y = x)."""
        nn.init.zeros_(self.self_out.weight)
        nn.init.zeros_(self.self_out.bias)
        nn.init.zeros_(self.cross_out.weight)
        nn.init.zeros_(self.cross_out.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h, hd = self.heads, self.head_dim

        qkv = self.self_qkv(self.norm1(x)).reshape(b, n, 3, h, hd).permute(2, 0, 3, 1, 4)
        sa = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + self.self_out(sa.transpose(1, 2).reshape(b, n, c))

        m = kv.shape[1]
        q = self.cross_q(self.norm2(x)).reshape(b, n, h, hd).transpose(1, 2)
        k_v = self.cross_kv(self.norm_kv(kv)).reshape(b, m, 2, h, hd).permute(2, 0, 3, 1, 4)
        ca = F.scaled_dot_product_attention(q, k_v[0], k_v[1])
        x = x + self.cross_out(ca.transpose(1, 2).reshape(b, n, c))

        x = x + self.mlp(self.norm3(x))
        return x


class _Res2dBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


def _sincos_2d(grid_size: int, dim: int, device: torch.device) -> torch.Tensor:
    """(1, G*G, dim) 2D sinusoidal positional embedding."""
    assert dim % 4 == 0
    half = dim // 4
    freqs = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(half - 1, 1)))
    c = torch.linspace(-1.0, 1.0, grid_size, device=device, dtype=torch.float32)
    uu, vv = torch.meshgrid(c, c, indexing="ij")
    au = uu.reshape(-1, 1) * freqs[None, :] * math.pi
    av = vv.reshape(-1, 1) * freqs[None, :] * math.pi
    return torch.cat((au.sin(), au.cos(), av.sin(), av.cos()), dim=-1)[None]


class AtlasSurfaceModel(nn.Module):
    """Winding-conditioned coarse-to-fine direct surface decoder on AtlasWindingModel."""

    def __init__(
        self,
        winding_ckpt: str | Path | None = None,
        *,
        dim: int = 256,
        heads: int = 8,
        num_layers: int = 4,
        coarse_grid: int = 17,
        fine_grid: int = 33,
        spacing: float = 4.0,
        refine_radii: tuple[tuple[float, ...], ...] = (
            (-4.0, -2.0, 0.0, 2.0, 4.0),
            (-4.0, -2.0, 0.0, 2.0, 4.0),
        ),
        refine_caps: tuple[float, ...] = (12.0, 12.0),
        refine_channels: int = 128,
        refine_dilations: tuple[int, ...] = (1, 1, 1),
        use_local_normal_input: bool = False,
        token_refine_dilations: tuple[int, ...] = (),
        freeze_encoder: bool = True,
        trainable_blocks: int = 0,
        grad_checkpointing: bool = False,
        pretrained_atlas: bool = True,
    ):
        super().__init__()
        self.dim = int(dim)
        self.coarse_grid = int(coarse_grid)
        self.fine_grid = int(fine_grid)
        self.spacing = float(spacing)
        self.coarse_spacing = float(spacing * (fine_grid - 1) / (coarse_grid - 1))
        self.span_half = 0.5 * (fine_grid - 1) * spacing
        self.refine_radii = tuple(tuple(float(v) for v in r) for r in refine_radii)
        self.refine_caps = tuple(float(v) for v in refine_caps)
        if len(self.refine_radii) != len(self.refine_caps):
            raise ValueError(
                f"refine_radii ({len(self.refine_radii)}) and refine_caps ({len(self.refine_caps)}) must have same length"
            )
        self.num_refine = len(self.refine_radii)
        self.use_local_normal_input = bool(use_local_normal_input)
        self.freeze_encoder = bool(freeze_encoder)
        self.grad_checkpointing = bool(grad_checkpointing)

        self.winding = AtlasWindingModel(
            embed_dim=32,
            trainable_blocks=0 if self.freeze_encoder else int(trainable_blocks),
            grad_checkpointing=grad_checkpointing,
            pretrained=pretrained_atlas,
            token_refine_dilations=tuple(int(d) for d in token_refine_dilations),
        )
        if winding_ckpt is not None:
            self.load_winding_checkpoint(winding_ckpt)

        if self.freeze_encoder:
            self.winding.requires_grad_(False)
            self.winding.eval()
        else:
            self.winding.set_trainable_blocks(int(trainable_blocks))

        self.tok_proj = ConvGNSiLU3d(
            nn.Conv3d(480, dim - 64, 1, bias=False),
            nn.GroupNorm(8, dim - 64),
            nn.SiLU(),
        )
        self.aff_proj = nn.Sequential(
            nn.Conv3d(12, 64, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.scene_fuse = nn.Sequential(
            nn.Conv3d(dim, dim, 1, bias=False),
            nn.GroupNorm(8, dim),
            nn.SiLU(),
        )

        self.uv_query = nn.Parameter(torch.randn(1, coarse_grid * coarse_grid, dim) * 0.02)
        self.blocks = nn.ModuleList([_CrossAttnBlock(dim=dim, heads=heads) for _ in range(num_layers)])
        self.coarse_norm = nn.LayerNorm(dim)
        self.coarse_delta = nn.Linear(dim, 3)
        self.coarse_valid = nn.Linear(dim, 1)
        nn.init.zeros_(self.coarse_delta.weight)
        nn.init.zeros_(self.coarse_delta.bias)

        self.q_to_fine = nn.Conv2d(dim, 64, 1)
        rc = int(refine_channels)
        dils = tuple(int(d) for d in refine_dilations)
        base_in_ch = 104 if self.use_local_normal_input else 101
        self.refiners = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(base_in_ch + 4 * len(self.refine_radii[r_idx]), rc, 3, padding=1, bias=False),
                *[_Res2dBlock(rc, dilation=d) for d in dils],
                nn.GroupNorm(8, rc),
                nn.SiLU(),
            )
            for r_idx in range(self.num_refine)
        ])
        self.refine_delta = nn.ModuleList([nn.Conv2d(rc, 3, 1) for _ in range(self.num_refine)])
        self.refine_valid = nn.ModuleList([nn.Conv2d(rc, 1, 1) for _ in range(self.num_refine)])
        for hd in self.refine_delta:
            nn.init.zeros_(hd.weight)
            nn.init.zeros_(hd.bias)

        uv_lin = torch.linspace(-1.0, 1.0, fine_grid, dtype=torch.float32)
        uu, vv = torch.meshgrid(uv_lin, uv_lin, indexing="ij")
        self.register_buffer("uv_fine", torch.stack((uu, vv), dim=0)[None], persistent=False)
        self.register_buffer("pos_2d_buf", _sincos_2d(coarse_grid, dim, torch.device("cpu")), persistent=False)
        self._compiled_encode = None
        self._compiled_cross_attn = None
        self._channels_last_3d = False

    def enable_channels_last_3d(self) -> None:
        """Convert 3D encoder/projection conv weights to channels_last_3d (zero numeric change)."""
        self.winding.enable_channels_last_3d()
        convert_conv3d_to_channels_last_3d(self.tok_proj)
        self._channels_last_3d = True

    def enable_encoder_compile(self) -> None:
        """Compile the fixed-shape 3D winding encoder path without altering state_dict keys."""
        self._compiled_encode = torch.compile(self._encode_cube_impl)

    def _cross_attn_stack(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        use_q_ckpt = self.grad_checkpointing and torch.is_grad_enabled() and kv.shape[1] > 4096
        for blk in self.blocks:
            q = checkpoint(blk, q, kv, use_reentrant=False) if use_q_ckpt else blk(q, kv)
        return self.coarse_norm(q)

    def enable_decoder_compile(self) -> None:
        """Compile the variable-sheet cross-attention stack without altering state_dict keys."""
        self._compiled_cross_attn = torch.compile(self._cross_attn_stack, dynamic=True)

    def load_winding_checkpoint(self, ckpt_path: str | Path) -> int:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
        has_pref = any(k.startswith("winding.") for k in raw_sd)
        sd = {k[len("winding."):]: v for k, v in raw_sd.items() if k.startswith("winding.")} if has_pref else raw_sd
        missing, unexpected = self.winding.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if not k.startswith("token_refine.")]
        if unexpected or bad_missing:
            raise RuntimeError(
                f"Incompatible winding checkpoint {ckpt_path}: missing={bad_missing[:8]}, unexpected={unexpected[:8]}"
            )
        if "ema" in ckpt:
            pmap = dict(self.winding.named_parameters())
            for k, v in ckpt["ema"].items():
                kc = k.replace("_orig_mod.", "")
                if has_pref:
                    if not kc.startswith("winding."):
                        continue
                    kc = kc[len("winding."):]
                if kc in pmap:
                    pmap[kc].data.copy_(v)
        return int(ckpt.get("step", -1))

    def load_surface_head_checkpoint(self, ckpt_path: str | Path) -> int:
        """Warm-start surface decoder head weights (auto-resizing uv_query e.g. 17x17 -> 25x25)."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
        if "ema" in ckpt:
            for k, v in ckpt["ema"].items():
                kc = k.replace("_orig_mod.", "")
                if kc in raw_sd and not kc.startswith("winding."):
                    raw_sd[kc] = v
        own = self.state_dict()
        loaded = 0
        for k, v in raw_sd.items():
            if k.startswith("winding.") or k not in own:
                continue
            if k == "uv_query" and v.shape != own[k].shape and v.shape[-1] == self.dim:
                old_g = int(round(math.sqrt(v.shape[1])))
                new_g = self.coarse_grid
                v2d = v.reshape(1, old_g, old_g, self.dim).permute(0, 3, 1, 2)
                v_up = F.interpolate(v2d, size=(new_g, new_g), mode="bilinear", align_corners=True)
                own[k].copy_(v_up.permute(0, 2, 3, 1).reshape(1, new_g * new_g, self.dim))
                loaded += 1
            elif v.shape == own[k].shape:
                own[k].copy_(v)
                loaded += 1
            elif (
                v.ndim == 4
                and own[k].ndim == 4
                and v.shape[0] == own[k].shape[0]
                and v.shape[2:] == own[k].shape[2:]
                and (own[k].shape[1] - v.shape[1]) == 3
                and self.use_local_normal_input
            ):
                # Warm-start wider input conv only for the +3 appended local-normal channels
                own[k].zero_()
                own[k][:, : v.shape[1]].copy_(v)
                loaded += 1
        # Zero-init any newly appended cross-attention blocks not present in the warm-start checkpoint
        loaded_block_ids = {
            int(k.split(".")[1])
            for k in raw_sd
            if k.startswith("blocks.") and k in own and raw_sd[k].shape == own[k].shape
        }
        if loaded_block_ids:
            for bi, blk in enumerate(self.blocks):
                if bi not in loaded_block_ids:
                    blk.zero_init_residual()
        return loaded

    def load_joint_resume_state_dict(self, raw_sd: dict[str, torch.Tensor]) -> list[str]:
        """Load joint checkpoint allowing zero-init capacity extensions (extra blocks.* or winding.token_refine.*)."""
        sd = {k.replace("_orig_mod.", ""): v for k, v in raw_sd.items()}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad_missing = [
            k for k in missing
            if not (k.startswith("blocks.") or k.startswith("winding.token_refine."))
        ]
        if unexpected or bad_missing:
            raise RuntimeError(
                f"Incompatible joint resume state_dict: missing={bad_missing[:8]}, unexpected={unexpected[:8]}"
            )
        missing_blocks = sorted({int(k.split(".")[1]) for k in missing if k.startswith("blocks.")})
        for bi in missing_blocks:
            self.blocks[bi].zero_init_residual()
        return missing

    def surface_head_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if (not n.startswith("winding.")) and p.requires_grad]

    def joint_parameter_groups(
        self,
        *,
        surface_lr: float = 1.5e-4,
        winding_head_lr: float = 3.0e-5,
        decoder_lr: float = 3.0e-5,
        backbone_lr: float = 1.0e-5,
        token_refine_lr: float | None = None,
    ) -> list[dict]:
        groups = [{"params": self.surface_head_parameters(), "lr": surface_lr, "name": "surface_head"}]
        if not self.freeze_encoder:
            groups.extend(
                self.winding.trainable_parameter_groups(
                    head_lr=winding_head_lr,
                    decoder_lr=decoder_lr,
                    backbone_lr=backbone_lr,
                    token_refine_lr=token_refine_lr,
                )
            )
        return groups

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.winding.eval()
        else:
            self.winding.atlas.backbone.eval()
        return self

    def encode_cube(self, ct: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run AtlasWindingModel once on ct (B, D, H, W) and return multi-scale winding & decoder outputs."""
        if (
            self._compiled_encode is not None
            and (not self.freeze_encoder)
            and torch.is_grad_enabled()
        ):
            return self._compiled_encode(ct)
        return self._encode_cube_impl(ct)

    def _encode_cube_impl(self, ct: torch.Tensor) -> dict[str, torch.Tensor]:
        x = standardise(ct)
        b, _, d, h, w = x.shape
        enc_grad = (not self.freeze_encoder) and torch.is_grad_enabled()
        use_ckpt = self.grad_checkpointing and enc_grad

        with torch.set_grad_enabled(enc_grad):
            bb_tuned = enc_grad and any(p.requires_grad for p in self.winding.atlas.backbone.parameters())
            with torch.set_grad_enabled(bb_tuned):
                features = self.winding.atlas.backbone.forward_features(x)
            tokens = (
                features["x_norm_patchtokens"]
                .transpose(1, 2)
                .reshape(b, 480, d // 8, h // 8, w // 8)
            )
            skips = features["embed_skips"][:3]
            x_dec = x
            if self._channels_last_3d and x.is_cuda:
                tokens = tokens.contiguous(memory_format=torch.channels_last_3d)
                skips = [s.contiguous(memory_format=torch.channels_last_3d) for s in skips]
                x_dec = x.contiguous(memory_format=torch.channels_last_3d)
            if self.winding.token_refine is not None:
                tokens = self.winding.token_refine(tokens)
            dec = self.winding.atlas.decoder
            y = dec.bottom(dec.tokens(tokens))
            y = dec.block2(torch.cat((dec.up2(y), dec.skip2(skips[2])), 1))
            if use_ckpt:
                y = checkpoint(lambda a, s: dec.block1(torch.cat((dec.up1(a), dec.skip1(s)), 1)), y, skips[1], use_reentrant=False)
                y = checkpoint(lambda a, s, inp: dec.block0(torch.cat((dec.up0(a), dec.skip0(s), inp.to(a.dtype)), 1)), y, skips[0], x_dec, use_reentrant=False)
                feat = checkpoint(dec.refine, y, use_reentrant=False)
                band_logits = dec.band(feat).float()
                normal_xyz = F.normalize(checkpoint(dec.normal, feat, use_reentrant=False).float(), dim=1, eps=1e-6)
            else:
                y = dec.block1(torch.cat((dec.up1(y), dec.skip1(skips[1])), 1))
                y = dec.block0(torch.cat((dec.up0(y), dec.skip0(skips[0]), x_dec.to(y.dtype)), 1))
                feat = dec.refine(y)
                band_logits = dec.band(feat).float()
                normal_xyz = F.normalize(dec.normal(feat).float(), dim=1, eps=1e-6)

            band_p = band_logits.sigmoid()
            normal_zyx = normal_xyz[:, [2, 1, 0]]
            ctx = trilinear_upsample_3d(self.winding.token_ctx(tokens), (d, h, w))
            fused = torch.cat((feat, ctx.to(feat.dtype)), dim=1)
            if use_ckpt:
                embedding = F.normalize(checkpoint(self.winding.embed_head, fused, use_reentrant=False).float(), dim=1, eps=1e-6)
                phase = checkpoint(self.winding.phase_head, fused, use_reentrant=False).float()
            else:
                embedding = F.normalize(self.winding.embed_head(fused).float(), dim=1, eps=1e-6)
                phase = self.winding.phase_head(fused).float()

        band_half = F.avg_pool3d(band_p, 2)
        normal_half = F.normalize(F.avg_pool3d(normal_zyx, 2), dim=1, eps=1e-6)
        emb_half = F.normalize(F.avg_pool3d(embedding, 2), dim=1, eps=1e-6)
        phase_half = F.avg_pool3d(phase, 2)

        return {
            "tok_proj": self.tok_proj(tokens),
            "feat": feat,
            "band": band_logits,
            "band_p": band_p,
            "normal": normal_xyz,
            "normal_zyx": normal_zyx,
            "embedding": embedding,
            "phase": phase,
            "band_64": band_half,
            "normal_64": normal_half,
            "emb_64": emb_half,
            "phase_64": phase_half,
        }

    def _build_winding_affinity_tok(
        self,
        enc: dict[str, torch.Tensor],
        cube_idx: torch.Tensor,
        anchor_zyx: torch.Tensor,
        frame_zyx: torch.Tensor,
        phi_m: torch.Tensor,
        emb_m: torch.Tensor,
    ) -> torch.Tensor:
        """Compute (M, 12, D/8, H/8, W/8) winding-specific affinity & local-frame geometry."""
        m = cube_idx.shape[0]
        device = cube_idx.device
        band_h = enc["band_64"]
        normal_h = enc["normal_64"]
        emb_h = enc["emb_64"]
        phase_h = enc["phase_64"]
        gd, gh, gw = band_h.shape[2] // 4, band_h.shape[3] // 4, band_h.shape[4] // 4
        side_half = max(0.5 * float(enc["band_p"].shape[2]), 1.0)

        cz = torch.arange(gd, device=device, dtype=torch.float32) * 8.0 + 4.0
        cy = torch.arange(gh, device=device, dtype=torch.float32) * 8.0 + 4.0
        cx = torch.arange(gw, device=device, dtype=torch.float32) * 8.0 + 4.0
        zz, yy, xx = torch.meshgrid(cz, cy, cx, indexing="ij")
        c_tok = torch.stack((zz, yy, xx), dim=-1)

        work_dtype = torch.bfloat16 if (device.type == "cuda" and torch.is_autocast_enabled()) else torch.float32
        chunk = 16
        chunks: list[torch.Tensor] = []
        for s0 in range(0, m, chunk):
            s1 = min(m, s0 + chunk)
            ci = cube_idx[s0:s1]
            em = emb_m[s0:s1].to(dtype=work_dtype)
            anc = anchor_zyx[s0:s1]
            fr = frame_zyx[s0:s1]

            bh = band_h[ci].to(dtype=work_dtype)
            eh = emb_h[ci].to(dtype=work_dtype)
            nh = normal_h[ci].to(dtype=work_dtype)

            cos_h = torch.einsum("kczyx,kc->kzyx", eh, em).unsqueeze(1)
            # Subtract phase in fp32 before casting to bf16 to avoid ULP cancellation when |phase| is large
            dphi_h = (
                phase_h[ci].float() - phi_m[s0:s1].float()[:, None, None, None, None]
            ).clamp(-4.0, 4.0).to(dtype=work_dtype)
            w_self = bh * torch.sigmoid((cos_h - 0.5) * 8.0) * torch.exp(-0.5 * (dphi_h / 0.35).square())
            w_adj = bh * torch.exp(-0.5 * ((dphi_h.abs() - 1.0) / 0.35).square())

            f_self_max = F.max_pool3d(w_self, 4)
            f_self_avg = F.avg_pool3d(w_self, 4)
            f_adj_max = F.max_pool3d(w_adj, 4)
            f_cos_max = F.max_pool3d(cos_h, 4)
            f_dphi_avg = F.avg_pool3d(dphi_h, 4) / 4.0
            f_band_max = F.max_pool3d(bh, 4)

            n_t = F.avg_pool3d(nh, 4).float()
            n_loc = torch.einsum("kij,kjzyx->kizyx", fr, n_t).to(dtype=work_dtype)
            rel = (c_tok[None] - anc[:, None, None, None, :]) / side_half
            rel_loc = torch.einsum("kij,kzyxj->kizyx", fr, rel).to(dtype=work_dtype)

            chunks.append(
                torch.cat(
                    (f_self_max, f_self_avg, f_adj_max, f_cos_max, f_dphi_avg, f_band_max, n_loc, rel_loc),
                    dim=1,
                )
            )
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def _sample_normal_profile(
        self,
        enc: dict[str, torch.Tensor],
        cube_idx: torch.Tensor,
        pts_fine: torch.Tensor,
        n_loc: torch.Tensor,
        phi_m: torch.Tensor,
        emb_m: torch.Tensor,
        offs: tuple[float, ...],
    ) -> torch.Tensor:
        """Sample full-res winding features along a 5-point normal profile + center feat -> (M, 52, G, G)."""
        m, g, _, _ = pts_fine.shape
        n_pts = g * g
        pts_flat = pts_fine.reshape(m, n_pts, 3)
        n_flat = n_loc.reshape(m, n_pts, 3)

        all_pts = torch.cat([pts_flat + o * n_flat for o in offs], dim=1)
        d_vol, h_vol, w_vol = enc["band_p"].shape[2:]
        in_all = (
            (all_pts[..., 0] >= 0.0) & (all_pts[..., 0] <= d_vol - 1.0)
            & (all_pts[..., 1] >= 0.0) & (all_pts[..., 1] <= h_vol - 1.0)
            & (all_pts[..., 2] >= 0.0) & (all_pts[..., 2] <= w_vol - 1.0)
        ).unsqueeze(-1)

        b_s = _sample_grouped_3d(enc["band_p"], cube_idx, all_pts, padding_mode="zeros")
        p_s = _sample_grouped_3d(enc["phase"], cube_idx, all_pts, padding_mode="border")
        e_s = _sample_grouped_3d(enc["embedding"], cube_idx, all_pts, padding_mode="zeros")
        n_s = _sample_grouped_3d(enc["normal_zyx"], cube_idx, all_pts, padding_mode="zeros")

        cos_raw = (F.normalize(e_s, dim=-1, eps=1e-6) * emb_m[:, None, :]).sum(dim=-1, keepdim=True)
        cos_s = torch.where(in_all, cos_raw, torch.zeros_like(cos_raw))
        dphi_raw = (p_s - phi_m[:, None, None]).clamp(-3.0, 3.0) / 3.0
        dphi_s = torch.where(in_all, dphi_raw, torch.ones_like(dphi_raw))
        n_rep = n_flat.repeat(1, len(offs), 1)
        ncos_raw = (F.normalize(n_s, dim=-1, eps=1e-6) * n_rep).sum(dim=-1, keepdim=True).abs()
        ncos_s = torch.where(in_all, ncos_raw, torch.zeros_like(ncos_raw))

        prof = torch.cat((b_s, cos_s, dphi_s, ncos_s), dim=-1)
        prof = prof.reshape(m, len(offs), g, g, 4).permute(0, 1, 4, 2, 3).reshape(m, len(offs) * 4, g, g)

        f0 = _sample_grouped_3d(enc["feat"], cube_idx, pts_flat, padding_mode="zeros")
        f0 = f0.reshape(m, g, g, 32).permute(0, 3, 1, 2)
        return torch.cat((prof, f0), dim=1)

    def decode_windings(
        self,
        enc: dict[str, torch.Tensor],
        cube_idx: torch.Tensor,
        anchor_zyx: torch.Tensor,
        frame_zyx: torch.Tensor,
        phi_m: torch.Tensor | None = None,
        emb_m: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Decode M target windings into full (coarse + fine) 3D surface grids & validity masks."""
        m = cube_idx.shape[0]
        device = cube_idx.device
        if phi_m is None:
            phi_m = _sample_grouped_3d(enc["phase"], cube_idx, anchor_zyx[:, None, :])[:, 0, 0]
        if emb_m is None:
            emb_m = F.normalize(
                _sample_grouped_3d(enc["embedding"], cube_idx, anchor_zyx[:, None, :])[:, 0, :],
                dim=-1,
                eps=1e-6,
            )

        aff_tok = self._build_winding_affinity_tok(enc, cube_idx, anchor_zyx, frame_zyx, phi_m, emb_m)
        aff_f = self.aff_proj(aff_tok)
        # Factor the 1x1x1 scene_fuse conv so tok_proj is projected once per cube instead of
        # duplicating (M, dim-64, D/8, H/8, W/8) and concatenating across all M sheets.
        fuse_w = self.scene_fuse[0].weight
        c_tok_ch = enc["tok_proj"].shape[1]
        tok_fused = F.conv3d(enc["tok_proj"], fuse_w[:, :c_tok_ch], None)
        aff_fused = F.conv3d(aff_f, fuse_w[:, c_tok_ch:], self.scene_fuse[0].bias)
        scene = self.scene_fuse[2](self.scene_fuse[1](tok_fused[cube_idx] + aff_fused))
        kv = scene.flatten(2).transpose(1, 2)

        q = (self.uv_query + self.pos_2d_buf.to(dtype=self.uv_query.dtype)).expand(m, -1, -1)
        if self._compiled_cross_attn is not None and torch.is_grad_enabled():
            q_out = self._compiled_cross_attn(q, kv)
        else:
            q_out = self._cross_attn_stack(q, kv)

        gc = self.coarse_grid
        gf = self.fine_grid
        raw_dc = self.span_half * torch.tanh(self.coarse_delta(q_out)).reshape(m, gc, gc, 3)
        valid_c = self.coarse_valid(q_out).reshape(m, gc, gc)

        p_init_c = make_plane_grid_torch(anchor_zyx, frame_zyx, gc, self.coarse_spacing)
        tu, tv, nn_m = frame_zyx[:, 0], frame_zyx[:, 1], frame_zyx[:, 2]
        pts_c = (
            p_init_c
            + raw_dc[..., 0:1] * tu[:, None, None, :]
            + raw_dc[..., 1:2] * tv[:, None, None, :]
            + raw_dc[..., 2:3] * nn_m[:, None, None, :]
        )

        pts_f = F.interpolate(
            pts_c.permute(0, 3, 1, 2), size=(gf, gf), mode="bilinear", align_corners=True
        ).permute(0, 2, 3, 1)
        q_2d = q_out.transpose(1, 2).reshape(m, self.dim, gc, gc)
        q_fine = F.interpolate(self.q_to_fine(q_2d), size=(gf, gf), mode="bilinear", align_corners=True)
        p_init_f = make_plane_grid_torch(anchor_zyx, frame_zyx, gf, self.spacing)
        uv_f = self.uv_fine.expand(m, -1, -1, -1)

        pts_steps = []
        valid_steps = []
        for r_idx in range(self.num_refine):
            n_loc = grid_normals_torch(pts_f.detach(), nn_m)
            prof = self._sample_normal_profile(
                enc, cube_idx, pts_f.detach(), n_loc, phi_m, emb_m, self.refine_radii[r_idx]
            )
            disp_loc = torch.einsum("mij,muvj->miuv", frame_zyx, (pts_f.detach() - p_init_f) / self.span_half)
            if self.use_local_normal_input:
                n_loc_frame = torch.einsum("mij,muvj->miuv", frame_zyx, n_loc)
                inp = torch.cat((q_fine, prof, uv_f, disp_loc, n_loc_frame), dim=1)
            else:
                inp = torch.cat((q_fine, prof, uv_f, disp_loc), dim=1)
            h_f = self.refiners[r_idx](inp)
            dd = self.refine_caps[r_idx] * torch.tanh(self.refine_delta[r_idx](h_f)).permute(0, 2, 3, 1)
            pts_f = (
                pts_f
                + dd[..., 0:1] * tu[:, None, None, :]
                + dd[..., 1:2] * tv[:, None, None, :]
                + dd[..., 2:3] * nn_m[:, None, None, :]
            )
            valid_f = self.refine_valid[r_idx](h_f)[:, 0]
            pts_steps.append(pts_f)
            valid_steps.append(valid_f)

        return {
            "pts_17": pts_c,
            "valid_17": valid_c,
            "pts_33_mid": pts_steps[0],
            "valid_33_mid": valid_steps[0],
            "pts_33": pts_steps[-1],
            "valid_33": valid_steps[-1],
            "pts_refine_steps": pts_steps,
            "valid_refine_steps": valid_steps,
            "phi_m": phi_m,
            "emb_m": emb_m,
        }

    def _decode_winding_list(
        self, enc: dict[str, torch.Tensor], windings: list[dict[str, torch.Tensor]], device: torch.device
    ) -> dict[str, torch.Tensor]:
        m = len(windings)
        cube_idx = torch.zeros(m, dtype=torch.long, device=device)
        anchor_zyx = torch.stack([w["anchor_zyx"] for w in windings], dim=0)
        frame_zyx = torch.stack([w["frame_zyx"] for w in windings], dim=0)
        phi_m = torch.stack([w["phi_m"] for w in windings], dim=0)
        emb_m = torch.stack([w["emb_m"] for w in windings], dim=0)
        return self.decode_windings(enc, cube_idx, anchor_zyx, frame_zyx, phi_m, emb_m)

    @torch.no_grad()
    def infer_cube_all_windings(
        self,
        ct_single: torch.Tensor,
        *,
        band_thresh: float | None = None,
        border: int | None = None,
        min_vox: int | None = None,
        max_windings: int | None = None,
        max_candidates: int | None = None,
        residual_pass: bool = False,
        max_residual: int = 16,
        residual_dilate_vx: float = 2.2,
        residual_trim_vx: float = 1.6,
        residual_min_vox: int = 60,
        residual_min_new_verts: int = 24,
    ) -> dict[str, object]:
        """Single-cube unprompted inference: discover ALL windings in a cube and decode all surfaces.

        When `residual_pass=True`, performs a second discovery pass over band voxels left uncovered
        by Pass 1 (e.g. diagonal corners outside a 192x192 plane span, strongly curved >60 deg folds,
        or small corner wraps), trims residual vertices within `residual_trim_vx` of already-decoded
        surfaces to keep inter-sheet overlap near zero, and appends patches adding >= `residual_min_new_verts`.
        """
        ct_b = ct_single[None] if ct_single.ndim == 3 else ct_single
        enc = self.encode_cube(ct_b)
        band_3d = enc["band_p"][0, 0]
        norm_3d = enc["normal_zyx"][0]
        emb_3d = enc["embedding"][0]
        phase_3d = enc["phase"][0, 0]
        d, h, w = band_3d.shape
        device = ct_b.device

        windings = discover_windings_in_cube(
            band_3d,
            norm_3d,
            emb_3d,
            phase_3d,
            band_thresh=band_thresh,
            border=border,
            min_vox=min_vox,
            max_windings=max_windings,
            max_candidates=max_candidates,
        )
        if not windings:
            return {"enc": enc, "windings": [], "pred": None}
        for w_item in windings:
            w_item["is_residual"] = False
        pred = self._decode_winding_list(enc, windings, device)

        if residual_pass and max_residual > 0:
            val_p1 = pred["valid_33"].float().sigmoid() > 0.5
            cov_seed = rasterize_surfaces_occupancy(
                pred["pts_33"], val_p1, (d, h, w), upsample_factor=4, dilate_radius=residual_dilate_vx
            )
            res_windings = discover_windings_in_cube(
                band_3d,
                norm_3d,
                emb_3d,
                phase_3d,
                band_thresh=band_thresh,
                border=border,
                min_vox=residual_min_vox,
                max_windings=max_residual,
                max_candidates=max_candidates,
                exclude_mask=cov_seed,
            )
            if res_windings:
                pred_r = self._decode_winding_list(enc, res_windings, device)
                cov_trim = rasterize_surfaces_occupancy(
                    pred["pts_33"], val_p1, (d, h, w), upsample_factor=4, dilate_radius=residual_trim_vx
                )
                pts_r = pred_r["pts_33"].float()
                val_r_logits = pred_r["valid_33"].clone()
                val_r_bool = val_r_logits.float().sigmoid() > 0.5

                keep_idx: list[int] = []
                # Process larger residual patches first
                order = sorted(range(len(res_windings)), key=lambda i: int(val_r_bool[i].sum().item()), reverse=True)
                for ri in order:
                    vr = val_r_bool[ri]
                    if int(vr.sum().item()) < residual_min_new_verts:
                        continue
                    pr = pts_r[ri]
                    iz = pr[..., 0].round().long()
                    iy = pr[..., 1].round().long()
                    ix = pr[..., 2].round().long()
                    in_b = (iz >= 0) & (iz < d) & (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
                    hit = torch.zeros_like(vr)
                    if bool(in_b.any()):
                        hit[in_b] = cov_trim[iz[in_b], iy[in_b], ix[in_b]]
                    new_mask = vr & (~hit)
                    if int(new_mask.sum().item()) < residual_min_new_verts:
                        continue
                    # Trim overlapping vertices cleanly so residual meshes never double-layer Pass 1
                    val_r_logits[ri] = torch.where(hit, torch.full_like(val_r_logits[ri], -10.0), val_r_logits[ri])
                    cov_trim = cov_trim | rasterize_surfaces_occupancy(
                        pts_r[ri : ri + 1], new_mask[None], (d, h, w), upsample_factor=4, dilate_radius=residual_trim_vx
                    )
                    keep_idx.append(ri)

                if keep_idx:
                    pred_r["valid_33"] = val_r_logits
                    if "valid_refine_steps" in pred_r and pred_r["valid_refine_steps"]:
                        pred_r["valid_refine_steps"][-1] = val_r_logits
                    sel_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
                    for ri in keep_idx:
                        res_windings[ri]["is_residual"] = True
                        windings.append(res_windings[ri])
                    merged: dict[str, object] = {}
                    for k, v in pred.items():
                        if isinstance(v, list):
                            merged[k] = [torch.cat((a, b[sel_t]), dim=0) for a, b in zip(v, pred_r[k])]
                        elif torch.is_tensor(v):
                            merged[k] = torch.cat((v, pred_r[k][sel_t]), dim=0)
                        else:
                            merged[k] = v
                    pred = merged

        return {"enc": enc, "windings": windings, "pred": pred}

    @torch.no_grad()
    def infer_volume_tiled(
        self,
        ct_vol: torch.Tensor,
        *,
        tile_side: int | None = None,
        stride: int | None = None,
        cube_border_vx: float = 8.0,
        min_valid_verts: int = 24,
        residual_pass: bool = True,
        **infer_kwargs,
    ) -> dict[str, object]:
        """Run overlapping-cube tiled inference across a (D, H, W) CT subvolume.

        Eliminates single-cube boundary dropoff and diagonal truncation by tiling with overlap
        (default 50% stride) and trimming vertices within `cube_border_vx` of interior tile faces.
        Returns global-coordinate surface patches plus tile metadata.
        """
        if ct_vol.ndim != 3:
            raise ValueError(f"Expected 3D (D, H, W) CT volume, got shape {tuple(ct_vol.shape)}")
        d_tot, h_tot, w_tot = (int(v) for v in ct_vol.shape)
        ts = int(tile_side if tile_side is not None else (192 if self.fine_grid > 33 else 128))
        st = int(stride if stride is not None else ts // 2)
        if min(d_tot, h_tot, w_tot) < ts:
            raise ValueError(f"Volume shape {(d_tot, h_tot, w_tot)} smaller than tile_side={ts}")

        def _tile_starts(length: int) -> list[int]:
            if length <= ts:
                return [0]
            starts = list(range(0, length - ts + 1, st))
            if starts[-1] != length - ts:
                starts.append(length - ts)
            return starts

        zs = _tile_starts(d_tot)
        ys = _tile_starts(h_tot)
        xs = _tile_starts(w_tot)

        device = next(self.parameters()).device
        patches: list[dict[str, object]] = []
        n_tiles = 0
        for z0 in zs:
            for y0 in ys:
                for x0 in xs:
                    n_tiles += 1
                    tile = ct_vol[z0 : z0 + ts, y0 : y0 + ts, x0 : x0 + ts].to(device=device, non_blocking=True)
                    inf = self.infer_cube_all_windings(tile, residual_pass=residual_pass, **infer_kwargs)
                    pred = inf["pred"]
                    if pred is None:
                        continue
                    pts = pred["pts_33"].float()
                    val = pred["valid_33"].float().sigmoid() > 0.5
                    # Trim only faces that are interior to the full volume (keep outer volume faces)
                    z_lo = cube_border_vx if z0 > 0 else 0.0
                    z_hi = (ts - 1.0 - cube_border_vx) if (z0 + ts) < d_tot else (ts - 1.0)
                    y_lo = cube_border_vx if y0 > 0 else 0.0
                    y_hi = (ts - 1.0 - cube_border_vx) if (y0 + ts) < h_tot else (ts - 1.0)
                    x_lo = cube_border_vx if x0 > 0 else 0.0
                    x_hi = (ts - 1.0 - cube_border_vx) if (x0 + ts) < w_tot else (ts - 1.0)
                    in_keep = (
                        (pts[..., 0] >= z_lo) & (pts[..., 0] <= z_hi)
                        & (pts[..., 1] >= y_lo) & (pts[..., 1] <= y_hi)
                        & (pts[..., 2] >= x_lo) & (pts[..., 2] <= x_hi)
                    )
                    val_kept = val & in_keep
                    offset = torch.tensor([z0, y0, x0], dtype=torch.float32, device=device)
                    for wi, w_meta in enumerate(inf["windings"]):
                        if int(val_kept[wi].sum().item()) < min_valid_verts:
                            continue
                        patches.append({
                            "pts_zyx": (pts[wi] + offset[None, None, :]).cpu(),
                            "valid": val_kept[wi].cpu(),
                            "phi_m": float(pred["phi_m"][wi].item()),
                            "emb_m": pred["emb_m"][wi].detach().float().cpu(),
                            "tile_origin_zyx": (z0, y0, x0),
                            "is_residual": bool(w_meta.get("is_residual", False)),
                        })
        return {"patches": patches, "n_tiles": n_tiles, "tile_side": ts, "stride": st}
