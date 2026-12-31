"""Large Mask3D / Mask2Former Multi-Sheet 3D Surface Decoder (~72M params) for 384³ FOV.

Architecture:
  1. Multi-Scale 3D Pixel Decoder (96³ -> 48³ -> 24³ -> 12³ -> 24³ -> 48³ -> 96³):
       - High-res stem @ 96³ (4 vx spacing) encodes `preds_96` (13 ch: cos/sin phase, coh,
         grad_phi, band, Q[5], ct_norm) -> 96 ch.
       - Fuses frozen internal `p8 + slim_v2 + dec96` features `y24_48 (256 ch) + y96_48 (128 ch)`
         at 48³ (8 vx spacing) -> 256 ch.
       - 4× Global 3D Transformer Self-Attention blocks at 12³ (1,728 tokens, dim=512, 8 heads)
         giving full 384³ global scroll context so every sheet sees every bend & wrap simultaneously.
       - Symmetric 3D FPN/U-Net up to `F_24 (384 ch)`, `F_48 (256 ch)`, and `F_96 (128 ch)`.
  2. Phase-Guided Hybrid Mask3D Query Decoder (`K = 64` sheet queries, `dim = 384`, `9` layers):
       - 48 phase-seeded queries via 3D Farthest-Point Sampling on high-band voxels at 24³
         + 16 learnable global queries.
       - 9 Mask2Former layers cycling across scales (12³ -> 24³ -> 48³ × 3 cycles) with
         FlashAttention masked cross-attention, query-to-query self-attention (repelling
         duplicate claims), and SwiGLU FFN.
  3. Dual High-Res Sheet Heads at every decoder layer (`l = 0..9`):
       - `cls_logit` [B, K]               : real papyrus sheet existence logit
       - `mask_embed` [B, K, 128]         : dot with `F_96` -> binary sheet occupancy logit
       - `sdf_embed`  [B, K, 128]         : dot with `F_96` -> tanh -> sub-voxel SDF in [-1, 1] (±8 vx)

Point-sampled evaluation during training (`sample_mask_and_sdf`) keeps 9-layer deep supervision
super fast and memory-efficient on a single 32 GB RTX 5090; full dense `96³` decoding runs in one
pass at inference time (`predict_dense`).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _gn(ch: int, groups: int = 16) -> nn.GroupNorm:
    g = min(groups, ch)
    while ch % g != 0:
        g //= 2
    return nn.GroupNorm(g, ch)


class ResBlock3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = _gn(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = _gn(out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)), inplace=True)
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x), inplace=True)


def build_3d_sincos_pe(d: int, h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return `[1, D*H*W, dim]` 3D sinusoidal positional encoding (works for any dim >= 6)."""
    half = max(1, dim // 6)
    omega = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half - 1)))

    gz = torch.linspace(-1.0, 1.0, d, device=device, dtype=torch.float32) * math.pi
    gy = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32) * math.pi
    gx = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32) * math.pi
    zz, yy, xx = torch.meshgrid(gz, gy, gx, indexing="ij")

    def _enc(coord: torch.Tensor) -> torch.Tensor:
        ang = coord.reshape(-1, 1) * omega[None, :]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    pe = torch.cat([_enc(zz), _enc(yy), _enc(xx)], dim=-1)
    if pe.shape[-1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[-1]))
    return pe.unsqueeze(0).to(dtype=dtype)


def encode_coords_3d_pe(coords_norm: torch.Tensor, dim: int) -> torch.Tensor:
    """Encode arbitrary `coords_norm` in `[-1, 1]` of shape `[B, K, 3]` -> `[B, K, dim]`."""
    half = max(1, dim // 6)
    omega = torch.exp(
        torch.arange(half, device=coords_norm.device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half - 1))
    )
    parts = []
    for a in range(3):
        ang = (coords_norm[..., a : a + 1].float() * math.pi) * omega[None, None, :]
        parts.append(torch.sin(ang))
        parts.append(torch.cos(ang))
    pe = torch.cat(parts, dim=-1)
    if pe.shape[-1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[-1]))
    return pe.to(dtype=coords_norm.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, mult: float = 2.667):
        super().__init__()
        hidden = int(round(dim * mult / 64.0) * 64)
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class GlobalSelfAttnBlock(nn.Module):
    """Pre-norm FlashAttention self-attention block for the 12³ (1,728-token) global bottleneck."""

    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim)

    def forward(self, x: torch.Tensor, pe: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.norm1(x) + pe
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, c)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class Mask3DDecoderLayer(nn.Module):
    """One Mask2Former / Mask3D query decoder layer: Masked Cross-Attn -> Query Self-Attn -> SwiGLU FFN."""

    def __init__(self, d_model: int = 384, num_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Cross-attention (queries attend to 3D voxel memory)
        self.norm_q_ca = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.ca_q = nn.Linear(d_model, d_model, bias=False)
        self.ca_kv = nn.Linear(d_model, d_model * 2, bias=False)
        self.ca_out = nn.Linear(d_model, d_model, bias=False)

        # Self-attention across queries (sheet-to-sheet repulsion / non-duplication)
        self.norm_sa = nn.LayerNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.sa_out = nn.Linear(d_model, d_model, bias=False)

        # FFN
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model)

    def forward(
        self,
        q: torch.Tensor,            # [B, K, C]
        q_pos: torch.Tensor,        # [B, K, C]
        mem: torch.Tensor,          # [B, M, C]
        mem_pos: torch.Tensor,      # [B, M, C]
        attn_mask: torch.Tensor | None = None,  # [B, K, M] bool (True = ALLOWED to attend!)
    ) -> torch.Tensor:
        b, k, c = q.shape
        m = mem.shape[1]

        # 1) Masked Cross-Attention
        qn = self.norm_q_ca(q) + q_pos
        kvn = self.norm_kv(mem)
        q_proj = self.ca_q(qn).reshape(b, k, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.ca_kv(kvn).reshape(b, m, 2, self.num_heads, self.head_dim)
        k_proj, v_proj = kv.unbind(dim=2)
        # Add positional encoding to keys (standard Mask2Former)
        k_proj = (k_proj + mem_pos.expand(b, m, c).reshape(b, m, self.num_heads, self.head_dim)).transpose(1, 2)
        v_proj = v_proj.transpose(1, 2)

        sdpa_mask = None
        if attn_mask is not None:
            # Guard: if any query has zero allowed tokens, allow all tokens for that query (no NaN softmax!)
            empty_q = ~attn_mask.any(dim=-1, keepdim=True)
            safe_mask = attn_mask | empty_q
            sdpa_mask = safe_mask[:, None, :, :]  # [B, 1, K, M] broadcast across heads

        ca = F.scaled_dot_product_attention(q_proj, k_proj, v_proj, attn_mask=sdpa_mask)
        q = q + self.ca_out(ca.transpose(1, 2).reshape(b, k, c))

        # 2) Query Self-Attention
        qs = self.norm_sa(q) + q_pos
        qkv = self.sa_qkv(qs).reshape(b, k, 3, self.num_heads, self.head_dim)
        sq, sk, sv = qkv.unbind(dim=2)
        sa = F.scaled_dot_product_attention(sq.transpose(1, 2), sk.transpose(1, 2), sv.transpose(1, 2))
        q = q + self.sa_out(sa.transpose(1, 2).reshape(b, k, c))

        # 3) FFN
        q = q + self.ffn(self.norm_ffn(q))
        return q


@torch.no_grad()
def farthest_point_sample_band_24(band_24: torch.Tensor, n_pts: int) -> torch.Tensor:
    """Fast GPU FPS on high-band voxels at 24³ (`13,824` candidates) -> returns `[B, n_pts]` flat indices."""
    b, d, h, w = band_24.shape
    device = band_24.device
    zz, yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, d, device=device),
        torch.linspace(-1.0, 1.0, h, device=device),
        torch.linspace(-1.0, 1.0, w, device=device),
        indexing="ij",
    )
    all_coords = torch.stack([zz, yy, xx], dim=-1).reshape(-1, 3)  # [N, 3]
    out_idx = torch.empty((b, n_pts), device=device, dtype=torch.long)

    for bi in range(b):
        bf = band_24[bi].reshape(-1)
        cand = torch.nonzero(bf > 0.30, as_tuple=False).squeeze(-1)
        if cand.numel() < n_pts:
            # Fallback to top-k band voxels
            _, cand = torch.topk(bf, k=min(bf.numel(), max(n_pts * 4, 256)))
        elif cand.numel() > 2048:
            # Subsample top 2048 highest-band voxels so FPS is < 0.3 ms!
            vals = bf[cand]
            _, top_i = torch.topk(vals, k=2048)
            cand = cand[top_i]

        pts = all_coords[cand]  # [C, 3]
        # Start at highest-band candidate
        sel = torch.empty(n_pts, device=device, dtype=torch.long)
        cur = int(torch.argmax(bf[cand]).item())
        min_d2 = torch.full((pts.shape[0],), 1e9, device=device, dtype=torch.float32)
        for j in range(n_pts):
            sel[j] = cand[cur]
            d2 = ((pts - pts[cur : cur + 1]) ** 2).sum(dim=-1)
            min_d2 = torch.minimum(min_d2, d2)
            cur = int(torch.argmax(min_d2).item())
        out_idx[bi] = sel
    return out_idx


class AtlasMask3DSurfaceDecoder(nn.Module):
    """Large Mask3D / Mask2Former 3D Multi-Sheet Surface Decoder (~72M params)."""

    def __init__(
        self,
        in_preds_ch: int = 13,
        y24_ch: int = 256,
        y96_ch: int = 128,
        d_model: int = 384,
        mask_dim: int = 128,
        num_queries: int = 64,
        num_phase_queries: int = 48,
        num_dec_layers: int = 9,
        num_bottleneck_layers: int = 4,
        num_heads: int = 8,
        topk_48: int = 6144,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        assert num_phase_queries <= num_queries
        self.d_model = d_model
        self.mask_dim = mask_dim
        self.num_queries = num_queries
        self.num_phase_queries = num_phase_queries
        self.num_learn_queries = num_queries - num_phase_queries
        self.num_dec_layers = num_dec_layers
        self.topk_48 = topk_48
        self.grad_checkpointing = grad_checkpointing

        # --- Stage 1: Multi-Scale 3D Pixel Decoder (96³ -> 48³ -> 24³ -> 12³ -> 24³ -> 48³ -> 96³) ---
        self.stem_96 = nn.Sequential(
            nn.Conv3d(in_preds_ch, 96, kernel_size=3, padding=1, bias=False),
            _gn(96),
            nn.SiLU(inplace=True),
            ResBlock3d(96, 96),
            ResBlock3d(96, 96),
        )
        self.down_96_48 = nn.Conv3d(96, 192, kernel_size=3, stride=2, padding=1, bias=False)
        self.feat_proj_48 = nn.Sequential(
            nn.Conv3d(y24_ch + y96_ch, 192, kernel_size=1, bias=False),
            _gn(192),
            nn.SiLU(inplace=True),
        )
        self.enc_48 = nn.Sequential(
            ResBlock3d(384, 256),
            ResBlock3d(256, 256),
        )
        self.down_48_24 = nn.Conv3d(256, 384, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc_24 = nn.Sequential(
            ResBlock3d(384, 384),
            ResBlock3d(384, 384),
        )
        self.down_24_12 = nn.Conv3d(384, 512, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc_12 = nn.Sequential(
            ResBlock3d(512, 512),
            ResBlock3d(512, 512),
        )
        # Global 3D Self-Attention at 12³ (1,728 tokens -> full 384³ scroll context!)
        self.bottleneck_attn = nn.ModuleList([
            GlobalSelfAttnBlock(512, num_heads=8) for _ in range(num_bottleneck_layers)
        ])
        self.bottleneck_norm = nn.LayerNorm(512)

        # FPN / U-Net Decoder
        self.dec_24 = nn.Sequential(
            ResBlock3d(512 + 384, 384),
            ResBlock3d(384, 384),
        )
        self.dec_48 = nn.Sequential(
            ResBlock3d(384 + 256, 256),
            ResBlock3d(256, 256),
        )
        self.dec_96 = nn.Sequential(
            ResBlock3d(256 + 96, mask_dim),
            ResBlock3d(mask_dim, mask_dim),
        )
        # Separate final linear projections for binary mask feature vs sub-voxel SDF feature
        self.mask_feat_proj = nn.Conv3d(mask_dim, mask_dim, kernel_size=1)
        self.sdf_feat_proj = nn.Conv3d(mask_dim, mask_dim, kernel_size=1)

        # Project multi-scale FPN features into transformer d_model
        self.mem_proj_12 = nn.Conv3d(512, d_model, kernel_size=1)
        self.mem_proj_24 = nn.Conv3d(384, d_model, kernel_size=1)
        self.mem_proj_48 = nn.Conv3d(256, d_model, kernel_size=1)
        self.scale_embed = nn.Embedding(3, d_model)  # 0: 12³, 1: 24³, 2: 48³

        # --- Stage 2: Hybrid Phase-Seeded + Learnable Mask3D Query Decoder ---
        self.phase_query_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        self.learn_query_feat = nn.Embedding(self.num_learn_queries, d_model)
        self.learn_query_pos = nn.Embedding(self.num_learn_queries, d_model)

        self.dec_layers = nn.ModuleList([
            Mask3DDecoderLayer(d_model=d_model, num_heads=num_heads)
            for _ in range(num_dec_layers)
        ])
        self.query_norm = nn.LayerNorm(d_model)

        # --- Stage 3: Dual Per-Sheet Prediction Heads (cls + mask_embed + sdf_embed) ---
        self.cls_head = nn.Linear(d_model, 1)
        self.mask_embed_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(inplace=True),
            nn.Linear(d_model, mask_dim),
        )
        self.sdf_embed_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(inplace=True),
            nn.Linear(d_model, mask_dim),
        )
        # Lightweight low-res mask projection for fast masked cross-attention at 12³/24³/48³
        self.attn_mask_proj_12 = nn.Linear(mask_dim, d_model, bias=False)
        self.attn_mask_proj_24 = nn.Linear(mask_dim, d_model, bias=False)
        self.attn_mask_proj_48 = nn.Linear(mask_dim, d_model, bias=False)

        # Initialize cls bias mildly negative (-1.5) for stable early Hungarian matching
        nn.init.constant_(self.cls_head.bias, -1.5)

    def _run_block(self, fn, *args):
        if self.grad_checkpointing and self.training:
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _head_predict(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qn = self.query_norm(q)
        cls_logit = self.cls_head(qn).squeeze(-1)  # [B, K]
        mask_emb = self.mask_embed_mlp(qn)         # [B, K, mask_dim]
        sdf_emb = self.sdf_embed_mlp(qn)           # [B, K, mask_dim]
        return cls_logit, mask_emb, sdf_emb

    def forward(
        self,
        preds_96: torch.Tensor,  # [B, 13, 96, 96, 96]
        y24_48: torch.Tensor,    # [B, 256, 48, 48, 48]
        y96_48: torch.Tensor,    # [B, 128, 48, 48, 48]
    ) -> dict[str, torch.Tensor | list[dict[str, torch.Tensor]]]:
        b = preds_96.shape[0]
        device = preds_96.device
        dtype = preds_96.dtype

        # --- Stage 1: Pixel Decoder ---
        s96 = self._run_block(self.stem_96, preds_96)
        x48_in = torch.cat([self.down_96_48(s96), self.feat_proj_48(torch.cat([y24_48, y96_48], dim=1))], dim=1)
        e48 = self._run_block(self.enc_48, x48_in)
        e24 = self._run_block(self.enc_24, self.down_48_24(e48))
        e12 = self._run_block(self.enc_12, self.down_24_12(e24))

        # Global 3D Self-Attention @ 12³ (1,728 tokens)
        pe_12_512 = build_3d_sincos_pe(12, 12, 12, 512, device, dtype)
        t12 = e12.flatten(2).transpose(1, 2)  # [B, 1728, 512]
        for blk in self.bottleneck_attn:
            t12 = self._run_block(blk, t12, pe_12_512)
        t12 = self.bottleneck_norm(t12)
        f12 = t12.transpose(1, 2).reshape(b, 512, 12, 12, 12)

        f24 = self._run_block(
            self.dec_24,
            torch.cat([F.interpolate(f12, size=(24, 24, 24), mode="trilinear", align_corners=False), e24], dim=1),
        )
        f48 = self._run_block(
            self.dec_48,
            torch.cat([F.interpolate(f24, size=(48, 48, 48), mode="trilinear", align_corners=False), e48], dim=1),
        )
        f96 = self._run_block(
            self.dec_96,
            torch.cat([F.interpolate(f48, size=(96, 96, 96), mode="trilinear", align_corners=False), s96], dim=1),
        )

        mask_feat_96 = self.mask_feat_proj(f96)  # [B, mask_dim, 96, 96, 96]
        sdf_feat_96 = self.sdf_feat_proj(f96)    # [B, mask_dim, 96, 96, 96]

        # Prepare multi-scale transformer memories:
        #   scale 0: 12³ (1,728 tokens)
        #   scale 1: 24³ (13,824 tokens)
        #   scale 2: 48³ top-K foreground tokens (`topk_48` highest-band voxels -> crisp 8 vx detail, zero OOM!)
        m12 = self.mem_proj_12(f12).flatten(2).transpose(1, 2)  # [B, 1728, d_model]
        pe12 = build_3d_sincos_pe(12, 12, 12, self.d_model, device, dtype) + self.scale_embed.weight[0].to(dtype)

        m24 = self.mem_proj_24(f24).flatten(2).transpose(1, 2)  # [B, 13824, d_model]
        pe24 = build_3d_sincos_pe(24, 24, 24, self.d_model, device, dtype) + self.scale_embed.weight[1].to(dtype)

        m48_full = self.mem_proj_48(f48).flatten(2).transpose(1, 2)  # [B, 110592, d_model]
        band_48 = F.avg_pool3d(preds_96[:, 6:7].float(), kernel_size=2, stride=2).flatten(1)  # [B, 110592]
        _, idx48 = torch.topk(band_48, k=min(self.topk_48, band_48.shape[1]), dim=1)  # [B, topk]
        m48 = torch.gather(m48_full, 1, idx48.unsqueeze(-1).expand(-1, -1, self.d_model))
        # Compute exact 3D sinusoidal PE for the selected top-K 48³ voxels
        z48 = torch.div(idx48, 48 * 48, rounding_mode="floor")
        rem48 = idx48 - z48 * (48 * 48)
        y48 = torch.div(rem48, 48, rounding_mode="floor")
        x48 = rem48 - y48 * 48
        coords48 = torch.stack([z48, y48, x48], dim=-1).float() * (2.0 / 47.0) - 1.0
        pe48 = encode_coords_3d_pe(coords48, self.d_model).to(dtype) + self.scale_embed.weight[2].to(dtype)

        # --- Stage 2: Hybrid Phase-Seeded + Learnable Query Initialization ---
        band_24 = F.avg_pool3d(preds_96[:, 6:7].float(), kernel_size=4, stride=4)[:, 0]  # [B, 24, 24, 24]
        fps_idx = farthest_point_sample_band_24(band_24, self.num_phase_queries)  # [B, 48]
        q_phase_raw = torch.gather(m24, 1, fps_idx.unsqueeze(-1).expand(-1, -1, self.d_model))
        q_phase = self.phase_query_proj(q_phase_raw)
        pz = torch.div(fps_idx, 24 * 24, rounding_mode="floor")
        prem = fps_idx - pz * (24 * 24)
        py = torch.div(prem, 24, rounding_mode="floor")
        px = prem - py * 24
        p_coords = torch.stack([pz, py, px], dim=-1).float() * (2.0 / 23.0) - 1.0
        q_phase_pos = encode_coords_3d_pe(p_coords, self.d_model).to(dtype)

        q_learn = self.learn_query_feat.weight.unsqueeze(0).expand(b, -1, -1).to(dtype)
        q_learn_pos = self.learn_query_pos.weight.unsqueeze(0).expand(b, -1, -1).to(dtype)

        q = torch.cat([q_phase, q_learn], dim=1)         # [B, K, d_model]
        q_pos = torch.cat([q_phase_pos, q_learn_pos], dim=1)

        # Initial prediction (layer 0 auxiliary supervision)
        cls0, me0, se0 = self._head_predict(q)
        layer_preds: list[dict[str, torch.Tensor]] = [
            {"cls": cls0, "mask_emb": me0, "sdf_emb": se0}
        ]

        # Cycle scales: 12³ -> 24³ -> 48³ repeated 3× (9 decoder layers!)
        mems = (m12, m24, m48)
        pes = (pe12, pe24, pe48)
        mask_projs = (self.attn_mask_proj_12, self.attn_mask_proj_24, self.attn_mask_proj_48)

        cur_me = me0
        for li, layer in enumerate(self.dec_layers):
            sc = li % 3
            mem_s = mems[sc]
            pe_s = pes[sc]
            # Masked cross-attention after first full cycle (layers >= 3) for crisp sheet focus!
            attn_mask = None
            if li >= 3:
                with torch.no_grad():
                    q_m = mask_projs[sc](cur_me)  # [B, K, d_model]
                    logits_s = torch.einsum("bkc,bmc->bkm", q_m.float(), mem_s.float()) / math.sqrt(self.d_model)
                    attn_mask = logits_s > 0.0

            q = self._run_block(layer, q, q_pos, mem_s, pe_s, attn_mask)
            cls_l, me_l, se_l = self._head_predict(q)
            cur_me = me_l
            layer_preds.append({"cls": cls_l, "mask_emb": me_l, "sdf_emb": se_l})

        return {
            "mask_feat_96": mask_feat_96,  # [B, mask_dim, 96, 96, 96]
            "sdf_feat_96": sdf_feat_96,    # [B, mask_dim, 96, 96, 96]
            "layers": layer_preds,         # list of 10 dicts (layer 0 .. layer 9)
        }

    @torch.inference_mode()
    def decode_dense_96(
        self,
        out: dict,
        *,
        cls_thresh: float = 0.45,
        chunk_queries: int = 16,
    ) -> list[dict[str, torch.Tensor]]:
        """Decode all predicted sheets on the full `96³` grid for each cube in the batch."""
        last = out["layers"][-1]
        cls_probs = last["cls"].float().sigmoid()  # [B, K]
        me = last["mask_emb"].float()              # [B, K, C]
        se = last["sdf_emb"].float()               # [B, K, C]
        mf = out["mask_feat_96"].float()           # [B, C, 96, 96, 96]
        sf = out["sdf_feat_96"].float()            # [B, C, 96, 96, 96]

        results = []
        for bi in range(cls_probs.shape[0]):
            keep = torch.nonzero(cls_probs[bi] >= cls_thresh, as_tuple=False).squeeze(-1)
            if keep.numel() == 0:
                keep = torch.topk(cls_probs[bi], k=min(8, cls_probs.shape[1])).indices
            # Sort by descending confidence
            order = torch.argsort(cls_probs[bi, keep], descending=True)
            keep = keep[order]
            k_sel = keep.numel()
            masks_out = torch.empty((k_sel, 96, 96, 96), device=mf.device, dtype=torch.float16)
            sdfs_out = torch.empty((k_sel, 96, 96, 96), device=mf.device, dtype=torch.float16)
            mf_flat = mf[bi].reshape(self.mask_dim, -1)  # [C, 96^3]
            sf_flat = sf[bi].reshape(self.mask_dim, -1)
            for q0 in range(0, k_sel, chunk_queries):
                q1 = min(k_sel, q0 + chunk_queries)
                ki = keep[q0:q1]
                ml = (me[bi, ki] @ mf_flat).reshape(-1, 96, 96, 96)
                sd = torch.tanh(se[bi, ki] @ sf_flat).reshape(-1, 96, 96, 96)
                masks_out[q0:q1] = ml.half()
                sdfs_out[q0:q1] = sd.half()
            results.append({
                "cls_prob": cls_probs[bi, keep].cpu(),
                "query_idx": keep.cpu(),
                "mask_logits": masks_out.cpu(),
                "sdf_pred": sdfs_out.cpu(),  # in [-1, 1] -> multiply by 8.0 for vx!
            })
        return results
