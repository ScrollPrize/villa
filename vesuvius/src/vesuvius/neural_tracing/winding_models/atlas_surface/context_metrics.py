"""Paired EMA diagnostics for the Atlas 2× context encoder."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode


class ContextAttention(TorchFunctionMode):
    """Measure post-RoPE attention on an eager validation pass without saving attention matrices.

    In a second SDPA call every context value is one and all other values are zero.
    Each output component is then the total probability assigned to context keys.
    Keep all keys in the softmax, but average only over fine queries and heads.
    """

    def __init__(self, prefix: int, fine: int, coarse: int):
        super().__init__()
        self.prefix = prefix
        self.start = prefix + fine
        self.total = self.start + coarse
        self.layers = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.scaled_dot_product_attention and args[0].shape[-2] == self.total:
            q, k, v = args[:3]
            if k.shape[-2] != self.total or kwargs.get("dropout_p", 0.) or len(args) != 3:
                raise ValueError("Expected joint Atlas self-attention in eval mode")
            indicator = torch.zeros_like(v)
            indicator[:, :, self.start:] = 1
            mass = func(q, k, indicator, **kwargs)
            self.layers.append(mass[:, :, self.prefix:self.start, 0].float().mean((1, 2)))
        return func(*args, **kwargs)


@torch.no_grad()
def paired_forward(model, ct, context_ct, *, predict_context=False):
    """Use identical EMA weights, precision, crop order and batch size for both predictions."""
    if model.training or model.context_encoder is None:
        raise ValueError("Context diagnostics require an eval-mode context model")
    voxels = math.prod(ct.shape[-3:])
    with ContextAttention(model.backbone.num_prefix_tokens, voxels // 8**3, voxels // 16**3) as probe:
        out = model(ct, context_ct=context_ct, predict_context=predict_context)
    if len(probe.layers) != len(model.backbone.blocks):
        raise RuntimeError(f"Expected one joint attention call per block, observed {len(probe.layers)}")
    out["context_attention"] = torch.stack(probe.layers, dim=1)
    out["without_context"] = model(ct, ablate_context=True)
    return out


def paired_metrics(attention, full, ablated):
    """Positive gains favor context. Each metric uses the same valid cubes on both sides."""
    result = {"ctx_attention": float(attention.mean()), "ctx_probe_cubes": 1.}
    for i, mass in enumerate(attention.tolist(), 1):
        result[f"ctx_attention_b{i:02d}"] = mass
    for label, key in (("anchor", "cert_anchor_recall"), ("wrap", "wrap_count_exact_acc"),
                       ("error", "extract_err")):
        on, off = full[key], ablated[key]
        if math.isfinite(on) and math.isfinite(off):
            result[f"ctx_{label}_on"] = on
            result[f"ctx_{label}_off"] = off
            result[f"ctx_{label}_gain"] = off - on if label == "error" else on - off
            result[f"ctx_{label}_cubes"] = 1.
    return result


def summary_line(step, metrics):
    def gain(label, factor=1.):
        return metrics.get(f"ctx_{label}_gain", float("nan")) * factor

    return (f"[CONTEXT {step:06d}] n={int(metrics.get('ctx_probe_cubes', 0))} "
            f"attention={metrics.get('ctx_attention', float('nan')):.3%} "
            f"anchor_gain={gain('anchor', 100):+.3f}pp wrap_gain={gain('wrap', 100):+.3f}pp "
            f"error_reduction={gain('error'):+.4f}vx")
