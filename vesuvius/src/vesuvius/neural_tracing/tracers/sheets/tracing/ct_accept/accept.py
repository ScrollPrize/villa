"""Learned local acceptance model over trace geometry and CT-section diagnostics."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, softmax
from torch import nn

from .consensus import Consensus, _connected, _unit
from .refit import _anchored, lattice


class _TrustBlock(nn.Module):
    def __init__(self, width: int, dilation: int | tuple[int, int]):
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, width, 1, bias=False),
        )

    def forward(self, x):
        return x + self.layers(x)


class Trust(nn.Module):
    """Predict close-vertex, distant-vertex, face logits and auxiliary offset on a 13 x 37 lattice."""

    def __init__(self, width: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(77),
            nn.Conv2d(77, width, 1, bias=False),
            *(_TrustBlock(width, d) for d in (1, (1, 2), 2, (1, 4), 1)),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, 4, 1),
        )

    def forward(self, signals):
        return self.net(signals.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(a * b, axis=-1)


def _geometry(p: np.ndarray, local: np.ndarray, confidence: np.ndarray) -> list[np.ndarray]:
    forward, across = np.gradient(p, axis=(0, 1))
    normal = _unit(np.cross(forward, across))
    u, v = _unit(forward), _unit(across)
    t = np.arange(37) * 60.0 / 36.0
    i = np.minimum(t.astype(int), 59)
    f = t - i
    q = local[:, i] + f[None, :, None] * (local[:, i + 1] - local[:, i])
    conf = confidence[:, i] + f * (confidence[:, i + 1] - confidence[:, i])
    delta = q - p
    values = [
        np.linalg.norm(forward, axis=-1) / 10.0 - 2.0,
        np.linalg.norm(across, axis=-1) / 5.0 - 2.0,
        _dot(u, v) * 3,
        _dot(normal, normal[:1]),
        _dot(u, u[:1]),
        _dot(v, v[:1]),
        _dot(delta, u) / 12.0,
        _dot(delta, v) / 12.0,
        _dot(delta, normal) / 6.0,
        np.linalg.norm(delta, axis=-1) / 16.0,
        (1.0 - conf) * 20.0,
    ]
    for dim in (0, 1):
        change = np.gradient(normal, axis=dim)
        values.extend([_dot(change, u) * 6.0, _dot(change, v) * 6.0, np.linalg.norm(change, axis=-1) * 6.0])
    return values


def features(
    proposal: Consensus,
    confidence: np.ndarray,
    local: np.ndarray,
    local_conf: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
) -> np.ndarray:
    """Build translation-invariant 77-channel (13, 37, 77) signals from traces and CT logits."""
    p = proposal.xyz
    n = len(p)
    signals = np.zeros((13, 37, 77), np.float32)
    if n == 1:
        return signals
    present, basis = lattice(p)
    if (
        first.shape != second.shape
        or first.shape != (len(basis), 25)
        or np.shape(local_conf) != local.shape[:2]
        or len(local) < n
    ):
        raise ValueError("Unmatched CT scores or trace dimensions")
    a, b = first.astype(float), second.astype(float)
    t = np.arange(-12.0, 13.0)
    logits = (a + b) * 0.5
    prob = softmax(logits - 0.5 * (t / 3.0) ** 2, axis=1)
    wide = softmax(logits, axis=1)
    values = _geometry(p, local[:n], local_conf[:n])
    values.extend(
        [
            confidence[:n] * 2.0 - 1.0,
            np.minimum(proposal.distance, 8.0) / 4.0,
            proposal.cosine,
            present,
            proposal.keep,
        ]
    )
    x = signals[:n]
    x[..., :22] = np.stack(values, axis=-1)
    x[present, 22:27] = np.stack(
        [prob @ t / 3.0, prob @ (t * t) / 12.0, wide @ t / 6.0, wide @ (t * t) / 48.0, prob.max(1)],
        axis=1,
    )
    x[present, 27:52] = (logits - logits.max(1, keepdims=True)) / 5.0
    x[present, 52:] = np.abs(a - b)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    return np.clip(signals, -4.0, 4.0)


def support(output: np.ndarray) -> np.ndarray:
    """Combine close-vertex and distant-vertex logits into a ranking score."""
    if output.shape != (13, 37, 4) or not np.isfinite(output).all():
        raise ValueError("Expected finite trust logits on a 13 by 37 lattice")
    return 0.7 * output[..., 0] - 0.3 * (output[..., 1] + 1.7)


def choose(xyz: np.ndarray, frame: np.ndarray, output: np.ndarray, *, threshold: float = 0.92) -> np.ndarray:
    """Select anchored faces of a CT-refined surface without moving coordinates."""
    if (
        xyz.shape != (*frame.shape, 3)
        or not 1 <= len(xyz) <= 13
        or frame.shape != (len(xyz), 37)
        or frame.dtype != np.bool_
    ):
        raise ValueError("Mismatched proposal and frame")
    keep = expit(support(output)[: len(xyz)]) >= threshold
    if len(xyz) == 1:
        return np.ones_like(frame)
    valid = _connected(xyz, frame & keep)
    return _anchored(valid)
