"""Independent local 2D CT-section front tracer paired with the 7-point sheet tracer."""

from __future__ import annotations

import numpy as np
import torch
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax
from torch import nn
from torch.nn import functional as F


def _normalized(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return (x - x.mean((1, 2, 3), keepdim=True)) / x.std((1, 2, 3), keepdim=True, correction=0).clamp_min(6)


def _conv(cin: int, cout: int, k: int = 3, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride=stride, padding=(k // 2) * dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(),
    )


class _Block(nn.Module):
    def __init__(self, channels: int, d: int = 1):
        super().__init__()
        self.path = nn.Sequential(
            _conv(channels, channels, dilation=d),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.path[-1].weight, 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.path(x)


class Local(nn.Module):
    """Predict normal-depth distributions along 12 advance intervals from 3 parallel CT cuts."""

    def __init__(self):
        super().__init__()
        y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
        coords = torch.stack(((x - 8) / 32, (y - 32) / 32, torch.exp(-((x - 8) ** 2 + (y - 32) ** 2) / 12)))
        self.register_buffer("coords", coords)
        self.start = nn.Sequential(_conv(6, 24), _Block(24))
        self.a = nn.Sequential(_conv(24, 48, stride=2), _Block(48), _Block(48))
        self.b = nn.Sequential(_conv(48, 80, stride=2), _Block(80), _Block(80, 2))
        self.mid = nn.Sequential(_conv(80, 128, stride=2), _Block(128), _Block(128, 2), _Block(128))
        self.out16 = nn.Sequential(_conv(128 + 80, 64), _Block(64))
        self.out32 = nn.Sequential(_conv(64 + 48, 40), _Block(40))
        self.out64 = nn.Sequential(_conv(40 + 24, 24), _Block(24), nn.Conv2d(24, 1, 1))

    @staticmethod
    def up(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return torch.cat((F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), skip), 1)

    def forward(self, ct: torch.Tensor) -> torch.Tensor:
        x = _normalized(ct)
        if self.training:
            swap = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
            x = torch.where(swap, x.flip(1), x)
            x = x + 0.045 * torch.randn_like(x)
        a = self.start(torch.cat((x, self.coords.expand(len(x), -1, -1, -1)), 1))
        b = self.a(a)
        c = self.b(b)
        z = self.mid(c)
        z = self.out16(self.up(z, c))
        z = self.out32(self.up(z, b))
        z = self.out64(self.up(z, a))
        return z[:, 0, 4:61, 12:57:4].transpose(1, 2).float()


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-10)


def _smooth(a: np.ndarray, width: float) -> np.ndarray:
    return gaussian_filter1d(a, width, axis=0, mode="nearest") if width else a


def _envelope(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inclusive XYZ interpolation footprint of all CT cuts."""
    center = frames[..., 0, :] + 23.5 * frames[..., 1, :] - 0.5 * frames[..., 2, :]
    half = np.einsum("k,...ki->...i", [31.5, 31.5, 4.0], np.abs(frames[..., 1:, :]))
    return np.floor((center - half).min(-2)).astype(int), np.ceil((center + half).max(-2)).astype(int)


def _adjust(p: np.ndarray, offset: np.ndarray, sigma: float) -> np.ndarray:
    q = gaussian_filter1d(p, sigma, axis=-1, mode="constant")
    x = np.arange(p.shape[-1]) - offset[..., None]
    i = np.floor(x).astype(int)

    def at(k: np.ndarray) -> np.ndarray:
        return np.take_along_axis(q, k.clip(0, p.shape[-1] - 1), axis=-1) * ((k >= 0) & (k < p.shape[-1]))

    return at(i) * (i + 1 - x) + at(i + 1) * (x - i) + 0.002


def _decode(p: np.ndarray) -> np.ndarray:
    c = np.cumsum(p, axis=-1)
    window = c[..., 7:] - np.concatenate((np.zeros_like(c[..., :1]), c[..., :-8]), axis=-1)
    center = np.argmax(window, axis=-1, keepdims=True) - 24.5
    bins = np.arange(-28, 29)
    selected = p * (np.abs(bins - center) < 4)
    return (selected * bins).sum(-1) / selected.sum(-1)


def _start(seed: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    knots = np.arange(0.0, 361.0, 60.0)
    fine = np.arange(0.0, 361.0, 6.0)
    curve = CubicSpline(knots, seed, bc_type="natural")(fine)
    head = CubicSpline(knots, _unit(direction), bc_type="natural")(fine)
    return curve, _unit(head)


def _axes(row: np.ndarray, head: np.ndarray) -> np.ndarray:
    tangent = _unit(_smooth(np.gradient(row, axis=0), 1.25))
    n = _unit(np.cross(head, tangent))
    return np.stack((row, np.cross(tangent, n), n, tangent), axis=1)


@njit(cache=True)
def _sample(array: np.ndarray, offsets: np.ndarray, frames: np.ndarray) -> np.ndarray:
    a = np.empty((len(frames), 3, 64, 64), dtype=np.uint8)
    for k in range(len(frames)):
        p, u, n, v = frames[k]
        for layer in range(3):
            for i in range(64):
                for j in range(64):
                    x = p[0] + u[0] * (j - 8) + n[0] * (i - 32) + v[0] * (4 * layer - 4) - offsets[0]
                    y = p[1] + u[1] * (j - 8) + n[1] * (i - 32) + v[1] * (4 * layer - 4) - offsets[1]
                    z = p[2] + u[2] * (j - 8) + n[2] * (i - 32) + v[2] * (4 * layer - 4) - offsets[2]
                    x0, y0, z0 = int(x), int(y), int(z)
                    x1 = min(x0 + 1, array.shape[2] - 1)
                    y1 = min(y0 + 1, array.shape[1] - 1)
                    z1 = min(z0 + 1, array.shape[0] - 1)
                    dx, dy, dz = x - x0, y - y0, z - z0
                    a0 = ((1 - dx) * array[z0, y0, x0] + dx * array[z0, y0, x1]) * (1 - dy)
                    a0 += ((1 - dx) * array[z0, y1, x0] + dx * array[z0, y1, x1]) * dy
                    a1 = ((1 - dx) * array[z1, y0, x0] + dx * array[z1, y0, x1]) * (1 - dy)
                    a1 += ((1 - dx) * array[z1, y1, x0] + dx * array[z1, y1, x1]) * dy
                    a[k, layer, i, j] = int(0.5 + (1 - dz) * a0 + dz * a1)
    return a


def _image(frames: np.ndarray, volume) -> np.ndarray:
    if frames.ndim != 3 or frames.shape[1:] != (4, 3) or not np.isfinite(frames).all():
        raise ValueError("Invalid section frames")
    lo, hi = _envelope(frames)
    size = (hi - lo + 1)[::-1]
    if (lo < 0).any() or (hi[::-1] >= volume.shape).any():
        raise ValueError("Section outside the CT volume")
    block = np.asarray(volume.read_region(lo[::-1], size))
    if block.shape != tuple(size) or block.dtype != np.uint8:
        raise ValueError("Incomplete or invalid CT block")
    return _sample(block, lo, np.ascontiguousarray(frames))


def _offsets(frames: np.ndarray) -> np.ndarray:
    p, u, n, _ = frames.transpose(1, 0, 2)
    x = p[:, None] + u[:, None] * np.arange(4.0, 49.0, 4.0)[:, None]
    b = n[:-1] + n[1:]
    mass = (n[:-1] * b).sum(1)
    return ((x[:-1] - x[1:]) * (b / np.maximum(0.2, mass)[:, None])[:, None]).sum(-1)


def _infer(frames: np.ndarray, logits: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    p = softmax(logits.astype(float), axis=-1)
    if sigma:
        shift = _offsets(frames)
        result = p.copy()
        for step in (1, -1):
            message = 1.0
            stop = len(p) - 1
            for i in range(stop) if step == 1 else range(stop, 0, -1):
                src = p[i] * message
                src /= src.sum(-1, keepdims=True)
                message = _adjust(src, step * shift[min(i, i + step)], sigma)
                result[i + step] *= message
        p = result / result.sum(-1, keepdims=True)
    delta = _decode(p)
    span = np.abs(np.arange(-28, 29) - delta[..., None]) <= 4
    return delta, (p * span).sum(-1)


def _advance(frames: np.ndarray, path: np.ndarray, width: float, steering: float) -> tuple[np.ndarray, np.ndarray]:
    row, u, n, _ = frames.transpose(1, 0, 2)
    change = _smooth(path, width)
    step = _unit(20 * u + change[:, 4:5] * n)
    slope = ((change[:, 6:7] - change[:, 2:3]) / 16.0).clip(-1.0, 1.0)
    steer = _unit(u + slope * n)
    head = _unit(_smooth((1 - steering) * step + steering * steer, 1.5))
    new = row + 20 * step
    length = np.r_[0.0, np.linalg.norm(np.diff(new, axis=0), axis=1).cumsum()]
    t = np.linspace(0.0, length[-1], len(new))

    def even(values: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(t, length, a) for a in values.T], axis=1)

    return even(new), _unit(even(head))


def trace_local(
    volume,
    predict,
    seed: np.ndarray,
    direction: np.ndarray,
    *,
    sigma: float = 2.0,
    width: float = 1.0,
    steering: float = 0.5,
    steps: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out a 61-column local front from seven native XYZ seed points and directions."""
    seed = np.asarray(seed, float)
    direction = np.asarray(direction, float)
    if (
        seed.shape != (7, 3)
        or direction.shape != seed.shape
        or not np.isfinite([seed, direction]).all()
        or (seed < 0).any()
        or (np.linalg.norm(direction, axis=1) < 1.0e-8).any()
    ):
        raise ValueError("Expected seven XYZ seeds and directions")
    row, head = _start(seed, direction)
    rows = [row]
    probs = [np.ones(len(row))]
    for _ in range(steps):
        frames = _axes(row, head)
        logits = predict(_image(frames, volume))
        if logits.shape != (61, 12, 57) or not np.isfinite(logits).all():
            raise ValueError("Invalid path scores")
        path, confidence = _infer(frames, logits, sigma)
        row, head = _advance(frames, path, width, steering)
        rows.append(row)
        probs.append(confidence[:, 4])
    return np.stack(rows), np.stack(probs)
