"""CT-section normal displacement refit and uncertainty estimation for a candidate sheet."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, label, map_coordinates
from scipy.special import softmax
from torch import nn

from .consensus import Consensus, _connected


def _unit(x: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(length > 1.0e-10):
        raise ValueError("Degenerate direction")
    return x / length


def frames(xyz: np.ndarray, forward: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Return right-handed frames (origin, u, v, n) with n along the correction axis."""
    n = _unit(np.asarray(normal, dtype=float))
    v = _unit(np.cross(n, forward))
    return np.stack((xyz, np.cross(v, n), v, n), axis=1)


def _coordinates(f: np.ndarray) -> np.ndarray:
    p, u, v, n = np.asarray(f, float).transpose(1, 0, 2)
    t = np.arange(-12.0, 13.0, 3.0)
    d = np.arange(-20.0, 21.0)
    base = p[:, None, :] + n[:, None, :] * d[:, None]
    plane = v[:, None, None, :] * t[:, None, None] + u[:, None, None, :] * t[:, None]
    return base[:, :, None, None] + plane[:, None]


def sample_sections(block: np.ndarray, origin: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Sample oriented (N, 41, 9, 9) uint8 CT windows without extrapolating outside block."""
    points = _coordinates(f) - np.asarray(origin, float)
    if not np.isfinite(points).all() or (points < 0).any() or (points > np.array(block.shape[::-1]) - 1).any():
        raise ValueError("CT sample outside input")
    return map_coordinates(block, np.moveaxis(points[..., ::-1], -1, 0), order=1, prefilter=False)


def lattice(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return valid interior frame mask and oriented frames on an unmasked extension."""
    xyz = np.asarray(xyz, dtype=float)
    if (
        xyz.ndim != 3
        or xyz.shape[2] != 3
        or xyz.shape[0] < 2
        or xyz.shape[1] < 2
        or not np.isfinite(xyz).all()
        or (xyz < 0).any()
    ):
        raise ValueError("Expected an unmasked extension in native XYZ")
    advance, lateral = np.gradient(xyz, axis=(0, 1))
    normal = np.cross(advance, lateral)
    valid = np.linalg.norm(normal, axis=-1) > 1.0e-8
    valid[0] = False
    return valid, frames(xyz[valid], advance[valid], normal[valid])


def _windows(volume, frame_batch: np.ndarray) -> np.ndarray:
    if not len(frame_batch):
        return np.empty((0, 41, 9, 9), np.uint8)
    reach = np.einsum("i,nij->nj", [12.0, 12.0, 20.0], abs(frame_batch[:, 1:]))
    lo = np.floor((frame_batch[:, 0] - reach).min(axis=0)).astype(int)
    hi = np.ceil((frame_batch[:, 0] + reach).max(axis=0)).astype(int)
    size = (hi - lo + 1)[::-1]
    if (lo < 0).any() or (hi[::-1] >= volume.shape).any():
        raise ValueError("Oriented CT box outside scan")
    block = np.asarray(volume.read_region(lo[::-1], size))
    if block.shape != tuple(size) or block.dtype != np.uint8:
        raise ValueError("Incomplete CT window")
    return sample_sections(block, lo, frame_batch)


def sections(volume, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample normal CT sections for every valid non-seed lattice point."""
    mask, f = lattice(xyz)
    if not len(f):
        return mask, np.empty((0, 3), float), np.empty((0, 41, 9, 9), np.uint8)
    row, col = np.nonzero(mask)
    blocks = np.flatnonzero(np.diff(row * mask.shape[1] + col // 16)) + 1
    data = np.concatenate([_windows(volume, a) for a in np.split(f, blocks)])
    return mask, f[:, 3], data


class _ProfileBlock(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Conv1d(width, width, 1, bias=False),
            nn.BatchNorm1d(width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x)


class SurfaceNet(nn.Module):
    """Reduce a 41 x 9 x 9 oriented CT box to 25 normal-offset logits (-12..+12 voxels)."""

    def __init__(self):
        super().__init__()
        layers = []
        channels = (1, 24, 40, 64, 96)
        for a, b in pairwise(channels):
            layers.extend(
                (
                    nn.Conv3d(a, b, 3, padding=(1, 0, 0), bias=False),
                    nn.BatchNorm3d(b),
                    nn.SiLU(),
                )
            )
        self.stem = nn.Sequential(*layers)
        self.body = nn.Sequential(*(_ProfileBlock(96, d) for d in (1, 2, 4, 8, 4, 2, 1)))
        self.output = nn.Sequential(nn.BatchNorm1d(96), nn.SiLU(), nn.Conv1d(96, 1, 1))

    def forward(self, ct: torch.Tensor) -> torch.Tensor:
        if ct.ndim != 4 or ct.shape[1:] != (41, 9, 9):
            raise ValueError("Expected CT windows with shape (batch, 41, 9, 9)")
        x = ct.float().flatten(1)
        x = x - x.mean(1, keepdim=True)
        x = x * torch.rsqrt((x * x).mean(1, keepdim=True) + 16.0)
        features = self.stem(x.view(-1, 1, 41, 9, 9))
        return self.output(self.body(features[:, :, :, 0, 0].contiguous()))[:, 0, 8:33].float()


@dataclass
class Extension:
    """CT-refit surface positions, retained vertex mask, and local second-moment risk."""

    xyz: np.ndarray
    keep: np.ndarray
    risk: np.ndarray

    def masked(self) -> np.ndarray:
        return np.where(self.keep[..., None], self.xyz, np.float32(-1.0))


def _anchored(valid: np.ndarray) -> np.ndarray:
    """Retain only vertices used by faces edge-connected to row zero."""
    cells = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    components, _ = label(cells)
    use = (components > 0) & np.isin(components, components[0])
    keep = np.zeros_like(valid)
    for i in (0, 1):
        for j in (0, 1):
            keep[i : i + use.shape[0], j : j + use.shape[1]] |= use
    keep[0] = True
    return keep


def correct(proposal: Consensus, confidence: np.ndarray, logits: np.ndarray) -> Extension:
    """Apply CT-section normal displacement refit and risk-based support masking."""
    x = proposal.xyz
    conf = np.asarray(confidence, float)
    if conf.shape != x.shape[:2] or not ((conf >= 0) & (conf <= 1)).all():
        raise ValueError("Expected one confidence in [0, 1] per vertex")
    scores = np.asarray(logits, float)
    if len(x) == 1:
        if scores.shape != (0, 25):
            raise ValueError("Stopped trace has no CT windows")
        return Extension(x.astype(np.float32), proposal.keep.copy(), np.zeros_like(conf))
    valid, f = lattice(x)
    if scores.shape != (len(f), 25) or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores for every oriented window")
    depth = np.arange(-12.0, 13.0)
    prob = softmax(scores - 0.5 * (depth / 3.0) ** 2, axis=1)
    move = np.zeros_like(conf)
    move[valid] = prob @ depth
    move = gaussian_filter(move, (0.5, 1.0), mode="nearest")
    shifted = x.copy()
    shifted[valid] += move[valid, None] * f[:, 3]
    shifted = shifted.astype(np.float32)

    moment = np.full_like(conf, 25.0)
    moment[valid] = prob @ (depth**2)
    moment[0] = moment[1]
    risk = gaussian_filter(moment, (2.0, 4.0), mode="reflect")
    use = valid & (proposal.distance < 5.0) & (proposal.cosine > 0.8) & (conf > 0.15) & (risk < 8.0)
    keep = _connected(shifted, use)
    return Extension(shifted, _anchored(keep), risk)
