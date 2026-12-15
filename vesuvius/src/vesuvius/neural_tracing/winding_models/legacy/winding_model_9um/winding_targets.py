"""Inference-only phase-passage and peak-extraction helpers for legacy winding_model_9um."""
from __future__ import annotations

import math

import numpy as np


def passage_kernels(phase: np.ndarray, sigma_samples: float) -> np.ndarray:
    """Unit-height Gaussian kernels at a monotone phase's integer passages."""
    phase = np.asarray(phase, dtype=np.float64)
    level = np.floor(phase)
    crossed = level[..., 1:] > level[..., :-1]
    step = np.maximum(np.diff(phase, axis=-1), 1e-9)
    fraction = np.clip(
        (level[..., :-1] + 1.0 - phase[..., :-1]) / step, 0.0, 1.0
    )
    positions = np.arange(phase.shape[-1] - 1, dtype=np.float64) + fraction

    big = 1e9
    pad = np.full(phase.shape[:-1] + (1,), big)
    last = np.maximum.accumulate(np.where(crossed, positions, -big), axis=-1)
    ahead = np.minimum.accumulate(
        np.where(crossed, positions, big)[..., ::-1], axis=-1
    )[..., ::-1]
    samples = np.arange(phase.shape[-1], dtype=np.float64)
    forward = samples - np.concatenate([-pad, last], axis=-1)
    backward = np.concatenate([ahead, pad], axis=-1) - samples
    distance = np.clip(np.minimum(forward, backward), 0.0, None)
    return np.exp(
        -0.5 * (distance / float(sigma_samples)) ** 2
    ).astype(np.float32)


def phase_passages(phase: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sub-sample positions and integer levels where a monotone phase passes integers."""
    phase = np.asarray(phase, dtype=np.float64)
    levels = np.arange(math.floor(phase[0]) + 1, math.floor(phase[-1]) + 1)
    strict = phase + np.arange(len(phase)) * 1e-9
    positions = np.interp(levels, strict, np.arange(len(phase), dtype=np.float64))
    return positions, levels


def extract_peaks(
    prob: np.ndarray, *, threshold: float = 0.3, min_distance: int = 2
) -> np.ndarray:
    """Sample indices of local maxima above ``threshold``, greedy NMS."""
    order = np.argsort(prob, kind="stable")[::-1]
    suppressed = np.zeros(len(prob), dtype=bool)
    kept = []
    for index in order:
        if prob[index] < threshold:
            break
        if suppressed[index]:
            continue
        kept.append(int(index))
        suppressed[max(0, index - min_distance) : index + min_distance + 1] = True
    return np.sort(np.asarray(kept, dtype=np.int64))
