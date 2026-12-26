"""Choose one local inspection and compare two whole existing proposals."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
import json

import numpy as np
from scipy.special import expit

from .features import measure, Measurements, BASIC, NAMES
from .return_path import R2, RING, EXT, choose

SCALE = 1_000_000
METHODS = ("return", "matched", "warning", "quality", "gradient", "outer")


@dataclass(frozen=True)
class Decision:
    view: tuple | None
    order: np.ndarray


@dataclass(frozen=True)
class Assessment:
    measurements: Measurements
    risks: dict
    decisions: dict
    scores: dict


def weights():
    raw = files("growpatch_witness").joinpath("weights.json").read_text(encoding="utf8")
    w = json.loads(raw)
    if tuple(w["fields"]) != NAMES or set(w) != {"fields", "return", "matched"}:
        raise ValueError("incompatible coefficient names")
    for k, length in (("return", len(NAMES)), ("matched", len(BASIC))):
        if len(w[k]) != length or not np.isfinite(w[k]).all():
            raise ValueError("invalid coefficients")
    return {k: np.asarray(w[k]) for k in ("return", "matched")}


def solve(valid, x):
    """Fixed-point values give deterministic window sums."""
    scores = {}
    for name, coef in weights().items():
        z = x[:, :, :len(coef)] @ coef
        scores[name] = np.where(valid, np.rint(expit(z) * SCALE), 0).astype(np.int64)
    return scores


def ordinal(valid, *keys):
    """Ascending lexicographic keys. Higher integers mean higher review priority."""
    positions = np.flatnonzero(valid)
    index = np.lexsort([positions] + [a.ravel()[positions] for a in keys[::-1]])
    result = np.zeros_like(valid, dtype=np.int64)
    result.flat[positions[index]] = np.arange(len(positions), 0, -1)
    return result


def decide(valid, signals):
    center = choose(signals, valid)
    ranks = ordinal(valid, *[-x.astype(np.int64) for x in signals])
    selected = np.flatnonzero(valid)
    return Decision(center, selected[np.argsort(-ranks.flat[selected])])


def merit(valid, risk):
    """One unit per returned vertex, with two units deducted for expected wrong ID."""
    return int(valid.sum()) * SCALE - 2 * int(risk[valid].sum())


def assess(volume, origin, base, other):
    m = measure(volume, origin, base, other)
    valid = m.valid
    q = ordinal(valid, base.agreement[EXT], -base.spread[EXT], base.support[EXT])
    g = ordinal(valid, -m.bottleneck, -m.step)
    risks = solve(valid, m.x)
    signals = {
        "return": (risks["return"], q),
        "matched": (risks["matched"], q),
        "warning": (m.conflict, q),
        "quality": (q,),
        "gradient": (g,),
        "outer": (R2,),
    }
    choices = {k: decide(valid, signals[k]) for k in METHODS}
    scores = {k: merit(valid, v) for k, v in risks.items()}
    return Assessment(m, risks, choices, scores)


def review(volume, origin, base, other):
    if base is None:
        raise ValueError("requires an ordinary CT proposal")
    first = assess(volume, origin, base, other)
    if other is None:
        return first, None
    if np.array_equal(base.xyz, other.xyz) and all(
        np.array_equal(getattr(base, k), getattr(other, k))
        for k in ("agreement", "spread", "support")
    ):
        return first, first
    return first, assess(volume, origin, other, base)


def recommend(first, second, key="return"):
    if key not in ("return", "matched"):
        raise ValueError("unexpected model")
    if second is not None and second.scores[key] > first.scores[key]:
        return "order"
    return "ct"
