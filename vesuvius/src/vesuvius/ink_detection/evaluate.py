"""Score an ink prediction map against an ink label image.

``infer`` writes a uint8 map but villa has no way to say how good it is;
training only reports balanced accuracy at 0.5 on its own validation masks.
This module scores any map (from any checkpoint) against labels:

    python -m vesuvius.ink_detection.evaluate \\
        --prediction out.tif --labels inklabels.png --support supervision.png \\
        --compare out_reverse.tif --json scores.json

Reported per map: ROC-AUC, average precision, the best F0.5 and its threshold,
balanced accuracy at the midpoint threshold, and the label/ink pixel counts.
``--compare`` scores a second map on the same pixels (for example the reversed
layer order, or another checkpoint) and gives a tile-bootstrap 95% interval
for the AUC difference, so a small difference can be told from tiling noise.

Pixels are scored only where ``--support`` is non-zero (all pixels when it is
omitted): in sparse labels an unlabelled zero is not a confirmed blank.
``--truth centreline`` scores against stroke centrelines (the skeleton of the
ink mask, dilated by ``--centreline-radius``) versus pixels farther than
``--blank-margin`` from any ink; use it for models trained on centreline
labels, whose thin maps a full-width mask under-rates.

Scores are computed from per-threshold histograms: exact for uint8 and uint16
maps; float maps are binned to 65,536 levels over their own range. Balanced
accuracy is cut at half the dtype range for integer maps (128 for uint8) and at
0.5 for float maps that lie in 0..1. Pixels where a float map is NaN or
infinite are left out of every score, with a warning that counts them.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Sequence
import warnings

import numpy as np


__all__ = [
    "InkScores",
    "build_truth",
    "histograms",
    "load_image",
    "main",
    "scores_from_histograms",
    "score_map",
    "tile_bootstrap_auc_difference",
]


@dataclass(frozen=True)
class InkScores:
    roc_auc: float
    average_precision: float
    best_f05: float
    best_f05_threshold: float
    balanced_accuracy_mid: float
    ink_pixels: int
    blank_pixels: int


def _has_tifffile() -> bool:
    import importlib.util

    return importlib.util.find_spec("tifffile") is not None


def load_image(path: str | Path) -> np.ndarray:
    """Read a 2D map or mask from .tif/.tiff, .png/.jpg or a 2D .zarr array."""

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".zarr" or path.is_dir():
        import zarr

        array = zarr.open(str(path), mode="r")
        if hasattr(array, "shape"):
            data = np.asarray(array[...])
        else:
            keys = sorted(array.array_keys())
            if not keys:
                raise ValueError(f"{str(path)!r} contains no arrays")
            data = np.asarray(array[keys[0]][...])
    elif suffix in {".tif", ".tiff"} and _has_tifffile():
        import tifffile

        data = np.asarray(tifffile.imread(str(path)))
    else:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as image:
            data = np.asarray(image)
    data = np.squeeze(data)
    if data.ndim == 3 and data.shape[-1] in (3, 4):
        data = data[..., 0]
    if data.ndim != 2:
        raise ValueError(f"{str(path)!r} must be a 2D image, got shape {data.shape}")
    return data


_BLOCK_ROWS = 1024


def _levels(
    prediction: np.ndarray,
) -> tuple[np.ndarray, int, float, float, np.ndarray | None]:
    """Map scores to integer levels.

    Returns ``(levels, n_levels, lo, hi, finite)``. ``levels`` keeps the map's
    own dtype for uint8 and uint16 and is uint16 for everything else, so a
    whole-segment map is never widened to int64. ``finite`` is None unless
    the map has NaN or infinite pixels; those must not be scored.
    """

    if prediction.dtype == np.uint8:
        return prediction, 256, 0.0, 255.0, None
    if prediction.dtype == np.uint16:
        return prediction, 65536, 0.0, 65535.0, None
    finite = np.isfinite(prediction)
    all_finite = bool(finite.all())
    if not all_finite and not finite.any():
        raise ValueError("prediction contains no finite values")
    kept = prediction if all_finite else prediction[finite]
    lo = float(kept.min())
    hi = float(kept.max())
    del kept
    scale = (hi - lo) or 1.0
    levels = np.empty(prediction.shape, dtype=np.uint16)
    for start in range(0, prediction.shape[0], _BLOCK_ROWS):
        stop = start + _BLOCK_ROWS
        values = prediction[start:stop].astype(np.float64)
        if not all_finite:
            values = np.where(finite[start:stop], values, lo)
        levels[start:stop] = np.rint((values - lo) / scale * 65535.0)
    return levels, 65536, lo, hi, (None if all_finite else finite)


def _drop_non_finite(
    ink: np.ndarray, blank: np.ndarray, finite: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    if finite is None:
        return ink, blank
    dropped = int(np.count_nonzero((ink | blank) & ~finite))
    if dropped:
        warnings.warn(
            f"{dropped} scored pixels are NaN or infinite in the prediction "
            "and are left out of the scores",
            stacklevel=3,
        )
    return ink & finite, blank & finite


def _mid_level(dtype: np.dtype, n_levels: int, lo: float, hi: float) -> int:
    """First level counted as ink for the balanced-accuracy cut."""

    if np.issubdtype(dtype, np.floating) and lo >= 0.0 and hi <= 1.0:
        scale = (hi - lo) or 1.0
        level = int(np.ceil((0.5 - lo) / scale * (n_levels - 1) - 1e-9))
        return min(max(level, 0), n_levels)
    return n_levels // 2


def build_truth(
    labels: np.ndarray,
    support: np.ndarray | None = None,
    *,
    truth: str = "mask",
    centreline_radius: int = 1,
    blank_margin: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean (ink, blank) masks; pixels in neither are not scored."""

    ink_mask = np.asarray(labels) > 0
    supported = (
        np.ones_like(ink_mask) if support is None else np.asarray(support) > 0
    )
    if support is not None and supported.shape != ink_mask.shape:
        raise ValueError(
            f"support shape {supported.shape} != labels shape {ink_mask.shape}"
        )
    if truth == "mask":
        return ink_mask & supported, ~ink_mask & supported
    if truth == "centreline":
        from scipy import ndimage
        from skimage.morphology import skeletonize

        skeleton = skeletonize(ink_mask)
        if centreline_radius > 0:
            skeleton = ndimage.binary_dilation(
                skeleton, iterations=int(centreline_radius)
            )
        near_ink = (
            ndimage.binary_dilation(ink_mask, iterations=int(blank_margin))
            if blank_margin > 0
            else ink_mask
        )
        return skeleton & ink_mask & supported, ~near_ink & supported
    raise ValueError(f"truth must be 'mask' or 'centreline', got {truth!r}")


def histograms(
    prediction: np.ndarray, ink: np.ndarray, blank: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Per-level counts of ink and blank pixels, plus the level range."""

    if prediction.shape != ink.shape:
        raise ValueError(
            f"prediction shape {prediction.shape} != labels shape {ink.shape}"
        )
    levels, n_levels, lo, hi, finite = _levels(np.asarray(prediction))
    ink, blank = _drop_non_finite(ink, blank, finite)
    ink_hist = np.bincount(levels[ink], minlength=n_levels).astype(np.float64)
    blank_hist = np.bincount(levels[blank], minlength=n_levels).astype(np.float64)
    return ink_hist, blank_hist, lo, hi


def scores_from_histograms(
    ink_hist: np.ndarray,
    blank_hist: np.ndarray,
    lo: float = 0.0,
    hi: float | None = None,
    *,
    mid_level: int | None = None,
) -> InkScores:
    """Scores from per-level counts.

    ``mid_level`` is the first level counted as ink for balanced accuracy;
    the default is half the level range.
    """

    n_levels = ink_hist.size
    if hi is None:
        hi = float(n_levels - 1)
    positives = float(ink_hist.sum())
    negatives = float(blank_hist.sum())
    if positives == 0 or negatives == 0:
        raise ValueError(
            f"need both ink and blank pixels to score (ink {int(positives)}, "
            f"blank {int(negatives)})"
        )
    # Thresholds from the highest level down: predicted ink = level >= t.
    tp = np.cumsum(ink_hist[::-1])
    fp = np.cumsum(blank_hist[::-1])
    tpr = tp / positives
    fpr = fp / negatives
    # AUC with ties counted as one half (Mann-Whitney).
    blank_below = negatives - fp  # blanks strictly below each level (descending)
    auc = float(
        (ink_hist[::-1] * (blank_below + 0.5 * blank_hist[::-1])).sum()
        / (positives * negatives)
    )
    predicted = tp + fp
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 1.0)
    recall_steps = np.diff(np.concatenate([[0.0], tpr]))
    average_precision = float((recall_steps * precision).sum())
    beta2 = 0.25
    with np.errstate(divide="ignore", invalid="ignore"):
        f05 = np.where(
            (precision + tpr) > 0,
            (1 + beta2) * precision * tpr / (beta2 * precision + tpr),
            0.0,
        )
    best = int(np.nanargmax(f05))
    level = n_levels - 1 - best
    threshold = lo + (hi - lo) * level / (n_levels - 1)
    # predicted ink = level >= mid
    mid = n_levels // 2 if mid_level is None else int(mid_level)
    tpr_mid = ink_hist[mid:].sum() / positives
    tnr_mid = blank_hist[:mid].sum() / negatives
    return InkScores(
        roc_auc=auc,
        average_precision=average_precision,
        best_f05=float(f05[best]),
        best_f05_threshold=float(threshold),
        balanced_accuracy_mid=float(0.5 * (tpr_mid + tnr_mid)),
        ink_pixels=int(positives),
        blank_pixels=int(negatives),
    )


def score_map(
    prediction: np.ndarray, ink: np.ndarray, blank: np.ndarray
) -> InkScores:
    prediction = np.asarray(prediction)
    ink_hist, blank_hist, lo, hi = histograms(prediction, ink, blank)
    mid = _mid_level(prediction.dtype, ink_hist.size, lo, hi)
    return scores_from_histograms(ink_hist, blank_hist, lo, hi, mid_level=mid)


def _tile_histograms(
    prediction: np.ndarray, ink: np.ndarray, blank: np.ndarray, tile: int
) -> tuple[np.ndarray, np.ndarray]:
    levels, n_levels, _, _, finite = _levels(np.asarray(prediction))
    if finite is not None:
        ink, blank = ink & finite, blank & finite
    height, width = levels.shape
    tiles_y = -(-height // tile)
    tiles_x = -(-width // tile)
    size = tiles_y * tiles_x * n_levels

    def counts(mask: np.ndarray) -> np.ndarray:
        # Row blocks, and only the scored pixels of each: memory follows the
        # labelled area, not the size of the segment.
        total = np.zeros(size, dtype=np.int64)
        for start in range(0, height, _BLOCK_ROWS):
            block = mask[start : start + _BLOCK_ROWS]
            rows, cols = np.nonzero(block)
            if rows.size == 0:
                continue
            tile_id = ((rows + start) // tile) * tiles_x + cols // tile
            flat = tile_id * n_levels + levels[start : start + _BLOCK_ROWS][block]
            total += np.bincount(flat, minlength=size)
        return total.reshape(tiles_y * tiles_x, n_levels).astype(np.float64)

    return counts(ink), counts(blank)


def _auc(ink_hist: np.ndarray, blank_hist: np.ndarray) -> float:
    positives = ink_hist.sum()
    negatives = blank_hist.sum()
    if positives == 0 or negatives == 0:
        return float("nan")
    below = np.cumsum(blank_hist) - blank_hist
    return float((ink_hist * (below + 0.5 * blank_hist)).sum() / (positives * negatives))


def tile_bootstrap_auc_difference(
    prediction: np.ndarray,
    other: np.ndarray,
    ink: np.ndarray,
    blank: np.ndarray,
    *,
    tile: int = 512,
    samples: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """AUC(prediction) - AUC(other) with a 95% interval from resampling tiles.

    Both maps are scored on the same resampled tiles, so the interval covers
    where on the segment the labels are, not just pixel noise.
    """

    if prediction.shape != other.shape:
        raise ValueError(
            f"compare shape {other.shape} != prediction shape {prediction.shape}"
        )
    ink_a, blank_a = _tile_histograms(prediction, ink, blank, tile)
    ink_b, blank_b = _tile_histograms(other, ink, blank, tile)
    keep = (ink_a.sum(axis=1) + blank_a.sum(axis=1)) > 0
    ink_a, blank_a, ink_b, blank_b = ink_a[keep], blank_a[keep], ink_b[keep], blank_b[keep]
    n_tiles = ink_a.shape[0]
    observed = _auc(ink_a.sum(0), blank_a.sum(0)) - _auc(ink_b.sum(0), blank_b.sum(0))
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(int(samples)):
        weights = np.bincount(
            rng.integers(0, n_tiles, n_tiles), minlength=n_tiles
        ).astype(np.float64)
        a = _auc(np.dot(weights, ink_a), np.dot(weights, blank_a))
        b = _auc(np.dot(weights, ink_b), np.dot(weights, blank_b))
        if np.isfinite(a) and np.isfinite(b):
            differences.append(a - b)
    low, high = (
        np.percentile(differences, [2.5, 97.5]) if differences else (np.nan, np.nan)
    )
    return {
        "auc_difference": float(observed),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "tiles": int(n_tiles),
        "tile": int(tile),
        "samples": len(differences),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vesuvius.ink_detection.evaluate",
        description="Score ink prediction maps against an ink label image.",
    )
    parser.add_argument("--prediction", required=True, help="map from infer (.tif)")
    parser.add_argument("--labels", required=True, help="ink label image (ink > 0)")
    parser.add_argument(
        "--support",
        help="pixels to score (> 0); default all. Use it for sparse labels.",
    )
    parser.add_argument(
        "--compare",
        action="append",
        default=[],
        help="another map on the same pixels (e.g. the reversed order); repeatable",
    )
    parser.add_argument("--truth", choices=("mask", "centreline"), default="mask")
    parser.add_argument("--centreline-radius", type=int, default=1)
    parser.add_argument("--blank-margin", type=int, default=8)
    parser.add_argument("--tile", type=int, default=512, help="bootstrap tile, px")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--json", help="write the scores here as JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    labels = load_image(args.labels)
    support = load_image(args.support) if args.support else None
    ink, blank = build_truth(
        labels,
        support,
        truth=args.truth,
        centreline_radius=args.centreline_radius,
        blank_margin=args.blank_margin,
    )
    prediction = load_image(args.prediction)
    result: dict = {
        "truth": args.truth,
        "prediction": str(args.prediction),
        "scores": asdict(score_map(prediction, ink, blank)),
        "compare": [],
    }
    print(
        f"{args.prediction}: AUC {result['scores']['roc_auc']:.6f}  "
        f"AP {result['scores']['average_precision']:.4f}  "
        f"F0.5 {result['scores']['best_f05']:.4f}  "
        f"(ink px {result['scores']['ink_pixels']}, blank px "
        f"{result['scores']['blank_pixels']}, truth {args.truth})"
    )
    for path in args.compare:
        other = load_image(path)
        scores = asdict(score_map(other, ink, blank))
        difference = tile_bootstrap_auc_difference(
            prediction, other, ink, blank, tile=args.tile, samples=args.bootstrap
        )
        result["compare"].append(
            {"prediction": str(path), "scores": scores, "versus_first": difference}
        )
        print(
            f"{path}: AUC {scores['roc_auc']:.6f}  AP "
            f"{scores['average_precision']:.4f}  | first minus this "
            f"{difference['auc_difference']:+.4f} (95% {difference['ci95_low']:+.4f}"
            f" to {difference['ci95_high']:+.4f}, {difference['tiles']} tiles)"
        )
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
