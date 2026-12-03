from __future__ import annotations

import json

import numpy as np
import pytest

from vesuvius.ink_detection.evaluate import (
    build_truth,
    main,
    score_map,
    tile_bootstrap_auc_difference,
)


def _scene(seed: int = 0, side: int = 128):
    rng = np.random.default_rng(seed)
    labels = np.zeros((side, side), dtype=np.uint8)
    labels[20:40, 10:110] = 255
    labels[70:90, 30:60] = 255
    noise = rng.normal(0.0, 60.0, labels.shape)
    prediction = np.clip(80 + (labels > 0) * 90 + noise, 0, 255).astype(np.uint8)
    return labels, prediction


def test_scores_match_sklearn_on_uint8_maps():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    labels, prediction = _scene()
    ink, blank = build_truth(labels)
    scores = score_map(prediction, ink, blank)
    truth = (labels > 0).ravel()
    assert scores.roc_auc == pytest.approx(
        sklearn_metrics.roc_auc_score(truth, prediction.ravel()), abs=1e-12
    )
    assert scores.average_precision == pytest.approx(
        sklearn_metrics.average_precision_score(truth, prediction.ravel()), abs=1e-12
    )
    assert scores.ink_pixels == int(truth.sum())


def test_support_mask_excludes_unlabelled_pixels():
    labels, prediction = _scene()
    support = np.zeros_like(labels)
    support[:, :64] = 1
    ink, blank = build_truth(labels, support)
    assert not (ink | blank)[:, 64:].any()
    assert score_map(prediction, ink, blank).blank_pixels == int(
        ((labels == 0) & (support > 0)).sum()
    )


def test_perfect_inverted_and_reversed_maps():
    labels, _ = _scene()
    ink, blank = build_truth(labels)
    assert score_map(labels, ink, blank).roc_auc == 1.0
    assert score_map(255 - labels, ink, blank).roc_auc == 0.0
    flat = np.full_like(labels, 7)
    assert score_map(flat, ink, blank).roc_auc == 0.5


def test_float_maps_score_like_their_uint8_version():
    labels, prediction = _scene()
    ink, blank = build_truth(labels)
    as_float = prediction.astype(np.float32) / 255.0
    assert score_map(as_float, ink, blank).roc_auc == pytest.approx(
        score_map(prediction, ink, blank).roc_auc, abs=1e-12
    )


def test_centreline_truth_rewards_thin_maps():
    pytest.importorskip("skimage")
    labels, _ = _scene()
    ink_c, blank_c = build_truth(labels, truth="centreline", blank_margin=4)
    assert ink_c.sum() < (labels > 0).sum()
    assert not (ink_c & blank_c).any()
    thin = np.where(ink_c, 255, 0).astype(np.uint8)
    full_ink, full_blank = build_truth(labels)
    assert score_map(thin, ink_c, blank_c).roc_auc == 1.0
    assert score_map(thin, full_ink, full_blank).roc_auc < 0.9


def test_bootstrap_interval_contains_the_observed_difference():
    labels, prediction = _scene()
    ink, blank = build_truth(labels)
    reversed_map = np.full_like(prediction, 100)
    result = tile_bootstrap_auc_difference(
        prediction, reversed_map, ink, blank, tile=32, samples=200
    )
    assert result["ci95_low"] <= result["auc_difference"] <= result["ci95_high"]
    assert result["auc_difference"] > 0.3
    same = tile_bootstrap_auc_difference(prediction, prediction, ink, blank, tile=32, samples=50)
    assert same["auc_difference"] == 0.0 and same["ci95_high"] == 0.0


def test_cli_writes_json(tmp_path):
    from PIL import Image

    labels, prediction = _scene()
    Image.fromarray(labels).save(tmp_path / "labels.png")
    Image.fromarray(prediction).save(tmp_path / "pred.png")
    Image.fromarray(255 - prediction).save(tmp_path / "rev.png")
    out = tmp_path / "scores.json"
    assert main([
        "--prediction", str(tmp_path / "pred.png"),
        "--labels", str(tmp_path / "labels.png"),
        "--compare", str(tmp_path / "rev.png"),
        "--bootstrap", "20", "--tile", "32",
        "--json", str(out),
    ]) == 0
    payload = json.loads(out.read_text())
    assert payload["scores"]["roc_auc"] > 0.8
    assert payload["compare"][0]["scores"]["roc_auc"] < 0.2


def test_shape_mismatch_is_refused():
    labels, prediction = _scene()
    ink, blank = build_truth(labels)
    with pytest.raises(ValueError, match="shape"):
        score_map(prediction[:-1], ink, blank)
