"""The check for flat series taken with the sample still in the beam (calibration::check_occluded_flats)."""

import numpy as np

from vc_tomography import _core

ROWS, COLS = 300, 400
DARK = np.full((ROWS, COLS), 100, np.float32)


def _flats(texture=0.0, darken=1.0, drift=0.0, seed=1):
    """a start and an end flat series' means: a smooth beam profile, the detector's fixed pattern, a little noise;
    the end one moved by `drift` across the frame, darkened by `darken` and with a sample's `texture` in it"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:ROWS, 0:COLS]
    beam = 20000 * np.exp(-((y - ROWS / 2) / (0.6 * ROWS)) ** 2) * (1 + 0.1 * x / COLS)
    pattern = 1 + 0.03 * rng.standard_normal((ROWS, COLS))  # (the same in every series: cancels in the ratio)
    start = DARK + beam * pattern + rng.normal(0, 2, (ROWS, COLS))
    smooth = 1 + drift * (x / COLS - 0.5)  # the beam moving a little: smooth over the frame
    scroll = 1 + texture * rng.standard_normal((ROWS, COLS))  # fine structure of a sample left in the beam
    end = DARK + beam * pattern * smooth * scroll * darken + rng.normal(0, 2, (ROWS, COLS))
    return np.stack([start, end]).astype(np.float32)


def test_open_beam_flats_are_kept_and_their_detail_is_small():
    flats = _flats(drift=0.05)
    assert _core.flat_detail(flats[1], flats[0], DARK) < 0.001
    assert _core.check_occluded_flats(flats, DARK)["occluded"] == []


def test_a_scroll_that_hardly_darkens_the_flat_is_found_by_its_detail():
    """PHerc0846A HA: its end flats pass the ratio test (0.907 against 0.90) but carry 2% fine detail"""
    flats = _flats(texture=0.01, darken=0.97)
    out = _core.check_occluded_flats(flats, DARK)
    assert out["reference"] == 0
    [bad] = out["occluded"]
    assert bad["index"] == 1 and bad["p5"] > 0.9 * bad["p95"]  # (the ratio test alone would keep it)
    assert 0.008 < bad["detail"] < 0.012
    assert _core.check_occluded_flats(flats, DARK, max_detail=0.02)["occluded"] == []


def test_a_strongly_darkened_series_is_still_found_by_its_ratio():
    flats = _flats()
    flats[1, :, : COLS // 3] = DARK[:, : COLS // 3] + 0.5 * (flats[1, :, : COLS // 3] - DARK[:, : COLS // 3])
    [bad] = _core.check_occluded_flats(flats, DARK, max_detail=1.0)["occluded"]
    assert bad["index"] == 1 and bad["p5"] < 0.9 * bad["p95"]
