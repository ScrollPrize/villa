"""fast_scan.hpp: a faster scan made from a recorded one, in raw counts."""
import json

import h5py
import numpy as np
import pytest

from vc_tomography import _core
from test_calibration import _write_record, ROWS, COLS, PER_TURN

HELIX = slice(PER_TURN, 3 * PER_TURN)     # its projections, after the turn at rest


def _scan(folder, level=20000, frames=None):
    folder.mkdir()
    if frames is None:
        frames = np.full((2 * PER_TURN, ROWS, COLS), level, np.uint16)
    master = _write_record(folder, np.random.default_rng(0), frames={"5.1": frames})
    with h5py.File(master, "r+") as f:      # the motors as open_scan reads them
        for entry in ("2.1", "3.1", "4.1", "5.1", "6.1", "7.1"):
            f[entry + "/instrument/positioners/yrot"] = 1.0
            f[entry + "/instrument/positioners/sz"] = -10.0
            f[entry + "/instrument/positioners/srot"] = 0.0
        for entry, first, n in (("4.1", 0, PER_TURN), ("5.1", PER_TURN, 2 * PER_TURN), ("6.1", 3 * PER_TURN, PER_TURN)):
            turned = (first + np.arange(n)) / PER_TURN
            f[entry + "/measurement/mrsrot"] = 360 * turned
            f[entry + "/measurement/mrsz"] = -10 - 1.6 * np.clip(turned - 1, 0, 2)
    return _core.open_scan(str(master))


def _read(scan, views, rows=(0, ROWS)):
    f = scan.projections
    r = _core.RawReader(f.files, f.dataset, ROWS, COLS)
    v = np.asarray(views)
    return r.read_rows(np.asarray(f.file_index)[v], np.asarray(f.frame_index)[v], np.full(len(v), rows[0], np.int32), rows[1] - rows[0])


def _copy(out):
    return _core.open_scan(str(next(out.rglob("*_0001.h5"))))


DARK = np.full((ROWS, COLS), 100, np.float32)


@pytest.mark.parametrize("gates", [2, 3, 4])
def test_arc_weights_hold_the_longer_gate(gates):
    duty = 0.889
    w = dict(_core.exposure_arc_weights(gates, duty))
    k = np.array(sorted(w)); v = np.array([w[i] for i in k])
    assert v.sum() == pytest.approx(1) and v == pytest.approx(v[::-1])
    for x in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3):   # cycles a frame: the frames' own gate times the weights is the long gate
        assert np.sinc(duty * x) * (v * np.cos(2 * np.pi * k * x)).sum() == pytest.approx(np.sinc(gates * duty * x), abs=0.02)
    assert _core.exposure_arc_weights(1, duty) == [(0, 1.0)]


def test_views_are_those_the_reconstruction_reads(tmp_path):
    s = _scan(tmp_path / "a")
    views = [_core.fast_scan_views(s, HELIX.start, 2 * PER_TURN, 4, i) for i in range(4)]
    assert sorted(sum(views, [])) == list(range(HELIX.start, HELIX.stop))
    assert all(np.all(np.diff(v) == 4) for v in views)
    own = _core.fast_scan_phase(s, HELIX.start, 2 * PER_TURN)
    assert _core.fast_scan_views(s, HELIX.start, 2 * PER_TURN, 4, 1, own) == views[1]
    assert _core.fast_scan_views(s, HELIX.start, 2 * PER_TURN, 4, 1, own - 1) == views[0]      # one grid angle over: every bin one higher


def test_a_shorter_exposure_keeps_the_views_and_adds_their_noise(tmp_path):
    s = _scan(tmp_path / "a"); views = _core.fast_scan_views(s, HELIX.start, 2 * PER_TURN, 4)
    r = _core.simulate_fast_scan(s, str(tmp_path / "a"), str(tmp_path / "quiet"), DARK, views, 4, 0.25, 0.9, [0.0])
    assert r["views"] == len(views) and r["shared"] == 0 and r["added_photon"] == pytest.approx(3) and r["added_floor"] == pytest.approx(15)
    np.testing.assert_array_equal(_read(_copy(tmp_path / "quiet"), views), _read(s, views))
    assert not _read(_copy(tmp_path / "quiet"), [views[0] + 1]).any()                 # the frames between are holes
    noisy = [tmp_path / "n1", tmp_path / "n2", tmp_path / "n3"]
    for out, seed, threads in zip(noisy, (5, 5, 6), (1, 7, 1)):
        _core.simulate_fast_scan(s, str(tmp_path / "a"), str(out), DARK, views, 4, 0.25, 0.9, [4.0], 30.0, seed=seed, threads=threads)
    x = [_read(_copy(o), views).astype(float) for o in noisy]
    np.testing.assert_array_equal(x[0], x[1])
    assert np.any(x[0] != x[2])
    assert (x[0] - 20000).var() == pytest.approx(3 * 4 * 19900 + 15 * 30, rel=0.06)
    assert np.corrcoef((x[0] - 20000).ravel(), (x[2] - 20000).ravel())[0, 1] == pytest.approx(0, abs=0.05)


def test_smooth_noise_keeps_its_variance_and_joins_neighbours(tmp_path):
    s = _scan(tmp_path / "a"); views = list(range(HELIX.start, HELIX.stop))
    _core.add_frame_noise(s, str(tmp_path / "a"), str(tmp_path / "n"), DARK, views, [4.0], 0.0, [(0.5, 2.5)], 3)
    z = (_read(_copy(tmp_path / "n"), views) - 20000.0) / np.sqrt(4 * 19900)
    assert z.var() == pytest.approx(1, rel=0.07)
    assert 0.15 < (z[:, :, 1:] * z[:, :, :-1]).mean() < 0.35


def test_a_longer_arc_sums_neighbours_and_shares_the_reference_numbers(tmp_path):
    ramp = (10000 + 500 * np.arange(2 * PER_TURN)[:, None, None] + np.arange(COLS)).astype(np.uint16) * np.ones((1, ROWS, 1), np.uint16)
    s = _scan(tmp_path / "a", frames=ramp); views = list(range(HELIX.start + 6, HELIX.stop - 6, 2)); root = str(tmp_path / "a")
    r = _core.simulate_fast_scan(s, root, str(tmp_path / "quiet"), DARK, views, 2, 1.0, 0.9, [0.0])
    np.testing.assert_allclose(_read(_copy(tmp_path / "quiet"), views), _read(s, views), atol=1)      # a ramp in time stays
    assert r["recorded_variance"] == pytest.approx(sum(w * w for _, w in r["weights"]))
    r = _core.simulate_fast_scan(s, root, str(tmp_path / "b"), DARK, views, 2, 1.0, 0.9, [4.0], seed=9)
    every = list(range(HELIX.start, HELIX.stop))
    _core.add_frame_noise(s, root, str(tmp_path / "m"), DARK, every, [4.0], seed=9)
    signal = _read(s, every) - 100.0
    m = (_read(_copy(tmp_path / "m"), every) - signal - 100.0)
    of_frames = sum(w * m[np.array(views) - HELIX.start + k] for k, w in r["weights"])
    added = _read(_copy(tmp_path / "b"), views) - _read(_copy(tmp_path / "quiet"), views).astype(float)
    own = added - r["shared"] * of_frames
    level = signal[np.array(views) - HELIX.start]
    assert added.var() == pytest.approx(r["added_photon"] * 4 * level.mean(), rel=0.08)
    assert own.var() == pytest.approx((r["added_photon"] - r["shared"] ** 2 * r["recorded_variance"]) * 4 * level.mean() + 0.1, abs=0.02 * 4 * level.mean())


def test_correction_attenuates_its_rows(tmp_path):
    s = _scan(tmp_path / "a"); views = _core.fast_scan_views(s, HELIX.start, 2 * PER_TURN, 4)
    c = np.full((len(views), 3, COLS), np.log(2), np.float32)
    _core.simulate_fast_scan(s, str(tmp_path / "a"), str(tmp_path / "c"), DARK, views, 4, 0.25, 0.9, [0.0], correction=c, correction_rows=[5] * len(views))
    x = _read(_copy(tmp_path / "c"), views)
    assert (x[:, 5:8] == 10050).all() and (x[:, :5] == 20000).all() and (x[:, 8:] == 20000).all()


def test_only_the_fetched_rows_of_a_band_are_used(tmp_path):
    s = _scan(tmp_path / "a"); views = _core.fast_scan_views(s, HELIX.start, 2 * PER_TURN, 4)
    f = s.projections; name = f.files[int(np.asarray(f.file_index)[views[0]])]
    rel = name.split("/a/")[1]
    plan = dict(jobs=[dict(role="projection", file=rel, frames={str(k): [4 + k // 8, 14 + k // 8] for k in range(2 * PER_TURN)})])
    (tmp_path / "a" / "band_plan.json").write_text(json.dumps(plan))
    _core.simulate_fast_scan(s, str(tmp_path / "a"), str(tmp_path / "b"), DARK, views, 4, 0.25, 0.9, [0.0], band=True)
    x = _read(_copy(tmp_path / "b"), views)
    for i, v in enumerate(views):
        lo = 4 + (v - HELIX.start) // 8
        assert (x[i, lo:lo + 10] == 20000).all() and not x[i, :lo].any() and not x[i, lo + 10:].any()
    with pytest.raises(Exception, match="not on disk"):
        _core.simulate_fast_scan(s, str(tmp_path / "a"), str(tmp_path / "d"), DARK, [0, 1], 4, 0.25, 0.9, [0.0], band=True)


def test_what_cannot_be_simulated_is_refused(tmp_path):
    s = _scan(tmp_path / "a"); root = str(tmp_path / "a"); views = _core.fast_scan_views(s, HELIX.start, 2 * PER_TURN, 2)
    run = lambda out, speed, exposure, **k: _core.simulate_fast_scan(s, root, str(tmp_path / out), DARK, views, speed, exposure, 0.9, [4.0], **k)
    with pytest.raises(Exception, match="whole number"):
        run("x", 2, 0.75)
    with pytest.raises(Exception, match="noisier"):
        run("x", 1, 2.0)
    with pytest.raises(Exception, match="shared noise"):
        run("x", 2, 1.0, shared=1.5)
    run("x", 2, 0.5)
    with pytest.raises(Exception, match="exists"):
        run("x", 2, 0.5)
