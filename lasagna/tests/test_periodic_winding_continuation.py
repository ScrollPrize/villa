"""Tests for regional CT morphology transfer and monotone periodic continuation."""
from __future__ import annotations

import numpy as np
import pytest

from lasagna import periodic_winding_continuation as pwc


def test_sample_ct_profiles_treats_zero_as_missing_and_interpolates():
    vol = np.full((6, 6, 6), 100, dtype=np.uint8)
    vol[2, 2, 2] = 200
    vol[4, 4, 4] = 0  # missing CT sentinel

    pts = np.array([[2.0, 2.0, 2.0], [2.5, 2.0, 2.0], [4.0, 4.0, 4.0], [-1.0, 2.0, 2.0]])
    dirs = np.zeros_like(pts)
    out = pwc.sample_ct_profiles(vol, np.zeros(3), pts, dirs, np.array([0.0]), use_native=False)[:, 0]

    assert out[0] == pytest.approx(200.0)
    assert out[1] == pytest.approx(150.0)
    assert np.isnan(out[2])
    assert np.isnan(out[3])


def test_min_sum_consensus_propagates_across_valid_region_and_stops_at_holes():
    cost = np.full((5, 5, 5), 10.0, dtype=np.float32)
    cost[2, 0, 1] = 0.0  # strong minimum at state 1 on left edge
    valid = np.ones((5, 5), dtype=bool)
    valid[:, 2] = False  # vertical barrier

    out = pwc.min_sum_consensus(cost, valid, slope=1.0, cap=5.0, use_native=False)
    # Left of barrier (col 1) should prefer state 1 over state 4
    assert out[2, 1, 1] < out[2, 1, 4]
    # Right of barrier (col 3) should not receive the message across col 2
    assert out[2, 3, 1] == pytest.approx(out[2, 3, 4])


def test_first_period_cannot_skip_first_crest_and_handles_missing_chunks():
    t = np.linspace(-0.46, 1.96, 79)
    # Clean cosine with period 1.0: start crest at t=0, first target crest at t=1.0
    prof = (0.5 + 0.5 * np.cos(2.0 * np.pi * t))[None, :].astype(np.float32)
    start, target, good, prom = pwc.first_period(prof, t)
    assert bool(good[0]) is True
    assert start[0] == pytest.approx(0.0, abs=0.05)
    assert target[0] == pytest.approx(1.0, abs=0.05)
    assert prom[0] >= 0.085

    # Missing data in the bracket must invalidate the ray
    prof_missing = prof.copy()
    prof_missing[0, 35] = np.nan
    _, _, good_missing, _ = pwc.first_period(prof_missing, t)
    assert bool(good_missing[0]) is False


def test_periodic_field_maps_missing_chunks_to_nan():
    vals = np.full((8, 8, 8), 200, dtype=np.uint8)
    present = np.ones((2, 2, 2), dtype=bool)
    present[1, 1, 1] = False
    field = pwc.PeriodicField(vals, present, (4, 4, 4), origin_zyx=(0, 0, 0), spacing=1.0)
    pts = np.array([[1.5, 1.5, 1.5], [5.5, 5.5, 5.5]])
    rays = field.rays(pts, np.zeros_like(pts), np.array([0.0]), use_native=False)[:, 0]
    assert np.isfinite(rays[0])
    assert np.isnan(rays[1])


def test_native_ct_certifier_oblique_paper_and_dark_gap():
    # Port of continuite.rs unit tests
    vol = np.zeros((8, 8, 8), dtype=np.uint8)
    for z in range(8):
        for y in range(8):
            for x in range(8):
                vol[z, y, x] = 200 if abs(x - y) <= 1 else 15
    ct = pwc._NativeCTCertifier(vol, np.zeros(3), np.array([[0.0, 0.0, 0.0], [8.0, 8.0, 8.0]]), 100.0)
    tri_ok = ((1.0, 1.0, 2.0), (6.0, 6.0, 2.0), (4.0, 4.0, 4.0))
    assert not ct.bound(*tri_ok)
    assert ct.solid(*tri_ok, 6)
    assert not ct.solid((1.0, 1.0, 2.0), (5.0, 1.0, 2.0), (4.0, 4.0, 4.0), 6)

    # Unresolved dark gap plane x=3 cannot be bridged
    vol_gap = np.full((8, 8, 8), 200, dtype=np.uint8)
    vol_gap[:, :, 3] = 0
    ct_gap = pwc._NativeCTCertifier(vol_gap, np.zeros(3), np.array([[0.0, 0.0, 0.0], [8.0, 8.0, 8.0]]), 100.0)
    assert not ct_gap.solid((1.0, 2.0, 2.0), (5.0, 2.0, 2.0), (4.0, 4.0, 2.0), 6)


def test_continue_surface_fills_bounded_gap_and_preserves_monotone_coverage():
    h, w = 5, 5
    vol = np.full((24, 32, 32), 20, dtype=np.uint8)
    vol[10:15, :, :] = 200  # continuous bright papyrus slab around z=12

    y, x = np.meshgrid(4.0 + 4.0 * np.arange(h), 4.0 + 4.0 * np.arange(w), indexing="ij")
    start = np.stack([x, y, np.full_like(x, 4.0)], axis=-1)
    fit = np.stack([x, y, np.full_like(x, 12.0)], axis=-1)
    xyz = fit.copy()
    state = np.ones((h, w), dtype=np.uint8)
    state[2, 2] = 0  # single interior hole bounded by opposing live neighbours
    goals = fit.copy()
    goals[2, 2, 2] = 12.5
    active = np.zeros((h, w), dtype=bool)
    active[2, 2] = True
    domain = np.ones((h, w), dtype=bool)
    axis = np.zeros_like(fit)
    axis[..., 2] = 1.0
    roi = np.array([[0.0, 0.0, 0.0], [32.0, 32.0, 24.0]])

    q, st, counts = pwc.continue_surface(
        start, fit, xyz, state, goals, active, domain, axis,
        vol, np.zeros(3), roi, 100.0, use_native=False,
    )
    assert st[2, 2] == 3
    assert q[2, 2, 2] == pytest.approx(12.5)
    assert int(counts[1]) == 1  # filled via periodic goal
    assert np.all(st[state > 0] > 0)  # monotone coverage

    # Dark voxel at the hole must refuse to fill it
    vol_dark = vol.copy()
    vol_dark[:, 12, 12] = 10
    _, st_dark, _ = pwc.continue_surface(
        start, fit, xyz, state, goals, active, domain, axis,
        vol_dark, np.zeros(3), roi, 100.0, use_native=False,
    )
    assert st_dark[2, 2] == 0
    assert np.all(st_dark[state > 0] > 0)


def test_continue_surface_respects_strict_roi_bounds():
    h, w = 5, 5
    vol = np.full((24, 32, 32), 200, dtype=np.uint8)
    y, x = np.meshgrid(4.0 + 4.0 * np.arange(h), 4.0 + 4.0 * np.arange(w), indexing="ij")
    start = np.stack([x, y, np.full_like(x, 4.0)], axis=-1)
    fit = np.stack([x, y, np.full_like(x, 12.0)], axis=-1)
    xyz = fit.copy()
    state = np.ones((h, w), dtype=np.uint8)
    state[2, 2] = 0
    goals = fit.copy()
    goals[2, 2, 2] = 14.0  # outside strict ROI z < 13.0
    active = np.zeros((h, w), dtype=bool)
    active[2, 2] = True
    domain = np.ones((h, w), dtype=bool)
    axis = np.zeros_like(fit)
    axis[..., 2] = 1.0
    roi = np.array([[0.0, 0.0, 0.0], [32.0, 32.0, 13.0]])

    q, st, _ = pwc.continue_surface(
        start, fit, xyz, state, goals, active, domain, axis,
        vol, np.zeros(3), roi, 100.0, use_native=False,
    )
    if st[2, 2] > 0:
        assert q[2, 2, 2] < 13.0


def test_stage_certificate_rejects_dark_face_interiors_and_long_edges():
    vol = np.zeros((30, 40, 40), np.uint8)
    vol[8:17] = 200
    r, c = np.indices((3, 3))
    ref = np.stack([10 + 6. * c, 10 + 6. * r, np.full(r.shape, 12.)], -1)
    state = np.ones((3, 3), np.int8)
    added = state.copy()
    added[0, 0] = 0

    def certified(volume, xyz, before):
        return pwc._certified(xyz, state, ref, before, ref, ref, volume, np.zeros(3), None, 80., 80)

    assert certified(vol, ref, added)
    pore = vol.copy()
    pore[:, 12, 12] = 0  # inside the new face, more than a voxel from its bright edges
    assert not certified(pore, ref, added)
    long = ref.copy()
    long[1, 1, 0] += 3.5
    assert not certified(vol, long, state)
