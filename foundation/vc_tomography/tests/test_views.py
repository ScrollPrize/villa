"""angle_interp="views": a sinogram row per view, so that the views of a slice that share a grid angle (a turn apart,
where the detector is taller than the travel per turn) are each filtered and backprojected at their own angle instead
of being averaged at their mean. The sinogram kernels for rows over more than one turn (rebalance_turns, the arc
filter and the ramp's padding without the wrap to one turn), and the pipeline."""
import numpy as np
import pytest

import vc_tomography
from vc_tomography import _core

from helpers import raw_scan, cuda_only



# ------------------------------------------------------------------ kernels
def mirror(w, rot):
    """a row's weights at the opposite ray's positions (rebalance: reflection about rot, here a whole number)"""
    n = w.shape[-1]
    shift = int(round(2 * (rot - (n - 1) / 2)))
    out = np.zeros_like(w)
    c = np.arange(n)
    src = n - 1 - (c - shift)
    ok = (c - shift >= 0) & (c - shift < n)
    out[..., c[ok]] = w[..., src[ok]]
    return out


@pytest.mark.parametrize("start", [3, 15])
def test_consecutive_missing_views_interpolate_across_turn_boundary(device, start):
    n = 16
    values = np.broadcast_to(np.arange(n, dtype=np.float32)[:, None, None], (n, 1, 5)).copy()
    weights = np.ones_like(values)
    gap = (start + np.arange(3)) % n
    weights[gap] = 0
    signal, _ = _core.rebalance_turns(values, weights, n, 2., device=device)
    donors = [(start - 1) % n, (start + 3) % n]
    np.testing.assert_array_equal(signal[gap, 0, 2], np.linspace(*donors, 5)[1:-1])


def test_rebalance_turns(device):
    rng = np.random.default_rng(1)
    turn, n_proj, rows, cols, rot = 8, 21, 3, 11, 6.0
    R = rng.standard_normal((n_proj, rows, cols)).astype(np.float32)
    W = rng.uniform(0.2, 1, (n_proj, rows, cols)).astype(np.float32)
    W[:, :, :2] = 0                              # columns nothing records: left as they are
    W[3, :, 5:8] = 0                             # samples without weight: the rows a turn on record them
    W[12] = 0                                    # a row without anything, whose angle rows 4 and 20 record
    W[[5, 13]] = 0                               # an angle nothing records (row 21 would be the third)
    r, w = _core.rebalance_turns(R, W, turn, rot, device=device)
    # At each height the empty angle takes the mean of its strongest left and right neighbours.
    Rf, Wf = R.copy(), W.copy()
    for y in range(rows):
        peaks = W[:, y].max(axis=1)
        left = 4 + turn * np.argmax(peaks[4::turn])
        right = 6 + turn * np.argmax(peaks[6::turn])
        Rf[5, y] = 0.5 * (R[left, y] + R[right, y])
        Wf[5, y] = 0.5 * (W[left, y] + W[right, y])
    np.testing.assert_allclose(r[5], Rf[5], rtol=1e-6)
    # samples without weight take the value of the row whole turns away whose weight there is largest
    ref = Rf.copy()
    for i in range(n_proj):
        others = sorted((j for j in range(i % turn, n_proj, turn) if j != i), key=lambda j: (abs(j - i), j < i))
        wbest = np.zeros((rows, cols), np.float32)
        for j in others:
            take = (Wf[i] == 0) & (Wf[j] > wbest)
            ref[i][take] = Rf[j][take]
            wbest = np.where(take, Wf[j], wbest)
    np.testing.assert_allclose(r, ref, rtol=1e-6)
    assert not np.array_equal(r[3, :, 5:8], R[3, :, 5:8]) and not np.array_equal(r[12, :, 2:], R[12, :, 2:])
    np.testing.assert_array_equal(r[13, :, 2:], r[5, :, 2:])            # (its only other turn is the filled row)
    np.testing.assert_array_equal(r[:, :, :2], Rf[:, :, :2])
    # the weights: every recording of a line (rows i + k turn / 2, mirrored for odd k) shares it
    ref = np.zeros_like(Wf)
    for i in range(n_proj):
        B = Wf[i].copy()
        for k in range(-6, 7):
            j = i + k * turn // 2
            if k != 0 and 0 <= j < n_proj:
                B += mirror(Wf[j], rot) if k % 2 else Wf[j]
        ref[i] = np.where(Wf[i] == 0, 0, Wf[i] / np.where(B == 0, 1, B))
    np.testing.assert_allclose(w, ref, rtol=2e-6, atol=1e-7)
    # ... a partition of unity over them, wherever the line and its opposite are both on the detector
    for i in range(turn // 2):
        total = sum((mirror(w[j], rot) if (j - i) // (turn // 2) % 2 else w[j]) for j in range(i, n_proj, turn // 2))
        both = (Wf[i] > 0) & (mirror(np.ones(cols, np.float32), rot) > 0)
        np.testing.assert_allclose(total[both], 1, rtol=1e-5)
    # one turn of rows is rebalance itself
    one = (rng.standard_normal((turn, rows, cols)).astype(np.float32), rng.uniform(0.2, 1, (turn, rows, cols)).astype(np.float32))
    one[1][2] = 0
    a, b = _core.rebalance_turns(*one, turn, rot, device=device), _core.rebalance(*one, rot, device=device)
    np.testing.assert_allclose(a[0], b[0], rtol=1e-6)
    np.testing.assert_allclose(a[1], b[1], rtol=2e-6)
    for bad in (dict(turn=7), dict(turn=32)):    # an odd turn; fewer rows than a turn
        with pytest.raises(Exception, match="rebalance_turns"):
            _core.rebalance_turns(R, W, bad["turn"], rot, device=device)
    if device == "cuda":
        r0, w0 = _core.rebalance_turns(R, W, turn, rot, device="cpu")
        np.testing.assert_array_equal(r, r0)
        np.testing.assert_allclose(w, w0, rtol=2e-6, atol=1e-7)


def test_ramp_filter_with_named_opposite_rows(device):
    rng = np.random.default_rng(9)
    n, nd, rot = 16, 40, 27.3                    # (an axis off the middle: the rows are padded from their opposite rows)
    s = rng.standard_normal((n, nd)).astype(np.float32)
    ref = _core.ramp_filter(s, rot, device=device)
    same = _core.ramp_filter(s, rot, device=device, opposite=[(i + n // 2) % n for i in range(n)], turn=n)
    np.testing.assert_array_equal(same, ref)
    # one turn and a half, every row with its opposite row named: the rows of the first turn again
    rows = np.concatenate([s, s[:n // 2]])
    opposite = [i + n // 2 if i + n // 2 < len(rows) else i - n // 2 for i in range(len(rows))]
    out = _core.ramp_filter(rows, rot, device=device, opposite=opposite, turn=n)
    np.testing.assert_allclose(out, np.concatenate([ref, ref[:n // 2]]), rtol=1e-5, atol=1e-6)
    with pytest.raises(Exception, match="opposite"):
        _core.ramp_filter(rows, rot, device=device, opposite=opposite)


# ------------------------------------------------------------------ pipeline
NG, ND, NR = 128, 64, 24                         # grid angles, detector columns and rows
BLOBS = [(21.0, 7.0, 1.3, 0.10), (-11.0, 22.0, 1.3, 0.08), (3.0, -2.0, 2.5, 0.05), (-23.0, -9.0, 1.3, 0.09), (9.0, -24.0, 1.3, 0.07)]


def smooth_border(nr=NR, nd=ND, rows=5.0):
    edge = np.minimum(np.arange(nr), nr - 1 - np.arange(nr))
    t = np.clip((edge + 0.5) / rows, 0, 1)
    return np.repeat((0.5 - 0.5 * np.cos(np.pi * t))[:, None], nd, 1).astype(np.float32)


def blob_scan(tmp_path, per_turn, shutter=0.0, travel=15.0, turns=4.0, skip=(), gain=1.0, name="blobs", weight=None, nr=NR):
    """Gaussian blobs, the same at every height, in a helix of `per_turn` projections per turn that travels `travel`
    rows per turn: a slice is seen during nr / travel turns. Row v of a frame was recorded shutter x (v - middle) /
    (nr - 1) steps from the frame's angle. Returns the scan and the slice."""
    p = np.delete(np.arange(int(round(turns * per_turn))), list(skip))
    angles = p * (360.0 / per_turn) + 0.21 * 360 / NG
    z = p * (travel / per_turn)
    coord = np.arange(ND) - (ND - 1) / 2
    v = (np.arange(nr) - (nr - 1) / 2) / max(nr - 1, 1)
    theta = -np.deg2rad(angles[:, None] + shutter * (360.0 / per_turn) * v[None])[:, :, None]
    line = np.zeros((len(p), nr, ND))
    for x0, y0, s, a in BLOBS:
        line += a * np.sqrt(2 * np.pi) * s * np.exp(-.5 * ((coord[None, None] - (x0 * np.cos(theta) + y0 * np.sin(theta))) / s) ** 2)
    raw = np.rint(50000 * gain * np.exp(-line)).astype(np.uint16)
    scan = raw_scan(tmp_path / f"{name}_{per_turn}_{shutter}_{travel}_{len(skip)}_{gain}_{nr}.h5", raw, angles, z * .01,
                    weight=smooth_border(nr) if weight is None else weight)
    yy, xx = np.mgrid[:ND, :ND] - (ND - 1) / 2
    truth = sum(a * np.exp(-.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / s ** 2) for x0, y0, s, a in BLOBS)
    return scan, truth


def recon(scan, device, **kw):
    cfg = dict(device=device, pixel_size_m=.01, rot_center=(ND - 1) / 2, grid_size=ND, n_grid=NG, backprojector="fbp",
               luminosity_repartition=0., filters=[], block_angles=48, energy_kev=100., distance_m=.1, angle_interp="views")
    cfg.update(kw)
    return _core.SliceReconstructor(scan if isinstance(scan, list) else [scan], cfg)


def middle(r):
    lo, hi = r.info["doable"]
    return (lo + hi) // 2


def test_merged_width_includes_staggered_upper_scan(tmp_path):
    raw = np.full((NG, NR, ND), 40000, np.uint16)
    scans = [raw_scan(tmp_path / f"{x}.h5", raw, np.arange(NG) * 360 / NG,
                      shift_x=x, z_readjustment=z, x_readjustment=dx)
             for x, z, dx in ((16, 0, 0.), (0, 0, 0.), (17, 10, -.25))]
    assert recon(scans, "cpu").info["merged_width"] == ND + 18


@pytest.mark.parametrize("direction", [-1, 1])
def test_missing_frame_preserves_inferred_grid(tmp_path, device, direction):
    p = np.delete(np.arange(NG), NG // 2)
    scan = raw_scan(tmp_path / "gap.h5", np.full((len(p), NR, ND), 35000, np.uint16),
                    direction * p * (360. / NG))
    r = recon(scan, device, n_grid=0)
    assert r.info["n_grid"] == NG
    dbg = r.reconstruct(10, 11, debug=True)
    assert np.isfinite(dbg["slices"]).all()
    assert np.count_nonzero(dbg["weights"][:, 0, ND // 2]) == NG - 1


@pytest.mark.parametrize("per_turn, binning, expected", [(129, 1, 130), (130, 2, 66)])
def test_auto_fbp_grid_pairs_opposite_angles(tmp_path, device, per_turn, binning, expected):
    scan, truth = blob_scan(tmp_path, per_turn)
    r = recon(scan, device, angle_bin=binning, n_grid=0)
    assert r.info["n_grid"] == expected
    h = middle(r)
    # The coarser, binned phantom has a larger angular sampling error.
    max_error = .002 if binning == 1 else .01
    assert error(r.reconstruct(h, h + 1)[0], truth) < max_error


@pytest.mark.parametrize("interp, per_turn, shutter", [("views", NG, 0), ("views", NG + .3, .7), ("nearest", NG, 0), ("linear", NG, 0)])
def test_missing_helical_views_are_filled_at_each_slice_height(tmp_path, device, interp, per_turn, shutter):
    scan, _ = blob_scan(tmp_path, per_turn, shutter=shutter, travel=18, skip=range(220, 227))
    r = recon(scan, device, angle_interp=interp, rolling_shutter=shutter)
    chunk = r.reconstruct(19, 45)
    for h in (19, 29, 38, 44):
        np.testing.assert_allclose(chunk[h - 19], r.reconstruct(h, h + 1)[0], atol=2e-6, rtol=2e-5)


def test_rolling_shutter_uses_contributing_scan_speed(tmp_path, device):
    step = 360 / NG
    raw = np.full((NG, NR, ND), 35000, np.uint16)
    anchor = raw_scan(tmp_path / "anchor.h5", raw, np.arange(NG) * step,
                      weight=np.zeros((NR, ND), np.float32))
    donor = raw_scan(tmp_path / "reverse.h5", raw, -np.arange(NG) * step)
    kw = dict(rolling_shutter=1., angle_interp="nearest")
    separate = recon(donor, device, **kw).nearest_view_angles(20, 21)
    merged = recon([anchor, donor], device, **kw).nearest_view_angles(20, 21)
    np.testing.assert_allclose(merged, separate, atol=1e-6)


@pytest.mark.parametrize("shift", [0, 40])
def test_merged_views_keep_each_measured_angle_and_signal(tmp_path, device, shift):
    p = np.arange(NG)
    step = 360 / NG
    angles = [p * step, (p + .4) * step]
    col = np.arange(ND) - (ND - 1) / 2
    scans = []
    for i, theta in enumerate(angles):
        center = (8 + 4*i) * np.cos(np.deg2rad(theta))
        line = (.1 + .2*i) * np.exp(-.5 * ((col - center[:, None]) / 3.)**2)
        raw = np.broadcast_to(np.rint(50000 * np.exp(-line))[:, None, :], (NG, NR, ND)).astype(np.uint16)
        scans.append(raw_scan(tmp_path / f"camera{i}.h5", raw, theta, shift_x=i*shift))
    dbg = recon(scans, device).reconstruct(10, 11, debug=True)
    b = 32
    active = np.flatnonzero(dbg["weights"][:, 0].max(axis=1) > 0)
    active = active[(dbg["first_bin"] + active) % NG == b]
    np.testing.assert_allclose(np.rad2deg(dbg["angles"][0, active]), [a[b] for a in angles], atol=2e-5)
    assert len(active) == 2
    if shift:
        weights = dbg["weights"][active, 0]
        assert np.any((weights[0] > 0) & (weights[1] == 0))
        assert np.any((weights[1] > 0) & (weights[0] == 0))
        assert np.any((weights[0] > 0) & (weights[1] > 0))
    else:
        single = [recon(s, device).reconstruct(10, 11, debug=True) for s in scans]
        for j, r in enumerate(active):
            np.testing.assert_allclose(dbg["sino"][r, 0], single[j]["sino"][b, 0], atol=1e-6)
        np.testing.assert_allclose(dbg["slices"], .5*(single[0]["slices"] + single[1]["slices"]), atol=2e-6)


def test_coarse_nearest_grid_covers_the_turn(tmp_path, device):
    theta = np.arange(NG) * (360. / NG)
    raw = np.full((NG, NR, ND), 40000, np.uint16)
    scan = raw_scan(tmp_path / "coarse.h5", raw, theta)
    result = recon(scan, device, n_grid=NG // 4, angle_interp="nearest").reconstruct(10, 11, debug=True)
    assert np.all(result["weights"][:, 0, ND // 2] > 0)
    # Interior bins contain four frames from two steps below their centre to one step above.
    np.testing.assert_allclose(np.rad2deg(result["angles"][0, 1:]), theta[4::4] - .5 * 360 / NG, atol=3e-5)


def test_separated_views_use_their_own_detector_fan(tmp_path, device):
    theta = np.arange(NG) * (360. / NG)
    rng = np.random.default_rng(44)
    scans = []
    shifts = [0, 40]
    for shift in shifts:
        raw = np.broadcast_to(rng.integers(30000, 45000, (NG, 1, ND), dtype=np.uint16), (NG, NR, ND))
        scans.append(raw_scan(tmp_path / f"fan{shift}.h5", raw, theta, shift_x=shift))
    k = 1e-3
    dbg = recon(scans, device, fan_per_column=k, bp_interp="linear", bp_oversample=1, clip_outer_circle=False).reconstruct(10, 11, debug=True)
    # Each camera records a different direction at the same merged column.
    signal, weights = dbg["sino"].copy(), dbg["weights"].copy()
    for i, shift in enumerate(shifts):
        group = slice(i * NG, (i + 1) * NG)
        for c in range(signal.shape[-1]):
            offset = k * (c - shift - (ND - 1) / 2) * NG / (2 * np.pi)
            for data in (signal, weights):
                data[group, 0, c] = np.interp(np.arange(NG) - offset, np.arange(NG), data[group, 0, c], period=NG)
    rot = (ND - 1) / 2
    signal, weights = _core.rebalance_turns(signal, weights, NG, rot, device=device)
    opposite = np.tile((np.arange(NG) + NG // 2) % NG, 2) + np.repeat([0, NG], NG)
    expected = _core.ramp_filter(signal[:, 0], rot, opposite=opposite.tolist(), turn=NG, device=device) * weights[:, 0]
    np.testing.assert_allclose(dbg["filtered"][0], expected, atol=2e-7)
    image = vc_tomography.backproject(expected, -dbg["angles"][0], ny=ND, nx=ND, rot_center=rot,
                                      scale=1., clip_outer_circle=False, interp=0, device=device)
    np.testing.assert_allclose(dbg["slices"][0], image, atol=2e-6)


@pytest.mark.parametrize("sense", [-1, 1])
def test_offset_fan_matches_parallel_ramp_and_image(tmp_path, device, sense):
    # Every column differs by an integer number of exposure periods, giving an exact parallel reference.
    p, c = np.arange(NG)[:, None], np.arange(ND)
    rot = 45.25
    phase = 2 * np.pi * p / NG
    line = .3 * np.exp(-.5 * ((c - rot - 18 * np.cos(phase) - 7 * np.sin(phase)) / 3) ** 2)
    parallel = np.rint(50000 * np.exp(-line)).astype(np.uint16)
    shifts = sense * (2 * c - (ND - 1))
    measured = parallel[(p + shifts) % NG, c]
    def run(name, data, fan):
        raw = np.broadcast_to(data[:, None, :], (NG, NR, ND))
        sc = raw_scan(tmp_path / name, raw, np.arange(NG) * 360 / NG)
        return recon(sc, device, rot_center=rot, fan_per_column=fan).reconstruct(10, 11, debug=True)
    ref = run("parallel.h5", parallel, 0.)
    got = run("fan.h5", measured, sense * 4 * np.pi / NG)
    np.testing.assert_allclose(got["filtered"], ref["filtered"], atol=1e-7)
    np.testing.assert_allclose(got["slices"], ref["slices"], atol=1e-6)


def test_two_frames_of_one_scan_in_same_bin(tmp_path, device):
    positions = np.insert(np.arange(NG, dtype=float), 33, 32.2)
    raw = np.full((len(positions), NR, ND), 40000, np.uint16)
    raw[33] = 30000
    scan = raw_scan(tmp_path / "extra.h5", raw, positions * (360 / NG))
    dbg = recon(scan, device).reconstruct(10, 11, debug=True)
    b = (np.arange(len(dbg["weights"])) + dbg["first_bin"]) % NG
    rows = (dbg["weights"][:, 0, ND // 2] > 0) & (b == 32)
    np.testing.assert_allclose(np.rad2deg(dbg["angles"][0, rows]), positions[32:34] * (360 / NG), atol=2e-5)
    np.testing.assert_allclose(dbg["sino"][rows, 0, ND // 2], -np.log([.8, .6]), atol=1e-6)


def test_separate_views_share_luminosity_only_with_joint_support(tmp_path, device):
    p = np.arange(NG)
    keep = p != 37
    raw = np.full((NG, NR, ND), 40000, np.uint16)
    a = raw_scan(tmp_path / "a.h5", raw[keep], p[keep] * (360 / NG))
    b = raw_scan(tmp_path / "b.h5", raw // 2, (p + .2) * (360 / NG))
    dbg = recon([a, b], device, luminosity_repartition=100.).reconstruct(10, 11, debug=True)
    values = dbg["sino"][:, 0, ND // 2]
    bins = (np.arange(len(values)) + dbg["first_bin"]) % NG
    support = dbg["weights"][:, 0, ND // 2] > 0
    np.testing.assert_allclose(values[support & (bins == 32)], [-np.log(.8)] * 2, atol=1e-5)
    np.testing.assert_allclose(values[support & (bins == 37)], [-np.log(.4)], atol=1e-5)


def error(sl, truth):
    return float(np.abs(sl - truth).max())


def test_views_are_the_bins_when_the_turns_agree(tmp_path, device):
    """a whole number of projections per turn and no shutter: the views a turn apart are at one angle, and a row per
    view gives what a row per grid angle gives"""
    scan, truth = blob_scan(tmp_path, NG)
    v, n = recon(scan, device), recon(scan, device, angle_interp="nearest")
    assert v.info["angle_interp"] == "views" and n.info["angle_interp"] == "nearest"
    h = middle(v)
    a, b = v.reconstruct(h, h + 3, debug=True), n.reconstruct(h, h + 3, debug=True)
    np.testing.assert_allclose(a["slices"], b["slices"], atol=3e-7)
    assert error(a["slices"][0], truth) < 4e-4
    # the rows: the bins the chunk's projections span (a slice is seen during 24 / 15 turns), each at its bin's angle
    rows = a["sino"].shape[0]
    assert b["sino"].shape[0] == NG and NG * 1.5 < rows < NG * 1.8 and a["filtered"].shape == (3, rows, ND)
    assert a["angles"].shape == (3, rows) and b["first_bin"] == 0
    bins = a["first_bin"] + np.arange(rows)
    np.testing.assert_allclose(np.exp(1j * a["angles"][1]), np.exp(1j * (bins + 0.21) * 2 * np.pi / NG), atol=2e-5)
    # ... holding what the bin of one turn holds, wherever one view alone is in it, and sharing its weight elsewhere
    w = a["weights"][:, 1, ND // 2]
    one = np.array([np.count_nonzero(w[bins % NG == q] > 1e-6) == 1 for q in bins % NG]) & (w > 1e-6)
    assert one.sum() > NG // 4 and (~one & (w > 1e-6)).sum() > NG // 2
    np.testing.assert_allclose(a["sino"][one, 1], b["sino"][bins[one] % NG, 1], atol=1e-6)
    np.testing.assert_allclose(np.bincount(bins % NG, a["wbal"][:, 1, ND // 2 + 3], NG) + np.bincount((bins + NG // 2) % NG, a["wbal"][:, 1, ND // 2 - 3], NG), 1, rtol=1e-5)
    # no dependence on the chunk
    single = np.concatenate([v.reconstruct(k, k + 1) for k in range(h, h + 3)])
    np.testing.assert_allclose(a["slices"], single, atol=2e-6, rtol=2e-5)
    if device == "cuda":
        np.testing.assert_allclose(a["slices"], recon(scan, "cpu").reconstruct(h, h + 3), atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize("per_turn, shutter", [(NG + 0.4, 0.0), (NG, -0.6), (NG + 0.27, 0.72)])
def test_views_a_turn_apart_keep_their_angles(tmp_path, device, per_turn, shutter):
    """a turn that is not a whole number of steps, or rows read one after another: the two views of a slice in one
    bin were recorded at different angles (here 0.4 to 0.8 of a step), which one row at their mean blurs"""
    aligned, truth = blob_scan(tmp_path, NG)
    best = error(recon(aligned, device).reconstruct(middle(recon(aligned, device)), middle(recon(aligned, device)) + 1)[0], truth)
    scan, truth = blob_scan(tmp_path, per_turn, shutter)
    err = {}
    for kind in ("nearest", "views"):
        r = recon(scan, device, angle_interp=kind, rolling_shutter=shutter)
        h = middle(r)
        chunk = r.reconstruct(h, h + 2)
        err[kind] = error(chunk[0], truth)
        np.testing.assert_allclose(chunk, np.concatenate([r.reconstruct(k, k + 1) for k in (h, h + 1)]), atol=2e-6, rtol=2e-5)
    assert err["nearest"] > 2 * best, (err, best)                 # the blur of the mean angle
    assert err["views"] < 1.3 * best and err["views"] < 0.5 * err["nearest"], (err, best)
    if device == "cuda":
        r = recon(scan, "cpu", rolling_shutter=shutter)
        np.testing.assert_allclose(chunk, r.reconstruct(h, h + 2), atol=2e-6, rtol=2e-4)


def test_views_with_the_other_corrections(tmp_path, device):
    scan, truth = blob_scan(tmp_path, NG + 0.4)
    base = recon(scan, device)
    h = middle(base)
    plain = base.reconstruct(h, h + 1)[0]
    # projections that are missing: where another turn records their angle it takes over, elsewhere the angle is
    # filled from its neighbours, as an empty bin is (with the turns at one angle, to the same slice)
    for per_turn in (NG, NG + 0.4):
        for skip in ((250,), tuple(range(200, 215)), tuple(range(60, 400, 37))):
            holes, _ = blob_scan(tmp_path, per_turn, skip=skip)
            r, n = recon(holes, device), recon(holes, device, angle_interp="nearest")
            sl, ref = r.reconstruct(middle(r), middle(r) + 1)[0], n.reconstruct(middle(r), middle(r) + 1)[0]
            assert np.isfinite(sl).all()
            if per_turn == NG:
                np.testing.assert_allclose(sl, ref, atol=5e-7)
                # (in a chunk of several slices the sinogram also has rows of projections that do not see the
                # slice: the angle is filled from the views that do)
                mid = middle(r) - 2
                np.testing.assert_allclose(r.reconstruct(mid, mid + 5)[2], n.reconstruct(mid, mid + 5)[2], atol=5e-7)
            else:
                assert error(sl, truth) < 0.9 * error(ref, truth), (skip, error(sl, truth), error(ref, truth))
    # the exposure arc is not deconvolved with a row per view
    arc = recon(scan, device, exposure_arc=0.9)
    assert arc.info["exposure_arc_bins"] == 0 and abs(recon(scan, device, exposure_arc=0.9, angle_interp="nearest").info["exposure_arc_bins"] - 0.9) < 0.01
    np.testing.assert_array_equal(arc.reconstruct(h, h + 1)[0], plain)
    # a phase filter with context rows, the band-dependent weights
    for kw in (dict(filters=[{"type": "paganin", "delta_beta": 50.}], pixel_size_m=1e-5),
               dict(sharpness_weighting="0:0:0:0:1.5:0", sharp_band="0.15:0.30")):
        r = recon(scan, device, **kw)
        chunk = r.reconstruct(h, h + 3)
        assert np.isfinite(chunk).all()
        scale = 1.0 / np.abs(chunk).max()
        np.testing.assert_allclose(chunk * scale, np.concatenate([r.reconstruct(k, k + 1) for k in range(h, h + 3)]) * scale, atol=2e-5)
        assert np.abs(chunk[0] * scale - plain / np.abs(plain).max()).max() > 1e-4 or "sharpness_weighting" in kw
        if device == "cuda":
            np.testing.assert_allclose(chunk * scale, recon(scan, "cpu", **kw).reconstruct(h, h + 3) * scale, atol=5e-5)
    # two scans (the luminosity window's context rows)
    companion, _ = blob_scan(tmp_path, NG + 0.4, gain=0.9)
    r = recon([scan, companion], device, luminosity_repartition=100.)
    chunk = r.reconstruct(h, h + 2)
    np.testing.assert_allclose(chunk, np.concatenate([r.reconstruct(k, k + 1) for k in (h, h + 1)]), atol=2e-6, rtol=2e-5)
    main, _ = blob_scan(tmp_path, NG)             # (the turns at one angle: what a row per grid angle gives)
    other, _ = blob_scan(tmp_path, NG, gain=0.9)
    pair = [recon([main, other], device, luminosity_repartition=100., angle_interp=kind) for kind in ("views", "nearest")]
    np.testing.assert_allclose(pair[0].reconstruct(h, h + 1), pair[1].reconstruct(h, h + 1), atol=5e-7)
    # the backprojectors that take one row per grid angle, and the modes that splat, keep theirs
    assert recon(scan, device, backprojector="sirt", tomo_params={"num_iter": "1"}).info["angle_interp"] == "nearest"
    assert recon(scan, device, backprojector="ghbp").info["angle_interp"] == "linear"
    assert recon(scan, device, legacy_reference=True).info["angle_interp"] == "linear"
    assert recon(scan, device, angle_interp="nearest").info["angle_interp"] == "nearest"
    # a detector many times taller than the travel per turn: more turns of rows than the sinogram takes
    many, _ = blob_scan(tmp_path, NG, travel=1.0, turns=22.0)
    r = recon(many, device)
    with pytest.raises(Exception, match="views"):
        r.reconstruct(middle(r), middle(r) + 1)
    assert np.isfinite(recon(many, device, angle_interp="nearest").reconstruct(middle(r), middle(r) + 1)).all()


@pytest.mark.parametrize("fan", [0., -3e-4])
def test_views_in_a_band(tmp_path, device, fan):
    """the band reconstruction samples the slices of a row per view"""
    scan, _ = blob_scan(tmp_path, NG + 0.4)
    r = recon(scan, device, fan_per_column=fan)
    h = middle(r)
    vol = r.reconstruct(h, h + 2)
    np.testing.assert_allclose(vol, np.concatenate([r.reconstruct(z, z + 1) for z in (h, h + 1)]), atol=2e-6)
    yy, xx = np.mgrid[10:54:3, 10:54:3]
    y, x = yy.ravel().astype(np.float32), xx.ravel().astype(np.float32)
    zlo = np.full(len(y), h, np.int32)
    band = _core.BandSampler(zlo, np.zeros(len(y), np.float32), y, x, ND, device=device)
    r.reconstruct_band(h, h + 2, band)
    np.testing.assert_allclose(band.values(), vol[0][yy.ravel(), xx.ravel()], atol=2e-6, rtol=2e-5)
    if device != "cuda":
        return
    # a sweep of filter chains shares the gridding and the weights
    chains = [[{"type": "paganin", "delta_beta": 50.}], [{"type": "paganin", "delta_beta": 200.}]]
    kw = dict(pixel_size_m=1e-5, fan_per_column=fan)
    sweep = _core.BandSampler(zlo, np.zeros(len(y), np.float32), y, x, ND, device=device, n_sets=2)
    recon(scan, device, filters=chains[0], **kw).reconstruct_band(h, h + 2, sweep, sweep=chains)
    for k, chain in enumerate(chains):
        ref = recon(scan, device, filters=chain, **kw).reconstruct(h, h + 2)[0][yy.ravel(), xx.ravel()]
        np.testing.assert_allclose(sweep.values(k), ref, atol=2e-5 * np.abs(ref).max(), rtol=2e-4)
