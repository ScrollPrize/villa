"""Measured helical sinograms, separate initialization and normalized SIRT updates."""
import numpy as np
import pytest

import vc_tomography
from vc_tomography import _core

from helpers import raw_scan, s3_server


@pytest.mark.parametrize("projector", ["sf", "chord"])
@pytest.mark.parametrize("weighting", ["mask", "confidence"])
def test_sirt_explicit_matrix(device, projector, weighting):
    n, nd, rot = 9, 14, 6.8
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False).astype(np.float32)
    basis = np.eye(n * n, dtype=np.float32).reshape(-1, n, n)
    A = np.stack([_core.chord_project(x, angles, nd, rot, projector=projector).ravel()
                  for x in basis], axis=1).astype(np.float64)
    rng = np.random.default_rng(7)
    b = rng.random((len(angles), nd)).astype(np.float32)
    weights = rng.random(b.shape).astype(np.float32)
    weights[weights < .3] = 0
    q = weights.ravel() if weighting == "confidence" else (weights.ravel() > 0).astype(float)
    rows, cols = A.sum(1), A.T @ q
    x = np.full(n * n, .02)
    for _ in range(3):
        residual = np.divide(q * (b.ravel() - A @ x), rows, out=np.zeros_like(rows), where=rows > 0)
        x += .8 * np.divide(A.T @ residual, cols, out=np.zeros_like(cols), where=cols > 0)
    actual = _core.tomo_reconstruct(b, weights, angles, n, rot, "sirt",
                                   {"num_iter": "3", "init_value": ".02", "relax": ".8",
                                    "projector": projector, "weighting": weighting}, device=device)
    np.testing.assert_allclose(actual.ravel(), x, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("init", ["constant", "gridrec"])
def test_unmeasured_values_never_enter_solver_or_initialization(device, init):
    n, nd = 17, 24
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False).astype(np.float32)
    rows = np.random.default_rng(2).random((len(angles), nd)).astype(np.float32)
    weights = np.ones_like(rows)
    weights[3:6] = 0
    weights[:, :3] = 0
    corrupt = rows.copy()
    corrupt[weights == 0] = np.nan
    run = lambda b: _core.tomo_reconstruct(b, weights, angles, n, 11.5, "sirt",
                                          {"num_iter": "5", "init": init}, device=device)
    # CUDA gridrec already uses atomic Fourier gridding: repeated identical inputs
    # differ at float roundoff. Check that scale before testing excluded values.
    expected = run(rows)
    np.testing.assert_allclose(expected, run(rows), atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(expected, run(corrupt), atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("params", [{"relax": v} for v in ("0", "-1", "2", "3", "nan", "inf")] +
                         [{"num_iter": v} for v in ("-1", "1.5", "nan", "inf", "1e30")] +
                         [{"init_value": "nan"}, {"norm": "len2"}])
def test_invalid_sirt_parameters(params):
    with pytest.raises(Exception):
        _core.tomo_reconstruct(np.ones((4, 8), np.float32), None, np.zeros(4, np.float32), 7, 3.5, "sirt", params)


def helical_scan(tmp_path, *, corrupt=False, holes=False, row_pattern=False, gain=1., url=None, pitch=.06, files=1):
    """Analytic 3D Gaussian with linearly varying z amplitude, fractional z/x/angle positions.

    Raw HDF5 is written in the detector format consumed by the existing RawReader (url: tmp_path's remote location,
    which the reader then reads the file from). pitch: rows a projection rises; files: raw_scan's.
    """
    nr, nd, ngrid = 12, 24, 64
    p = np.arange(193)
    angles = p * (360 / ngrid) + (0 if row_pattern else .17 * 360 / ngrid)
    z = p * pitch
    if holes:
        keep = ~np.isin(p % ngrid, [13, 14, 15, 16])
        angles, z = angles[keep], z[keep]
    theta = -np.deg2rad(angles)
    horizontal = 0 if row_pattern else .3
    coord = np.arange(nd) + horizontal - 11.5
    offset = 2 * np.cos(theta) - np.sin(theta)
    line = .1 * np.sqrt(2 * np.pi) * 2 * np.exp(-.5 * ((coord[None] - offset[:, None]) / 2) ** 2)
    line = line[:, None, :] * (1 + .03 * (z[:, None, None] + np.arange(nr)[None, :, None]))
    raw = np.rint(50000 * gain * np.exp(-line)).astype(np.uint16)
    weight = np.ones((nr, nd), np.float32)
    if row_pattern:
        raw[:] = np.where(np.arange(nr)[None, :, None] % 2, 5000, 40000)
    else:
        weight[:, 5] = 0
        if corrupt:
            raw[:, :, 5] = 0
    name = f"scan_{corrupt}_{holes}_{row_pattern}_{gain}_{pitch}_{files}.h5"
    scan = raw_scan(tmp_path / name, raw, angles, z * .01, x_readjustment=-horizontal, weight=weight,
                    location=url and f"{url}/{name}", files=files)
    return scan, angles, z, raw


def recon(scan, device, **kw):
    cfg = dict(device=device, pixel_size_m=.01, rot_center=11.5, grid_size=17, n_grid=64,
               backprojector="sirt", tomo_params={"num_iter": "10", "init": "gridrec"},
               luminosity_repartition=0., filters=[], block_angles=16, energy_kev=100., distance_m=.1)
    cfg.update(kw)
    return _core.SliceReconstructor(scan if isinstance(scan, list) else [scan], cfg)


@pytest.mark.parametrize("filters", [[], [{"type": "paganin", "delta_beta": 1000.}]])
def test_helical_mask_and_chunk_invariance(tmp_path, device, filters):
    scan, *_ = helical_scan(tmp_path, holes=True)
    altered, *_ = helical_scan(tmp_path, holes=True, corrupt=True)
    # Micrometre pixels make this a nontrivial Paganin kernel (six context rows).
    kw = dict(filters=filters, pixel_size_m=1e-5 if filters else .01)
    units = kw["pixel_size_m"] * 100
    r = recon(scan, device, **kw)
    chunk = r.reconstruct(7, 10, debug=True)
    individual = [r.reconstruct(h, h + 1, debug=True) for h in range(7, 10)]
    np.testing.assert_allclose(chunk["slices"] * units, np.concatenate([s["slices"] for s in individual]) * units, atol=2e-6, rtol=2e-5)
    np.testing.assert_allclose(chunk["sino"], np.concatenate([s["sino"] for s in individual], axis=1), atol=2e-6)
    np.testing.assert_allclose(chunk["slices"] * units, recon(altered, device, **kw).reconstruct(7, 10) * units, atol=1e-7)
    # Gridding cannot bridge these missing bins. Gridrec fills its own copy only.
    assert np.all(chunk["weights"][14:17] == 0)
    np.testing.assert_array_equal(chunk["wbal"], chunk["weights"])
    np.testing.assert_allclose(chunk["filtered"], chunk["sino"].transpose(1, 0, 2), atol=0)
    if device == "cuda":
        cpu = recon(scan, "cpu", **kw).reconstruct(7, 10, debug=True)
        np.testing.assert_allclose(chunk["slices"] * units, cpu["slices"] * units, atol=2e-6, rtol=2e-4)


def test_next_chunk_read_ahead(tmp_path, device):
    # reading the next chunk in the background (reusing the rows it shares with this one) changes nothing
    scan, *_ = helical_scan(tmp_path)
    kw = dict(backprojector="fbp", filters=[{"type": "paganin", "delta_beta": 1000.}], pixel_size_m=1e-5)
    r = recon(scan, device, **kw)
    plain = [r.reconstruct(h, h + 1) for h in (7, 8, 9)]
    r = recon(scan, device, **kw)
    ahead = [r.reconstruct(h, h + 1, next=(h + 1, h + 2) if h < 9 else None) for h in (7, 8, 9)]
    np.testing.assert_array_equal(np.concatenate(ahead), np.concatenate(plain))
    assert np.abs(plain[1]).max() > 0
    del r
    vc_tomography.release_pinned_memory()


def test_next_chunk_read_ahead_over_budget(tmp_path, device):
    """a read-ahead that would take the raw windows' page-locked memory (this chunk's and the next's) above
    read_ahead_gb is not made: the next chunk is read when its turn comes, and the slices are the same
    (ReconConfig::read_ahead_gb)"""
    if device != "cuda":
        pytest.skip("only the CUDA path reads the next chunk ahead")
    scan, *_ = helical_scan(tmp_path)
    kw = dict(backprojector="fbp", filters=[{"type": "paganin", "delta_beta": 1000.}], pixel_size_m=1e-5)
    r = recon(scan, device, **kw)
    plain = np.concatenate([r.reconstruct(h, h + 1) for h in (7, 8, 9)])
    del r
    for budget, taken in ((None, "stat_read_ahead"), (1e3, "stat_read_ahead"), (0.0, "stat_read_ahead_skipped")):
        r = recon(scan, device, **kw) if budget is None else recon(scan, device, read_ahead_gb=budget, **kw)
        got = [r.reconstruct(h, h + 1, next=(h + 1, h + 2) if h < 9 else None, timing=True) for h in (7, 8, 9)]
        assert [sorted(k for k in g["seconds"] if k.startswith("stat_read_ahead")) for g in got] == [[taken], [taken], []], budget
        np.testing.assert_array_equal(np.concatenate([g["slices"] for g in got]), plain)
        del r
    vc_tomography.release_pinned_memory()


def test_overlap_reused_without_read_ahead(tmp_path, device):
    """a chunk read when its turn comes, right after the chunk whose raw windows are held, takes the rows both share
    from those (moved in place) and reads only its new rows; the slices are those of the read-ahead and of chunks
    read whole (chunks of the same height, a shorter one and a taller one after it)."""
    if device != "cuda":
        pytest.skip("only the CUDA path holds the raw windows")
    vc_tomography.set_stream_directory("")
    with s3_server(tmp_path) as url:
        for where, kw in ((None, dict(filters=[{"type": "paganin", "delta_beta": 1000.}], pixel_size_m=1e-5)),
                          (url, dict(filters=[]))):
            scan, *_ = helical_scan(tmp_path, url=where)
            kw["backprojector"] = "fbp"
            chunks = [(5, 7), (7, 9), (9, 10), (10, 12)]
            following = lambda i: chunks[i + 1] if i + 1 < len(chunks) else None
            r = recon(scan, device, **kw)
            before = vc_tomography.remote_counts()["bytes"]
            whole = {c: r.reconstruct(*c, timing=True) for c in reversed(chunks)}   # (none follows the one held)
            whole_bytes = vc_tomography.remote_counts()["bytes"] - before
            assert all(g["seconds"].get("stat_overlap_reused", 0) == 0 for g in whole.values())
            whole = np.concatenate([whole[c]["slices"] for c in chunks])
            assert np.abs(whole).max() > 0
            r = recon(scan, device, **kw)
            ahead = [r.reconstruct(*c, next=following(i)) for i, c in enumerate(chunks)]
            np.testing.assert_array_equal(np.concatenate(ahead), whole)
            for budget in (None, 0.0):   # (the default: no read-ahead asked for)
                r = recon(scan, device, **kw) if budget is None else recon(scan, device, read_ahead_gb=budget, **kw)
                before = vc_tomography.remote_counts()["bytes"]
                got = [r.reconstruct(*c, next=following(i) if budget is not None else None, timing=True) for i, c in enumerate(chunks)]
                reused_bytes = vc_tomography.remote_counts()["bytes"] - before
                np.testing.assert_array_equal(np.concatenate([g["slices"] for g in got]), whole)
                reused = [g["seconds"].get("stat_overlap_reused", 0) for g in got]
                assert reused[0] == 0 and reused[1] > 0 and reused[2] > 0, (where, budget, reused)
                if where:
                    assert 0 < reused_bytes < whole_bytes, (reused_bytes, whole_bytes)
            del r
    vc_tomography.set_stream_directory("")
    vc_tomography.release_pinned_memory()


def test_new_rows_read_ahead(tmp_path, device, monkeypatch):
    """with read_ahead_gb too small for the next chunk's raw windows besides this one's, only the next chunk's rows
    this one does not hold are read ahead (start_prefetch_rows), if they fit; the slices are those of chunks read
    whole. Remote reads also in one stream (VC_TOMOGRAPHY_READ_STREAMS=1, the former single call). (The bytes
    requested differ with the grouping of the reads: nearby ranges of a file are coalesced into one request.)"""
    if device != "cuda":
        pytest.skip("only the CUDA path reads ahead")
    vc_tomography.set_stream_directory("")
    with s3_server(tmp_path) as url:
        for where, kw in ((None, dict(filters=[{"type": "paganin", "delta_beta": 1000.}], pixel_size_m=1e-5)),
                          (url, dict(filters=[]))):
            scan, *_ = helical_scan(tmp_path, url=where)
            kw["backprojector"] = "fbp"
            chunks = [(5, 7), (7, 9), (9, 11), (11, 12), (12, 14)]
            following = lambda i: chunks[i + 1] if i + 1 < len(chunks) else None
            r = recon(scan, device, **kw)
            whole = {c: r.reconstruct(*c) for c in reversed(chunks)}   # (none follows the one held)
            whole = np.concatenate([whole[c] for c in chunks])
            assert np.abs(whole).max() > 0
            del r

            def run(budget):
                r = recon(scan, device, read_ahead_gb=budget, **kw)
                return [r.reconstruct(*c, next=following(i), timing=True) for i, c in enumerate(chunks)]

            reused = run(0.0)   # (nothing fits: the overlap is reused when each chunk's turn comes)
            assert all(g["seconds"].get("stat_rows_ahead", 0) == 0 for g in reused)
            np.testing.assert_array_equal(np.concatenate([g["slices"] for g in reused]), whole)
            seen = set()
            for budget in np.geomspace(1e-6, 1e-2, 41):
                got = run(float(budget))
                np.testing.assert_array_equal(np.concatenate([g["slices"] for g in got]), whole, err_msg=str(budget))
                stats = [g["seconds"] for g in got]
                rows = [st.get("stat_rows_ahead", 0) > 0 for st in stats]
                assert not rows[0]
                for i in range(1, len(stats)):   # (each chunk's read-ahead: decided by the one before)
                    assert rows[i] == ("stat_read_ahead_skipped" in stats[i - 1] and "stat_rows_ahead_skipped" not in stats[i]), (i, stats)
                if any(rows):
                    if where and "rows" not in seen:
                        monkeypatch.setenv("VC_TOMOGRAPHY_READ_STREAMS", "1")
                        one = run(float(budget))
                        monkeypatch.delenv("VC_TOMOGRAPHY_READ_STREAMS")
                        np.testing.assert_array_equal(np.concatenate([g["slices"] for g in one]), whole)
                    seen.add("rows")
                if any("stat_read_ahead" in st for st in stats):
                    seen.add("whole")
            assert seen == {"rows", "whole"}, (where, seen)   # (budgets with new rows ahead, and with whole windows)
    vc_tomography.set_stream_directory("")
    vc_tomography.release_pinned_memory()


def test_isolated_chunk_pins_its_own_windows(tmp_path, device):
    """a chunk that no other follows asks page-locked memory for its own raw windows alone; one with a next chunk for
    the most projections any chunk of its height has (the read-ahead's buffers swap)"""
    if device != "cuda":
        pytest.skip("only the CUDA path holds the raw windows")
    scan, *_ = helical_scan(tmp_path)
    r = recon(scan, device, backprojector="fbp")
    lo, hi = r.info["doable"]
    asked = []
    for h in reversed(range(lo, hi - 1)):   # (descending: no chunk is the one read ahead before it)
        alone = r.reconstruct(h, h + 1, timing=True)["seconds"]["stat_pinned_raw_gb"]
        ahead = r.reconstruct(h, h + 1, next=(h + 1, h + 2), timing=True)["seconds"]["stat_pinned_raw_gb"]
        asked.append((alone, ahead))
    assert all(0 < a <= b for a, b in asked) and any(a < b for a, b in asked), asked
    del r
    vc_tomography.release_pinned_memory()


def test_stream_plan_holds_at_most_max_held(tmp_path, device):
    """the frame files a stream plan holds take at most max_held bytes of the stream directory at once, also where
    the next chunk is read ahead (CUDA: a file is fetched while the chunk before its first one computes, and let go
    after its last): a helix in eight remote files, two chunks at its bottom then two at its top (which read other
    files), limits of one file to all of those worth holding"""
    vc_tomography.set_stream_directory("")
    with s3_server(tmp_path) as url:
        scan, *_ = helical_scan(tmp_path, url=url, pitch=.125, files=8)
        size = max(f.stat().st_size for f in tmp_path.glob("scan_*.h5"))
        r = recon(scan, device, backprojector="fbp")
        lo, hi = r.info["doable"]
        assert hi - lo >= 8, (lo, hi)
        chunks = [(lo, lo + 1), (lo + 1, lo + 2), (hi - 2, hi - 1), (hi - 1, hi)]
        following = lambda i: chunks[i + 1] if i + 1 < len(chunks) else None
        wanted = r.plan(chunks)["wanted_files"]
        assert wanted >= 4, wanted
        held = []
        for k in range(1, wanted + 1):
            vc_tomography.set_stream_directory(str(tmp_path / f"stream{k}"))   # (held_peak counts from here)
            plan = r.plan(chunks, max_held=k * size)
            assert plan["peak_bytes"] <= k * size, (k, plan)
            for i, c in enumerate(chunks):
                r.reconstruct(*c, next=following(i))
            counts = vc_tomography.remote_counts()
            assert counts["held_peak"] <= k * size and counts["held_bytes"] == 0, (k, size, plan, counts)
            held.append(plan["files"])
            vc_tomography.set_stream_directory("")
        assert held[-1] == wanted, held
        # On CUDA the plan counts the files the read-ahead fetches while the chunk before theirs computes: the bottom
        # chunks' and the top chunks' at once. (The peak measured above cannot show it alone: these small chunks
        # compute before the next chunk's files have arrived.)
        if device == "cuda":
            cpu = recon(scan, "cpu", backprojector="fbp")
            assert r.plan(chunks)["peak_bytes"] > cpu.plan(chunks)["peak_bytes"]
            cpu.plan([])   # (the scan's reader is shared: its files are let go)
            r.plan([])
            del cpu
        del r
    vc_tomography.release_pinned_memory()


def test_log_before_fractional_vertical_rebinning(tmp_path, device):
    scan, angles, z, raw = helical_scan(tmp_path, row_pattern=True)
    h = 7
    actual = recon(scan, device, z_interp="linear").reconstruct(h, h + 1, debug=True)   # (kernels: test_resolution)
    expected = []
    for a in range(64):
        values = []
        for i in np.flatnonzero(np.arange(len(z)) % 64 == a):
            pos = h - np.float32(z[i])
            lo = int(np.floor(pos))
            f = pos - lo
            if lo < 0 or lo >= 12 or (f > 0 and lo + 1 >= 12):
                continue
            p0 = -np.log(raw[i, lo, 10] / 50000.)
            p1 = -np.log(raw[i, min(lo + 1, 11), 10] / 50000.)
            values.append((1 - f) * p0 + f * p1)
        expected.append(np.mean(values))
    np.testing.assert_allclose(actual["sino"][:, 0, 10], expected, atol=3e-6)


def test_helical_analytic_phantom(tmp_path, device):
    scan, *_ = helical_scan(tmp_path)
    h = 7
    result = recon(scan, device, tomo_params={"num_iter": "60"}).reconstruct(h, h + 1)[0]
    yy, xx = np.mgrid[:17, :17] - 8
    truth = .1 * (1 + .03 * h) * np.exp(-.5 * ((xx - 2) ** 2 + (yy + 1) ** 2) / 4)
    mask = xx ** 2 + yy ** 2 < 6 ** 2
    relative_error = np.linalg.norm((result - truth)[mask]) / np.linalg.norm(truth[mask])
    assert relative_error < .12, relative_error


@pytest.mark.parametrize("filters", [[], [{"type": "paganin", "delta_beta": 1000.}]])
def test_iterative_luminosity_has_full_context(tmp_path, device, filters):
    scan, *_ = helical_scan(tmp_path)
    companion, *_ = helical_scan(tmp_path, gain=.9)
    r = recon([scan, companion], device, luminosity_repartition=100., filters=filters, pixel_size_m=1e-5)
    assert r.info["margin"] >= 12
    chunk = r.reconstruct(7, 10, debug=True)
    single = [r.reconstruct(h, h + 1, debug=True) for h in range(7, 10)]
    np.testing.assert_allclose(chunk["slices"] * .001, np.concatenate([s["slices"] for s in single]) * .001, atol=2e-6, rtol=2e-5)
    np.testing.assert_allclose(chunk["sino"], np.concatenate([s["sino"] for s in single], axis=1), atol=2e-6)


def test_sirt_from_a_given_start(device):
    """init=fbp: the iterations start from the image given (the pipeline's FBP of the slice in a reconstruction)"""
    n, nd, rot = 9, 14, 6.8
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False).astype(np.float32)
    basis = np.eye(n * n, dtype=np.float32).reshape(-1, n, n)
    A = np.stack([_core.chord_project(x, angles, nd, rot, projector="sf").ravel() for x in basis], axis=1).astype(np.float64)
    rng = np.random.default_rng(11)
    b = rng.random((len(angles), nd)).astype(np.float32)
    start = rng.random((n, n)).astype(np.float32)
    run = lambda it, **kw: _core.tomo_reconstruct(b, None, angles, n, rot, "sirt", {"num_iter": str(it), "init": "fbp"}, device=device, **kw)
    np.testing.assert_array_equal(run(0, start=start), start)
    rows, cols = A.sum(1), A.sum(0)
    x = start.astype(np.float64).ravel()
    for _ in range(3):
        residual = np.divide(b.ravel() - A @ x, rows, out=np.zeros_like(rows), where=rows > 0)
        x += np.divide(A.T @ residual, cols, out=np.zeros_like(cols), where=cols > 0)
    np.testing.assert_allclose(run(3, start=start).ravel(), x, atol=3e-6, rtol=3e-5)
    with pytest.raises(Exception, match="no start"):
        run(1)
    for bad in ({"init": "gridrec", "init_divergence": "on"}, {"init": "fbp", "init_divergence": "yes"}, {"init": "ramp"}):
        with pytest.raises(Exception):
            _core.tomo_reconstruct(b, None, angles, n, rot, "sirt", bad, device=device, start=start)


@pytest.mark.parametrize("method", ["sirt", "mlem"])
def test_whole_slice_method_starts_from_the_pipelines_fbp(tmp_path, device, method):
    """init=fbp in a reconstruction: before any iteration the slice is the exact FBP's of the same rows (a copy mended
    and balanced as backprojector fbp's), with a parallel beam, or with the beam's divergence when asked"""
    scan = lambda: helical_scan(tmp_path)[0]
    slices = lambda **kw: np.asarray(recon(scan(), device, **kw).reconstruct(7, 9))
    start = lambda it=0, **more: dict(backprojector=method, tomo_params=dict({"num_iter": str(it), "init": "fbp"}, **more))
    fbp = slices(backprojector="fbp", tomo_params={})
    assert fbp.max() > 0.1
    # (what is left: the two griddings, measured pixels with the column kernel against the exact delay at 0.3 px,
    # and the unmeasured column 5; the gridrec start is 2.8e-3 from FBP here)
    assert np.abs(slices(**start()) - fbp).max() < 1.5e-3
    moved = slices(**start(5))
    assert 1e-4 < np.abs(moved - slices(**start())).max() < 0.05           # the iterations run from it
    # the beam's divergence: in the start only where asked
    k = 0.02
    fan = slices(backprojector="fbp", tomo_params={}, fan_per_column=k)
    effect = np.abs(fan - fbp).max()
    assert effect > 2e-3
    on, off = slices(fan_per_column=k, **start(init_divergence="on")), slices(fan_per_column=k, **start())
    assert np.abs(on - fan).max() < 0.4 * effect and np.abs(off - fbp).max() < 0.4 * effect and np.abs(on - off).max() > 0.6 * effect
    np.testing.assert_array_equal(off, slices(**start()))
    info = lambda **more: recon(scan(), device, fan_per_column=k, **start(**more)).info["fan_per_column"]
    assert info(init_divergence="on") == k and info() == 0 and info(init_divergence="off") == 0
    with pytest.raises(Exception, match="legacy reference"):
        recon(scan(), device, legacy_reference=True, **start())
