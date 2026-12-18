"""vc_tomography.MosaicCanvas with a reference (vc_tomography/mosaic.hpp): a scan of the whole sample at a coarser pixel
gives the rays no tile recorded. Two tiles record the middle of a sample much wider than they reach; the reference
records all of it at three times the pixel, on its own angles and about its own axis, and reads the sample through a
relation of its own (an air value, a gain, a curve). The canvas finds the relation and the tiles' levels, and the
slice inside the tiles is the sample's density; without the reference it is not."""
import numpy as np
import pytest

import vc_tomography
from vc_tomography import _core

NG, COLS, RC, PIXEL_M = 720, 160, 140.0, 1e-5
TILES = [(0.0, 0.0), (120.0, 0.0)]                                 # where each tile's axis passes through the canvas
LEVELS = [0.02, -0.015]                                            # what each tile reads above the sample's line integral
BLOBS = [(40.0, 60.0, 3.0, 80.0),                                  # x, y, amplitude of the line integral, sigma: wider than the tiles reach,
         (10.0, -20.0, 0.6, 6.0), (95.0, 30.0, 0.5, 5.0), (150.0, -10.0, 0.3, 6.0),   # inside them,
         (-150.0, 150.0, 0.8, 12.0)]                               # and where only the reference sees
ANGLES = (-2 * np.pi * np.arange(NG) / NG).astype(np.float32)
REFERENCE = dict(cols=300, n_angles=600, rot_center=149.5, ax=15.0, ay=-10.0, pixel_ratio=3.0)
# the reference turns the other way, from another angle, unevenly
REFERENCE_ANGLES = (0.4 + 2 * np.pi * (np.arange(600) + 0.3 * np.sin(np.arange(600) / 40.0)) / 600).astype(np.float32)
AIR, GAIN, CURVE = 0.03, 1.08, 0.3                                 # a tile's value = GAIN (h - AIR) + CURVE (h - AIR)^2
DEVICES = ["cpu"] + (["cuda"] if vc_tomography.cuda_available() else [])


def _integrals(t, a):
    """the sample's line integrals on the rays at angle a, t canvas pixels from the canvas' middle"""
    out = np.zeros(np.broadcast(t, a).shape)
    for x, y, amplitude, sigma in BLOBS:
        out += amplitude * np.exp(-0.5 * ((t - (x * np.cos(a) + y * np.sin(a))) / sigma) ** 2)
    return out


def _tile_rows(ax, ay, level):
    a = ANGLES.astype(np.float64)[:, None]
    return (_integrals(np.arange(COLS)[None, :] - RC + ax * np.cos(a) + ay * np.sin(a), a) + level).astype(np.float32)


def _reference_rows(curve=CURVE):
    r = REFERENCE
    a = REFERENCE_ANGLES.astype(np.float64)[:, None]
    p = _integrals((np.arange(r["cols"])[None, :] - r["rot_center"]) * r["pixel_ratio"] + r["ax"] * np.cos(a) + r["ay"] * np.sin(a), a)
    h = (-GAIN + np.sqrt(GAIN ** 2 + 4 * curve * p)) / (2 * curve) if curve else p / GAIN
    return (AIR + h).astype(np.float32)


def _density(c):
    """the sample's density on the canvas [1 / cm] and the pixels well inside a tile's disc"""
    yy, xx = np.mgrid[:c.size, :c.size] - c.half
    out = np.zeros((c.size, c.size))
    for x, y, amplitude, sigma in BLOBS:
        out += amplitude / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma ** 2)
    inside = np.zeros(out.shape, bool)
    for ax, ay in TILES:
        inside |= np.hypot(xx - ax, yy - ay) < 120
    return out / (PIXEL_M * 100), inside


def _canvas(device, reference=None, rows=None, kernel="measured", **kw):
    c = _core.MosaicCanvas(NG, [(RC, ax, ay, COLS) for ax, ay in TILES], PIXEL_M, device=device, taper=10, level_step=5, rebin_kernel=kernel, reference=reference, **kw)
    c.begin(1)
    for k, ((ax, ay), level) in enumerate(zip(TILES, LEVELS)):
        c.add(k, 0, _tile_rows(ax, ay, level), np.ones((NG, COLS), np.float32), ANGLES)
    if reference:
        rows = _reference_rows() if rows is None else rows
        c.add_reference(0, rows, np.ones(rows.shape, np.float32), REFERENCE_ANGLES)
    return c


@pytest.mark.parametrize("device", DEVICES)
def test_a_reference_gives_the_rays_no_tile_recorded(device):
    c = _canvas(device, REFERENCE)
    plain = _canvas(device)
    # the canvas is what the tiles reach; the sinogram is as wide as the reference's field
    assert c.size == plain.size == 2 * c.half + 1 and plain.sinogram_size == plain.size
    assert c.sinogram_size == 2 * (int(np.ceil(np.hypot(15.0, 10.0) + 3.0 * 149.5)) + 1) + 1
    got = c.slice(0, debug=True)
    img, without = got["slice"], plain.slice(0)
    assert img.shape == (c.size, c.size) and got["sino"].shape == (NG, c.sinogram_size)
    truth, inside = _density(c)
    broad = BLOBS[0][2] / (BLOBS[0][3] * np.sqrt(2 * np.pi)) / (PIXEL_M * 100)     # the wide part's density at its middle
    error, error_without = (img - truth)[inside], (without - truth)[inside]
    # without the reference the wide part's rays beyond the tiles are the nearest recorded value: the slice is low by
    # several percent of it; with the reference it is right to a few parts in a thousand
    assert abs(error_without.mean()) > 0.03 * broad and np.abs(error_without).max() > 0.08 * broad
    assert abs(error.mean()) < 2e-4 * broad and np.sqrt((error ** 2).mean()) < 1e-3 * broad and np.abs(error).max() < 5e-3 * broad
    # the relation and the levels (absolute: a tile's level brings its values to the sample's line integrals). The
    # blobs inside the tiles are finer than the reference's pixel resolves, which the fit pays in the third digit.
    r = c.relation(0)
    assert r["air"] == pytest.approx(AIR, abs=1e-4) and r["gain"] == pytest.approx(GAIN, abs=0.01) and r["curve"] == pytest.approx(CURVE, abs=0.01)
    assert r["rays"] > 40000 and r["residual"] < 0.005
    assert np.allclose(c.levels(0), -np.array(LEVELS), atol=2e-3)
    # a region is the same pixels
    roi = (100, 230, 180, 300)
    part, same = c.slice(0, roi=roi), img[roi[2]:roi[3], roi[0]:roi[1]]
    assert np.array_equal(part, same) if device == "cpu" else np.abs(part - same).max() < 1e-6 * img.max()


@pytest.mark.parametrize("device", DEVICES)
def test_fine_output_keeps_the_axis_with_a_wider_reference(device):
    # With a non-integral scale and an odd half-width, rounding the margin
    # separately from the two half-widths can move the axis by one pixel.
    options = dict(half=259, bp_interp="fourier6", clip_to_tiles=False)
    native = _canvas(device, REFERENCE, **options)
    fine = _canvas(device, REFERENCE, output_pixel_size_m=PIXEL_M * .4, **options)
    assert fine.sinogram_size == native.sinogram_size > native.size
    assert fine.half == 647

    def centre(c, step):
        h = c.half
        return c.slice(0, roi=(h - 50 * step, h + 50 * step + 1,
                               h - 36 * step, h + 36 * step + 1))[::step, ::step]

    a = centre(native, 2)
    b = centre(fine, 5)
    assert np.linalg.norm(b - a) < 2e-5 * np.linalg.norm(a)


@pytest.mark.parametrize("device", DEVICES)
def test_a_gain_alone_and_a_given_air(device):
    # a reference that reads the sample through a gain only, its air value given: the relation without the curve
    c = _canvas(device, dict(REFERENCE, curve=False, air=AIR), rows=_reference_rows(curve=0.0))
    img = c.slice(0)
    truth, inside = _density(c)
    r = c.relation(0)
    assert r["curve"] == 0 and r["air"] == AIR and r["gain"] == pytest.approx(GAIN, abs=0.01)
    assert np.sqrt(((img - truth)[inside] ** 2).mean()) < 1e-3 * truth[inside].max()


@pytest.mark.parametrize("device", DEVICES)
def test_the_exposure_blend_takes_the_reference(device):
    # the default kernel: the regional fine bands ride on the ordinary slice, which holds the reference
    gates = [2 * np.pi / NG] * len(TILES)
    c = _canvas(device, REFERENCE, kernel="exposure", exposure_gates=gates)
    assert c.exposure_weighted
    truth, inside = _density(c)
    error = (c.slice(0) - truth)[inside]
    assert np.sqrt((error ** 2).mean()) < 2e-3 * truth[inside].max()


def test_reference_cpu_and_cuda_agree():
    if not vc_tomography.cuda_available():
        pytest.skip("no CUDA device")
    a, b = _canvas("cpu", REFERENCE), _canvas("cuda", REFERENCE)
    x, y = a.slice(0), b.slice(0)
    assert np.abs(x - y).max() < 2e-5 * np.abs(x).max()
    assert np.allclose(a.levels(0), b.levels(0), atol=1e-6) and a.relation(0)["gain"] == pytest.approx(b.relation(0)["gain"], abs=1e-6)


def test_what_a_reference_refuses():
    tiles = [(RC, ax, ay, COLS) for ax, ay in TILES]
    with pytest.raises(ValueError, match="measured or the exposure"):
        _core.MosaicCanvas(NG, tiles, PIXEL_M, rebin_kernel="linear", reference=REFERENCE)
    with pytest.raises(ValueError, match="coarser"):
        _core.MosaicCanvas(NG, tiles, PIXEL_M, rebin_kernel="measured", reference=dict(REFERENCE, pixel_ratio=0.5))
    with pytest.raises(ValueError, match="reference"):
        _core.MosaicCanvas(NG, tiles, PIXEL_M, rebin_kernel="measured", reference=dict(REFERENCE, pixels=3))
    c = _core.MosaicCanvas(NG, tiles, PIXEL_M, rebin_kernel="measured", reference=REFERENCE)
    c.begin(1)
    rows = _reference_rows()
    ones = np.ones(rows.shape, np.float32)
    with pytest.raises(ValueError, match="after the slice's view angles"):
        c.add_reference(0, rows, ones, REFERENCE_ANGLES)
    c.add(0, 0, _tile_rows(0.0, 0.0, 0.0), np.ones((NG, COLS), np.float32), ANGLES)
    with pytest.raises(ValueError, match="no rows of the reference"):
        c.slice(0)
    c.begin(1)
    c.add(0, 0, _tile_rows(0.0, 0.0, 0.0), np.ones((NG, COLS), np.float32), ANGLES)
    c.add_reference(0, rows, ones, REFERENCE_ANGLES)
    with pytest.raises(ValueError, match="added once"):
        c.add_reference(0, rows, ones, REFERENCE_ANGLES)
    plain = _core.MosaicCanvas(NG, tiles, PIXEL_M, rebin_kernel="measured")
    plain.begin(1)
    with pytest.raises(ValueError, match="no reference"):
        plain.add_reference(0, rows, ones, REFERENCE_ANGLES)


@pytest.mark.parametrize("device", DEVICES)
def test_the_place_of_a_reference_is_found(device):
    # a reference taken to stand 19 px from where it does, at a pixel ratio 0.4 % off: steps of its place and ratio
    # that each lessen the relation's residual bring it home
    truth = REFERENCE
    ax, ay, ratio = truth["ax"] - 15, truth["ay"] + 12, truth["pixel_ratio"] * 0.996
    c = _canvas(device, dict(truth, ax=ax, ay=ay, pixel_ratio=ratio, slack=40))
    rows = _reference_rows()
    weights = np.ones(rows.shape, np.float32)
    first = best = c.compare_reference(0, step=True)
    scale = 1.0
    for _ in range(40):
        dx, dy, dr = best["step"]
        if scale * max(abs(dx), abs(dy), abs(dr) * 450) < 0.01:
            break
        x, y, r = ax + scale * dx, ay + scale * dy, ratio * (1 + scale * dr)
        c.clear_reference(0)
        c.move_reference(x, y, r)
        c.add_reference(0, rows, weights, REFERENCE_ANGLES)
        q = c.compare_reference(0, step=True)
        if q["residual"] < best["residual"]:
            best, ax, ay, ratio, scale = q, x, y, r, min(1.0, 2 * scale)
        else:
            scale /= 2
    else:
        raise AssertionError("the place did not settle")
    assert first["residual"] > 0.2 and best["residual"] < 0.004
    assert ax == pytest.approx(truth["ax"], abs=0.05) and ay == pytest.approx(truth["ay"], abs=0.05)
    assert ratio == pytest.approx(truth["pixel_ratio"], rel=1e-3)        # 0.45 px at the end of its rows
    assert best["gain"] == pytest.approx(GAIN, abs=0.01) and best["rays"] > 40000
    # comparing changes nothing: the slice is then made as from the right place
    c.clear_reference(0)
    c.move_reference(truth["ax"], truth["ay"], truth["pixel_ratio"])
    c.add_reference(0, rows, weights, REFERENCE_ANGLES)
    want = _canvas(device, truth).slice(0)
    assert np.abs(c.slice(0) - want).max() < 1e-5 * want.max()
    # a step of the place alone leaves the ratio
    alone = _canvas(device, dict(truth, ax=truth["ax"] + 4, slack=40)).compare_reference(0, step=True, ratio=False)
    assert alone["step"][2] == 0 and alone["step"][0] == pytest.approx(-4, abs=1.0)


def test_what_measuring_on_a_canvas_refuses():
    c = _canvas("cpu", dict(REFERENCE, slack=5))
    with pytest.raises(ValueError, match="holds rows of the reference"):
        c.move_reference(REFERENCE["ax"] + 1, REFERENCE["ay"], REFERENCE["pixel_ratio"])
    c.clear_reference(0)
    with pytest.raises(ValueError, match="no rows of the reference"):
        c.compare_reference(0)
    with pytest.raises(ValueError, match="slack"):
        c.move_reference(REFERENCE["ax"] + 10, REFERENCE["ay"], REFERENCE["pixel_ratio"])
    c.move_reference(REFERENCE["ax"] + 1, REFERENCE["ay"], REFERENCE["pixel_ratio"])
    rows = _reference_rows()
    c.add_reference(0, rows, np.ones(rows.shape, np.float32), REFERENCE_ANGLES, part=0.25)
    with pytest.raises(ValueError, match="a part of them"):
        c.compare_reference(0)
    c.add_reference(0, rows, np.ones(rows.shape, np.float32), REFERENCE_ANGLES, part=0.75)
    assert c.compare_reference(0)["rays"] > 40000
    c.slice(0)
    with pytest.raises(ValueError, match="is made"):
        c.clear_reference(0)
    with pytest.raises(ValueError, match="no reference"):
        _canvas("cpu").compare_reference(0)


@pytest.mark.parametrize("device", DEVICES)
def test_a_reference_with_a_fan_is_read_by_it(device):
    # the reference's beam diverges: the ray its column c records in the row at angle th is the parallel ray of angle
    # th - fan[c], at the column's distance from its axis (as a tile's columns, test_mosaic_canvas)
    r = REFERENCE
    fan = (np.arange(r["cols"]) - r["rot_center"]) * 4e-4
    a = REFERENCE_ANGLES.astype(np.float64)[:, None] - fan[None, :]
    p = _integrals((np.arange(r["cols"])[None, :] - r["rot_center"]) * r["pixel_ratio"] + r["ax"] * np.cos(a) + r["ay"] * np.sin(a), a)
    rows = (AIR + (-GAIN + np.sqrt(GAIN ** 2 + 4 * CURVE * p)) / (2 * CURVE)).astype(np.float32)

    def residual(reference, rows):
        c = _canvas(device, reference, rows=rows)
        c.slice(0)
        return c.relation(0)["residual"]

    parallel = residual(REFERENCE, None)                                  # rows without a fan, read without one
    assert residual(dict(REFERENCE, fan=fan.tolist()), rows) == pytest.approx(parallel, rel=0.01)
    assert residual(REFERENCE, rows) > 1.25 * parallel                    # its rays taken as parallel
    assert residual(dict(REFERENCE, fan=(-fan).tolist()), rows) > 2.5 * parallel
    with pytest.raises(ValueError, match="one finite angle per column"):
        _canvas(device, dict(REFERENCE, fan=fan[:-1].tolist()))
