"""GridDropout and StripeMasking against a direct NumPy reference.

The hole offsets are random, so the erased mask is read back from the output (the
inputs never hold the fill value) and checked against the definition: along an
enabled axis of length n with unit u and ratio r, coordinate i is in a hole when
(i + offset) % u < floor(r * u) for one offset in [0, u). GridDropout erases
voxels in a hole along every enabled axis, StripeMasking along at least one.
Every erased voxel must hold the fill and every other voxel its input bits.
"""
import pickle

import numpy as np
import pytest

from build_support import load_build
load_build()

import vc_reader.transforms as A

SHAPES_2D = [(1, 1), (1, 9), (7, 5), (16, 33), (31, 64), (67, 129)]
SHAPES_3D = [(1, 1, 1), (1, 6, 1), (3, 5, 7), (8, 8, 8), (13, 17, 19), (16, 33, 65), (32, 32, 32)]
UNITS = [1, 2, 3, 5, 7, 8, 16, 40]
RATIOS = [0.0, 1 / 3, 0.25, 0.4, 0.5, 0.999, 1.0]


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[a.dtype.itemsize])


def _patterns(n, unit, width):
    """Hole pattern along an axis of length n for every offset in [0, unit)."""
    return ((np.arange(n)[None, :] + np.arange(unit)[:, None]) % unit) < width


def _possible(vec, unit, ratio, enabled, fallback):
    if not enabled:
        return bool((vec == fallback).all())
    return bool((_patterns(len(vec), unit, int(np.floor(ratio * unit))) == vec).all(1).any())


def _check_mask(mask, units, axes, ratio, stripes):
    """mask must be the AND (grid) or OR (stripes) of one valid hole pattern per axis."""
    names = 'zyx'[-mask.ndim:]
    enabled = [axes is None or n in axes for n in names]
    fallback = not stripes
    # Through a voxel that is erased (grid) or kept (stripes), each axis line is that axis's pattern.
    anchor = np.argwhere(~mask if stripes else mask)
    if not len(anchor):
        # Empty grid / full stripes: one axis pattern must be able to be all-clear / all-set.
        assert any(_possible(np.full(n, stripes), u, ratio, e, fallback) for n, u, e in zip(mask.shape, units, enabled))
        return
    anchor = tuple(anchor[0])
    vectors = []
    for a in range(mask.ndim):
        index = list(anchor)
        index[a] = slice(None)
        vectors.append(mask[tuple(index)])
    expected = np.full(mask.shape, fallback)
    for a, vec in enumerate(vectors):
        shape = [1] * mask.ndim
        shape[a] = len(vec)
        expected = (expected | vec.reshape(shape)) if stripes else (expected & vec.reshape(shape))
    np.testing.assert_array_equal(mask, expected)
    for vec, u, e in zip(vectors, units, enabled):
        assert _possible(vec, u, ratio, e, fallback), (vec.astype(int), u, ratio, e)


def _image(rng, shape, channels, dtype, specials=(-0.0, 1e30, 1e-30)):
    """Values never equal to the fills used below; float images also hold the given special values."""
    if dtype == np.uint8:
        return rng.integers(1, 256, (channels, *shape)).astype(np.uint8)
    values = rng.uniform(1, 2, (channels, *shape)).astype(dtype)
    if specials and values.size > len(specials):
        flat = values.reshape(-1)
        flat[rng.choice(flat.size, len(specials), replace=False)] = specials
    return values


def _run(transform, sample, targets=None, seed=0):
    pipeline = A.Pipeline([transform], targets=targets) if targets else A.Pipeline([transform])
    return pipeline, pipeline(sample, seed=seed)


def _erased(before, after):
    """Voxels whose bits changed, for any channel of a (C, ...) array."""
    return (_bits(before.astype(after.dtype)) != _bits(after))


def _assert_erased(before, after, mask, fill):
    """Voxels in mask hold fill (as stored by the output dtype), all others keep their input bits."""
    before = before.astype(after.dtype)
    filled = np.array(fill).astype(after.dtype)
    expected = np.where(mask[None], filled, before)
    np.testing.assert_array_equal(_bits(after), _bits(expected))


def _cases():
    rng = np.random.default_rng(1204)
    for shape in SHAPES_2D + SHAPES_3D:
        dim = len(shape)
        names = 'zyx'[-dim:]
        for stripes in (False, True):
            for _ in range(5):
                units = tuple(int(rng.choice(UNITS)) for _ in range(dim))
                ratio = float(rng.choice(RATIOS))
                axes = None if rng.random() < 0.4 else ''.join(n for n in names if rng.random() < 0.6) or names[-1]
                yield shape, units, ratio, axes, stripes, int(rng.integers(1 << 30))


@pytest.mark.parametrize('shape,units,ratio,axes,stripes,seed', list(_cases()))
@pytest.mark.parametrize('dtype', [np.uint8, np.float32, np.float64])
def test_mask_matches_reference(shape, units, ratio, axes, stripes, seed, dtype):
    rng = np.random.default_rng(seed)
    fill = -3.0 if dtype != np.float64 else -0.0
    image = _image(rng, shape, 2, dtype, (0.0, 1e30, 1e-30))
    kwargs = dict(unit_size=units, ratio=ratio, fill=fill)
    if axes is not None:
        kwargs['axes'] = axes
    transform = (A.StripeMasking if stripes else A.GridDropout)(**kwargs)
    _, out = _run(transform, {'image': image}, seed=seed)
    after = out['image']
    assert after.shape == image.shape
    assert after.dtype == (np.float32 if dtype == np.uint8 else dtype)
    erased = _erased(image, after)
    mask = erased[0]
    _check_mask(mask, units, axes, ratio, stripes)
    _assert_erased(image, after, mask, fill)


@pytest.mark.parametrize('stripes', [False, True])
@pytest.mark.parametrize('label_dtype', [np.uint8, np.int16, np.int32, np.int64, np.float32, np.float64, np.bool_])
@pytest.mark.parametrize('shape', [(9, 20), (6, 11, 23), (17, 16, 31)])
def test_labels_and_channels(stripes, label_dtype, shape):
    rng = np.random.default_rng(len(shape) * 100 + int(stripes))
    image = _image(rng, shape, 3, np.float32)
    other = _image(rng, shape, 1, np.float32)
    label_fill = 1 if label_dtype == np.bool_ else 7
    label = (rng.integers(0, 2, (2, *shape)) if label_dtype == np.bool_ else rng.integers(0, 5, (2, *shape))).astype(label_dtype)
    if label_dtype == np.bool_:
        label[...] = False
    units = (4, 5, 6)[-len(shape):]
    cls = A.StripeMasking if stripes else A.GridDropout
    transform = cls(unit_size=units, ratio=0.4, fill=0.5, fill_mask=label_fill, channels=(0, 2), on=('image',))
    targets = {'image': A.Image(), 'other': A.Image(), 'mask': A.Label()}
    sample = {'image': image, 'other': other, 'mask': label}
    pipeline, out = _run(transform, sample, targets, seed=5)
    mask = _erased(image, out['image'])[0]
    assert mask.any() and not mask.all()
    _check_mask(mask, units, None, 0.4, stripes)
    np.testing.assert_array_equal(_bits(out['image'][1]), _bits(image[1]))
    _assert_erased(image[[0, 2]], out['image'][[0, 2]], mask, 0.5)
    np.testing.assert_array_equal(_bits(out['other']), _bits(other))
    assert out['mask'].dtype == label_dtype
    _assert_erased(label, out['mask'], mask, label_fill)

    plan = pickle.loads(pickle.dumps(pipeline.sample(sample, seed=5)))
    replayed = plan.apply(sample)
    restored = pickle.loads(pickle.dumps(pipeline))(sample, seed=5)
    for key in sample:
        assert replayed[key].tobytes() == out[key].tobytes()
        assert restored[key].tobytes() == out[key].tobytes()


@pytest.mark.parametrize('stripes', [False, True])
def test_labels_without_fill_mask_are_kept(stripes):
    rng = np.random.default_rng(3)
    image = _image(rng, (10, 12, 14), 1, np.float32)
    label = rng.integers(0, 3, (1, 10, 12, 14)).astype(np.uint8)
    cls = A.StripeMasking if stripes else A.GridDropout
    _, out = _run(cls(unit_size=(4, 4, 4), ratio=0.5), {'image': image, 'mask': label},
                  {'image': A.Image(), 'mask': A.Label()}, seed=2)
    assert _erased(image, out['image']).any()
    assert out['mask'].tobytes() == label.tobytes()


@pytest.mark.parametrize('stripes', [False, True])
def test_fill_not_representable_in_label_dtype(stripes):
    image = np.ones((1, 6, 7, 8), np.float32)
    label = np.zeros((1, 6, 7, 8), np.uint8)
    cls = A.StripeMasking if stripes else A.GridDropout
    with pytest.raises(ValueError, match='not representable'):
        _run(cls(unit_size=(2, 2, 2), ratio=0.5, fill_mask=-1), {'image': image, 'mask': label},
             {'image': A.Image(), 'mask': A.Label()})
    # Nothing to erase: the fill is never converted, so no error.
    _, out = _run(cls(unit_size=(2, 2, 2), ratio=0.0, fill_mask=-1),
                  {'image': image, 'mask': label}, {'image': A.Image(), 'mask': A.Label()})
    assert out['mask'].tobytes() == label.tobytes()


@pytest.mark.parametrize('stripes', [False, True])
def test_padding_mask_refill(stripes):
    rng = np.random.default_rng(11)
    image = _image(rng, (12, 13, 14), 1, np.float32, specials=())
    valid = np.ones((1, 12, 13, 14), np.uint8)
    valid[:, :, :, 10:] = 0
    cls = A.StripeMasking if stripes else A.GridDropout
    transform = cls(unit_size=(3, 4, 5), ratio=0.5, fill=2.5)
    _, plain = _run(transform, {'image': image}, {'image': A.Image(fill=-3)}, seed=4)
    _, padded = _run(transform, {'image': image, 'padding_mask': valid},
                     {'image': A.Image(fill=-3), 'padding_mask': A.ValidMask()}, seed=4)
    keep = valid.astype(bool)
    np.testing.assert_array_equal(_bits(padded['image'][keep]), _bits(plain['image'][keep]))
    assert (padded['image'][~keep] == -3).all()


@pytest.mark.parametrize('stripes', [False, True])
@pytest.mark.parametrize('shape', [(40, 50), (20, 24, 28)])
def test_ratio_range_and_default_unit(stripes, shape):
    """Sampled ratios and the default unit size: deterministic per seed, replayable, separable."""
    rng = np.random.default_rng(8)
    image = _image(rng, shape, 1, np.float32)
    cls = A.StripeMasking if stripes else A.GridDropout
    seen = set()
    for seed in range(6):
        pipeline, out = _run(cls(ratio=(0.2, 0.6)), {'image': image}, seed=seed)
        again = pipeline({'image': image}, seed=seed)
        assert again['image'].tobytes() == out['image'].tobytes()
        mask = _erased(image, out['image'])[0]
        # floor(ratio * 8) for ratio in [0.2, 0.6] is a hole width of 1 to 4.
        assert any(_consistent(mask, (8,) * len(shape), width / 8, stripes) for width in range(1, 5))
        seen.add(out['image'].tobytes())
    assert len(seen) > 1


def _consistent(mask, units, ratio, stripes):
    try:
        _check_mask(mask, units, None, ratio, stripes)
        return True
    except AssertionError:
        return False


@pytest.mark.parametrize('stripes', [False, True])
def test_large_unit(stripes):
    """Units larger than the shape (up to the 65536 limit) give one hole or none per axis."""
    rng = np.random.default_rng(6)
    image = _image(rng, (9, 10, 11), 1, np.float32)
    cls = A.StripeMasking if stripes else A.GridDropout
    for seed in range(4):
        _, out = _run(cls(unit_size=(65536, 17, 65536), ratio=0.5), {'image': image}, seed=seed)
        mask = _erased(image, out['image'])[0]
        _check_mask(mask, (65536, 17, 65536), None, 0.5, stripes)
        _assert_erased(image, out['image'], mask, 0.0)
