import numpy as np
import pytest

from vc_reader.ct_summary import CTSummaryCache


def test_ct_summary_edit_and_rollback():
    rng = np.random.default_rng(140)
    base = rng.integers(1, 256, (33, 4, 6), dtype=np.uint8)
    base[:, 0, 0] = 0
    edited = base.copy()
    edited[:, 0, 3:] = 150
    cache = CTSummaryCache(base.shape, (2, 3), (-15, 0, 15))
    for generation, data in enumerate((base, edited, base)):
        def load(key):
            row, col = key
            return data[:, row * 2:row * 2 + 2, col * 3:col * 3 + 3]

        output = cache.summarize(generation, load, parent=generation - 1,
                                 clean=[(0, 0), (1, 0), (1, 1)])
        valid = (data != 0).all(axis=0)
        np.testing.assert_array_equal(output.valid, valid)
        np.testing.assert_array_equal(output.layers, data[[1, 16, 31]])
        np.testing.assert_array_equal(
            output.histogram, np.bincount(data[1:32, valid].ravel(), minlength=256)
        )
        assert (output.reads, output.reused) == ((1, 3) if generation else (4, 0))


def test_ct_summary_failed_update_preserves_parent():
    cache = CTSummaryCache((33, 2, 2), (2, 2), (0,))
    pixels = np.full((33, 2, 2), 7, np.uint8)
    cache.summarize("base", lambda key: pixels)
    with pytest.raises(ValueError, match="outside the CT grid"):
        cache.summarize("bad", lambda key: pixels, parent="base", clean=[(1, 1)])
    output = cache.summarize("next", lambda key: pytest.fail("Clean chunk reloaded"),
                             parent="base", clean=[(0, 0)])
    np.testing.assert_array_equal(output.layers, pixels[16:17])
