"""Exercise trace trimming and original line indices through the fitter entry point."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiral_helpers import fiber_control_span


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_control_span_preserves_first_ties_and_offsets(dtype):
    # The trace revisits x=1. The off-trace control at x=2.5 is equidistant
    # from x=2 and x=3. In both cases the first vertex in trace order wins.
    line = np.zeros((6, 3), dtype=dtype)
    line[:, 0] = [8, 1, 2, 1, 3, 9]
    controls = np.zeros((3, 3), dtype=dtype)
    controls[:, 0] = [1, 2.5, 3]

    span, start, indices = fiber_control_span(controls, line)

    assert start == 1
    np.testing.assert_array_equal(span, line[1:5])
    np.testing.assert_array_equal(indices, [1, 2, 4])
