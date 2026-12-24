from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

_NOTEBOOK = (
    Path(__file__).parents[1]
    / "src"
    / "vesuvius"
    / "examples"
    / "notebooks"
    / "example1_data_access.ipynb"
)


def _notebook_function(name: str):
    cells = json.loads(_NOTEBOOK.read_text())["cells"]
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    (source,) = [source for source in sources if f"def {name}(" in source]
    namespace: dict = {}
    exec(source, namespace)
    return namespace[name]


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["z", "y", "x"])
def test_grad_and_det_gradient_points_along_the_axis_the_intensity_changes_on(axis):
    grad_and_det = _notebook_function("grad_and_det")
    shape = [1, 1, 1]
    shape[axis] = 32
    ramp = np.arange(32, dtype=np.float32).reshape(shape)
    volume = np.ascontiguousarray(np.broadcast_to(ramp, (32, 32, 32)))

    _, gradient, magnitude = grad_and_det(volume, np.float32)

    core = (slice(8, -8),) * 3
    expected = np.zeros(3, dtype=np.float32)
    expected[axis] = 1.0
    direction = np.abs(gradient[(slice(None), *core)]).reshape(3, -1)
    assert np.allclose(magnitude[core], 1.0, atol=1e-4)
    assert np.allclose(direction, expected[:, None], atol=1e-4)
