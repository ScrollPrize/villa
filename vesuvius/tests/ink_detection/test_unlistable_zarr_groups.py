"""Pyramid levels of a Zarr group on a host that cannot list it."""

import numpy as np
import pytest

from vesuvius.ink_detection.inference.infer import choose_pyramid_array


class _UnlistableGroup:
    attrs = {"multiscales": [{"datasets": [{"path": "0"}, {"path": "1"}]}]}

    def __init__(self, error):
        self.error = error
        self.arrays = {"0": np.zeros((4, 4)), "1": np.zeros((2, 2))}

    def array_keys(self):
        raise self.error("cannot list")

    def __getitem__(self, key):
        return self.arrays[key]


@pytest.mark.parametrize("error", [ValueError, PermissionError])
def test_levels_come_from_ome_metadata_when_listing_fails(error):
    root = _UnlistableGroup(error)

    key, array = choose_pyramid_array(root, preferred_key="3", purpose="test")

    assert key == "1"
    assert array is root.arrays["1"]
