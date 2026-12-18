from __future__ import annotations

import json
import signal

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from vesuvius.ink_detection.stos.data import ScribbleCropDataset, ScrollSpec


def _dataset(tmp_path, ink_zyx, resolution=2, side=64):
    level = tmp_path / "zarr" / str(resolution)
    level.mkdir(parents=True)
    meta = {"zarr_format": 2, "shape": [side] * 3, "chunks": [32] * 3, "dtype": "|u1", "compressor": None,
            "filters": None, "order": "C", "dimension_separator": "/", "fill_value": 0}
    (level / ".zarray").write_text(json.dumps(meta))
    for z, y, x in np.ndindex(2, 2, 2):  # every chunk is bright papyrus
        (level / str(z) / str(y)).mkdir(parents=True, exist_ok=True)
        (level / str(z) / str(y) / str(x)).write_bytes(np.full(32**3, 200, np.uint8).tobytes())
    rows = [ink_zyx, ink_zyx + np.float32(20)]  # one ink and one no_ink scribble, level 0 voxels
    pts = pa.array([r.tolist() for r in rows], type=pa.list_(pa.list_(pa.float32())))
    pq.write_table(pa.table({"points_zyx": pts, "label": ["ink", "no_ink"]}), tmp_path / "labels.parquet")
    spec = ScrollSpec(name="s", volume=str(tmp_path / "zarr"), labels=str(tmp_path / "labels.parquet"), resolution=resolution)
    return ScribbleCropDataset([spec], view_side=32, max_queries=16, augment=False, seed=1)


def _first_crop(ds, seconds=10):
    def stalled(*_):
        raise TimeoutError("dataset yielded nothing")
    signal.signal(signal.SIGALRM, stalled)
    signal.alarm(seconds)
    try:
        return next(iter(ds))
    finally:
        signal.alarm(0)


def test_level0_labels_are_scaled_to_the_manifest_resolution(tmp_path):
    ds = _dataset(tmp_path, np.array([[128, 128, 128], [130, 128, 128], [128, 130, 128]], np.float32))
    assert ds.label_sets[0].points_zyx_N3.max() < 64  # level 2 index space
    assert _first_crop(ds) is not None


def test_level0_labels_map_to_block_reduced_voxel_centres(tmp_path):
    ds = _dataset(tmp_path, np.array([[131, 131, 131]], np.float32))
    np.testing.assert_allclose(ds.label_sets[0].points_zyx_N3.min(axis=0), [32.375] * 3)


def test_labels_outside_the_volume_raise(tmp_path):
    ds = _dataset(tmp_path, np.array([[5000, 5000, 5000]], np.float32))
    with pytest.raises(ValueError, match="no label point lies inside"):
        _first_crop(ds)
