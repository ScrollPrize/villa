"""Regression tests for explicit zero translations on nearest/strided OME-Zarr pyramids.

``vc_reader`` interprets any multiscale pyramid level without an explicit
``translation`` as block-centred (offset ``(scale - 1) / 2``). Writers that
downsample by phase-0 strided sampling (``[::2, ::2, ::2]``) must therefore
declare ``translation: [0.0, ...]`` on every level so coarse levels align with
level 0 in VC3D and ``vc_render_tifxyz``.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest


def _fake_ome_multiscales(
    *,
    name: str = "image",
    levels: int = 5,
    factors=(2, 2, 2),
    scale=(1.0, 1.0, 1.0),
    unit: str = "",
    reduction: str = "mean",
    axes=("z", "y", "x"),
):
    """Mirror ``vc_reader::zarr::omeMultiscales`` for environments without compiled vc_reader."""
    axis_list = []
    for axis_name in axes:
        entry = {"name": axis_name, "type": "space"}
        if unit:
            entry["unit"] = unit
        axis_list.append(entry)
    datasets = []
    factor = [1.0, 1.0, 1.0]
    for level in range(levels + 1):
        sc = [float(scale[i]) * factor[i] for i in range(3)]
        tr = [
            0.0 if reduction == "nearest" else float(scale[i]) * (factor[i] - 1.0) / 2.0
            for i in range(3)
        ]
        datasets.append({
            "path": str(level),
            "coordinateTransformations": [
                {"type": "scale", "scale": sc},
                {"type": "translation", "translation": tr},
            ],
        })
        factor = [factor[i] * factors[i] for i in range(3)]
    return {
        "version": "0.4",
        "name": name,
        "axes": axis_list,
        "datasets": datasets,
        "metadata": {"downsampling_method": reduction},
    }


class _FakeGroup:
    def __init__(self, attrs=None):
        self.attrs = dict(attrs or {})
        self.arrays = {}

    def create_array(self, name, **kwargs):
        self.arrays[name] = kwargs
        return kwargs


class _FakeWriter:
    def __init__(self, path, **kwargs):
        self.path = path
        self.kwargs = kwargs
        self.attrs = {}

    @classmethod
    def create(cls, path, **kwargs):
        return cls(path, **kwargs)


def test_winding_centerlines_declares_zero_translation_on_all_levels(monkeypatch, tmp_path):
    created = {}
    calls = []

    def fake_create_group(path, attrs=None, auth=None):
        group = _FakeGroup(attrs=attrs)
        created["group"] = group
        return group

    def recording_ome_multiscales(**kwargs):
        calls.append(kwargs)
        return _fake_ome_multiscales(**kwargs)

    # Allow importing winding_centerlines cleanly even when optional native deps
    # (vc_reader, cv2) are absent in a lightweight test environment.
    fake_reader_mod = types.ModuleType("vc_reader.reader")
    fake_reader_mod.ObjectStore = object
    fake_reader_mod.ZarrWriter = _FakeWriter
    fake_reader_mod.create_group = fake_create_group
    fake_reader_mod.ome_multiscales = recording_ome_multiscales
    fake_reader_mod.open_zarr = lambda *a, **kw: None

    fake_vc_reader = types.ModuleType("vc_reader")
    fake_vc_reader.tifxyz = types.SimpleNamespace()
    fake_vc_reader.reader = fake_reader_mod

    monkeypatch.setitem(sys.modules, "vc_reader", fake_vc_reader)
    monkeypatch.setitem(sys.modules, "vc_reader.reader", fake_reader_mod)
    if "cv2" not in sys.modules:
        monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))
    if "tqdm" not in sys.modules:
        fake_tqdm = types.ModuleType("tqdm")
        fake_tqdm.tqdm = lambda x, *a, **kw: x
        monkeypatch.setitem(sys.modules, "tqdm", fake_tqdm)
    monkeypatch.delitem(
        sys.modules,
        "vesuvius.neural_tracing.winding_models.legacy.winding_model_9um.winding_centerlines",
        raising=False,
    )

    mod = importlib.import_module("vesuvius.neural_tracing.winding_models.legacy.winding_model_9um.winding_centerlines")
    writer = mod.OmeZarrWriter(
        path=tmp_path / "centerlines.ome.zarr",
        shape=(64, 64, 64),
        dtype=np.dtype("int16"),
        background=-1,
        chunk_yx=32,
        compression_level=3,
        scale_zyx=(9.362, 9.362, 9.362),
        unit="micrometer",
        source=tmp_path / "source.zarr",
        parameters={"test": True},
        chunk_z=32,
    )

    assert len(calls) == 1
    assert calls[0]["reduction"] == "nearest"
    assert calls[0]["levels"] == writer.pyramid_levels - 1
    assert calls[0]["unit"] == "micrometer"

    multiscales = created["group"].attrs["multiscales"]
    assert len(multiscales) == 1
    datasets = multiscales[0]["datasets"]
    assert len(datasets) == writer.pyramid_levels
    for level, ds in enumerate(datasets):
        assert ds["path"] == str(level)
        transforms = ds["coordinateTransformations"]
        assert transforms[0]["type"] == "scale"
        assert transforms[0]["scale"] == pytest.approx([9.362 * (2 ** level)] * 3)
        assert transforms[1] == {"type": "translation", "translation": [0.0, 0.0, 0.0]}


@pytest.mark.parametrize("shape,chunks", [((32, 32, 32), (16, 16, 16)), ((32, 32), (16, 16))])
def test_pack_tifs_to_sparse_zarr_declares_zero_translation(monkeypatch, tmp_path, shape, chunks):
    created = {}

    def fake_create_group(path, overwrite=True, auth=None):
        group = _FakeGroup()
        created["group"] = group
        return group

    fake_reader_mod = types.ModuleType("vc_reader.reader")
    fake_reader_mod.ZarrWriteGroup = _FakeGroup
    fake_reader_mod.ZarrWriter = _FakeWriter
    fake_reader_mod.create_group = fake_create_group
    fake_vc_reader = types.ModuleType("vc_reader")
    fake_vc_reader.images = types.SimpleNamespace()
    fake_vc_reader.reader = fake_reader_mod

    monkeypatch.setitem(sys.modules, "vc_reader", fake_vc_reader)
    monkeypatch.setitem(sys.modules, "vc_reader.reader", fake_reader_mod)
    if "tifffile" not in sys.modules:
        monkeypatch.setitem(sys.modules, "tifffile", types.ModuleType("tifffile"))
    if "tqdm" not in sys.modules:
        fake_tqdm = types.ModuleType("tqdm")
        fake_tqdm.tqdm = lambda x, *a, **kw: x
        monkeypatch.setitem(sys.modules, "tqdm", fake_tqdm)
    monkeypatch.delitem(
        sys.modules,
        "vesuvius.models.preprocessing.pack_tifs_to_sparse_zarr",
        raising=False,
    )

    mod = importlib.import_module("vesuvius.models.preprocessing.pack_tifs_to_sparse_zarr")
    layout = mod.LayoutConfig(
        num_samples=1,
        sample_shape=shape,
        gap_size=0,
        grid_shape=(1,) * len(shape),
        cell_size=shape,
        volume_shape=shape,
        chunk_size=chunks,
        is_2d=len(shape) == 2,
    )
    mod.create_ome_zarr_group(
        output_path=tmp_path / "packed.zarr",
        layout=layout,
        dtype="uint8",
        codec={"compressor": "zstd"},
        num_levels=4,
        is_labels=True,
    )

    datasets = created["group"].attrs["multiscales"][0]["datasets"]
    assert len(datasets) == 4
    ndim = len(shape)
    for level, ds in enumerate(datasets):
        assert ds["path"] == str(level)
        transforms = ds["coordinateTransformations"]
        assert transforms[0] == {"type": "scale", "scale": [float(2 ** level)] * ndim}
        assert transforms[1] == {"type": "translation", "translation": [0.0] * ndim}
