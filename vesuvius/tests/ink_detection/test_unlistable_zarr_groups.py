"""Offline unit tests for unlistable HTTP/S3 Zarr groups in ink_detection."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
import zarr

from vesuvius.ink_detection.inference.infer import choose_pyramid_array
from vesuvius.ink_detection.preprocessing import download_required_zarr_chunks
from vesuvius.ink_detection.volume_io import list_volume_array_keys


_PLAIN_HTTP_LIST_ERROR = (
    "cannot list https://dl.ash2txt.org/other/dev/scrolls/1/segments/"
    "54keV_7.91um/20230827161847.zarr: plain HTTP has no listing and the "
    "group has no consolidated .zmetadata; open its children by name"
)
_S3_DENIED_LIST_ERROR = (
    "GET https://vesuvius-challenge.s3.amazonaws.com/?delimiter=%2F&"
    "prefix=samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked.zarr/: "
    "HTTP 403: AccessDenied"
)


class _FakeArray:
    def __init__(
        self,
        shape: tuple[int, ...] = (4, 8, 8),
        chunks: tuple[int, ...] = (2, 4, 4),
        dtype: str = "uint8",
        fill_value: int = 0,
        attrs: dict[str, object] | None = None,
    ) -> None:
        self.shape = shape
        self.chunks = chunks
        self.dtype = np.dtype(dtype)
        self.fill_value = fill_value
        self.order = "C"
        self.attrs = dict(attrs or {})


class _FakeSubgroup:
    """Child group without a shape attribute."""


class _FakeGroup:
    def __init__(
        self,
        children: dict[str, object],
        *,
        list_error: Exception | None = None,
        lazy_list_error: Exception | None = None,
        multiscales: object = None,
        attrs: Mapping[str, object] | None = None,
        missing_error: type[Exception] = KeyError,
    ) -> None:
        self._children = dict(children)
        self._list_error = list_error
        self._lazy_list_error = lazy_list_error
        if multiscales is not None:
            self.multiscales = multiscales
        self.attrs = dict(attrs or {})
        self._missing_error = missing_error
        self.array_keys_calls = 0
        self.requested_keys: list[str] = []

    def array_keys(self):
        self.array_keys_calls += 1
        if self._list_error is not None:
            raise self._list_error
        if self._lazy_list_error is not None:
            def _iter():
                yield "0"
                raise self._lazy_list_error

            return _iter()
        return [key for key, value in self._children.items() if hasattr(value, "shape")]

    def __getitem__(self, key: str) -> object:
        self.requested_keys.append(key)
        if key not in self._children:
            raise self._missing_error(key)
        return self._children[key]


def test_list_volume_array_keys_uses_array_keys_when_listable() -> None:
    group = _FakeGroup(
        {"0": _FakeArray(), "sub": _FakeSubgroup(), "2": _FakeArray()},
        multiscales=[{"datasets": [{"path": "should_not_be_used"}]}],
    )

    assert list_volume_array_keys(group) == ["0", "2"]
    assert group.array_keys_calls == 1
    assert group.requested_keys == []


@pytest.mark.skipif(int(zarr.__version__.split(".")[0]) < 3, reason="requires zarr >= 3")
def test_list_volume_array_keys_supports_zarr3_listable_group(tmp_path: Path) -> None:
    store_path = tmp_path / "zarr3_pyramid.zarr"
    group = zarr.open_group(store=str(store_path), mode="w", zarr_format=3)
    group.create_array("0", shape=(2, 4, 4), chunks=(2, 4, 4), dtype="uint8")
    group.create_array("1", shape=(2, 2, 2), chunks=(2, 2, 2), dtype="uint8")
    group.create_group("meta")

    reopened = zarr.open_group(store=str(store_path), mode="r")
    assert sorted(list_volume_array_keys(reopened)) == ["0", "1"]


def test_list_volume_array_keys_supports_zarr2_listable_group(tmp_path: Path) -> None:
    store_path = tmp_path / "zarr2_pyramid.zarr"
    if int(zarr.__version__.split(".")[0]) < 3:
        group = zarr.open_group(str(store_path), mode="w")
        group.create_dataset("0", shape=(2, 4, 4), chunks=(2, 4, 4), dtype="uint8")
        group.create_dataset("1", shape=(2, 2, 2), chunks=(2, 2, 2), dtype="uint8")
    else:
        group = zarr.open_group(store=str(store_path), mode="w", zarr_format=2)
        group.create_array("0", shape=(2, 4, 4), chunks=(2, 4, 4), dtype="uint8")
        group.create_array("1", shape=(2, 2, 2), chunks=(2, 2, 2), dtype="uint8")
    group.create_group("meta")

    reopened = zarr.open_group(store=str(store_path), mode="r")
    assert sorted(list_volume_array_keys(reopened)) == ["0", "1"]


def test_list_volume_array_keys_uses_root_multiscales_on_value_error() -> None:
    group = _FakeGroup(
        {
            "0": _FakeArray(),
            "2": _FakeArray(),
            "nested": _FakeSubgroup(),
            "99": _FakeArray(),
        },
        list_error=ValueError(_PLAIN_HTTP_LIST_ERROR),
        multiscales=[
            {
                "datasets": [
                    {"path": "0"},
                    {"path": "missing"},
                    {"path": "nested"},
                    {"path": "/2/"},
                    {"path": "0"},
                ]
            }
        ],
    )

    assert list_volume_array_keys(group) == ["0", "2"]
    assert group.requested_keys == ["0", "missing", "nested", "2"]


def test_list_volume_array_keys_uses_attrs_multiscales_on_permission_error() -> None:
    group = _FakeGroup(
        {"0": _FakeArray(), "1": _FakeArray(), "3": _FakeArray()},
        list_error=PermissionError(_S3_DENIED_LIST_ERROR),
        multiscales=[],
        attrs={
            "multiscales": [
                {"datasets": [{"path": "0"}, {"path": "1"}, {"path": "3"}]}
            ]
        },
    )

    assert list_volume_array_keys(group) == ["0", "1", "3"]
    assert group.requested_keys == ["0", "1", "3"]


def test_list_volume_array_keys_supports_ome_v05_attrs_multiscales() -> None:
    group = _FakeGroup(
        {"s0": _FakeArray(), "s1": _FakeArray()},
        list_error=ValueError(_PLAIN_HTTP_LIST_ERROR),
        attrs={
            "ome": {
                "version": "0.5",
                "multiscales": [{"datasets": [{"path": "s0"}, {"path": "s1"}]}],
            }
        },
    )

    assert list_volume_array_keys(group) == ["s0", "s1"]
    assert group.requested_keys == ["s0", "s1"]


def test_list_volume_array_keys_catches_lazy_iterator_errors() -> None:
    group = _FakeGroup(
        {"0": _FakeArray(), "1": _FakeArray()},
        lazy_list_error=PermissionError(_S3_DENIED_LIST_ERROR),
    )

    assert list_volume_array_keys(group, max_probe_levels=3) == ["0", "1"]


def test_list_volume_array_keys_probes_numeric_levels_with_missing_zero_gap() -> None:
    group = _FakeGroup(
        {
            "1": _FakeArray(),
            "2": _FakeSubgroup(),
            "3": _FakeArray(),
            "15": _FakeArray(),
            "16": _FakeArray(),
        },
        list_error=OSError("listing temporarily unavailable"),
        missing_error=FileNotFoundError,
    )

    assert list_volume_array_keys(group) == ["1", "3", "15"]
    assert group.requested_keys == [str(level) for level in range(16)]


def test_list_volume_array_keys_falls_back_to_probe_when_multiscales_has_no_arrays() -> None:
    group = _FakeGroup(
        {"1": _FakeArray()},
        list_error=ValueError(_PLAIN_HTTP_LIST_ERROR),
        attrs={"multiscales": [{"datasets": [{"path": "missing"}]}]},
    )

    assert list_volume_array_keys(group, max_probe_levels=4) == ["1"]
    assert group.requested_keys == ["missing", "0", "1", "2", "3"]


def test_choose_pyramid_array_handles_unlistable_multiscales_and_gap(caplog) -> None:
    multiscales_group = _FakeGroup(
        {"0": _FakeArray((8, 8, 8)), "3": _FakeArray((2, 2, 2))},
        list_error=ValueError(_PLAIN_HTTP_LIST_ERROR),
        multiscales=[{"datasets": [{"path": "0"}, {"path": "3"}]}],
    )
    selected_key, selected_array = choose_pyramid_array(
        multiscales_group, preferred_key="3", purpose="occupancy scan"
    )
    assert selected_key == "3"
    assert selected_array.shape == (2, 2, 2)

    gap_group = _FakeGroup(
        {"1": _FakeArray((4, 4, 4)), "4": _FakeArray((1, 1, 1))},
        list_error=PermissionError(_S3_DENIED_LIST_ERROR),
    )
    with caplog.at_level("WARNING"):
        selected_key, selected_array = choose_pyramid_array(
            gap_group, preferred_key="0", purpose="occupancy scan"
        )
    assert selected_key == "1"
    assert selected_array.shape == (4, 4, 4)
    assert "Requested occupancy scan level 0 was not found; using level 1" in caplog.text


def test_choose_pyramid_array_direct_preferred_key_outside_probe_range() -> None:
    group = _FakeGroup(
        {"16": _FakeArray((2, 2, 2))},
        list_error=ValueError(_PLAIN_HTTP_LIST_ERROR),
    )

    selected_key, selected_array = choose_pyramid_array(
        group, preferred_key="16", purpose="occupancy scan"
    )
    assert selected_key == "16"
    assert selected_array.shape == (2, 2, 2)
    assert "16" in group.requested_keys


def test_choose_pyramid_array_raises_when_unlistable_group_has_no_arrays() -> None:
    group = _FakeGroup({}, list_error=PermissionError(_S3_DENIED_LIST_ERROR))

    with pytest.raises(ValueError, match="No arrays found in Zarr group for occupancy scan"):
        choose_pyramid_array(group, preferred_key="3", purpose="occupancy scan")


def test_download_plan_and_output_creation_support_unlistable_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_group = _FakeGroup(
        {
            "0": _FakeArray(shape=(4, 8, 8), chunks=(2, 4, 4), dtype="uint8"),
            "1": _FakeArray(shape=(4, 4, 4), chunks=(2, 4, 4), dtype="uint8"),
        },
        list_error=PermissionError(_S3_DENIED_LIST_ERROR),
        attrs={"multiscales": [{"datasets": [{"path": "0"}, {"path": "1"}]}]},
    )

    plan = download_required_zarr_chunks._build_download_plan(
        source_group,
        volume_path="https://data.aws.ash2txt.org/samples/PHercParis4/volumes/example.zarr/",
        volume_scale=0,
        chunk_ids_by_scale={0: ((0, 0, 0),), 1: ((0, 0, 0),)},
        recompress="balanced",
    )
    assert list(plan["arrays"].keys()) == ["0", "1"]

    created_arrays: dict[str, dict[str, object]] = {}

    class _FakeWriterArray:
        def __init__(self, key: str, kwargs: dict[str, object]) -> None:
            self.key = key
            self.attrs: dict[str, object] = {}
            created_arrays[key] = kwargs

    class _FakeWriterGroup:
        def __init__(self) -> None:
            self.attrs: dict[str, object] = {}

        def create_array(self, key: str, **kwargs: object) -> _FakeWriterArray:
            return _FakeWriterArray(key, kwargs)

    monkeypatch.setattr(
        download_required_zarr_chunks,
        "create_group",
        lambda *args, **kwargs: _FakeWriterGroup(),
    )
    monkeypatch.setattr(
        download_required_zarr_chunks,
        "codec_from_recompress_preset",
        lambda preset: {},
    )
    unlistable_no_meta = _FakeGroup(
        {"1": _FakeArray(shape=(4, 4, 4), chunks=(2, 4, 4), dtype="uint8")},
        list_error=ValueError(_PLAIN_HTTP_LIST_ERROR),
    )
    download_required_zarr_chunks._create_output_arrays(
        unlistable_no_meta, tmp_path / "out.zarr", "balanced"
    )
    assert list(created_arrays.keys()) == ["1"]


def test_build_dataset_chunk_plan_supports_unlistable_source_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    source_group = _FakeGroup(
        {
            "0": _FakeArray(shape=(4, 8, 8), chunks=(2, 4, 4), dtype="uint8"),
            "1": _FakeArray(shape=(4, 4, 4), chunks=(2, 4, 4), dtype="uint8"),
        },
        list_error=PermissionError(_S3_DENIED_LIST_ERROR),
        multiscales=[{"datasets": [{"path": "0"}, {"path": "1"}]}],
    )
    monkeypatch.setattr(
        download_required_zarr_chunks,
        "open_volume_root",
        lambda *args, **kwargs: source_group,
    )
    monkeypatch.setattr(
        download_required_zarr_chunks,
        "_build_dataset_download_patches",
        lambda **kwargs: ([{"world_bbox": (0, 0, 0, 2, 4, 4)}], 1),
    )
    spec = download_required_zarr_chunks.DatasetSourceSpec(
        dataset_name="ds",
        volume_path="https://data.aws.ash2txt.org/samples/PHercParis4/volumes/example.zarr/",
        volume_scale=0,
    )
    plan = download_required_zarr_chunks.build_dataset_chunk_plan(
        datasets_root=tmp_path,
        output_root=tmp_path / "out",
        source_spec=spec,
        patch_size_zyx=(2, 4, 4),
        overlap_fraction=0.0,
        patch_filter="supervision",
        patch_finding_type="default",
        patch_min_labeled_coverage=0.0,
        patch_finding_tile_size=None,
        patch_finding_stride=None,
        patch_finding_filter_empty_tile=False,
        label_version=None,
    )
    assert sorted(plan.array_shapes_by_scale.keys()) == [0, 1]
    assert plan.requested_scale_chunk_count == 1
    assert isinstance(plan, download_required_zarr_chunks.DatasetChunkPlan)
