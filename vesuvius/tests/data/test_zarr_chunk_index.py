import hashlib
import json

import numpy as np

from vesuvius.data import zarr_chunk_index
from vesuvius.data.zarr_chunk_index import ENV_OVERRIDE_URL, build_chunk_occupancy, serialize_bitmap
from vesuvius.scripts.build_chunk_occupancy import main as build_chunk_occupancy_main


def test_sidecar_cache_hit_is_materialized_to_override(tmp_path, monkeypatch):
    array_url = "s3://bucket/volume.zarr/0"
    zarray = json.dumps(
        {
            "zarr_format": 2,
            "shape": [4, 4, 4],
            "chunks": [2, 2, 2],
            "dtype": "|u1",
            "compressor": None,
            "fill_value": 0,
            "order": "C",
            "filters": None,
            "dimension_separator": ".",
        }
    ).encode("ascii")
    cached = np.zeros((2, 2, 2), dtype=bool)
    cached[0, 0, 0] = True
    remote = {
        array_url + "/.zarray": zarray,
        array_url + "/.chunk_occupancy.npz": serialize_bitmap(cached, hashlib.md5(zarray).hexdigest()),
    }
    read_url = zarr_chunk_index._read_url
    monkeypatch.setattr(
        zarr_chunk_index,
        "_read_url",
        lambda url, **kwargs: remote.get(url) if url.startswith("s3://") else read_url(url, **kwargs),
    )

    override = tmp_path / "shared" / "chunk-occupancy.npz"
    monkeypatch.setenv("VESUVIUS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv(ENV_OVERRIDE_URL, str(override))
    occupancy = build_chunk_occupancy(array_url, chunks=(2, 2, 2), shape=(4, 4, 4), use_cache=True)

    assert occupancy.sum() == 1
    with np.load(override) as data:
        assert data["occupancy"].sum() == 1



def test_http_sidecar_is_read_without_aws_auth(tmp_path, monkeypatch):
    array_url = "http://127.0.0.1:8000/volume.zarr/0"
    zarray = json.dumps(
        {
            "zarr_format": 2,
            "shape": [4, 4, 4],
            "chunks": [2, 2, 2],
            "dtype": "|u1",
            "compressor": None,
            "fill_value": 0,
            "order": "C",
            "filters": None,
            "dimension_separator": ".",
        }
    ).encode("ascii")
    cached = np.zeros((2, 2, 2), dtype=bool)
    cached[0, 0, 0] = True
    remote = {
        array_url + "/.zarray": zarray,
        array_url + "/.chunk_occupancy.npz": serialize_bitmap(cached, hashlib.md5(zarray).hexdigest()),
    }
    read_url = zarr_chunk_index._read_url

    def fake_read_url(url, *, anon=False):
        if not url.startswith("http://"):
            return read_url(url, anon=anon)
        if not anon:
            raise ValueError("AWS auth is not supported for HTTP URLs")
        return remote.get(url)

    monkeypatch.setattr(zarr_chunk_index, "_read_url", fake_read_url)

    override = tmp_path / "shared" / "chunk-occupancy.npz"
    monkeypatch.setenv("VESUVIUS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv(ENV_OVERRIDE_URL, str(override))
    occupancy = build_chunk_occupancy(array_url, chunks=(2, 2, 2), shape=(4, 4, 4), use_cache=True, anon=True)

    assert occupancy.sum() == 1
    with np.load(override) as data:
        assert data["occupancy"].sum() == 1

def test_local_array_sees_chunks_written_after_cache(tmp_path, monkeypatch):
    array_path = tmp_path / "volume.zarr" / "0"
    array_path.mkdir(parents=True)
    (array_path / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [4, 4, 4],
                "chunks": [2, 2, 2],
                "dtype": "|u1",
                "compressor": None,
                "fill_value": 0,
                "order": "C",
                "filters": None,
                "dimension_separator": ".",
            }
        ),
        encoding="ascii",
    )
    (array_path / "0.0.0").write_bytes(b"non-empty")

    monkeypatch.setenv("VESUVIUS_CACHE_DIR", str(tmp_path / "cache"))
    first = build_chunk_occupancy(str(array_path), chunks=(2, 2, 2), shape=(4, 4, 4), use_cache=True)
    assert first.sum() == 1

    (array_path / "1.1.1").write_bytes(b"non-empty")
    second = build_chunk_occupancy(str(array_path), chunks=(2, 2, 2), shape=(4, 4, 4), use_cache=True)
    assert second[1, 1, 1]
    assert second.sum() == 2


def test_local_relist_leaves_shared_override_untouched(tmp_path, monkeypatch):
    zarray = {
        "zarr_format": 2,
        "shape": [4, 4, 4],
        "chunks": [2, 2, 2],
        "dtype": "|u1",
        "compressor": None,
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": ".",
    }
    source = tmp_path / "source.zarr" / "0"
    mirror = tmp_path / "mirror.zarr" / "0"
    for array_path in (source, mirror):
        array_path.mkdir(parents=True)
        (array_path / ".zarray").write_text(json.dumps(zarray), encoding="ascii")
        (array_path / "0.0.0").write_bytes(b"non-empty")
    (source / "1.1.1").write_bytes(b"non-empty")

    override = tmp_path / "shared" / "chunk-occupancy.npz"
    monkeypatch.setenv("VESUVIUS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv(ENV_OVERRIDE_URL, str(override))
    assert build_chunk_occupancy_main(["--volume-path", str(source), "--output", str(override)]) == 0
    with np.load(override) as data:
        assert data["occupancy"].sum() == 2

    partial = build_chunk_occupancy(str(mirror), chunks=(2, 2, 2), shape=(4, 4, 4), use_cache=True)
    assert partial.sum() == 1
    with np.load(override) as data:
        assert data["occupancy"].sum() == 2


def test_local_relist_does_not_seed_empty_override(tmp_path, monkeypatch):
    zarray = {
        "zarr_format": 2,
        "shape": [4, 4, 4],
        "chunks": [2, 2, 2],
        "dtype": "|u1",
        "compressor": None,
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": ".",
    }
    source = tmp_path / "source.zarr" / "0"
    mirror = tmp_path / "mirror.zarr" / "0"
    for array_path in (source, mirror):
        array_path.mkdir(parents=True)
        (array_path / ".zarray").write_text(json.dumps(zarray), encoding="ascii")
        (array_path / "0.0.0").write_bytes(b"non-empty")
    (source / "1.1.1").write_bytes(b"non-empty")

    override = tmp_path / "shared" / "chunk-occupancy.npz"
    monkeypatch.setenv("VESUVIUS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv(ENV_OVERRIDE_URL, str(override))
    partial = build_chunk_occupancy(str(mirror), chunks=(2, 2, 2), shape=(4, 4, 4), use_cache=True)
    assert partial.sum() == 1
    assert not override.exists()

    full = build_chunk_occupancy(str(source), chunks=(2, 2, 2), shape=(4, 4, 4), use_cache=True)
    assert full.sum() == 2
