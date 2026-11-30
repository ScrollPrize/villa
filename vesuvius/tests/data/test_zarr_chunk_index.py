import json

import numpy as np

from vesuvius.data.zarr_chunk_index import ENV_OVERRIDE_URL, build_chunk_occupancy
from vesuvius.scripts.build_chunk_occupancy import main as build_chunk_occupancy_main


def test_sidecar_cache_hit_is_materialized_to_override(tmp_path, monkeypatch):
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
    first = build_chunk_occupancy(
        str(array_path),
        chunks=(2, 2, 2),
        shape=(4, 4, 4),
        use_cache=True,
    )
    assert first is not None
    assert (array_path / ".chunk_occupancy.npz").exists()

    override = tmp_path / "shared" / "chunk-occupancy.npz"
    monkeypatch.setenv(ENV_OVERRIDE_URL, str(override))
    second = build_chunk_occupancy(
        str(array_path),
        chunks=(2, 2, 2),
        shape=(4, 4, 4),
        use_cache=True,
    )

    assert second is not None
    assert second.shape == first.shape
    assert override.exists()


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
