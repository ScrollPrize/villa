"""finalize_logits visits only the output chunks that overlap a chunk stored in the input.

Merged logits have the shape of the whole volume; a `--bbox` run stores only the region's
chunks and the rest reads as the fill value, which finalization skips as empty. Visiting
every chunk position therefore writes the same output as visiting only the stored ones.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pytest
from vc_reader.reader import ZarrWriter, open_zarr

import vesuvius.models.run.finalize_outputs as finalize_outputs
from vesuvius.models.run.finalize_outputs import FinalizeConfig, chunks_with_input, finalize_logits

SHAPE = (2, 64, 64, 96)  # (C, Z, Y, X); 4 x 4 x 6 chunks of 16^3
CHUNKS = (1, 16, 16, 16)


def merged_logits(path):
    """A sparse merged-logits store: one region inside a chunk, one across chunk boundaries."""
    store = ZarrWriter.create(path, shape=SHAPE, chunks=CHUNKS, dtype=np.float16, fill_value=0,
                              cname="zstd", level=1, skip_empty=True)
    rng = np.random.default_rng(0)
    for z, y, x in [(slice(2, 14), slice(18, 30), slice(34, 46)), (slice(40, 56), slice(40, 60), slice(70, 90))]:
        region = (slice(None), z, y, x)
        store[region] = rng.normal(0, 3, size=store[region].shape).astype(np.float16)
    return path


def run(monkeypatch, input_path, output_path, list_chunks=True, **kwargs):
    """finalize_logits, returning the chunk indices it handed to the worker pool."""
    visited = []

    class RecordingPool(ProcessPoolExecutor):
        def submit(self, fn, *args, **kw):
            visited.append(args[0]['indices'])
            return super().submit(fn, *args, **kw)

    with monkeypatch.context() as m:
        m.setattr(finalize_outputs, "ProcessPoolExecutor", RecordingPool)
        if not list_chunks:
            m.setattr(finalize_outputs, "chunks_with_input", lambda *args: None)
        finalize_logits(input_path, output_path, num_workers=1, verbose=False, **kwargs)
    return set(visited)


def files(path):
    return sorted(os.path.relpath(os.path.join(d, f), path) for d, _, fs in os.walk(path) for f in fs)


@pytest.mark.parametrize("mode, threshold, chunk_size", [
    ("binary", None, None),
    ("binary", 0.5, None),
    ("multiclass", None, None),
    ("binary", None, (24, 24, 24)),  # output chunks that do not line up with the input's
    ("binary", 0.5, (16, 32, 8)),
])
def test_only_chunks_with_input_are_visited(tmp_path, monkeypatch, mode, threshold, chunk_size):
    merged = merged_logits(str(tmp_path / "merged.zarr"))
    input_files = files(merged)
    kwargs = dict(mode=mode, threshold=threshold, chunk_size=chunk_size)
    every = run(monkeypatch, merged, str(tmp_path / "every.zarr"), list_chunks=False, **kwargs)
    listed = run(monkeypatch, merged, str(tmp_path / "listed.zarr"), **kwargs)

    out_chunks = chunk_size or CHUNKS[1:]
    grid = [-(-n // c) for n, c in zip(SHAPE[1:], out_chunks)]
    assert len(every) == np.prod(grid)
    # The output chunks whose box intersects a stored input chunk's box, and nothing else.
    boxes = [[(i * c, min((i + 1) * c, n)) for i, c, n in zip(index[1:], CHUNKS[1:], SHAPE[1:])]
             for index in ZarrWriter.open(merged).stored_chunks()]
    expected = {position for position in product(*map(range, grid))
                if any(all(p * o < hi and lo < (p + 1) * o for p, o, (lo, hi) in zip(position, out_chunks, box))
                       for box in boxes)}
    assert listed == expected
    assert len(listed) < len(every)

    a, b = open_zarr(str(tmp_path / "every.zarr")), open_zarr(str(tmp_path / "listed.zarr"))
    assert np.count_nonzero(a[...]) > 0
    np.testing.assert_array_equal(a[...], b[...])
    assert files(str(tmp_path / "every.zarr")) == files(str(tmp_path / "listed.zarr"))
    for key in ("total_chunks", "empty_chunks_skipped", "empty_chunk_percentage"):
        assert a.attrs[key] == b.attrs[key]
    assert files(merged) == input_files  # listing the input writes nothing into it


def test_fill_value_that_is_not_skipped_visits_every_chunk(tmp_path):
    """Binary finalization does not skip an all-NaN chunk, so absent chunks of a NaN-filled input
    are visited as before; so is every chunk of an input without a fill value."""
    merged = merged_logits(str(tmp_path / "merged.zarr"))
    store = open_zarr(merged)

    class OtherFill:  # the same array with another fill value
        shape, chunks, dtype = store.shape, store.chunks, store.dtype

        def __init__(self, fill_value):
            self.fill_value = fill_value

    assert chunks_with_input(merged, store, CHUNKS[1:], FinalizeConfig()) is not None
    assert chunks_with_input(merged, OtherFill(0.0), CHUNKS[1:], FinalizeConfig()) is not None
    assert chunks_with_input(merged, OtherFill(np.nan), CHUNKS[1:], FinalizeConfig()) is None
    assert chunks_with_input(merged, OtherFill(None), CHUNKS[1:], FinalizeConfig()) is None
    # Multiclass skips a finalized chunk whose bytes are all equal, which an all-NaN one is.
    assert chunks_with_input(merged, OtherFill(np.nan), CHUNKS[1:], FinalizeConfig(mode="multiclass")) is not None


def test_store_that_cannot_be_listed_visits_every_chunk(tmp_path, monkeypatch, capsys):
    merged = merged_logits(str(tmp_path / "merged.zarr"))
    every = run(monkeypatch, merged, str(tmp_path / "every.zarr"), list_chunks=False)

    def unlistable(self):
        raise PermissionError("listing denied")

    monkeypatch.setattr(ZarrWriter, "stored_chunks", unlistable)
    assert run(monkeypatch, merged, str(tmp_path / "unlisted.zarr")) == every
    assert "visiting every chunk" in capsys.readouterr().out
    np.testing.assert_array_equal(open_zarr(str(tmp_path / "every.zarr"))[...],
                                  open_zarr(str(tmp_path / "unlisted.zarr"))[...])


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any directory")
def test_store_that_cannot_be_listed_completely_visits_every_chunk(tmp_path, monkeypatch):
    merged = merged_logits(str(tmp_path / "merged.zarr"))
    os.chmod(merged, 0o311)  # chunks readable by name, directory not listable
    try:
        visited = run(monkeypatch, merged, str(tmp_path / "out.zarr"))
    finally:
        os.chmod(merged, 0o755)
    assert len(visited) == 4 * 4 * 6
    assert np.count_nonzero(open_zarr(str(tmp_path / "out.zarr"))[...]) > 0


def test_parts_visit_every_chunk(tmp_path, monkeypatch):
    """--num_parts: each part would list the whole store, so parts read every chunk in their Z range."""
    merged = merged_logits(str(tmp_path / "merged.zarr"))
    run(monkeypatch, merged, str(tmp_path / "whole.zarr"))
    visited = [run(monkeypatch, merged, str(tmp_path / "parts.zarr"), num_parts=4, part_id=part)
               for part in range(4)]
    assert all(len(part) == 4 * 6 for part in visited)
    np.testing.assert_array_equal(open_zarr(str(tmp_path / "whole.zarr"))[...],
                                  open_zarr(str(tmp_path / "parts.zarr"))[...])
