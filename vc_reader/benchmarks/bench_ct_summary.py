"""Replay uint8, zero-filled Zarr v2 surface snapshots with exact CT parity."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numcodecs import get_codec

from vc_reader.ct_summary import CTSummaryCache


def replay(snapshots):
    meta = json.loads((snapshots[0] / ".zarray").read_text())
    shape = tuple(meta["shape"])
    chunk = tuple(meta["chunks"])
    if (
        chunk[0] != shape[0] or shape[1] % chunk[1] or shape[2] % chunk[2]
        or meta["zarr_format"] != 2 or meta["dtype"] != "|u1" or meta["order"] != "C"
        or meta["fill_value"] != 0 or meta["filters"] or meta["dimension_separator"] != "/"
    ):
        raise ValueError("Expected full-depth, spatially aligned uint8 Zarr v2 chunks")
    codec = get_codec(meta["compressor"]) if meta["compressor"] else None
    keys = [(r, c) for r in range(shape[1] // chunk[1]) for c in range(shape[2] // chunk[2])]
    cache = CTSummaryCache(shape, chunk[1:], (-15, 0, 15))
    parent = None
    previous = {}
    for generation, path in enumerate(snapshots):
        if json.loads((path / ".zarray").read_text()) != meta:
            raise ValueError("Snapshot layout changed")
        files = {key: path / "0" / str(key[0]) / str(key[1]) for key in keys}
        # The replay has no writer event log. Verify identical encoded bytes
        # up front to model the clean keys a real copy/clone writer reports.
        payloads = {key: file.read_bytes() for key, file in files.items() if file.is_file()}
        clean = [key for key in keys if payloads.get(key) == previous.get(key)]

        def load(key):
            file = files[key]
            if not file.is_file():
                return None
            payload = file.read_bytes()
            decoded = codec.decode(payload) if codec else payload
            return np.frombuffer(decoded, dtype=np.uint8).reshape(chunk)

        start = perf_counter()
        ordinary = CTSummaryCache(shape, chunk[1:], (-15, 0, 15)).summarize(generation, load)
        baseline_seconds = perf_counter() - start
        start = perf_counter()
        reused = cache.summarize(generation, load, parent=parent, clean=clean)
        reuse_seconds = perf_counter() - start
        for attr in ("valid", "histogram", "layers"):
            np.testing.assert_array_equal(getattr(ordinary, attr), getattr(reused, attr))
        print(json.dumps(dict(generation=generation, baseline_reads=ordinary.reads,
                              reuse_reads=reused.reads, baseline_seconds=baseline_seconds,
                              reuse_seconds=reuse_seconds, exact=True)))
        previous = payloads
        parent = generation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path, nargs="+", help="Ordered layers.zarr/0 directories")
    replay(parser.parse_args().snapshots)
