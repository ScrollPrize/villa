# Shared projection cache

Use one directory on a **local filesystem** for experiments on the same machine. All native readers,
including the Python bindings, can share it. The cache is opt-in. It stores the raw bytes requested for
masters, HDF5 metadata, detector rows and compressed chunks. Local HDF5 and Zarr data stay in their
original files. CPU and CUDA reconstructions use the same input bytes.

## Enable it

Set the environment before starting calibration, reconstruction or Python.

```sh
export VC_TOMOGRAPHY_PROJECTION_CACHE="$HOME/.cache/vc_tomography/projections"
vc_tomography_reconstruct "$PROJ" --fractions 0.5 --tag first
VC_TOMOGRAPHY_CACHE_OFFLINE=1 vc_tomography_reconstruct "$PROJ" --fractions 0.5 --tag replay
```

In Python, configure the same directory before opening readers. `vt.projection_cache()` returns the
active cache, including one selected through the environment.

```python
from pathlib import Path
import vc_tomography as vt

cache = vt.ProjectionCache(str(Path.home() / ".cache/vc_tomography/projections"))
vt.set_projection_cache(cache)
# Open scans and run calibration or reconstruction.
print(cache.stats())
```

In C++, include `vc_tomography/projection_cache.hpp` and call
`vc_tomography::set_projection_cache(std::make_shared<vc_tomography::ProjectionCache>(directory))`.
Configure each worker process separately after it starts. Do not switch caches while readers are active.
Pass `None` in Python or `nullptr` in C++ to disable the cache.

| Environment variable | Default | Meaning |
|---|---|---|
| `VC_TOMOGRAPHY_PROJECTION_CACHE` | unset | Shared directory, separate from `--cache_dir` for calibration and `--stream_dir` for temporary files |
| `VC_TOMOGRAPHY_CACHE_OFFLINE` | `0` | `1` prevents remote projection requests and requires cached coverage |
| `VC_TOMOGRAPHY_CACHE_MAX_BYTES` | `34359738368` | Maximum new payload stored across the directory, 32 GiB |
| `VC_TOMOGRAPHY_CACHE_MIN_FREE_BYTES` | `17179869184` | Free space to reserve when admitting new payloads, 16 GiB |

The constructor accepts the corresponding `offline`, `max_bytes` and `min_free_bytes` arguments. Use the
same limits in all writers. Existing files indexed by reference do not consume the payload budget.
SQLite metadata, journal and checkpoint space are additional. A full cache bypasses new writes and
continues serving reads. It never evicts projections. Offline mode still allows local writes on
writable storage. An existing cache on read-only storage opens with `cache.read_only` set. Keep
SQLite's `-shm` and `-wal` files with the database so these readers can participate safely.

For HTTP/S3 the cache replaces temporary whole-file staging. A live reader checks the folder listing
once per process and reads only missing ranges. The object identity includes the canonical URL, size
and strong ETag. A changed response fails before publication. A listing without a strong ETag permits
online reads without persistent reuse. SFTP continues to use its own transport and is unavailable in
offline mode. Remote access uses the application's usual public S3 listing protocol.

`stats()` reports shared totals for stored payload, indexed bytes and indexed files. It also reports
bytes served from the cache, fetched, written and bypassed through that handle. The reconstruction
manifest records the latter four counters under `projection_cache`. The `remote` counters include listing
traffic. A cached slice does not guarantee that every other slice or calibration range is present.

## Mount an existing sparse mirror

```python
cache.index_mirror("s3://bucket/dataset/projections/", "/data/mirror")
vt.set_projection_cache(cache)
```

Register a **trusted, stationary** mirror before opening readers. Its `_ranges.log` must contain one
newline-terminated record per downloaded interval, with tab-separated full object key, inclusive byte
start and exclusive byte end. For example, `dataset/projections/tile/det.h5` maps to
`/data/mirror/tile/det.h5`. Overlapping records are merged. Multiple prefixes can point to the same
data. Registration reads the log and indexes file references. It does not copy the projection data.

A mounted prefix is a pinned snapshot even in online mode. A gap raises a cache miss with its missing
byte interval. Unlogged sparse holes are never treated as detector zeros. A local detector path registered
in the index uses the same checks. The cache checks backing file identity, size and modification time.
If the mirror is extended, stop readers and register the updated log again for each prefix. Keep all
backing files in place. Two unrelated partial files for one object cannot be joined safely without an
authoritative version.

## Share processed strips

Processed data is opt-in. Choose a key for one acquisition, detector, stretch, calibration and processing
recipe. Include the flat-field version, filter parameters, scale, column origin, orientation and boundary
conditions that affect the values. When filtering depends on the original window, distinguish its context
in the key. Use the original frame numbers and physical detector rows for every view. Angles repeat along
a helix and cannot identify a measurement.

```python
import numpy as np

# Select only the frames permitted for this experiment.
frames = np.ascontiguousarray(frame_numbers, dtype=np.int64)
row0 = np.ascontiguousarray(first_detector_rows, dtype=np.int32)
key = "acquisition-v1/tile0/stretch2/full-width/normalized-flats-v3/line-integrals"

def compute(missing_frames, starts):
    return session.line_integrals(0, 2, missing_frames, starts, height, 0, columns)

values = cache.get_or_compute_rows(key, frames, row0, height, columns, compute)
```

The callback receives only incomplete frame windows, in request order, and returns a contiguous
native `float32[frames, height, columns]` array. It recomputes each incomplete window in full, so the
filter sees the same boundaries. Matching overlaps are reused. A bitwise conflict rejects the write.
Call in bounded batches. Keep the experiment's training and validation lists separate.

Use `cache.index_npy(key, frames, row0, path)` in Python to register a contiguous float32 NumPy file
in place. The C++ equivalent `index_rows` takes the height, column count, path and byte offset of the
first pixel. `store_rows` stores only missing data and returns false when over budget. `row_keys()` lists
the available key and column-count pairs. `contains_rows` reports coverage per frame. `read_rows`
requires complete coverage and supports reordered subsets and narrower row windows.

## Verification

Run `python -m pytest -q tests/test_projection_cache.py tests/test_reconstruct_tool.py::test_shared_projection_cache_reconstructs_offline`
with the built extension and reconstruction executable. The latter compares a local reconstruction
against two independent processes sharing a cache, the second with the server shut down.
