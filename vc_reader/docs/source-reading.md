# Reading label sources

`Source.open()` reads local, HTTP(S), and S3 Zarr arrays/groups, PNG, JPEG,
TIFF, and explicitly ordered stacks of 2D files. It exposes `shape`, `dtype`,
`axes`, NumPy-style indexing, `companions`, `resolved`,
`stats()`, and `close()`. The source descriptor stays immutable.

Zarr sources use the existing C++ reader, authentication, memory cache,
chunk planning, disk cache, and worker lifecycle. Remote image
files use that same HTTP/S3 transport and directory budget. Decoding uses libtiff,
libpng and libjpeg, in the native library; a TIFF compression this libtiff lacks is
named in the error. The reader is `vcr::sources::SourceReader` for C++ callers.

```python
from vc_reader import Encoding, Source, Storage
from vc_reader.reader import DecodedCache

source = Source(
    'annotation', Storage('/data/annotation.png', 'png'),
    role='label', axes=('y', 'x'),
    encoding=Encoding('integer', ((0, 0), (255, 1)), 'uint8'),
)
cache = DecodedCache(max_bytes=256 << 20, max_decode_bytes=256 << 20)
with source.open(decoded_cache=cache) as reader:
    labels = reader[100:164, 200:296]
```

Published ink-label descriptors select pyramid level zero, including their
separately named supervision and validation arrays:

```python
source = volume.labels.ink().source
with source.open(cache_dir='/data/label-cache', cache_max_bytes=1 << 30,
                 memory_cache=64 << 20, threads=1) as reader:
    labels = reader[100:228, 200:328]
    supervision = reader.companions['supervision'][100:228, 200:328]
```

Companion names do not choose training splits or merge masks with validity.
An explicit `same_grid` binding checks spatial shape and available transforms
before inheriting the parent's placement. Changing a parent selection does not
silently change independently declared companion selections: declare matching
companion grids when choosing a different pyramid level.

## Plain image files

`vc_reader.images` needs no descriptor. `read(path)` is the whole file, `read(path, page=0)` one
page, `open(path)` a `SourceReader` for windows; they take the first series and level and name a page
stack's axes `z, y, x`. `memmap(path)` maps a local uncompressed single-page TIFF, or with `shape` and
`dtype` creates one of zeros and maps it. `write_tiff(path, image, compression=, tile=)` writes
atomically (none, lzw, deflate, packbits, zstd; a third axis of more than 4 is pages), and
`TiffWriter(path, shape, dtype, tile=, compression=)` writes one too large to hold, tile by tile.
They are `vcr::sources::imageSource`, `readImage`, `readImagePage`, `tiffMapping`, `writeTiff`, `TiffWriter` in C++.

## Values and selection

Indexing follows `reader.axes` and `reader.shape`, including the channel axis:
CYX sources use `reader[channel, y0:y1, x0:x1]`, and YXC sources use
`reader[y0:y1, x0:x1, channel]`. Integers remove axes; slices preserve them.
Unit-step slices, negative indices, omitted trailing axes, and `...` follow
NumPy bounds rules. Slice bounds clip; out-of-range integers raise `IndexError`.
Stepped slices, boolean/array indexing, and `None` are not supported.

Opening-time channels/time selection uses
`source.with_selection(channels=(2, 0), time=0)`. Channel names are supported when
metadata supplies them. Time selection removes the time axis; singleton
channels remain. `with_selection` replaces the selection, so include an existing
level/series selection when changing channels or time.

Zarr group children and ambiguous TIFF series/levels require explicit selection.
For example, `source.with_selection(level=0)` or
`source.with_selection(array_path='labels', series='main')`. Anonymous TIFF axes
require declarations. Explicit stacks keep their supplied order, inspect the
first plane at open, and inspect other planes only when requested.

Reader properties describe the selected, encoded output. Integer lookup keeps
axes; exact color lookup removes the channel axis. Unknown values raise unless
an explicit fallback is supplied. Raw palette PNG reads preserve indices and
expose palette/transparency metadata through `reader.palette`. RGB, alpha,
16-bit grayscale, float32 samples, and uint64 label IDs retain their values.
JPEG returns decoded samples without thresholding or assigning classes.

For padded crops, `read(start, size)` accepts spatial YX/ZYX origins and extents;
`read_many(regions)` batches those region requests. These explicit region reads
keep the requested size outside the array, without NumPy clipping or
negative-index wrapping. `Source.fill_value` belongs to the
output dtype and bypasses encoding. Otherwise Zarr uses its storage fill,
encoded when applicable, and image files use zero. Missing Zarr chunks are
in-bounds fill data and undergo normal encoding. Failed downloads, corrupt
images, and missing stack planes raise. Returned arrays remain valid after
subsequent reads, eviction, or close.

## Direct Zarr array selections

`ZarrReader` uses NumPy-style selections for indexing, dtype conversion,
destination buffers and batched reads:

```python
import numpy as np

crop = np.s_[9000:9128, 3600:3728, 3600:3728]
block = reader[crop]
float_block = reader.read(crop, dtype=np.float32)
reader.read(crop, out=buffer, dtype=np.float32)
blocks = reader.read_many([
    crop,
    np.s_[9032:9160, 3632:3760, 3632:3760],
])
```

`np.s_` builds slice selections without reading data, using the same colon
syntax as direct indexing. These methods accept integers, positive-step slices and ellipsis;
a stepped slice reads only the chunks (CUDA: bricks) that hold sampled elements.
Negative indices wrap, slice bounds clip, and integer indices remove axes.
Destination buffers must match the selected shape and requested dtype;
conversion writes directly into those buffers. Batched selections share chunk
reads and support one optional output buffer per selection.

`reader.cuda()` accepts the same selections through indexing, `read` and
`read_many`. Its arrays and optional `valid=True` masks stay on the device;
batching shares chunk uploads. CPU destination buffers are supported by
`ZarrReader`. Explicitly padded low-level geometry uses `read_region` and
`read_regions`, whose bounds are not clipped or wrapped.

## Storage metadata and placement

`reader.resolved` records the actual location/selection, selected output layout,
array-to-storage transform and units, and resolved registration. Raw reads can
remain unregistered. Contradictory axes, shapes, dtypes, frames, transforms, or
companion bindings fail with the source ID.

NGFF scale/translation metadata and available TIFF physical spacing resolve
selected grids. Unit conversion uses micrometers internally. Storage-frame
placement requires explicit `VolumeRegistration.storage_units` for dimensional
metadata. Catalog fallback placement records `volume_spacing_um` so physical
metadata can supersede an estimated scale. Unknown units and unknown
relationships between different grids/series fail rather than inventing
placement. Explicit array placement keeps its crop origin and does not acquire
an extra scale on the same grid. Corresponding-level requests require one exact
resolution match, including a published cross-volume transform when applicable.

Pyramid levels are block-reduced unless their metadata says otherwise: a level
that declares a scale but no translation is centred `(s - s0) / 2` beyond the
finest dataset's origin, because every Open Data CT pyramid is a 2x2x2 mean (level
L voxel `j` covers level-0 voxels `2^L j .. 2^L (j+1) - 1`). A declared translation
is honoured. Catalog and TIFF level fallbacks without transformations use
`Affine.block_reduced(2**level)`. Native `vcr::zarr::Group::placement` and
`OpenedArray::placement` apply the same rule for C++ consumers.

Small affine compositions use the existing Python floating-point matrices.
The regression with origin `2**26 + .25` demonstrates why float32 would lose a
required subvoxel origin. Label IDs and shard offsets use exact integers; no
bulk float64 coordinate arrays are introduced.

## Bounded I/O, decoding, and workers

Remote images stream into seekable disk files. A cache directory's budget is
unlimited until someone sets a limit, and only a limit evicts anything.
`cache_max_bytes` configures the shared directory budget for both image files
and decoded Zarr chunks; omitting it reuses a previously set limit, and
`2**63 - 1` lifts one. SQLite coordinates atomic publication and eviction across
processes. Temporary materialization without a writable cache is bounded at
1 GiB unless `cache_max_bytes` says otherwise. An image larger than the limit
raises with instructions to increase it. Metadata/index files and filesystem overhead
are separate from the payload budget.

Different image files download concurrently when the budget has room for their
in-flight reservations. Responses without a usable Content-Length reserve as
their bytes arrive, evicting only what that takes, and download one at a time on
a limited budget; an unlimited budget reserves nothing. Reducing the limit below active reservations raises; retry after
the downloads finish. Interrupted workers' reservations are reclaimed using
file locks, without removing live workers' temporary files.

A remote image file is cached at its URL's bucket path
(`<cache_dir>/<scheme>/<host or bucket>/<path>`, the decoded-chunk layout), so
mirrors laid out by bucket path are read in place. Cached files are trusted like
chunks and never revalidated; files found in place are used but not evicted.
Decoded keys include content identity. Repeated reads use pinned file handles
and avoid rehashing unchanged content. `offline=True` serves cached files/chunks
or raises `CacheMissError`; it does not fetch credentials for image-cache hits.
`cache_writes=False` uses existing files or a bounded temporary cache online.
Open descriptors remain valid if an eviction unlinks their files. Physical
blocks for an actively pinned inode can remain until its read finishes.

`decoded_cache_bytes` and `max_decode_bytes` default to 256 MiB. They control
retained image/tile data and concurrent image decode/conversion working space.
Pass one `DecodedCache` to share both limits across readers in a process;
configure limits on that object, without also passing per-reader byte limits.
Zarr retains its `memory_cache` and bounded thread/connections controls;
source selection/encoding scratch is additionally checked against
`max_decode_bytes`. Caller-owned output arrays have separate accounting.

PNG/JPEG may decode the complete image, even for a tiny crop. TIFF maps
uncompressed pages when possible and selectively decodes intersecting compressed
tiles/strips, including planar channels and separate channel pages. Dimensions
and conservative decoder/scratch estimates are checked before allocation.
Opaque codec internals prevent these estimates from being a hard OS RSS limit.
Small outputs do not retain uncached whole-image allocations.

Shared decode work is serialized, including conversions. Source readers default
to one decode/read thread per worker. Pickle stores configuration and descriptors;
fork/spawn workers reopen resources and caches lazily. Closing is idempotent and
preserves explicitly shared cache ownership.

## Zarr v3 support

The shared `ZarrReader` and `ZarrGroup` support v2 and the v3 layouts used by the
published ink labels and CT exports: regular grids, default/v2 chunk keys, bytes
serialization, optional Blosc, Zstd, gzip, zlib (`numcodecs.zlib`), LZ4
(`numcodecs.lz4`) or volcomp compression, and `sharding_indexed`. Zarr v2
arrays additionally accept LZW and vc-delta3d compressors. volcomp chunks are 128³ uint8. Unsupported codec
pipelines/storage transformers fail explicitly. Shard indexes support
little-endian bytes with optional CRC32C and either index location, following the
[Zarr sharding specification](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/index.html).

Only the index and requested compressed inner chunks are fetched. HTTP ranges
are validated; ignored ranges are rejected before accepting a whole-shard body.
Over `sftp://` the same byte ranges are read from the file; its modification
time and size stand in for the ETag.
A strong ETag binds payload ranges to the index version. Missing inner chunks
retain the normal fill/cache behavior. Decoded inner chunks use the existing
v2 disk-cache representation, including offline reads and shared budgets.

Index working storage is limited to 64 MiB. The remote reader retains shard indexes
across visits within an 8 MiB budget that also counts their bookkeeping. One index
of at most 8 MiB is always retained, alone and with its bookkeeping, as before.
Larger indexes are reread within the working limit. A retained index is reused only
for present entries under a strong ETag; a missing or invalid entry, or a weak or
absent ETag, is revalidated first.

For remote whole-chunk reads of sharded arrays, the chunks of one read are resolved
in groups of 16, in read order. Groups run concurrently on the reader's threads, as
single chunks do. Each chunk is looked up exactly as a single-chunk read looks it up:
memory cache, queued writes, partial raw `slab` and `mmap` reads and decoded disk
layers, with the same trust, and no later than a single-chunk read would look it up.
A chunk that another reader in the process is already loading is joined, as before.
The group's remaining misses from one shard are then requested together: adjacent
inner chunks share one HTTP Range request of up to 512 KiB. Unrequested gaps are
never bridged, and an HTTP 416 on a merged range falls back to individual
inner-chunk ranges. A read with a cache sends its requests to a shard only after
the cache lookups they follow: a group waits for the groups that are looking that
shard up at the time, and for the groups that have not started, one miss of the shard
is left to the shard's last group, which requests it after its own misses. That
request's revision check then comes after every cache hit the read takes from that
shard. The left miss is not claimed while it waits, so another reader that needs it
loads it, and no chunk is requested together with another group's chunks. A read
waits for chunks that other readers are loading only after all its groups have sent
their requests. A joined load that fails fails the read, as a single-chunk read does,
even when the chunk has since been cached.
Cancelable, cache-only, streaming and selective-channel reads keep the per-chunk path.

Every payload a read fetches from a shard is conditional on the index revision
(`If-Match` with a strong ETag, and the response's `Content-Range` and ETag are
checked), and all payloads a read fetches from one shard come from one revision.
A payload that the read joins from another reader's in-flight HTTP fetch carries
that fetch's shard revision and is held to the same rule: a joined payload from
another revision fails the read instead of being mixed into it. A joined load that
the other reader served from a cache carries no revision and is used as before.
A retained index may be refreshed once per shard and read, and only before the
read has used a chunk of that shard; a shard that changes after that fails the
read. Ranges already sent with the index that the refresh replaced are read
again with the refreshed index. A read that a shard change fails leaves its
reader on the index it used: the reader's later reads of that shard fail as
well, until the reader looks up another shard. A new reader reads the shard's
new index. Cache entries are trusted as before: these checks cover the payloads a read
fetches or joins, not chunks that other processes or readers cache while it runs,
so a read is not a consistent snapshot of a shared cache that is being filled
meanwhile.
Encoded payloads are capped at twice the decoded inner-chunk size plus 1 MiB.
Arrays requiring larger indexes or unusual oversized encoded payloads raise.
These limits never materialize an entire shard. Source chunk sizes and worker
counts still determine the C++ decoder's working memory.

## Run and validate

With existing dependencies and configured build directories:

```bash
AGENTS_AGENT_MODE=1 cmake --build build/cp314-cp314-linux_x86_64 --target _reader -j 2
AGENTS_AGENT_MODE=1 cmake --build /tmp/vc-reader-cuda --target _reader -j 2
AGENTS_AGENT_MODE=1 VC_READER_BUILD_DIR=/tmp/vc-reader-cuda .venv/bin/python -m unittest discover -s tests -v
AGENTS_AGENT_MODE=1 VC_READER_BUILD_DIR=build/cp314-cp314-linux_x86_64 .venv/bin/python -m unittest discover -s tests -p 'test_source*.py' -v
AGENTS_AGENT_MODE=1 VC_READER_BUILD_DIR=build/cp314-cp314-linux_x86_64 .venv/bin/python -m unittest discover -s tests -p test_zarr_v3.py -v
```

HTTP tests use loopback servers. Tests cover
exact image/label values, selection and registration, pre-decode limits,
shared budgets, eviction, atomic population, authentication/retries, offline
hits/misses, v3 range/checksum failures, and process reopening. The configured
CUDA build also runs sampling/transform/training tests. Aligned label
sampling and its CPU/CUDA equality checks are documented in
[aligned sampling](aligned-sampling.md).

See the [reader and pipeline benchmarks](../benchmarks/README.md#reader-and-pipeline-benchmarks)
for throughput measurements and cache controls.

## Compressing downloaded caches

Stop training, prefetching, and every other reader/writer using the target cache
before running this command. Keep them stopped until it finishes:

```bash
vc-reader compress-cache /path/to/volume_cache --dry-run
vc-reader compress-cache /path/to/volume_cache --workers 8 --report /tmp/compression.json
```

The target can be a cache root, Zarr group, or individual array. The command
converts only existing uncompressed, unfiltered C-order 3D uint8/uint16 Zarr v2
chunks to lossless VC-Delta3D (`quant=1`). It preserves attributes and missing
chunk markers, skips already compressed arrays, and never downloads absent
chunks. Values and their declared byte order are preserved exactly.
Report sizes count chunk payload bytes, including padded edge voxels;
allocated output bytes are also recorded separately.

Each array is converted into a sibling staging directory with bounded parallel
workers. Every chunk is decoded and compared exactly with its input; the written
payload is read back and checked. The public reader checks a stored chunk, and
source file signatures are checked again before an atomic directory exchange.
The original is removed only after the verified array is published. Allow free
space for one extra uncompressed array plus 1 GiB. Linux and macOS filesystems
must support atomic directory exchange. Byte-budgeted caches and consolidated
Zarr metadata are rejected to avoid stale accounting or codec metadata.

Ctrl+C or a conversion error before publication leaves the original array
intact and removes staging output. A forced kill can leave a hidden
`.<level>.delta3d-*` directory: before publication it holds partial output;
after publication it holds the raw original. Inspect the visible array's
`.zarray` before removing such an orphan. Completed arrays are skipped when
rerunning the command. Concurrent readers are not protected by the final source
check: they can retain old codec metadata, so stopping them is required.

Cache discovery uses the stored array metadata and supported codec, without
requiring provenance attributes or an exact copy of the source's metadata.
Shape, dtype, fill value, and chunk layout must match the requested array.
Blosc, Zstd, and LZW caches can be read; cache appends require raw or Delta3D
storage. Lossy Delta3D still requires `allow_lossy_cache=True`.
