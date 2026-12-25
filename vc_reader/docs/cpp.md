# C++ API

The native APIs expose the same reader, sampling, geometry, and transform
implementations used by Python. They do not depend on Python, nanobind, Qt,
Torch, or volume-cartographer. CPU and CUDA builds use the same public headers.

## Build and consume

From `villa/vc_reader`:

```sh
cmake -S . -B build-native -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DVC_READER_BUILD_PYTHON=OFF -DVC_READER_ENABLE_CUDA=OFF \
  -DVC_READER_BUILD_NATIVE_TESTS=ON -DVC_READER_BUILD_EXAMPLES=ON
ninja -C build-native
ctest --test-dir build-native --output-on-failure
cmake --install build-native --prefix /path/to/prefix
```

The native suite includes `test_native_shared_algorithms`, covering cache
eviction, filter boundaries and accumulation precision, interpolation,
percentiles, storage transforms, dtype encoding, and atomic publication. Run
just these checks with `ctest --test-dir build-native -R shared_algorithms
--output-on-failure`.

For CUDA, set `VC_READER_ENABLE_CUDA=ON` and choose
`CMAKE_CUDA_ARCHITECTURES` for the deployment GPU. CUDA discovery defaults to
auto-detection when the option is omitted. Configure also compiles a small probe
of the CUB and libcu++ features the backend uses. A toolkit that fails it is
treated as unavailable: auto-detection then builds without CUDA and prints a
warning, and an explicit `ON` stops with an error. The toolkit supplies CUDA
Runtime and cuFFT. No Python development files are needed when Python is disabled.

Native headers and shared CPU scheduling require Boost headers; the MPMC queue does not link a Boost runtime library. Install `libboost-dev` on Ubuntu or `boost` with Homebrew. The installed headers target propagates the dependency to C++ consumers.

Reader dependencies are libcurl, c-blosc, zstd, zlib, LZ4, SQLite, libtiff, libpng,
libjpeg, nlohmann-json, and VC-Delta3D. The volcomp codec is vendored under `third_party/volcomp`. CMake uses an installed VC-Delta3D package or fetches its pinned
revision. A transforms-only build uses `VC_READER_BUILD_READER=OFF` and needs
none of these reader dependencies.

An installed consumer needs only C++20 and the exported targets:

```cmake
cmake_minimum_required(VERSION 3.22)
project(example LANGUAGES CXX)
find_package(vc_reader CONFIG REQUIRED)
add_executable(example main.cpp)
target_link_libraries(example PRIVATE vc_reader::reader vc_reader::transforms)
```

Set `CMAKE_PREFIX_PATH=/path/to/prefix` when configuring that consumer. The
same targets are available with `add_subdirectory`. `vc_reader::reader` and
`vc_reader::transforms` propagate their dependencies, include paths, and CUDA
compile definitions. Link the target for every API you use. Do not define
`VC_READER_CUDA` manually. CUDA-enabled builds additionally export
`vc_reader::reader_cuda` and `vc_reader::transforms_cuda`; the primary targets
already link them. The Python extensions link those same CUDA libraries.

## API coverage

| Header | API | CPU and CUDA coverage |
| --- | --- | --- |
| `vc_reader/reader.hpp` | `vcr::sheetNormals`: sheet normals of an opened uint8 or float32 array; Zarr metadata normalization | CPU; `sheet_normal::sample_cuda` on the device |
| `vc_reader/zarr.hpp` | `vcr::zarr`: parse array metadata, resolve access (anonymous, basic, signed S3), open arrays and OME-Zarr groups with decoded/VC3D disk caches online or offline, write local v2/v3 arrays (`Writer`) and attributes | CPU readers; connect an opened array to `reader_cuda::Reader` for CUDA |
| `vc_reader/composite.hpp` | `vcr::composite::reduce`: one value per pixel from a stack of sampled layers (mean, max, min, median, minabs, alpha, Beer-Lambert), with an iso cutoff | CPU and `composite::cuda` (device inputs and outputs) |
| `vc_reader/computed.hpp` | `vcr::computed::open`: an `Array` whose chunks a callback computes from other data, persisted in a decoded disk cache named by the computation's identity | Register with the service and sample like any array, on CPU and CUDA |
| `vc_reader/sftp.hpp` | `vcr::sftp`: SFTP sessions, the pooled `Fetcher` behind `sftp://` reads, directory listing | Transport only |
| `vc_reader/array.hpp` | `vcr::Array`, `ArraySpec`, `MemoryCache`, `DiskCache`, HTTP/auth options, region reads, point reads, nearest/linear sampling, affine reads | Full existing CPU reader; connect the same array to `reader_cuda::Reader` for CUDA |
| `vc_reader/sampling.hpp` | `aligned::Plan` and `PointPlan`, `projection::Plan`, `geometry::Curves` and `Voxels`, sheet-normal kernels | Existing CPU algorithms and CUDA launch APIs, including surface projection, curves and voxel membership |
| `vc_reader/transforms.hpp` | All `transforms::Op` alternatives, parameter types, `Pipeline`, `Sample`, `Plan`, `save_plan`, `load_plan` | Full transform catalog; `cpu`, `cuda` and `auto` pipeline backends |
| `vc_reader/cuda.hpp` | Device storage, borrowed storage, stream scope, completion, resident transform input/output sessions, device sample and batch runs | CUDA only |
| `vc_reader/cuda_reader.hpp` | `reader_cuda::Reader`, region/affine grids, point plans, resident sampling, cache statistics; optional scalar CZYX channel | CUDA uint8, including the same reader's CPU/upload fallback |

For a packed uint8 CZYX array, construct `reader_cuda::Reader(array, pool, channel)`
(or `Reader(array, budget, device, channel)`). All requests still use spatial ZYX
triples. Readers for different channels share the original decoded multichannel
RAM chunks; each uploads only its scalar bricks, sharing the pool's VRAM budget.
For grid sampling, set `Level::channel` to the same channel as its CUDA reader.
Python exposes this as `reader.cuda(channel=...)`; `reader.grid_level(cuda=gpu)`
inherits that selection. No extracted volume or additional disk cache is created.

The `vc_reader/native/` include tree contains the underlying typed APIs,
including individual transform operators and CPU/CUDA kernels. These are
published from the implementation headers, so there is only one implementation
to maintain. Python binding headers are not installed. This is a source-level
C++ interface: rebuild consumers when updating the package.

The transform catalog and parameter meanings are documented in the main
[README](../README.md). Native operators are the structs under
[`transforms/ops`](../src/cpp/transforms/ops), and `transforms::Op` in
[`pipeline.hpp`](../src/cpp/transforms/pipeline.hpp) enumerates all of them.
CUDA dispatch checks every operator at compile/link time.

The general array API accepts an `ArraySpec`. This exposes the existing cache,
authentication, storage-layer and sampling controls directly. Catalog lookup,
Python DLPack wrappers are not C++ types. `vcr::zarr::openPyramidLevel` opens a
level of local, HTTP/S3 and `sftp://` arrays of any dtype, with the access in its options.

Every HTTP request of a process goes through one client lookup,
`vcr::httpClient(options)`: readers with the same credentials and limits share
one client, and with it its `connections` request slots. No component keeps
clients of its own. Open connections, TLS sessions and DNS answers are shared
process-wide below the clients. A client's credentials are fixed; a reader
whose keys were refreshed asks for the client of the new keys. A forked child
gets clients of its own.

`sftp://[user@]host[:port]/path` (and the `ssh://` alias) work wherever an
HTTP URL does, including `ArraySpec::remote_url` and `source_root`. Requests
go through the system OpenSSH `ssh` program (`ssh -s host sftp`), so
`~/.ssh/config`, keys, the agent, ProxyJump and `known_hosts` apply; nothing is
mounted. `vc_reader/sftp.hpp` exposes the session, the pooled `Fetcher` the
reader uses (at most 8 sessions per host, transport failures retried, a missing
file reads as not stored) and directory listing. Without an
`sftp::setAuthenticator` callback, ssh runs in batch mode and never prompts.

`sftp::Forward("ssh://[user@]host:8750")` owns a TCP forward to port 8750
on the remote host's loopback interface. `sftp://` is accepted as an alias in
this service context; file paths are rejected and the explicit port is the
**service port**, while OpenSSH configuration supplies the SSH login port.
`Forward::endpoint()` returns the temporary local HTTP endpoint. Keep the object
alive while using it; destruction closes the SSH process and listener. It uses
the same authenticator, keys and host verification as SFTP, without starting a
remote command. Recreate the forward after an SSH disconnect. In Python this
class is available as `vc_reader.SshForward(endpoint)` with an `endpoint` property.
Interactive prompts are supported on Linux/macOS; Windows uses keys and the agent.

## Opening and writing Zarr arrays

```cpp
#include <vc_reader/zarr.hpp>

namespace zarr = vcr::zarr;
zarr::OpenOptions options;
options.access = zarr::resolveAccess("s3://bucket/scan.zarr");  // anonymous for public channels
options.cacheDirs = {"/data/cache", "vc3d"};                    // reuse decoded and VC3D caches
auto group = zarr::Group::open("s3://bucket/scan.zarr", options);
auto level2 = group.array(group.levels().at(2));
std::vector<std::uint8_t> crop(64 * 64 * 64 * level2.meta.itemsize());
level2.array->read_many({{0, 0, 0}}, {{64, 64, 64}}, {crop.data()});
// Level-0 voxel coordinate of level-2 voxel z = 10: 4 * 10 + 1.5 for a scale-only
// (block-reduced) level; use fromLevel0 to sample level 2 at level-0 coordinates.
const double z0 = level2.placement.toLevel0(0, 10);

zarr::CreateOptions create;
create.shape = {1024, 1024, 1024};
create.chunks = {128, 128, 128};
create.compressor = "zstd";
auto out = zarr::Writer::create("/data/out.zarr/0", create);
out.writeRegion({0, 0, 0}, {64, 64, 64}, crop.data());
```

The opener and the Python reader share one implementation, including cache
discovery. An open takes a path or a URL and nothing else about the store.

A remote store is immutable to its readers, so everything read from it is kept
and never asked for again: in the process's memory, and on disk under
`OpenOptions::cacheDirs`, in one folder per node at the URL's own place
(`<cache dir>/<scheme>/<host or bucket>/<path>/`).

| What | Kept as | When the store has none |
|---|---|---|
| chunks | the decoded cache array in the node's folder | `<key>.missing` |
| the store's files: Zarr documents (`.zarray`, `zarr.json`, `.zgroup`, `.zattrs`, `.zmetadata`) and sidecars (`meta.json`, `metadata.json`) | `.vc_reader_source/<name>` in the node's folder | `.vc_reader_source/<name>.missing` |

The cached chunks are stored decoded, not as the store publishes them, so the
node's folder has two kinds of metadata at fixed places: the cache array's own
`.zarray`/`.zattrs` (how the chunks are stored there, and the source URL) and,
under `.vc_reader_source/`, the store's files as published. The cache key is
the node's location alone: an array's group is not part of it.

- A read asks the process, then the disk caches, then the store.
  `OpenOptions::offline` is the same without the store; the disk lookup is the
  same in both modes.
- A probe for one of several files (`.zarray` or `zarr.json`) looks in the
  process and on disk for all of them before it asks the store for any.
- Without cache directories only the process keeps what it read. A file a
  cache directory should hold but could not take (disk full) is not
  remembered: the next read asks the store again and offers it again.
- What the process remembers is its own: a forked child starts with nothing
  remembered and reads from the disk caches.
- A kept "missing" is as final as a kept file.
- Cached chunks are used when they fit the array: data type, shape, chunk
  shape, key separator and fill value, checked against the cache array's own
  `.zarray`. This guards against a corrupt or foreign cache folder; it does
  not detect a changed store.
- A file that should be JSON and is not (a kept document, a cache folder's
  `.zarray`, VC3D's `cache.json`) is an error naming the file, never taken for
  absent.
- Local stores keep nothing: their files are read at every call.
- A failed request (no connection, a server error, no permission) is an error
  and is never kept as an answer.
- A remote store never changes. Nothing re-reads one, and no interface has a
  refresh for a store. Not supported: a store that changes after it was read,
  including one published later at a location that was read while it had
  nothing.
- A group's children are listed once and kept with its files, so they are the
  same online and offline.
- An array opened by its own location is described by its own documents. A
  node with none of its own (`.zarray`, `zarr.json`, `.zgroup`; offline: none
  kept) is looked up in the consolidated metadata (`.zmetadata`) of the
  nearest group above it that has one, with its attributes. So an array a
  group read opens offline by its own location too, and a store that
  publishes an array only in consolidated metadata is read either way. A
  group opens its arrays from its consolidated metadata when it has one.
- A store is kept under its location, whatever credentials or endpoint it is
  reached with: an `s3://` location read through a custom endpoint and through
  AWS shares one cache folder, files and chunks alike. Endpoints are taken to
  be mirrors of each other; two unrelated servers that use the same bucket
  name and key are not supported.
- The Open Data catalog is not a file of a store and changes as data is
  published: it has its own cache and its own refresh (`catalog::loadCatalog`),
  the only refresh there is; code that does not use catalog metadata has
  nothing to refresh. What is known
  about a volume (`volumeMetadata`) is computed at each call from the store's
  kept files and the catalog's cache, and stored nowhere of its own.

Writers encode every supported codec except LZW and replace chunk files
atomically. A `Writer` reads and writes the store itself, never a cache. A
local store is not cached, so what a process writes there it reads back as
written. Reading a remote store through the cache while it is being written is
not supported.

`CreateOptions::version` defaults to 2; set it to 3 for `zarr.json` metadata
and default `c/…` or `c.…` chunk keys, selected by `separator`. `Writer::open`
also edits v3 arrays with v2 chunk key encoding. `readAttributes` and
`writeAttributes` handle both formats; v3 attributes are stored inside
`zarr.json`, preserving its other fields. A writer cannot change a node's
Zarr format in place. Chunk data uses the byte order declared by `dtype`.
`setFillValue` updates absent-chunk fill without rewriting stored chunks;
independently opened arrays of a local store must be reopened after metadata
changes. A remote store's metadata is read once (see above), so a reader of a
remote store does not see a change written to it.

For indexed shards, set `version = 3` and `shardShape` to the outer shape in
elements, for example `{256, 256, 256}` with `{64, 64, 64}` chunks. Each shard
dimension must be a positive multiple of its chunk dimension. `chunks` and
chunk coordinates still describe the inner chunks. Indexes default to CRC32C
at the end; `shardIndexCrc` and `shardIndexEnd` select the other supported layouts.
`chunkPath` returns the containing shard file, while `chunkExists` checks the
individual index entry. Removing its last stored chunk removes the shard.

Shard updates copy unchanged encoded payloads and stream an atomic replacement;
they do not decode or allocate the entire shard. Each chunk update rewrites its
containing shard. Distinct chunk updates sharing a shard are serialized within
the process, including updates through separately opened writers. Separate
processes writing the same shard, or partial writes to the same chunk, must
coordinate externally. Local reads keep one file snapshot for the index and
payload. Remote arrays are treated as immutable. Writer-owned readers see local
changes; callers using a separate memory cache must invalidate
their cached chunks after writes.

## Transform pipelines and replay

```cpp
#include <vc_reader/transforms.hpp>

using namespace vcr::transforms;
Target image;
Sample input;
input["image"] = {Array({1, 16, 32, 32}, 'f', 4), image}; // CZYX float32
// Fill input.at("image").array.data() here.
BrightnessMultiply brightness;
brightness.factor = Uniform{0.8, 1.2};
Pipeline pipeline({brightness, Flip{"x", 0.5, 1.0}}, {{"image", image}},
                  true, "auto");
auto result = pipeline.run(input, 1234, true, false); // seed, record, profile
const auto saved = save_plan(result.plan);
auto replay = pipeline.replay(input, load_plan(pipeline.program(), saved));
```

`Array` is an owning, dtype-tagged channel-first buffer. It can also borrow
caller storage through its constructor. Copies own their data; writable
borrowed inputs require the caller to keep the memory alive through completion.
Roles include images, labels, points, vectors, validity, and directional fields.
Parameters and replay use the same seeds and serialization as Python. Treat
saved replay plans as trusted artifacts.

Host-input CUDA pipelines handle upload/download. Resident pipelines accept
`cuda::DeviceInput` maps through `cuda::begin_device`, then pass the returned
session to `Pipeline::run` or `replay`. Retain that session while accessing
`cuda::device_outputs` and `device_pyramids`. Caller-owned device buffers must
remain alive until the work completes. `cuda::run_device` validates device inputs and does
this for one sample; `cuda::run_batch` runs one invocation per leading-axis sample in shared
launches, with outputs in storage from the caller's allocator.

## CT reads and normals

```cpp
#include <vc_reader/reader.hpp>
#include <vc_reader/zarr.hpp>

auto volume = vcr::zarr::openPyramidLevel("/data/scroll.zarr", 0, {});
std::array<double, 3> point{3000.25, 4000.5, 5000.75}; // XYZ in selected level
std::array<float, 4> normal{};
vcr::sheetNormals(volume, point.data(), 1, normal.data());
// normal = XYZ unit vector, then relative eigengap. Invalid support is zero.
```

The estimator needs complete 109³ context. Image arithmetic and normal outputs
use float32; global coordinates retain float64 until their integer lattice
origin has been removed. The recipe and numerical behavior match the Python
sheet-normal API. Normals are unsigned.

[`examples/ct_normals.cpp`](../examples/ct_normals.cpp) is a complete native
client: it reads the same real CT through CPU and CUDA readers, runs both normal
kernels, and compares their output. Build it with `VC_READER_BUILD_EXAMPLES=ON`:

```sh
build-native/vc_reader_ct_normals /data/scroll.zarr 0 3000.25 4000.5 5000.75
```

A `reader_cuda::Reader` borrows the opened `Array`: it and any work in progress
must finish before the `OpenedArray` is destroyed. CUDA reader results own their
device storage independently.

Low-level sampling APIs take explicit pointer/shape/dtype descriptors; callers
must supply buffers of the declared sizes and the correct host/device placement.
Array/grid coordinates are ZYX; sheet normals and geometry coordinates are XYZ.
CUDA operations use the calling thread's `device::StreamScope`. Use
`device::complete()` before reading asynchronous outputs on the host or passing
them to work on another stream without an event dependency. CUDA objects must
be created after a process fork.

## Binary image analysis

Link `vc_reader::thinning` (also linked by `vc_reader::reader` and
`vc_reader::transforms`). It has no OpenCV or Python dependency. The public headers
are `thinning.hpp`, `distance_transform.hpp`, and `components.hpp`.

```cpp
#include <vc_reader/thinning.hpp>
#include <vc_reader/components.hpp>

std::vector<std::uint8_t> output(rows * cols);
vcr::thinning::skeleton(mask.data(), output.data(), rows, cols, 1,
                       vcr::thinning::Algorithm::GuoHall);
vcr::thinning::Scratch scratch;
vcr::thinning::Traces paths;
vcr::thinning::trace(mask.data(), rows, cols, output.data(), &paths, scratch);
std::vector<std::int32_t> labels(rows * cols);
const std::size_t shape[]{rows, cols};
std::size_t count = vcr::components::label(mask.data(), shape, 8, labels.data());
```

`trace` accepts a padded input row stride and a `Backend::Cuda` option.
`cuda::traceDevice`, `cuda::skeletonDevice`, `components::cuda::label`, and
`distance::cuda::manhattanDevice` accept device pointers and complete on the
calling thread's vc_reader stream. Host entry points include transfers. Skeleton
calls accept a count of independent YX slices; components and distances take a
2D/3D shape. Dimensions and pointer contracts are documented in the headers.
CUDA trace grids require at most `UINT32_MAX` pixels (half that when returning
polylines). Component labels are int32, numbered 1..count as `scipy.ndimage.label`
numbers them; CUDA labelling requires at most `INT32_MAX` voxels. All buffers
must fit memory. CUDA tracing uses several image-sized work arrays and up to
256 MiB of path proposals, plus final path storage when requested.

`transforms::ConnectedComponents` produces int32 label fields (`connectivity`, 0 for full);
`transforms::RidgeTrace` produces uint8 visit-index fields. `MedialSurface.method`
selects the shared skeleton algorithm. These transforms accept explicit `on`
fields or default to label targets and keep intermediate CUDA arrays resident.

## Patch-lattice views

Link `vc_reader::views` and include `views.hpp` for self-supervised view
construction on a token lattice: orientation ids, token support, teacher/student
placement, token correspondence, token masks and masked-cell fill. Each seed
draws from its own SplitMix64 stream; the header documents the order of draws.
`views::cuda::tokenSupport`, `correspondence` and `maskPatchCells` take device
pointers (correspondence pairs stay on the host) and enqueue on the calling
thread's vc_reader stream without waiting; order consumers on that stream or
call `device::complete()`. CPU and CUDA correspondence results are identical.
