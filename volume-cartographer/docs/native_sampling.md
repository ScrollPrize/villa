# Lasagna channel sampling

Lasagna datasets (normals, fiber predictions, widths, embeddings) are read
through vc_reader. Each channel group's Zarr array is opened once with
`vcr::zarr::openArray` (`openLasagnaGroupArray`) through the caches of its
dataset, described next. Remote groups are cached on disk by vc_reader under
the caches' remote cache root, laid out by URL
(`<root>/<scheme>/<bucket>/<path>`), so every tool and dataset using that root
shares the cached chunks.

## Caches

A volume handle carries its cache infrastructure from the moment it is
constructed, and readers have no cache parameters of their own.

- **The infrastructure** is `vc::VolumeCaches` (`vc/core/util/VolumeCaches.hpp`):
  one decoded-chunk memory cache and the disk cache root of remote sources.
  `vc::VolumeCaches::process()` is the one instance of the process. Its memory
  cache is vc_reader's process memory cache (`vcr::cache::processMemoryCache()`),
  which vc_object_store's CT readers use as well.
- **Handles are linked at construction.** `Volume::New`, `Volume::NewFromUrl`,
  `LasagnaDataset::open`, `LasagnaDataset::openLocation` and a `LasagnaDataset`
  built from a manifest all hold the process caches (`caches()`). Nothing is
  allocated then: the memory cache is created by the first array a reader
  opens, and the remote root is resolved by the first remote read.
- **Readers take the handle.** `LasagnaNormalSampler`, `FiberPredictionField`,
  `LasagnaGroupArrays`, `openLasagnaGroupArray` and `Volume::sourceOpenOptions()`
  read through the handle's caches. None of them accepts a byte budget or a
  cache, so two readers always share: a sampler built later finds the chunks an
  earlier one decoded.
- **Derived datasets keep the caches.** Another working scale
  (`LasagnaDataset::atWorkingScale`), a changed manifest
  (`LasagnaDataset::derived`), the predicted sheet normals
  (`fiberSheetNormalDataset`) and copies read through the caches of the dataset
  they come from.
- **One budget and one remote root per process.** A tool passes its cache
  options once to `vc::VolumeCaches::configureProcess` before it reads
  (`memoryBytes`, or `memoryAvailableFraction` for a share of available memory,
  and `remoteCacheRoot`); VC3D passes its RAM cache setting when the first
  state is created, and `OpenedVolumes` holds the same cache. Without a call the
  budget is `vcr::cache::kDefaultProcessMemoryCacheBytes` (2 GiB) and the root
  is the one described under *Cache location and authentication*. A later call
  with another byte budget resizes the cache; another remote root, or a change
  to or from a share of available memory once the cache exists, throws
  `std::logic_error`.
- **Remote data always has its disk cache.** A remote volume or channel group
  cannot be opened without one: it uses the remote root of its caches.
- **Reads that keep nothing** use `Volume::uncachedSourceOpenOptions()`,
  `openLasagnaGroupArrayUncached` or `LasagnaGroupArrays::uncached`:
  metadata checks, one pass over every chunk, the stored source of a computed
  array. They open without a memory cache (the disk cache stays) and never
  create a cache of their own.
- **Detaching is explicit.** `vc::VolumeCaches::detached(memoryBytes, root)`
  makes caches apart from the process caches, given to a handle with
  `LasagnaDatasetOpenOptions::detachedCaches`,
  `LasagnaDataset::withDetachedCaches` or `Volume::detachCaches`. A detached
  handle re-reads what the process already holds; it is for tests that count
  reads and benchmarks of cold reads, never for application or tool code.

Python: `vc.volume.configure_caches` and `vc.fiber_trace.configure_caches`
(`memory_bytes`, `memory_available_fraction`, `remote_cache_root`) set the
process caches; `NormalSampler`, `open_prediction_field`, `open_normal_sampler`
and `open_fiber_normal_sampler` take no cache arguments.

Sampling reads the eight trilinear corners of each point with one
`Array::read_points` call per channel and applies the Lasagna decoding in VC:
compact-normal axis tensors, validity-masked corner weights and grad_mag
decoding. Chunks that are not stored read as the array's fill value.

## Python

```python
import numpy as np
from vc.volume import NormalSampler

normal_sampler = NormalSampler("/path/to/dataset.lasagna.json")
points = np.array([[128, 256, 512]], dtype=np.float32)
normals, valid = normal_sampler.sample(points, threads=1)
```

Normal points are base-volume **XYZ**, and returned normals are unit XYZ axes
(sign-ambiguous), with a boolean validity array. Interpolation uses the native
axis-tensor decoder, not interpolation of encoded nx/ny bytes. The manifest's
validity marks invalid samples: a zero value of its validity channel (`grad_mag`
for Lasagna normals), or an absent chunk when `validity_channel` is `chunks`.
The opt-in manifest setting `mask_invalid_normal_corners`
also excludes invalid corners from interpolation; the default remains unchanged.
The binding owns its dataset and releases the GIL for native sampling.

## Live inference

`FiberPredictionField::setReadinessGate` makes each channel group a computed
array: a chunk is read from the store only after the gate has returned for it,
once per chunk while it stays in the memory cache. The gate runs on the
sampling thread, so a case queue on that thread can switch cases and cancel
the wait. A new gate starts a new session; chunks acknowledged under an
earlier gate are not reused.

## Cache location and authentication

The remote cache root of the process caches is
`vc::settings::remoteCachePath()` unless `vc::VolumeCaches::configureProcess`
named another one. `vcr::zarr::selectedVc3dCacheRoot()` resolves it without
creating directories:

1. Explicit `{"version": 1, "root": "/absolute/path"}` in
   `$VC3D_CONFIG_DIR/cache.json` (default `$HOME/.VC3D/cache.json`).
2. `[viewer] remote_cache_dir` in `VC3D.ini` beside it.
3. Existing `/volpkgs`, then `/ephemeral`, using their `remote_cache` child.
4. `$HOME/.VC3D/remote_cache`.

Malformed explicit configuration fails rather than silently falling back.
Remote groups with explicit keys sign `s3://` requests; otherwise public
buckets are read anonymously and other buckets with discovered AWS
credentials when the dataset allows it. A remote manifest is downloaded once under
the cache root, at the path `vcr::zarr::decodedCachePath` gives it.

## GPU sampling (CUDA)

Volume sampling can run on the GPU through `vcr::reader_cuda::Reader`, in builds with
CUDA and for 3-D uint8 levels. Anything else samples on the CPU. A GPU failure falls back
to the CPU with a logged warning. CPU and GPU values may differ by float rounding.

**VC3D:** *Settings → Sample volumes on the GPU (CUDA) in all viewers* (`perf/render_cuda`,
restart required; `perf/render_gpu_cache_gb` sets the device memory per opened level,
default 4). `OpenedVolumes::Level::cuda` carries the reader to the 2D viewers and overlays,
the 3D scene and fiber views (`fibers3d::ct`), and the seeding and push/pull tools.

**Tools:** `--cuda` (fails if there is no device) and `--cuda-cache-gb N` (device memory
per opened level, implies `--cuda`, default 4):

| Tool | What samples on the GPU |
| --- | --- |
| `vc_render_tifxyz` | every tile |
| `vc_objrefine` | alpha-composite patches and surface samples |
| `vc_fiber_trace_metric` | CT textures; 3-D uint8 Lasagna channels |
| `vc_fiberlets` | CT collision checks, crop boxes; 3-D uint8 Lasagna channels |
| `vc_fiber_constraints`, `vc_fiber_bake_annotations` | 3-D uint8 Lasagna channels |
| `vc_grow_seg_from_seed` | seed checks, reference-ray occlusion cost |

Packed (4-D) and float32 Lasagna channels stay on the CPU. Callers that sample one point
at a time (`vc_grow_seg_from_seed`, single Lasagna values) pay a device round trip per
point, so `--cuda` will usually slow those down. New sampling code goes through
`vc/core/util/CudaSampling.hpp`, or sets `vcr::grid::Level::cuda` for raster requests.
