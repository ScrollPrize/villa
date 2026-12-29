"""Reading OME-Zarr volumes: every pyramid level with its scale, and voxel boxes with retries.

Zarr v2 stores (OME-NGFF 0.4) and v3 ones (0.5), among them the sharded vc-delta3d volumes
of the atlas; installing `vc-delta3d[zarr]` registers their codec with zarr.
"""

import time

import numpy as np
import zarr
from fsspec.implementations.http import HTTPFileSystem
from zarr.storage import FsspecStore

# The chunk rewriter (zarr.aws.ash2txt.org) answers 500 for a chunk that is not stored. Zarr
# reads a missing chunk as the fill value only when the filesystem says "not found".
_raise_not_found_for_status = HTTPFileSystem._raise_not_found_for_status


def _raise_not_found_also_for_500(self, response, url):
    if response.status == 500 and "zarr" in url.lower():
        raise FileNotFoundError(url)
    return _raise_not_found_for_status(self, response, url)


HTTPFileSystem._raise_not_found_for_status = _raise_not_found_also_for_500


# The public stores intermittently answer a chunk request with a server error even though
# the chunk is there and reads fine a moment later, so a read is retried before it counts
# as a failure. Treating those as missing data instead would quietly replace real voxels
# with the fill value, which is far worse than waiting.
PATCH_READ_ATTEMPTS = 3
PATCH_READ_RETRY_DELAY_S = 0.25


def multiscales(group):
    """The group's OME-NGFF multiscales: under `ome` from 0.5 on, at the top before."""
    attributes = group.attrs.asdict()
    return attributes.get("ome", attributes)["multiscales"]


def open_volume_levels(path: str) -> list:
    """Open every resolution level of an OME-Zarr volume, with its downsampling factor.

    Returns [(array, scale), ...] finest first, where `scale` is how many level-0 voxels
    one voxel of that level spans. The metadata gives a level's scale in the axes' unit --
    voxels in some stores, micrometres in others -- so it is taken relative to the first
    level's. Anisotropic levels are not useful to the callers here and are dropped; a store
    with no readable multiscale metadata comes back as level 0 alone.
    """
    store = zarr.open_group(path, mode="r")
    try:
        datasets = multiscales(store)[0]["datasets"]
    except (KeyError, IndexError, TypeError):
        return [(store["0"], 1.0)]

    levels = []
    for dataset in datasets:
        scales = [
            transformation["scale"]
            for transformation in dataset.get("coordinateTransformations", [])
            if transformation.get("type") == "scale"
        ]
        if not scales or len(set(scales[0])) != 1:
            continue
        try:
            levels.append((store[dataset["path"]], float(scales[0][0])))
        except KeyError:
            continue
    if not levels:
        return [(store["0"], 1.0)]
    levels.sort(key=lambda level: level[1])
    finest = levels[0][1]
    # Rounded, since 17.28 / 8.64 need not be exactly 2, and a session finds its level again
    # by its scale.
    return [(array, round(scale / finest, 6)) for array, scale in levels]


def by_z_range(array):
    """Whether a box of `array` can be read as byte ranges: a zarr v2 array behind fsspec
    whose chunks are stored raw (no compressor, no filter) in C order. Then the planes
    z0..z1 of a chunk are one contiguous run of bytes."""
    metadata = array.metadata
    return (isinstance(array.store, FsspecStore) and metadata.zarr_format == 2
            and metadata.compressor is None and not metadata.filters and metadata.order == "C")


def blocking(fs):
    """The blocking twin of a zarr store's asynchronous filesystem (fsspec keeps one of each)."""
    if hasattr(fs, "sync_fs"):          # a wrapper around a filesystem that only blocks
        return fs.sync_fs
    return type(fs)(**{**fs.storage_options, "asynchronous": False})


def read_z_ranges(array, lo, hi):
    """A voxel box read with one ranged request per chunk it touches, for only the planes
    the box needs from that chunk. A patch's fine box spans about ten 128^3 chunks, so a
    whole-chunk read fetches four to seven times the box; this fetches about half of
    that. A missing chunk reads as the fill value, as zarr reads it."""
    lo, hi = np.asarray(lo, int), np.asarray(hi, int)
    chunk = np.asarray(array.chunks)
    plane = int(np.prod(chunk[1:])) * array.dtype.itemsize
    base = "/".join(part.rstrip("/") for part in (array.store.path, array.path) if part)
    first, last = lo // chunk, -(-hi // chunk)
    out = np.full(tuple(hi - lo), 0 if array.fill_value is None else array.fill_value, array.dtype)
    places, urls, starts, ends = [], [], [], []
    for index in np.ndindex(*(last - first)):
        index = first + np.asarray(index)
        corner = index * chunk
        a, b = np.maximum(lo, corner), np.minimum(hi, corner + chunk)
        urls.append(f"{base}/{array.metadata.encode_chunk_key(tuple(int(i) for i in index))}")
        starts.append(int(a[0] - corner[0]) * plane)
        ends.append(int(b[0] - corner[0]) * plane)
        places.append((a, b, corner))
    found = blocking(array.store.fs).cat_ranges(urls, starts, ends, on_error="return")
    for (a, b, corner), data, start, end in zip(places, found, starts, ends):
        if isinstance(data, FileNotFoundError):
            continue
        if isinstance(data, BaseException):
            raise data
        if len(data) != end - start:
            raise IOError(f"asked for {end - start} bytes, got {len(data)}")
        planes = np.frombuffer(data, array.dtype).reshape(-1, *chunk[1:])
        out[tuple(slice(p - q, r - q) for p, q, r in zip(a, lo, b))] = \
            planes[:, a[1] - corner[1]:b[1] - corner[1], a[2] - corner[2]:b[2] - corner[2]]
    return out


def read_patch(array, lo, hi, attempts: int = PATCH_READ_ATTEMPTS) -> np.ndarray:
    """Read a voxel box, retrying the transient failures the remote stores produce. A box
    inside an array stored raw is read by z-range (`read_z_ranges`); anything else, and a
    box reaching past the array, through zarr."""
    ranged = (by_z_range(array) and (np.asarray(lo) >= 0).all()
              and (np.asarray(hi) <= np.asarray(array.shape)).all())
    last_error = None
    for attempt in range(attempts):
        try:
            if ranged:
                return read_z_ranges(array, lo, hi)
            return np.asarray(array[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        except Exception as e:  # noqa: BLE001 - any read failure is worth one more try
            last_error = e
            if attempt + 1 < attempts:
                time.sleep(PATCH_READ_RETRY_DELAY_S * (attempt + 1))
    raise last_error

