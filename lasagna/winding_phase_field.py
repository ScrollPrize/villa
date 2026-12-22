"""Sample a Lasagna winding field in base XYZ voxels using the native Zarr reader.

Sidecars can refer to scalar ZYX arrays. Compact schema v3 embeds its manifest
in the root attributes and stores channels in explicitly ordered CZYX arrays.
Zarr format/version, chunk layout and codecs are independent of this schema.
"""
from contextlib import ExitStack
from itertools import product
import json
import os
from pathlib import Path
import posixpath
from urllib.parse import unquote, urlsplit, urlunsplit

import numpy as np
from scipy import ndimage as ndi


def _split_location(location):
    value = os.fspath(location)
    parsed = urlsplit(value)
    if parsed.scheme == "file":
        if parsed.netloc not in ("", "localhost"):
            raise ValueError("Expected a local file URL")
        value = unquote(parsed.path)
        parsed = urlsplit(value)
    if parsed.scheme and parsed.scheme not in ("http", "https", "s3"):
        raise ValueError("Unsupported Lasagna field location")
    if parsed.scheme:
        path = parsed.path.rstrip("/")
        parent = urlunsplit(parsed._replace(path=posixpath.dirname(path), query="", fragment=""))
        return value, parent, posixpath.basename(path)
    path = Path(value)
    return str(path), str(path.parent), path.name


def _is_remote(location):
    return urlsplit(os.fspath(location)).scheme in ("s3", "http", "https")


def _array_location(root, path):
    if urlsplit(path).scheme or Path(path).is_absolute():
        return path
    parsed = urlsplit(root)
    if parsed.scheme:
        return urlunsplit(parsed._replace(path=posixpath.normpath(
            posixpath.join(parsed.path.rstrip("/") + "/", path)), fragment=""))
    return str(Path(root) / path)


def _manifest(location):
    from vc_reader.reader import ObjectStore, open_group
    from vc_reader.reader.auth import resolve_access

    where, parent, name = _split_location(location)
    if name.endswith(".json"):
        # ObjectStore's read operation uses vc_reader authentication and leaves
        # the store unchanged. A signed query, if any, belongs to this object.
        parsed = urlsplit(where)
        if parsed.query:
            from urllib.request import urlopen
            if parsed.scheme not in ("http", "https"):
                raise ValueError("Signed field manifests require an HTTP(S) URL")
            with urlopen(where, timeout=30) as response:
                payload = response.read()
        else:
            payload = ObjectStore(parent, auth=resolve_access(parent)).read(name)
        if payload is None:
            raise ValueError("Lasagna field manifest is missing")
        spec = json.loads(payload)
        if spec.get("version", 1) not in (1, 2):
            raise ValueError("Expected a legacy sidecar or a compact Lasagna root")
        return parent, spec
    with open_group(where) as root:
        spec = root.attrs.get("lasagna")
    if not isinstance(spec, dict) or spec.get("version") != 3:
        raise ValueError("Missing embedded Lasagna v3 manifest")
    shape = spec.get("base_shape_zyx")
    if (not isinstance(shape, list) or len(shape) != 3
            or any(type(x) is not int or x <= 0 for x in shape)):
        raise ValueError("A compact Lasagna root must declare its base ZYX shape")
    return where, spec


def _chunk_support(reader, location, spatial, channel=None):
    """Physical logical chunk presence, including inner chunks of v3 shards.

    vc_reader returns fill for absent data. The public chunk_exists call reads
    the existing array's storage index, including on HTTP/S3; opening the
    existing writer handle for a query makes no changes to metadata or chunks.
    """
    from vc_reader.reader import ZarrWriter
    from vc_reader.reader.auth import resolve_access

    # Writer helpers default to AWS credentials even for read queries. Resolve
    # the native reader policy so ordinary HTTP and anonymous S3 remain valid.
    index = ZarrWriter.open(location, auth=resolve_access(location))
    lo = np.array([s.start for s in spatial])
    hi = np.array([s.stop for s in spatial])
    chunk = np.array(reader.chunks[-3:])
    support = np.empty(tuple(hi - lo), dtype=bool)
    prefix = () if channel is None else (int(channel // reader.chunks[0]),)
    ranges = [range(a // c, (b - 1) // c + 1) for a, b, c in zip(lo, hi, chunk)]
    for key in product(*ranges):
        origin = np.array(key) * chunk
        start = np.maximum(lo, origin) - lo
        end = np.minimum(hi, origin + chunk) - lo
        support[tuple(slice(a, b) for a, b in zip(start, end))] = index.chunk_exists(prefix + key)
    return support


class WindingDensity:
    """Crop density and optionally validate or load the two co-registered normals."""

    def __init__(self, manifest, lo_xyz, hi_xyz, *, normals=False, check_normal_grid=False):
        # Downstream exceptions may contain a signed URL or a remote response.
        # Keep schema diagnostics readable while never returning the locator.
        self._remote = _is_remote(manifest)
        try:
            self._read(manifest, np.asarray(lo_xyz), np.asarray(hi_xyz), normals, check_normal_grid)
        except Exception as exc:
            if self._remote:
                raise ValueError(f"Cannot read remote Lasagna winding field ({type(exc).__name__})") from None
            raise

    def _read(self, manifest, lo_xyz, hi_xyz, normals, check_normal_grid):
        from vc_reader.reader import open_zarr

        self._manifest_location, _, _ = _split_location(manifest)
        self._manifest_is_remote = _is_remote(self._manifest_location)
        root, spec = _manifest(manifest)
        self._manifest_root = root
        self._manifest_spec = spec
        compact = spec.get("version") == 3
        channels = {}
        groups = spec.get("groups")
        if not isinstance(groups, dict):
            raise ValueError("Expected Lasagna channel groups")
        for group_name, group in groups.items():
            names, path, sd = group["channels"], group["zarr"], group["scaledown"]
            if not isinstance(names, list) or not names or not isinstance(path, str) or not path:
                raise ValueError("Invalid Lasagna channel group")
            self._remote |= _is_remote(_array_location(root, path))
            if type(sd) is not int or not 0 <= sd <= 30:
                raise ValueError("Invalid Lasagna field scale")
            if compact and (group_name != f"sd{sd}" or path != f"sd{sd}/{sd}"):
                raise ValueError("Invalid compact Lasagna array location")
            for idx, name in enumerate(names):
                if not isinstance(name, str) or name in channels or name == "chunks":
                    raise ValueError("Unknown or duplicate Lasagna channel binding")
                channels[name] = (group_name, idx)
        required = ["grad_mag", "nx", "ny"] if normals or check_normal_grid else ["grad_mag"]
        if any(name not in channels for name in required):
            raise ValueError("Expected sheet winding density and the requested Lasagna normal channels")
        validity = spec.get("validity_channel") if compact else spec.get("validity_channel", "grad_mag")
        if validity not in ("grad_mag", "chunks"):
            # Presence-based Fiber normals describe fibers, not the sheet normal.
            raise ValueError("Expected a winding field declaring grad_mag or chunk validity")
        base = float(spec["source_to_base"] if compact else spec.get("source_to_base", 1.0))
        factor = float(spec["grad_mag_factor"] if compact else spec.get("grad_mag_factor", 1.0))
        encoding = float(spec["grad_mag_encode_scale"] if compact else spec.get("grad_mag_encode_scale", 1000.0))
        if not np.isfinite([base, factor, encoding]).all() or min(base, factor, encoding) <= 0:
            raise ValueError("Invalid winding density scaling")
        self.gain = factor / encoding
        self.spacing = base * 2 ** groups[channels["grad_mag"][0]]["scaledown"]
        # All requested channels must describe the same *native* voxel grid.
        requested = {}
        for name in required:
            group, index = channels[name]
            selections = requested.setdefault(group, [])
            if name == "grad_mag" or normals:
                selections.append((name, index))
        decoded = {}
        # Keep each group open only for its bounded read. Packed grad/nx/ny
        # are fetched together, including when their stored channel order varies.
        shape = None
        support = {}
        for group_name, selections in requested.items():
            group = groups[group_name]
            path = _array_location(root, group["zarr"])
            self._remote |= _is_remote(path)
            with ExitStack() as stack:
                reader = open_zarr(path)
                stack.callback(reader.close)
                packed = reader.ndim == 4
                if (reader.dtype != np.uint8 or reader.ndim not in (3, 4)
                        or (not packed and (compact or len(group["channels"]) != 1))
                        or (packed and reader.shape[0] != len(group["channels"]))
                        or (compact and reader.chunks[0] != reader.shape[0])):
                    raise ValueError("Invalid uint8 Lasagna field layout")
                grid = np.asarray(reader.shape[-3:][::-1], dtype=int)
                if base * 2 ** group["scaledown"] != self.spacing or (shape is not None and not np.array_equal(grid, shape)):
                    raise ValueError("Density and normals have different native coordinate grids")
                shape = grid
                if not selections:
                    # The native sampler reads these normals on demand.
                    continue
                self.corner = np.maximum(0, np.floor(lo_xyz / self.spacing).astype(int) - 1)
                hi = np.minimum(grid, np.ceil(hi_xyz / self.spacing).astype(int) + 2)
                if np.any(hi <= self.corner):
                    raise ValueError("Winding field does not overlap the requested coordinates")
                spatial = tuple(slice(a, b) for a, b in zip(self.corner[::-1], hi[::-1]))
                imin = min(i for _, i in selections)
                imax = max(i for _, i in selections)
                key = ((slice(imin, imax + 1),) if packed else ()) + spatial
                block = np.asarray(reader[key], np.float32)
                for name, i in selections:
                    arr = block[i - imin] if packed else block
                    if arr.shape != tuple((hi - self.corner)[::-1]):
                        raise ValueError("Winding field reader returned an incomplete crop")
                    # Only chunk validity or nonzero fill requires storage
                    # presence. Under zero-filled grad_mag validity the stored
                    # signal itself distinguishes usable samples in one read.
                    if validity == "chunks" or reader.fill_value not in (None, 0):
                        index = i // reader.chunks[0] if packed else None
                        cache_key = (path, index)
                        if cache_key not in support:
                            support[cache_key] = _chunk_support(reader, path, spatial, i if packed else None)
                        arr[~support[cache_key]] = np.nan
                    decoded[name] = arr
        density = decoded["grad_mag"]
        if validity == "grad_mag":
            density[density == 0] = np.nan
        self.values = density
        self.values *= self.gain
        self.normals = []
        if normals:
            for name in ("nx", "ny"):
                component = decoded[name]
                # Legacy encoded components occupy bytes 1..255. Missing
                # density support also invalidates normals before interpolation.
                component[(component == 0) | ~np.isfinite(density)] = np.nan
                self.normals.append((component - 128.0) / 127.0)

    def cropped(self, lo_xyz, hi_xyz):
        """Restrict the decoded grid to the original support of the continuity pass."""
        lo = np.floor(np.asarray(lo_xyz) / self.spacing).astype(int) - 1
        upper = np.ceil(np.asarray(hi_xyz) / self.spacing).astype(int) + 2
        corner = np.maximum(self.corner, lo)
        hi = np.minimum(self.corner + np.array(self.values.shape[::-1]), upper)
        if np.any(hi <= corner):
            raise ValueError("Winding field does not overlap the requested coordinates")
        a, b = (corner - self.corner)[::-1], (hi - self.corner)[::-1]
        view = WindingDensity.__new__(WindingDensity)
        view.corner, view.spacing, view.gain = corner, self.spacing, self.gain
        view.values = self.values[tuple(slice(i, j) for i, j in zip(a, b))]
        view.normals = []
        return view

    def sample(self, points):
        points = np.asarray(points)
        local = points.reshape(-1, 3) / self.spacing - self.corner
        return ndi.map_coordinates(self.values, local[:, ::-1].T, order=1, mode="constant",
                                   cval=np.nan, prefilter=False).reshape(points.shape[:-1])

    def integral(self, foot, end):
        # The upstream loss targets one unit of integrated density between winds.
        delta = end - foot
        length = np.linalg.norm(delta, axis=-1)
        total = np.zeros(length.shape, np.float32)
        for t in np.linspace(0, 1, 9):
            total += self.sample(foot + t * delta)
        return length * total / 9.
