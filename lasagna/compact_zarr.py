"""Schema-v3 packed prediction storage, shared by full and demand inference."""
from __future__ import annotations

from functools import lru_cache, partial
import json
import multiprocessing
from pathlib import Path
import stat

import numpy as np
from vc_reader.reader import ZarrWriter, create_group, open_zarr

from lasagna.lasagna_volume import VALIDITY_BY_CHUNKS, ChannelGroup, LasagnaVolume


def output_path_exists(path: Path, *, require_file=False) -> bool:
    # Path.exists() and is_file() can hide I/O errors as of Python 3.14.
    # Only a missing path should select a new output or discard stored metadata.
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return False
    if require_file and not stat.S_ISREG(mode):
        raise ValueError(f"expected a regular file: {path}")
    return True


def resolve_output(path, output_format="compact"):
    """Existing sidecars retain their layout; new outputs default to one store."""
    path = Path(path)
    if output_format not in ("compact", "legacy"):
        raise ValueError("output_format must be compact or legacy")
    if path.name.endswith(".lasagna.json") and output_path_exists(path, require_file=True):
        return path, "legacy"
    if path.name.endswith(".lasagna.json") and output_format == "compact":
        path = path.with_name(path.name.removesuffix(".lasagna.json") + ".zarr")
    if output_format == "legacy" and not path.name.endswith(".lasagna.json"):
        raise ValueError("legacy output requires a .lasagna.json path")
    if output_format == "compact" and output_path_exists(path) and not output_path_exists(
        path / ".zattrs", require_file=True
    ):
        raise ValueError(f"unidentified compact output: {path}")
    return path, output_format


def blank_fiber_channels(values):
    """Use stored/quantized presence, not unquantized model probabilities."""
    presences = {k: v for k, v in values.items() if k == "presence" or k.endswith("_presence")}
    if not presences:
        return values
    any_valid = np.maximum.reduce(tuple(presences.values())) != 0
    result = dict(values)
    for name in values:
        if name in presences:
            continue
        own = next((p for p in presences if p != "presence" and name.startswith(p.removesuffix("presence"))), None)
        result[name] = np.where(presences[own] != 0 if own else any_valid, values[name], 0)
    return result


def validate_packed_array(path, meta, shape, chunks, dtype, codec):
    if meta.shape != shape or meta.chunks != chunks or meta.dtype != dtype:
        raise ValueError(f"existing packed array has incompatible layout: {path} "
                         f"(shape, chunks, dtype: stored {meta.shape}, {meta.chunks}, {meta.dtype}; "
                         f"requested {shape}, {chunks}, {dtype})")
    if (meta.filters or meta.compressor != codec or meta.order != "C"
            or meta.separator != "/" or meta.fill_value != 0):
        raise ValueError(f"existing packed array has incompatible encoding: {path} "
                         f"(compressor {meta.compressor}, requested {codec})")


def _create_array(group, name, shape, chunks, dtype, codec):
    """``codec``: the compressor metadata, or None."""
    if name in group:
        try:
            array = open_zarr(Path(group.path) / name)
        except ValueError as error:  # such as Fortran order
            raise ValueError(f"existing packed array has incompatible encoding: {group.path}/{name}: {error}") from error
        validate_packed_array(Path(group.path) / name, array.meta, shape, chunks, dtype, codec)
        return
    from lasagna.tiled_predict3d import _writer_codec
    group.create_array(name, shape=shape, chunks=chunks, dtype=dtype, separator="/", **_writer_codec(codec))


@lru_cache(maxsize=512)
def _writer(array_path: str) -> ZarrWriter:
    # Array metadata is immutable for a validated inference/resume layout.
    return ZarrWriter.open(array_path)


def _chunk_index(array_path, origin) -> tuple[int, ...]:
    chunks = _writer(str(array_path)).chunks[1:]
    return (0, *(int(v) // int(c) for v, c in zip(origin, chunks)))


def atomic_chunk(array_path, origin, values):
    """Publish a whole CZYX chunk, including explicit all-fill completion."""
    writer = _writer(str(array_path))
    chunks, shape = writer.chunks, writer.shape
    expected = (shape[0], *(min(c, n-o) for c, n, o in zip(chunks[1:], shape[1:], origin)))
    if tuple(values.shape) != expected or any(o < 0 or o % c for o, c in zip(origin, chunks[1:])):
        raise ValueError("packed publication requires one complete aligned chunk")
    writer[(slice(None), *(slice(o, o+n) for o, n in zip(origin, expected[1:])))] = values


@lru_cache(maxsize=8)
def _pyramid_source(path):
    return open_zarr(path, threads=1)


def _build_compact_pyramid_chunk(origin, *, source_path, dest_path, names,
                                channel_dtypes, blank_invalid):
    """Spawn-safe packed chunk worker; reduction math matches the legacy path."""
    from lasagna.omezarr_pyramid import _mean_pool2x_u8, _mean_pool2x_f32, _moment_pool2x_normals
    from lasagna.tiled_predict3d import _product_channel_kind
    dest = _writer(dest_path)
    if dest.chunk_exists(_chunk_index(dest_path, origin)):
        return "skipped_existing"
    source = _pyramid_source(source_path)
    chunks = dest.chunks
    slices = tuple(slice(o*2, min((o+c)*2, n)) for o,c,n in zip(origin, chunks[1:], source.shape[1:]))
    raw = source[(slice(None), *slices)]
    output = [None] * len(names)
    for i, name in enumerate(names):
        if _product_channel_kind(name) == "nx":
            sibling = name[:-2] + "ny"
            if sibling in names:
                j = names.index(sibling)
                presence = name[:-2] + "presence"
                mask = None
                if blank_invalid:
                    ps = [raw[k] for k,c in enumerate(names) if c == "presence" or c.endswith("_presence")]
                    if presence in names:
                        mask = raw[names.index(presence)]
                    elif ps:
                        mask = np.maximum.reduce(ps)
                output[i], output[j] = _moment_pool2x_normals(raw[i], raw[j], validity=mask)
    if blank_invalid and any(name == "width" or name.startswith("embedding_") for name in names):
        # Width/embeddings are undefined at zero presence, not physical zero.
        ps = [raw[i] for i,name in enumerate(names) if name == "presence" or name.endswith("_presence")]
        if ps:
            valid = (np.maximum.reduce(ps) != 0).astype(np.float32)
            denominator = _mean_pool2x_f32(valid)
            for i,name in enumerate(names):
                if name == "width" or name.startswith("embedding_"):
                    mean = _mean_pool2x_f32(raw[i] * valid) / np.maximum(denominator, 1e-12)
                    output[i] = (np.rint(mean).clip(0,255).astype(np.uint8)
                                 if channel_dtypes[name] == np.dtype("uint8") else mean)
    for i, name in enumerate(names):
        if output[i] is None:
            output[i] = (_mean_pool2x_u8(raw[i], zero_overrides=(_product_channel_kind(name) == "grad_mag"))
                         if channel_dtypes[name] == np.dtype("uint8") else _mean_pool2x_f32(raw[i]))
    values = dict(zip(names, output))
    if blank_invalid:
        values = blank_fiber_channels(values)
    atomic_chunk(dest_path, origin, np.stack([values[k] for k in names]))
    return "written"


class CompactOutputAdapter:
    """One spatial publication owns every logical product in a scale group."""
    def __init__(self, *, root, products, n_levels, validity_channel, blank_invalid=False):
        self.root = str(root)
        self.products = tuple(products)
        self.n_levels = int(n_levels)
        self.validity_channel = validity_channel
        self.blank_invalid = bool(blank_invalid)
        self.external_channels = {}
        self.by_level = {}
        for product in products:
            self.by_level.setdefault(product.level, []).append(product)
        for level, scale_products in self.by_level.items():
            enabled = {p.pyramid_policy != "none" for p in scale_products}
            if len(enabled) != 1:
                raise ValueError(f"sd{level}: compact groups cannot mix native-only and pyramid products; use legacy output")
        names = [c.name for p in products for c in p.channels]
        if len(set(names)) != len(names) or not (validity_channel == VALIDITY_BY_CHUNKS or validity_channel in names):
            raise ValueError("packed channels must be unique and validity_channel must name one of them or 'chunks'")

    def product_by_name(self, name):
        return next(p for p in self.products if p.name == name)

    def group_layout(self, level):
        products = self.by_level[level]
        channels = [c.name for p in products for c in p.channels]
        return channels, np.result_type(*(p.dtype for p in products))

    def _level_stop(self, product):
        return product.level + 1 if product.pyramid_policy == "none" else self.n_levels

    def array_path(self, product, level=None):
        return Path(self.root) / f"sd{product.level}" / str(product.level if level is None else level)

    def channel_path(self, channel):
        product = next(p for p in self.products if channel.name in p.channel_names)
        return str(Path(self.root) / f"sd{product.level}")

    def chunk_paths(self, origin):
        # Packed arrays are always "/"-separated (see _create_array).
        return tuple(self.array_path(products[0]).joinpath(*map(str, _chunk_index(self.array_path(products[0]), origin)))
                     for products in self.by_level.values())

    def _chunk_stored(self, product, level, origin):
        path = self.array_path(product, level)
        return _writer(str(path)).chunk_exists(_chunk_index(path, origin))

    def product_chunk_complete(self, product, *, chunk_origin_zyx):
        return self._chunk_stored(product, None, chunk_origin_zyx)

    def channel_chunk_exists(self, product, channel_name, *, chunk_origin_zyx):
        return self.product_chunk_complete(product, chunk_origin_zyx=chunk_origin_zyx)

    def update_metadata(self, products):
        pass

    def validate_resume(self, *, base_shape_zyx, source_to_base, grad_mag_factor, extra_fields=None):
        """Return the compatible manifest, or None for a new store, without writing."""
        root = Path(self.root)
        if output_path_exists(root / ".zattrs", require_file=True):
            attrs = json.loads((root / ".zattrs").read_text())
            if "lasagna" not in attrs:
                raise ValueError("refusing to adopt unidentified packed output")
            previous = LasagnaVolume.load(root)
            # The general reader can coerce or skip malformed crops. Do not
            # silently replace their coverage when appending to a packed store.
            manifest = attrs["lasagna"]
            crops = manifest.get("crops", [])
            if "crops" not in manifest and manifest.get("crop_xyzwhd") is not None:
                crops = [manifest["crop_xyzwhd"]]
            if not isinstance(crops, list) or any(
                not isinstance(c, list) or len(c) != 6 or any(type(v) is not int for v in c)
                or min(c[:3]) < 0 or min(c[3:]) <= 0 for c in crops
            ):
                raise ValueError("invalid packed crop history")
            expected = {f"sd{n}": ChannelGroup(f"sd{n}/{n}", n, [c.name for p in ps for c in p.channels])
                        for n, ps in self.by_level.items()}
            if (previous.groups != expected or previous.base_shape_zyx != tuple(base_shape_zyx)
                    or previous.source_to_base != source_to_base or previous.validity_channel != self.validity_channel):
                raise ValueError("existing packed manifest differs from requested output")
            if previous.extra_fields.get("blank_invalid", False) != self.blank_invalid:
                raise ValueError("cannot change blank_invalid during resume")
            if previous.extra_fields.get("width_encoding") != (extra_fields or {}).get("width_encoding"):
                raise ValueError("cannot change width_encoding during resume")
            if previous.grad_mag_factor != grad_mag_factor:
                raise ValueError("cannot change grad_mag_factor during resume")
            return previous
        return None

    def prepare(self, *, base_shape_zyx, ome_chunk, ome_compressor="blosc-zstd",
                source_to_base=1., grad_mag_factor=1., crop=None, provenance="inference.json", extra_fields=None):
        from lasagna.tiled_predict3d import _omezarr_level_shape, omezarr_compressor_config
        previous = self.validate_resume(base_shape_zyx=base_shape_zyx, source_to_base=source_to_base,
                                        grad_mag_factor=grad_mag_factor, extra_fields=extra_fields)
        root = Path(self.root)
        create_group(root)
        manifest = previous or LasagnaVolume(path=root, version=3, source_to_base=source_to_base,
            base_shape_zyx=tuple(base_shape_zyx), validity_channel=self.validity_channel,
            grad_mag_factor=grad_mag_factor)
        manifest.provenance_json = provenance
        manifest.extra_fields.update(extra_fields or {})
        manifest.extra_fields["blank_invalid"] = self.blank_invalid
        for n, products in self.by_level.items():
            channels, dtype = self.group_layout(n)
            manifest.groups[f"sd{n}"] = ChannelGroup(f"sd{n}/{n}", n, channels)
            group = create_group(root / f"sd{n}")
            levels = range(n, self._level_stop(products[0]))
            stored = [level for level in levels if str(level) in group]
            if ome_compressor is None and stored:
                codec = json.loads((Path(group.path) / str(stored[0]) / ".zarray").read_text())["compressor"]
            else:
                codec = omezarr_compressor_config(
                    ome_compressor or ("vc-delta3d" if dtype == np.uint8 else "blosc-zstd"), ndim=4)
            datasets = []
            for level in levels:
                shape = _omezarr_level_shape(base_shape_zyx, level)
                # Match the coordinator's grid; source_to_base transforms
                # coordinates in metadata, not the array dimensions.
                _create_array(group, str(level), (len(channels), *shape),
                              (len(channels), *(min(v, ome_chunk) for v in shape)), dtype, codec)
                datasets.append({"path": str(level), "coordinateTransformations": [
                    {"type": "scale", "scale": [1, *([source_to_base * 2**level] * 3)]}]})
            group.attrs["multiscales"] = [{"version": "0.4", "name": f"sd{n}",
                "axes": [{"name": "c", "type": "channel"}, *({"name": a, "type": "space"} for a in "zyx")],
                "datasets": datasets}]
        if crop is not None:
            manifest.add_crop(tuple(crop))
        manifest.save()

    def write_products_chunk(self, items, *, chunk_origin_zyx):
        by_level = {}
        for product, values in items:
            by_level.setdefault(product.level, {}).update(values)
        for level, values in by_level.items():
            products = self.by_level[level]
            channels = [c.name for p in products for c in p.channels]
            for name in channels:
                if name not in values and name in self.external_channels:
                    source = open_zarr(self.external_channels[name])
                    first = next(iter(values.values()))
                    values[name] = source[tuple(slice(o,o+n) for o,n in zip(chunk_origin_zyx, first.shape))]
            if set(values) != set(channels):
                raise ValueError(f"partial packed chunk publication: expected {channels}, got {list(values)}")
            if self.blank_invalid:
                values = blank_fiber_channels(values)
            array_path = self.array_path(products[0])
            # Invalidate derived outputs before replacing a finest chunk.
            origin = tuple(chunk_origin_zyx)
            for coarse in range(level + 1, self._level_stop(products[0])):
                coarse_origin = tuple((o // (2**(coarse-level)) // products[0].chunk_size) * products[0].chunk_size for o in origin)
                coarse_path = self.array_path(products[0], coarse)
                _writer(str(coarse_path)).remove_chunk(_chunk_index(coarse_path, coarse_origin))
            atomic_chunk(array_path, origin, np.stack([values[c] for c in channels]))

    def validate_chunk(self, origin, read_arrays=None):
        arrays = {} if read_arrays is None else read_arrays
        try:
            for products in self.by_level.values():
                if not self._chunk_stored(products[0], None, origin):
                    return False
                path = str(self.array_path(products[0]))
                if path not in arrays:
                    arrays[path] = open_zarr(path, read_mode="slab")
                a = arrays[path]
                values = a[(slice(None), *(slice(o, min(o+c, n)) for o,c,n in zip(origin, a.chunks[1:], a.shape[1:])))]
                if not np.isfinite(values).all():
                    return False
            return True
        except (OSError, ValueError, RuntimeError):
            return False

    def build_pyramids(self, workers=0):
        from lasagna.omezarr_pyramid import _run_pool
        if workers <= 0:
            workers = max(1, multiprocessing.cpu_count())
        for native, products in self.by_level.items():
            names = [c.name for p in products for c in p.channels]
            channel_dtypes = {c.name: np.dtype(p.dtype) for p in products for c in p.channels}
            from lasagna.tiled_predict3d import _product_channel_kind
            methods = {}
            has_presence = any(n == "presence" or n.endswith("_presence") for n in names)
            for name in names:
                kind = _product_channel_kind(name)
                if products[0].pyramid_policy == "none":
                    method = "none"
                elif kind in {"nx", "ny"} and name[:-2] + ("ny" if kind == "nx" else "nx") in names:
                    method = "normal_second_moment_mean_pool2x"
                elif self.blank_invalid and has_presence and (name == "width" or name.startswith("embedding_")):
                    method = "mean_pool2x_valid_presence"
                else:
                    method = ("mean_pool2x_zero_overrides"
                              if kind == "grad_mag" and channel_dtypes[name] == np.dtype("uint8")
                              else "mean_pool2x")
                methods[name] = method
            # Packed arrays use different reducers per channel, unlike legacy
            # single-channel groups whose attribute is a single method string.
            create_group(Path(self.root) / f"sd{native}").attrs["lasagna_pyramid_downsample"] = methods
            for level in range(native+1, self._level_stop(products[0])):
                parent = self.array_path(products[0], level-1)
                source = open_zarr(parent, threads=1)
                dest = _writer(str(self.array_path(products[0], level)))
                # Discover only chunks with source data; never scan the full volume grid.
                origins = {tuple((i*c//2//d)*d for i,c,d in zip(index[1:], source.chunks[1:], dest.chunks[1:]))
                           for index in ZarrWriter.open(parent).stored_chunks()}
                worker = partial(_build_compact_pyramid_chunk,
                    source_path=str(parent), dest_path=str(self.array_path(products[0], level)),
                    names=names, channel_dtypes=channel_dtypes, blank_invalid=self.blank_invalid)
                _run_pool(sorted(origins), worker, workers=workers,
                          tag=f"[pyramid sd{native} L{level}]", processes=True)
