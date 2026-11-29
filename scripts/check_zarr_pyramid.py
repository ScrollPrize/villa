#!/usr/bin/env python3
"""Report a published Zarr v2 pyramid whose coarse levels do not carry its data.

A pyramid is built level by level: each voxel of level `k + 1` is a reduction
(mean, nearest or mode) of the block of level `k` under it, and the writer
skips a chunk whose content is entirely the fill value.  Two consequences make
a silent defect possible:

  gap    When a chunk of level `k` is stored, the chunk of level `k + 1` that
         covers it must be stored as well, because the reduction over that
         block cannot be empty.  When it is not, reading the coarse level at
         that place returns the fill value: the overview is holey while the
         finer level below it has surface.  Issue #2092 is this case.
  empty  When no level of the pyramid stores a chunk at all, every read
         returns the fill value and the store looks like an empty surface
         rather than a missing one.  Issue #1963 is this case.

Both are read-only: one `.zattrs`, one `.zarray` per level, and one key
listing per level.  No chunk is downloaded by default, so a chunk's content is
not inspected: a coarse chunk whose block mean rounds down to the fill value is
legitimately absent, and a level written without the skip-empty rule can store
a chunk that is entirely fill value under a parent that is correctly missing.
`--verify` rules out the second case for the reported candidates: it decodes
the finer chunks and drops a candidate when the part of each one under it is
entirely the fill value (needs numpy, and numcodecs for a compressed array).
The first case is not modelled: a candidate over sparse low values can still be
legitimate, while over a 0/255 mask any non-fill voxel makes a non-zero mean.

`--verify` reverses the array's `filters` chain as well as its compressor, so a
filtered chunk is read as the voxel values that were written, not as the bytes
that encode them.  A filter it does not know is not guessed at: the candidate
stays reported, with the unsupported filter named, because the alternative is
to explain a real gap away.

A level that `.zattrs` declares but whose `.zarray` cannot be read (missing,
malformed, or not accessible) is a failure, not an absent level.  Dropping it
would compare the levels on either side of it as if they were neighbours, and a
pyramid whose middle level is unreadable could be certified clean; the run says
which level it could not read and exits 2.

The downgrade factor of each axis is read from the two level shapes
(`ceil(shape[k] / shape[k + 1])`), not assumed to be 2: `vc_render_tifxyz`
reduces only y and x, leaving z at 1, while other writers halve all three.
Chunk objects are named with the `dimension_separator` each level declares
(`1/0/0` or `1.0.0`), both when its keys are listed and when `--verify` reads
one, and a missing chunk is named the way its own level names objects.

The listing side stays on the standard library on purpose.  The `vc_reader`
capability map lists a Zarr reader, an S3 lister and an array-metadata parser,
but their Python entry points are the compiled `vc_reader._reader` extension,
so using them would require a native build before the audit could look at a
bucket that is already published.  It has to run from a plain checkout with
`python3`, against the live bucket; only `--verify` reaches for numpy and
numcodecs, and only to decode the chunks behind a candidate gap.  AGENTS.md
§4.2 asks callers to use what the capability map lists, so this is taken as the
explicit deviation the section allows and stated here rather than left silent:
the alternative is an audit that only runs after a native build of this
monorepo, which defeats a check meant to follow a publish from a stock Python.

Usage:

    python3 scripts/check_zarr_pyramid.py <store> [<store> ...]
    python3 scripts/check_zarr_pyramid.py --root PHerc1299/representations/predictions/surfaces
    python3 scripts/check_zarr_pyramid.py s3://vesuvius-challenge-open-data/PHerc1299/...zarr
    python3 scripts/check_zarr_pyramid.py local/store.zarr --json
    python3 scripts/check_zarr_pyramid.py --root <key> --verify

A store is a local directory, an `s3://` URL to a key in the audited bucket, or
an `https://` URL to an S3 bucket root and key.  The path of an `https://` URL
is percent-decoded once into the object key, so a copied URL whose key holds a
space or a non-ASCII name names those objects rather than encoding them a
second time.  `--root` sweeps every `*.zarr` folder below that bucket key.

Exit status: 0 when every checked pyramid is complete, 1 when anything was
reported, and 2 when the audit itself failed: an unreadable listing, a request
that kept failing, a declared level with no readable `.zarray`, an unexpected
error, or store locations that hold no pyramid.
Skipped pyramids are listed on stderr and do not change the status.  Needs
Python 3.10 or later.
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import json
import os
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import pairwise, product
from typing import Any, Protocol
from xml.etree import ElementTree

DEFAULT_BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
S3_NAMESPACE = "{http://s3.amazonaws.com/doc/2006-03-01/}"
CHECKS = ("gap", "empty")
# One listing page holds 1000 objects, and a dense render holds hundreds of
# thousands of chunks, so a level above this many is left unlisted and the pairs
# beside it are reported as unchecked.
DEFAULT_MAX_CHUNKS = 50_000


class StoreError(RuntimeError):
    """A request failed, or the requested key does not exist."""


class TransientStoreError(StoreError):
    """The store kept failing, so the audit would be incomplete."""


class VerifyUnavailable(RuntimeError):
    """`--verify` was asked for but the libraries it decodes chunks with are missing."""


class UnsupportedFilter(RuntimeError):
    """A chunk is filtered in a way this script cannot reverse, so it stays a finding."""


class Store(Protocol):
    """The three read operations the checks need."""

    def read(self, key: str) -> bytes: ...

    def children(self, prefix: str) -> tuple[str, ...]: ...

    def keys(self, prefix: str, limit: int | None = None) -> tuple[str, ...]: ...


class HttpStore:
    """Read-only S3 over HTTPS: a plain GET plus list-objects-v2."""

    def __init__(
        self, base: str = DEFAULT_BUCKET, *, timeout: float = 30.0, attempts: int = 4,
    ) -> None:
        self.base = base.rstrip("/") + "/"
        self.timeout = timeout
        self.attempts = attempts

    def read(self, key: str) -> bytes:
        raw = self._get(self.base + urllib.parse.quote(key, safe="/"))
        # Only metadata is unwrapped: a chunk written with the gzip codec has the same magic.
        if raw[:2] != b"\x1f\x8b" or not key.rsplit("/", 1)[-1].startswith(".z"):
            return raw
        try:
            return gzip.decompress(raw)
        except (OSError, EOFError, zlib.error) as failure:
            raise StoreError(f"cannot decompress {key}: {failure}") from failure

    def children(self, prefix: str) -> tuple[str, ...]:
        found: list[str] = []
        for page in self._pages(prefix, delimiter="/"):
            found.extend(
                node.findtext(S3_NAMESPACE + "Prefix") or ""
                for node in page.iter(S3_NAMESPACE + "CommonPrefixes")
            )
        return tuple(found)

    def keys(self, prefix: str, limit: int | None = None) -> tuple[str, ...]:
        found: list[str] = []
        for page in self._pages(prefix):
            found.extend(
                node.findtext(S3_NAMESPACE + "Key") or ""
                for node in page.iter(S3_NAMESPACE + "Contents")
            )
            if limit is not None and len(found) >= limit:
                return tuple(found[:limit])
        return tuple(found)

    def _pages(self, prefix: str, *, delimiter: str = ""):
        token: str | None = None
        while True:
            query = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
            if delimiter:
                query["delimiter"] = delimiter
            if token:
                query["continuation-token"] = token
            url = self.base + "?" + urllib.parse.urlencode(query)
            try:
                page = ElementTree.fromstring(self._get(url))
            except ElementTree.ParseError as failure:
                raise StoreError(f"cannot parse the listing of {prefix}: {failure}") from failure
            yield page
            token = page.findtext(S3_NAMESPACE + "NextContinuationToken") or None
            if not token:
                return

    def _get(self, url: str) -> bytes:
        error: Exception | None = None
        for attempt in range(self.attempts):
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as response:
                    return response.read()
            except urllib.error.HTTPError as failure:
                # 429 is a throttle, not a statement about the key; other 4xx are.
                if failure.code != 429 and failure.code < 500:
                    raise StoreError(f"HTTP {failure.code} for {url}") from failure
                error = failure
            except (OSError, http.client.HTTPException) as failure:
                error = failure
            if attempt + 1 < self.attempts:
                time.sleep(0.5 * 2 ** attempt)
        raise TransientStoreError(
            f"request failed after {self.attempts} attempts: {url} ({error})")


class LocalStore:
    """A directory tree, addressed with the same `/`-separated keys as a bucket."""

    def __init__(self, root: str) -> None:
        self.root = os.path.abspath(root)

    def read(self, key: str) -> bytes:
        path = self._path(key)
        try:
            with open(path, "rb") as handle:
                return handle.read()
        except OSError as failure:
            raise StoreError(f"cannot read {path}: {failure}") from failure

    def children(self, prefix: str) -> tuple[str, ...]:
        path = self._path(prefix)
        try:
            names = sorted(os.listdir(path))
        except OSError as failure:
            raise StoreError(f"cannot list {path}: {failure}") from failure
        return tuple(
            prefix + name + "/" for name in names if os.path.isdir(os.path.join(path, name)))

    def keys(self, prefix: str, limit: int | None = None) -> tuple[str, ...]:
        base = self._path(prefix)
        found: list[str] = []
        for directory, _, files in os.walk(base):
            for name in files:
                relative = os.path.relpath(os.path.join(directory, name), base)
                found.append(prefix + relative.replace(os.sep, "/"))
                if limit is not None and len(found) >= limit:
                    return tuple(found)
        return tuple(found)

    def _path(self, key: str) -> str:
        return os.path.join(self.root, *key.rstrip("/").split("/")) if key.strip("/") else self.root


@dataclass(frozen=True)
class Location:
    store: Store
    prefix: str


def parse_location(value: str, *, bucket: str = DEFAULT_BUCKET) -> Location:
    """A local directory, an `s3://` key in the audited bucket, or an https bucket URL."""
    if value.startswith("s3://"):
        _, _, key = value[len("s3://"):].partition("/")
        return Location(HttpStore(bucket), key)
    parts = urllib.parse.urlsplit(value)
    if parts.scheme in ("http", "https") and parts.netloc:
        # The path is the object key, which was percent-encoded to be part of a URL;
        # HttpStore quotes it again, so it has to be decoded exactly once here.
        return Location(
            HttpStore(f"{parts.scheme}://{parts.netloc}"),
            urllib.parse.unquote(parts.path).strip("/"))
    return Location(LocalStore(value), "")


def join_key(*parts: str) -> str:
    return "/".join(part.strip("/") for part in parts if part.strip("/"))


def ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


@dataclass(frozen=True)
class Finding:
    check: str
    subject: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {"check": self.check, "subject": self.subject, "detail": self.detail}


@dataclass(frozen=True)
class Level:
    path: str
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: str = "|u1"
    compressor: Any = None
    fill_value: Any = 0
    order: str = "C"
    filters: tuple[Any, ...] = ()
    separator: str = "/"

    @property
    def grid(self) -> tuple[int, ...]:
        return tuple(
            ceil_div(shape, chunk)
            for shape, chunk in zip(self.shape, self.chunks, strict=True))

    def chunk_name(self, chunk: tuple[int, ...]) -> str:
        """The object name of a chunk, with the separator this level declares."""
        return self.separator.join(str(index) for index in chunk)


@dataclass(frozen=True)
class PyramidResult:
    root: str
    findings: list[Finding]
    levels: int = 0
    chunks: int = 0
    compared: int = 0
    unlisted: tuple[str, ...] = ()
    explained: int = 0
    skipped: str | None = None
    unreadable: tuple[str, ...] = ()


@dataclass
class Report:
    results: list[PyramidResult] = field(default_factory=list)
    failures: list[tuple[str, str]] = field(default_factory=list)

    @property
    def findings(self) -> list[Finding]:
        return [finding for result in self.results for finding in result.findings]

    @property
    def checked(self) -> int:
        return sum(1 for result in self.results if result.skipped is None)

    @property
    def skipped(self) -> int:
        return sum(1 for result in self.results if result.skipped is not None)

    def as_dict(self) -> dict[str, Any]:
        return {
            "findings": [finding.as_dict() for finding in self.findings],
            "unreadable": [{"root": root, "error": error} for root, error in self.failures],
            "pyramids": {
                "total": len(self.results),
                "checked": self.checked,
                "skipped": self.skipped,
                "skipped_reasons": [
                    {"root": result.root, "reason": result.skipped}
                    for result in self.results if result.skipped is not None
                ],
                "levels": sum(result.levels for result in self.results),
                "chunks": sum(result.chunks for result in self.results),
                "compared_pairs": sum(result.compared for result in self.results),
                "explained_candidates": sum(result.explained for result in self.results),
                "unlisted_levels": [
                    {"root": result.root, "levels": list(result.unlisted)}
                    for result in self.results if result.unlisted
                ],
                "unreadable_levels": [
                    {"root": result.root, "levels": list(result.unreadable)}
                    for result in self.results if result.unreadable
                ],
            },
        }


def level_paths(store: Store, root: str) -> tuple[str, ...]:
    """The levels of a pyramid: its multiscales paths, else its integer folders."""
    declared: list[str] = []
    try:
        attrs = json.loads(store.read(join_key(root, ".zattrs")))
    except TransientStoreError:
        raise  # a store that keeps failing is not a store without multiscales
    except (StoreError, ValueError):
        attrs = None
    multiscales = attrs.get("multiscales") if isinstance(attrs, dict) else None
    # OME-NGFF: with several multiscales, the first one is the default image.
    if isinstance(multiscales, list) and multiscales and isinstance(multiscales[0], dict):
        for dataset in multiscales[0].get("datasets") or ():
            if isinstance(dataset, dict) and isinstance(dataset.get("path"), str):
                declared.append(str(dataset["path"]).strip("/"))
    if declared:
        return tuple(dict.fromkeys(declared))
    try:
        folders = store.children(root + "/" if root else "")
    except TransientStoreError:
        raise
    except StoreError:
        return ()
    names = [folder.rstrip("/").rsplit("/", 1)[-1] for folder in folders]
    return tuple(sorted((name for name in names if name.isdigit()), key=int))


def read_level(store: Store, root: str, path: str) -> Level | None:
    """One level's `.zarray`, or None when it is not a readable Zarr v2 array."""
    try:
        meta = json.loads(store.read(join_key(root, path, ".zarray")))
    except TransientStoreError:
        raise  # dropping the level would silently compare its neighbours instead
    except (StoreError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    shape, chunks = meta.get("shape"), meta.get("chunks")
    if not isinstance(shape, list) or not isinstance(chunks, list):
        return None
    if not shape or len(shape) != len(chunks):
        return None
    if not all(isinstance(value, int) and value > 0 for value in (*shape, *chunks)):
        return None
    dtype = meta.get("dtype")
    order = meta.get("order")
    filters = meta.get("filters")
    if isinstance(filters, dict):
        filters = [filters]
    separator = meta.get("dimension_separator")
    return Level(
        path, tuple(shape), tuple(chunks),
        str(dtype) if isinstance(dtype, str) else "|u1", meta.get("compressor"),
        meta.get("fill_value", 0), order if order == "F" else "C",
        tuple(filters) if isinstance(filters, list) else (),
        separator if separator in (".", "/") else "/")


def chunk_indices(keys: Sequence[str], prefix: str, ndim: int) -> set[tuple[int, ...]]:
    """Chunk coordinates from the object names under one level."""
    prefix = prefix.rstrip("/") + "/"
    found: set[tuple[int, ...]] = set()
    for key in keys:
        if not key.startswith(prefix):
            continue
        relative = key[len(prefix):]
        parts = relative.split("/")
        if len(parts) != ndim:
            parts = relative.split(".")
        if len(parts) != ndim or not all(part.isdigit() for part in parts):
            continue
        found.add(tuple(int(part) for part in parts))
    return found


def level_factor(fine: Level, coarse: Level) -> tuple[int, ...] | None:
    """How much coarser `coarse` is, per axis, when the two are one pyramid step apart."""
    if len(fine.shape) != len(coarse.shape):
        return None
    factors: list[int] = []
    for fine_shape, coarse_shape in zip(fine.shape, coarse.shape, strict=True):
        factor = max(1, round(fine_shape / coarse_shape))
        if ceil_div(fine_shape, factor) != coarse_shape:
            return None
        factors.append(factor)
    if all(factor == 1 for factor in factors):
        return None  # two levels of the same shape are not a pyramid step
    return tuple(factors)


def parent_chunks(
    child: tuple[int, ...], fine: Level, factors: tuple[int, ...], coarse: Level,
) -> list[tuple[int, ...]]:
    """Every chunk of `coarse` that the voxels of `child` reduce into.

    Usually one; two or more when the finer chunk straddles a coarse chunk boundary
    (for example finer chunks of 192 under coarse chunks of 128 at factor 2).
    """
    ranges = []
    for index, size, chunk, factor, coarse_chunk, grid in zip(
            child, fine.shape, fine.chunks, factors, coarse.chunks, coarse.grid, strict=True):
        first = index * chunk // factor // coarse_chunk
        last = (min(index * chunk + chunk, size) - 1) // factor // coarse_chunk
        ranges.append(range(first, min(last, grid - 1) + 1))
    return list(product(*ranges))


def region_under(
    child: tuple[int, ...], fine: Level, factors: Sequence[int],
    parent: tuple[int, ...], coarse: Level,
) -> tuple[slice, ...]:
    """The part of a decoded `child` chunk that reduces into `parent`, inside the array."""
    region = []
    for index, size, chunk, factor, coarse_index, coarse_chunk in zip(
            child, fine.shape, fine.chunks, factors, parent, coarse.chunks, strict=True):
        start = index * chunk
        low = max(start, coarse_index * coarse_chunk * factor)
        high = min(start + chunk, (coarse_index + 1) * coarse_chunk * factor, size)
        region.append(slice(low - start, high - start))
    return tuple(region)


def _numpy() -> Any:
    try:
        import numpy
    except ImportError as error:  # pragma: no cover - depends on the checkout
        raise VerifyUnavailable("--verify needs numpy: pip install numpy") from error
    return numpy


def _numcodecs() -> Any:
    try:
        import numcodecs
    except ImportError as error:  # pragma: no cover - depends on the checkout
        raise VerifyUnavailable(
            "decoding a compressed or filtered chunk needs numcodecs: "
            "pip install numcodecs") from error
    return numcodecs


def decode_chunk(raw: bytes, level: Level) -> Any:
    """One chunk as an array: raw bytes when it is uncompressed and unfiltered."""
    numpy = _numpy()
    data: Any = raw
    if level.compressor:
        data = _numcodecs().get_codec(level.compressor).decode(data)
    for spec in reversed(level.filters):
        # Zarr v2 encodes the filters in the order they are declared and decodes
        # them in reverse; a chunk read without this does not hold voxel values.
        try:
            codec = _numcodecs().get_codec(spec)
        except Exception as failure:  # an unknown or unusable filter is not guessed at
            raise UnsupportedFilter(f"{spec}") from failure
        data = codec.decode(data)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        data = numpy.ascontiguousarray(data)  # a filter may hand back an array
    array = numpy.frombuffer(data, numpy.dtype(level.dtype))
    return array.reshape(level.chunks, order=level.order)


def chunk_carries_data(
    store: Store, root: str, fine: Level, child: tuple[int, ...],
    factors: Sequence[int], coarse: Level, parent: tuple[int, ...],
) -> tuple[int | None, str]:
    """Non-fill voxels of `child` under `parent`, and why none could be counted.

    `0` is all fill value and `None` means the chunk could not be read as voxels;
    the second element says why, for the finding's own wording.
    """
    try:
        array = decode_chunk(
            store.read(join_key(root, fine.path, fine.chunk_name(child))), fine)
        part = array[region_under(child, fine, factors, parent, coarse)]
        fill = _numpy().array(0 if fine.fill_value is None else fine.fill_value, dtype=array.dtype)
        return int(_numpy().count_nonzero(part != fill)), ""
    except UnsupportedFilter as failure:
        return None, f"uses a filter the checker cannot reverse ({failure})"
    except VerifyUnavailable:
        raise
    except Exception:  # any read or codec failure keeps the gap reported
        return None, "could not be decoded"


def gap_findings(
    root: str, declared: Sequence[str], levels: dict[str, Level],
    chunk_sets: dict[str, set[tuple[int, ...]]], *, store: Store | None = None,
) -> tuple[list[Finding], int, int]:
    """Chunks a coarse level does not carry, the level pairs compared, and explained gaps.

    Pairs are the consecutive levels `.zattrs` declares, so a level that could not be
    read is never stepped over: the two beside it are not neighbours and are not
    compared.  Without a store, every missing parent is reported as a gap.  With one,
    the finer chunks under it are decoded first and a gap whose finer voxels under it
    are all fill value is counted as explained instead: the writer skips an empty chunk.
    """
    findings: list[Finding] = []
    compared = 0
    explained = 0
    for fine_path, coarse_path in pairwise(declared):
        if fine_path not in levels or coarse_path not in levels:
            continue  # one of them has no readable header, so the pair is not a step
        fine, coarse = levels[fine_path], levels[coarse_path]
        if fine.path not in chunk_sets or coarse.path not in chunk_sets:
            continue  # a level over the listing limit; its neighbour pair is not checked
        factors = level_factor(fine, coarse)
        if factors is None:
            continue
        compared += 1
        children_by_parent: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
        for child in sorted(chunk_sets[fine.path]):
            if any(index >= grid for index, grid in zip(child, fine.grid, strict=True)):
                continue  # a stray object past the end of the level, not data of it
            for parent in parent_chunks(child, fine, factors, coarse):
                if parent not in chunk_sets[coarse.path]:
                    children_by_parent.setdefault(parent, []).append(child)
        for parent in sorted(children_by_parent):
            children = children_by_parent[parent]
            proof = "; not decoded (--verify reads the finer chunks)"
            if store is not None:
                # Fill value under the parent does not force it to exist; a chunk
                # that cannot be decoded is kept rather than explained away.
                carried: int | None = 0
                reason = ""
                for child in children:
                    carried, reason = chunk_carries_data(
                        store, root, fine, child, factors, coarse, parent)
                    if carried != 0:
                        break
                if carried == 0:
                    explained += 1
                    continue
                witness = f"{fine.path}/{fine.chunk_name(child)}"
                proof = (f"; {witness} holds {carried} non-fill voxels under it" if carried
                         else f"; {witness} {reason or 'could not be decoded'}")
            examples = ", ".join(
                f"{fine.path}/{fine.chunk_name(child)}" for child in children[:2])
            more = "" if len(children) <= 2 else f" and {len(children) - 2} more"
            findings.append(Finding(
                "gap", join_key(root, coarse.path, coarse.chunk_name(parent)),
                f"level {coarse.path} stores no chunk here while level {fine.path} stores "
                f"{len(children)} below it ({examples}{more}){proof}; a read of the coarse level "
                "returns the fill value there"))
    return findings, compared, explained


def audit_pyramid(
    store: Store, root: str, *, checks: Sequence[str] = CHECKS,
    max_chunks: int = DEFAULT_MAX_CHUNKS, verify: bool = False,
) -> PyramidResult:
    declared = level_paths(store, root)
    levels: dict[str, Level] = {}
    unreadable: list[str] = []
    for path in declared:
        level = read_level(store, root, path)
        if level is None:
            # A declared level with no readable header is a failure, not an absent
            # level: dropping it would compare its neighbours as if they were adjacent.
            unreadable.append(path)
        else:
            levels[path] = level
    if not levels:
        return PyramidResult(
            root, [], skipped="no Zarr v2 level with a readable .zarray",
            unreadable=tuple(unreadable))

    # A dense level costs one listing page per 1000 objects, so a level over the
    # limit is left unlisted and only the pairs beside it go unchecked.
    chunk_sets: dict[str, set[tuple[int, ...]]] = {}
    unlisted: list[str] = []
    for level in levels.values():
        prefix = join_key(root, level.path)
        # `empty` only needs one chunk key per level, not the whole listing.
        listed = store.keys(prefix + "/", max_chunks + 1 if "gap" in checks else 16)
        if "gap" in checks and len(listed) > max_chunks:
            unlisted.append(level.path)
            continue
        chunk_sets[level.path] = chunk_indices(listed, prefix, len(level.shape))

    count = sum(len(indices) for indices in chunk_sets.values())
    findings: list[Finding] = []
    compared = 0
    explained = 0
    if "gap" in checks:
        findings, compared, explained = gap_findings(
            root, declared, levels, chunk_sets, store=store if verify else None)
    # Without a readable header on every declared level, an empty listing does not
    # say the store is empty: that level's chunks were never listed.
    empty = "empty" in checks and count == 0 and not unlisted and not unreadable
    if empty:
        findings.append(Finding(
            "empty", root + "/",
            f"none of its {len(levels)} levels stores a chunk; every read returns the fill value"))
    skipped = None
    if "gap" in checks and len(levels) < 2 and not empty:
        skipped = "fewer than two readable levels"
    elif "gap" in checks and not compared and not empty:
        if unreadable:
            skipped = (f"level {', '.join(unreadable)} has no readable .zarray, so its level "
                       "pairs were not compared")
        elif unlisted:
            skipped = f"no two levels were listed within {max_chunks} objects (raise --max-chunks)"
        else:
            skipped = "no two adjacent levels are one pyramid step apart"
    return PyramidResult(
        root=root, findings=findings, levels=len(levels), chunks=count, compared=compared,
        unlisted=tuple(unlisted), explained=explained, skipped=skipped,
        unreadable=tuple(unreadable))


def zarr_roots(store: Store, prefix: str) -> tuple[str, ...]:
    """Every `*.zarr` folder below a bucket key, at any depth."""
    found: list[str] = []
    pending = [prefix.rstrip("/") + "/" if prefix.strip("/") else ""]  # "" is the bucket root
    while pending:
        current = pending.pop()
        for child in store.children(current):
            if child.rstrip("/").rsplit("/", 1)[-1].endswith(".zarr"):
                found.append(child.rstrip("/"))
            else:
                pending.append(child)
    return tuple(sorted(found))


def audit(
    locations: Sequence[Location], *, checks: Sequence[str] = CHECKS,
    max_chunks: int = DEFAULT_MAX_CHUNKS, workers: int = 8, verify: bool = False,
) -> Report:
    roots: list[tuple[Store, str]] = []
    for location in locations:
        prefix = location.prefix.rstrip("/")
        paths = () if prefix.endswith(".zarr") else level_paths(location.store, prefix)
        # Digit-named folders (timestamped segment ids) are not levels unless one holds a .zarray.
        if prefix.endswith(".zarr") or (paths and read_level(location.store, prefix, paths[0])):
            roots.append((location.store, prefix))
        else:
            for root in zarr_roots(location.store, location.prefix):
                roots.append((location.store, root))

    def inspect(root: tuple[Store, str]) -> PyramidResult:
        try:
            return audit_pyramid(
                root[0], root[1], checks=checks, max_chunks=max_chunks, verify=verify)
        except StoreError as failure:
            # One unreadable store must not cost the sweep the other 43; the run
            # still ends with status 2 so an incomplete audit never looks clean.
            return PyramidResult(root[1], [], skipped=f"could not read it: {failure}")

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(inspect, roots))
    results.sort(key=lambda result: result.root)
    failures: list[tuple[str, str]] = []
    for result in results:
        if result.skipped and result.skipped.startswith("could not read it: "):
            failures.append((result.root, result.skipped.split(": ", 1)[-1]))
        # A declared level that could not be read leaves the audit incomplete, even
        # when the pairs beside it reported cleanly.
        failures.extend(
            (result.root, f"level {path} has no readable .zarray") for path in result.unreadable)
    return Report(results, failures)


def main(argv: Sequence[str] | None = None, *, store: Store | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report Zarr v2 pyramid chunks that a coarser level does not carry.")
    parser.add_argument(
        "stores", nargs="*",
        help="local directory, s3:// URL, or https bucket URL of a Zarr pyramid")
    parser.add_argument(
        "--root", action="append", default=[], metavar="PREFIX",
        help="sweep every *.zarr folder below this bucket key (repeatable)")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET, help="bucket base URL")
    parser.add_argument(
        "--check", action="append", choices=CHECKS,
        help="run only this check (repeatable; default: all)")
    parser.add_argument(
        "--max-chunks", type=int, default=DEFAULT_MAX_CHUNKS,
        help="leave a level unlisted, and the level pairs beside it unchecked, when it holds "
             "more objects than this (default: %(default)s)")
    parser.add_argument(
        "--verify", action="store_true",
        help="decode the finer chunks under a gap and drop it when they are all fill value")
    parser.add_argument("--workers", type=int, default=8, help="pyramids checked in parallel")
    parser.add_argument("--json", action="store_true", help="emit findings as JSON")
    args = parser.parse_args(argv)

    if not args.stores and not args.root:
        parser.error("give a store location or --root")

    locations: list[Location] = []
    if store is not None:
        # A store handed in by a test keeps the command line's own arguments.
        for value in args.stores or args.root:
            locations.append(Location(store, value.strip("/")))
    else:
        for value in args.stores:
            locations.append(parse_location(value, bucket=args.bucket))
        http_store = HttpStore(args.bucket)
        for prefix in args.root:
            locations.append(Location(http_store, prefix.strip("/")))

    checks = tuple(args.check or CHECKS)
    try:
        report = audit(
            locations, checks=checks, max_chunks=args.max_chunks, workers=args.workers,
            verify=args.verify)
    except TransientStoreError as error:
        print(f"bucket request failed: {error}", file=sys.stderr)
        return 2
    except StoreError as error:
        print(f"cannot read the bucket: {error}", file=sys.stderr)
        return 2
    except VerifyUnavailable as error:
        print(f"cannot verify a gap: {error}", file=sys.stderr)
        return 2
    except Exception:  # a crash must not exit 1, which means "findings"
        traceback.print_exc()
        return 2

    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    else:
        for finding in report.findings:
            print(f"{finding.check:6} {finding.subject}")
            print(f"       {finding.detail}")
        print(f"\n{len(report.findings)} finding(s)")

    total = len(report.results)
    print(
        f"{report.checked}/{total} pyramids checked, {report.skipped} skipped; "
        f"{sum(result.levels for result in report.results)} levels, "
        f"{sum(result.chunks for result in report.results)} chunks listed, "
        f"{sum(result.compared for result in report.results)} level pairs compared",
        file=sys.stderr)
    if args.verify:
        print(
            f"{sum(result.explained for result in report.results)} candidate gaps explained: "
            "the finer voxels under them are all the fill value",
            file=sys.stderr)
    for result in report.results:
        if result.skipped is not None:
            print(f"skipped {result.root}: {result.skipped}", file=sys.stderr)
        if result.unlisted:
            print(
                f"partial {result.root}: level {', '.join(result.unlisted)} lists "
                f"more than {args.max_chunks} objects",
                file=sys.stderr)
    if report.failures:
        for root, error in report.failures:
            print(f"cannot read {root}: {error}", file=sys.stderr)
        print("the audit is incomplete", file=sys.stderr)
        return 2
    if not report.checked:
        print("no pyramid could be read; the audit is empty", file=sys.stderr)
        return 2
    return 1 if report.findings else 0


if __name__ == "__main__":
    sys.exit(main())
