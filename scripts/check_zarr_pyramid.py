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
`--verify` closes that gap for the reported candidates: it decodes the finer
chunks under each and drops the ones that are all fill value (needs numpy, and
numcodecs for a compressed array).

The downgrade factor of each axis is read from the two level shapes
(`ceil(shape[k] / shape[k + 1])`), not assumed to be 2: `vc_render_tifxyz`
reduces only y and x, leaving z at 1, while other writers halve all three.

The listing side stays on the standard library on purpose.  The `vc_reader`
capability map lists a Zarr reader, an S3 lister and an array-metadata parser,
but their Python entry points are the compiled `vc_reader._reader` extension,
so using them would require a native build before the audit could look at a
bucket that is already published.  It has to run from a plain checkout with
`python3`, against the live bucket; only `--verify` reaches for numpy and
numcodecs, and only to decode the chunks behind a candidate gap.

Usage:

    python3 scripts/check_zarr_pyramid.py <store> [<store> ...]
    python3 scripts/check_zarr_pyramid.py --root PHerc1299/representations/predictions/surfaces
    python3 scripts/check_zarr_pyramid.py s3://vesuvius-challenge-open-data/PHerc1299/...zarr
    python3 scripts/check_zarr_pyramid.py local/store.zarr --json
    python3 scripts/check_zarr_pyramid.py --root <key> --verify

A store is a local directory, an `s3://` URL to a key in the audited bucket, or
an `https://` URL to an S3 bucket root and key.  `--root` sweeps every `*.zarr`
folder below that bucket key.

Exit status: 0 when every pyramid is complete, 1 when anything was reported,
and 2 when no pyramid could be read: an unreadable listing, a request that
kept failing, or store locations that hold no pyramid.
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import pairwise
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
        raw = self._get(self.base + key)
        if raw[:2] != b"\x1f\x8b":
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
        return Location(HttpStore(f"{parts.scheme}://{parts.netloc}"), parts.path.strip("/"))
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

    @property
    def grid(self) -> tuple[int, ...]:
        return tuple(
            ceil_div(shape, chunk)
            for shape, chunk in zip(self.shape, self.chunks, strict=True))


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


@dataclass
class Report:
    results: list[PyramidResult] = field(default_factory=list)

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
                "unlisted_levels": [
                    {"root": result.root, "levels": list(result.unlisted)}
                    for result in self.results if result.unlisted
                ],
            },
        }


def level_paths(store: Store, root: str) -> tuple[str, ...]:
    """The levels of a pyramid: its multiscales paths, else its integer folders."""
    declared: list[str] = []
    try:
        attrs = json.loads(store.read(join_key(root, ".zattrs")))
    except (StoreError, ValueError):
        attrs = None
    if isinstance(attrs, dict):
        for multiscale in attrs.get("multiscales") or ():
            if not isinstance(multiscale, dict):
                continue
            for dataset in multiscale.get("datasets") or ():
                if isinstance(dataset, dict) and isinstance(dataset.get("path"), str):
                    declared.append(str(dataset["path"]).strip("/"))
    if declared:
        return tuple(dict.fromkeys(declared))
    try:
        folders = store.children(root + "/" if root else "")
    except StoreError:
        return ()
    names = [folder.rstrip("/").rsplit("/", 1)[-1] for folder in folders]
    return tuple(sorted((name for name in names if name.isdigit()), key=int))


def read_level(store: Store, root: str, path: str) -> Level | None:
    """One level's `.zarray`, or None when it is not a readable Zarr v2 array."""
    try:
        meta = json.loads(store.read(join_key(root, path, ".zarray")))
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
    return Level(
        path, tuple(shape), tuple(chunks),
        str(dtype) if isinstance(dtype, str) else "|u1", meta.get("compressor"))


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
    return tuple(factors)


def parent_chunk(
    child: tuple[int, ...], fine: Level, factors: tuple[int, ...], coarse: Level,
) -> tuple[int, ...] | None:
    """The chunk of `coarse` covering `child`, or None when it lies outside that level."""
    parent = tuple(
        (index * fine_chunk) // (factor * coarse_chunk)
        for index, fine_chunk, factor, coarse_chunk in zip(
            child, fine.chunks, factors, coarse.chunks, strict=True)
    )
    if any(index >= grid for index, grid in zip(parent, coarse.grid, strict=True)):
        return None
    return parent


def format_chunk(chunk: tuple[int, ...]) -> str:
    return "/".join(str(index) for index in chunk)


def decode_chunk(raw: bytes, level: Level) -> Any:
    """One chunk as an array: raw bytes when it is uncompressed, else numcodecs."""
    import numpy

    data = raw
    if level.compressor:
        try:
            import numcodecs
        except ImportError as error:  # pragma: no cover - depends on the checkout
            raise VerifyUnavailable(
                "decoding a compressed chunk needs numcodecs: pip install numcodecs") from error
        data = numcodecs.get_codec(level.compressor).decode(raw)
    return numpy.frombuffer(data, numpy.dtype(level.dtype)).reshape(level.chunks)


def blocks_with_data(chunk: Any, factors: Sequence[int]) -> int:
    """How many blocks of the finer chunk reduce to something other than the fill value."""
    index = tuple(
        slice(0, size // factor * factor)
        for size, factor in zip(chunk.shape, factors, strict=True))
    trimmed = chunk[index]
    shape: list[int] = []
    for size, factor in zip(trimmed.shape, factors, strict=True):
        shape += [size // factor, factor]
    means = trimmed.reshape(shape).mean(axis=tuple(range(1, len(shape), 2)))
    return int((means != 0).sum())


def chunk_carries_data(store: Store, root: str, level: Level, chunk: tuple[int, ...],
                       factors: Sequence[int]) -> int | None:
    """Non-fill blocks in one chunk; 0 means all fill value, None could not be decoded."""
    try:
        raw = store.read(join_key(root, level.path, format_chunk(chunk)))
        array = decode_chunk(raw, level)
    except (StoreError, ValueError, TypeError):
        return None
    return blocks_with_data(array, factors)


def gap_findings(
    root: str, level_paths_in_order: Sequence[Level], chunk_sets: dict[str, set[tuple[int, ...]]],
    *, store: Store | None = None,
) -> tuple[list[Finding], int, int]:
    """Chunks a coarse level does not carry, the level pairs compared, and explained gaps.

    Without a store, every missing parent is reported as a gap.  With one, the finer
    chunks under it are decoded first and a gap whose finer chunks are all fill value
    is counted as explained instead: the writer skips a chunk whose content is empty.
    """
    findings: list[Finding] = []
    compared = 0
    explained = 0
    for fine, coarse in pairwise(level_paths_in_order):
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
            parent = parent_chunk(child, fine, factors, coarse)
            if parent is not None and parent not in chunk_sets[coarse.path]:
                children_by_parent.setdefault(parent, []).append(child)
        for parent in sorted(children_by_parent):
            children = children_by_parent[parent]
            carried: int | None = None
            if store is not None:
                # A chunk that is all fill value does not force its parent to exist;
                # an undecodable one is kept rather than explained away.
                carried = 0
                for child in children:
                    count = chunk_carries_data(store, root, fine, child, factors)
                    if count is None or count:
                        carried = count or -1
                        break
                if carried == 0:
                    explained += 1
                    continue
            examples = ", ".join(
                f"{fine.path}/{format_chunk(child)}" for child in children[:2])
            more = "" if len(children) <= 2 else f" and {len(children) - 2} more"
            proof = (f"; the finer chunk holds {carried} blocks of non-fill data"
                     if carried and carried > 0 else "")
            findings.append(Finding(
                "gap", join_key(root, coarse.path, format_chunk(parent)),
                f"level {coarse.path} stores no chunk here while level {fine.path} stores "
                f"{len(children)} below it ({examples}{more}){proof}; a read of the coarse level "
                "returns the fill value there"))
    return findings, compared, explained


def audit_pyramid(
    store: Store, root: str, *, checks: Sequence[str] = CHECKS,
    max_chunks: int = DEFAULT_MAX_CHUNKS, verify: bool = False,
) -> PyramidResult:
    levels: list[Level] = []
    for path in level_paths(store, root):
        level = read_level(store, root, path)
        if level is not None:
            levels.append(level)
    if not levels:
        return PyramidResult(root, [], skipped="no Zarr v2 level with a readable .zarray")

    # A dense level costs one listing page per 1000 objects, so a level over the
    # limit is left unlisted and only the pairs beside it go unchecked.
    chunk_sets: dict[str, set[tuple[int, ...]]] = {}
    unlisted: list[str] = []
    for level in levels:
        prefix = join_key(root, level.path)
        listed = store.keys(prefix + "/", max_chunks + 1 if "gap" in checks else None)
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
            root, levels, chunk_sets, store=store if verify else None)
    empty = "empty" in checks and count == 0 and not unlisted
    if empty:
        findings.append(Finding(
            "empty", root + "/",
            f"none of its {len(levels)} levels stores a chunk; every read returns the fill value"))
    skipped = None
    if len(levels) < 2 and not empty:
        skipped = "fewer than two readable levels"
    elif "gap" in checks and not compared and not empty:
        skipped = f"no two levels were listed within {max_chunks} objects (raise --max-chunks)"
    return PyramidResult(
        root, findings, len(levels), count, compared, tuple(unlisted), explained, skipped)


def zarr_roots(store: Store, prefix: str) -> tuple[str, ...]:
    """Every `*.zarr` folder below a bucket key, at any depth."""
    found: list[str] = []
    pending = [prefix.rstrip("/") + "/"]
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
        if (prefix and prefix.endswith(".zarr")) or level_paths(location.store, prefix):
            roots.append((location.store, prefix))
        else:
            for root in zarr_roots(location.store, location.prefix):
                roots.append((location.store, root))

    def inspect(root: tuple[Store, str]) -> PyramidResult:
        return audit_pyramid(
            root[0], root[1], checks=checks, max_chunks=max_chunks, verify=verify)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(inspect, roots))
    results.sort(key=lambda result: result.root)
    return Report(results)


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
        help="skip a pyramid whose level lists more objects than this (default: %(default)s)")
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
            "the finer chunks under them are entirely the fill value",
            file=sys.stderr)
    for result in report.results:
        if result.skipped is not None:
            print(f"skipped {result.root}: {result.skipped}", file=sys.stderr)
        if result.unlisted:
            print(
                f"partial {result.root}: level {', '.join(result.unlisted)} lists "
                f"more than {args.max_chunks} objects",
                file=sys.stderr)
    if not report.checked:
        print("no pyramid could be read; the audit is empty", file=sys.stderr)
        return 2
    return 1 if report.findings else 0


if __name__ == "__main__":
    sys.exit(main())
