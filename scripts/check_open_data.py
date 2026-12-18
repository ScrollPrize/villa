#!/usr/bin/env python3
"""Compare a Vesuvius open-data bucket with the `metadata.json` that describes it.

The bucket and `metadata.json` are published by different jobs and nothing
compares them afterwards.  This script does that comparison with read-only
requests: S3 list calls plus one small `.zattrs` GET per surface volume.  No
volume data is downloaded.

Checks:

  orphan  A folder under `<sample>/volumes/` that no origin in the same sample's
          `metadata.json` entry points at.  A sample missing from the catalogue
          is not covered.
  scale   A surface volume whose OME-NGFF in-plane pixel size is not what its
          own folder name implies: `<px>um-...-L<k>.zarr` -> `px * 2 ** k`.
          Z spacing is not checked, and a scale with no axis unit is the
          renderer's relative pyramid, accepted only when it is 1.0.
  level   A surface volume whose `source_group` disagrees with its `-L<k>` suffix.

An origin's location is its access root's URL joined with its path, and only a
`public-read` location in the audited bucket names a key there.  A location in
another store, such as the canonical bucket, covers no folder here.  An origin with no roots is a plain
path: a URL, `<sample>/...`, or a path relative to the sample folder (`volumes/x.zarr`).
An origin written for another sample stays that other key, so it cannot cover a
folder here.

This stays on the standard library on purpose.  The `vc_reader` capability map lists
the catalogue, S3 listing and Zarr attribute readers, but its Python side is the
compiled `vc_reader._catalog` / `vc_reader._reader` extensions: calling them would
make the audit need a native `vc_reader` build before it can look at a bucket, and it
has to run from a plain checkout with `python3`.

Usage:

    python3 scripts/check_open_data.py                 # every check, table output
    python3 scripts/check_open_data.py --json          # machine readable
    python3 scripts/check_open_data.py --check orphan  # one check
    python3 scripts/check_open_data.py --catalog local/metadata.json

Exit status: 0 when the bucket matches, 1 when anything was reported, and 2 when
the audit could not run: an unreadable catalogue, a bucket request that kept
failing, or a requested scale or level check that compared no surface volume.
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
import zlib
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
DEFAULT_CATALOG = "metadata.json"
S3_NAMESPACE = "{http://s3.amazonaws.com/doc/2006-03-01/}"
SURFACE_NAME = re.compile(
    r"^(?P<px>[0-9.]+)um-.*?volume-[0-9]+(?P<suffix>(?:-[A-Za-z0-9]+)*)\.zarr$"
)
LEVEL_SUFFIX = re.compile(r"-L(?P<level>[0-9]+)(?=$|-)")
RELATIVE_SCALE = 1.0
# Folder names print the pixel size with up to three decimals, so a value within
# a thousandth of `px * 2 ** k` is the same size rounded.
SCALE_TOLERANCE = 1e-3
# Voxel units the renderer writes, as micrometres per unit.
MICROMETERS_PER_UNIT = {
    "micrometer": 1.0, "micrometre": 1.0, "um": 1.0, "\u00b5m": 1.0,
    "nanometer": 1e-3, "nanometre": 1e-3, "nm": 1e-3,
    "millimeter": 1e3, "millimetre": 1e3, "mm": 1e3,
    "meter": 1e6, "metre": 1e6, "m": 1e6,
}
CHECKS = ("orphan", "scale", "level")


class BucketError(RuntimeError):
    """A bucket request failed, or the requested key does not exist."""


class TransientBucketError(BucketError):
    """The bucket kept failing, so the audit would be incomplete."""


class Store(Protocol):
    """The two read operations the checks need."""

    def read(self, key: str) -> bytes: ...

    def folders(self, prefix: str) -> tuple[str, ...]: ...


class HttpStore:
    """Read-only S3 over HTTPS: a plain GET plus list-objects-v2 with a delimiter."""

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
            raise BucketError(f"cannot decompress {key}: {failure}") from failure

    def folders(self, prefix: str) -> tuple[str, ...]:
        found: list[str] = []
        token: str | None = None
        while True:
            query = {"list-type": "2", "prefix": prefix, "delimiter": "/", "max-keys": "1000"}
            if token:
                query["continuation-token"] = token
            url = self.base + "?" + urllib.parse.urlencode(query)
            try:
                page = ElementTree.fromstring(self._get(url))
            except ElementTree.ParseError as failure:
                raise BucketError(f"cannot parse the listing of {prefix}: {failure}") from failure
            found.extend(
                node.findtext(S3_NAMESPACE + "Prefix") or ""
                for node in page.iter(S3_NAMESPACE + "CommonPrefixes")
            )
            token = page.findtext(S3_NAMESPACE + "NextContinuationToken") or None
            if not token:
                return tuple(found)

    def _get(self, url: str) -> bytes:
        error: Exception | None = None
        for attempt in range(self.attempts):
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as response:
                    return response.read()
            except urllib.error.HTTPError as failure:
                # 429 is the bucket or a proxy asking for a slower retry, not a
                # statement about the key; any other 4xx is.
                if failure.code != 429 and failure.code < 500:
                    raise BucketError(f"HTTP {failure.code} for {url}") from failure
                error = failure
            except (OSError, http.client.HTTPException) as failure:
                # URLError, timeouts, resets, and a short body (IncompleteRead).
                error = failure
            if attempt + 1 < self.attempts:
                time.sleep(0.5 * 2 ** attempt)
        raise TransientBucketError(
            f"request failed after {self.attempts} attempts: {url} ({error})")


@dataclass(frozen=True)
class Finding:
    check: str
    subject: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {"check": self.check, "subject": self.subject, "detail": self.detail}


@dataclass(frozen=True)
class SurfaceName:
    pixel_um: float
    level: int


@dataclass(frozen=True)
class DeclaredScale:
    value: float
    unit: str | None


@dataclass(frozen=True)
class Coverage:
    total: int
    checked: int
    skipped_paths: tuple[str, ...] = ()

    @property
    def skipped(self) -> int:
        return self.total - self.checked


@dataclass(frozen=True)
class Report:
    findings: list[Finding]
    surface: dict[str, Coverage]
    samples: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "findings": [finding.as_dict() for finding in self.findings],
            "surface_volumes": {
                check: {
                    "total": coverage.total,
                    "checked": coverage.checked,
                    "skipped": coverage.skipped,
                    "skipped_paths": list(coverage.skipped_paths),
                }
                for check, coverage in self.surface.items()
            },
            "samples": self.samples,
        }


def load_catalog(
    store: Store, source: str = DEFAULT_CATALOG, *, local: bool = True,
) -> dict[str, Any]:
    """Read `metadata.json` from a local path when asked, otherwise from the bucket."""
    if local and os.path.isfile(source):
        with open(source, "rb") as handle:
            raw = handle.read()
        document = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    else:
        document = json.loads(store.read(source))
    if not isinstance(document, dict) or not isinstance(document.get("samples"), dict):
        raise ValueError(f"{source} is not a Vesuvius catalogue")
    return document


def _data_origins(record: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for entry in record.get("data") or ():
        if not isinstance(entry, dict):
            continue
        for origin in entry.get("origins") or ():
            if isinstance(origin, dict):
                yield origin


def _bucket_location(url: str) -> tuple[str, str]:
    """An S3 URL (`s3://`, virtual-hosted or path-style) as (bucket, key); any other
    URL is (host, path)."""
    location = urllib.parse.urlsplit(url)
    host, key = location.netloc, location.path.strip("/")
    if location.scheme != "s3" and host.endswith(".amazonaws.com"):
        if host.startswith(("s3.", "s3-")):
            host, _, key = key.partition("/")
        elif ".s3" in host:
            host = host.rsplit(".s3", 1)[0]
    return host, key


def _origin_keys(
    sample_name: str, origin: dict[str, Any], catalogue: set[str], bucket: str,
) -> Iterable[str]:
    """An origin's public locations in the audited bucket, as keys there."""
    path = str(origin.get("path") or "").strip()
    roots = origin.get("access_roots")
    if isinstance(roots, list) and roots:
        locations = [
            str(root["url"]).rstrip("/") + "/" + path.lstrip("/") for root in roots
            if isinstance(root, dict) and root.get("url")
            and str(root.get("usage") or "public-read") == "public-read"]
    else:
        locations = [path]
    audited, prefix = _bucket_location(bucket)
    for location in locations:
        if urllib.parse.urlsplit(location).scheme:
            host, key = _bucket_location(location)
            if host != audited:
                continue
            if prefix:
                if not key.startswith(prefix + "/"):
                    continue
                key = key[len(prefix) + 1:]
        else:
            key = location.strip("/")
            if key and key.split("/", 1)[0] not in catalogue:
                key = f"{sample_name}/{key}"
        if key:
            yield key


def sample_references(
    sample: dict[str, Any], sample_name: str, catalogue: set[str], bucket: str = DEFAULT_BUCKET,
) -> set[str]:
    """Every origin in one sample's entry, as keys in the audited bucket."""
    keys: set[str] = set()
    for group in ("volumes", "segments"):
        for record in (sample.get(group) or {}).values():
            for origin in _data_origins(record):
                keys.update(_origin_keys(sample_name, origin, catalogue, bucket))
    return keys


def check_orphans(
    document: dict[str, Any], store: Store, *, bucket: str = DEFAULT_BUCKET,
) -> list[Finding]:
    findings: list[Finding] = []
    samples = set(document["samples"])
    for sample_name in sorted(samples):
        keys = sample_references(document["samples"][sample_name], sample_name, samples, bucket)
        for folder in store.folders(f"{sample_name}/volumes/"):
            key = folder.rstrip("/")
            if key in keys:
                continue
            findings.append(Finding(
                "orphan", key + "/",
                "no metadata.json data entry points at this volume folder"))
    return findings


def surface_volume_paths(
    document: dict[str, Any], bucket: str = DEFAULT_BUCKET,
) -> tuple[str, ...]:
    paths: set[str] = set()
    samples = set(document["samples"])
    for sample_name, sample in document["samples"].items():
        for segment in (sample.get("segments") or {}).values():
            for origin in _data_origins(segment):
                for key in _origin_keys(sample_name, origin, samples, bucket):
                    if "/surface-volumes/" in key and key.endswith(".zarr"):
                        paths.add(key + "/")
    return tuple(sorted(paths))


def parse_surface_name(path: str) -> SurfaceName | None:
    """`<px>um-...-volume-<id>[-L<k>...].zarr/` -> pixel size and pyramid level."""
    name = path.rstrip("/").rsplit("/", 1)[-1]
    match = SURFACE_NAME.match(name)
    if match is None:
        return None
    try:
        pixel_um = float(match.group("px"))
    except ValueError:
        return None
    level = LEVEL_SUFFIX.search(match.group("suffix"))
    return SurfaceName(pixel_um, int(level.group("level")) if level else 0)


def _axis_index(axes: Sequence[Any], name: str) -> int | None:
    for index, axis in enumerate(axes):
        if isinstance(axis, dict) and axis.get("name") == name:
            return index
    return None


def declared_scale(attrs: dict[str, Any]) -> DeclaredScale | None:
    """The in-plane pixel size and its unit, when both are readable.

    The renderer writes ZYX axes with `scale = (voxel * slice_step, voxel / px, voxel / px)`,
    so the first scale value is the spacing between layers, not the pixel size.
    """
    try:
        multiscale = attrs["multiscales"][0]
        dataset = multiscale["datasets"][0]
        scale = next(
            transform["scale"] for transform in dataset["coordinateTransformations"]
            if isinstance(transform, dict) and transform.get("type") == "scale")
        axes = multiscale.get("axes", [])
        if not isinstance(axes, list):
            return None
        index = _axis_index(axes, "x")
        if index is None or index >= len(scale):
            index = len(scale) - 1
        value = float(scale[index])
    except (KeyError, IndexError, StopIteration, TypeError, ValueError):
        return None
    axis = axes[index] if index < len(axes) and isinstance(axes[index], dict) else {}
    unit = axis.get("unit")
    return DeclaredScale(value, str(unit) if unit else None)


def _micrometers(declared: DeclaredScale) -> float | None:
    """The declared pixel size in micrometres, or None for a unit we cannot read."""
    factor = MICROMETERS_PER_UNIT.get((declared.unit or "").strip().lower())
    return None if factor is None else declared.value * factor


def _scale_findings(path: str, name: SurfaceName, declared: DeclaredScale) -> list[Finding]:
    if declared.unit is None:
        if math.isclose(declared.value, RELATIVE_SCALE, rel_tol=0.0, abs_tol=1e-9):
            return []
        return [Finding(
            "scale", path,
            f"declared {declared.value:g} with no axis unit; "
            f"a unitless pyramid must be relative ({RELATIVE_SCALE:g})")]
    expected = name.pixel_um * 2 ** name.level
    value_um = _micrometers(declared)
    if value_um is None:
        return [Finding(
            "scale", path,
            f"declared {declared.value:g} with unit {declared.unit!r}, "
            "which cannot be compared with the folder name")]
    if math.isclose(value_um, expected, rel_tol=SCALE_TOLERANCE):
        return []
    return [Finding(
        "scale", path,
        f"declared {value_um:g} um, folder name implies "
        f"{expected:g} um ({name.pixel_um:g} um x 2^{name.level})")]


def _level_findings(
    path: str, name: SurfaceName, attrs: dict[str, Any],
) -> list[Finding] | None:
    """`source_group` against the `-L<k>` suffix, or None when there is no level to compare.

    It reads nothing from `multiscales`: a missing or unreadable scale must not hide
    a level that the volume does state.
    """
    source_group = attrs.get("source_group")
    if not isinstance(source_group, int) or isinstance(source_group, bool):
        return None
    if source_group == name.level:
        return []
    return [Finding(
        "level", path,
        f"source_group is {source_group} but the folder name says -L{name.level}")]


def check_surface_volumes(
    document: dict[str, Any], store: Store, *, checks: Sequence[str] = CHECKS, workers: int = 8,
    bucket: str = DEFAULT_BUCKET,
) -> tuple[list[Finding], dict[str, Coverage]]:
    paths = surface_volume_paths(document, bucket)

    def inspect(path: str) -> dict[str, list[Finding]]:
        name = parse_surface_name(path)
        if name is None:
            return {}
        try:
            attrs = json.loads(store.read(path + ".zattrs"))
        except TransientBucketError:
            raise
        except (BucketError, ValueError):
            return {}
        if not isinstance(attrs, dict):
            return {}
        compared: dict[str, list[Finding]] = {}
        if "scale" in checks:
            declared = declared_scale(attrs)
            if declared is not None:
                compared["scale"] = _scale_findings(path, name, declared)
        if "level" in checks:
            level = _level_findings(path, name, attrs)
            if level is not None:
                compared["level"] = level
        return compared

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(inspect, paths))
    findings = [finding for result in results for found in result.values() for finding in found]
    coverage: dict[str, Coverage] = {}
    for check in ("scale", "level"):
        if check in checks:
            skipped = tuple(
                path for path, result in zip(paths, results, strict=True) if check not in result)
            coverage[check] = Coverage(len(paths), len(paths) - len(skipped), skipped)
    return findings, coverage


def audit(
    document: dict[str, Any], store: Store, *, checks: Sequence[str] = CHECKS, workers: int = 8,
    bucket: str = DEFAULT_BUCKET,
) -> Report:
    findings: list[Finding] = []
    surface: dict[str, Coverage] = {}
    if "orphan" in checks:
        findings += check_orphans(document, store, bucket=bucket)
    if "scale" in checks or "level" in checks:
        surface_findings, surface = check_surface_volumes(
            document, store, checks=checks, workers=workers, bucket=bucket)
        findings += surface_findings
    findings.sort(key=lambda finding: (finding.check, finding.subject))
    return Report(findings, surface, len(document["samples"]))


def main(argv: Sequence[str] | None = None, *, store: Store | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare the public open-data bucket with its metadata.json.")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET, help="bucket base URL")
    parser.add_argument(
        "--catalog", default=None,
        help=f"bucket key or local metadata.json path (default: {DEFAULT_CATALOG} in the bucket)")
    parser.add_argument(
        "--check", action="append", choices=CHECKS,
        help="run only this check (repeatable; default: all)")
    parser.add_argument("--workers", type=int, default=8, help="parallel .zattrs requests")
    parser.add_argument("--json", action="store_true", help="emit findings as JSON")
    args = parser.parse_args(argv)

    source = args.catalog or DEFAULT_CATALOG
    store = store or HttpStore(args.bucket)
    try:
        document = load_catalog(store, source, local=args.catalog is not None)
    except (BucketError, OSError, EOFError, ValueError, zlib.error) as error:
        print(f"cannot read the catalogue: {error}", file=sys.stderr)
        return 2
    if args.catalog is not None and os.path.isfile(args.catalog):
        print(f"catalogue: local file {args.catalog}", file=sys.stderr)

    checks = tuple(args.check or CHECKS)
    try:
        report = audit(document, store, checks=checks, workers=args.workers, bucket=args.bucket)
    except BucketError as error:
        print(f"bucket request failed: {error}", file=sys.stderr)
        return 2
    except Exception as error:  # anything unexpected must not look like a finding
        print(f"audit failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    else:
        for finding in report.findings:
            print(f"{finding.check:6} {finding.subject}")
            print(f"       {finding.detail}")
        print(f"\n{len(report.findings)} finding(s)")

    for check, coverage in report.surface.items():
        print(
            f"{check}: {coverage.checked}/{coverage.total} surface volumes checked, "
            f"{coverage.skipped} skipped; {report.samples} samples",
            file=sys.stderr)
    empty = [check for check, coverage in report.surface.items() if not coverage.checked]
    if empty:
        print(
            f"no surface volume could be compared for {', '.join(empty)}; the audit is empty",
            file=sys.stderr)
        return 2
    return 1 if report.findings else 0


if __name__ == "__main__":
    sys.exit(main())
