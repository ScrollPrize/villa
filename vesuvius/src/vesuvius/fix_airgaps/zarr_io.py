"""Thread-safe Zarr v2 reader supporting local paths, https://, and generic s3:// URLs (MIT License)."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np


def _s3_to_https(url: str) -> str:
    """Convert s3://<bucket>/<prefix> to HTTPS S3 URL (preserving us-east-1 for vesuvius-challenge-open-data)."""
    parsed = urlparse(url)
    bucket = parsed.netloc
    prefix = parsed.path.lstrip("/")
    if not bucket:
        raise ValueError(f"Malformed s3:// URL: {url}")
    if bucket == "vesuvius-challenge-open-data":
        host = f"{bucket}.s3.us-east-1.amazonaws.com"
    else:
        host = f"{bucket}.s3.amazonaws.com"
    return f"https://{host}/{prefix}" if prefix else f"https://{host}"


class FastScrollZarr:
    """Minimal thread-safe Zarr v2 chunk reader with optional local disk and bounded LRU RAM caching."""

    def __init__(
        self,
        zarr_location: str,
        level: str = "0",
        cache_root: Path | None = None,
        max_workers: int = 24,
        ram_cache_limit: int = 512,
    ) -> None:
        self.max_workers = max(1, int(max_workers))
        self.ram_cache_limit = max(0, int(ram_cache_limit))
        is_url = zarr_location.startswith(("http://", "https://", "s3://"))

        if not is_url:
            local_p = Path(zarr_location)
            if not local_p.exists():
                raise FileNotFoundError(f"Local Zarr directory not found: {local_p}")
            self.is_local = True
            self.local_arr_dir = local_p / level
            zarray_p = self.local_arr_dir / ".zarray"
            if not zarray_p.is_file():
                raise FileNotFoundError(f"Zarr array metadata not found: {zarray_p}")
            spec = json.loads(zarray_p.read_text(encoding="utf-8"))
            self.cache_dir = None
            self.arr_url = ""
        else:
            self.is_local = False
            base_url = _s3_to_https(zarr_location) if zarr_location.startswith("s3://") else zarr_location
            if "?" in base_url:
                url_path, url_query = base_url.split("?", 1)
                self._url_query = f"?{url_query}"
                base_url = url_path
            else:
                self._url_query = ""
            base_url = base_url.rstrip("/")
            self.arr_url = f"{base_url}/{level}"
            c_root = (
                Path(cache_root)
                if cache_root is not None
                else Path(os.environ.get("VESUVIUS_ZARR_CACHE", str(Path.home() / ".cache" / "vesuvius_zarr")))
            )
            tag = (
                base_url.replace("https://", "")
                .replace("http://", "")
                .replace("/", "_")
                .replace(":", "_")
                .replace("?", "_")
                .replace("&", "_")
                .replace("=", "_")
            )
            if len(tag) > 120:
                tag = f"{tag[:80]}_{hashlib.sha1(base_url.encode('utf-8')).hexdigest()[:16]}"
            self.cache_dir = c_root / (tag if level == "0" else f"{tag}_L{level}")
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            meta_p = self.cache_dir / f".zarray_L{level}"
            spec = None
            if meta_p.exists():
                try:
                    spec = json.loads(meta_p.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    spec = None
            if spec is None:
                with urllib.request.urlopen(f"{self.arr_url}/.zarray{self._url_query}", timeout=30) as r:
                    raw_meta = r.read()
                spec = json.loads(raw_meta.decode("utf-8"))
                tmp_m = meta_p.with_name(f"{meta_p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                try:
                    tmp_m.write_bytes(raw_meta)
                    tmp_m.replace(meta_p)
                except OSError:
                    try:
                        tmp_m.unlink(missing_ok=True)
                    except OSError:
                        pass
            self.local_arr_dir = None

        self.shape = tuple(int(v) for v in spec["shape"])
        self.chunks = tuple(int(v) for v in spec["chunks"])
        if len(self.shape) != 3 or len(self.chunks) != 3:
            raise ValueError(f"Expected 3D Zarr array, got shape={self.shape}, chunks={self.chunks}")
        self.dtype = np.dtype(spec["dtype"])
        self.order = str(spec.get("order", "C"))
        if spec.get("filters"):
            raise NotImplementedError(f"Zarr v2 filters are not supported by FastScrollZarr: {spec['filters']}")
        self.sep = spec.get("dimension_separator", ".")
        self.fill = spec.get("fill_value", 0) or 0
        if spec.get("compressor"):
            from numcodecs import get_codec

            self.codec = get_codec(spec["compressor"])
        else:
            self.codec = None
        self.nbytes = int(np.prod(self.chunks)) * self.dtype.itemsize
        self._ram: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()
        self._ram_lock = threading.Lock()

    def _decode_chunk(self, data: bytes) -> np.ndarray:
        dec = self.codec.decode(data) if self.codec else data
        return np.frombuffer(dec, dtype=self.dtype).reshape(self.chunks, order=self.order)

    def _ram_get(self, key: tuple[int, int, int]) -> np.ndarray | None:
        if self.ram_cache_limit <= 0:
            return None
        with self._ram_lock:
            arr = self._ram.get(key)
            if arr is not None:
                self._ram.move_to_end(key)
            return arr

    def _ram_put(self, key: tuple[int, int, int], arr: np.ndarray) -> None:
        if self.ram_cache_limit <= 0:
            return
        with self._ram_lock:
            self._ram[key] = arr
            self._ram.move_to_end(key)
            while len(self._ram) > self.ram_cache_limit:
                self._ram.popitem(last=False)

    def _get_chunk(self, cz: int, cy: int, cx: int) -> np.ndarray:
        ckey = (cz, cy, cx)
        cached = self._ram_get(ckey)
        if cached is not None:
            return cached

        key = self.sep.join((str(cz), str(cy), str(cx)))
        if self.is_local:
            assert self.local_arr_dir is not None
            fp = self.local_arr_dir / key
            if not fp.exists():
                arr = np.full(self.chunks, self.fill, dtype=self.dtype)
            else:
                arr = self._decode_chunk(fp.read_bytes())
            self._ram_put(ckey, arr)
            return arr

        assert self.cache_dir is not None
        cp = self.cache_dir / f"{cz}_{cy}_{cx}.raw"
        if cp.exists():
            sz = cp.stat().st_size
            if sz == self.nbytes:
                arr = np.fromfile(cp, dtype=self.dtype).reshape(self.chunks)
                self._ram_put(ckey, arr)
                return arr
            if sz == 0:
                arr = np.full(self.chunks, self.fill, dtype=self.dtype)
                self._ram_put(ckey, arr)
                return arr

        data: bytes | None = None
        last_err: Exception | None = None
        for att in range(5):
            try:
                with urllib.request.urlopen(f"{self.arr_url}/{key}{self._url_query}", timeout=30) as r:
                    data = r.read()
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    # Standard Zarr sparse missing chunk -> atomic 0-byte sentinel
                    tmp404 = cp.with_name(f"{cp.name}.{os.getpid()}.{threading.get_ident()}.404.tmp")
                    try:
                        tmp404.write_bytes(b"")
                        tmp404.replace(cp)
                    except OSError:
                        try:
                            tmp404.unlink(missing_ok=True)
                        except OSError:
                            pass
                    arr = np.full(self.chunks, self.fill, dtype=self.dtype)
                    self._ram_put(ckey, arr)
                    return arr
                last_err = e
                if e.code == 403 or 400 <= e.code < 500:
                    raise RuntimeError(
                        f"HTTP {e.code} fetching Zarr chunk {self.arr_url}/{key} (not cached)."
                    ) from e
                time.sleep(0.5 * (att + 1))
            except Exception as e:
                last_err = e
                time.sleep(0.5 * (att + 1))

        if data is None:
            raise RuntimeError(
                f"Failed to fetch Zarr chunk {self.arr_url}/{key} after 5 attempts: {last_err}"
            )

        arr = self._decode_chunk(data)
        tmp = cp.with_name(f"{cp.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(arr.tobytes())
            tmp.replace(cp)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        self._ram_put(ckey, arr)
        return arr

    def read(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        out = np.full((z1 - z0, y1 - y0, x1 - x0), self.fill, dtype=self.dtype)
        cz0 = max(0, z0 // self.chunks[0])
        cy0 = max(0, y0 // self.chunks[1])
        cx0 = max(0, x0 // self.chunks[2])
        cz1 = min((self.shape[0] - 1) // self.chunks[0], (z1 - 1) // self.chunks[0])
        cy1 = min((self.shape[1] - 1) // self.chunks[1], (y1 - 1) // self.chunks[1])
        cx1 = min((self.shape[2] - 1) // self.chunks[2], (x1 - 1) // self.chunks[2])
        coords = [
            (cz, cy, cx)
            for cz in range(cz0, cz1 + 1)
            for cy in range(cy0, cy1 + 1)
            for cx in range(cx0, cx1 + 1)
        ]
        if not coords:
            return out
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(coords))) as ex:
            blocks = list(ex.map(lambda c: (c, self._get_chunk(*c)), coords))
        for (cz, cy, cx), blk in blocks:
            bz0, by0, bx0 = cz * self.chunks[0], cy * self.chunks[1], cx * self.chunks[2]
            bz1, by1, bx1 = bz0 + self.chunks[0], by0 + self.chunks[1], bx0 + self.chunks[2]
            iz0, iz1 = max(z0, bz0), min(z1, bz1, self.shape[0])
            iy0, iy1 = max(y0, by0), min(y1, by1, self.shape[1])
            ix0, ix1 = max(x0, bx0), min(x1, bx1, self.shape[2])
            if iz0 < iz1 and iy0 < iy1 and ix0 < ix1:
                out[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = blk[
                    iz0 - bz0 : iz1 - bz0, iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0
                ]
        return out
