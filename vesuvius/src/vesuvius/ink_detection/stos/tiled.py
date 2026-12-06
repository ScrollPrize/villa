"""Bounded-memory bbox inference for stos: stream z-slabs straight into an OME-Zarr.

``infer_bbox`` keeps float32 sum and weight arrays for the whole box, so a large
box (a z-third of a scroll) needs more host RAM than most machines have. This
module visits exactly the same Gaussian-blended windows in the same order, but
only keeps the z-slabs that a window can still reach. A slab is finished as soon
as every later window starts below it; it is converted to uint8 and written to
level 0 of the output, then dropped. If one slab of the whole y/x extent does
not fit in ``max_ram_gb``, the y/x extent is split into tiles processed one
after another (windows touching two tiles are evaluated for both).

The output is an OME-Zarr in the box frame whose levels copy the scale of the CT
pyramid level they lie on, with the CT translation shifted by the box origin, so
viewers place it exactly over that CT level.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from vesuvius.ink_detection.stos.infer import (
    _read_aligned_windows,
    dense_window_logits,
    gaussian_window_3d,
    shifted_field_logits,
    tile_starts,
)
from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity
from vesuvius.ink_detection.volume_io import read_bboxes_with_padding

ZARR_CHUNK = 128


def read_ct_multiscales(volume: str, *, auth_json_path=None) -> dict | None:
    """First ``multiscales`` entry of the CT OME-Zarr (opened with the same credentials as the voxel reads), or None."""

    try:
        from vesuvius.ink_detection.volume_io import open_volume_root

        root = open_volume_root(volume, auth_json_path)
        ms = dict(root.attrs).get("multiscales")
        return ms[0] if ms else None
    except Exception:
        return None


def output_grid(model, bbox_6, *, step: int, output_stride: int):
    """Output frame, window span/step and window origins exactly as ``infer_bbox``."""

    z0, y0, x0, z1, y1, x1 = bbox_6
    side = model.config.view_side
    field_stride = model.config.field_stride
    if output_stride not in (1, field_stride):
        raise ValueError(f"output_stride {output_stride}: expected 1 or model field_stride ({field_stride})")
    if z1 <= z0 or y1 <= y0 or x1 <= x0:
        raise ValueError(f"bbox {bbox_6} must be positive along all axes")
    if output_stride == 1:
        reach_side = side - field_stride + 1
        if step < 1 or step > reach_side:
            raise ValueError(f"step {step}: expected integer in [1, {reach_side}]")
        c0 = (z0, y0, x0)
        c1 = (z1, y1, x1)
        out_span, out_step = reach_side, step
    else:
        out_span = side // output_stride - 1
        max_step = out_span * output_stride
        if step < output_stride or step > max_step or step % output_stride != 0:
            raise ValueError(
                f"step {step}: expected multiple of output_stride ({output_stride}) in [{output_stride}, {max_step}]"
            )
        c0 = (z0 // output_stride, y0 // output_stride, x0 // output_stride)
        c1 = (-(-z1 // output_stride), -(-y1 // output_stride), -(-x1 // output_stride))
        out_step = step // output_stride
    starts = [tile_starts(a, b, out_span, out_step) for a, b in zip(c0, c1)]
    return c0, c1, out_span, WindowGrid(starts, out_span)


class WindowGrid:
    """The window origins of ``infer_bbox`` (z-major, then y, then x) without materialising them.

    Origin ``i`` is ``(sz[i // (ny * nx)], sy[(i // nx) % ny], sx[i % nx])``; batch ``k`` holds origins
    ``k * B .. (k + 1) * B - 1``, exactly the batches ``infer_bbox`` forms. Only the per-axis start lists are kept, so
    planning a whole scroll needs a few MB instead of one Python tuple per window.
    """

    def __init__(self, starts, out_span: int):
        self.sz, self.sy, self.sx = (np.asarray(v, dtype=np.int64) for v in starts)
        self.out_span = int(out_span)
        self.nz, self.ny, self.nx = len(self.sz), len(self.sy), len(self.sx)

    def __len__(self) -> int:
        return self.nz * self.ny * self.nx

    def extent(self) -> tuple[list[int], list[int]]:
        """Lowest origin and highest origin + span per axis (output voxels)."""
        return [int(a[0]) for a in (self.sz, self.sy, self.sx)], [int(a[-1]) + self.out_span for a in (self.sz, self.sy, self.sx)]

    def origin(self, i: int) -> tuple[int, int, int]:
        iz, r = divmod(int(i), self.ny * self.nx)
        iy, ix = divmod(r, self.nx)
        return int(self.sz[iz]), int(self.sy[iy]), int(self.sx[ix])

    def batch(self, k: int, batch_size: int) -> list[tuple[int, int, int]]:
        return [self.origin(i) for i in range(k * batch_size, min(len(self), (k + 1) * batch_size))]

    def _hits(self, starts, lo, hi):
        """Index range [a, b) of the starts whose window [s, s + span) overlaps [lo, hi)."""
        a = int(np.searchsorted(starts, lo - self.out_span, side="right"))
        b = int(np.searchsorted(starts, hi, side="left"))
        return a, max(a, b)

    def own_extent(self, ty0, ty1, tx0, tx1):
        """y/x origin range of the windows overlapping a tile (None when there are none)."""
        ay, by = self._hits(self.sy, ty0, ty1); ax, bx = self._hits(self.sx, tx0, tx1)
        if by <= ay or bx <= ax:
            return None
        return int(self.sy[ay]), int(self.sy[by - 1]), int(self.sx[ax]), int(self.sx[bx - 1])

    def batch_ranges(self, batch_size: int, ty0, ty1, tx0, tx1, zs0, zs1, z_from=None):
        """Inclusive ranges of batch ids, increasing, of the batches holding a window that overlaps the tile and [zs0, zs1).

        ``z_from``: only windows reaching beyond it (resume: windows that end below every open slab are done).
        """
        ay, by = self._hits(self.sy, ty0, ty1); ax, bx = self._hits(self.sx, tx0, tx1)
        az, bz = self._hits(self.sz, zs0, zs1)
        if z_from is not None:
            az = max(az, int(np.searchsorted(self.sz, z_from - self.out_span, side="right")))
        if by <= ay or bx <= ax or bz <= az:
            return
        B, last = int(batch_size), -1
        iy = np.arange(ay, by, dtype=np.int64)
        for iz in range(az, bz):
            base = iz * self.ny * self.nx + iy * self.nx
            lo, hi = (base + ax) // B, (base + bx - 1) // B
            for a, b in zip(lo.tolist(), hi.tolist()):
                a = max(a, last + 1)
                if a <= b:
                    yield a, b
                    last = b

    def count_batches(self, batch_size: int, *args, **kw) -> int:
        return sum(b - a + 1 for a, b in self.batch_ranges(batch_size, *args, **kw))

    def own_windows(self, ty0, ty1, tx0, tx1, zs0, zs1):
        """The windows overlapping the tile and [zs0, zs1), in infer_bbox order (``batching='pad'``)."""
        ay, by = self._hits(self.sy, ty0, ty1); ax, bx = self._hits(self.sx, tx0, tx1); az, bz = self._hits(self.sz, zs0, zs1)
        for iz in range(az, bz):
            for iy in range(ay, by):
                for ix in range(ax, bx):
                    yield int(self.sz[iz]), int(self.sy[iy]), int(self.sx[ix])


def plan_ram_bytes(out_span: int, ty: int, tx: int, *, slab: int, input_stride: int, side: int, chunk_z: int, rows_ahead: int,
                   buffered: bool, base_gb: float = 1.5) -> float:
    """Host memory of one tile: open float32 sum/weight slabs, buffered input chunk rows, and a fixed base for the
    model, CUDA context and interpreter. Windows and batches are generated on the fly (``WindowGrid``), not held."""

    open_slabs = math.ceil(out_span / slab) + 1
    n_rows = (math.ceil(side / chunk_z) + 1 + max(1, rows_ahead) + 1) if buffered else 0
    halo = side + 2 * MASK_TILE
    sums = open_slabs * slab * ty * tx * 8
    rows = n_rows * chunk_z * (ty * input_stride + halo) * (tx * input_stride + halo)
    return sums + rows + base_gb * 2**30


def plan_tiles(c0, c1, out_span: int, *, max_ram_gb: float, slab: int = ZARR_CHUNK, input_stride: int = 1, side: int = 0,
               chunk_z: int = ZARR_CHUNK, rows_ahead: int = 1, buffered: bool = True, base_gb: float = 1.5):
    """y/x tiles (multiples of the zarr chunk) whose host memory fits in ``max_ram_gb``.

    Counted per tile: the open float32 sum/weight slabs, the buffered input chunk rows (rows a window can still
    reach, the rows read ahead, and one row being assembled) and ``base_gb`` for the model, CUDA context and
    interpreter.
    """

    open_slabs = math.ceil(out_span / slab) + 1
    n_rows = (math.ceil(side / chunk_z) + 1 + max(1, rows_ahead) + 1) if buffered else 0

    def need(ty, tx):
        return plan_ram_bytes(out_span, ty, tx, slab=slab, input_stride=input_stride, side=side, chunk_z=chunk_z,
                              rows_ahead=rows_ahead, buffered=buffered, base_gb=base_gb)

    budget = max_ram_gb * 2**30
    ny, nx = c1[1] - c0[1], c1[2] - c0[2]
    ty, tx = ny, nx
    # Split y first and keep the full x width: windows run along x within a batch, so full-width tiles share
    # batches with another tile only at their y edges (few windows read on their own); x is split only if needed.
    while need(ty, tx) > budget and (ty > ZARR_CHUNK or tx > ZARR_CHUNK):
        if ty > ZARR_CHUNK:
            ty = max(ZARR_CHUNK, -(-ty // 2 // ZARR_CHUNK) * ZARR_CHUNK)
        else:
            tx = max(ZARR_CHUNK, -(-tx // 2 // ZARR_CHUNK) * ZARR_CHUNK)
    if need(ty, tx) > budget:
        raise MemoryError(
            f"--max-ram-gb {max_ram_gb:g} is too small: the smallest tile ({ty} x {tx} output voxels, {open_slabs} open slabs of {slab}, "
            f"{n_rows} input chunk rows) needs about {need(ty, tx) / 2**30:.2f} GB; raise --max-ram-gb"
        )
    return [(c0[1] + a, min(c1[1], c0[1] + a + ty), c0[2] + b, min(c1[2], c0[2] + b + tx))
            for a in range(0, ny, ty) for b in range(0, nx, tx)]


def ct_transforms(ct_multiscales: dict | None, level: int) -> tuple[list[float], list[float]]:
    """OME scale/translation of CT level ``level`` (physical units of the CT metadata); defaults 2**level / 0."""

    if ct_multiscales:
        for ds in ct_multiscales.get("datasets", []):
            if str(ds.get("path")) == str(level):
                sc = [float(2**level)] * 3
                tr = [0.0, 0.0, 0.0]
                for t in ds.get("coordinateTransformations", []):
                    if t.get("type") == "scale":
                        sc = [float(v) for v in t["scale"]]
                    elif t.get("type") == "translation":
                        tr = [float(v) for v in t["translation"]]
                return sc, tr
    return [float(2**level)] * 3, [0.0, 0.0, 0.0]


def ct_level_placement(ct_multiscales: dict | None, level: int) -> tuple[list[float], list[float]]:
    """Where CT level ``level`` voxels sit in CT level-0 voxels: ``level0 = a * index + b`` (ZYX), vc_reader's rule.

    An explicit OME translation places the level; without one the level is block-reduced from level 0 (every Open
    Data CT pyramid is a 2x mean), so its voxels are centred at ``b = (a - 1) / 2`` (vc_reader ``LevelPlacement``).
    """

    s0, t0 = ct_transforms(ct_multiscales, 0)
    listed = bool(ct_multiscales) and any(str(d.get("path")) == str(level) for d in ct_multiscales.get("datasets", []))
    if not listed:
        a = [float(2**level)] * 3
        return a, [(v - 1.0) / 2.0 for v in a]
    sc, tr = ct_transforms(ct_multiscales, level)
    has_tr = any(t.get("type") == "translation" for d in ct_multiscales["datasets"] if str(d.get("path")) == str(level)
                 for t in d.get("coordinateTransformations", []))
    a = [v / b for v, b in zip(sc, s0)]
    b = [(t - u) / w for t, u, w in zip(tr, t0, s0)] if has_tr else [(v - 1.0) / 2.0 for v in a]
    return a, b


def output_level_transforms(ct_multiscales: dict | None, *, input_level: int, output_stride: int, origin_c, level: int):
    """OME scale/translation of output pyramid level ``level`` (CT physical units), from where its voxels really are.

    Output level-0 voxel ``g`` (index in the output grid of the whole input level) is the stride cell starting at input
    voxel ``output_stride * g``; its centre is ``output_stride * g + (output_stride - 1) / 2`` input voxels
    (``gaussian_window_3d``). Level ``k`` voxel ``j`` is the 2**k block mean of output voxels ``origin_c + 2**k * j ...``,
    centred at ``output_stride * (origin_c + 2**k * j) + (output_stride * 2**k - 1) / 2`` input voxels. Input voxels go
    to CT level 0 through the input level's placement and to physical units through CT level 0's transforms.
    """

    s0, t0 = ct_transforms(ct_multiscales, 0)
    a, b = ct_level_placement(ct_multiscales, input_level)
    f = float(output_stride * 2**level)
    scale = [w * ai * f for w, ai in zip(s0, a)]
    trans = [u + w * (ai * (output_stride * float(o) + (f - 1.0) / 2.0) + bi) for u, w, ai, bi, o in zip(t0, s0, a, b, origin_c)]
    return scale, trans


def open_output(out_path: Path, shape, *, out_level: int, origin_c, overwrite: bool, ct_multiscales: dict | None = None, levels: int = 4,
                frame: str = "box", input_level: int = 0, output_stride: int | None = None, extra_attrs: dict | None = None):
    """OME-Zarr whose level k lies on CT level ``out_level + k``, with transforms that place every voxel where it was computed.

    The transforms come from ``output_level_transforms`` (voxel centres, including the half-cell offset of a strided
    output and of each block-mean pyramid level), in the CT's physical units and axes. ``frame="box"``: arrays of the box
    size, translation includes the box origin. ``frame="volume"``: arrays of the CT level's shape (``shape`` is then that
    shape), sparse (empty chunks are not written), no box origin. Tools that ignore OME translations (e.g.
    ``vc_render_tifxyz``) sample level-0 index ``x / stride`` instead of the voxel centres; see the README.
    """

    from vc_reader.reader import create_group, ome_multiscales

    if out_path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {out_path}")
    ms = ome_multiscales(name=out_path.stem, levels=levels - 1)
    stride = int(output_stride) if output_stride is not None else 2 ** (int(out_level) - int(input_level))
    g0 = [int(v) for v in origin_c] if frame == "box" else [0, 0, 0]
    for k, ds in enumerate(ms["datasets"]):
        sc, tr = output_level_transforms(ct_multiscales, input_level=input_level, output_stride=stride, origin_c=g0, level=k)
        ds["coordinateTransformations"] = [{"type": "scale", "scale": sc}, {"type": "translation", "translation": tr}]
    if ct_multiscales and ct_multiscales.get("axes"):
        ms["axes"] = [dict(ax) for ax in ct_multiscales["axes"]]  # same physical units as the CT (e.g. micrometer)
    ms["metadata"] = {"stos_output_level_of_ct": int(out_level), "frame": frame, "box_origin_at_output_level": [int(v) for v in origin_c],
                      "output_stride": stride, "input_level": int(input_level),
                      "voxel_centres": "level k voxel j at input voxel stride*(origin+2^k*j)+(stride*2^k-1)/2"}
    group = create_group(out_path, attrs={"multiscales": [ms], **(extra_attrs or {})}, overwrite=overwrite, auth=None)
    arrays, s = [], tuple(int(v) for v in shape)
    for level in range(levels):
        arr = group.create_array(
            str(level), shape=s, chunks=tuple(min(ZARR_CHUNK, v) for v in s), dtype=np.uint8,
            cname="zstd", level=3, shuffle=2, separator="/", fill_value=0, skip_empty=True,
        )
        arr.attrs["_ARRAY_DIMENSIONS"] = ["z", "y", "x"]
        arrays.append(arr)
        s = tuple((v + 1) // 2 for v in s)
    return arrays


STORE_ATTR = "stos_tiled"


def _store_attrs(out_path: Path) -> dict:
    meta = Path(out_path) / ".zattrs"
    return json.loads(meta.read_text()) if meta.exists() else {}


def check_store(out_path: Path, store_fp: dict, *, what: str) -> dict:
    """Refuse to write into an output created for another input, grid, model or shard count; returns its record."""

    if not Path(out_path).exists():
        raise FileNotFoundError(f"{what}: output {out_path} does not exist")
    have = _store_attrs(out_path).get(STORE_ATTR)
    if not have:
        raise ValueError(f"{what}: {out_path} has no '{STORE_ATTR}' record (not created by this version, or its creation was "
                         "interrupted); write to a new path")
    diff = sorted(k for k in set(have) | set(store_fp) if have.get(k) != store_fp.get(k))
    if diff:
        raise ValueError(f"{what}: {out_path} was created for other settings ({', '.join(diff)}); use the same input, box and "
                         "options, or a new path")
    return have


def _shard_marker(out_path: Path, si: int, sn: int) -> Path:
    return Path(out_path) / f"stos_tiled_shard{si}of{sn}.done"


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def create_output_atomically(out_path: Path, *, overwrite: bool, journal_name: str, journal_fp: dict, log, **open_kw) -> None:
    """Create group, arrays and the creating shard's journal in a sibling directory, then rename it into place.

    Another process sees either no output or a complete one. A start interrupted while creating leaves only the
    sibling ``.<name>.creating.<pid>`` directory (reported, never used). If another shard created the output first,
    this one's copy is removed again and the existing output is checked instead (by the caller).
    """

    import shutil

    out_path = Path(out_path)
    for stale in out_path.parent.glob(f".{out_path.name}.creating.*"):
        log(f"stos tiled: note: {stale} is left from a start interrupted while creating the output; it is not used")
    tmp = out_path.parent / f".{out_path.name}.creating.{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)  # our own pid: a previous attempt of this very process
    open_output(tmp, overwrite=False, **open_kw)
    with open(tmp / journal_name, "w") as fh:
        fh.write(json.dumps({"fingerprint": journal_fp}) + "\n"); fh.flush(); os.fsync(fh.fileno())
    if out_path.exists() and overwrite:
        shutil.rmtree(out_path)  # replaced only now, after the new output is complete
    try:
        os.rename(tmp, out_path)
    except OSError:
        if not out_path.exists():
            raise
        shutil.rmtree(tmp)  # another shard was faster; the caller checks its output


class StoredChunks:
    """Which chunks of the input level the store holds, listed per (z, y) chunk row of the box (exact ``--skip-empty``).

    Open Data CT stores no chunk that is entirely empty, so a chunk missing from the listing reads as the fill value
    anyway: skipping it changes nothing but saves one request. A narrow box lists each (z, y) chunk row as one prefix (``z<sep>y<sep>``, no StartAfter: unpadded chunk numbers do not sort
    numerically) in parallel through vc_reader's ``ObjectStore.list_page`` with paging; when the cost model
    (``whole_row_is_cheaper``) says so, the whole z row is listed instead (``ObjectStore.keys``). The next z row is listed in the background while the current one is read.
    When the store cannot be listed (plain HTTP, no list permission, a failure mid-run) every chunk is read.
    """

    def __init__(self, store, sep: str, *, n_y: int, n_x: int | None = None, log=print, label: str = "", workers: int = 16,
                 page_keys: int = 1000):
        import threading

        self.store, self.sep, self.log, self.label = store, sep, log, label
        self.y_range = (0, int(n_y))
        self.n_y = int(n_y)
        self.chunks_per_plane = int(n_y) * int(n_x if n_x is not None else n_y)
        self.page_keys = int(page_keys)
        self.rows: dict[int, object] = {}
        self.lock = threading.Lock()
        self.listing = True
        self.prefix_pool = ThreadPoolExecutor(max_workers=int(workers))
        self.row_pool = ThreadPoolExecutor(max_workers=2)
        self.stats = {"listing_requests": 0, "listing_pages": 0, "listing_s": 0.0, "listing_wait_s": 0.0}
        self.zc_last = None

    @classmethod
    def open(cls, array_url: str, *, log=print, **kw):
        """Listing of a local or ``s3://`` zarr v2 array; None (read every chunk) when it cannot be listed."""
        url = str(array_url).rstrip("/")
        try:
            if "://" in url and not url.startswith("s3://"):
                raise ValueError("only local and s3:// stores can be listed")
            from vc_reader.reader import ObjectStore

            store = ObjectStore(url, auth=None if "vesuvius-challenge-open-data" in url else "aws")
            meta = store.read(".zarray")
            if meta is None:
                raise ValueError("no .zarray (not a zarr v2 array)")
            meta = json.loads(meta)
            sep = meta.get("dimension_separator", ".")
            if sep not in (".", "/"):
                raise ValueError(f"dimension_separator {sep!r}")
            stored = cls(store, sep, n_y=-(-int(meta["shape"][1]) // int(meta["chunks"][1])),
                         n_x=-(-int(meta["shape"][2]) // int(meta["chunks"][2])), log=log, label=url, **kw)
            stored._list_prefix(f"0{sep}0{sep}")  # fails here, not mid-run, when listing is not permitted
        except Exception as e:  # noqa: BLE001 - any listing problem falls back to plain reads
            log(f"stos tiled: --skip-empty: cannot list {url} ({e}); reading every chunk (an absent chunk costs one request)")
            return None
        log(f"stos tiled: --skip-empty: chunks absent from the listing of {url} are not requested")
        return stored

    def limit(self, yc0: int, yc1: int, zc_last: int | None = None) -> None:
        """List only the y chunk rows the run reads (the box and its window margin), and no z row after ``zc_last``."""
        self.y_range = (max(0, int(yc0)), max(int(yc0) + 1, min(int(yc1), self.y_range[1])))
        self.zc_last = zc_last

    def _list_prefix(self, prefix: str) -> list[str]:
        keys, token = [], ""
        while True:
            t = time.time()
            page = self.store.list_page(prefix, token, self.page_keys)
            with self.lock:
                self.stats["listing_requests"] += 1; self.stats["listing_pages"] += 1
                self.stats["listing_s"] += time.time() - t
            keys += [o["key"] for o in page.get("objects", [])]
            token = page.get("next_continuation_token") or ""
            if not token:
                return keys

    # Listing cost model (defaults measured on S3 from a home connection, PHercParis4 2.4 um, 06.12.2026):
    # one (z, y) prefix costs about PREFIX_S seconds of wall time when PARALLEL of them run at once (16 in flight,
    # ~1.7 s each -> ~0.11 s effective), one page of a whole z-row listing about PAGE_S seconds (19 pages, 3.9 s).
    PREFIX_S, PAGE_S, PAGE_KEYS = 0.11, 0.2, 1000

    def whole_row_is_cheaper(self, n_y_rows: int, chunks_per_plane: int) -> bool:
        """Per-(z, y) prefixes cost n_y_rows * PREFIX_S; one paged z-row listing costs pages * PAGE_S, where the
        pages hold every stored chunk of the plane. Before the first row is listed only the plane's chunk count bounds
        that; afterwards ``chunks_per_plane`` is the stored count seen (scaled from the listed y rows)."""
        return math.ceil(chunks_per_plane / self.PAGE_KEYS) * self.PAGE_S < n_y_rows * self.PREFIX_S

    def _list_whole_row(self, zc: int) -> list[str]:
        t = time.time()
        keys = self.store.keys(f"{int(zc)}{self.sep}")  # recursive listing, paged inside vc_reader
        with self.lock:
            n = max(1, -(-len(keys) // 1000))
            self.stats["listing_requests"] += n; self.stats["listing_pages"] += n
            self.stats["listing_s"] += time.time() - t
        return keys

    def _list_row(self, zc: int) -> set:
        n_rows = self.y_range[1] - self.y_range[0]
        whole = self.whole_row_is_cheaper(n_rows, self.chunks_per_plane)
        if whole:
            lists = [self._list_whole_row(zc)]
        else:
            lists = [f.result() for f in [self.prefix_pool.submit(self._list_prefix, f"{int(zc)}{self.sep}{yc}{self.sep}")
                                          for yc in range(*self.y_range)]]
        got, plane = set(), 0
        for keys in lists:
            for key in keys:
                parts = key.split(self.sep)[-3:]
                if len(parts) == 3 and all(p.isdigit() for p in parts) and int(parts[0]) == int(zc):
                    plane += 1
                    if self.y_range[0] <= int(parts[1]) < self.y_range[1]:
                        got.add((int(parts[1]), int(parts[2])))
        with self.lock:  # stored chunks per plane for the next decision: exact from a whole row, scaled from prefixes
            self.chunks_per_plane = max(1, plane if whole else round(plane / max(1, n_rows) * self.n_y))
        return got

    def _submit(self, zc: int):
        with self.lock:
            if zc not in self.rows:
                self.rows[zc] = self.row_pool.submit(self._list_row, zc)
            return self.rows[zc]

    def row(self, zc: int):
        """The (y, x) chunk indices stored in z chunk row ``zc``; None when listing is not available (read everything)."""
        if not self.listing:
            return None
        fut = self._submit(zc)
        if self.zc_last is None or zc + 1 <= self.zc_last:
            self._submit(zc + 1)  # next z row in the background while this one is read
        t = time.time()
        try:
            got = fut.result()
        except Exception as e:  # noqa: BLE001
            with self.lock:
                first, self.listing = self.listing, False
            if first:
                self.log(f"stos tiled: --skip-empty: listing row {zc} failed ({e}); reading every chunk from now on")
            return None
        finally:
            with self.lock:
                self.stats["listing_wait_s"] += time.time() - t
                for old in [k for k in self.rows if k < zc - 2]:  # rows are visited in increasing z
                    del self.rows[old]
        return got

    def close(self) -> None:
        self.prefix_pool.shutdown(wait=False, cancel_futures=True)
        self.row_pool.shutdown(wait=False, cancel_futures=True)


class InputBuffer:
    """Input voxels of one y/x tile, read once per z chunk row and kept while windows still need them.

    Windows overlap by half their side, so reading every window from the volume touches most chunks several
    times. This buffer reads the tile's y/x extent (mask-tile aligned, zero outside the volume, exactly as
    ``_read_aligned_windows`` pads) one z chunk row at a time, prefetches the next row on a thread while the model
    runs, and drops rows no later window needs. With ``stored`` (``--skip-empty``), chunks the store does not hold
    are not requested and read as the fill value, exactly what reading them returns.
    """

    def __init__(self, volume, y0: int, y1: int, x0: int, x1: int, *, chunk_z: int, prefetch: bool = True,
                 stored: StoredChunks | None = None, stats: dict | None = None, retries: int = 1, log=print,
                 read_workers: int = 1, prefetch_rows: int = 1):
        self.volume, self.y0, self.y1, self.x0, self.x1 = volume, y0, y1, x0, x1
        self.retries, self.log = max(1, int(retries)), log
        self.read_pool = ThreadPoolExecutor(max_workers=int(read_workers)) if int(read_workers) > 1 else None
        self.nw, self.ahead = int(read_workers), max(1, int(prefetch_rows))
        self.cz = int(chunk_z)
        ch = getattr(volume, "chunks", None) or (self.cz, 128, 128)
        self.cy, self.cx = int(ch[1]), int(ch[2])
        self.stored = stored
        self.fill = getattr(volume, "fill_value", 0) or 0
        self.rows: dict[int, np.ndarray] = {}
        self.pool = ThreadPoolExecutor(max_workers=1) if prefetch else None
        self.pending: dict[int, object] = {}
        self.stats = stats if stats is not None else {}
        for k in ("chunk_rows_read", "chunks_read", "chunks_skipped_absent", "input_bytes_read"):
            self.stats.setdefault(k, 0)


    def _read_row(self, k: int) -> np.ndarray:
        z0, z1 = k * self.cz, (k + 1) * self.cz
        held = self.stored.row(k) if self.stored is not None else None
        if held is None:
            out = self._read([(z0, self.y0, self.x0, z1, self.y1, self.x1)])[0][0]
            n = (-(-(self.y1 - self.y0) // self.cy)) * (-(-(self.x1 - self.x0) // self.cx))
            self.stats["chunks_read"] += n
        else:
            out = np.zeros((self.cz, self.y1 - self.y0, self.x1 - self.x0), dtype=np.dtype(self.volume.dtype))  # padding: 0
            boxes, dst = [], []
            for ya in range((self.y0 // self.cy) * self.cy, self.y1, self.cy):
                for xa in range((self.x0 // self.cx) * self.cx, self.x1, self.cx):
                    by0, by1, bx0, bx1 = max(ya, self.y0), min(ya + self.cy, self.y1), max(xa, self.x0), min(xa + self.cx, self.x1)
                    if by1 <= by0 or bx1 <= bx0:
                        continue
                    if (ya // self.cy, xa // self.cx) not in held:  # absent or outside the volume: what a read returns
                        self.stats["chunks_skipped_absent"] += 1
                        inside = [(max(by0, 0), min(by1, int(self.volume.shape[1]))), (max(bx0, 0), min(bx1, int(self.volume.shape[2])))]
                        if self.fill and all(b > a for a, b in inside) and 0 <= z0 < int(self.volume.shape[0]):
                            zz = min(z1, int(self.volume.shape[0])) - z0
                            out[:zz, inside[0][0] - self.y0:inside[0][1] - self.y0, inside[1][0] - self.x0:inside[1][1] - self.x0] = self.fill
                        continue
                    boxes.append((z0, by0, bx0, z1, by1, bx1)); dst.append((by0 - self.y0, by1 - self.y0, bx0 - self.x0, bx1 - self.x0))
            for (arr, _), (a, b, c, d) in zip(self._read(boxes) if boxes else [], dst):
                out[:, a:b, c:d] = arr
            self.stats["chunks_read"] += len(boxes)
        self.stats["chunk_rows_read"] += 1
        self.stats["input_bytes_read"] += int(out.nbytes)
        return out

    def _read(self, boxes):
        one = lambda bx: _with_retry(lambda: read_bboxes_with_padding(self.volume, bx, fill_value=0), tries=self.retries, log=self.log,
                                     what=f"reading {len(bx)} region(s) at z {bx[0][0]}")
        if len(boxes) == 1:
            # One chunk row is read as y chunk strips (in parallel with read_workers > 1) into one preallocated row:
            # a whole row in one request lets the reader hold every chunk of the row at once, several times the row.
            z0, y0, x0, z1, y1, x1 = boxes[0]
            cuts = list(range(y0, y1, self.cy))[1:] if y1 - y0 > self.cy else []
            ys = [y0] + [c - c % self.cy for c in cuts] + [y1]
            strips = [(z0, a, x0, z1, b, x1) for a, b in zip(ys, ys[1:]) if b > a]
            row = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.dtype(self.volume.dtype))

            def put(b):
                row[:, b[1] - y0:b[4] - y0] = one([b])[0][0]

            list(self.read_pool.map(put, strips)) if self.read_pool is not None else [put(b) for b in strips]
            return [(row, None)]
        if self.read_pool is None:
            return one(boxes)
        groups = [boxes[i::self.nw] for i in range(self.nw) if boxes[i::self.nw]]
        res = list(self.read_pool.map(one, groups))
        out = [None] * len(boxes)
        for i, r in enumerate(res):
            for j, item in enumerate(r):
                out[i + j * self.nw] = item
        return out

    def _get_row(self, k: int) -> np.ndarray:
        if k not in self.rows:
            fut = self.pending.pop(k, None)
            self.rows[k] = fut.result() if fut is not None else self._read_row(k)
        return self.rows[k]

    def window_batch(self, origins: list[tuple[int, int, int]], side: int, device: torch.device):
        """Same tensors as ``_read_aligned_windows(volume, origins, side, device)``, served from the buffer."""

        zmin = min(o[0] for o in origins)
        for k in [k for k in self.rows if (k + 1) * self.cz <= zmin]:
            del self.rows[k]  # no later window starts below zmin
        raws, valids = [], []
        for sz, sy, sx in origins:
            ty0 = (sy // MASK_TILE) * MASK_TILE
            tx0 = (sx // MASK_TILE) * MASK_TILE
            ty1 = -(-(sy + side) // MASK_TILE) * MASK_TILE
            tx1 = -(-(sx + side) // MASK_TILE) * MASK_TILE
            if ty0 < self.y0 or ty1 > self.y1 or tx0 < self.x0 or tx1 > self.x1:
                # a window of another tile that shares this batch (exact batches): read it on its own, as infer_bbox does
                t_f = time.time()
                r, v = _with_retry(lambda: _read_aligned_windows(self.volume, [(sz, sy, sx)], side, torch.device("cpu")), tries=self.retries,
                                   log=self.log, what=f"reading a window at z {sz}")
                raws.append(r[0]); valids.append(v[0]); self.stats["foreign_windows_read"] = self.stats.get("foreign_windows_read", 0) + 1
                self.stats["foreign_read_s"] = self.stats.get("foreign_read_s", 0.0) + time.time() - t_f
                continue
            parts = []
            for k in range(sz // self.cz, (sz + side - 1) // self.cz + 1):
                row = self._get_row(k)
                a, b = max(sz, k * self.cz) - k * self.cz, min(sz + side, (k + 1) * self.cz) - k * self.cz
                parts.append(row[a:b, ty0 - self.y0:ty1 - self.y0, tx0 - self.x0:tx1 - self.x0])
            full = torch.from_numpy(np.ascontiguousarray(np.concatenate(parts, axis=0)))
            oy, ox = sy - ty0, sx - tx0
            raws.append(full[:, oy:oy + side, ox:ox + side])
            valids.append(tile_validity(full, MASK_TILE)[:, oy:oy + side, ox:ox + side])
        if self.pool is not None:  # prefetch the next chunk row(s) while the model runs
            nxt = (max(o[0] for o in origins) + side - 1) // self.cz + 1
            for k in range(nxt, nxt + self.ahead):
                if k not in self.rows and k not in self.pending:
                    self.pending[k] = self.pool.submit(self._read_row, k)
        return torch.stack(raws, 0).to(device), torch.stack(valids, 0).to(device)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True)
        if self.read_pool is not None:
            self.read_pool.shutdown(wait=True)


def _with_retry(fn, *, tries: int, log, what: str):
    """Run ``fn`` again after network/storage errors (values are read again, so results do not change)."""

    for attempt in range(1, tries + 1):
        try:
            return fn()
        except (OSError, RuntimeError, TimeoutError) as exc:
            if attempt == tries:
                raise RuntimeError(f"{what} failed after {tries} attempts: {exc}") from exc
            wait = min(60.0, 2.0 ** attempt)
            log(f"stos tiled: {what} failed ({exc!r}); retry {attempt}/{tries - 1} in {wait:.0f} s")
            time.sleep(wait)


class Journal:
    """Append-only record of finished (tile, slab) writes, so an interrupted run resumes where it stopped.

    The first line fingerprints everything that decides the output (box, grid, batching, tiles, precision, model
    weights); a resume with other settings is refused. A slab is recorded only after its level-0 write returned.
    """

    NAME = "stos_tiled_journal.jsonl"

    def __init__(self, out_path: Path, fingerprint: dict, *, resume: bool, name: str | None = None):
        self.path = Path(out_path) / (name or self.NAME)
        self.done: set[tuple[int, int]] = set()
        self.pyramid = False
        if resume:
            if not self.path.exists():
                raise FileNotFoundError(f"--resume: no journal at {self.path}; start without --resume")
            lines = self.path.read_text().splitlines()
            head = json.loads(lines[0]) if lines else {}
            if head.get("fingerprint") != fingerprint:
                diff = sorted(k for k in set(head.get("fingerprint", {})) | set(fingerprint) if head.get("fingerprint", {}).get(k) != fingerprint.get(k))
                raise ValueError(f"--resume: settings differ from the interrupted run ({', '.join(diff)}); use the same command")
            for line in lines[1:]:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:  # torn last line of a killed run
                    continue
                if "pyramid" in rec:
                    self.pyramid = True
                else:
                    self.done.add((int(rec["tile"]), int(rec["slab"])))
            self._fh = open(self.path, "a")
        else:
            self._fh = open(self.path, "w")
            self._write({"fingerprint": fingerprint})

    def _write(self, rec: dict) -> None:
        self._fh.write(json.dumps(rec) + "\n"); self._fh.flush(); os.fsync(self._fh.fileno())

    def slab_done(self, tile: int, slab: int) -> None:
        self.done.add((tile, slab)); self._write({"tile": tile, "slab": slab})

    def pyramid_done(self) -> None:
        self.pyramid = True; self._write({"pyramid": True})

    def close(self) -> None:
        self._fh.close()


def _model_digest(model) -> str:
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _to_u8(total: np.ndarray, weight: np.ndarray) -> np.ndarray:
    prob = np.zeros(total.shape, dtype=np.float32)
    seen = weight > 0
    logits = np.clip(total[seen] / weight[seen], -40.0, 40.0)
    prob[seen] = 1.0 / (1.0 + np.exp(-logits))
    return np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)


def infer_bbox_tiled(
    model,
    volume,
    bbox_6,
    out_path: Path,
    *,
    batch_size: int,
    step: int,
    device: torch.device,
    use_autocast: bool,
    output_stride: int = 1,
    max_ram_gb: float = 8.0,
    overwrite: bool = False,
    input_level: int = 0,
    ct_multiscales: dict | None = None,
    slab: int = ZARR_CHUNK,
    tile_yx: int | None = None,
    levels: int = 4,
    buffered: bool = True,
    prefetch: bool = True,
    frame: str = "box",
    volume_shape_out: tuple[int, int, int] | None = None,
    batching: str = "reference",
    resume: bool = False,
    shard: tuple[int, int] = (0, 1),
    pyramid_only: bool = False,
    retries: int = 5,
    read_workers: int = 1,
    prefetch_rows: int = 1,
    progress_s: float = 60.0,
    stored: StoredChunks | None = None,
    input_id: dict | None = None,
    plan_only: bool = False,
    log=print,
) -> dict:
    """Write the ``infer_bbox`` result for ``bbox_6`` (input-level voxels) to ``out_path`` slab by slab.

    ``input_level`` is the CT pyramid level the volume was opened at; the output then lies on CT level
    ``input_level + log2(output_stride)`` (stos: 2.4 um in, level 2 = 9.6 um out).
    """

    from vc_reader.reader import write_pyramid_level

    side = model.config.view_side
    c0, c1, out_span, grid = output_grid(model, bbox_6, step=step, output_stride=output_stride)
    shape = tuple(b - a for a, b in zip(c0, c1))
    out_level = input_level + int(round(math.log2(output_stride)))
    if frame not in ("box", "volume"):
        raise ValueError(f"frame {frame!r}: expected 'box' or 'volume'")
    if frame == "volume":
        if volume_shape_out is None:
            raise ValueError("frame='volume' needs volume_shape_out (shape of CT level input_level + log2(output_stride))")
        if any(b > v for b, v in zip(c1, volume_shape_out)):
            raise ValueError(f"box end {c1} lies outside the CT level shape {tuple(volume_shape_out)}")
    off = c0 if frame == "volume" else (0, 0, 0)
    if resume and overwrite:
        raise ValueError("--resume continues an existing output; do not combine it with --overwrite")
    si, sn = (int(v) for v in shard)
    if not (sn >= 1 and 0 <= si < sn):
        raise ValueError(f"--shard {si}/{sn}: expected 0 <= i < N")
    if sn > 1 and overwrite:
        raise ValueError("--shard writes into one shared output; create it once (shard 0 without --overwrite on a new path)")
    # this shard's z slabs first: everything below is planned for them only
    n_slabs = -(-shape[0] // slab)
    k0, k1 = n_slabs * si // sn, n_slabs * (si + 1) // sn
    zs0, zs1 = c0[0] + k0 * slab, min(c1[0], c0[0] + k1 * slab)
    if sn > 1 and frame == "volume" and (c0[0] % slab):
        raise ValueError(f"--shard with --frame volume needs the box start z/{output_stride} ({c0[0]}) to be a multiple of {slab} (shards must not share chunks)")
    # the whole plan is checked against the budget before anything is created, replaced or read
    cz_plan = int((getattr(volume, "chunks", None) or (ZARR_CHUNK,))[0])
    if tile_yx is None:
        tiles = plan_tiles(c0, c1, out_span, max_ram_gb=max_ram_gb, slab=slab, input_stride=output_stride, side=side, chunk_z=cz_plan,
                           rows_ahead=prefetch_rows, buffered=buffered)
    else:  # explicit y/x tile size (tests: force tile seams)
        tiles = [(a, min(c1[1], a + tile_yx), b, min(c1[2], b + tile_yx)) for a in range(c0[1], c1[1], tile_yx) for b in range(c0[2], c1[2], tile_yx)]
    ram_need = max(plan_ram_bytes(out_span, t[1] - t[0], t[3] - t[2], slab=slab, input_stride=output_stride, side=side, chunk_z=cz_plan,
                                  rows_ahead=prefetch_rows, buffered=buffered) for t in tiles)
    stats = {"tiles": len(tiles), "windows": len(grid), "evaluated": 0, "shape": shape, "ram_plan_gb": round(ram_need / 2**30, 3)}
    if plan_only:
        stats["batches"] = sum(grid.count_batches(batch_size, *t, zs0, zs1) for t in tiles)
        return stats
    from vc_reader.reader import create_group

    store_fp = {"input": {**(dict(input_id) if input_id else {}), "shape": [int(v) for v in volume.shape],
                          "dtype": str(np.dtype(volume.dtype)), "chunks": [int(v) for v in (getattr(volume, "chunks", None) or ())]},
                "bbox": [int(v) for v in bbox_6], "output_stride": int(output_stride), "step": int(step), "batch_size": int(batch_size),
                "bf16": bool(use_autocast), "slab": int(slab), "frame": frame, "batching": batching, "levels": int(levels),
                "input_level": int(input_level), "model": _model_digest(model), "shards": sn,
                "out_shape": [int(v) for v in (volume_shape_out if frame == "volume" else shape)], "box_origin_out": [int(v) for v in c0]}
    fingerprint = {**{k: v for k, v in store_fp.items() if k not in ("input", "shards", "out_shape", "box_origin_out")},
                   "tiles": [list(map(int, t)) for t in tiles], "shard": [si, sn]}
    journal_name = Journal.NAME if sn == 1 else f"stos_tiled_journal.shard{si}of{sn}.jsonl"
    if pyramid_only:
        have = _store_attrs(out_path).get(STORE_ATTR) if Path(out_path).exists() else None
        n_all = int(have.get("shards", sn)) if have else sn
        check_store(out_path, {**store_fp, "shards": n_all}, what="--pyramid-only")
        missing = [i for i in range(n_all) if not _shard_marker(out_path, i, n_all).exists()]
        if missing:
            raise RuntimeError(f"--pyramid-only: shard(s) {', '.join(f'{i}/{n_all}' for i in missing)} not finished in {out_path}; run them first")
    elif resume:
        check_store(out_path, store_fp, what="--resume")
    elif sn > 1 or not Path(out_path).exists() or overwrite:
        if not (sn > 1 and Path(out_path).exists()):
            create_output_atomically(out_path, overwrite=overwrite, journal_name=journal_name, journal_fp=fingerprint, log=log,
                                     shape=tuple(volume_shape_out) if frame == "volume" else shape, out_level=out_level, origin_c=c0,
                                     ct_multiscales=ct_multiscales, levels=levels, frame=frame, input_level=input_level,
                                     output_stride=output_stride, extra_attrs={STORE_ATTR: store_fp})
        check_store(out_path, store_fp, what="--shard" if sn > 1 else "output")
    else:
        raise FileExistsError(f"output already exists: {out_path}")
    group = create_group(out_path, overwrite=False, auth=None)  # opened as it is, after the checks
    arrays = [group[str(level)] for level in range(levels)]
    win = gaussian_window_3d(side, out_span, device, output_stride=output_stride).cpu().numpy()
    if stored is not None:
        stats["skip_mode"] = "listing"
        ylo, yhi = grid.extent()[0][1] * output_stride - MASK_TILE, (grid.extent()[1][1] - out_span) * output_stride + side + MASK_TILE
        cy_in = int((getattr(volume, "chunks", None) or (0, ZARR_CHUNK, 0))[1])
        cz_in = int((getattr(volume, "chunks", None) or (ZARR_CHUNK,))[0])
        zhi = (grid.extent()[1][0] - out_span) * output_stride + side
        stored.limit(max(0, ylo) // cy_in, -(-yhi // cy_in), (zhi - 1) // cz_in)

    def tile_batches(ty0, ty1, tx0, tx1, z_from):
        if batching == "reference":
            # exactly the batches infer_bbox forms over all windows (same tensors -> same kernels); the tile keeps its share
            for a, b in grid.batch_ranges(batch_size, ty0, ty1, tx0, tx1, zs0, zs1, z_from=z_from):
                for k in range(a, b + 1):
                    yield grid.batch(k, batch_size)
        else:
            started = z_from is None  # resume: from the first batch with a window reaching z_from, all later batches
            cur = []
            for o in grid.own_windows(ty0, ty1, tx0, tx1, zs0, zs1):
                cur.append(o)
                if len(cur) == batch_size:
                    started = started or any(w[0] + out_span > z_from for w in cur)
                    if started:
                        yield cur
                    cur = []
            if cur and (started or any(w[0] + out_span > z_from for w in cur)):
                yield cur

    journal = None
    if not pyramid_only:
        jpath = Path(out_path) / journal_name
        journal = Journal(out_path, fingerprint, resume=resume or jpath.exists(), name=journal_name)
    if journal is not None:  # slabs of other shards count as done here
        journal.done |= {(t, k) for t in range(len(tiles)) for k in range(n_slabs) if not k0 <= k < k1}
    plan = []  # (tile index, tile, first z a window must reach)
    for ti, t in enumerate(tiles if journal is not None else []):
        open_slabs = [k for k in range(n_slabs) if (ti, k) not in journal.done]
        if not open_slabs:
            continue
        plan.append((ti, t, c0[0] + open_slabs[0] * slab))  # earlier windows end below every open slab
    total_batches = sum(grid.count_batches(batch_size, *t, zs0, zs1, z_from=zf) for _, t, zf in plan)
    if resume and journal is not None:
        log(f"stos tiled: resuming, {len(journal.done)} of {len(tiles) * n_slabs} slab(s) already written or outside this shard")
    if ct_multiscales is None:
        log("stos tiled: warning: the CT volume has no OME multiscales metadata; the output gets scale 2^level and no translation")
    elif not any(str(d.get("path")) == str(out_level) for d in ct_multiscales.get("datasets", [])):
        log(f"stos tiled: warning: the output lies on CT level {out_level}, which the CT pyramid does not list; scale 2^{out_level} assumed")
    log(f"stos tiled: output {shape} (stride {output_stride}), {len(grid)} windows, {len(tiles)} y/x tile(s), RAM plan {ram_need / 2**30:.1f} GB")
    t_start, t_log, done_batches = time.time(), time.time(), 0
    with torch.no_grad():
        for ti, (ty0, ty1, tx0, tx1), z_from in plan:
            batches = tile_batches(ty0, ty1, tx0, tx1, z_from)
            ext = grid.own_extent(ty0, ty1, tx0, tx1)  # the buffer covers this tile's own windows only
            ib = None
            if buffered and ext is not None:
                s_ = output_stride
                ry0 = (ext[0] * s_ // MASK_TILE) * MASK_TILE; ry1 = -(-(ext[1] * s_ + side) // MASK_TILE) * MASK_TILE
                rx0 = (ext[2] * s_ // MASK_TILE) * MASK_TILE; rx1 = -(-(ext[3] * s_ + side) // MASK_TILE) * MASK_TILE
                cz_ = int((getattr(volume, "chunks", None) or (ZARR_CHUNK,))[0])
                ib = InputBuffer(volume, ry0, ry1, rx0, rx1, chunk_z=cz_, prefetch=prefetch, stored=stored, stats=stats,
                                 retries=retries, log=log, read_workers=read_workers, prefetch_rows=prefetch_rows)
            buf: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            written: set[int] = set()

            def flush(upto_z: int) -> None:
                for k in sorted(buf):
                    za = c0[0] + k * slab
                    if za + slab <= upto_z:
                        total, weight = buf.pop(k)
                        if (ti, k) in journal.done:
                            continue
                        zb = min(c1[0], za + slab)
                        arrays[0][za - c0[0] + off[0]:zb - c0[0] + off[0], ty0 - c0[1] + off[1]:ty1 - c0[1] + off[1],
                                  tx0 - c0[2] + off[2]:tx1 - c0[2] + off[2]] = _to_u8(total, weight)[: zb - za]
                        written.add(k)
                        journal.slab_done(ti, k)

            for batch in batches:
                n_real = len(batch)
                if batching == "pad" and n_real < batch_size:  # same tensor shape as a full batch; padding outputs are discarded
                    batch = batch + [batch[-1]] * (batch_size - n_real)
                flush(batch[0][0])
                raw_origins = [(sz * output_stride, sy * output_stride, sx * output_stride) for sz, sy, sx in batch]
                if ib is not None:
                    raw_BDHW, valid_BDHW = ib.window_batch(raw_origins, side, device)
                else:
                    raw_BDHW, valid_BDHW = _with_retry(lambda: _read_aligned_windows(volume, raw_origins, side, device), tries=max(1, retries),
                                                       log=log, what=f"reading windows at z {raw_origins[0][0]}")
                done_batches += 1
                if progress_s and time.time() - t_log >= progress_s:
                    el = time.time() - t_start; t_log = time.time()
                    import resource

                    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
                    log(f"stos tiled: {done_batches}/{total_batches} batches ({100.0 * done_batches / max(1, total_batches):.1f} %), "
                        f"{el / 60:.1f} min elapsed, about {el / done_batches * (total_batches - done_batches) / 60:.1f} min left, "
                        f"peak RSS {rss:.1f} GiB")
                if not valid_BDHW.any():
                    stats["skipped_empty_batches"] = stats.get("skipped_empty_batches", 0) + 1
                    continue
                ct_BDHW = torch.where(valid_BDHW, normalize_raw_ct(raw_BDHW), 0.0)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                    field_BCDHW = model(ct_BDHW, valid_BDHW)
                if output_stride == 1:
                    logit = dense_window_logits(model, field_BCDHW.float(), side).cpu().numpy()
                    valid = valid_BDHW[:, :out_span, :out_span, :out_span].cpu().numpy()
                else:
                    logit = shifted_field_logits(model, field_BCDHW.float()).cpu().numpy()
                    lim = out_span * output_stride
                    valid = (
                        valid_BDHW[:, :lim, :lim, :lim]
                        .reshape(len(batch), out_span, output_stride, out_span, output_stride, out_span, output_stride)
                        .any(dim=(2, 4, 6)).cpu().numpy()
                    )
                stats["evaluated"] += len(batch)
                for k, (sz, sy, sx) in enumerate(batch[:n_real]):
                    oy0, oy1 = max(ty0, sy), min(ty1, sy + out_span)
                    ox0, ox1 = max(tx0, sx), min(tx1, sx + out_span)
                    if oy1 <= oy0 or ox1 <= ox0:
                        continue
                    oz0_all, oz1_all = max(c0[0], sz), min(c1[0], sz + out_span)
                    for s_idx in range((oz0_all - c0[0]) // slab, (oz1_all - 1 - c0[0]) // slab + 1):
                        za = c0[0] + s_idx * slab
                        oz0, oz1 = max(oz0_all, za), min(oz1_all, za + slab)
                        if (ti, s_idx) in journal.done:
                            continue
                        if s_idx not in buf:
                            buf[s_idx] = (np.zeros((slab, ty1 - ty0, tx1 - tx0), np.float32), np.zeros((slab, ty1 - ty0, tx1 - tx0), np.float32))
                        total, weight = buf[s_idx]
                        lz = slice(oz0 - sz, oz1 - sz); ly = slice(oy0 - sy, oy1 - sy); lx = slice(ox0 - sx, ox1 - sx)
                        m = valid[k, lz, ly, lx]
                        w = np.where(m, win[lz, ly, lx], np.float32(0.0))
                        dst = (slice(oz0 - za, oz1 - za), slice(oy0 - ty0, oy1 - ty0), slice(ox0 - tx0, ox1 - tx0))
                        total[dst] += w * logit[k, lz, ly, lx]
                        weight[dst] += w
            flush(c1[0] + slab)
            if ib is not None:
                ib.close()
    if journal is not None and all((t, k) in journal.done for t in range(len(tiles)) for k in range(n_slabs)):
        _write_atomic(_shard_marker(out_path, si, sn), json.dumps({STORE_ATTR: store_fp, "shard": [si, sn]}))
    lo, hi = list(off), [o + n for o, n in zip(off, shape)]
    build = pyramid_only or (sn == 1 and not journal.pyramid)
    if sn > 1:
        log(f"stos tiled: shard {si}/{sn} done; after all shards run once with --pyramid-only to write levels 1..{levels - 1}")
    for level in range(1, levels if build else 1):
        if frame == "volume":  # only the chunks under the box (the rest of the volume stays empty)
            lo, hi = [v // 2 for v in lo], [(v + 1) // 2 for v in hi]; ch = arrays[level].chunks
            write_pyramid_level(out_path, level, threads=4, chunk_range=([a // c for a, c in zip(lo, ch)], [-(-b // c) for b, c in zip(hi, ch)]))
        else:
            write_pyramid_level(out_path, level, threads=4)
    if journal is not None:
        if sn == 1:
            journal.pyramid_done()
        journal.close()
    if stored is not None:
        stats.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in stored.stats.items()})
    log(f"stos tiled: done, {stats['evaluated']} window evaluations")
    return stats
