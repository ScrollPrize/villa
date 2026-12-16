"""Build a single list of CT windows for all depths and read them in order."""

from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from typing import NamedTuple

import numpy as np
import torch

SIDE = 128
STEP = 64
REACH = 124
BLOCK = 256


class Schedule(NamedTuple):
    points: torch.Tensor
    dst: torch.Tensor
    origins: list[tuple[int, int, int]]
    blocks: tuple[torch.Tensor, ...]


def _sorted(xyz, normals, offsets, device):
    """Return ZYX points grouped by cell and their destinations in the depth stack."""
    x = torch.as_tensor(xyz, dtype=torch.float64, device=device)
    n = torch.as_tensor(normals, dtype=torch.float64, device=device) if normals is not None else None
    if len(x) * len(offsets) > (2**31 - 1) // 3:
        raise ValueError("Split the surface into smaller strips")
    planes = []
    indices = []
    for i, d in enumerate(offsets):
        p = (x + float(d) * n if d else x).float()
        keep = torch.nonzero((torch.isfinite(p) & (p >= 0)).all(dim=1)).flatten()
        planes.append(p[keep].flip(1))
        indices.append((keep + i * len(x)).int())
    points = torch.cat(planes)
    dst = torch.cat(indices)
    del planes, indices
    if len(points) == 0:
        raise ValueError("No defined surface points")
    # Three 21-bit nonnegative cell indices fit in a signed 64-bit key.
    if points.max() >= STEP * (1 << 21):
        raise ValueError("Point outside the supported coordinate range")
    cells = (points / STEP).int()
    keys = (cells[:, 0].long() << 42) | (cells[:, 1].long() << 21) | cells[:, 2]
    order = torch.argsort(keys)
    return points[order], dst[order], keys[order]


def plan(xyz, normals, offsets, batch_size, device):
    points, dst, keys = _sorted(xyz, normals, offsets, device)
    _, counts = torch.unique_consecutive(keys, return_counts=True)
    del keys
    ends = torch.cumsum(counts, 0)
    starts = ends - counts
    base = (points[starts] / STEP).int() * STEP
    # A predecessor window reaches only the first 61 voxel centers of this
    # cell. Test all axes on the same point before counting a cell as covered.
    cells = torch.repeat_interleave(torch.arange(len(counts), device=device), counts, output_size=len(points))
    back = points - base[cells] <= REACH - STEP
    corners = list(product((0, 1), repeat=3))
    hits = torch.zeros((len(corners), len(counts)), dtype=torch.int32, device=device)
    hits[0] = 1
    for k, delta in enumerate(corners[1:], 1):
        axes = [back[:, j] for j, b in enumerate(delta) if b]
        inside = axes[0]
        for a in axes[1:]:
            inside = inside & a
        hits[k].index_add_(0, cells, inside.int())
    used = defaultdict(list)
    spans = torch.column_stack((base, starts, ends)).cpu().tolist()
    for k, row in torch.nonzero(hits).cpu().tolist():
        z, y, x, lo, hi = spans[row]
        dz, dy, dx = corners[k]
        used[z - STEP * dz, y - STEP * dy, x - STEP * dx].append((lo, hi))
    origins = sorted(used)
    # One descriptor for at most BLOCK consecutive samples in one cell.
    # The model loop can use these directly without copying a query index
    # to the CPU, even when some points are outside an individual window.
    desc = []
    sizes = []
    for start in range(0, len(origins), batch_size):
        n = len(desc)
        for slot, o in enumerate(origins[start : start + batch_size]):
            for lo, hi in used[o]:
                for begin in range(lo, hi, BLOCK):
                    desc.append((slot, begin, min(begin + BLOCK, hi), *o))
        sizes.append(len(desc) - n)
    blocks = torch.as_tensor(np.asarray(desc, np.int32), device=device).split(sizes)
    return Schedule(points, dst, origins, blocks)


class Windows:
    """Decoded CT cache. One owner, one volume, one pass through the surface."""

    def __init__(self, volume, cache_mib):
        self.volume = volume
        self.shape = tuple(map(int, volume.shape))
        if len(self.shape) != 3 or min(self.shape) < 1 or np.dtype(volume.dtype) != np.uint8:
            raise ValueError("Expected a 3-D uint8 CT volume in ZYX order")
        chunks = getattr(volume, "chunks", None)
        self.chunks = tuple(map(int, chunks)) if chunks is not None else (SIDE,) * 3
        if len(self.chunks) != 3 or min(self.chunks) <= 0:
            raise ValueError("Invalid CT chunk shape")
        # Bound transient allocations even if the reader advertises
        # enormously long slabs or extremely fine chunks.
        if min(self.chunks) < 16 or max(self.chunks) > 256:
            self.chunks = (SIDE,) * 3
        self.limit = cache_mib << 20
        self.size = 0
        self.cache = OrderedDict()

    def _slices(self, origins):
        grouped = defaultdict(list)
        for i, corner in enumerate(origins):
            a = tuple(max(0, k) for k in corner)
            b = tuple(min(n, k + SIDE) for k, n in zip(corner, self.shape, strict=True))
            if any(u >= v for u, v in zip(a, b, strict=True)):
                continue
            for pos in product(*(range(u // s * s, v, s) for u, v, s in zip(a, b, self.chunks, strict=True))):
                src = []
                target = []
                for p, c, u, v, s in zip(pos, corner, a, b, self.chunks, strict=True):
                    lo, hi = max(u, p), min(v, p + s)
                    src.append(slice(lo - p, hi - p))
                    target.append(slice(lo - c, hi - c))
                grouped[pos].append(((i, *target), tuple(src)))
        return grouped

    def load(self, origins, dest):
        dest.fill(0)
        needed = self._slices(origins)

        def put(p, a):
            for target, source in needed[p]:
                dest[target] = a[source]

        regions = []
        for p in needed:
            if p in self.cache:
                self.cache.move_to_end(p)
                put(p, self.cache[p])
            else:
                shape = tuple(min(n - o, s) for o, s, n in zip(p, self.chunks, self.shape, strict=True))
                regions.append((p, shape))
        if not regions:
            return
        arrays = [np.empty(size, np.uint8) for p, size in regions]
        self.volume.read_regions(regions, out=arrays)
        for (p, _), a in zip(regions, arrays, strict=True):
            put(p, a)
            if a.nbytes > self.limit:
                continue
            while self.size + a.nbytes > self.limit:
                self.size -= self.cache.popitem(last=False)[1].nbytes
            self.cache[p] = a
            self.size += a.nbytes


def stream(volume, origins, batch_size, device, cache_mib):
    """Prefetch one batch. Fence the host slot until its asynchronous copy completes."""
    reader = Windows(volume, cache_mib)
    size = min(len(origins), batch_size)
    slots = [
        torch.empty((size, SIDE, SIDE, SIDE), dtype=torch.uint8, pin_memory=True)
        for _ in range(1 if len(origins) <= size else 2)
    ]
    events = [None] * len(slots)

    def read(i):
        slot = i % len(slots)
        if events[slot] is not None:
            events[slot].synchronize()
        batch = origins[i * size : (i + 1) * size]
        buf = slots[slot]
        reader.load(batch, buf.numpy())
        return buf

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(read, 0)
        for i in range((len(origins) + size - 1) // size):
            host = pending.result()
            if (i + 1) * size < len(origins):
                pending = pool.submit(read, i + 1)
            data = host.to(device, non_blocking=True)
            events[i % len(slots)] = torch.cuda.current_stream(device).record_event()
            yield data
