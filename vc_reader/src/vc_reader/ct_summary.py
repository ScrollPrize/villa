"""Exact CT statistics for immutable, writer-owned surface snapshots."""

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _Chunk:
    valid: np.ndarray
    histogram: np.ndarray
    layers: np.ndarray


@dataclass(frozen=True)
class CTSummary:
    """One snapshot's validity, histogram and selected depth planes.

    Keys are spatial chunk coordinates. A loader returns the complete uint8
    depth stack for a key, or None for an absent, zero-filled chunk.
    """

    valid: np.ndarray
    histogram: np.ndarray
    layers: np.ndarray
    reads: int
    reused: int


class CTSummaryCache:
    """Reuse statistics only across proven byte-identical parent chunks.

    Each snapshot needs a unique identity token. The caller owns the snapshot
    contents and must supply clean keys only after a successful copy or clone
    from its immutable parent. With an unknown parent, all chunks are loaded
    from the current snapshot.
    """

    def __init__(self, shape: tuple[int, int, int], tile: tuple[int, int],
                 depths: Sequence[int]):
        depth, height, width = shape
        rows, cols = tile
        if depth < 31 or min(height, width, rows, cols) < 1:
            raise ValueError("Expected a positive CT grid with at least 31 depth planes")
        self._shape = shape
        self._tile = tile
        self._depths = tuple(depth // 2 + offset for offset in depths)
        if any(index < 0 or index >= depth for index in self._depths):
            raise ValueError("Selected depth outside the CT stack")
        self._snapshot = None
        self._chunks: dict[tuple[int, int], _Chunk] = {}

    def summarize(
        self,
        snapshot: Hashable,
        load: Callable[[tuple[int, int]], np.ndarray | None],
        *,
        parent: Hashable | None = None,
        clean: Sequence[tuple[int, int]] = (),
        rendered: Mapping[tuple[int, int], np.ndarray] | None = None,
    ) -> CTSummary:
        """Advance after publication, optionally using the writer's fresh arrays."""
        if snapshot is None or snapshot == self._snapshot:
            raise ValueError("Expected a new snapshot identity")
        use_parent = parent is not None and parent == self._snapshot
        inherited = set(clean) if use_parent else set()
        rendered = {} if rendered is None else dict(rendered)
        if inherited.intersection(rendered):
            raise ValueError("A chunk cannot be both inherited and freshly rendered")

        depth, height, width = self._shape
        rows, cols = self._tile
        valid = np.zeros((height, width), dtype=bool)
        histogram = np.zeros(256, dtype=np.int64)
        layers = np.zeros((len(self._depths), height, width), dtype=np.uint8)
        current = {}
        reads = reused = 0
        for y in range(0, height, rows):
            for x in range(0, width, cols):
                key = y // rows, x // cols
                window = np.s_[y:min(y + rows, height), x:min(x + cols, width)]
                if key in inherited:
                    inherited.remove(key)
                    chunk = self._chunks.get(key)
                    reused += 1
                else:
                    if key in rendered:
                        data = rendered.pop(key)
                    else:
                        data = load(key)
                        reads += 1
                    chunk = None
                    if data is not None:
                        chunk_shape = (depth, window[0].stop - y, window[1].stop - x)
                        if data.shape != chunk_shape or data.dtype != np.uint8:
                            raise ValueError(f"Unexpected CT layout for chunk {key}")
                        mask = (data != 0).all(axis=0)
                        mid = depth // 2
                        counts = np.bincount(data[mid - 15:mid + 16, mask].ravel(), minlength=256)
                        chunk = _Chunk(mask, counts, data[list(self._depths)])
                if chunk is not None:
                    current[key] = chunk
                    valid[window] = chunk.valid
                    histogram += chunk.histogram
                    layers[(slice(None), *window)] = chunk.layers
        if inherited or rendered:
            raise ValueError("Writer supplied a key outside the CT grid")
        self._snapshot = snapshot
        self._chunks = current
        return CTSummary(valid, histogram, layers, reads, reused)
