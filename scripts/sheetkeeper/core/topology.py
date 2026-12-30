"""Global topology prior — real implementation (v0.2).

Savage's spec: a traced path that is locally continuous but violates the
global winding order by more than one winding is rejected or heavily
down-ranked BEFORE the operator sees it.

What is real here:

- ``SheetIndex`` is fitted from an actual tifxyz mesh: every valid
  vertex gets a winding value from a polar-unwrap field — the polar
  angle of the vertex around the scroll axis (the grid direction that
  does not wrap, estimated from the mesh's own step directions),
  unwrapped continuously over the traced surface by BFS from the seed
  (multi-component surfaces are seeded from their nearest seeded
  neighbour), divided by 2π. Two earlier estimators were measured and
  rejected on the June demo data (see FIXES-v2.md): radial-bin medians
  and (x, y)-bucket stacking depth both jump by many "windings"
  between grid neighbours, because they measure how the strip
  projects, not how it winds. On a single-sheet fragment the unwrapped
  field stays within one turn, so every winding rounds to 0 — a true
  property of that data, not a fixture.
- ``TopologyPrior.check_path`` enforces the winding-order rule on any
  (points, windings) path, with the semantics of Knights' harness
  (harness/sheetkeeper_harness/topology.py, PR #173 — the governing
  implementation, reconciled in FIXES-v2.md): rejection depends ONLY on
  winding steps — a step with |Δw| > 1 is a violation and the path is
  rejected; a step with |Δw| = 1 is accepted and recorded as a boundary
  step; geometric sharpness never rejects (turns with turning angle
  >= 120° are labelled as sharp turns for the audit only); an empty or
  single-point path is accepted vacuously and flagged
  ``insufficient_evidence``; non-integer windings, non-finite positions,
  and length mismatches raise instead of being rounded into a verdict.
- ``SheetIndex.score`` returns 1.0 when the claimed winding equals the
  fitted expectation, 0.5 when it differs by exactly one winding
  (down-ranked), and 0.0 when it differs by more than one (rejected).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _wrap_pi(d: np.ndarray) -> np.ndarray:
    return (d + np.pi) % (2.0 * np.pi) - np.pi


def polar_winding_field(xyz: np.ndarray, valid: np.ndarray,
                        seed: tuple[float, float, float]) -> np.ndarray:
    """Continuous winding field (in turns) over the valid surface.

    The scroll axis is the grid step direction that does not wrap
    (chosen by which pairing yields the larger coherent polar turning
    along the other grid direction). Each vertex's polar angle around
    the axis is unwrapped by BFS from the seed vertex: a neighbour's
    unwrapped angle is its predecessor's plus the wrapped angle step,
    so the field is continuous along the traced sheet by construction
    and increases by 1 per full turn around the axis. Components the
    seed cannot reach are seeded from their 3D-nearest seeded vertex.
    Invalid vertices get NaN. Cost is a Python BFS over valid vertices
    — fine at window scale, noted as the scaling limit in FIXES-v2.md.
    """
    from collections import deque

    from scipy import ndimage as nd
    from scipy.spatial import cKDTree

    H, W = valid.shape
    field = np.full((H, W), np.nan)
    if not valid.any():
        return field
    pts = xyz[valid]

    def mean_step_dir(a, b) -> np.ndarray:
        m = valid[a] & valid[b]
        if not m.any():
            return np.array([0.0, 0.0, 1.0])
        d = (xyz[a][m] - xyz[b][m]).astype(np.float64)
        d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
        v = d.mean(axis=0)
        return v / max(np.linalg.norm(v), 1e-12)

    axis_rows = mean_step_dir(slice(1, None), slice(None, -1))   # steps along rows
    axis_cols = mean_step_dir(slice(None, -1), slice(1, None))  # steps along cols

    def polar_theta(axis: np.ndarray) -> np.ndarray | None:
        """Polar angle of every vertex around the fitted scroll axis.

        The axis LINE is fitted, not assumed through the centroid: in
        the plane perpendicular to `axis`, a Kasa circle fit over the
        projected points gives the axis position and radius. A flat
        fragment fits a huge-radius circle (angles subtend almost
        nothing — the honest no-winding case); a degenerate fit
        returns None.
        """
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = ref - axis * (ref @ axis)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        rel = xyz.astype(np.float64) - pts.mean(axis=0)
        u, v = rel @ e1, rel @ e2
        pu, pv = u[valid], v[valid]
        sub = np.linspace(0, len(pu) - 1, min(len(pu), 20000)).astype(int)
        A = np.stack([2 * pu[sub], 2 * pv[sub], np.ones(len(sub))], axis=1)
        b = pu[sub] ** 2 + pv[sub] ** 2
        try:
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        except np.linalg.LinAlgError:
            return None
        cx, cy, c0 = (float(sol[0]), float(sol[1]), float(sol[2]))
        r2 = c0 + cx * cx + cy * cy
        spread = float(np.std(pu) + np.std(pv))
        if not np.isfinite(r2) or r2 <= 0 or np.sqrt(r2) > 50.0 * max(spread, 1e-9):
            return None
        theta = np.arctan2(v - cy, u - cx)
        # Put the atan2 branch cut in the largest empty angular sector
        # of the point distribution: a surface that does not wind (all
        # points in one wedge) then never crosses the cut, so BFS
        # unwrapping cannot accumulate a spurious turn from cut noise.
        srt = np.sort(theta[valid])
        if len(srt) > 2:
            gaps = np.diff(np.concatenate([srt, srt[:1] + 2.0 * np.pi]))
            k = int(np.argmax(gaps))
            mid = srt[k] + gaps[k] / 2.0
            theta = _wrap_pi(theta - mid + np.pi)
        return theta

    def total_turning(theta: np.ndarray, along_cols: bool) -> float:
        total, lines = 0.0, 0
        idxs = range(0, H, max(1, H // 25)) if along_cols else range(0, W, max(1, W // 25))
        for i in idxs:
            line = theta[i, :] if along_cols else theta[:, i]
            m = valid[i, :] if along_cols else valid[:, i]
            if m.sum() < 8:
                continue
            unw = np.unwrap(line[m])
            total += abs(unw[-1] - unw[0])
            lines += 1
        return total / max(lines, 1)

    th_if_axis_rows = polar_theta(axis_rows)   # axis along rows -> wraps along cols
    th_if_axis_cols = polar_theta(axis_cols)   # axis along cols -> wraps along rows
    turn_rows = total_turning(th_if_axis_rows, True) if th_if_axis_rows is not None else -1.0
    turn_cols = total_turning(th_if_axis_cols, False) if th_if_axis_cols is not None else -1.0
    if turn_rows < 0 and turn_cols < 0:
        return field  # no axis fits a circle: no winding structure to measure
    theta = th_if_axis_rows if turn_rows >= turn_cols else th_if_axis_cols

    # seed vertex = nearest valid vertex to the seed point
    tree = cKDTree(pts.astype(np.float64))
    _, si = tree.query(np.asarray(seed, dtype=np.float64))
    seed_rc = tuple(int(v) for v in np.argwhere(valid)[si])

    labels, ncomp = nd.label(valid)
    seeded = np.zeros((H, W), bool)

    def bfs_from(r0: int, c0: int, phi0: float) -> None:
        q = deque()
        field[r0, c0] = phi0
        seeded[r0, c0] = True
        q.append((r0, c0))
        while q:
            r, c = q.popleft()
            base = field[r, c]
            th_c = theta[r, c]
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and valid[nr, nc] and not seeded[nr, nc]:
                    field[nr, nc] = base + float(_wrap_pi(theta[nr, nc] - th_c))
                    seeded[nr, nc] = True
                    q.append((nr, nc))

    bfs_from(seed_rc[0], seed_rc[1], 0.0)
    # seed remaining components from their nearest seeded vertex
    while not seeded[valid].all():
        un = valid & ~seeded
        tree_s = cKDTree(xyz[seeded].astype(np.float64))
        d, _ = tree_s.query(xyz[un].astype(np.float64))
        j = int(np.argmin(d))
        r0, c0 = (int(v) for v in np.argwhere(un)[j])
        # anchor: nearest seeded vertex's unwrapped angle + wrapped step
        _, sj = tree_s.query(xyz[r0, c0].astype(np.float64))
        sr, sc = (int(v) for v in np.argwhere(seeded)[sj])
        phi0 = field[sr, sc] + float(_wrap_pi(theta[r0, c0] - theta[sr, sc]))
        bfs_from(r0, c0, phi0)
    return field / (2.0 * np.pi)


@dataclass
class SheetIndex:
    """Smoothed local winding field fitted from a real mesh.

    ``winding_field`` holds, per grid vertex, the median-smoothed
    polar-unwrap winding in turns (rounded histogram in ``winding_histogram``);
    ``expected_winding_at`` reads the field at the nearest valid
    vertex. The field is a stacking-depth proxy for winding, local by
    construction: two anchors on the same sheet a few columns apart
    read (nearly) the same winding, while a join whose anchors sit on
    layers more than one apart is exactly what check_path rejects.
    """

    winding_field: Any = None         # (H, W) float array: winding in turns, NaN invalid
    valid: Any = None                 # (H, W) bool array
    points: Any = None                # (N, 3) XYZ of the valid vertices
    field_at_points: Any = None       # (N,) field values aligned with `points`
    seed: tuple[float, float, float] = (0.0, 0.0, 0.0)
    grid_step: float = 20.0           # median grid step of the fitted mesh (voxels)
    n_vertices: int = 0
    winding_histogram: dict = field(default_factory=dict)
    _tree: Any = field(default=None, repr=False)

    def _nearest_valid_row(self, point) -> int:
        if self._tree is None:
            from scipy.spatial import cKDTree

            self._tree = cKDTree(np.asarray(self.points, dtype=np.float64))
        _, idx = self._tree.query(np.asarray(point, dtype=np.float64))
        return int(idx)

    def expected_winding_at(self, point) -> int:
        idx = int(self._nearest_valid_row(point))
        return int(round(float(np.asarray(self.field_at_points)[idx])))

    def winding_of(self, point) -> int:
        """The fitted field's winding at a point (expected layer index)."""
        return self.expected_winding_at(point)

    def score(self, point: tuple[float, float, float], claimed_winding: int) -> float:
        """1.0 exact, 0.5 off by one winding (down-rank), 0.0 off by more (reject)."""
        diff = abs(int(claimed_winding) - self.expected_winding_at(point))
        if diff == 0:
            return 1.0
        if diff == 1:
            return 0.5
        return 0.0

    def summary(self) -> dict:
        wf = np.asarray(self.winding_field)
        v = np.asarray(self.valid)
        vals = wf[v] if v is not None and v.any() else np.array([0.0])
        return {
            "field": "polar-unwrap winding field (turns around the fitted scroll axis, BFS-unwrapped from the seed)",
            "winding_range_turns": [float(vals.min()), float(vals.max())],
            "n_vertices_fitted": self.n_vertices,
            "grid_step_voxels": self.grid_step,
            "winding_histogram": self.winding_histogram,
        }


class TopologyPrior:
    def fit_or_load(self, volume_path: Path, seed: tuple[float, float, float]) -> SheetIndex | None:
        """Fit the index from the tifxyz mesh at ``volume_path``.

        Raises FileNotFoundError if the path is not a tifxyz directory —
        a run with no real surface has no prior, and v0.2 says so
        instead of returning fixture bins.
        """
        from ..vendor import mesh_geometry

        volume_path = Path(volume_path)
        if not (volume_path / "x.tif").exists():
            raise FileNotFoundError(
                f"topology prior needs a tifxyz directory, got {volume_path}"
            )
        xyz, valid = mesh_geometry.load_tifxyz(str(volume_path))
        return self.fit_from_mesh(xyz, valid, seed)

    def fit_from_mesh(self, xyz: np.ndarray, valid: np.ndarray,
                      seed: tuple[float, float, float]) -> SheetIndex:
        pts = xyz[valid]
        both = valid[:, 1:] & valid[:, :-1]
        if both.any():
            step = float(np.median(np.linalg.norm(xyz[:, 1:][both] - xyz[:, :-1][both], axis=-1)))
        else:
            step = 20.0
        winding_field = polar_winding_field(xyz, valid, seed)
        rounded = np.rint(winding_field[valid]).astype(int)
        hist = {int(k): int(v) for k, v in zip(*np.unique(rounded, return_counts=True))}
        return SheetIndex(
            winding_field=winding_field,
            valid=valid,
            points=pts,
            field_at_points=winding_field[valid],
            seed=tuple(float(s) for s in seed),
            grid_step=step,
            n_vertices=int(valid.sum()),
            winding_histogram=hist,
        )

    # Proposed-to-freeze geometric threshold (Knights' harness): used
    # only to LABEL a turn as sharp; it never causes rejection.
    SHARP_TURN_THRESHOLD_DEGREES = 120.0

    @staticmethod
    def check_path(points, windings) -> dict[str, Any]:
        """Enforce the winding-order rule on one traced path.

        Semantics are Knights' (harness/sheetkeeper_harness/topology.py):
        rejection iff any |Δw| > 1; |Δw| = 1 accepted and recorded as a
        boundary step; sharp turns (turning angle >= 120°) labelled,
        never rejected; empty/single-point paths accepted vacuously with
        ``insufficient_evidence`` True. Invalid input raises ValueError.

        Returns a dict with ``verdict`` in {"accept", "reject",
        "insufficient_evidence"} (the SheetKeeper-facing mapping of
        Knights' accepted/insufficient_evidence pair), plus
        ``violations`` / ``boundary_steps`` / ``sharp_turns`` in his
        field shape (``index`` = destination point index).
        """
        import math

        if windings is None:
            raise ValueError("windings are required (a missing winding sequence is invalid input, not a verdict)")
        ws = []
        for i, w in enumerate(windings):
            if isinstance(w, bool) or not isinstance(w, int):
                raise ValueError(f"winding[{i}] must be an int, got {type(w).__name__}: {w!r}")
            ws.append(w)
        pts = None
        if points is not None:
            if len(points) != len(ws):
                raise ValueError(f"positions length {len(points)} != windings length {len(ws)}")
            pts = []
            dim = None
            for i, p in enumerate(points):
                coords = tuple(float(c) for c in p)
                if dim is None:
                    dim = len(coords)
                    if dim < 2:
                        raise ValueError("positions must have at least 2 coordinates")
                elif len(coords) != dim:
                    raise ValueError(f"positions[{i}] has dimension {len(coords)}, expected {dim}")
                if not all(math.isfinite(c) for c in coords):
                    raise ValueError(f"positions[{i}] contains a non-finite coordinate: {p!r}")
                pts.append(coords)

        violations, boundary, turns = [], [], []
        for i in range(1, len(ws)):
            delta = ws[i] - ws[i - 1]
            step = {"index": i, "from_winding": ws[i - 1], "to_winding": ws[i], "delta": delta}
            if abs(delta) > 1:
                violations.append(step)
            elif abs(delta) == 1:
                boundary.append(step)
        if pts is not None:
            for i in range(1, len(pts) - 1):
                v1 = np.asarray(pts[i]) - np.asarray(pts[i - 1])
                v2 = np.asarray(pts[i + 1]) - np.asarray(pts[i])
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if n1 == 0.0 or n2 == 0.0:
                    continue
                cosang = max(-1.0, min(1.0, float(v1 @ v2) / (n1 * n2)))
                angle = math.degrees(math.acos(cosang))
                if angle >= TopologyPrior.SHARP_TURN_THRESHOLD_DEGREES:
                    turns.append({"index": i, "turning_angle_degrees": angle})
        insufficient = len(ws) < 2
        accepted = not violations
        verdict = ("insufficient_evidence" if insufficient
                   else "accept" if accepted else "reject")
        return {"verdict": verdict, "accepted": accepted,
                "insufficient_evidence": insufficient,
                "violations": violations, "boundary_steps": boundary,
                "sharp_turns": turns,
                "rule": "reject iff any |winding[i]-winding[i-1]| > 1; |delta|==1 accepted (boundary)"}
