"""Stitch the splines of a zone processed block by block into long fibers.

Every block's splines enter one catalogue, which suppresses duplicates and
joins splines that overlap across neighbouring blocks. Each chain can then be
grown from both ends by the reciprocal Expander: a gap join needs the learned
geometry score, a clear margin over the alternatives, the same choice from
the other side, no obstruction and CT at the join.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy.spatial import cKDTree

from . import overlap
from .candidates import bridge, collect
from .catalog import Catalog, point_count
from .expander import Expander
from .overlap import MIN_OVERLAP

RADIUS = 40
MIN_SCORE = .9
MIN_MARGIN = .15
MIN_LENGTH = 8.
FAMILIES = {"V": 0, "H": 1}
# A block's splines bend over their last few voxels where its border cuts a
# fiber, enough to fail the overlap and duplicate tests of the catalogue.
# Such an end is dropped where another block of the zone reads past the
# border and has its own copy of the fiber there: a spline of the same family
# within MATCH_RADIUS voxels of MATCH_SHARE of the dropped points. The end is
# kept when no other block has such a copy, and when dropping the cut ends of
# both copies would leave them less than KEEP_OVERLAP voxels of shared length.
# These tests only propose a trim: trim_zone keeps it only where the zone then
# still writes every fiber main writes. CUT_END is half the
# CLI's 32-voxel block margin.
CUT_END = 16.
MATCH_RADIUS = 3.
MATCH_SHARE = .8
SHARED_RADIUS = 2.
KEEP_OVERLAP = MIN_OVERLAP + 4.
# Two blocks' copies of one fiber lie a third of a voxel apart at the median
# where both read it (on ScrollGT's Scroll-3 cubes, all but 1% of the trim's
# joins of two fits of one hand-traced fiber lie within 0.8 voxels), but the
# catalogue joins overlapping traces up to 1.5 voxels apart. Once their bent
# ends are dropped, two distinct traces that close would join, so a trimmed
# spline joined over a median distance above JOIN_MEDIAN is restored.
JOIN_MEDIAN = .8
# Two distinct traces crossing at a shallow angle can lie within JOIN_MEDIAN at
# the median, but one lies to one side of the other at one end of their overlap
# and to the other side at the other end; two copies of one fiber keep to one
# side. A trimmed spline joined over an overlap whose ends cross by more than
# JOIN_CROSSING voxels is restored too.
JOIN_CROSSING = .7


def _length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _kept_range(absolute, low, high, reach_low, reach_high, distance):
    """First and end index of the points kept when both cut ends of a spline read
    from ``low`` to ``high`` (absolute ZYX) are dropped. An end at the zone's reach is kept."""
    cut = np.zeros(len(absolute), dtype=bool)
    outer = np.zeros(len(absolute), dtype=bool)
    for axis in range(3):
        if low[axis] > reach_low[axis]:
            cut |= absolute[:, axis] - low[axis] < distance
        else:
            outer |= absolute[:, axis] - reach_low[axis] < 2
        if high[axis] < reach_high[axis]:
            cut |= high[axis] - 1 - absolute[:, axis] < distance
        else:
            outer |= reach_high[axis] - 1 - absolute[:, axis] < 2
    kept = np.flatnonzero(~cut)
    first = 0 if not cut[0] or outer[0] else (kept[0] if len(kept) else len(absolute))
    last = len(absolute) if not cut[-1] or outer[-1] else (kept[-1] + 1 if len(kept) else 0)
    return first, last


def _shared_length(points, tree):
    """Length of the polyline ``points`` whose segments lie within SHARED_RADIUS of ``tree``'s points."""
    if len(points) < 2:
        return 0.
    near = np.isfinite(tree.query(points, distance_upper_bound=SHARED_RADIUS)[0])
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return float(steps[near[:-1] & near[1:]].sum())


def trim_cut_ends(traces: Iterable[tuple[str, np.ndarray]], low_zyx: Sequence[int], high_zyx: Sequence[int],
                  reach_low_zyx: Sequence[int], reach_high_zyx: Sequence[int],
                  neighbours: Iterable[tuple[str, np.ndarray, Sequence[int], Sequence[int]]] = (),
                  distance: float = CUT_END) -> list[tuple[str, np.ndarray]]:
    """``traces`` of a block read from ``low_zyx`` to ``high_zyx``, in block-local ZYX points, with
    the ends a border of the block bends dropped where a neighbouring block has its own copy (see
    CUT_END). ``neighbours`` are the untrimmed splines of the zone's other blocks, each as family,
    absolute ZYX points and the low and high ZYX corners of the box its block reads. The zone's
    blocks read from ``reach_low_zyx`` to ``reach_high_zyx`` together. A trimmed spline left shorter
    than MIN_LENGTH is kept whole."""
    low, high, reach_low, reach_high = (np.asarray(v, dtype=float)
                                        for v in (low_zyx, high_zyx, reach_low_zyx, reach_high_zyx))
    others = {}
    for family, points, other_low, other_high in neighbours:
        points = np.asarray(points, dtype=np.float64)
        first, last = _kept_range(points, np.asarray(other_low, float), np.asarray(other_high, float),
                                  reach_low, reach_high, distance)
        others.setdefault(family, []).append((points, points[first:last]))
    trees = {}
    for family, rows in others.items():
        owner = np.concatenate([np.full(len(p), i) for i, (p, _) in enumerate(rows)])
        trees[family] = (cKDTree(np.concatenate([p for p, _ in rows])), owner)
    result = []
    for family, line in traces:
        points = np.asarray(line, dtype=np.float64)
        absolute = points + low
        first, last = _kept_range(absolute, low, high, reach_low, reach_high, distance)
        if family not in trees or last - first < 2 or _length(points[first:last]) < MIN_LENGTH:
            result.append((family, points))
            continue
        tree, owner = trees[family]
        kept_tree = cKDTree(absolute[first:last])
        keep = []
        for dropped in (absolute[:first], absolute[last:][::-1]):
            if len(dropped) == 0:
                keep.append(False)
                continue
            dist, index = tree.query(dropped, distance_upper_bound=MATCH_RADIUS)
            hit = np.isfinite(dist)
            copy = False
            for candidate in np.unique(owner[index[hit]]):
                if np.mean(hit & (owner[np.minimum(index, len(owner) - 1)] == candidate)) < MATCH_SHARE:
                    continue
                _, other_kept = others[family][candidate]
                if len(other_kept) >= 2 and min(_shared_length(other_kept, kept_tree),
                                                _shared_length(absolute[first:last], cKDTree(other_kept))) >= KEEP_OVERLAP:
                    copy = True
                    break
            keep.append(not copy)
        start = 0 if keep[0] else first
        stop = len(points) if keep[1] else last
        result.append((family, points[start:stop]))
    return result


def _dense(points, step=.5):
    """The polyline ``points`` resampled at most ``step`` voxels apart, its vertices included."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return points
    pieces = [np.linspace(a, b, max(1, int(math.ceil(np.linalg.norm(b - a) / step))), endpoint=False)
              for a, b in zip(points[:-1], points[1:])]
    return np.concatenate([*pieces, points[-1:]])


def _uncovered(fibers, written, radius, apart=CUT_END):
    """The ``fibers`` that ``written`` does not keep: a fiber no single written fiber lies within ``radius`` voxels
    of along its whole length, and two fibers covered by one written fiber where neither reaches ``apart`` voxels
    past the other along it. A trim may join two fibers end to end; it may not absorb one into another."""
    if not written:
        return list(fibers)
    points = [_dense(f["points"]) for f in written]
    arcs = [np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]) for p in points]
    owner = np.repeat(np.arange(len(written)), [len(p) for p in points])
    everything = cKDTree(np.concatenate(points))
    trees: dict[int, cKDTree] = {}
    failed: set[int] = set()
    spans: dict[int, list[tuple[int, float, float]]] = {}
    for n, fiber in enumerate(fibers):
        line = _dense(fiber["points"])
        best = None  # the closest cover: the written fiber with the smallest largest distance
        for c in sorted({int(owner[k]) for k in everything.query_ball_point(line[0], radius)}):
            if written[c]["family"] != fiber["family"]:
                continue
            distance, index = trees.setdefault(c, cKDTree(points[c])).query(line, distance_upper_bound=radius)
            if np.isfinite(distance).all() and (best is None or distance.max() < best[0]):
                along = arcs[c][index]
                best = (float(distance.max()), c, float(along.min()), float(along.max()))
        if best is None:
            failed.add(n)
        else:
            spans.setdefault(best[1], []).append((n, best[2], best[3]))
    for rows in spans.values():
        for k, (a, a0, a1) in enumerate(rows):
            for b, b0, b1 in rows[k + 1:]:
                if (a0 <= b0 + apart and a1 >= b1 - apart) or (b0 <= a0 + apart and b1 >= a1 - apart):
                    failed.update((a, b))
    return [fiber for n, fiber in enumerate(fibers) if n in failed]


def _crossing(a, b, match):
    """How far the traces ``a`` and ``b`` cross over the overlap ``match`` (overlap.compare(a, b)) joins them by: the
    smaller of ``b``'s mean offsets from ``a`` over the first and the last four voxels of the overlap where the two
    point to opposite sides, else 0. ``a`` is sampled every voxel."""
    a, sa = overlap._curve(np.asarray(a, dtype=np.float64)[::-1] if match["flipA"] else a)
    b, sb = overlap._curve(np.asarray(b, dtype=np.float64)[::-1] if match["flipB"] else b)
    at = np.r_[np.arange(match["metrics"]["uniquePrefixA"], sa[-1], 1.), sa[-1]]
    points = overlap._at(a, sa, at)
    offset = overlap._at(b, sb, overlap._project(points, b, sb)[1]) - points
    first, last = offset[at - at[0] <= 4.].mean(axis=0), offset[at >= sa[-1] - 4.].mean(axis=0)
    return float(min(np.linalg.norm(first), np.linalg.norm(last))) if first @ last < 0 else 0.


def _distant_joins(catalog, names, changed):
    """The trimmed splines, as (block, index) of ``changed``, that ``catalog`` joins by an overlap whose median
    distance exceeds JOIN_MEDIAN or whose ends cross by more than JOIN_CROSSING (_crossing). ``names`` gives each
    block's index by its name."""
    found = set()
    for info, a, job_a, index_a, b, job_b, index_b in catalog.db.execute(
            "SELECT c.info, l.a, sa.job_id, sa.source_index, l.b, sb.job_id, sb.source_index FROM links l "
            "JOIN candidates c ON c.id = l.id JOIN sources sa ON sa.id = l.a JOIN sources sb ON sb.id = l.b "
            "WHERE c.kind = 'overlap'"):
        keys = [key for key in ((names[job_a], index_a), (names[job_b], index_b)) if key in changed]
        match = json.loads(info)
        if keys and (match["metrics"]["medianDistance"] > JOIN_MEDIAN or _crossing(
                catalog.source(a)["geometry"], catalog.source(b)["geometry"], match) > JOIN_CROSSING):
            found.update(keys)
    return found


def trim_zone(root, blocks, reach_xyz, writes, main, radius=MATCH_RADIUS, rounds=4):
    """The fibers the CLI writes from the zone's ``blocks`` with the cut ends trimmed, or None where no trim is kept.

    ``blocks`` are Stitcher.add_block's arguments with every block's splines as fitted, and ``reach_xyz`` the
    (low, high) corners of the box the zone's blocks read together. Each block's cut ends are trimmed against
    its neighbours' splines (trim_cut_ends), and the zone is stitched with all the trims at once, since the two
    copies of a fiber bent at a border join only when both are trimmed. ``writes`` gives the fibers the CLI
    finally writes from a Stitcher (after any extension and the cleanup), ``main`` those it writes from the
    untrimmed splines. The trims stand only if every fiber of ``main`` is kept (_uncovered): each lies within
    ``radius`` voxels of a single written fiber, and no written fiber holds two of them one inside the other, so
    that none is lost, shortened, split or absorbed, whatever the catalogue or the extension then joins.
    Otherwise the trimmed splines near a fiber that fails are restored and the zone is stitched again; after
    ``rounds`` attempts every trim is dropped. Each time the zone is stitched, a trimmed spline the catalogue
    joins by an overlap more than JOIN_MEDIAN voxels away at the median, or whose ends cross by more than
    JOIN_CROSSING voxels, is first restored and the zone stitched again.
    """
    boxes = [(np.asarray(low, dtype=int), np.asarray(low, dtype=int) + np.asarray(size, dtype=int))
             for _, low, size, _, _ in blocks]
    meets = [[j for j, (lo2, hi2) in enumerate(boxes) if j != i and np.all(lo2 < hi) and np.all(lo < hi2)]
             for i, (lo, hi) in enumerate(boxes)]
    reach_low, reach_high = (np.asarray(v, dtype=int)[::-1] for v in reach_xyz)
    fitted = [list(traces) for _, _, _, traces, _ in blocks]
    traces = []
    for i, (low, high) in enumerate(boxes):
        neighbours = [(family, np.asarray(points) + boxes[j][0][::-1], boxes[j][0][::-1], boxes[j][1][::-1])
                      for j in meets[i] for family, points in fitted[j]]
        traces.append(trim_cut_ends(fitted[i], low[::-1], high[::-1], reach_low, reach_high, neighbours))
    changed = [(i, k) for i in range(len(blocks)) for k, ((_, a), (_, b)) in enumerate(zip(fitted[i], traces[i]))
               if len(a) != len(b)]
    names = {name: i for i, (name, *_rest) in enumerate(blocks)}
    built = 0
    for _ in range(rounds):
        written = None
        while written is None:
            if not changed:
                return None
            stitcher = Stitcher(Path(root) / f"trim-{built}")
            built += 1
            try:
                for (name, low, size, _, core), held in zip(blocks, traces):
                    stitcher.add_block(name, low, size, held, core)
                distant = _distant_joins(stitcher.catalog, names, set(changed))
                if not distant:
                    written = writes(stitcher)
            finally:
                stitcher.close()
            for i, k in distant:
                traces[i][k] = fitted[i][k]
            changed = [c for c in changed if c not in distant]
        failed = _uncovered(main, written, radius)
        if not failed:
            return written
        near = cKDTree(np.concatenate([_dense(f["points"]) for f in failed]))
        blamed = [(i, k) for i, k in changed if np.isfinite(near.query(
            np.asarray(fitted[i][k][1], dtype=np.float64)[:, ::-1] + boxes[i][0], distance_upper_bound=radius)[0]).any()]
        for i, k in blamed or changed:
            traces[i][k] = fitted[i][k]
        changed = [c for c in changed if c not in set(blamed or changed)]
    return None


class _Frozen:
    """Read access to a catalogue that no longer changes, decoding each chain and source once."""

    def __init__(self, catalog):
        self.catalog, self.db = catalog, catalog.db
        self.curves, self.sources = {}, {}

    def get_curve(self, chain_id, include_provenance=False):
        key = int(chain_id)
        if key not in self.curves:
            curve = self.catalog.get_curve(key, include_provenance=False)
            if curve is not None:
                # float32 holds the catalogue's coordinates exactly, at a quarter of the memory of lists.
                curve['points'] = np.asarray(curve['points'], dtype=np.float32)
            self.curves[key] = curve
        return self.curves[key]

    def source(self, sid):
        key = int(sid)
        if key not in self.sources:
            self.sources[key] = self.catalog.source(key)
        return self.sources[key]


class Stitcher:
    def __init__(self, root, check: Callable[[], None] = lambda: None):
        self.catalog = Catalog(root)
        self.check = check
        self.short = []

    def close(self):
        self.catalog.close()

    def add_block(self, name: str, origin_xyz: Sequence[int], size_xyz: Sequence[int],
                  traces: Iterable[tuple[str, np.ndarray]], core: tuple[np.ndarray, np.ndarray]):
        """``traces`` are ``(family, zyx points)`` local to the block.

        Splines too short for the catalogue are kept as they are when their
        middle lies in ``core``, the part of the zone this block owns.
        """
        self.check()
        origin = np.asarray(origin_xyz, dtype=float)
        curves = []
        for family, line in traces:
            local = np.asarray(line, dtype=np.float64)[:, ::-1]
            length = _length(local)
            curves.append((FAMILIES[family], local, point_count(length)))
            if point_count(length) < 5 and length >= MIN_LENGTH:
                middle = local[len(local)//2]+origin
                if np.all(middle >= core[0]) and np.all(middle < core[1]):
                    self.short.append(dict(family=FAMILIES[family], points=local+origin, gaps=[]))
        return self.catalog.ingest(name, origin_xyz, tuple(size_xyz)[::-1], curves)

    def chain_ids(self):
        return [int(r[0]) for r in self.catalog.db.execute('SELECT id FROM chains ORDER BY length DESC,id')]

    def chains(self):
        """The current catalogue chains: blocks joined where they overlap."""
        for cid in self.chain_ids():
            curve = self.catalog.get_curve(cid, include_provenance=False)
            points = np.asarray(curve['points'], float)
            yield dict(family=int(curve['family']), points=points, gaps=_gap_ranges(curve, points))

    def stitched(self):
        """Every fiber without extension: the catalogue chains and the short splines kept aside."""
        return list(self.chains()) + [dict(s, gaps=[]) for s in self.short]

    def expand(self, score, measure, progress: Callable[[int, int], None] | None = None):
        """Grow every chain, longest first; a chain joined into another is not grown again."""
        cat = _Frozen(self.catalog)
        identities = self.chain_ids()
        fetched, scored = {}, {}

        def fetch(cid, end):
            # The catalogue no longer changes, so a neighbourhood read serves every walk.
            key = (int(cid), int(end))
            if key not in fetched:
                fetched[key] = collect(cat, cid, end, RADIUS, self.check)
            return fetched[key]

        def score_once(proposals, row):
            # Proposals stay alive in ``fetched``, so their identities are stable keys.
            key = tuple(map(id, proposals))
            if key not in scored:
                scored[key] = score(proposals, row)
            return scored[key]

        completed, claimed = [], set()
        for position, identity in enumerate(identities):
            self.check()
            if progress:
                progress(position, len(identities))
            if identity in claimed:
                continue
            seed = cat.get_curve(identity, include_provenance=False)
            engine = Expander(seed, fetch, score_once, self.check, bridge, minimum=MIN_SCORE, margin=MIN_MARGIN,
                              measure=measure, max_seconds=math.inf, max_links=math.inf, max_points=math.inf)
            engine.run()
            result = engine.result()
            if set(result['curveIds']) & claimed:
                # Keep competing claims; never hide them to force a join.
                curve, accepted, stops = seed, {identity}, {'both': {'code': 'claimed'}}
            else:
                curve, accepted, stops = engine.ribbon_curve(result), set(result['curveIds']), result['stops']
            claimed.update(accepted)
            points = np.asarray(curve['points'], float)
            if _length(points) >= MIN_LENGTH:
                completed.append(dict(family=int(curve['family']), points=points, gaps=_gap_ranges(curve, points),
                                      stops=stops, chains=sorted(accepted)))
        if progress:
            progress(len(identities), len(identities))
        return completed + [dict(s, gaps=[], stops={}, chains=[]) for s in self.short]


def _gap_ranges(curve, points):
    """Point index ranges of the inferred gap bridges."""
    tree = cKDTree(points)
    ranges = []
    for gap in curve.get('gaps', []):
        if gap.get('kind') == 'gap' and len(gap.get('points', [])) >= 2:
            ranges.append(sorted(map(int, tree.query(np.asarray(gap['points'])[[0, -1]])[1])))
    return ranges
