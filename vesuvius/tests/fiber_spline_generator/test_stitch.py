import numpy as np
import pytest

from vesuvius.fiber_spline_generator.cleanup import clean
from vesuvius.fiber_spline_generator.cli import GAP_MODEL
from vesuvius.fiber_spline_generator.extend.ct_support import CTSupport
from vesuvius.fiber_spline_generator.extend.gap_model import Predictor, geometry_features
from vesuvius.fiber_spline_generator.extend.stitch import Stitcher, trim_cut_ends, trim_zone

SHAPE_XYZ = (320, 96, 96)


def line(x0, x1, y=48.0, z=48.0):
    """ZYX points of a straight vertical-family spline along x."""
    x = np.arange(x0, x1 + 0.25, 0.5)
    return np.stack([np.full_like(x, z), np.full_like(x, y), x], axis=1)


def scorer():
    model = Predictor(GAP_MODEL)
    return lambda proposals, row: model.score(np.stack([
        geometry_features(p["a"], p["b"], p["context"], family=row["family"], voxel_microns=8.64) for p in proposals]))


def measure_with(ct):
    support = CTSupport(lambda low, high: ct[low[2]:high[2], low[1]:high[1], low[0]:high[0]], SHAPE_XYZ)

    def measure(a, b):
        return {"state": "available" if support.features(a, b)["valid"] else "unavailable"}
    return measure


def confident(proposals, row):
    return np.full(len(proposals), 0.95)


def whole(tmp_path, traces, ct, score=None):
    stitcher = Stitcher(tmp_path)
    try:
        stitcher.add_block("block-0", [0, 0, 0], list(SHAPE_XYZ), traces, (np.zeros(3), np.asarray(SHAPE_XYZ)))
        return stitcher.expand(score or scorer(), measure_with(ct))
    finally:
        stitcher.close()


def test_overlapping_splines_of_neighbouring_blocks_become_one_fiber(tmp_path):
    stitcher = Stitcher(tmp_path)
    try:
        # Block 0 owns x < 160, block 1 x >= 160; each sees 32 voxels past the border.
        stitcher.add_block("block-0", [0, 0, 0], [192, 96, 96], [("V", line(20, 190))], (np.zeros(3), np.array([160, 96, 96])))
        stitcher.add_block("block-1", [128, 0, 0], [192, 96, 96], [("V", line(1, 170))], (np.array([160, 0, 0]), np.array([320, 96, 96])))
        fibers = list(stitcher.chains())
    finally:
        stitcher.close()
    assert len(fibers) == 1
    points = fibers[0]["points"]
    assert np.isclose(points[:, 0].min(), 20) and np.isclose(points[:, 0].max(), 298)
    assert np.abs(points[:, 1:] - 48).max() < 1e-3


def test_splines_meeting_at_a_shared_end_point_become_one_fiber(tmp_path):
    stitcher = Stitcher(tmp_path)
    try:
        stitcher.add_block("block-0", [0, 0, 0], list(SHAPE_XYZ), [("V", line(10, 60)), ("V", line(60, 130))],
                           (np.zeros(3), np.asarray(SHAPE_XYZ)))
        fibers = list(stitcher.chains())
    finally:
        stitcher.close()
    assert len(fibers) == 1
    assert np.isclose(fibers[0]["points"][:, 0].min(), 10) and np.isclose(fibers[0]["points"][:, 0].max(), 130)


def chains(tmp_path, traces):
    stitcher = Stitcher(tmp_path)
    try:
        stitcher.add_block("block-0", [0, 0, 0], list(SHAPE_XYZ), traces, (np.zeros(3), np.asarray(SHAPE_XYZ)))
        return list(stitcher.chains())
    finally:
        stitcher.close()


def test_a_join_at_a_shared_end_point_is_cut_when_it_turns_too_sharply(tmp_path):
    bent = line(60, 130)
    bent[:, 1] += (bent[:, 2] - 60) * np.tan(np.deg2rad(10))
    fibers = chains(tmp_path, [("V", line(10, 60)), ("V", bent)])
    assert len(fibers) == 1 and len(clean(fibers, 5, 0)) == 2


def test_overlapping_tips_are_not_joined_backwards(tmp_path):
    assert len(chains(tmp_path, [("V", line(10, 130)), ("V", line(129.875, 250))])) == 2


def hooked(points, x, offset=1.6, over=4.):
    """``points`` bent sideways over their last ``over`` voxels before ``x``, as a block border bends a spline."""
    bent = points.copy()
    bent[:, 1] += offset * np.clip(1 - np.abs(bent[:, 2] - x) / over, 0, None) ** 2
    return bent


# Two blocks of a zone filling the 320-voxel volume along x: block 0 owns x < 160 and reads x 0..192, block 1 owns
# x >= 160 and reads x 128..320. Each block's splines are block-local ZYX; neighbours are absolute.
READS = {"block-0": ((0, 0, 0), (96, 96, 192)), "block-1": ((0, 0, 128), (96, 96, 320))}
REACH = ((0, 0, 0), (96, 96, 320))


def trimmed(name, spline, other_name, other_spline, reads=READS, reach=REACH):
    """``spline`` (absolute ZYX) of block ``name``, trimmed against ``other_spline`` of the other block."""
    low, high = reads[name]
    other_low, other_high = reads[other_name]
    (family, kept), = trim_cut_ends([("V", spline - np.asarray(low))], low, high, *reach,
                                    [("V", other_spline, other_low, other_high)])
    return kept + np.asarray(low)


def stitch(tmp_path, block0, block1):
    stitcher = Stitcher(tmp_path)
    try:
        stitcher.add_block("block-0", [0, 0, 0], [192, 96, 96], [("V", block0)], (np.zeros(3), np.array([160, 96, 96])))
        stitcher.add_block("block-1", [128, 0, 0], [192, 96, 96], [("V", block1 - [0, 0, 128])],
                           (np.array([160, 0, 0]), np.array([320, 96, 96])))
        return list(stitcher.chains())
    finally:
        stitcher.close()


def test_a_fiber_bent_at_both_block_borders_becomes_one_fiber_once_the_cut_ends_are_trimmed(tmp_path):
    a, b = hooked(line(20, 191), 191), hooked(line(129, 298), 129)
    assert len(stitch(tmp_path / "main", a, b)) == 2
    a2, b2 = trimmed("block-0", a, "block-1", b), trimmed("block-1", b, "block-0", a)
    assert np.isclose(a2[:, 2].max(), 175) and np.isclose(b2[:, 2].min(), 144)
    fibers = stitch(tmp_path / "trimmed", a2, b2)
    assert len(fibers) == 1
    assert np.isclose(fibers[0]["points"][:, 0].min(), 20) and np.isclose(fibers[0]["points"][:, 0].max(), 298)


def test_an_end_is_kept_when_trimming_would_leave_the_copies_too_little_overlap(tmp_path):
    # Block 1's copy starts late, at x 160: untrimmed, the copies share 28 voxels and join, as on main. Trimming
    # block 0's end at x 176 would leave them 15.5, under the catalogue's 24, so the end is kept.
    a, b = line(20, 188), line(160, 298)
    assert np.array_equal(trimmed("block-0", a, "block-1", b), a)
    assert np.array_equal(trimmed("block-1", b, "block-0", a), b)
    assert len(stitch(tmp_path, a, b)) == 1


def test_an_end_no_neighbouring_block_detects_is_kept():
    # Only block 0 sees this fiber's end in the cut band: block 1's spline runs 20 voxels away.
    a, elsewhere = line(20, 190), line(130, 298, y=68.0)
    assert np.array_equal(trimmed("block-0", a, "block-1", elsewhere), a)
    # A trace lying wholly in the cut band, along the block face, is kept whatever the neighbour holds.
    along = np.stack([np.full(125, 48.0), np.linspace(-0.5, 61.5, 125) + 17, np.full(125, 185.0)], axis=1)
    assert np.array_equal(trimmed("block-0", along, "block-1", line(130, 298)), along)


# Two default 512-voxel blocks of a 1024-voxel zone: block 0 owns x < 512 and reads x 0..544, block 1 owns x >= 512
# and reads x 480..1024.
DEFAULT_READS = {"block-0": ((0, 0, 0), (160, 160, 544)), "block-1": ((0, 0, 480), (160, 160, 1024))}
DEFAULT_REACH = ((0, 0, 0), (160, 160, 1024))


def test_main_s_join_at_the_default_block_size_is_kept(tmp_path):
    # Main joins the copies at x 100..537 and 507..770. Trimming block 0's end would leave them 19.5 voxels of overlap.
    a, b = line(100, 537), line(507, 770)
    assert np.array_equal(trimmed("block-0", a, "block-1", b, DEFAULT_READS, DEFAULT_REACH), a)
    assert np.array_equal(trimmed("block-1", b, "block-0", a, DEFAULT_READS, DEFAULT_REACH), b)
    stitcher = Stitcher(tmp_path)
    try:
        stitcher.add_block("block-0", [0, 0, 0], [544, 160, 160], [("V", a)], (np.zeros(3), np.array([512, 160, 160])))
        stitcher.add_block("block-1", [480, 0, 0], [544, 160, 160], [("V", b - [0, 0, 480])],
                           (np.array([512, 0, 0]), np.array([1024, 160, 160])))
        assert len(list(stitcher.chains())) == 1
    finally:
        stitcher.close()


def test_a_trace_only_one_block_detects_along_its_face_is_kept():
    # Block 0 alone predicts a 125-voxel trace parallel to its face at x 535; block 1's nearest spline is far away.
    along = np.stack([np.full(251, 48.0), np.linspace(10, 135, 251), np.full(251, 535.0)], axis=1)
    kept = trimmed("block-0", along, "block-1", line(600, 900), DEFAULT_READS, DEFAULT_REACH)
    assert np.array_equal(kept, along)


def test_only_ends_cut_by_a_border_another_block_reads_past_are_trimmed():
    # Block 1's low x end has block 0's copy beside it: trimmed. Its high x end lies at the volume's border: kept.
    b = trimmed("block-1", line(129, 319), "block-0", line(20, 191))
    assert np.isclose(b[:, 2].min(), 144) and np.isclose(b[:, 2].max(), 319)
    # A one-block zone at x 64..192 of a 320-voxel volume reads x 32..224: no other block reads past either border.
    low, high = (0, 0, 32), (96, 96, 224)
    (_, kept), = trim_cut_ends([("V", line(1, 191))], low, high, reach_low_zyx=low, reach_high_zyx=high)
    assert np.array_equal(kept, line(1, 191))


def test_a_short_aligned_gap_is_joined_by_the_catalogue(tmp_path):
    fibers = whole(tmp_path, [("V", line(10, 130)), ("V", line(146, 290))], np.zeros(SHAPE_XYZ[::-1], np.uint8))
    assert len(fibers) == 1 and fibers[0]["gaps"] == [[240, 241]]
    assert np.isclose(fibers[0]["points"][:, 0].min(), 10) and np.isclose(fibers[0]["points"][:, 0].max(), 290)


def test_a_longer_gap_is_joined_only_with_ct_at_the_join(tmp_path):
    # 36 voxels: beyond the catalogue's gaps, the Expander decides.
    traces = [("V", line(10, 130)), ("V", line(166, 290))]
    joined = whole(tmp_path / "ct", traces, np.full(SHAPE_XYZ[::-1], 100, np.uint8), confident)
    assert len(joined) == 1 and len(joined[0]["chains"]) == 2 and joined[0]["gaps"]
    points = joined[0]["points"]
    assert np.isclose(points[:, 0].min(), 10) and np.isclose(points[:, 0].max(), 290)
    unmeasured = whole(tmp_path / "empty", traces, np.zeros(SHAPE_XYZ[::-1], np.uint8), confident)
    assert len(unmeasured) == 2
    assert {f["stops"]["0"]["code"] for f in unmeasured} | {f["stops"]["1"]["code"] for f in unmeasured} >= {"ct_unavailable"}


def test_diverging_splines_are_not_joined(tmp_path):
    turned = line(166, 290)
    turned[:, 1] = 48 + (turned[:, 2] - 166)  # 45 degrees away from the first spline
    turned = turned[turned[:, 1] < 95]
    fibers = whole(tmp_path, [("V", line(10, 130)), ("V", turned)], np.full(SHAPE_XYZ[::-1], 100, np.uint8))
    assert len(fibers) == 2


def test_short_splines_are_kept_once_by_the_block_owning_them(tmp_path):
    stitcher = Stitcher(tmp_path)
    try:
        short = [("H", line(150, 162))]
        stitcher.add_block("block-0", [0, 0, 0], [192, 96, 96], short, (np.zeros(3), np.array([160, 96, 96])))
        stitcher.add_block("block-1", [128, 0, 0], [192, 96, 96], [("H", line(22, 34))], (np.array([160, 0, 0]), np.array([320, 96, 96])))
        fibers = stitcher.expand(scorer(), lambda a, b: {"state": "available"})
    finally:
        stitcher.close()
    assert len(fibers) == 1 and fibers[0]["family"] == 1


# The review's cases (villa #2711): zones of default 512-voxel blocks whose fitted splines main stitches into
# fibers that the trim must not lose, shorten or split.
def straight(x, y, z):
    """ZYX points of a straight spline: the one coordinate given as a (start, stop) range runs at 0.5-voxel steps."""
    ranged = {name: v for name, v in (("x", x), ("y", y), ("z", z)) if isinstance(v, tuple)}
    (name, (start, stop)), = ranged.items()
    values = np.arange(start, stop + 0.25, 0.5)
    at = {"x": x, "y": y, "z": z, name: values}
    return np.stack([np.broadcast_to(np.asarray(at[k], float), values.shape) for k in "zyx"], axis=1)


def zone(tmp_path, owned_xyz, fitted, shape_xyz, trim=True, extend=None):
    """The fibers the CLI writes for a zone filling a volume of ``shape_xyz``: the blocks ``owned_xyz`` (origin,
    size) with their fitted ``(family, absolute ZYX)`` splines, cut ends trimmed or not, stitched, extended by
    ``extend`` (written fibers to written fibers) where given, and cleaned at the default join angle and length."""
    from vesuvius.fiber_spline_generator.cli import BLOCK_MARGIN, DEFAULT_MAX_JOIN_ANGLE, DEFAULT_MIN_LENGTH

    shape = np.asarray(shape_xyz)
    boxes = [(np.maximum(np.asarray(o) - BLOCK_MARGIN, 0), np.minimum(np.asarray(o) + np.asarray(s) + BLOCK_MARGIN, shape))
             for o, s in owned_xyz]
    blocks = [(f"block-{i}", low.tolist(), (high - low).tolist(), [(family, points - low[::-1]) for family, points in fitted[i]],
               (np.asarray(o), np.asarray(o) + np.asarray(s))) for i, ((o, s), (low, high)) in enumerate(zip(owned_xyz, boxes))]

    def writes(stitcher):
        traces = stitcher.stitched()
        return clean(extend(traces) if extend else traces, DEFAULT_MAX_JOIN_ANGLE, DEFAULT_MIN_LENGTH)

    stitcher = Stitcher(tmp_path / "main")
    try:
        for block in blocks:
            stitcher.add_block(*block)
        main = writes(stitcher)
    finally:
        stitcher.close()
    if not trim:
        return main
    trimmed = trim_zone(tmp_path / "trim", blocks, (np.zeros(3), shape), writes, main)
    return main if trimmed is None else trimmed


def uncovered(main, trimmed, radius=3., apart=16.):
    """The fibers of ``main`` the ``trimmed`` output does not keep, measured apart from trim_zone's own check.

    A main fiber is covered by a trimmed fiber when every point of it (its segments sampled every 0.25 voxels) lies
    within ``radius`` voxels of the trimmed polyline. It is lost when no single trimmed fiber covers it, and two main
    fibers are absorbed when the same trimmed fiber covers both and neither reaches ``apart`` voxels past the other
    along it: a trim may join fibers end to end, never fold one into another."""
    def sampled(points):
        points = np.asarray(points, float)
        return np.concatenate([np.linspace(a, b, 1 + int(np.ceil(np.linalg.norm(b - a) / .25))) for a, b in zip(points[:-1], points[1:])])

    def nearest(p, points):
        """Distance from p to the polyline, and the arc length along it of the nearest point."""
        a, b = np.asarray(points[:-1], float), np.asarray(points[1:], float)
        steps = np.linalg.norm(b - a, axis=1)
        t = np.clip(np.einsum("ij,ij->i", p - a, b - a) / np.maximum(steps ** 2, 1e-12), 0, 1)
        d = np.linalg.norm(a + t[:, None] * (b - a) - p, axis=1)
        k = int(np.argmin(d))
        return d[k], float(np.concatenate([[0.], np.cumsum(steps)])[k] + t[k] * steps[k])

    lost, spans = [], {}
    for n, f in enumerate(main):
        covers = []  # (largest distance, trimmed fiber, span along it) of every trimmed fiber covering f
        for j, t in enumerate(trimmed):
            if t["family"] != f["family"]:
                continue
            found = [nearest(p, t["points"]) for p in sampled(f["points"])]
            if max(d for d, _ in found) <= radius:
                covers.append((max(d for d, _ in found), j, min(s for _, s in found), max(s for _, s in found)))
        if not covers:
            lost.append(n)
            continue
        _, j, s0, s1 = min(covers)  # each main fiber belongs to its closest cover
        spans.setdefault(j, []).append((n, s0, s1))
    absorbed = set()
    for rows in spans.values():
        for k, (a, a0, a1) in enumerate(rows):
            for b, b0, b1 in rows[k + 1:]:
                if (a0 <= b0 + apart and a1 >= b1 - apart) or (b0 <= a0 + apart and b1 >= a1 - apart):
                    absorbed.update((a, b))
    return [f for n, f in enumerate(main) if n in set(lost) | absorbed]


TWO_BLOCKS = [((0, 0, 0), (512, 160, 160)), ((512, 0, 0), (512, 160, 160))]
FOUR_BLOCKS = [((x, y, 0), (512, 512, 160)) for y in (0, 512) for x in (0, 512)]
REVIEW_CASES = {
    # The trim makes two overlaps admissible at block 0's tip; the catalogue selects neither, and cleanup drops
    # the 98.5, 91 and 44-voxel pieces. Main writes one fiber over x 428..588.
    "two contenders at one tip": (TWO_BLOCKS, (1024, 160, 160), [
        [("V", straight((428, 537), 48, 12))],
        [("V", straight((497, 588), 49, 13)), ("V", straight((483, 540), 47, 12))]]),
    # The same conflict at block 1's tip, with the two contenders in block 0.
    "two contenders at the other tip": (TWO_BLOCKS, (1024, 160, 160), [
        [("V", straight((436, 527), 49, 13)), ("V", straight((484, 541), 47, 12))],
        [("V", straight((487, 596), 48, 12))]]),
    # Cut back to x 526.5, block 0's trace shares 19.5 voxels with its continuation, under the catalogue's 24,
    # and joins the shorter trace instead: the fiber ends at x 538, not 596.
    "a shorter continuation replaces the original": (TWO_BLOCKS, (1024, 160, 160), [
        [("V", straight((428, 537), 48, 12))],
        [("V", straight((507, 596), 49, 13)), ("V", straight((497, 538), 47, 12))]]),
    # Two blocks below the y border both fit the 107-voxel trace and both drop its tail past y 527: 97 voxels are
    # left, under the 100 cleanup keeps.
    "two blocks trim the same tail": (FOUR_BLOCKS, (1024, 1024, 160), [
        [("V", straight(512, (430, 537), 12))], [("V", straight(512, (430, 537), 12))], [], []]),
    # 1.75 voxels beside block 0's trace, block 1's passes the trim's proximity test and fails the catalogue's
    # overlap test: the only trace long enough to write is cut to 99 voxels.
    "a neighbour too far to join": (TWO_BLOCKS, (1024, 160, 160), [
        [("V", straight((428, 537), 48, 12))],
        [("V", straight((497, 560), 49.75, 12))]]),
    # Block 1's spline keeps its bent start, which fails the overlap test: block 0's trace, cut to 98.5 voxels,
    # joins nothing and is dropped. Main writes both.
    "a neighbour with a bent start": (TWO_BLOCKS, (1024, 160, 160), [
        [("V", straight((429, 537), 48, 12))],
        [("V", hooked(straight((497, 640), 48, 12), 497))]]),
    # The review of c8c642293: two blocks fit the trace at x 512, z 60, and block 0 also fits a distinct trace at x 510,
    # z 62, 2.83 voxels away over the same y range. Main collapses the two copies and keeps both traces. Cut below
    # the 100 cleanup keeps, the x-512 trace was dropped, and the other counted as its cover.
    "a distinct trace beside the copies": (FOUR_BLOCKS, (1024, 1024, 160), [
        [("V", straight(512, (430, 537), 60)), ("V", straight(510, (430, 537), 62))],
        [("V", straight(512, (430, 537), 60))], [], []]),
}


def test_main_writes_a_fiber_in_every_review_case(tmp_path):
    for name, (owned, shape, fitted) in REVIEW_CASES.items():
        main = zone(tmp_path / name / "main", owned, fitted, shape, trim=False)
        assert main, name


@pytest.mark.parametrize("name", sorted(REVIEW_CASES))
def test_the_trim_keeps_every_fiber_main_writes(tmp_path, name):
    owned, shape, fitted = REVIEW_CASES[name]
    main = zone(tmp_path / "main", owned, fitted, shape, trim=False)
    trimmed = zone(tmp_path / "trimmed", owned, fitted, shape)
    assert not uncovered(main, trimmed), [(f["points"][0].round(1), f["points"][-1].round(1)) for f in uncovered(main, trimmed)]


def test_main_writes_both_distinct_traces_and_so_does_the_trim(tmp_path):
    owned, shape, fitted = REVIEW_CASES["a distinct trace beside the copies"]
    main = zone(tmp_path / "main", owned, fitted, shape, trim=False)
    trimmed = zone(tmp_path / "trimmed", owned, fitted, shape)
    assert len(main) == 2 and len(trimmed) == 2


def test_the_absorption_check_is_what_keeps_the_distinct_trace(tmp_path, monkeypatch):
    # With a written fiber allowed to cover two of main's one inside the other, the case loses a trace.
    from vesuvius.fiber_spline_generator.extend import stitch

    real = stitch._uncovered
    monkeypatch.setattr(stitch, "_uncovered", lambda fibers, written, radius: real(fibers, written, radius, apart=-np.inf))
    owned, shape, fitted = REVIEW_CASES["a distinct trace beside the copies"]
    main = zone(tmp_path / "main", owned, fitted, shape, trim=False)
    trimmed = zone(tmp_path / "trimmed", owned, fitted, shape)
    assert len(trimmed) == 1 and uncovered(main, trimmed)


def test_a_trace_that_diverges_late_does_not_cover_its_neighbour_at_the_128_voxel_block_size(tmp_path, monkeypatch):
    # The review of c8c642293 at VC3D's 128-voxel blocks: blocks 0 and 5 fit a straight trace at x = z = 128 over
    # y 48..150; block 1 fits a longer one on the same course from y 20 that drifts away in x past y 116, within 3
    # voxels of the first all along it. Trimmed below 100 voxels, the first was dropped and the longer trace counted
    # as its cover.
    owned = [((x, y, z), (128, 128, 128)) for z in (0, 128) for y in (0, 128) for x in (0, 128)]
    copy = straight(128, (48, 150), 128)
    longer = straight(128, (20, 158), 128)
    longer[:, 2] += .03 * np.clip(longer[:, 1] - 116, 0, None)
    fitted = [[("V", copy)], [("V", longer)], [], [], [], [("V", copy)], [], []]
    main = zone(tmp_path / "main", owned, fitted, (256, 256, 256), trim=False)
    assert len(main) == 2
    trimmed = zone(tmp_path / "trimmed", owned, fitted, (256, 256, 256))
    assert len(trimmed) == 2 and not uncovered(main, trimmed)

    from vesuvius.fiber_spline_generator.extend import stitch

    real = stitch._uncovered
    monkeypatch.setattr(stitch, "_uncovered", lambda fibers, written, radius: real(fibers, written, radius, apart=-np.inf))
    assert len(zone(tmp_path / "absorbing", owned, fitted, (256, 256, 256))) == 1


def _overlap_extension(traces, minimum=24., lateral=2.):
    """A stand-in for the CLI's --extend: joins two straight x-running traces of a family that overlap end to end by
    at least ``minimum`` voxels within ``lateral`` voxels of each other, as the continuation step requires 24."""
    traces = [dict(t, points=np.asarray(t["points"], float)) for t in traces]
    joined = True
    while joined:
        joined = False
        for i, a in enumerate(traces):
            for j, b in enumerate(traces):
                if i == j or a["family"] != b["family"]:
                    continue
                pa, pb = a["points"], b["points"]
                if not (pa[0, 0] < pb[0, 0] < pa[-1, 0] < pb[-1, 0]):
                    continue
                if pa[-1, 0] - pb[0, 0] < minimum or np.abs(pa[-1, 1:] - pb[np.argmin(np.abs(pb[:, 0] - pa[-1, 0])), 1:]).max() > lateral:
                    continue
                merged = dict(a, points=np.concatenate([pa[pa[:, 0] < pb[0, 0]], pb]))
                traces = [t for k, t in enumerate(traces) if k not in (i, j)] + [merged]
                joined = True
                break
            if joined:
                break
    return traces


def test_the_trim_keeps_a_continuation_the_extension_makes(tmp_path):
    # The review of c8c642293, with --extend: blocks 0 and 2 fit the same trace over x 445..537, bent where block 0's
    # reach ends; block 1 fits its continuation over x 504..700. The extension joins their 33-voxel overlap; trimmed
    # back to x 527 the overlap is 23 voxels, under its 24, and the 82-voxel upstream piece is cleaned away.
    upstream = hooked(straight((445, 537), 512, 60), 537)
    fitted = [[("V", upstream)], [("V", straight((504, 700), 512.5, 60.5))], [("V", upstream)], []]
    main = zone(tmp_path / "main", FOUR_BLOCKS, fitted, (1024, 1024, 160), trim=False, extend=_overlap_extension)
    assert [(round(f["points"][:, 0].min()), round(f["points"][:, 0].max())) for f in main] == [(445, 700)]
    trimmed = zone(tmp_path / "trimmed", FOUR_BLOCKS, fitted, (1024, 1024, 160), extend=_overlap_extension)
    assert not uncovered(main, trimmed)
    assert [(round(f["points"][:, 0].min()), round(f["points"][:, 0].max())) for f in trimmed] == [(445, 700)]

    # Checked before the extension, as the previous revision did, the trim is kept and the continuation is lost.
    from vesuvius.fiber_spline_generator.cli import BLOCK_MARGIN, DEFAULT_MAX_JOIN_ANGLE, DEFAULT_MIN_LENGTH

    shape = np.asarray((1024, 1024, 160))
    boxes = [(np.maximum(np.asarray(o) - BLOCK_MARGIN, 0), np.minimum(np.asarray(o) + np.asarray(s) + BLOCK_MARGIN, shape))
             for o, s in FOUR_BLOCKS]
    blocks = [(f"block-{i}", low.tolist(), (high - low).tolist(), [(family, points - low[::-1]) for family, points in fitted[i]],
               (np.asarray(o), np.asarray(o) + np.asarray(s))) for i, ((o, s), (low, high)) in enumerate(zip(FOUR_BLOCKS, boxes))]
    seen = {}

    def before_extension(stitcher):
        seen["traces"] = stitcher.stitched()
        return clean(seen["traces"], DEFAULT_MAX_JOIN_ANGLE, DEFAULT_MIN_LENGTH)

    main_before = zone(tmp_path / "main-before", FOUR_BLOCKS, fitted, (1024, 1024, 160), trim=False)
    assert trim_zone(tmp_path / "before", blocks, (np.zeros(3), shape), before_extension, main_before) is not None
    extended = clean(_overlap_extension(seen["traces"]), DEFAULT_MAX_JOIN_ANGLE, DEFAULT_MIN_LENGTH)
    assert [(round(f["points"][:, 0].min()), round(f["points"][:, 0].max())) for f in extended] == [(504, 700)]


def test_the_zone_still_joins_copies_bent_at_the_seam(tmp_path):
    # Both copies bend where their block's border cuts them: main writes the fiber twice over x 480..543.
    fitted = [[("V", hooked(straight((300, 543), 48, 12), 543))], [("V", hooked(straight((480, 760), 48, 12), 480))]]
    main = zone(tmp_path / "main", TWO_BLOCKS, fitted, (1024, 160, 160), trim=False)
    assert len(main) == 2
    (fiber,) = zone(tmp_path / "trimmed", TWO_BLOCKS, fitted, (1024, 160, 160))
    assert np.isclose(fiber["points"][:, 0].min(), 300) and np.isclose(fiber["points"][:, 0].max(), 760)
    assert not uncovered(main, [fiber])


def spans(fibers):
    return sorted((round(f["points"][:, 0].min()), round(f["points"][:, 0].max())) for f in fibers)


def staggered(apart, bent):
    """The review of 6be48f2ea: block 0 fits a trace over x 300..541 and block 1 one over x 482..760, ``apart``
    voxels to the side through the x range both blocks read; ``bent`` where each block's border cuts it."""
    if bent:
        return [[("V", hooked(straight((300, 543), 48, 12), 543))], [("V", hooked(straight((480, 760), 48, 12 + apart), 480))]]
    return [[("V", straight((300, 541), 48, 12))], [("V", straight((482, 760), 48, 12 + apart))]]


def test_main_joins_two_blocks_traces_within_the_catalogues_median_distance(tmp_path):
    # The catalogue joins overlapping traces whose median distance is within MAX_MEDIAN: with straight ends, main
    # writes the two traces 1.4 voxels apart as one fiber, and keeps them apart at 1.6.
    from vesuvius.fiber_spline_generator.extend.overlap import MAX_MEDIAN

    assert MAX_MEDIAN == 1.5
    assert spans(zone(tmp_path / "1.4", TWO_BLOCKS, staggered(1.4, bent=False), (1024, 160, 160), trim=False)) == [(300, 760)]
    assert spans(zone(tmp_path / "1.6", TWO_BLOCKS, staggered(1.6, bent=False), (1024, 160, 160), trim=False)) == [(300, 541), (482, 760)]


def test_the_trim_joins_bent_traces_only_as_close_as_two_copies_of_one_fiber(tmp_path):
    # Bent at the borders, the traces fail the overlap test and main writes both. Trimmed, the catalogue would join
    # them up to its 1.5 voxels apart; the trim lets it join them only within JOIN_MEDIAN, as two blocks' copies of one
    # fiber lie. So the review's traces 1.4 voxels apart stay two fibers, and copies 0.7 voxels apart or less become one.
    from vesuvius.fiber_spline_generator.extend.stitch import JOIN_MEDIAN

    assert JOIN_MEDIAN == .8
    for apart, joined in ((0., [(300, 760)]), (.5, [(300, 760)]), (.7, [(300, 760)]),
                          (.9, [(300, 543), (480, 760)]), (1.1, [(300, 543), (480, 760)]),
                          (1.4, [(300, 543), (480, 760)])):
        fitted = staggered(apart, bent=True)
        main = zone(tmp_path / f"main-{apart}", TWO_BLOCKS, fitted, (1024, 160, 160), trim=False)
        assert spans(main) == [(300, 543), (480, 760)]
        trimmed = zone(tmp_path / f"trimmed-{apart}", TWO_BLOCKS, fitted, (1024, 160, 160))
        assert spans(trimmed) == joined and not uncovered(main, trimmed), apart


def test_the_join_distance_is_what_keeps_the_staggered_traces_apart(tmp_path, monkeypatch):
    # With the catalogue's own 1.5 voxels in its place, the trim writes the review's two traces as one fiber.
    from vesuvius.fiber_spline_generator.extend import stitch

    monkeypatch.setattr(stitch, "JOIN_MEDIAN", 1.5)
    trimmed = zone(tmp_path / "trimmed", TWO_BLOCKS, staggered(1.4, bent=True), (1024, 160, 160))
    assert spans(trimmed) == [(300, 760)]


def test_the_trim_keeps_both_traces_where_one_block_fits_both(tmp_path):
    # Each block fits both traces through the x range both read. Each tip then has two contenders and the catalogue
    # joins neither; trimmed, both fibers would be shortened, so the trims are dropped and main's two are written.
    fitted = [[("V", hooked(straight((300, 543), 48, 12), 543)), ("V", hooked(straight((482, 543), 48, 13.4), 543))],
              [("V", hooked(straight((480, 541), 48, 12), 480)), ("V", hooked(straight((480, 760), 48, 13.4), 480))]]
    main = zone(tmp_path / "main", TWO_BLOCKS, fitted, (1024, 160, 160), trim=False)
    trimmed = zone(tmp_path / "trimmed", TWO_BLOCKS, fitted, (1024, 160, 160))
    assert spans(main) == spans(trimmed) == [(300, 543), (480, 760)]


# ScrollGT's hand traces of fibers 777 and 261 in Scroll 3's cube s3_03494_01494_00494_512 (ZYX nodes, the runs
# around where each crosses the cube's x 341), the distinct pair the review of cfd5ae0cf found the trim joins.
FIBER_777 = np.array([
    312, 408, 261, 316, 407, 268, 320, 407, 272, 327, 405, 276, 335, 404, 280, 341, 403, 284, 347, 403, 288, 356,
    403, 289, 361, 403, 291, 369, 403, 294, 377, 403, 295, 384, 403, 296, 390, 402, 296, 397, 402, 295, 401, 402,
    293, 406, 402, 289, 411, 403, 283, 417, 403, 278, 422, 402, 277, 426, 403, 275, 426, 403, 275, 431, 403, 275,
    431, 403, 275, 436, 403, 274, 436, 403, 274, 440, 403, 273, 440, 403, 273, 445, 403, 272, 445, 403, 272, 453,
    403, 270, 453, 403, 270, 459, 402, 268, 459, 402, 268, 465, 399, 271, 465, 399, 271, 469, 399, 275, 469, 399,
    275, 472, 397, 281, 473, 396, 286, 473, 396, 292, 473, 396, 297, 474, 395, 303, 474, 394, 308, 472, 392, 314,
    472, 392, 322, 474, 393, 328, 477, 392, 335, 479, 391, 341, 480, 390, 347, 481, 389, 352, 480, 388, 359, 482,
    387, 367, 484, 388, 374, 485, 388, 380, 488, 387, 387, 492, 387, 393, 494, 386, 399, 498, 385, 406, 504, 385,
    410, 512, 387, 413, 518, 386, 415, 524, 387, 416, 530, 386, 418, 536, 385, 421
]).reshape(-1, 3)
FIBER_261 = np.array([
    530, 392, 411, 526, 392, 413, 521, 388, 416, 516, 390, 416, 512, 390, 414, 508, 391, 412, 504, 392, 407, 500,
    392, 401, 497, 391, 397, 494, 391, 391, 491, 391, 388, 487, 391, 382, 484, 390, 374, 483, 390, 368, 482, 389,
    363, 480, 389, 358, 480, 390, 351, 479, 391, 344, 478, 392, 337, 476, 392, 331, 475, 393, 324, 474, 393, 318,
    475, 394, 310, 476, 394, 302, 477, 394, 295, 477, 395, 288, 478, 396, 282, 477, 397, 275, 472, 398, 268, 468,
    398, 266, 462, 397, 266, 456, 396, 266, 450, 395, 268, 444, 395, 269, 437, 393, 270, 431, 393, 272, 426, 393,
    275, 421, 394, 276, 414, 395, 278, 408, 396, 282, 404, 397, 288, 401, 397, 290, 394, 396, 292, 388, 396, 293,
    383, 397, 293, 378, 397, 292, 372, 398, 289, 368, 398, 287, 363, 399, 283, 357, 399, 283, 352, 399, 283, 346,
    400, 281, 342, 400, 277, 338, 399, 273, 335, 399, 272, 329, 398, 270, 325, 399, 270, 319, 400, 267, 315, 400,
    262, 311, 399, 255
]).reshape(-1, 3)


def _fitted_run(nodes, low=268, high=421, seam=341, step=.5, sigma=2.):
    """A fiber's nodes as a fit would trace them: resampled every ``step`` voxels, smoothed over ``sigma`` voxels, the
    run through the cube's x ``low``..``high`` around its crossing of ``seam``, in increasing x, moved so that ``seam``
    lies on the 512 border."""
    from scipy.ndimage import gaussian_filter1d

    nodes = nodes.astype(float)
    arc = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))])
    at = np.arange(0., arc[-1], step)
    points = gaussian_filter1d(np.stack([np.interp(at, arc, nodes[:, k]) for k in range(3)], axis=1), sigma / step,
                               axis=0, mode="nearest")
    k = lo = hi = int(np.argmin(np.abs(points[:, 2] - seam)))
    while lo > 0 and low <= points[lo - 1, 2] <= high:
        lo -= 1
    while hi < len(points) - 1 and low <= points[hi + 1, 2] <= high:
        hi += 1
    run = points[lo:hi + 1] if points[lo, 2] < points[hi, 2] else points[lo:hi + 1][::-1]
    return run + np.array([0., 0., 512. - seam])


def crossing_pair(seam=341):
    """Fibers 777 and 261 fitted, with the cube's x ``seam`` on the border, centred in a 1024 x 160 x 320 zone, as
    (777, 261)."""
    a, b = _fitted_run(FIBER_777, seam=seam), _fitted_run(FIBER_261, seam=seam)
    both = np.concatenate([a, b])
    centre = np.array([160., 80., 0.]) - np.array([*(both[:, :2].min(0) + both[:, :2].max(0)) / 2, 0.])
    return a + centre, b + centre


TALL_BLOCKS = [((0, 0, 0), (512, 160, 320)), ((512, 0, 0), (512, 160, 320))]


def test_the_trim_keeps_two_distinct_fibers_crossing_at_the_seam_apart(tmp_path):
    # The review of cfd5ae0cf: block 0 fits only 777, up to its reach at x 543, and block 1 only 261, from x 480,
    # each bent where its border cuts it, opposite ways. Main writes both. Trimmed, the catalogue joins them over a
    # 31-voxel overlap a median 0.86 voxels apart, within JOIN_MEDIAN, but the traces cross over it: 261 lies 1.5
    # voxels to one side of 777 at one end and 1.0 to the other side at the other.
    a, b = crossing_pair()
    fitted = [[("V", hooked(a[a[:, 2] <= 543], 543, offset=1.6))], [("V", hooked(b[b[:, 2] >= 480], 480, offset=-1.6))]]
    main = zone(tmp_path / "main", TALL_BLOCKS, fitted, (1024, 160, 320), trim=False)
    assert spans(main) == [(439, 543), (480, 587)]
    trimmed = zone(tmp_path / "trimmed", TALL_BLOCKS, fitted, (1024, 160, 320))
    assert spans(trimmed) == spans(main)


def test_the_median_and_the_crossing_each_keep_the_distinct_fibers_apart(tmp_path, monkeypatch):
    # Over the overlap 777 and 261 lie a median 0.86 voxels apart, over JOIN_MEDIAN, and cross by 1.0, over
    # JOIN_CROSSING: either alone keeps them two fibers, and with neither the trim writes one path.
    from vesuvius.fiber_spline_generator.extend import stitch

    a, b = crossing_pair()
    fitted = [[("V", hooked(a[a[:, 2] <= 543], 543, offset=1.6))], [("V", hooked(b[b[:, 2] >= 480], 480, offset=-1.6))]]
    for median, crossing, written in ((stitch.JOIN_MEDIAN, np.inf, [(439, 543), (480, 587)]),
                                      (1., stitch.JOIN_CROSSING, [(439, 543), (480, 587)]),
                                      (1., np.inf, [(439, 587)])):
        monkeypatch.setattr(stitch, "JOIN_MEDIAN", median)
        monkeypatch.setattr(stitch, "JOIN_CROSSING", crossing)
        assert spans(zone(tmp_path / f"{median}-{crossing}", TALL_BLOCKS, fitted, (1024, 160, 320))) == written


def test_the_trim_keeps_the_distinct_fibers_apart_with_the_seam_anywhere_from_341_to_350(tmp_path):
    # The review of b8b66c13d moves the seam to the cube's x 347. There 261 keeps to one side of 777 over the overlap,
    # so they do not cross, and lie a median 0.87 voxels apart; from 348 to 350, 0.90 to 0.96. Main writes both at
    # every seam from 341 to 350, bent either way round, and so does the trim.
    for seam in range(341, 351):
        a, b = crossing_pair(seam)
        for bend in (1.6, -1.6):
            fitted = [[("V", hooked(a[a[:, 2] <= 543], 543, offset=bend))],
                      [("V", hooked(b[b[:, 2] >= 480], 480, offset=-bend))]]
            main = zone(tmp_path / f"main-{seam}-{bend}", TALL_BLOCKS, fitted, (1024, 160, 320), trim=False)
            assert len(main) == 2, (seam, bend)
            trimmed = zone(tmp_path / f"trimmed-{seam}-{bend}", TALL_BLOCKS, fitted, (1024, 160, 320))
            assert spans(trimmed) == spans(main), (seam, bend)


def test_main_itself_joins_the_distinct_fibers_with_the_seam_at_351(tmp_path):
    # One voxel further, bent as the review bends them, the two traces pass the catalogue's overlap test with their
    # bends on, and main writes them as one path.
    a, b = crossing_pair(351)
    fitted = [[("V", hooked(a[a[:, 2] <= 543], 543, offset=1.6))], [("V", hooked(b[b[:, 2] >= 480], 480, offset=-1.6))]]
    assert spans(zone(tmp_path / "main", TALL_BLOCKS, fitted, (1024, 160, 320), trim=False)) == [(429, 577)]


def test_the_trim_still_joins_two_blocks_jittered_copies_of_one_fiber(tmp_path):
    # Each block fits 777 with its own noise (0.25 voxels, smoothed), bent opposite ways at its border: one fiber.
    from scipy.ndimage import gaussian_filter1d

    a, _ = crossing_pair()
    rng = np.random.default_rng(0)
    one, two = (gaussian_filter1d(a + rng.normal(0, .25, a.shape), 2, axis=0, mode="nearest") for _ in range(2))
    fitted = [[("V", hooked(one[one[:, 2] <= 543], 543, offset=1.6))],
              [("V", hooked(two[two[:, 2] >= 480], 480, offset=-1.6))]]
    (fiber,) = zone(tmp_path / "trimmed", TALL_BLOCKS, fitted, (1024, 160, 320))
    main = zone(tmp_path / "main", TALL_BLOCKS, fitted, (1024, 160, 320), trim=False)
    assert not uncovered(main, [fiber])


def test_the_trim_keeps_two_straight_traces_crossing_at_four_degrees_apart(tmp_path):
    # One trace per block, crossing at x 512 at 4 degrees in z, each bent at its border: over the trimmed overlap
    # they lie a median 0.56 voxels apart, and cross by 0.9.
    slope = np.tan(np.radians(4.)) / 2

    def tilted(x0, x1, s):
        points = straight((x0, x1), 48, 12)
        points[:, 0] += s * (points[:, 2] - 512)
        return points

    fitted = [[("V", hooked(tilted(300, 543, slope), 543))], [("V", hooked(tilted(480, 760, -slope), 480))]]
    main = zone(tmp_path / "main", TWO_BLOCKS, fitted, (1024, 160, 160), trim=False)
    assert spans(main) == [(300, 543), (480, 760)]
    assert spans(zone(tmp_path / "trimmed", TWO_BLOCKS, fitted, (1024, 160, 160))) == spans(main)
