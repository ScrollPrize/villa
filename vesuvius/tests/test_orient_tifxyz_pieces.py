"""orient_tifxyz_pieces on a grid of three pieces around an axis at (500, 500):
A turns with increasing theta (N away from the axis), B against it (N toward
the axis) and sits next to A in the grid but far from it in space, C is flat
(N along z, so it gets no votes)."""
import json

import numpy as np
import pytest
from vc_reader import tifxyz

from vesuvius.scripts import orient_tifxyz_pieces as op

STEP, R, CENTRE = 16.0, 400.0, (500.0, 500.0)


def _mosaic():
    rows, cols = 21, 40
    xyz = np.full((rows, cols, 3), -1, np.float32)
    for j in range(cols):
        theta = 0.04 * j if j < 20 else 3.0 - 0.04 * (j - 20)
        for i in range(10):
            xyz[i, j] = (CENTRE[0] + R * np.cos(theta), CENTRE[1] + R * np.sin(theta), 100 + STEP * i)
    for i in range(12, rows):
        for j in range(cols):
            xyz[i, j] = (100 + STEP * j, 900 + STEP * i, 2000)
    return xyz


def _pieces():
    xyz = _mosaic()
    valid = xyz[..., 0] != -1
    labels, count = op.label_pieces(xyz, valid, 2 * STEP)
    return xyz, valid, labels, count


def test_pieces_are_cut_at_long_edges_and_keep_their_edge_vertices():
    xyz, valid, labels, count = _pieces()
    assert count == 3
    a, b, c = labels[0, 0], labels[0, 39], labels[20, 0]
    assert len({a, b, c}) == 3
    assert (labels[:10, :20] == a).all() and (labels[:10, 20:] == b).all() and (labels[12:] == c).all()
    assert (labels[~valid] == 0).all()


def test_votes_decide_each_piece():
    xyz, valid, labels, count = _pieces()
    away, total = op.radial_votes(xyz, valid, labels, count, op.read_axis("500,500"), max_len=2 * STEP)
    side = op.decide(away, total)
    assert side[labels[0, 0]] == 1 and side[labels[0, 39]] == -1 and side[labels[20, 0]] == 0


def test_a_short_centered_difference_cannot_vote_across_a_cut():
    row, col = np.mgrid[:7, :8]
    y = 500 - STEP * col - 24 * (col >= 4)
    xyz = np.stack((np.full_like(row, 900), y, 100 + STEP * row), axis=-1).astype(np.float32)
    valid = np.ones(row.shape, bool)
    labels, count = op.label_pieces(xyz, valid, 2 * STEP)
    _, total = op.radial_votes(xyz, valid, labels, count, op.read_axis("500,500"), max_len=2 * STEP)
    assert total.tolist() == [0, 10, 10]


def test_split_copies_vertices_and_reverses_only_the_inward_pieces():
    xyz, valid, labels, count = _pieces()
    centre = op.read_axis("500,500")
    side = op.decide(*op.radial_votes(xyz, valid, labels, count, centre, max_len=2 * STEP))
    move = (side == -1)[labels]
    (kept, k_rev), (mirrored, m_rev) = op.split(xyz, move)
    assert not k_rev and m_rev
    assert np.array_equal(kept[~move], xyz[~move]) and (kept[move] == -1).all()
    back = mirrored[:, ::-1]
    assert np.array_equal(back[move], xyz[move]) and (back[~move] == -1).all()
    assert op.away_share(xyz, valid, centre, max_len=2 * STEP)[0] == 0.5
    for grid in (kept, mirrored):
        assert op.away_share(grid, grid[..., 0] != -1, centre, max_len=2 * STEP)[0] == 1.0


def test_cli_writes_both_surfaces(tmp_path, capsys):
    tifxyz.write(tmp_path / "in", tifxyz.Surface(_mosaic(), scale=(1 / STEP, 1 / STEP)))
    assert op.main([str(tmp_path / "in"), str(tmp_path / "out"), "--umbilicus", "500,500"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["pieces"] == {"away": 1, "toward": 1, "undecided": 1}
    assert report["away_share_before"] == 0.5 and report["away_share_after"] == 1.0
    kept, mirrored = tifxyz.read(tmp_path / "out" / "kept"), tifxyz.read(tmp_path / "out" / "mirrored")
    assert kept.extra["piece_orientation"]["columns_reversed"] is False
    assert mirrored.extra["piece_orientation"]["columns_reversed"] is True
    assert np.array_equal(mirrored.xyz[:10, :20][:, ::-1], _mosaic()[:10, 20:])


def test_quads_with_four_short_edges_stay_whole():
    """Random long edges everywhere: the corners of an intact quad must never get different labels."""
    rng = np.random.default_rng(0)
    rows, cols = 60, 80
    xyz = np.stack([*np.meshgrid(np.arange(cols), np.arange(rows)), np.zeros((rows, cols))], -1).astype(np.float32) * STEP
    xyz[..., 2] += rng.choice([0, 3 * STEP], size=(rows, cols), p=[0.8, 0.2])
    valid = rng.random((rows, cols)) > 0.05
    labels, count = op.label_pieces(xyz, valid, 2 * STEP)
    assert ((labels > 0) == valid).all() and labels.max() == count
    across = valid[:, 1:] & valid[:, :-1] & (np.linalg.norm(np.diff(xyz, axis=1), axis=-1) <= 2 * STEP)
    down = valid[1:] & valid[:-1] & (np.linalg.norm(np.diff(xyz, axis=0), axis=-1) <= 2 * STEP)
    assert (labels[:, 1:] == labels[:, :-1])[across].all() and (labels[1:] == labels[:-1])[down].all()
    quad = across[1:] & across[:-1] & down[:, 1:] & down[:, :-1]
    assert quad.any() and (~quad).any()


def test_a_share_met_exactly_decides_the_piece():
    side = op.decide(np.array([0, 11, 44, 12, 43]), np.array([0, 55, 55, 55, 55]))
    assert side.tolist() == [0, -1, 1, 0, 0]


def _run(tmp_path, *extra):
    return op.main([str(tmp_path / "in"), str(tmp_path / "out"), "--umbilicus", "500,500", *extra])


def test_a_rerun_replaces_the_whole_result(tmp_path):
    tifxyz.write(tmp_path / "in", tifxyz.Surface(_mosaic(), scale=(1 / STEP, 1 / STEP)))
    _run(tmp_path)
    with pytest.raises(FileExistsError):
        _run(tmp_path)
    _run(tmp_path, "--overwrite", "--min-votes", "100000")  # nothing is decided, so nothing is mirrored
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["kept", "report.json"]
    assert np.array_equal(tifxyz.read(tmp_path / "out" / "kept").xyz, _mosaic())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in", "out"]


@pytest.mark.parametrize("fail_at", ["mirrored", "publish"])
def test_a_failed_rerun_leaves_the_earlier_result(tmp_path, monkeypatch, fail_at):
    tifxyz.write(tmp_path / "in", tifxyz.Surface(_mosaic(), scale=(1 / STEP, 1 / STEP)))
    _run(tmp_path)
    before = (tmp_path / "out" / "report.json").read_text()
    write, rename = tifxyz.write, op.os.rename

    def broken_write(path, *args, **kwargs):
        if path.name == "mirrored":
            raise OSError("disk full")
        return write(path, *args, **kwargs)

    def broken_rename(src, dst):
        if str(src).endswith(".partial"):
            raise OSError("no rename")
        return rename(src, dst)

    if fail_at == "mirrored":
        monkeypatch.setattr(op.tifxyz, "write", broken_write)
    else:
        monkeypatch.setattr(op.os, "rename", broken_rename)
    with pytest.raises(OSError):
        _run(tmp_path, "--overwrite", "--min-votes", "20")
    assert (tmp_path / "out" / "report.json").read_text() == before
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["kept", "mirrored", "report.json"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in", "out"]


def test_overlapping_runs_leave_one_whole_result(tmp_path, monkeypatch):
    tifxyz.write(tmp_path / "in", tifxyz.Surface(_mosaic(), scale=(1 / STEP, 1 / STEP)))
    check_output = op.check_output
    checks = 0

    def late(out, overwrite):
        nonlocal checks
        result = check_output(out, overwrite)
        checks += 1
        if checks == 2:
            _run(tmp_path, "--min-votes", "100000")
        return result

    monkeypatch.setattr(op, "check_output", late)
    with pytest.raises(FileExistsError):
        _run(tmp_path)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["kept", "report.json"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in", "out"]


def test_a_folder_of_something_else_is_never_replaced(tmp_path):
    for path in (tmp_path / "in", tmp_path / "out" / "kept"):
        tifxyz.write(path, tifxyz.Surface(_mosaic(), scale=(1 / STEP, 1 / STEP)))
    (tmp_path / "out" / "report.json").write_text('{"settings": {"normals": "toward_axis"}}')
    (tmp_path / "out" / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError):
        _run(tmp_path, "--overwrite")
    assert (tmp_path / "out" / "notes.txt").read_text() == "mine"
