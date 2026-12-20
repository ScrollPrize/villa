"""Known-answer checks for scripts/neighbour_wrap_check.py on a synthetic curved sheet (fast, no network)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("scipy")
_SCRIPT = Path(__file__).resolve().parents[1] / "src/vesuvius/scripts/neighbour_wrap_check.py"
_spec = importlib.util.spec_from_file_location("neighbour_wrap_check", _SCRIPT)
nwc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nwc)


def _write_tifxyz(path, G):
    path.mkdir()
    for i, c in enumerate("xyz"):
        Image.fromarray(G[..., i].astype(np.float32)).save(path / f"{c}.tif")


def _curved_sheet(rows=60, cols=80, step=20.0):
    r, c = np.mgrid[0:rows, 0:cols].astype(np.float64)
    x = 1000 + c * step
    z = 2000 + r * step
    y = 1500 + 40 * np.sin(c / 15.0) + 25 * np.cos(r / 11.0)  # gently curved, like a wrap
    return np.stack([x, y, z], -1)


@pytest.mark.parametrize("shift", [0.0, 4.0, 12.0, -12.0])
def test_recovers_known_normal_shift(tmp_path, shift):
    G = _curved_sheet()
    N = nwc.surface_normals(G)
    _write_tifxyz(tmp_path / "t", G)
    _write_tifxyz(tmp_path / "n", G + shift * N)
    Gt, Vt = nwc.load_tifxyz(tmp_path / "t")
    tree = nwc.surface_mesh(*nwc.load_tifxyz(tmp_path / "n"))
    dist, signed, _ = nwc.neighbour_offsets(Gt, Vt, [tree])
    core = signed[5:-5, 5:-5]
    assert abs(np.median(core) - shift) < 0.5
    assert np.percentile(np.abs(core - shift), 90) < 1.5


def test_spot_verdicts(tmp_path):
    G = _curved_sheet()
    N = nwc.surface_normals(G)
    V = np.ones(G.shape[:2], bool)
    duplicate = nwc.surface_mesh(G + 1.0 * N, V)   # the same sheet traced twice
    neighbour = nwc.surface_mesh(G + 14.0 * N, V)  # a normal adjacent wrap
    assert nwc.spot_verdict(G, V, duplicate, (30, 40))[3] == "CONTACT"
    assert nwc.spot_verdict(G, V, neighbour, (30, 40))[3] == "STABLE"


def test_cli_writes_report(tmp_path):
    G = _curved_sheet()
    N = nwc.surface_normals(G)
    _write_tifxyz(tmp_path / "t", G)
    _write_tifxyz(tmp_path / "n", G + 9.0 * N)
    assert nwc.main(["--target", str(tmp_path / "t"), "--neighbours", str(tmp_path / "n"), "--out", str(tmp_path / "o"), "--spots", "30,40"]) == 0
    report = (tmp_path / "o" / "report.txt").read_text()
    assert "spot 0" in report and "STABLE" in report
    assert (tmp_path / "o" / "dist_map.npz").exists()


def test_batch_flags_the_duplicate(tmp_path):
    G = _curved_sheet()
    N = nwc.surface_normals(G)
    root = tmp_path / "windings"
    root.mkdir()
    _write_tifxyz(root / "demo_w001", G)
    _write_tifxyz(root / "demo_w002", G + 14.0 * N)
    _write_tifxyz(root / "demo_w003", G + 15.0 * N)  # 1 vx from w002: a duplicate trace
    rows = {r["segment"]: r for r in nwc.batch(root, tmp_path / "out", voxel_um=8.0)}
    assert rows["demo_w003"]["dup_of"] == "demo_w002" and rows["demo_w003"]["dup_flag"] == "DUP"
    assert rows["demo_w003"]["dup_pct"] > 80
    assert rows["demo_w001"]["dup_flag"] == "" and rows["demo_w001"]["neighbours"] == "2"
    for f in ("batch.csv", "patches.csv", "duplicates.csv"):
        assert (tmp_path / "out" / f).exists()


def test_batch_refuses_mixed_sets(tmp_path):
    G = _curved_sheet()
    root = tmp_path / "mix"
    root.mkdir()
    _write_tifxyz(root / "A_w001", G)
    _write_tifxyz(root / "B_w002", G + 14.0 * nwc.surface_normals(G))
    with pytest.raises(SystemExit):
        nwc.batch(root, tmp_path / "o", voxel_um=8.0)


def test_batch_dup_share_is_per_pair(tmp_path):
    """One mesh touching two others in the same region must not credit the union to one pair."""
    G = _curved_sheet()
    N = nwc.surface_normals(G)
    root = tmp_path / "set"
    root.mkdir()
    _write_tifxyz(root / "a", G)
    _write_tifxyz(root / "b", G[:, :40] + 1.0 * N[:, :40])   # left half of a, 1 vx away
    _write_tifxyz(root / "c", G[:, 30:] - 1.0 * N[:, 30:])   # right part of a, 1 vx away, overlapping b's region
    a = {r["segment"]: r for r in nwc.batch(root, tmp_path / "out", voxel_um=8.0)}["a"]
    assert a["coinc_pct"] > 95
    assert 40 <= a["dup_pct"] <= 70 and a["dup_of"] == "c"


def _flat(rows=40, cols=50, step=20.0, tilt=0.0):
    r, c = np.mgrid[0:rows, 0:cols].astype(np.float64)
    return np.stack([1000 + c * step, 1000 + r * step, 1000 + tilt * c * step], -1)


@pytest.mark.parametrize("gap", [1, 2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("tilt", [0.0, 0.3])
def test_exact_small_gaps(gap, tilt):
    """Parallel sheets `gap` vx apart (flat or tilted) read the true gap exactly, so a 4 vx contact threshold is exact."""
    G = _flat(tilt=tilt)
    n = np.array([-tilt, 0.0, 1.0]) / np.hypot(tilt, 1.0)
    V = np.ones(G.shape[:2], bool)
    core = np.zeros_like(V); core[3:-3, 3:-3] = True
    d, _, rc = nwc.surface_mesh(G + gap * n, V).query(G[core])
    assert np.allclose(d, gap, atol=1e-6)
    assert np.allclose(rc, np.argwhere(core), atol=1e-6)


def test_exact_matches_brute_force():
    rng = np.random.default_rng(1)
    G = _curved_sheet(rows=30, cols=36)
    V = rng.random(G.shape[:2]) > 0.08
    V[10:14, 10:20] = False
    S = nwc.surface_mesh(G, V)
    P = G[V][rng.integers(0, V.sum(), 600)] + rng.normal(0, 12, (600, 3))
    d = S.query(P)[0]
    A, B, C = (S.X[S.T[:, i]] for i in range(3))
    Q, _ = nwc._closest_on_triangles(P[:, None, :], A[None], B[None], C[None])
    brute = np.minimum(np.linalg.norm(Q - P[:, None, :], axis=-1).min(1), np.linalg.norm(S.X[None] - P[:, None, :], axis=-1).min(1))
    assert np.allclose(d, brute, atol=1e-9)


def test_tear_is_not_bridged():
    G = _flat()
    G[:, 25:, 2] += 60.0
    d = nwc.surface_mesh(G, np.ones(G.shape[:2], bool)).query(np.array([1000 + 24.5 * 20, 1000 + 20 * 20, 1030.0]))[0]
    assert d == pytest.approx(np.hypot(10.0, 30.0), abs=1e-6)
