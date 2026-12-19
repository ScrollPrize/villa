import csv
import json
import math

import numpy as np
import pytest

from vesuvius.ink_detection.reconstruction_check import compare, leakage


def _ink_map(rng, contrast, noise, shape=(256, 256)):
    truth = np.zeros(shape, bool)
    truth[40:60, :] = True
    truth[150:170, 30:200] = True
    m = 60 + contrast * truth + rng.normal(0, noise, shape)
    return np.clip(m, 1, 255).astype(np.uint8), truth


def test_consensus_separation_prefers_cleaner_map():
    rng = np.random.default_rng(0)
    clean, truth = _ink_map(rng, 120, 5)
    noisy, _ = _ink_map(rng, 120, 25)
    r = compare.consensus_separation(clean, noisy)
    assert r["ink_blocks"] > 0 and r["bg_blocks"] > 0
    assert r["sep_a"] > r["sep_b"] > 0


def test_auc_matches_bruteforce_with_ties():
    score = np.array([0.1, 0.4, 0.4, 0.8, 0.9, 0.4])
    pos = np.array([False, True, False, True, True, False])
    neg = ~pos
    p, n = score[pos], score[neg]
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in p for b in n])
    assert compare.auc(score, pos, neg) == pytest.approx(brute)


def test_sign_test_and_verdict():
    assert compare.sign_test(10, 0) == pytest.approx(2 / 1024)
    assert compare.verdict([0.1] * 10, 0.01, 0.05)["verdict"] == "b better"
    assert compare.verdict([-0.1] * 10, 0.01, 0.05)["verdict"] == "a better"
    assert compare.verdict([0.01] * 10, 0.01, 0.05)["verdict"] == "no clear difference"  # consistent but < 5 %
    assert compare.verdict([0.2, -0.2] * 5, 0.01, 0.05)["verdict"] == "no clear difference"
    assert compare.verdict([math.nan] * 8 + [0.1] * 7, 0.01, 0.05)["verdict"] == "insufficient data"


def test_compare_cli_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    rows = []
    for i in range(10):
        a, truth = _ink_map(rng, 120, 25)
        b, _ = _ink_map(rng, 120, 5)
        lab = np.where(truth, 255, 1).astype(np.uint8)
        for tag, arr in (("a", a), ("b", b), ("lab", lab)):
            np.save(tmp_path / f"{i}_{tag}.npy", arr)
        rows.append(dict(segment=f"s{i}", a=f"{i}_a.npy", b=f"{i}_b.npy", labels=f"{i}_lab.npy"))
    with open(tmp_path / "pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    assert compare.main(["--pairs", str(tmp_path / "pairs.csv"), "--out", str(tmp_path / "out")]) == 0
    s = json.load(open(tmp_path / "out" / "summary.json"))
    assert s["separation"]["verdict"] == "b better"
    assert s["separation"]["b_better"] == 10
    assert s["auc"]["mean_auc_b"] >= s["auc"]["mean_auc_a"]


def _sheet(z, n=60, scale=0.5):
    """Flat tifxyz-like mesh at height z: grid of n x n points, 1/scale voxels apart, xyz order."""
    yy, xx = np.meshgrid(np.arange(n) / scale, np.arange(n) / scale, indexing="ij")
    return np.stack([xx + 1, yy + 1, np.full_like(xx, z)], -1).astype(np.float32), scale


def test_leakage_flags_touching_sheets_and_not_distant_ones():
    meshes = {"test": _sheet(100.0), "touch": _sheet(100.5), "far": _sheet(160.0)}
    _, per, test_rows, summary = leakage.check(meshes, ["touch", "far"], ["test"], patch=40, s2=20.0, step_train=4, step_test=4)
    by = {r["seg"]: r for r in per}
    assert by["touch"]["share_S2"] == 1.0
    assert by["far"]["share_S2"] == 0.0 and by["far"]["min_dist"] > 50
    assert test_rows[0]["share_S2"] == pytest.approx(1.0)
    assert test_rows[0]["min_dist"] == pytest.approx(0.5, abs=0.01)


def test_leakage_test_regions_scope_both_directions():
    meshes = {"test": _sheet(100.0, n=200), "touch": _sheet(100.5, n=200)}
    tiles = [dict(seg="touch", y0=0, x0=0, size=40)]
    regions = [dict(seg="test", y0=300, x0=300, size=40)]
    _, _, test_rows, summary = leakage.check(meshes, ["touch"], ["test"], patch=40, step_train=4, train_tiles=tiles, test_regions=regions)
    assert summary["below_S2"] == 0 and test_rows[0]["share_S2"] == 0.0
    with pytest.raises(ValueError):
        leakage.check(meshes, ["touch"], ["test"], patch=40, test_regions=[])


def test_leakage_rejects_segment_in_both_sets():
    meshes = {"a": _sheet(0.0)}
    with pytest.raises(ValueError):
        leakage.check(meshes, ["a"], ["a"])


def test_histogram_auc_equals_rank_auc_for_uint8():
    rng = np.random.default_rng(2)
    s = rng.integers(0, 256, 5000).astype(np.uint8)
    pos = rng.random(5000) < 0.3
    neg = ~pos
    assert compare.auc_levels(s, pos, neg) == pytest.approx(compare.auc(s, pos, neg), abs=1e-12)


def test_binary_labels_need_flag(tmp_path, capsys):
    rng = np.random.default_rng(3)
    a, truth = _ink_map(rng, 120, 25)
    b, _ = _ink_map(rng, 120, 5)
    np.save(tmp_path / "a.npy", a); np.save(tmp_path / "b.npy", b); np.save(tmp_path / "l.npy", truth.astype(np.uint8))
    (tmp_path / "pairs.csv").write_text("segment,a,b,labels\ns0,a.npy,b.npy,l.npy\n")
    compare.main(["--pairs", str(tmp_path / "pairs.csv"), "--out", str(tmp_path / "o1")])
    assert "AUC undefined" in capsys.readouterr().out
    compare.main(["--pairs", str(tmp_path / "pairs.csv"), "--out", str(tmp_path / "o2"), "--zero-is-background"])
    s = json.load(open(tmp_path / "o2" / "summary.json"))
    assert s["auc"]["mean_auc_b"] > 0.9
    assert s["min_segments_for_verdict"] == 8
