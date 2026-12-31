"""Uncertainty partition tests on synthetic surfaces with known truth."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from sheetkeeper.core.uncertainty import TAU_DEFAULT, UncertaintyReview

VOX_UM = 2.4
CM2 = (VOX_UM * 1e-4) ** 2


def flat_surface(H=21, W=21, z=100.0):
    rows, cols = np.mgrid[0:H, 0:W]
    xyz = np.stack([cols * 20.0, rows * 20.0, np.full((H, W), z)], axis=-1)
    return {"points": xyz.astype(np.float64), "valid": np.ones((H, W), bool),
            "voxel_size_um": VOX_UM}


def hyp(surface):
    return {"repaired": surface}


class TestPartition(unittest.TestCase):
    def test_single_dissenter_patch(self):
        base = flat_surface()
        shifted = flat_surface()
        shifted["points"][8:13, 8:13, 2] += 2.0  # 5x5 patch, 2 voxels off
        hyps = [hyp(base), hyp(flat_surface()), hyp(flat_surface()), hyp(shifted)]
        agreement, regions = UncertaintyReview().partition(hyps)
        # 3/4 agree = 0.75 < tau 0.90 -> the patch is the only disagreement region
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["vertex_count"], 25)
        self.assertAlmostEqual(regions[0]["agreement_score_min"], 0.75)
        self.assertEqual(agreement["voxels_agreed"], 21 * 21 - 25)
        # pre-accepted quads: 400 total - 36 touching the patch = 364, each 400 vox^2
        self.assertAlmostEqual(agreement["area_vox2"], 364 * 400.0)
        self.assertAlmostEqual(agreement["area_cm2"], 364 * 400.0 * CM2)

    def test_tau_below_dissent_fraction_preaccepts(self):
        base = flat_surface()
        shifted = flat_surface()
        shifted["points"][8:13, 8:13, 2] += 2.0
        hyps = [hyp(base), hyp(flat_surface()), hyp(flat_surface()), hyp(shifted)]
        agreement, regions = UncertaintyReview(tau=0.70).partition(hyps)
        self.assertEqual(regions, [])
        self.assertEqual(agreement["voxels_agreed"], 21 * 21)

    def test_unanimous_ensemble(self):
        hyps = [hyp(flat_surface()) for _ in range(4)]
        agreement, regions = UncertaintyReview().partition(hyps)
        self.assertEqual(regions, [])
        self.assertAlmostEqual(agreement["area_vox2"], 400 * 400.0)

    def test_coverage_dissent(self):
        base = flat_surface()
        missing = flat_surface()
        missing["valid"][5:9, 5:9] = False  # one member has no surface here
        hyps = [hyp(base), hyp(flat_surface()), hyp(flat_surface()), hyp(missing)]
        agreement, regions = UncertaintyReview().partition(hyps)
        self.assertEqual(len(regions), 1)
        self.assertIn("coverage dissent", regions[0]["reason"])
        self.assertEqual(regions[0]["vertex_count"], 16)

    def test_diagonal_regions_are_separate_under_4_connectivity(self):
        base = flat_surface()
        s1 = flat_surface(); s1["points"][3, 3, 2] += 3.0
        s2 = flat_surface(); s2["points"][4, 4, 2] += 3.0
        hyps = [hyp(base), hyp(s1), hyp(s2), hyp(flat_surface())]
        # positions (3,3) and (4,4) each have one dissenter; they touch only
        # diagonally -> two regions under PROTOCOL 4-connectivity
        agreement, regions = UncertaintyReview().partition(hyps)
        self.assertEqual(len(regions), 2)

    def test_topology_flag_forces_disagreement(self):
        hyps = [hyp(flat_surface()) for _ in range(4)]
        flag = np.zeros((21, 21), bool)
        flag[10, 10] = True
        agreement, regions = UncertaintyReview().partition(hyps, topology_flagged=flag)
        self.assertEqual(len(regions), 1)
        self.assertIn("topology prior", regions[0]["reason"])
        self.assertEqual(agreement["voxels_agreed"], 21 * 21 - 1)

    def test_ranking_deterministic_by_area_then_id(self):
        base = flat_surface()
        big = flat_surface(); big["points"][2:6, 2:6, 2] += 2.0     # 16 vertices
        small = flat_surface(); small["points"][15:17, 15:17, 2] += 2.0  # 4
        hyps = [hyp(base), hyp(big), hyp(small), hyp(flat_surface())]
        # each patch dissents in exactly one member -> both are regions
        _, regions = UncertaintyReview().partition(hyps)
        ranked = UncertaintyReview().rank_by_unlocked_area(regions)
        self.assertEqual(len(ranked), 2)
        self.assertGreater(ranked[0]["area_vox2"], ranked[1]["area_vox2"])
        self.assertTrue(all("region_id" in r and "element_ids_hash" in r for r in ranked))

    def test_no_voxel_scale_gives_null_cm2(self):
        s = flat_surface()
        del s["voxel_size_um"]
        agreement, _ = UncertaintyReview().partition([hyp(s)])
        self.assertIsNone(agreement["area_cm2"])
        self.assertGreater(agreement["area_vox2"], 0)


if __name__ == "__main__":
    unittest.main()
