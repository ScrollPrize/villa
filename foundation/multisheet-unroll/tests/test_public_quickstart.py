"""Check the documented CPU replay against the pinned standalone public example."""
import hashlib
import json
import os
from pathlib import Path
import unittest

import numpy as np
from vc_reader import tifxyz


@unittest.skipUnless(os.environ.get("PHERC0139_QUICKSTART_OUTPUT"),
                     "set PHERC0139_QUICKSTART_OUTPUT to the completed public Quickstart")
class TestPublicQuickstart(unittest.TestCase):
    def test_pherc0139_native_coordinates_and_masks(self):
        # Rows, columns, valid count, row-major uint8 mask hash, and one native
        # XYZ landmark per mesh from standalone release 54627f4 on the README crop.
        reference = [
            ("00_N+0", (245, 130), 10383, "8711027e59d9cf85614daa7bc421e740fe3c748088a396a31457e4f5966570dc",
             (141, 79), (3796.2761, 3761.1362, 6415.2842)),
            ("01_N+3", (215, 113), 9924, "630bfe401767c1d982c03123217f84af16a6e6ae529e3100d233b38ac69547f8",
             (112, 38), (3765.1287, 3775.2207, 6433.5059)),
            ("02_N-3", (150, 147), 8597, "5a47dbe53f59c81392620cbdce463163fc3c677d3a8cb1cc1b23c89f1a8e22a5",
             (89, 80), (3755.6792, 3657.3042, 6390.7368)),
        ]
        root = Path(os.environ["PHERC0139_QUICKSTART_OUTPUT"])
        summary = json.loads((root / "scroll_unroll_summary.json").read_text())
        self.assertEqual(summary["voxel_um"], 9.362)
        self.assertEqual(summary["sheets_exported"], len(reference))
        self.assertEqual(summary["tiles_processed"], 6)
        self.assertEqual(summary["paving_meta"]["stitched_summary"]["crossings_after_resolve"], 0)
        for name, shape, count, mask_hash, pixel, xyz in reference:
            with self.subTest(sheet=name):
                surface = tifxyz.read(root / f"scroll_unroll_sheet_{name}.tifxyz")
                self.assertEqual(surface.shape, shape)
                self.assertEqual(int(surface.valid.sum()), count)
                self.assertEqual(hashlib.sha256(surface.valid.astype("uint8").tobytes()).hexdigest(), mask_hash)
                self.assertTrue(surface.valid[pixel])
                np.testing.assert_allclose(surface.xyz[pixel], xyz, rtol=0, atol=0.001)
                self.assertEqual(surface.extra["geometry_audit"]["flipped_triangles"], 0)
                self.assertEqual(surface.extra["geometry_audit"]["overlap_pixels"], 0)
