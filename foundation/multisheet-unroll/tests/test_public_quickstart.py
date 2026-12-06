"""Check the documented CPU replay of the public example."""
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
        # XYZ landmark per mesh on the README crop. Standalone release 54627f4
        # differs by 2, 9 and 2 vertices because it fills ambiguous columns.
        reference = [
            ("00_N+0", (245, 130), 10381, "9007191f729d60183cc9c43a17c92f248ba5052247ff9d29d6e7ac83ad5dfa5f",
             (141, 79), (3796.2761, 3761.1362, 6415.2842)),
            ("01_N+3", (215, 113), 9915, "719d1772194d50a7ffdcbd2cdeafce8d37275081d8c863081cfdd4f1a4c95958",
             (112, 38), (3765.1282, 3775.2209, 6433.5068)),
            ("02_N-3", (150, 147), 8595, "ccb37c65818ba1caef0f790fb960cef5072d506183c017eef9be6f856d66474c",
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
