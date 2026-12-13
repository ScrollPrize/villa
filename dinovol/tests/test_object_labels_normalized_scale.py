import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from dinovol_2.dataset import object_labels


class TifxyzNormalizedDownscaleTests(unittest.TestCase):
    def test_tifxyz_normalized_applies_original_volume_downscale(self):
        # PHercParis4 gen-19 (20260926044226) geometry on 20260411134726 (level 2, downscale 4).
        scale0_shape = [75784, 32696, 32696]
        selected_shape = (18946, 8174, 8174)
        xs = np.array([[1288.0, 4400.0], [6100.0, 7589.0]], dtype=np.float32)
        ys = np.array([[1191.0, 3800.0], [5900.0, 7442.0]], dtype=np.float32)
        zs = np.array([[4005.0, 9200.0], [14100.0, 17746.0]], dtype=np.float32)

        def fake_read_tiff(url, _opts=None):
            if url.endswith("/x.tif"):
                return xs
            if url.endswith("/y.tif"):
                return ys
            if url.endswith("/z.tif"):
                return zs
            raise FileNotFoundError(url)

        catalog = {
            "samples": {
                "PHercParis4": {
                    "sample": {"id": "PHercParis4", "properties": {"volume_transforms": []}},
                    "volumes": {
                        "20260411134726": {
                            "id": "20260411134726",
                            "properties": {"shape": scale0_shape},
                        }
                    },
                    "segments": {
                        "20260926044226": {
                            "id": "20260926044226",
                            "original_volume_id": "20260411134726",
                            "properties": {"original_volume_downscale": 4},
                            "representations": [
                                {
                                    "type": "tifxyz-normalized",
                                    "url": "s3://vesuvius-challenge-open-data/PHercParis4/segments/20260926044226/tifxyz_normalized",
                                },
                                {
                                    "type": "tifxyz",
                                    "url": "s3://vesuvius-challenge-open-data/PHercParis4/segments/20260926044226/tifxyz",
                                },
                            ],
                        }
                    },
                }
            }
        }

        with tempfile.TemporaryDirectory() as tmp:
            meta_path = Path(tmp) / "metadata.json"
            meta_path.write_text(json.dumps(catalog), encoding="utf-8")
            object_labels._METADATA_CACHE.pop(str(meta_path), None)
            with mock.patch.object(object_labels, "_read_tiff", side_effect=fake_read_tiff):
                segs = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=selected_shape,
                    sample_id="PHercParis4",
                    volume_id="20260411134726",
                    metadata_path=meta_path,
                )

        self.assertEqual(len(segs), 1)
        seg = segs[0]
        self.assertTrue(seg.valid.all())
        # (coord * 4 + 0.5) * (18946 / 75784) - 0.5 = coord - 0.375 in level-2 voxel centers
        np.testing.assert_allclose(seg.zyx[..., 0], zs - 0.375, atol=1e-3)
        np.testing.assert_allclose(seg.zyx[..., 1], ys - 0.375, atol=1e-3)
        np.testing.assert_allclose(seg.zyx[..., 2], xs - 0.375, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
