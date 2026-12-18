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

    def test_stale_unversioned_cache_is_automatically_rebuilt(self):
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
                    "volumes": {"20260411134726": {"id": "20260411134726", "properties": {"shape": scale0_shape}}},
                    "segments": {
                        "20260926044226": {
                            "id": "20260926044226",
                            "original_volume_id": "20260411134726",
                            "properties": {"original_volume_downscale": 4},
                            "representations": [
                                {
                                    "type": "tifxyz-normalized",
                                    "url": "s3://vesuvius-challenge-open-data/PHercParis4/segments/20260926044226/tifxyz_normalized",
                                }
                            ],
                        }
                    },
                }
            }
        }

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            meta_path = cache_dir / "metadata.json"
            meta_path.write_text(json.dumps(catalog), encoding="utf-8")
            object_labels._METADATA_CACHE.pop(str(meta_path), None)

            # Simulate a pre-fix unversioned cache (scaled 4x too small) AND its .mmap sidecar
            cache_file = cache_dir / "PHercParis4_20260411134726_scale2.npz"
            bad_zyx = np.stack([zs / 4.0, ys / 4.0, xs / 4.0], axis=-1).astype(np.float32)
            bad_valid = np.ones((2, 2), dtype=bool)
            bad_seg = object_labels.MeshSegment(
                segment_id="20260926044226",
                zyx=bad_zyx,
                valid=bad_valid,
                ink_state=np.zeros((2, 2), dtype=np.int8),
                bbox_lo=bad_zyx.min(axis=(0, 1)),
                bbox_hi=bad_zyx.max(axis=(0, 1)),
                has_ink=False,
            )
            bad_seg.ensure_spatial_index()
            np.savez_compressed(
                cache_file,
                n_segments=np.asarray(1, dtype=np.int32),
                seg_0_id=np.asarray("20260926044226"),
                seg_0_zyx=bad_zyx,
                seg_0_valid=np.packbits(bad_valid, axis=-1),
                seg_0_shape=np.asarray([2, 2], dtype=np.int32),
                seg_0_ink=np.zeros((2, 2), dtype=np.int8),
                seg_0_bbox_lo=bad_seg.bbox_lo,
                seg_0_bbox_hi=bad_seg.bbox_hi,
            )
            bad_mapped = object_labels.mmap_mesh_segments(cache_file)
            self.assertTrue((cache_dir / "PHercParis4_20260411134726_scale2.npz.mmap").is_dir())
            del bad_mapped
            import gc
            gc.collect()

            with mock.patch.object(object_labels, "_read_tiff", side_effect=fake_read_tiff):
                rebuilt = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=selected_shape,
                    sample_id="PHercParis4",
                    volume_id="20260411134726",
                    metadata_path=meta_path,
                    cache_dir=cache_dir,
                )
            self.assertEqual(len(rebuilt), 1)
            np.testing.assert_allclose(rebuilt[0].zyx[..., 0], zs - 0.375, atol=1e-3)
            del rebuilt
            gc.collect()

    def test_unversioned_cache_is_preserved_when_metadata_unavailable(self):
        selected_shape = (18946, 8174, 8174)
        zyx = np.array([[[4005.0, 1191.0, 1288.0], [9200.0, 3800.0, 4400.0]]], dtype=np.float32)
        valid = np.ones((1, 2), dtype=bool)

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            cache_file = cache_dir / "PHerc0841_20250929022814_scale0.npz"
            np.savez_compressed(
                cache_file,
                n_segments=np.asarray(1, dtype=np.int32),
                seg_0_id=np.asarray("seg0"),
                seg_0_zyx=zyx,
                seg_0_valid=np.packbits(valid, axis=-1),
                seg_0_shape=np.asarray([1, 2], dtype=np.int32),
                seg_0_ink=np.zeros((1, 2), dtype=np.int8),
                seg_0_bbox_lo=zyx.min(axis=(0, 1)),
                seg_0_bbox_hi=zyx.max(axis=(0, 1)),
            )
            pre_mapped = object_labels.mmap_mesh_segments(cache_file)
            sidecar = cache_dir / "PHerc0841_20250929022814_scale0.npz.mmap"
            self.assertTrue(sidecar.is_dir())
            del pre_mapped
            import gc
            gc.collect()

            with mock.patch.object(object_labels, "_resolve_metadata_path", return_value=None):
                kept = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHerc0841/volumes/20250929022814.zarr",
                    volume_scale=0,
                    selected_shape=selected_shape,
                    sample_id="PHerc0841",
                    volume_id="20250929022814",
                    cache_dir=cache_dir,
                )
            self.assertEqual(len(kept), 1)
            self.assertTrue(sidecar.is_dir())
            np.testing.assert_allclose(kept[0].zyx, zyx, atol=1e-4)
            del kept
            gc.collect()


if __name__ == "__main__":
    unittest.main()
