import gc
import json
import pickle
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from dinovol_2.dataset import object_labels


def _write_legacy_unversioned_cache(cache_file: Path, segments: list[object_labels.MeshSegment]) -> None:
    arrays = {"n_segments": np.asarray(len(segments), dtype=np.int32)}
    for idx, seg in enumerate(segments):
        seg.ensure_spatial_index()
        arrays[f"seg_{idx}_id"] = np.asarray(seg.segment_id)
        arrays[f"seg_{idx}_zyx"] = seg.zyx.astype(np.float32)
        arrays[f"seg_{idx}_valid"] = np.packbits(seg.valid, axis=-1)
        arrays[f"seg_{idx}_shape"] = np.asarray(seg.valid.shape, dtype=np.int32)
        arrays[f"seg_{idx}_ink"] = seg.ink_state.astype(np.int8)
        arrays[f"seg_{idx}_bbox_lo"] = seg.bbox_lo.astype(np.float32)
        arrays[f"seg_{idx}_bbox_hi"] = seg.bbox_hi.astype(np.float32)
    np.savez_compressed(cache_file, **arrays)


def _make_legacy_segment(
    seg_id: str,
    zs: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    *,
    ink_state: np.ndarray | None = None,
) -> object_labels.MeshSegment:
    zyx = np.stack([zs, ys, xs], axis=-1).astype(np.float32)
    valid = np.ones(zs.shape, dtype=bool)
    ink = (
        ink_state.astype(np.int8)
        if ink_state is not None
        else np.zeros(zs.shape, dtype=np.int8)
    )
    seg = object_labels.MeshSegment(
        segment_id=seg_id,
        zyx=zyx,
        valid=valid,
        ink_state=ink,
        bbox_lo=zyx.min(axis=(0, 1)),
        bbox_hi=zyx.max(axis=(0, 1)),
        has_ink=bool((ink == 1).any()),
    )
    seg.ensure_spatial_index()
    return seg


class TifxyzNormalizedDownscaleTests(unittest.TestCase):
    def setUp(self):
        self.scale0_shape = [75784, 32696, 32696]
        self.selected_shape = (18946, 8174, 8174)
        self.xs = np.array([[1288.0, 4400.0], [6100.0, 7589.0]], dtype=np.float32)
        self.ys = np.array([[1191.0, 3800.0], [5900.0, 7442.0]], dtype=np.float32)
        self.zs = np.array([[4005.0, 9200.0], [14100.0, 17746.0]], dtype=np.float32)

    def _fake_read_tiff(self, url, _opts=None):
        if url.endswith("/x.tif"):
            return self.xs
        if url.endswith("/y.tif"):
            return self.ys
        if url.endswith("/z.tif"):
            return self.zs
        raise FileNotFoundError(url)

    def _make_catalog(self, include_gen19: bool = True, include_ink_seg: bool = False) -> dict:
        segments = {}
        if include_gen19:
            segments["20260926044226"] = {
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
        if include_ink_seg:
            segments["20260602204401"] = {
                "id": "20260602204401",
                "original_volume_id": "20260411134726",
                "properties": {"original_volume_downscale": 4},
                "representations": [
                    {
                        "type": "tifxyz-normalized",
                        "url": "s3://vesuvius-challenge-open-data/PHercParis4/segments/20260602204401/tifxyz_normalized",
                    },
                    {
                        "type": "ink-labels",
                        "url": "s3://vesuvius-challenge-open-data/PHercParis4/segments/20260602204401/ink",
                    },
                ],
            }
        return {
            "samples": {
                "PHercParis4": {
                    "sample": {"id": "PHercParis4", "properties": {"volume_transforms": []}},
                    "volumes": {
                        "20260411134726": {
                            "id": "20260411134726",
                            "properties": {"shape": self.scale0_shape},
                        }
                    },
                    "segments": segments,
                }
            }
        }

    def test_tifxyz_normalized_applies_original_volume_downscale(self):
        catalog = self._make_catalog(include_gen19=True, include_ink_seg=False)
        with tempfile.TemporaryDirectory() as tmp:
            meta_path = Path(tmp) / "metadata.json"
            meta_path.write_text(json.dumps(catalog), encoding="utf-8")
            with mock.patch.object(object_labels, "_read_tiff", side_effect=self._fake_read_tiff):
                segs = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    sample_id="PHercParis4",
                    volume_id="20260411134726",
                    metadata_path=meta_path,
                )

        self.assertEqual(len(segs), 1)
        seg = segs[0]
        self.assertTrue(seg.valid.all())
        np.testing.assert_allclose(seg.zyx[..., 0], self.zs - 0.375, atol=1e-3)
        np.testing.assert_allclose(seg.zyx[..., 1], self.ys - 0.375, atol=1e-3)
        np.testing.assert_allclose(seg.zyx[..., 2], self.xs - 0.375, atol=1e-3)

    def test_stale_unversioned_cache_is_automatically_rebuilt(self):
        catalog = self._make_catalog(include_gen19=True, include_ink_seg=False)
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            meta_path = cache_dir / "metadata.json"
            meta_path.write_text(json.dumps(catalog), encoding="utf-8")

            cache_file = cache_dir / "PHercParis4_20260411134726_scale2.npz"
            bad_seg = _make_legacy_segment("20260926044226", self.zs / 4.0, self.ys / 4.0, self.xs / 4.0)
            _write_legacy_unversioned_cache(cache_file, [bad_seg])
            bad_mapped = object_labels.mmap_mesh_segments(cache_file)
            pickled_before_upgrade = pickle.dumps(bad_mapped[0])
            old_bbox_lo = bad_mapped[0].bbox_lo.copy()
            del bad_mapped
            gc.collect()

            with mock.patch.object(object_labels, "_read_tiff", side_effect=self._fake_read_tiff):
                rebuilt = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    sample_id="PHercParis4",
                    volume_id="20260411134726",
                    metadata_path=meta_path,
                    cache_dir=cache_dir,
                )
            self.assertEqual(len(rebuilt), 1)
            np.testing.assert_allclose(rebuilt[0].zyx[..., 0], self.zs - 0.375, atol=1e-3)

            # A worker segment pickled before the upgrade still reopens its matching legacy arrays & bbox
            reopened_old = pickle.loads(pickled_before_upgrade)
            np.testing.assert_allclose(reopened_old.bbox_lo, old_bbox_lo, atol=1e-4)
            np.testing.assert_allclose(reopened_old.zyx[..., 0], self.zs / 4.0, atol=1e-3)
            del rebuilt, reopened_old
            gc.collect()

    def test_unversioned_cache_is_preserved_when_metadata_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            cache_file = cache_dir / "PHerc0841_20250929022814_scale0.npz"
            seg0 = _make_legacy_segment("seg0", self.zs, self.ys, self.xs)
            _write_legacy_unversioned_cache(cache_file, [seg0])

            with mock.patch.object(object_labels, "_resolve_metadata_path", return_value=None):
                kept = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHerc0841/volumes/20250929022814.zarr",
                    volume_scale=0,
                    selected_shape=self.selected_shape,
                    sample_id="PHerc0841",
                    volume_id="20250929022814",
                    cache_dir=cache_dir,
                )
            self.assertEqual(len(kept), 1)
            np.testing.assert_allclose(kept[0].zyx[..., 0], self.zs, atol=1e-4)
            del kept
            gc.collect()

    def test_explicit_legacy_cache_without_volume_id_is_preserved(self):
        catalog = self._make_catalog(include_gen19=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            meta_path = tmp_dir / "metadata.json"
            meta_path.write_text(json.dumps(catalog), encoding="utf-8")
            explicit_cache = tmp_dir / "local_custom_mesh.npz"
            seg0 = _make_legacy_segment("local_seg", self.zs, self.ys, self.xs)
            _write_legacy_unversioned_cache(explicit_cache, [seg0])

            kept = object_labels.load_or_build_volume_meshes(
                "/mnt/data/volume.zarr",
                volume_scale=2,
                selected_shape=self.selected_shape,
                metadata_path=meta_path,
                mesh_cache_path=explicit_cache,
            )
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0].segment_id, "local_seg")
            np.testing.assert_allclose(kept[0].zyx[..., 0], self.zs, atol=1e-4)
            del kept
            gc.collect()

    def test_tiff_and_supervision_errors_preserve_legacy_cache_and_retry_after_recovery(self):
        catalog = self._make_catalog(include_gen19=False, include_ink_seg=True)
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            meta_path = cache_dir / "metadata.json"
            meta_path.write_text(json.dumps(catalog), encoding="utf-8")

            cache_file = cache_dir / "PHercParis4_20260411134726_scale2.npz"
            ink_mask = np.ones((2, 2), dtype=np.int8)  # 4 ink points
            legacy_ink = _make_legacy_segment(
                "20260602204401", self.zs / 4.0, self.ys / 4.0, self.xs / 4.0, ink_state=ink_mask
            )
            _write_legacy_unversioned_cache(cache_file, [legacy_ink])

            # 1) Injected TIFF read error keeps the legacy mesh & ink points without publishing empty v2
            with mock.patch.object(object_labels, "_read_tiff", side_effect=OSError("transient S3 error")):
                on_tiff_err = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    metadata_path=meta_path,
                    cache_dir=cache_dir,
                )
            self.assertEqual(len(on_tiff_err), 1)
            self.assertEqual(on_tiff_err[0].n_ink_points, 4)
            del on_tiff_err

            # 2) Injected supervision Zarr read error also preserves all 4 ink points
            with (
                mock.patch.object(object_labels, "_read_tiff", side_effect=self._fake_read_tiff),
                mock.patch.object(object_labels, "_open_ink_zarr_level", side_effect=OSError("supervision 503")),
            ):
                on_sup_err = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    metadata_path=meta_path,
                    cache_dir=cache_dir,
                )
            self.assertEqual(len(on_sup_err), 1)
            self.assertEqual(on_sup_err[0].n_ink_points, 4)
            np.testing.assert_allclose(on_sup_err[0].zyx[..., 0], self.zs / 4.0, atol=1e-3)
            del on_sup_err

            # 3) Recovery retries the source and upgrades both coordinates (4x) and all 4 ink points
            ones_zarr = np.ones((2, 2), dtype=np.uint8)
            with (
                mock.patch.object(object_labels, "_read_tiff", side_effect=self._fake_read_tiff),
                mock.patch.object(object_labels, "_open_ink_zarr_level", return_value=ones_zarr),
            ):
                recovered = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    metadata_path=meta_path,
                    cache_dir=cache_dir,
                )
            self.assertEqual(len(recovered), 1)
            self.assertEqual(recovered[0].n_ink_points, 4)
            np.testing.assert_allclose(recovered[0].zyx[..., 0], self.zs - 0.375, atol=1e-3)
            del recovered
            gc.collect()

    def test_filtered_catalog_preserves_other_cached_meshes_and_full_catalog_upgrades_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            meta_path = cache_dir / "metadata.json"
            cache_file = cache_dir / "PHercParis4_20260411134726_scale2.npz"

            bad_gen19 = _make_legacy_segment("20260926044226", self.zs / 4.0, self.ys / 4.0, self.xs / 4.0)
            bad_ink = _make_legacy_segment(
                "20260602204401",
                self.zs / 4.0,
                self.ys / 4.0,
                self.xs / 4.0,
                ink_state=np.ones((2, 2), dtype=np.int8),
            )
            _write_legacy_unversioned_cache(cache_file, [bad_gen19, bad_ink])

            # Step 1: Catalog restricted to gen-19 upgrades gen-19 without dropping 20260602204401 or its 4 ink pts
            meta_path.write_text(json.dumps(self._make_catalog(include_gen19=True, include_ink_seg=False)), encoding="utf-8")
            with mock.patch.object(object_labels, "_read_tiff", side_effect=self._fake_read_tiff):
                after_filtered = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    metadata_path=meta_path,
                    cache_dir=cache_dir,
                )
            by_id_step1 = {s.segment_id: s for s in after_filtered}
            self.assertEqual(set(by_id_step1), {"20260926044226", "20260602204401"})
            np.testing.assert_allclose(by_id_step1["20260926044226"].zyx[..., 0], self.zs - 0.375, atol=1e-3)
            self.assertEqual(by_id_step1["20260602204401"].n_ink_points, 4)
            del after_filtered, by_id_step1

            # Step 2: Restoring full catalog upgrades the remaining ink-labeled mesh as well
            meta_path.write_text(json.dumps(self._make_catalog(include_gen19=True, include_ink_seg=True)), encoding="utf-8")
            ones_zarr = np.ones((2, 2), dtype=np.uint8)
            with (
                mock.patch.object(object_labels, "_read_tiff", side_effect=self._fake_read_tiff),
                mock.patch.object(object_labels, "_open_ink_zarr_level", return_value=ones_zarr),
            ):
                after_full = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    metadata_path=meta_path,
                    cache_dir=cache_dir,
                )
            by_id_step2 = {s.segment_id: s for s in after_full}
            self.assertEqual(set(by_id_step2), {"20260926044226", "20260602204401"})
            np.testing.assert_allclose(by_id_step2["20260602204401"].zyx[..., 0], self.zs - 0.375, atol=1e-3)
            self.assertEqual(by_id_step2["20260602204401"].n_ink_points, 4)
            self.assertEqual(object_labels._inspect_mesh_cache_versions(cache_file)[0], True)
            del after_full, by_id_step2
            gc.collect()

    def test_metadata_http_404_and_omitted_volume_preserve_legacy_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            cache_file = cache_dir / "PHercParis4_20260411134726_scale2.npz"
            seg0 = _make_legacy_segment("20260926044226", self.zs / 4.0, self.ys / 4.0, self.xs / 4.0)
            _write_legacy_unversioned_cache(cache_file, [seg0])

            # 1) HTTP 404 loading metadata.json serves existing cache
            with mock.patch.object(object_labels, "_load_metadata_json", side_effect=FileNotFoundError("HTTP 404")):
                on_404 = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    metadata_path="http://127.0.0.1:9/metadata.json",
                    cache_dir=cache_dir,
                )
            self.assertEqual(len(on_404), 1)
            del on_404

            # 2) Catalog omitting PHercParis4 altogether serves existing cache without emptying it
            empty_meta = cache_dir / "empty_metadata.json"
            empty_meta.write_text(json.dumps({"samples": {}}), encoding="utf-8")
            on_omitted = object_labels.load_or_build_volume_meshes(
                "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                volume_scale=2,
                selected_shape=self.selected_shape,
                metadata_path=empty_meta,
                cache_dir=cache_dir,
            )
            self.assertEqual(len(on_omitted), 1)
            del on_omitted
            gc.collect()

    def test_concurrent_warm_upgrades_and_cache_only_readers_are_consistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            cache_file = cache_dir / "PHercParis4_20260411134726_scale2.npz"
            bad_gen19 = _make_legacy_segment("20260926044226", self.zs / 4.0, self.ys / 4.0, self.xs / 4.0)
            bad_ink = _make_legacy_segment(
                "20260602204401",
                self.zs / 4.0,
                self.ys / 4.0,
                self.xs / 4.0,
                ink_state=np.ones((2, 2), dtype=np.int8),
            )
            _write_legacy_unversioned_cache(cache_file, [bad_gen19, bad_ink])

            filtered_meta = cache_dir / "filtered.json"
            filtered_meta.write_text(
                json.dumps(self._make_catalog(include_gen19=True, include_ink_seg=False)), encoding="utf-8"
            )
            full_meta = cache_dir / "full.json"
            full_meta.write_text(
                json.dumps(self._make_catalog(include_gen19=True, include_ink_seg=True)), encoding="utf-8"
            )

            errors: list[BaseException] = []
            barrier = threading.Barrier(4)
            ones_zarr = np.ones((2, 2), dtype=np.uint8)

            def writer_job(meta_p: Path):
                try:
                    barrier.wait()
                    for _ in range(4):
                        segs = object_labels.load_or_build_volume_meshes(
                            "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                            volume_scale=2,
                            selected_shape=self.selected_shape,
                            metadata_path=meta_p,
                            cache_dir=cache_dir,
                        )
                        self.assertEqual(len(segs), 2)
                        for s in segs:
                            np.testing.assert_allclose(s.bbox_lo, np.nanmin(s.zyx.reshape(-1, 3), axis=0), atol=1e-3)
                        del segs
                except BaseException as exc:
                    errors.append(exc)

            def reader_job():
                try:
                    barrier.wait()
                    for _ in range(8):
                        segs = object_labels.mmap_mesh_segments(cache_file)
                        self.assertEqual(len(segs), 2)
                        for s in segs:
                            reopened = pickle.loads(pickle.dumps(s))
                            np.testing.assert_allclose(
                                reopened.bbox_lo, np.nanmin(reopened.zyx.reshape(-1, 3), axis=0), atol=1e-3
                            )
                            del reopened
                        del segs
                except BaseException as exc:
                    errors.append(exc)

            with (
                mock.patch.object(object_labels, "_read_tiff", side_effect=self._fake_read_tiff),
                mock.patch.object(object_labels, "_open_ink_zarr_level", return_value=ones_zarr),
            ):
                threads = [
                    threading.Thread(target=writer_job, args=(filtered_meta,)),
                    threading.Thread(target=writer_job, args=(full_meta,)),
                    threading.Thread(target=reader_job),
                    threading.Thread(target=reader_job),
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

                self.assertEqual(errors, [])
                final_segs = object_labels.mmap_mesh_segments(cache_file)
                final_by_id = {s.segment_id: s for s in final_segs}
                self.assertEqual(set(final_by_id), {"20260926044226", "20260602204401"})
                np.testing.assert_allclose(final_by_id["20260926044226"].zyx[..., 0], self.zs - 0.375, atol=1e-3)
                np.testing.assert_allclose(final_by_id["20260602204401"].zyx[..., 0], self.zs - 0.375, atol=1e-3)
                self.assertEqual(final_by_id["20260602204401"].n_ink_points, 4)
                del final_segs, final_by_id
            gc.collect()

    def test_lock_timeout_leaves_published_archive_intact_without_regressing_v2(self):
        import errno

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            cache_file = cache_dir / "PHercParis4_20260411134726_scale2.npz"
            bad_gen19 = _make_legacy_segment("20260926044226", self.zs / 4.0, self.ys / 4.0, self.xs / 4.0)
            bad_ink = _make_legacy_segment(
                "20260602204401",
                self.zs / 4.0,
                self.ys / 4.0,
                self.xs / 4.0,
                ink_state=np.ones((2, 2), dtype=np.int8),
            )
            _write_legacy_unversioned_cache(cache_file, [bad_gen19, bad_ink])

            filtered_meta = cache_dir / "filtered.json"
            filtered_meta.write_text(
                json.dumps(self._make_catalog(include_gen19=True, include_ink_seg=False)), encoding="utf-8"
            )
            full_meta = cache_dir / "full.json"
            full_meta.write_text(
                json.dumps(self._make_catalog(include_gen19=True, include_ink_seg=True)), encoding="utf-8"
            )

            ones_zarr = np.ones((2, 2), dtype=np.uint8)
            with (
                mock.patch.object(object_labels, "_read_tiff", side_effect=self._fake_read_tiff),
                mock.patch.object(object_labels, "_open_ink_zarr_level", return_value=ones_zarr),
            ):
                # 1) When lock cannot be acquired (timeout), writer leaves published archive untouched
                held = threading.Event()
                release = threading.Event()

                def holder():
                    with object_labels._mesh_cache_lock(cache_file, timeout_sec=5.0) as ok:
                        self.assertTrue(ok)
                        held.set()
                        release.wait(5.0)

                t = threading.Thread(target=holder)
                t.start()
                held.wait(5.0)
                orig_lock = object_labels._mesh_cache_lock
                with mock.patch.object(
                    object_labels,
                    "_mesh_cache_lock",
                    side_effect=lambda p, timeout_sec=0.05: orig_lock(p, timeout_sec=0.05),
                ):
                    timed_out = object_labels.load_or_build_volume_meshes(
                        "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                        volume_scale=2,
                        selected_shape=self.selected_shape,
                        metadata_path=filtered_meta,
                        cache_dir=cache_dir,
                    )
                release.set()
                t.join()
                self.assertEqual(len(timed_out), 2)
                self.assertFalse(object_labels._inspect_mesh_cache_versions(cache_file)[0])
                del timed_out

                # 2) Full upgrade completes to v2, then a delayed filtered writer acquires lock and never regresses seg2 to v1
                full_segs = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    metadata_path=full_meta,
                    cache_dir=cache_dir,
                )
                self.assertTrue(object_labels._inspect_mesh_cache_versions(cache_file)[0])
                del full_segs

                # Even if a stale paused filtered writer had inspected cache_state earlier when both were v1:
                stale_state = (False, {"20260926044226": 1, "20260602204401": 1})
                with mock.patch.object(object_labels, "_inspect_mesh_cache_versions", return_value=stale_state):
                    late_filtered = object_labels.load_or_build_volume_meshes(
                        "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                        volume_scale=2,
                        selected_shape=self.selected_shape,
                        metadata_path=filtered_meta,
                        cache_dir=cache_dir,
                    )
                self.assertEqual(len(late_filtered), 2)
                del late_filtered
                is_v2, vers = object_labels._inspect_mesh_cache_versions(cache_file)
                self.assertTrue(is_v2)
                self.assertEqual(vers, {"20260926044226": 2, "20260602204401": 2})
            gc.collect()

    def test_memory_error_during_rebuild_falls_back_to_warm_cache(self):
        catalog = self._make_catalog(include_gen19=True)
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            meta_path = cache_dir / "metadata.json"
            meta_path.write_text(json.dumps(catalog), encoding="utf-8")
            cache_file = cache_dir / "PHercParis4_20260411134726_scale2.npz"
            seg0 = _make_legacy_segment("20260926044226", self.zs / 4.0, self.ys / 4.0, self.xs / 4.0)
            _write_legacy_unversioned_cache(cache_file, [seg0])

            with (
                mock.patch.object(object_labels, "_read_tiff", side_effect=self._fake_read_tiff),
                mock.patch.object(object_labels, "build_mesh_segment_from_arrays", side_effect=MemoryError("3.5 GB cap")),
            ):
                warm = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    metadata_path=meta_path,
                    cache_dir=cache_dir,
                )
            self.assertEqual(len(warm), 1)
            np.testing.assert_allclose(warm[0].zyx[..., 0], self.zs / 4.0, atol=1e-3)
            self.assertFalse(object_labels._inspect_mesh_cache_versions(cache_file)[0])
            del warm
            gc.collect()

    def test_enospc_on_sidecar_write_and_rename_preserves_warm_cache_and_reuses_legacy_sidecar(self):
        import errno

        catalog = self._make_catalog(include_gen19=True)
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            meta_path = cache_dir / "metadata.json"
            meta_path.write_text(json.dumps(catalog), encoding="utf-8")
            cache_file = cache_dir / "PHercParis4_20260411134726_scale2.npz"
            seg0 = _make_legacy_segment("20260926044226", self.zs / 4.0, self.ys / 4.0, self.xs / 4.0)
            _write_legacy_unversioned_cache(cache_file, [seg0])

            # Pre-create main-style legacy sidecar (<cache>.mmap/segments.json + 00000/*.npy without .fingerprint)
            legacy_mmap = cache_dir / "PHercParis4_20260411134726_scale2.npz.mmap"
            (legacy_mmap / "00000").mkdir(parents=True)
            for name in object_labels.MeshSegment._MAPPED:
                np.save(legacy_mmap / "00000" / f"{name}.npy", np.ascontiguousarray(getattr(seg0, name)))
            (legacy_mmap / "segments.json").write_text(
                json.dumps([
                    dict(
                        segment_id=seg0.segment_id,
                        bbox_lo=seg0.bbox_lo.tolist(),
                        bbox_hi=seg0.bbox_hi.tolist(),
                        has_ink=seg0.has_ink,
                        tile_size=seg0.tile_size,
                        n_valid_points=seg0.n_valid_points,
                        n_ink_points=seg0.n_ink_points,
                    )
                ]),
                encoding="utf-8",
            )

            enospc = OSError(errno.ENOSPC, "No space left on device")

            # 1) ENOSPC at np.save during upgrade leaves legacy archive & sidecar intact and serves warm cache
            with (
                mock.patch.object(object_labels, "_read_tiff", side_effect=self._fake_read_tiff),
                mock.patch.object(np, "save", side_effect=enospc),
            ):
                warm1 = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    metadata_path=meta_path,
                    cache_dir=cache_dir,
                )
                # Subsequent cache-only load while ENOSPC persists also succeeds with zero disk writes
                warm_cache_only = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    cache_dir=cache_dir,
                )
            self.assertEqual(len(warm1), 1)
            self.assertEqual(len(warm_cache_only), 1)
            self.assertFalse(object_labels._inspect_mesh_cache_versions(cache_file)[0])
            del warm1, warm_cache_only

            # 2) ENOSPC at sidecar directory Path.rename also does not publish orphan v2 archive
            orig_rename = Path.rename

            def fail_sidecar_rename(self_path: Path, target: Path):
                if ".mmap" in target.name:
                    raise enospc
                return orig_rename(self_path, target)

            with (
                mock.patch.object(object_labels, "_read_tiff", side_effect=self._fake_read_tiff),
                mock.patch.object(Path, "rename", new=fail_sidecar_rename),
            ):
                warm2 = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    metadata_path=meta_path,
                    cache_dir=cache_dir,
                )
            self.assertEqual(len(warm2), 1)
            self.assertFalse(object_labels._inspect_mesh_cache_versions(cache_file)[0])
            del warm2

            with mock.patch.object(np, "save", side_effect=enospc):
                warm_after_rename_fail = object_labels.mmap_mesh_segments(cache_file)
            self.assertEqual(len(warm_after_rename_fail), 1)
            del warm_after_rename_fail
            gc.collect()

    def test_fresh_build_uses_root_sidecar_layout_compatible_with_main(self):
        catalog = self._make_catalog(include_gen19=True)
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            meta_path = cache_dir / "metadata.json"
            meta_path.write_text(json.dumps(catalog), encoding="utf-8")
            with mock.patch.object(object_labels, "_read_tiff", side_effect=self._fake_read_tiff):
                segs = object_labels.load_or_build_volume_meshes(
                    "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726.zarr",
                    volume_scale=2,
                    selected_shape=self.selected_shape,
                    metadata_path=meta_path,
                    cache_dir=cache_dir,
                )
            root_mmap = cache_dir / "PHercParis4_20260411134726_scale2.npz.mmap"
            self.assertTrue((root_mmap / "segments.json").is_file())
            self.assertTrue((root_mmap / "00000" / "zyx.npy").is_file())
            self.assertEqual(Path(segs[0].mmap_dir), root_mmap / "00000")
            del segs
            gc.collect()


if __name__ == "__main__":
    unittest.main()
