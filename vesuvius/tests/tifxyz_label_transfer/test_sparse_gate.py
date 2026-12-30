from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from vesuvius.tifxyz_label_transfer.sparse_gate import (
    DEFAULT_MAX_ACTIVE_FRACTION,
    MAX_VALIDATED_CANVAS_AXIS,
    guarded_stored_bounds,
    occupied_label_blocks,
    plan_nonzero_label_tiles,
)

try:
    import vc_reader  # noqa: F401
    from vesuvius.tifxyz_label_transfer.core import Surface, transfer_array

    HAS_VC_READER = True
except ImportError:
    HAS_VC_READER = False


def _simulate_binary32_label_indices(
    uv_rows: np.ndarray,
    uv_cols: np.ndarray,
    uv_valid: np.ndarray,
    tile: tuple[int, int, int, int],
    *,
    source_stored_shape: tuple[int, int],
    label_shape: tuple[int, int],
    output_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate binary32 pixelCenter + bilinear UV pullback + label indexing."""

    r0, r1, c0, c1 = tile
    tgt_h, tgt_w = uv_rows.shape
    src_h, src_w = source_stored_shape
    lbl_h, lbl_w = label_shape
    out_h, out_w = output_shape

    # Match C++ binary32 pixelCenter and bilinear clamping.
    py = (
        (np.arange(r0, r1, dtype=np.float32) + np.float32(0.5))
        * np.float32(tgt_h)
        / np.float32(out_h)
    )
    px = (
        (np.arange(c0, c1, dtype=np.float32) + np.float32(0.5))
        * np.float32(tgt_w)
        / np.float32(out_w)
    )
    py_c = np.clip(py, np.float32(0.0), np.float32(tgt_h - 1))
    px_c = np.clip(px, np.float32(0.0), np.float32(tgt_w - 1))

    y0 = np.floor(py_c).astype(np.int64)
    x0 = np.floor(px_c).astype(np.int64)
    y1 = np.minimum(y0 + 1, tgt_h - 1)
    x1 = np.minimum(x0 + 1, tgt_w - 1)
    wy = (py_c - y0.astype(np.float32))[:, None]
    wx = (px_c - x0.astype(np.float32))[None, :]

    r_f32 = uv_rows.astype(np.float32)
    c_f32 = uv_cols.astype(np.float32)
    v00 = uv_valid[np.ix_(y0, x0)]
    v01 = uv_valid[np.ix_(y0, x1)]
    v10 = uv_valid[np.ix_(y1, x0)]
    v11 = uv_valid[np.ix_(y1, x1)]
    ok = v00 & v01 & v10 & v11

    w00 = (np.float32(1.0) - wy) * (np.float32(1.0) - wx)
    w01 = (np.float32(1.0) - wy) * wx
    w10 = wy * (np.float32(1.0) - wx)
    w11 = wy * wx

    mapped_r = (
        w00 * r_f32[np.ix_(y0, x0)]
        + w01 * r_f32[np.ix_(y0, x1)]
        + w10 * r_f32[np.ix_(y1, x0)]
        + w11 * r_f32[np.ix_(y1, x1)]
    )
    mapped_c = (
        w00 * c_f32[np.ix_(y0, x0)]
        + w01 * c_f32[np.ix_(y0, x1)]
        + w10 * c_f32[np.ix_(y1, x0)]
        + w11 * c_f32[np.ix_(y1, x1)]
    )
    lr = np.floor(
        mapped_r * np.float32(lbl_h) / np.float32(src_h)
    ).astype(np.int64)
    lc = np.floor(
        mapped_c * np.float32(lbl_w) / np.float32(src_w)
    ).astype(np.int64)
    in_bounds = ok & (lr >= 0) & (lr < lbl_h) & (lc >= 0) & (lc < lbl_w)
    return lr[in_bounds], lc[in_bounds]


class GuardedStoredBoundsTests(unittest.TestCase):
    def test_contains_all_binary32_bilinear_neighbors(self) -> None:
        cases = [
            (2, 2, 0, 1),
            (2, 2, 1, 2),
            (17, 131, 0, 16),
            (17, 131, 112, 131),
            (190, 3800, 512, 1024),
            (9997, 199_993, 0, 512),
            (9997, 199_993, 199_680, 199_993),
            (10_000, MAX_VALIDATED_CANVAS_AXIS, 199_500, MAX_VALIDATED_CANVAS_AXIS),
        ]
        for stored, canvas, start, end in cases:
            lo, hi = guarded_stored_bounds(start, end, stored, canvas)
            self.assertGreaterEqual(lo, 0)
            self.assertLessEqual(hi, stored)
            self.assertLess(lo, hi)
            idx = np.arange(start, end, dtype=np.float32)
            coord = np.clip(
                (idx + np.float32(0.5)) * np.float32(stored) / np.float32(canvas),
                np.float32(0.0),
                np.float32(stored - 1),
            )
            n0 = np.floor(coord).astype(np.int64)
            n1 = np.minimum(n0 + 1, stored - 1)
            self.assertLessEqual(lo, int(n0.min()))
            self.assertGreater(hi, int(n1.max()))

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            guarded_stored_bounds(0, 1, 1, 10)
        with self.assertRaises(ValueError):
            guarded_stored_bounds(5, 5, 4, 10)
        with self.assertRaises(ValueError):
            guarded_stored_bounds(0, 11, 4, 10)
        with self.assertRaises(ValueError):
            guarded_stored_bounds(0, 1, 4, 0)


class OccupiedLabelBlocksTests(unittest.TestCase):
    def test_union_across_planes_and_nonzero_fill(self) -> None:
        a = np.full((25, 30), 7, dtype=np.uint8)
        b = np.full((25, 30), 7, dtype=np.uint16)
        a[0, 0] = 255
        b[24, 29] = 12
        blocks = occupied_label_blocks([a, b], block_size=8, fill_value=7)
        self.assertEqual(blocks, {(0, 0), (3, 3)})

    def test_all_fill_returns_empty_set(self) -> None:
        arr = np.zeros((17, 19), dtype=np.uint8)
        self.assertEqual(occupied_label_blocks([arr], block_size=8), set())

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            occupied_label_blocks([])
        with self.assertRaises(ValueError):
            occupied_label_blocks([np.zeros((4, 4))], block_size=0)
        with self.assertRaises(ValueError):
            occupied_label_blocks([np.zeros((4, 4)), np.zeros((4, 5))])


class PlanNonzeroLabelTilesTests(unittest.TestCase):
    def test_soundness_on_wavy_gapped_and_folded_uv_fields(self) -> None:
        src_shape = (18, 22)
        tgt_shape = (20, 24)
        lbl_shape = (144, 176)
        out_shape = (160, 192)
        tile_size = 16
        block_size = 16

        yy, xx = np.meshgrid(
            np.linspace(0.0, src_shape[0] - 1.0, tgt_shape[0], dtype=np.float32),
            np.linspace(0.0, src_shape[1] - 1.0, tgt_shape[1], dtype=np.float32),
            indexing="ij",
        )
        uv_rows = np.clip(
            yy + np.float32(0.8) * np.sin(xx / np.float32(2.5)),
            np.float32(0.0),
            np.float32(src_shape[0] - 1.0),
        )
        uv_cols = np.clip(
            xx + np.float32(0.9) * np.cos(yy / np.float32(2.0)),
            np.float32(0.0),
            np.float32(src_shape[1] - 1.0),
        )
        # Introduce a fold-like jump in one corner and an invalid hole in another.
        uv_rows[15:, 18:] = np.float32(2.25)
        uv_valid = np.ones(tgt_shape, dtype=bool)
        uv_valid[4:7, 12:16] = False

        label = np.zeros(lbl_shape, dtype=np.uint8)
        label[16:30, 32:44] = 255
        label[128:140, 160:172] = 1
        blocks = occupied_label_blocks([label], block_size=block_size)

        plan = plan_nonzero_label_tiles(
            uv_rows,
            uv_cols,
            uv_valid,
            source_stored_shape=src_shape,
            label_shape=lbl_shape,
            output_shape=out_shape,
            occupied_blocks=blocks,
            tile_size=tile_size,
            block_size=block_size,
            max_active_fraction=None,
        )
        self.assertFalse(plan.used_dense_fallback)
        self.assertGreater(plan.skipped_tiles, 0)
        kept = set(plan.tiles)
        all_tiles = [
            (r0, min(out_shape[0], r0 + tile_size), c0, min(out_shape[1], c0 + tile_size))
            for r0 in range(0, out_shape[0], tile_size)
            for c0 in range(0, out_shape[1], tile_size)
        ]
        for tile in all_tiles:
            if tile in kept:
                continue
            lr, lc = _simulate_binary32_label_indices(
                uv_rows,
                uv_cols,
                uv_valid,
                tile,
                source_stored_shape=src_shape,
                label_shape=lbl_shape,
                output_shape=out_shape,
            )
            self.assertFalse(
                np.any(label[lr, lc] != 0),
                f"skipped tile {tile} sampled a nonzero label pixel",
            )

    def test_dense_fallback_triggers_above_threshold(self) -> None:
        src_shape = (10, 10)
        tgt_shape = (10, 10)
        lbl_shape = (64, 64)
        out_shape = (64, 64)
        yy, xx = np.meshgrid(
            np.arange(tgt_shape[0], dtype=np.float32),
            np.arange(tgt_shape[1], dtype=np.float32),
            indexing="ij",
        )
        uv_valid = np.ones(tgt_shape, dtype=bool)
        all_blocks = {(r, c) for r in range(4) for c in range(4)}

        plan = plan_nonzero_label_tiles(
            yy,
            xx,
            uv_valid,
            source_stored_shape=src_shape,
            label_shape=lbl_shape,
            output_shape=out_shape,
            occupied_blocks=all_blocks,
            tile_size=16,
            block_size=16,
            max_active_fraction=DEFAULT_MAX_ACTIVE_FRACTION,
        )
        self.assertTrue(plan.used_dense_fallback)
        self.assertEqual(plan.skipped_tiles, 0)
        self.assertEqual(len(plan.tiles), plan.total_tiles)

    def test_fail_closed_preconditions(self) -> None:
        yy, xx = np.meshgrid(
            np.arange(4, dtype=np.float32),
            np.arange(4, dtype=np.float32),
            indexing="ij",
        )
        valid = np.ones((4, 4), dtype=bool)
        common = dict(
            source_stored_shape=(4, 4),
            label_shape=(32, 32),
            output_shape=(32, 32),
            occupied_blocks={(0, 0)},
            tile_size=16,
            block_size=16,
        )

        with self.assertRaises(ValueError):
            plan_nonzero_label_tiles(yy, xx, valid, fill_seams=True, **common)
        with self.assertRaises(ValueError):
            plan_nonzero_label_tiles(
                yy, xx, valid, label_offset_yx=(1.0, 0.0), **common
            )
        with self.assertRaises(ValueError):
            plan_nonzero_label_tiles(
                yy,
                xx,
                valid,
                source_stored_shape=(4, 4),
                label_shape=(MAX_VALIDATED_CANVAS_AXIS + 1, 32),
                output_shape=(32, 32),
                occupied_blocks={(0, 0)},
            )
        bad_uv = yy.copy()
        bad_uv[1, 1] = np.nan
        with self.assertRaises(ValueError):
            plan_nonzero_label_tiles(bad_uv, xx, valid, **common)
        oob_uv = yy.copy()
        oob_uv[1, 1] = 99.0
        with self.assertRaises(ValueError):
            plan_nonzero_label_tiles(oob_uv, xx, valid, **common)
        with self.assertRaises(ValueError):
            plan_nonzero_label_tiles(
                yy,
                xx,
                valid,
                source_stored_shape=(4, 4),
                label_shape=(32, 32),
                output_shape=(32, 32),
                occupied_blocks={(9, 0)},
                tile_size=16,
                block_size=16,
            )


@unittest.skipUnless(HAS_VC_READER, "requires compiled vc_reader extension")
class TransferArraySparseGateTests(unittest.TestCase):
    def _wavy_surface(self, height: int, width: int, seed: int = 5) -> Surface:
        rows, cols = np.meshgrid(
            np.arange(height, dtype=np.float64),
            np.arange(width, dtype=np.float64),
            indexing="ij",
        )
        rng = np.random.default_rng(seed)
        valid = rng.random((height, width)) > 0.05
        valid[[0, -1], :] = True
        valid[:, [0, -1]] = True
        return Surface(
            x=cols + 0.15 * np.sin(rows / 2.5),
            y=rows + 0.12 * np.cos(cols / 3.0),
            z=10.0 + 0.25 * np.sin(cols / 2.7) + 0.2 * np.cos(rows / 3.1),
            valid=valid,
        )

    def test_transfer_array_sparse_matches_dense_bit_for_bit(self) -> None:
        source = self._wavy_surface(16, 20, seed=11)
        target = self._wavy_surface(16, 20, seed=11)
        label_shape = (128, 160)
        output_shape = (128, 160)
        primary = np.zeros(label_shape, dtype=np.uint8)
        primary[8:20, 12:28] = 255
        secondary = np.zeros(label_shape, dtype=np.uint16)
        secondary[100:112, 130:144] = 42

        dense_extra = np.zeros(output_shape, dtype=np.uint16)
        dense_out, _, _, _ = transfer_array(
            source,
            target,
            primary,
            output_shape=output_shape,
            tile_size=16,
            workers=1,
            additional_source_labels=[secondary],
            additional_outputs=[dense_extra],
        )

        sparse_out_buf = np.full(output_shape, 77, dtype=np.uint8)
        sparse_extra_buf = np.full(output_shape, 99, dtype=np.uint16)
        from vesuvius.tifxyz_label_transfer import native as native_mod

        rasterized_tiles: list[tuple[int, int, int, int]] = []
        orig_rasterize = native_mod.NativeRasterizer.rasterize

        def spy_rasterize(self_r, bounds):
            rasterized_tiles.append(bounds)
            return orig_rasterize(self_r, bounds)

        with mock.patch.object(
            native_mod.NativeRasterizer, "rasterize", spy_rasterize
        ):
            sparse_out, sparse_valid, _, sparse_stats = transfer_array(
                source,
                target,
                primary,
                output_shape=output_shape,
                output=sparse_out_buf,
                tile_size=16,
                workers=1,
                additional_source_labels=[secondary],
                additional_outputs=[sparse_extra_buf],
                skip_empty_label_tiles=True,
                sparse_block_size=16,
                sparse_max_active_fraction=None,
            )

        total_tiles = (output_shape[0] // 16) * (output_shape[1] // 16)
        self.assertLess(len(rasterized_tiles), total_tiles)
        assert dense_out is not None and sparse_out is not None
        np.testing.assert_array_equal(sparse_out, dense_out)
        np.testing.assert_array_equal(sparse_extra_buf, dense_extra)
        self.assertIsNone(sparse_valid)
        self.assertGreater(sparse_stats.skipped_pixels, 0)
        self.assertIsNone(sparse_stats.as_dict()["mapping_coverage"])

    def test_transfer_array_sparse_streaming_preserves_row_major_tiles(self) -> None:
        source = self._wavy_surface(12, 12, seed=3)
        target = self._wavy_surface(12, 12, seed=3)
        primary = np.zeros((96, 96), dtype=np.uint8)
        primary[4:12, 4:12] = 1

        dense_tiles: dict[tuple[int, int, int, int], np.ndarray] = {}
        transfer_array(
            source,
            target,
            primary,
            output_shape=(96, 96),
            tile_size=16,
            workers=1,
            materialize_output=False,
            tile_callback=lambda b, lbls, _v: dense_tiles.__setitem__(
                b, lbls[0].copy()
            ),
        )

        streamed_bounds: list[tuple[int, int, int, int]] = []
        sparse_tiles: dict[tuple[int, int, int, int], np.ndarray] = {}

        skipped_bounds: list[tuple[int, int, int, int]] = []

        def on_tile(bounds, labels, validity):
            streamed_bounds.append(bounds)
            sparse_tiles[bounds] = labels[0].copy()
            if validity is None:
                skipped_bounds.append(bounds)

        transfer_array(
            source,
            target,
            primary,
            output_shape=(96, 96),
            tile_size=16,
            workers=1,
            materialize_output=False,
            tile_callback=on_tile,
            skip_empty_label_tiles=True,
            sparse_block_size=16,
            sparse_max_active_fraction=None,
        )

        self.assertEqual(streamed_bounds, list(dense_tiles.keys()))
        self.assertTrue(skipped_bounds)
        for bounds, expected in dense_tiles.items():
            np.testing.assert_array_equal(sparse_tiles[bounds], expected)

    def test_transfer_array_rejects_unsound_sparse_combinations(self) -> None:
        source = self._wavy_surface(6, 6, seed=1)
        target = self._wavy_surface(6, 6, seed=1)
        primary = np.zeros((32, 32), dtype=np.uint8)

        with self.assertRaises(ValueError):
            transfer_array(
                source,
                target,
                primary,
                fill_seams=True,
                skip_empty_label_tiles=True,
            )
        with self.assertRaises(ValueError):
            transfer_array(
                source,
                target,
                primary,
                label_offset_yx=(0.5, 0.0),
                skip_empty_label_tiles=True,
            )
        with self.assertRaises(ValueError):
            transfer_array(
                source,
                target,
                primary,
                output_shape=(32, 32),
                valid_output=np.zeros((32, 32), dtype=np.uint8),
                skip_empty_label_tiles=True,
            )
        with self.assertRaises(ValueError):
            transfer_array(
                source,
                target,
                primary,
                output_shape=(32, 32),
                distance_output=np.full((32, 32), np.inf, dtype=np.float32),
                skip_empty_label_tiles=True,
            )


if __name__ == "__main__":
    unittest.main()
