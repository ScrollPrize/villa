from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import vesuvius.ink_detection.stos.grow as grow_mod
from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity
from vesuvius.ink_detection.stos.grow import (
    CONVERGENCE_CHECK_STRIDE,
    _neighbours,
    _piece_read_bbox,
    face_geodesic_distance,
    infer_patch_points,
    minimax_band_reach,
)
from vesuvius.ink_detection.stos.infer import infer_bbox
from vesuvius.ink_detection.stos.model import save_checkpoint, stos, stos_config, teacher_copy
from vesuvius.ink_detection.volume_io import read_bbox_with_padding


class _CountingVolume:
    def __init__(self, data_DHW: np.ndarray) -> None:
        self.data_DHW = data_DHW
        self.shape = data_DHW.shape
        self.dtype = data_DHW.dtype
        self.getitem_calls = 0
        self.read_regions_calls = 0

    def __getitem__(self, selection: tuple[slice, slice, slice]) -> np.ndarray:
        self.getitem_calls += 1
        return self.data_DHW[selection].copy()

    def read_regions(self, regions, *, out=None):
        self.read_regions_calls += 1
        results = []
        for idx, (start_3, size_3) in enumerate(regions):
            z0, y0, x0 = (int(v) for v in start_3)
            dz, dy, dx = (int(v) for v in size_3)
            view_DHW = self.data_DHW[z0 : z0 + dz, y0 : y0 + dy, x0 : x0 + dx]
            if out is None:
                results.append(view_DHW.copy())
            else:
                out[idx][...] = view_DHW
                results.append(out[idx])
        return results


def _tiny_model(*, field_stride: int = 4, ink_head: str = "linear", view_side: int = 64, seed: int = 0) -> stos:
    torch.manual_seed(seed)
    stem = "strided" if field_stride == 4 else "unet"
    config = stos_config(
        widths=(4, 4, 8, 8, 8, 8),
        blocks=(1, 1, 1, 1, 1, 1),
        stem=stem,
        field_width=8,
        field_stride=field_stride,
        ink_head=ink_head,
        view_side=view_side,
    )
    return stos(config).eval()


@pytest.mark.parametrize(
    ("field_stride", "ink_head", "step", "bbox_6"),
    [
        (4, "linear", 32, (6, 8, 16, 94, 104, 112)),
        (4, "prototypes", 20, (5, 11, 13, 88, 93, 101)),
        (2, "linear", 28, (0, 0, 0, 52, 60, 48)),
        (1, "prototypes", 32, (40, 48, 48, 96, 104, 104)),
    ],
)
def test_infer_patch_points_matches_infer_bbox(
    field_stride: int,
    ink_head: str,
    step: int,
    bbox_6: tuple[int, int, int, int, int, int],
) -> None:
    model = _tiny_model(field_stride=field_stride, ink_head=ink_head, view_side=64, seed=3)
    rng = np.random.default_rng(11)
    vol_DHW = rng.integers(30, 230, size=(96, 112, 112), dtype=np.uint8)
    # Zero out full 8x8 MASK_TILE blocks and leave a sparse single-pixel valid tile.
    vol_DHW[:, 16:32, 16:32] = 0
    vol_DHW[:, 48:56, 56:64] = 0
    vol_DHW[:, 50, 58] = 180
    vol = _CountingVolume(vol_DHW)

    device = torch.device("cpu")
    side = model.config.view_side
    dz, dy, dx = bbox_6[3] - bbox_6[0], bbox_6[4] - bbox_6[1], bbox_6[5] - bbox_6[2]
    read_bbox_6 = _piece_read_bbox(bbox_6, side=side, field_stride=field_stride, step=step)
    oy0, ox0 = bbox_6[1] - read_bbox_6[1], bbox_6[2] - read_bbox_6[2]

    raw_np_DHW, _ = read_bbox_with_padding(vol, read_bbox_6, fill_value=0)
    assert vol.getitem_calls == 1
    assert vol.read_regions_calls == 0

    raw_t_DHW = torch.from_numpy(raw_np_DHW)
    full_valid_DHW = tile_validity(raw_t_DHW, MASK_TILE)[:, oy0:, ox0:]
    full_ct_DHW = torch.where(full_valid_DHW, normalize_raw_ct(raw_t_DHW[:, oy0:, ox0:]), 0.0)

    pts_np_P3 = np.column_stack(
        [
            rng.integers(0, dz, size=600),
            rng.integers(0, dy, size=600),
            rng.integers(0, dx, size=600),
        ]
    )
    # Explicitly include corners and last-voxel edges of the patch bbox.
    corners_P3 = np.array(
        [
            [0, 0, 0],
            [dz - 1, dy - 1, dx - 1],
            [0, dy - 1, dx - 1],
            [dz - 1, 0, 0],
        ],
        dtype=np.int64,
    )
    patch_P3 = torch.from_numpy(np.vstack([corners_P3, pts_np_P3]).astype(np.int64))

    got_P = infer_patch_points(
        model,
        full_ct_DHW,
        full_valid_DHW,
        patch_P3,
        (dz, dy, dx),
        batch_size=3,
        step=step,
        use_autocast=False,
    )
    assert vol.getitem_calls == 1
    assert vol.read_regions_calls == 0

    ref_DHW = torch.from_numpy(
        infer_bbox(
            model,
            vol,
            bbox_6,
            batch_size=3,
            step=step,
            device=device,
            use_autocast=False,
        )
    )
    ref_P = ref_DHW[patch_P3[:, 0], patch_P3[:, 1], patch_P3[:, 2]]
    torch.testing.assert_close(got_P, ref_P, atol=1e-5, rtol=1e-5)


def test_infer_patch_points_skips_empty_and_non_overlapping_windows() -> None:
    model = _tiny_model(field_stride=4, ink_head="linear", view_side=64, seed=5)
    rng = np.random.default_rng(19)
    vol_DHW = rng.integers(50, 220, size=(144, 144, 144), dtype=np.uint8)
    vol_DHW[:, 0:16, 0:16] = 0
    vol = _CountingVolume(vol_DHW)

    bbox_6 = (0, 0, 0, 128, 128, 128)
    dz, dy, dx = 128, 128, 128
    step = 32
    read_bbox_6 = _piece_read_bbox(bbox_6, side=64, field_stride=4, step=step)
    raw_np_DHW, _ = read_bbox_with_padding(vol, read_bbox_6, fill_value=0)
    raw_t_DHW = torch.from_numpy(raw_np_DHW)
    full_valid_DHW = tile_validity(raw_t_DHW, MASK_TILE)
    full_ct_DHW = torch.where(full_valid_DHW, normalize_raw_ct(raw_t_DHW), 0.0)

    evaluated_windows = 0
    orig_forward = model.forward

    def _counting_forward(ct_VDHW: torch.Tensor, valid_VDHW: torch.Tensor, spacing_V=None) -> torch.Tensor:
        nonlocal evaluated_windows
        evaluated_windows += int(ct_VDHW.shape[0])
        return orig_forward(ct_VDHW, valid_VDHW, spacing_V)

    model.forward = _counting_forward  # type: ignore[method-assign]

    # Empty patch -> 0 model evaluations.
    empty_P = infer_patch_points(
        model,
        full_ct_DHW,
        full_valid_DHW,
        torch.empty((0, 3), dtype=torch.int64),
        (dz, dy, dx),
        batch_size=4,
        step=step,
        use_autocast=False,
    )
    assert empty_P.shape == (0,)
    assert evaluated_windows == 0

    # Patch entirely inside zeroed MASK_TILE block [0:16, 0:16] -> 0 model evaluations.
    invalid_pts_P3 = torch.tensor([[4, 4, 4], [10, 12, 8]], dtype=torch.int64)
    inv_P = infer_patch_points(
        model,
        full_ct_DHW,
        full_valid_DHW,
        invalid_pts_P3,
        (dz, dy, dx),
        batch_size=4,
        step=step,
        use_autocast=False,
    )
    assert torch.equal(inv_P, torch.zeros(2, dtype=torch.float32))
    assert evaluated_windows == 0

    # Patch restricted to corner [0..10, 20..28, 20..28] in a 3x3x3 = 27-window grid:
    # only windows with sz == 0, sy == 0, sx == 0 cover z < 11, y < 29, x < 29 -> 1 window instead of 27!
    corner_pts_P3 = torch.tensor([[2, 20, 20], [8, 24, 26], [10, 28, 28]], dtype=torch.int64)
    got_corner_P = infer_patch_points(
        model,
        full_ct_DHW,
        full_valid_DHW,
        corner_pts_P3,
        (dz, dy, dx),
        batch_size=4,
        step=step,
        use_autocast=False,
    )
    assert evaluated_windows == 1

    model.forward = orig_forward  # type: ignore[method-assign]
    ref_DHW = torch.from_numpy(
        infer_bbox(
            model,
            vol,
            bbox_6,
            batch_size=4,
            step=step,
            device=torch.device("cpu"),
            use_autocast=False,
        )
    )
    ref_corner_P = ref_DHW[corner_pts_P3[:, 0], corner_pts_P3[:, 1], corner_pts_P3[:, 2]]
    torch.testing.assert_close(got_corner_P, ref_corner_P, atol=1e-5, rtol=1e-5)


def test_face_geodesic_distance_batched_convergence_is_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    # Build a serpentine 2D sheet ribbon embedded in 3D requiring > 80 geodesic hops,
    # plus a sharp normal flip barrier (> 30 deg) to exercise normal gating.
    shape_3 = (8, 32, 32)
    coords = []
    normals = []
    for row in range(0, 30, 3):
        xs = range(1, 30) if (row // 3) % 2 == 0 else range(29, 0, -1)
        for x in xs:
            coords.append((4, row, x))
            normals.append((1.0, 0.0, 0.0))
        if row + 3 < 30:
            turn_x = 29 if (row // 3) % 2 == 0 else 1
            for ry in (row + 1, row + 2):
                coords.append((4, ry, turn_x))
                # Flip normal near the end to block propagation past row 24.
                normals.append((0.0, 1.0, 0.0) if row >= 24 else (1.0, 0.0, 0.0))

    head_G3 = torch.tensor(coords, dtype=torch.int64)
    normal_G3 = torch.tensor(normals, dtype=torch.float32)
    index_DHW = torch.full(shape_3, -1, dtype=torch.int64)
    index_DHW[head_G3[:, 0], head_G3[:, 1], head_G3[:, 2]] = torch.arange(len(head_G3), dtype=torch.int64)
    neighbour_GO = _neighbours(index_DHW, head_G3)

    start_G = torch.zeros(len(head_G3), dtype=torch.bool)
    start_G[0] = True

    orig_equal = torch.equal
    equal_calls = 0

    def _counting_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
        nonlocal equal_calls
        equal_calls += 1
        return orig_equal(a, b)

    monkeypatch.setattr(torch, "equal", _counting_equal)

    equal_calls = 0
    ref_G = face_geodesic_distance(start_G, normal_G3, neighbour_GO, reach=250.0, check_stride=1)
    single_step_syncs = equal_calls
    assert single_step_syncs > 70

    equal_calls = 0
    got_G = face_geodesic_distance(
        start_G,
        normal_G3,
        neighbour_GO,
        reach=250.0,
        check_stride=CONVERGENCE_CHECK_STRIDE,
    )
    batched_syncs = equal_calls
    assert torch.equal(got_G, ref_G)
    assert batched_syncs <= (single_step_syncs // CONVERGENCE_CHECK_STRIDE) + 1

    # Edge cases: empty graph, no-start graph, reach == 0, negative reach.
    empty_G = face_geodesic_distance(
        torch.empty(0, dtype=torch.bool),
        torch.empty((0, 3), dtype=torch.float32),
        torch.empty((0, 26), dtype=torch.int64),
        reach=16.0,
    )
    assert empty_G.shape == (0,)

    no_start_G = torch.zeros(len(head_G3), dtype=torch.bool)
    assert torch.equal(
        face_geodesic_distance(no_start_G, normal_G3, neighbour_GO, reach=64.0, check_stride=16),
        face_geodesic_distance(no_start_G, normal_G3, neighbour_GO, reach=64.0, check_stride=1),
    )
    assert torch.equal(
        face_geodesic_distance(start_G, normal_G3, neighbour_GO, reach=0.0, check_stride=16),
        face_geodesic_distance(start_G, normal_G3, neighbour_GO, reach=0.0, check_stride=1),
    )
    assert torch.equal(
        face_geodesic_distance(start_G, normal_G3, neighbour_GO, reach=-1.0, check_stride=16),
        face_geodesic_distance(start_G, normal_G3, neighbour_GO, reach=-1.0, check_stride=1),
    )


def test_minimax_band_reach_batched_convergence_is_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    shape_3 = (6, 30, 30)
    coords = []
    for row in range(0, 28, 3):
        xs = range(1, 28) if (row // 3) % 2 == 0 else range(27, 0, -1)
        for x in xs:
            coords.append((3, row, x))
        if row + 3 < 28:
            turn_x = 27 if (row // 3) % 2 == 0 else 1
            coords.append((3, row + 1, turn_x))
            coords.append((3, row + 2, turn_x))

    patch_P3 = torch.tensor(coords, dtype=torch.int64)
    p_count = len(patch_P3)
    index_DHW = torch.full(shape_3, -1, dtype=torch.int64)
    index_DHW[patch_P3[:, 0], patch_P3[:, 1], patch_P3[:, 2]] = torch.arange(p_count, dtype=torch.int64)
    neighbour_PO = _neighbours(index_DHW, patch_P3)

    rng = np.random.default_rng(23)
    eligible_P = torch.from_numpy(rng.random(p_count) > 0.05)
    # Guarantee a long connected eligible chain along the first 180 vertices.
    eligible_P[:180] = True
    source_P = torch.zeros(p_count, dtype=torch.bool)
    source_P[0] = True
    level_P = torch.from_numpy((np.arange(p_count) * 4 // p_count).astype(np.int64))
    # Insert a high-band bottleneck mid-chain to verify minimax propagation.
    level_P[60] = 3
    never = 4

    orig_equal = torch.equal
    equal_calls = 0

    def _counting_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
        nonlocal equal_calls
        equal_calls += 1
        return orig_equal(a, b)

    monkeypatch.setattr(torch, "equal", _counting_equal)

    equal_calls = 0
    ref_P = minimax_band_reach(eligible_P, source_P, level_P, neighbour_PO, never, check_stride=1)
    single_step_syncs = equal_calls
    assert single_step_syncs > 65

    equal_calls = 0
    got_P = minimax_band_reach(
        eligible_P,
        source_P,
        level_P,
        neighbour_PO,
        never,
        check_stride=CONVERGENCE_CHECK_STRIDE,
    )
    batched_syncs = equal_calls
    assert got_P.dtype == torch.int16
    assert torch.equal(got_P, ref_P)
    assert batched_syncs <= (single_step_syncs // CONVERGENCE_CHECK_STRIDE) + 1

    # Edge cases: empty patch & no-source patch.
    empty_reach = minimax_band_reach(
        torch.empty(0, dtype=torch.bool),
        torch.empty(0, dtype=torch.bool),
        torch.empty(0, dtype=torch.int64),
        torch.empty((0, 26), dtype=torch.int64),
        never,
    )
    assert empty_reach.shape == (0,)
    assert empty_reach.dtype == torch.int16

    no_src_P = torch.zeros(p_count, dtype=torch.bool)
    assert torch.equal(
        minimax_band_reach(eligible_P, no_src_P, level_P, neighbour_PO, never, check_stride=16),
        minimax_band_reach(eligible_P, no_src_P, level_P, neighbour_PO, never, check_stride=1),
    )


def test_grow_main_single_read_per_piece_matches_infer_bbox_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_model(field_stride=4, ink_head="linear", view_side=64, seed=29)
    # Scale linear head so random decoder features span both < low_threshold and > high_threshold.
    with torch.no_grad():
        model.ink.linear.weight.zero_()
        model.ink.linear.weight[0, ::2] = 3.0
        model.ink.linear.weight[0, 1::2] = -3.0
    teacher = teacher_copy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt_path, model, teacher, opt, update=10)

    # Synthetic volume (112, 144, 144) so piece bboxes sit strictly inside the volume on upper bounds,
    # exercising real non-zero window-halo reads beyond bbox_6[3:].
    vol_DHW = np.zeros((112, 144, 144), dtype=np.uint8)
    rng = np.random.default_rng(31)
    vol_DHW[46:57, 16:128, 16:128] = rng.integers(160, 240, size=(11, 112, 112), dtype=np.uint8)

    # Two seed scribbles on the top face (z=46): one ink, one no_ink.
    pts_ink = np.array([[46.0, 40.0, 40.0], [46.0, 40.0, 43.0]], dtype=np.float32)
    pts_neg = np.array([[46.0, 88.0, 88.0], [46.0, 88.0, 91.0]], dtype=np.float32)
    flat_pts = np.vstack([pts_ink, pts_neg]).ravel()
    inner = pa.FixedSizeListArray.from_arrays(pa.array(flat_pts, type=pa.float32()), 3)
    pts_col = pa.ListArray.from_arrays(pa.array([0, 2, 4], type=pa.int32()), inner)
    labels_path = tmp_path / "seeds.parquet"
    pq.write_table(
        pa.table(
            {
                "scroll": pa.array(["S1", "S1"], type=pa.string()),
                "scribble_id": pa.array(["ink_0", "neg_0"], type=pa.string()),
                "label": pa.array(["ink", "no_ink"], type=pa.string()),
                "grown": pa.array([False, False], type=pa.bool_()),
                "points_zyx": pts_col,
            }
        ),
        labels_path,
    )

    counting_vol = _CountingVolume(vol_DHW)
    monkeypatch.setattr(grow_mod, "try_open_raw_zarr", lambda *_a, **_kw: counting_vol)

    out_fast = tmp_path / "grown_fast.parquet"
    argv_common = [
        "--checkpoint",
        str(ckpt_path),
        "--volume",
        "dummy.zarr",
        "--labels",
        str(labels_path),
        "--radius",
        "12",
        "--high-threshold",
        "0.50",
        "--low-threshold",
        "0.50",
        "--per-band-limit",
        "128",
        "--batch-size",
        "2",
        "--step",
        "32",
        "--device",
        "cpu",
    ]
    grow_mod.main([*argv_common, "--out", str(out_fast)])

    # 2 scribbles -> 2 seed pieces -> exactly 2 single bbox reads and 0 windowed read_regions calls!
    assert counting_vol.getitem_calls == 2
    assert counting_vol.read_regions_calls == 0

    # Reference run swapping infer_patch_points back to upstream infer_bbox on the true full volume + bbox_6.
    ref_vol = _CountingVolume(vol_DHW)
    monkeypatch.setattr(grow_mod, "try_open_raw_zarr", lambda *_a, **_kw: ref_vol)
    seen_bboxes: list[tuple[int, int, int, int, int, int]] = []
    orig_piece_bbox = grow_mod._piece_read_bbox

    def _spy_piece_bbox(bbox_6, **kw):
        seen_bboxes.append(bbox_6)
        return orig_piece_bbox(bbox_6, **kw)

    monkeypatch.setattr(grow_mod, "_piece_read_bbox", _spy_piece_bbox)

    def _ref_infer_patch_points(
        mdl,
        ct_t: torch.Tensor,
        valid_t: torch.Tensor,
        patch_P3: torch.Tensor,
        patch_shape_3: tuple[int, int, int],
        *,
        batch_size: int,
        step: int,
        use_autocast: bool,
    ) -> torch.Tensor:
        prob_np = infer_bbox(
            mdl,
            ref_vol,
            seen_bboxes[-1],
            batch_size=batch_size,
            step=step,
            device=ct_t.device,
            use_autocast=use_autocast,
        )
        return torch.from_numpy(prob_np)[patch_P3[:, 0], patch_P3[:, 1], patch_P3[:, 2]]

    monkeypatch.setattr(grow_mod, "infer_patch_points", _ref_infer_patch_points)
    out_ref = tmp_path / "grown_ref.parquet"
    grow_mod.main([*argv_common, "--out", str(out_ref)])

    tbl_fast = pq.read_table(out_fast)
    tbl_ref = pq.read_table(out_ref)
    assert tbl_fast.num_rows >= 3
    assert any(tbl_fast["grown"].to_pylist())
    assert tbl_fast.equals(tbl_ref)

    # Validation errors on invalid step and batch_size.
    with pytest.raises(ValueError, match="step"):
        grow_mod.main([*argv_common, "--step", "0", "--out", str(tmp_path / "bad_step.parquet")])
    with pytest.raises(ValueError, match="batch_size"):
        grow_mod.main([*argv_common, "--batch-size", "0", "--out", str(tmp_path / "bad_bs.parquet")])


def test_infer_patch_points_forwards_spacing() -> None:
    model = _tiny_model(field_stride=4, ink_head="linear", view_side=64, seed=41)
    seen_spacings: list[torch.Tensor | None] = []
    orig_forward = model.forward

    def _spy_forward(ct_VDHW: torch.Tensor, valid_VDHW: torch.Tensor, spacing_V=None) -> torch.Tensor:
        seen_spacings.append(None if spacing_V is None else spacing_V.detach().clone())
        return orig_forward(ct_VDHW, valid_VDHW, spacing_V)

    model.forward = _spy_forward  # type: ignore[method-assign]
    ct_DHW = torch.ones((64, 64, 64), dtype=torch.float32) * 0.5
    valid_DHW = torch.ones((64, 64, 64), dtype=torch.bool)
    pts_P3 = torch.tensor([[8, 8, 8], [16, 16, 16]], dtype=torch.int64)

    p_default = infer_patch_points(
        model, ct_DHW, valid_DHW, pts_P3, (64, 64, 64), batch_size=2, step=32, use_autocast=False
    )
    assert p_default.shape == (2,)
    assert len(seen_spacings) >= 1 and all(s is None for s in seen_spacings)
    seen_spacings.clear()

    p_lvl2 = infer_patch_points(
        model, ct_DHW, valid_DHW, pts_P3, (64, 64, 64), batch_size=2, step=32, use_autocast=False, spacing=4.0
    )
    assert p_lvl2.shape == (2,)
    assert len(seen_spacings) >= 1 and all(s is not None and bool((s == 4.0).all()) for s in seen_spacings)
