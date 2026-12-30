"""Tests for stos/tiled.py: bounded-memory bbox inference must reproduce infer_bbox exactly."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from vc_reader.reader import open_group

from vesuvius.ink_detection.stos.infer import infer_bbox
from vesuvius.ink_detection.stos.model import stos, stos_config
from vesuvius.ink_detection.stos.tiled import StoredChunks, infer_bbox_tiled


class _ArrayVolume:
    """In-memory volume with the read_regions API used by read_bboxes_with_padding (local to these tests)."""

    def __init__(self, data_DHW: np.ndarray, chunks=None) -> None:
        self.data_DHW = data_DHW
        self.shape = data_DHW.shape
        self.dtype = data_DHW.dtype
        self.reads = 0
        self.regions = []
        if chunks is not None:
            self.chunks = tuple(chunks)

    def read_regions(self, regions, *, out=None):
        results = []
        for idx, (start_3, size_3) in enumerate(regions):
            self.reads += 1
            z0, y0, x0 = (int(v) for v in start_3)
            dz, dy, dx = (int(v) for v in size_3)
            self.regions.append((z0, y0, x0, dz, dy, dx))
            view_DHW = self.data_DHW[z0 : z0 + dz, y0 : y0 + dy, x0 : x0 + dx]
            if out is None:
                results.append(view_DHW.copy())
            else:
                out[idx][...] = view_DHW
                results.append(out[idx])
        return results

    def __getitem__(self, key):
        return self.data_DHW[key]


def _model(field_stride: int = 4):
    torch.manual_seed(0)
    config = stos_config(
        widths=(4, 4, 8, 8, 8, 8),
        blocks=(1, 1, 1, 1, 1, 1),
        stem="strided" if field_stride == 4 else "unet",
        field_width=8,
        field_stride=field_stride,
        ink_head="linear",
        view_side=64,
    )
    return stos(config).eval()


def _volume(shape=(96, 112, 112), air_x: int = 0) -> _ArrayVolume:
    rng = np.random.default_rng(0)
    data = rng.integers(1, 255, size=shape, dtype=np.uint8)
    if air_x:
        data[:, :, :air_x] = 0  # masked air at the edge of the scroll
    return _ArrayVolume(data)


def _reference(model, volume, bbox, stride):
    prob = infer_bbox(model, volume, bbox, batch_size=3, step=32, device=torch.device("cpu"), use_autocast=False, output_stride=stride)
    return np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)


def _tiled(model, volume, bbox, stride, path: Path, **kw):
    infer_bbox_tiled(model, volume, bbox, path, batch_size=3, step=32, device=torch.device("cpu"), use_autocast=False,
                     output_stride=stride, overwrite=True, levels=2, log=lambda s: None, **kw)
    return open_group(path)


@pytest.mark.parametrize("stride", (1, 4))
@pytest.mark.parametrize("slab", (None, 8))
@pytest.mark.parametrize("buffered", (True, False))
def test_tiled_matches_infer_bbox_exactly(tmp_path: Path, stride: int, slab, buffered: bool) -> None:
    # Same windows, same batches, same accumulation order: z-slab seams change nothing.
    model, volume = _model(), _volume()
    bbox = (8, 4, 12, 88, 108, 100)
    kw = {} if slab is None else {"slab": slab if stride == 4 else 2 * slab}
    ref = _reference(model, volume, bbox, stride)
    got = np.asarray(_tiled(model, volume, bbox, stride, tmp_path / "out.zarr", buffered=buffered, **kw)["0"][:])
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("stride", (1, 4))
def test_yx_tiles_match_infer_bbox_exactly(tmp_path: Path, stride: int) -> None:
    # Default batching="reference": each tile evaluates exactly the batches infer_bbox forms over all windows,
    # so every forward pass sees the same tensor and the result is bit-identical regardless of tiling.
    model, volume = _model(), _volume()
    bbox = (8, 4, 12, 88, 108, 100)
    ref = _reference(model, volume, bbox, stride)
    got = np.asarray(_tiled(model, volume, bbox, stride, tmp_path / "out.zarr", slab=16, tile_yx=40 if stride == 1 else 12)["0"][:])
    np.testing.assert_array_equal(got, ref)


def _stored_listing(data, chunks, sep="/"):
    """Keys a zarr v2 store would hold for ``data``: chunks with any nonzero voxel (Open Data stores no empty chunk)."""
    keys = []
    c = chunks
    for zc in range(-(-data.shape[0] // c[0])):
        for yc in range(-(-data.shape[1] // c[1])):
            for xc in range(-(-data.shape[2] // c[2])):
                if data[zc * c[0]:(zc + 1) * c[0], yc * c[1]:(yc + 1) * c[1], xc * c[2]:(xc + 1) * c[2]].any():
                    keys.append(sep.join(map(str, (zc, yc, xc))))
    return keys


class _FakeStore:
    """ObjectStore.list_page over a fixed key list: S3 prefix semantics, pages of ``max_keys`` with a continuation token."""

    def __init__(self, keys, fail_after=None):
        self.all, self.calls, self.fail_after = sorted(keys), [], fail_after

    def list_page(self, prefix, token, max_keys):
        self.calls.append((prefix, token))
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise PermissionError("AccessDenied")
        hit = [k for k in self.all if k.startswith(prefix)]
        start = int(token or 0)
        if any("/" in k[len(prefix):] for k in hit):  # S3 delimiter "/": deeper keys are children, not objects
            raise AssertionError("list_page used above the leaf level")
        page = hit[start:start + max_keys]
        nxt = str(start + max_keys) if start + max_keys < len(hit) else ""
        return {"objects": [{"key": k} for k in page], "children": [], "next_continuation_token": nxt}

    def keys(self, prefix):
        self.calls.append((prefix, "whole"))
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise PermissionError("AccessDenied")
        return [k for k in self.all if k.startswith(prefix)]


def _chunks_touched(regions, chunks, shape):
    out = set()
    for z0, y0, x0, dz, dy, dx in regions:
        lo = [max(0, v) for v in (z0, y0, x0)]
        hi = [min(n, v + d) for n, v, d in zip(shape, (z0, y0, x0), (dz, dy, dx))]
        if any(h <= l for l, h in zip(lo, hi)):
            continue
        rng = [range(l // c, (h - 1) // c + 1) for l, h, c in zip(lo, hi, chunks)]
        out |= {(a, b, c_) for a in rng[0] for b in rng[1] for c_ in rng[2]}
    return out


def _air_volume_with_one_bright_voxel():
    data = np.random.default_rng(0).integers(1, 255, size=(96, 112, 112), dtype=np.uint8)
    data[:, :, :72] = 0  # masked air: x chunks 0 and 1 are empty (32^3 chunks), chunk 2 partly
    data[:32] = 0  # z chunk row 0 entirely empty
    data[50, 20, 10] = 255  # one bright voxel in an otherwise empty chunk: stored, and must be read
    return data


def test_skip_empty_requests_only_stored_chunks_and_is_exact(tmp_path: Path) -> None:
    model = _model()
    data, ch = _air_volume_with_one_bright_voxel(), (32, 32, 32)
    keys = _stored_listing(data, ch)
    stored = StoredChunks(_FakeStore(keys), "/", n_y=4, log=lambda s: None)
    bbox = (0, 0, 0, 96, 112, 112)
    ref = _reference(model, _ArrayVolume(data), bbox, 4)
    plain_vol, skip_vol = _ArrayVolume(data, ch), _ArrayVolume(data, ch)
    plain = _tiled(model, plain_vol, bbox, 4, tmp_path / "plain.zarr")
    skip = _tiled(model, skip_vol, bbox, 4, tmp_path / "skip.zarr", stored=stored)
    np.testing.assert_array_equal(np.asarray(plain["0"][:]), ref)
    np.testing.assert_array_equal(np.asarray(skip["0"][:]), ref)
    held = {tuple(int(v) for v in k.split("/")) for k in keys}
    touched_plain = _chunks_touched(plain_vol.regions, ch, data.shape)
    touched_skip = _chunks_touched(skip_vol.regions, ch, data.shape)
    assert (1, 0, 0) in held and (1, 0, 0) in touched_skip  # the chunk with the single bright voxel is read
    assert touched_skip == touched_plain & held  # the same chunks as without skipping, minus the absent ones
    assert len(touched_skip) < len(touched_plain)
    assert not any(c[0] == 0 for c in touched_skip)  # the entirely empty z chunk row is not requested at all


def test_stored_chunks_parses_long_listings_and_separators() -> None:
    import math

    for sep in ("/", "."):
        keys = [sep.join(map(str, (29, y, x))) for y in range(40) for x in range(40)]  # 1,600 keys
        keys += [sep.join(map(str, (291, 0, 0))), sep.join(map(str, (2, 9, 1))), sep.join(map(str, (29, 1, 10)))[:-1] + "x"]
        keys += [".zarray", ".zattrs"]
        store = _FakeStore(keys)
        stored = StoredChunks(store, sep, n_y=40, log=lambda s: None, page_keys=7)  # 40 keys per (z, y) row -> 6 pages each
        stored.limit(0, 3, zc_last=7)  # a narrow box (3 rows x 0.11 s < 2 pages x 0.2 s): one prefix per (z, y) row
        assert stored.row(29) == {(y, x) for y in range(3) for x in range(40)}
        assert stored.chunks_per_plane == 1600  # learned: 120 chunks in 3 of 40 rows
        assert stored.row(7) == set()  # an entirely empty row
        assert {p for p, _ in store.calls} == {f"{z}{sep}{y}{sep}" for z in (7, 29) for y in range(3)}
        assert stored.stats["listing_pages"] == 3 * math.ceil(40 / 7) + 3
        assert sum(1 for p, t in store.calls if t) == 3 * (math.ceil(40 / 7) - 1)  # continued pages
        wide_store = _FakeStore(keys)
        wide = StoredChunks(wide_store, sep, n_y=40, log=lambda s: None)
        wide.limit(0, 40, zc_last=29)  # 40 rows x 0.11 s > 2 pages x 0.2 s: the whole z row in one (paged) listing
        assert wide.row(29) == {(y, x) for y in range(40) for x in range(40)}
        assert wide_store.calls == [(f"29{sep}", "whole")]
        wide.close()
        stored.close()


def test_skip_empty_without_listing_reads_everything(tmp_path: Path) -> None:
    lines = []
    assert StoredChunks.open("https://example.org/ct.zarr/0", log=lines.append) is None  # plain HTTP: no listing
    assert StoredChunks.open(str(tmp_path / "missing.zarr" / "0"), log=lines.append) is None
    assert sum("reading every chunk" in line for line in lines) == 2
    model = _model()
    data, ch = _air_volume_with_one_bright_voxel(), (32, 32, 32)
    keys = _stored_listing(data, ch)
    msgs = []
    stored = StoredChunks(_FakeStore(keys, fail_after=4), "/", n_y=4, log=msgs.append)  # no permission after a few requests
    bbox = (0, 0, 0, 96, 112, 112)
    ref = _reference(model, _ArrayVolume(data), bbox, 4)
    got = np.asarray(_tiled(model, _ArrayVolume(data, ch), bbox, 4, tmp_path / "flaky.zarr", stored=stored)["0"][:])
    np.testing.assert_array_equal(got, ref)
    assert sum("reading every chunk from now on" in m for m in msgs) == 1


def test_skip_empty_reads_local_stores_in_full(tmp_path: Path) -> None:
    # A local listing can come back incomplete on a filesystem error without saying so (review): local stores are
    # never listed, every chunk is read.
    from vc_reader.reader import create_group

    data, ch = _air_volume_with_one_bright_voxel(), (32, 32, 32)
    g = create_group(tmp_path / "ct.zarr", auth=None)
    arr = g.create_array("0", shape=data.shape, chunks=ch, dtype=np.uint8, separator="/", fill_value=0, skip_empty=True)
    arr[...] = data
    lines = []
    assert StoredChunks.open(str(tmp_path / "ct.zarr" / "0"), log=lines.append) is None
    assert any("s3:// stores only" in line for line in lines)


def test_volume_frame_equals_box_crop_and_metadata(tmp_path: Path) -> None:
    model, volume = _model(), _volume()
    bbox = (8, 4, 12, 88, 108, 100)  # input level 0, stride 4 -> output origin (2, 1, 3)
    ct_ms = {"datasets": [{"path": str(k), "coordinateTransformations": [{"type": "scale", "scale": [float(2**k)] * 3}]} for k in range(4)]}
    box = _tiled(model, volume, bbox, 4, tmp_path / "box.zarr", ct_multiscales=ct_ms)
    shape_out = tuple(-(-n // 4) for n in volume.shape)
    vol = _tiled(model, volume, bbox, 4, tmp_path / "vol.zarr", ct_multiscales=ct_ms, frame="volume", volume_shape_out=shape_out)
    b, v = np.asarray(box["0"][:]), np.asarray(vol["0"][:])
    assert v.shape == shape_out
    o = (bbox[0] // 4, bbox[1] // 4, bbox[2] // 4)
    np.testing.assert_array_equal(v[o[0]:o[0] + b.shape[0], o[1]:o[1] + b.shape[1], o[2]:o[2] + b.shape[2]], b)
    outside = np.ones(v.shape, bool); outside[o[0]:o[0] + b.shape[0], o[1]:o[1] + b.shape[1], o[2]:o[2] + b.shape[2]] = False
    assert not v[outside].any()
    tb = dict(box.attrs)["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    tv = dict(vol.attrs)["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    # voxel centres: stride cell g starts at input voxel 4 * g, centre 4 * g + 1.5 (box origin g = (2, 1, 3))
    assert tb == [{"type": "scale", "scale": [4.0] * 3}, {"type": "translation", "translation": [9.5, 5.5, 13.5]}]
    assert tv == [{"type": "scale", "scale": [4.0] * 3}, {"type": "translation", "translation": [1.5] * 3}]


class _Abort(Exception):
    pass


@pytest.mark.parametrize("tile_yx", (None, 40))
def test_resume_after_abort_is_exact(tmp_path: Path, monkeypatch, tile_yx) -> None:
    import vesuvius.ink_detection.stos.tiled as tiled

    model, volume = _model(), _volume()
    bbox = (8, 4, 12, 88, 108, 100)
    ref = _reference(model, volume, bbox, 1)
    real, calls = tiled.Journal.slab_done, {"n": 0}

    def dying(self, tile, slab):  # the run is killed right after the third slab write was recorded
        real(self, tile, slab)
        calls["n"] += 1
        if calls["n"] == 3:
            raise _Abort

    monkeypatch.setattr(tiled.Journal, "slab_done", dying)
    with pytest.raises(_Abort):
        _tiled(model, volume, bbox, 1, tmp_path / "out.zarr", slab=16, tile_yx=tile_yx)
    monkeypatch.setattr(tiled.Journal, "slab_done", real)
    infer_bbox_tiled(model, volume, bbox, tmp_path / "out.zarr", batch_size=3, step=32, device=torch.device("cpu"), use_autocast=False,
                     output_stride=1, levels=2, log=lambda s: None, slab=16, tile_yx=tile_yx, resume=True)
    np.testing.assert_array_equal(np.asarray(open_group(tmp_path / "out.zarr")["0"][:]), ref)


def test_resume_refuses_other_settings(tmp_path: Path) -> None:
    model, volume = _model(), _volume()
    bbox = (8, 4, 12, 88, 108, 100)
    _tiled(model, volume, bbox, 4, tmp_path / "out.zarr")
    with pytest.raises(ValueError, match="batch_size"):
        infer_bbox_tiled(model, volume, bbox, tmp_path / "out.zarr", batch_size=2, step=32, device=torch.device("cpu"), use_autocast=False,
                         output_stride=4, levels=2, log=lambda s: None, resume=True)


class _FlakyVolume(_ArrayVolume):
    def __init__(self, data_DHW, fail_every: int):
        super().__init__(data_DHW)
        self.fail_every, self.failed = fail_every, 0

    def read_regions(self, regions, *, out=None):
        if (self.reads + self.failed) % self.fail_every == 0:
            self.failed += 1
            raise OSError("connection reset by peer")
        return super().read_regions(regions, out=out)


@pytest.mark.parametrize("buffered", (True, False))
def test_retry_after_read_errors_is_exact(tmp_path: Path, monkeypatch, buffered: bool) -> None:
    import vesuvius.ink_detection.stos.tiled as tiled

    monkeypatch.setattr(tiled.time, "sleep", lambda s: None)
    model = _model()
    volume = _FlakyVolume(_volume().data_DHW, fail_every=3)
    bbox = (8, 4, 12, 88, 108, 100)
    ref = _reference(model, _volume(), bbox, 4)
    got = np.asarray(_tiled(model, volume, bbox, 4, tmp_path / "out.zarr", buffered=buffered, retries=5)["0"][:])
    assert volume.failed > 0
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("read_workers", (4, 8))
def test_parallel_reads_are_exact(tmp_path: Path, read_workers: int) -> None:
    model, volume = _model(), _volume((96, 300, 300), air_x=40)
    bbox = (8, 4, 12, 88, 290, 280)
    ref = _reference(model, volume, bbox, 4)
    keys = _stored_listing(volume.data_DHW, (128, 128, 128))
    for kw in ({}, {"stored": StoredChunks(_FakeStore(keys), "/", n_y=3, log=lambda s: None)}):
        got = np.asarray(_tiled(model, volume, bbox, 4, tmp_path / "out.zarr", read_workers=read_workers, prefetch_rows=2, **kw)["0"][:])
        np.testing.assert_array_equal(got, ref)


def test_too_small_ram_budget_says_what_it_needs() -> None:
    from vesuvius.ink_detection.stos.tiled import plan_tiles

    with pytest.raises(MemoryError, match="raise --max-ram-gb"):
        plan_tiles((0, 0, 0), (512, 4096, 4096), 32, max_ram_gb=0.01)
    assert len(plan_tiles((0, 0, 0), (512, 4096, 4096), 32, max_ram_gb=2.0)) > 1


def test_missing_ct_metadata_is_reported(tmp_path: Path) -> None:
    model, volume = _model(), _volume()
    lines: list[str] = []
    infer_bbox_tiled(model, volume, (8, 4, 12, 88, 108, 100), tmp_path / "out.zarr", batch_size=3, step=32, device=torch.device("cpu"),
                     use_autocast=False, output_stride=4, levels=2, log=lines.append)
    assert any("no OME multiscales" in line for line in lines)


@pytest.mark.parametrize("shape_out", ((192, 4928, 5696), (64, 4928, 5696), (512, 1024, 1024), (96, 8192, 256), (1024, 300, 9000)))
@pytest.mark.parametrize("prefetch_rows", (1, 2, 4))
@pytest.mark.parametrize("budget", (4.0, 8.0, 12.0))
def test_ram_plan_stays_within_budget(shape_out, prefetch_rows: int, budget: float) -> None:
    from vesuvius.ink_detection.stos.tiled import plan_tiles

    side, s, cz, slab = 128, 4, 128, 128
    tiles = plan_tiles((0, 0, 0), shape_out, 32, max_ram_gb=budget, input_stride=s, side=side, chunk_z=cz, rows_ahead=prefetch_rows)
    covered = sum((t[1] - t[0]) * (t[3] - t[2]) for t in tiles)
    assert covered == shape_out[1] * shape_out[2]
    for ty0, ty1, tx0, tx1 in tiles:  # independent recount of what one tile holds at most
        sums = 2 * slab * (ty1 - ty0) * (tx1 - tx0) * 8
        rows = (1 + 1 + prefetch_rows + 1) * cz * ((ty1 - ty0) * s + side + 16) * ((tx1 - tx0) * s + side + 16)
        assert sums + rows + 1.5 * 2**30 <= budget * 2**30


def test_input_buffer_covers_only_its_tile(tmp_path: Path, monkeypatch) -> None:
    # Exact batching evaluates whole batches of infer_bbox, which may wrap to the start of the next window row.
    # The buffer must still cover only the tile (plus window reach); the few foreign windows are read on their own.
    import vesuvius.ink_detection.stos.tiled as tiled

    seen, real = [], tiled.InputBuffer.__init__

    def spy(self, volume, y0, y1, x0, x1, **kw):
        seen.append((y1 - y0, x1 - x0)); real(self, volume, y0, y1, x0, x1, **kw)

    monkeypatch.setattr(tiled.InputBuffer, "__init__", spy)
    model, volume = _model(), _volume((96, 112, 400))
    bbox = (8, 4, 12, 88, 108, 396)
    ref = _reference(model, volume, bbox, 4)
    stats = infer_bbox_tiled(model, volume, bbox, tmp_path / "out.zarr", batch_size=3, step=32, device=torch.device("cpu"), use_autocast=False,
                             output_stride=4, overwrite=True, levels=2, log=lambda s: None, tile_yx=24)
    np.testing.assert_array_equal(np.asarray(open_group(tmp_path / "out.zarr")["0"][:]), ref)
    assert stats.get("foreign_windows_read", 0) > 0
    assert max(w for _, w in seen) <= 24 * 4 + 64 + 2 * 8 + 16 * 4  # tile + window side + mask-tile rounding + one window step


_POINT = (45, 57, 66)  # level-0 input voxel (z, y, x) of the synthetic bright point


def _point_model(monkeypatch):
    """stos model whose ink logit in stride cell i is high exactly when input voxels 4i..4i+3 contain the bright point.

    Stands in for the network so the test can follow one point through tiling, frames, pyramid and metadata; the cell
    layout (cell i = input 4i..4i+3) is the one ``shifted_field_logits`` and ``gaussian_window_3d`` define.
    """

    import vesuvius.ink_detection.stos.tiled as tiled

    model = _model()

    def forward(ct_BDHW, valid_BDHW):
        hot = (ct_BDHW > 0.9).float()[:, None]  # point 250/255 against background 100/255
        cells = torch.nn.functional.max_pool3d(hot, 4)  # field sample n <-> input 4n..4n+3 here
        return torch.nn.functional.pad(cells, (0, 1, 0, 1, 0, 1))

    model.forward = forward
    monkeypatch.setattr(tiled, "shifted_field_logits", lambda m, f: 40.0 * f[:, 0, :-1, :-1, :-1] - 20.0)
    return model


@pytest.mark.parametrize("frame", ("box", "volume"))
@pytest.mark.parametrize("ct_ms", ("none", "block_mean", "micrometer"))
def test_synthetic_point_lands_at_its_physical_position(tmp_path: Path, monkeypatch, frame: str, ct_ms: str) -> None:
    model = _point_model(monkeypatch)
    data = np.full((96, 112, 112), 100, np.uint8)
    data[_POINT] = 250
    volume = _ArrayVolume(data)
    s0, t0 = ([2.4] * 3, [10.0, 20.0, 30.0]) if ct_ms == "micrometer" else ([1.0] * 3, [0.0] * 3)
    ms = None if ct_ms == "none" else {
        "axes": [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"] if ct_ms == "micrometer" else [],
        "datasets": [{"path": str(k), "coordinateTransformations": [{"type": "scale", "scale": [v * 2**k for v in s0]}]
                      + ([{"type": "translation", "translation": [t + v * (2**k - 1) / 2 for t, v in zip(t0, s0)]}] if ct_ms == "micrometer" else [])}
                     for k in range(6)]}
    bbox = (8, 4, 12, 88, 108, 100)
    kw = dict(frame="volume", volume_shape_out=tuple(-(-n // 4) for n in data.shape)) if frame == "volume" else {}
    infer_bbox_tiled(model, volume, bbox, tmp_path / "p.zarr", batch_size=3, step=32, device=torch.device("cpu"), use_autocast=False,
                     output_stride=4, overwrite=True, levels=3, log=lambda s: None, ct_multiscales=ms, **kw)
    group = open_group(tmp_path / "p.zarr")
    datasets = dict(group.attrs)["multiscales"][0]["datasets"]
    point_phys = [t + v * p for t, v, p in zip(t0, s0, _POINT)]
    for k in range(3):
        arr = np.asarray(group[str(k)][:])
        assert arr.max() > 0, f"level {k}: the point vanished"
        j = np.unravel_index(int(np.argmax(arr)), arr.shape)
        tr = {t["type"]: t[t["type"]] for t in datasets[k]["coordinateTransformations"]}
        centre = [sc * i + t for sc, i, t in zip(tr["scale"], j, tr["translation"])]
        half = [v * (4 * 2**k - 1) / 2 for v in s0]  # half the cell extent between outermost input voxel centres
        # the voxel that holds the prediction covers the point, and its stated centre is the cell's true centre
        assert all(abs(c - p) <= h + 1e-9 for c, p, h in zip(centre, point_phys, half)), (k, centre, point_phys)
        g0 = [b // 4 for b in bbox[:3]] if frame == "box" else [0, 0, 0]  # box origin in output cells
        first = [4 * (o + 2**k * ((p // 4 - o) // 2**k)) for p, o in zip(_POINT, g0)]  # first input voxel of the block
        assert j == tuple((p // 4 - o) // 2**k for p, o in zip(_POINT, g0))
        assert centre == pytest.approx([t + v * (f + (4 * 2**k - 1) / 2) for t, v, f in zip(t0, s0, first)])
        # vc_reader reads the same placement (relative to the output's level 0): block-mean levels centred at (2^k - 1) / 2
        scale_k, offset_k = group.placement(str(k))
        assert scale_k == pytest.approx((2.0**k,) * 3) and offset_k == pytest.approx(((2.0**k - 1) / 2,) * 3)
    if ct_ms == "micrometer":
        assert [a.get("unit") for a in dict(group.attrs)["multiscales"][0]["axes"]] == ["micrometer"] * 3


def test_ct_metadata_is_read_with_the_auth_json(monkeypatch) -> None:
    import vesuvius.ink_detection.volume_io as volume_io
    from vesuvius.ink_detection.stos.tiled import read_ct_multiscales

    seen = {}

    class _Root:
        attrs = {"multiscales": [{"datasets": [{"path": "0"}]}]}

    def fake_open_root(path, auth_json_path=None, **kw):
        seen["auth"] = auth_json_path
        return _Root()

    monkeypatch.setattr(volume_io, "open_volume_root", fake_open_root)
    assert read_ct_multiscales("https://example.org/ct.zarr", auth_json_path="/secrets/auth.json") == {"datasets": [{"path": "0"}]}
    assert seen["auth"] == "/secrets/auth.json"


def test_window_grid_batches_equal_the_materialised_plan() -> None:
    from vesuvius.ink_detection.stos.tiled import WindowGrid

    rng = np.random.default_rng(1)
    starts = [sorted(set(rng.integers(0, 200, 9).tolist())) for _ in range(3)]
    grid = WindowGrid(starts, 15)
    origins = [(z, y, x) for z in starts[0] for y in starts[1] for x in starts[2]]
    assert len(grid) == len(origins) and [grid.origin(i) for i in range(len(origins))] == origins
    for B in (1, 3, 8):
        for _ in range(20):
            ty0, tx0, zs0 = (int(v) for v in rng.integers(0, 150, 3))
            ty1, tx1, zs1 = ty0 + int(rng.integers(1, 80)), tx0 + int(rng.integers(1, 80)), zs0 + int(rng.integers(1, 80))
            z_from = None if rng.random() < 0.5 else int(rng.integers(0, 200))
            hit = lambda o: (o[1] < ty1 and o[1] + 15 > ty0 and o[2] < tx1 and o[2] + 15 > tx0 and o[0] < zs1 and o[0] + 15 > zs0
                             and (z_from is None or o[0] + 15 > z_from))
            want = [k for k in range(-(-len(origins) // B)) if any(hit(o) for o in origins[k * B:(k + 1) * B])]
            got = [k for a, b in grid.batch_ranges(B, ty0, ty1, tx0, tx1, zs0, zs1, z_from=z_from) for k in range(a, b + 1)]
            assert got == want
            assert grid.count_batches(B, ty0, ty1, tx0, tx1, zs0, zs1, z_from=z_from) == len(want)
            assert all(grid.batch(k, B) == origins[k * B:(k + 1) * B] for k in got)


class _ShapeOnlyVolume:
    """A volume that only has a shape (planning must not read it)."""

    def __init__(self, shape):
        self.shape, self.chunks, self.dtype = tuple(shape), (128, 128, 128), np.uint8

    def read_regions(self, *a, **k):
        raise AssertionError("planning read the volume")


class _ConfigOnlyModel:
    class config:
        view_side, field_stride = 128, 4  # the published stos checkpoint; CLI default step = view_side // 2


def test_whole_paris4_plan_stays_small(tmp_path: Path) -> None:
    import tracemalloc

    shape = (75784, 32693, 32693)  # PHercParis4 2.4 um, level 0
    tracemalloc.start()
    stats = infer_bbox_tiled(_ConfigOnlyModel(), _ShapeOnlyVolume(shape), (0, 0, 0, *shape), tmp_path / "never.zarr", batch_size=8, step=64,
                             device=torch.device("cpu"), use_autocast=False, output_stride=4, max_ram_gb=12, frame="volume",
                             volume_shape_out=tuple(-(-n // 4) for n in shape), plan_only=True, log=lambda s: None)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert stats["windows"] == 307_958_400  # the count from the review: no longer materialised
    assert stats["ram_plan_gb"] <= 12 and stats["batches"] > 0
    assert peak < 64 * 2**20, f"planning allocated {peak / 2**20:.0f} MiB"
    assert not (tmp_path / "never.zarr").exists()


def test_too_small_budget_leaves_an_existing_output_untouched(tmp_path: Path) -> None:
    model, volume = _model(), _volume()
    bbox = (8, 4, 12, 88, 108, 100)
    first = np.asarray(_tiled(model, volume, bbox, 4, tmp_path / "out.zarr")["0"][:])
    assert first.any()
    with pytest.raises(MemoryError):
        infer_bbox_tiled(model, volume, bbox, tmp_path / "out.zarr", batch_size=3, step=32, device=torch.device("cpu"), use_autocast=False,
                         output_stride=4, overwrite=True, levels=2, max_ram_gb=0.01, log=lambda s: None)
    np.testing.assert_array_equal(np.asarray(open_group(tmp_path / "out.zarr")["0"][:]), first)


def _run(model, volume, bbox, path, **kw):
    base = dict(batch_size=3, step=32, device=torch.device("cpu"), use_autocast=False, output_stride=4, levels=2, log=lambda s: None)
    return infer_bbox_tiled(model, volume, bbox, path, **{**base, **kw})


def test_resume_refuses_another_input_store(tmp_path: Path, monkeypatch) -> None:
    import vesuvius.ink_detection.stos.tiled as tiled

    model, volume = _model(), _volume()
    bbox = (8, 4, 12, 88, 108, 100)
    real = tiled.Journal.slab_done

    def dying(self, tile, slab):
        real(self, tile, slab)
        raise _Abort

    monkeypatch.setattr(tiled.Journal, "slab_done", dying)
    with pytest.raises(_Abort):
        _run(model, volume, bbox, tmp_path / "out.zarr", slab=8, input_id={"url": "/data/ct_a.zarr", "level": 0})
    monkeypatch.setattr(tiled.Journal, "slab_done", real)
    with pytest.raises(ValueError, match="input"):
        _run(model, volume, bbox, tmp_path / "out.zarr", slab=8, input_id={"url": "/data/ct_b.zarr", "level": 0}, resume=True)


def test_interrupted_creation_leaves_no_output(tmp_path: Path, monkeypatch) -> None:
    import vesuvius.ink_detection.stos.tiled as tiled

    model, volume = _model(), _volume()
    bbox = (0, 4, 12, 96, 108, 100)
    real = tiled.open_output

    def half(path, **kw):  # killed after the group and some arrays exist, before the rest
        real(path, **{**kw, "levels": 1})
        raise _Abort

    monkeypatch.setattr(tiled, "open_output", half)
    with pytest.raises(_Abort):
        _run(model, volume, bbox, tmp_path / "out.zarr", slab=8)
    assert not (tmp_path / "out.zarr").exists()  # nobody ever sees a half-created store
    monkeypatch.setattr(tiled, "open_output", real)
    lines = []
    _run(model, volume, bbox, tmp_path / "out.zarr", slab=8, log=lines.append)
    assert any("interrupted while creating" in line for line in lines)
    assert (tmp_path / "out.zarr" / "stos_tiled_journal.jsonl").exists()


def test_output_without_a_record_is_not_resumed(tmp_path: Path) -> None:
    model, volume = _model(), _volume()
    bbox = (8, 4, 12, 88, 108, 100)
    out = tmp_path / "out.zarr"
    _run(model, volume, bbox, out, slab=8)
    attrs = json.loads((out / ".zattrs").read_text())
    del attrs["stos_tiled"]
    (out / ".zattrs").write_text(json.dumps(attrs))
    with pytest.raises(ValueError, match="no 'stos_tiled' record"):
        _run(model, volume, bbox, out, slab=8, resume=True)



def test_listing_cost_model_crossover_on_paris4() -> None:
    stored = StoredChunks(_FakeStore([]), "/", n_y=256, n_x=256, log=lambda s: None)
    # PHercParis4 2.4 um level 0 at z chunk row 291: 18,756 stored chunks of 256 x 256 -> 19 pages x 0.2 s = 3.8 s
    crossover = next(n for n in range(1, 257) if stored.whole_row_is_cheaper(n, 18_756))
    assert 32 <= crossover <= 36  # what the probe measured (5 rows: prefixes; full width: one z-row listing)
    # before anything is listed only the plane's chunk count bounds the pages: prefixes are kept longer
    assert not stored.whole_row_is_cheaper(64, 256 * 256)
    stored.close()


def test_listing_learns_the_stored_chunks_per_plane() -> None:
    keys = [f"5/{y}/{x}" for y in range(64) for x in range(10, 30)]  # 20 stored chunks in every y row of a 64 x 64 plane
    stored = StoredChunks(_FakeStore(keys), "/", n_y=64, n_x=64, log=lambda s: None)
    stored.limit(0, 8, zc_last=5)
    assert len(stored.row(5)) == 8 * 20
    assert stored.chunks_per_plane == 64 * 20  # scaled from the 8 listed y rows
    stored.close()


def test_ram_plan_covers_a_batch_spanning_many_z_rows(tmp_path: Path) -> None:
    # Review: a narrow box at stride 1 puts many window z rows into one batch (4096 x 125 x 125, step 64, batch 32 held
    # 17 slabs and 17 input rows). Scaled to the test model: every slab and input row a batch touches must be planned.
    model = _model()
    data = np.random.default_rng(3).integers(1, 255, size=(512, 96, 96), dtype=np.uint8)
    volume = _ArrayVolume(data, chunks=(32, 32, 32))
    stats = infer_bbox_tiled(model, volume, (0, 0, 0, 512, 96, 96), tmp_path / "narrow.zarr", batch_size=32, step=32,
                             device=torch.device("cpu"), use_autocast=False, output_stride=1, overwrite=True, levels=1,
                             slab=16, max_ram_gb=4, log=lambda s: None)
    planned_buffers = stats["ram_plan_gb"] * 2**30 - 1.5 * 2**30  # without the fixed base for model and interpreter
    assert stats["peak_buffer_bytes"] <= planned_buffers, (stats["peak_buffer_bytes"], planned_buffers)


class _LeakyVolume(_ArrayVolume):
    """Fails its first reads with a message that carries a token, like an HTTP 403 for a presigned chunk URL."""

    def __init__(self, data, failures):
        super().__init__(data)
        self.failures = failures

    def read_regions(self, regions, *, out=None):
        if self.failures > 0:
            self.failures -= 1
            raise OSError("HTTP 403 Forbidden for https://user:pw@ct.example.org/ct.zarr/0/0/0/0?X-Amz-Security-Token=SEC'RET123")
        return super().read_regions(regions, out=out)


def test_credentials_never_reach_records_logs_or_errors(tmp_path: Path, monkeypatch) -> None:
    import vesuvius.ink_detection.stos.tiled as tiled

    monkeypatch.setattr(tiled.time, "sleep", lambda s: None)
    model, data = _model(), _volume().data_DHW
    bbox = (8, 4, 12, 88, 108, 100)
    url = "https://user:pw@ct.example.org/ct.zarr?X-Amz-Security-Token=SEC'RET123"
    lines = []
    _run(model, _LeakyVolume(data, failures=1), bbox, tmp_path / "out.zarr", retries=3, log=lines.append,
         input_id={"url": url, "level": 0}, buffered=False)
    stored = (tmp_path / "out.zarr" / ".zattrs").read_text() + (tmp_path / "out.zarr" / "stos_tiled_journal.jsonl").read_text()
    assert "RET123" not in stored and "pw@" not in stored and "RET123" not in "\n".join(lines)
    assert any("retry" in line and "<redacted>" in line for line in lines)
    assert tiled.source_record(url, 0)["url_sha256"] in stored  # sources stay distinguishable
    assert tiled.redact("https://ct.example.org?token=a@SECRET") == "https://ct.example.org?<redacted>"
    with pytest.raises(RuntimeError) as failed:
        _run(model, _LeakyVolume(data, failures=99), bbox, tmp_path / "fail.zarr", retries=2, log=lambda s: None, buffered=False)
    assert "RET123" not in str(failed.value) and "<redacted>" in str(failed.value) and failed.value.__cause__ is None
    # another query (another token, maybe another source) is another input: no resume across it
    with pytest.raises(ValueError, match="input"):
        _run(model, _volume(), bbox, tmp_path / "out.zarr", resume=True, input_id={"url": url.replace("SEC'RET123", "OTHER"), "level": 0})


def test_resume_survives_a_torn_journal_line(tmp_path: Path) -> None:
    import vesuvius.ink_detection.stos.tiled as tiled

    journal = tiled.Journal(tmp_path, {"a": 1}, resume=False)
    journal.slab_done(0, 0); journal.close()
    with open(journal.path, "a") as fh:
        fh.write('{"tile": 0, "sl')  # killed while recording slab 1
    journal = tiled.Journal(tmp_path, {"a": 1}, resume=True)
    journal.slab_done(0, 1); journal.slab_done(0, 2); journal.close()
    assert tiled.Journal(tmp_path, {"a": 1}, resume=True).done == {0: 3}


def test_fully_masked_slabs_are_recorded_as_finished(tmp_path: Path, monkeypatch) -> None:
    import vesuvius.ink_detection.stos.tiled as tiled

    model = _model()
    volume = _ArrayVolume(np.zeros((96, 112, 112), np.uint8))  # all air: every batch is skipped
    bbox = (0, 0, 0, 96, 112, 112)
    _run(model, volume, bbox, tmp_path / "air.zarr", slab=8)
    lines = (tmp_path / "air.zarr" / "stos_tiled_journal.jsonl").read_text().splitlines()
    slabs = {(json.loads(l)["tile"], json.loads(l)["slab"]) for l in lines[1:] if "slab" in json.loads(l)}
    assert slabs == {(0, k) for k in range(-(-24 // 8))}
    # and after an interrupted run that is resumed
    real = tiled.Journal.slab_done

    def dying(self, tile, slab):
        real(self, tile, slab)
        raise _Abort

    monkeypatch.setattr(tiled.Journal, "slab_done", dying)
    with pytest.raises(_Abort):
        _run(model, volume, bbox, tmp_path / "air2.zarr", slab=8)
    monkeypatch.setattr(tiled.Journal, "slab_done", real)
    _run(model, volume, bbox, tmp_path / "air2.zarr", slab=8, resume=True)
    lines = (tmp_path / "air2.zarr" / "stos_tiled_journal.jsonl").read_text().splitlines()
    slabs = {(json.loads(l)["tile"], json.loads(l)["slab"]) for l in lines[1:] if "slab" in json.loads(l)}
    assert slabs == {(0, k) for k in range(3)} and any("pyramid" in l for l in lines)


def test_resume_refuses_another_physical_frame(tmp_path: Path, monkeypatch) -> None:
    # Review: created while the CT metadata was absent, resumed once it declares micrometre scale and translation.
    import vesuvius.ink_detection.stos.tiled as tiled

    model, volume = _model(), _volume()
    bbox = (8, 4, 12, 88, 108, 100)
    real = tiled.Journal.slab_done

    def dying(self, tile, slab):
        real(self, tile, slab)
        raise _Abort

    monkeypatch.setattr(tiled.Journal, "slab_done", dying)
    with pytest.raises(_Abort):
        _run(model, volume, bbox, tmp_path / "out.zarr", slab=8, ct_multiscales=None)
    monkeypatch.setattr(tiled.Journal, "slab_done", real)
    um = {"axes": [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"],
          "datasets": [{"path": str(k), "coordinateTransformations": [{"type": "scale", "scale": [2.4 * 2**k] * 3},
                                                                      {"type": "translation", "translation": [5.0] * 3}]} for k in range(6)]}
    with pytest.raises(ValueError, match="physical_frame"):
        _run(model, volume, bbox, tmp_path / "out.zarr", slab=8, ct_multiscales=um, resume=True)


def test_cli_bbox_is_in_voxels_of_resolution_with_and_without_tiling(tmp_path: Path, monkeypatch) -> None:
    # Review: tiled bounds were level-0 coordinates, untiled ones coordinates of --resolution. Now both are the latter.
    import vesuvius.ink_detection.stos.infer as infer
    import vesuvius.ink_detection.stos.tiled as tiled

    seen = {}
    monkeypatch.setattr(infer, "load_checkpoint", lambda *a, **k: (_model(), None))
    monkeypatch.setattr(infer, "try_open_raw_zarr", lambda path, res: _volume())
    monkeypatch.setattr(tiled, "read_ct_multiscales", lambda *a, **k: None)
    monkeypatch.setattr(tiled, "infer_bbox_tiled", lambda model, volume, bbox, out, **kw: seen.setdefault("tiled", tuple(bbox)))
    monkeypatch.setattr(infer, "infer_bbox", lambda model, volume, bbox, **kw: seen.setdefault("untiled", tuple(bbox)) and np.zeros((1, 1, 1)))
    args = ["--checkpoint", "x.pt", "--volume", str(tmp_path / "ct.zarr"), "--resolution", "1", "--bbox", "8", "4", "12", "88", "108", "100",
            "--output-stride", "4", "--device", "cpu"]
    infer.main(args + ["--max-ram-gb", "4", "--out", str(tmp_path / "t.zarr")])
    try:
        infer.main(args + ["--out", str(tmp_path / "u.npz")])
    except Exception:  # noqa: BLE001 - only the bounds passed to infer_bbox matter here
        pass
    assert seen["tiled"] == seen["untiled"] == (8, 4, 12, 88, 108, 100)


@pytest.mark.parametrize(
    ("volume", "resolution", "checkpoint_um", "warns"),
    [
        ("s3://b/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr", 0, None, False),  # stos as released
        ("s3://b/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr", 2, None, True),  # 9.6 um level, 2.4 um weights
        ("s3://b/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr", 0, None, True),  # 9 um CT, 2.4 um weights
        ("s3://b/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr", 0, "9.362", False),  # native 9 um weights
        ("s3://b/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr", 0, "9.362", False),  # 8.64 um is within 1/6
        ("s3://b/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr", 0, "9.362", True),  # 9 um weights on 2.4 um
        ("/data/ct.zarr", 0, "9.362", False),  # no voxel size in the name: nothing to compare
    ],
)
def test_cli_resolution_warning_follows_checkpoint_um(tmp_path: Path, monkeypatch, capsys, volume, resolution, checkpoint_um, warns) -> None:
    # dr_faust3704 (Discord 2026-12-12): native 9 um stos weights warned "trained on ~2.4 um" although they match the volume.
    import vesuvius.ink_detection.stos.infer as infer
    import vesuvius.ink_detection.stos.tiled as tiled

    monkeypatch.setattr(infer, "load_checkpoint", lambda *a, **k: (_model(), None))
    monkeypatch.setattr(infer, "try_open_raw_zarr", lambda path, res: _volume())
    monkeypatch.setattr(tiled, "read_ct_multiscales", lambda *a, **k: None)
    monkeypatch.setattr(tiled, "infer_bbox_tiled", lambda *a, **kw: None)
    args = ["--checkpoint", "x.pt", "--volume", volume, "--resolution", str(resolution), "--bbox", "8", "4", "12", "88", "108", "100",
            "--device", "cpu", "--max-ram-gb", "4", "--out", str(tmp_path / "t.zarr")]
    infer.main(args + ([] if checkpoint_um is None else ["--checkpoint-um", checkpoint_um]))
    err = capsys.readouterr().err
    assert ("stos: warning: --checkpoint-um" in err) == warns, err


def test_resolution_mismatch_keeps_the_old_2_4_um_band() -> None:
    from vesuvius.ink_detection.stos.infer import resolution_mismatch

    for um, warns in ((1.99, True), (2.0, False), (2.4, False), (2.8, False), (2.81, True)):
        assert (resolution_mismatch(f"x-{um}um-y.zarr", 0, 2.4) is not None) == warns, um


@pytest.mark.parametrize("value", ["0", "-2.4", "nan", "inf", "-inf", "9um"])
def test_cli_checkpoint_um_must_be_a_finite_positive_size(value, capsys) -> None:
    # Review (villa-review-bot, 387c9a1): --checkpoint-um 0 passed parsing and raised ZeroDivisionError after opening the CT.
    import vesuvius.ink_detection.stos.infer as infer

    args = ["--checkpoint", "x.pt", "--volume", "x-9.362um-y.zarr", "--out", "t.zarr", f"--checkpoint-um={value}"]
    with pytest.raises(SystemExit) as exc:
        infer.parse_args(args)
    assert exc.value.code == 2
    assert "--checkpoint-um" in capsys.readouterr().err
    assert infer.parse_args(args[:-1] + ["--checkpoint-um", "9.362"]).checkpoint_um == 9.362
