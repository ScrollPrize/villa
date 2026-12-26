"""CPU regression tests for the real prediction reader and output chunk writer."""
import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt
from vc_reader.reader import ZarrWriter, open_zarr

import preprocess_cos_omezarr as prep


def reference(a):
    mask = a > 0
    if not mask.any() or mask.all():
        return np.full(a.shape, 175 if mask.all() else 80, np.uint8)
    signed = distance_transform_edt(mask) - distance_transform_edt(~mask)
    return (np.rint(signed).clip(-48, 48) + 128 - mask).astype(np.uint8)


def slab(tmp_path, a, scale=1, cs=8, tile=128, start=(0, 0, 0), origin=(0, 0, 0)):
    dst = tmp_path / "out"
    shape = tuple(o + (n - s + scale - 1) // scale for o, n, s in zip(origin, a.shape, start))
    out = ZarrWriter.create(dst / "0", shape=shape, chunks=(cs,)*3, dtype="uint8")
    coarse = ZarrWriter.create(dst / "1", shape=tuple((n+1)//2 for n in shape), chunks=(cs,)*3, dtype="uint8")
    coarse[:] = 42

    def run():
        progress = {}
        prep._compute_pred_dt_slab(
            pred_zarr=open_zarr(a.path), pred_path=a.path,
            output_level_arr=out, output_omezarr_path=str(dst), output_level_key="0",
            pred_z0=start[0], pred_y0=start[1], pred_x0=start[2],
            pred_z1=a.shape[0], pred_y1=a.shape[1], pred_x1=a.shape[2],
            out_z0=origin[0], out_y0=origin[1], out_x0=origin[2],
            scaledown=scale, ome_chunk=cs, edt_chunk=tile, n_levels=2,
            progress=progress, use_gpu=False,
        )
        return progress

    run()
    return out, coarse, run


@pytest.mark.parametrize("scale,cs,tile", [(1, 8, 5), (2, 7, 8), (2, 12, 128)])
def test_odd_edges_rounding_and_resume(tmp_path, scale, cs, tile):
    shape = (17, 23, 29)
    x = np.random.default_rng(17).choice([0, 255], shape, p=[0.98, 0.02]).astype("u1")
    a = ZarrWriter.create(tmp_path/"pred", shape=shape, chunks=(9, 11, 13), dtype="uint8")
    a[:] = x
    y = reference(x)
    if scale == 2:
        # Independent 2x2 area average; one-dimensional remainder uses OpenCV round-to-even.
        blocks = np.pad(y[::2], ((0, 0), (0, 1), (0, 1)), mode="edge").reshape(9, 12, 2, 15, 2)
        sums = blocks.sum((2, 4))
        y = ((sums + 2)//4).astype("u1")
        y[:, -1] = np.rint(sums[:, -1]/4)
        y[:, :, -1] = np.rint(sums[:, :, -1]/4)
    out, coarse, run = slab(tmp_path, a, scale, cs, tile)
    np.testing.assert_array_equal(open_zarr(out.path)[:], y)
    assert not coarse.stored_chunks()
    assert run()["edt_processed"] == 0
    out.remove_chunk((0, 0, 0))
    coarse[:] = 42
    assert run()["edt_processed"] == 1 and not coarse.chunk_exists((0, 0, 0))
    np.testing.assert_array_equal(out[:], y)


@pytest.mark.parametrize("value,code", [(0, 80), (1, 175), (255, 175)])
def test_uniform_stored_chunks(tmp_path, value, code):
    a = ZarrWriter.create(tmp_path/"pred", shape=(9, 9, 9), chunks=(8,)*3, dtype="uint8")
    a[:] = value
    out, _, _ = slab(tmp_path, a)
    assert np.all(out[:] == code)


def test_distances_across_omitted_background_chunks(tmp_path):
    x = np.zeros((8, 8, 24), dtype="uint8")
    x[:, :, 3] = 255
    a = ZarrWriter.create(tmp_path/"pred", shape=x.shape, chunks=(8, 8, 4), dtype="uint8", skip_empty=True)
    a[:] = x
    assert a.stored_chunks() == [(0, 0, 0)]
    out, _, _ = slab(tmp_path, a)
    np.testing.assert_array_equal(out[:], reference(x))


def test_context_outside_crop_and_saturation(tmp_path):
    a = ZarrWriter.create(tmp_path/"pred", shape=(8, 8, 113), chunks=(8,)*3, dtype="uint8")
    a[:] = 0
    a[:, :, 7] = 255
    out, _, _ = slab(tmp_path, a, start=(0, 0, 8), origin=(0, 0, 16))
    assert not out[:, :, :16].any()
    np.testing.assert_array_equal(out[:, :, 16:], reference(a[:])[:, :, 8:])
    assert out[0, 0, 16] == 127 and out[0, 0, -1] == 80


def test_missing_backend_before_publication(tmp_path, monkeypatch):
    a = ZarrWriter.create(tmp_path/"a", shape=(8,)*3, chunks=(4,)*3, dtype="uint8")
    a[:] = 1
    monkeypatch.setattr(prep, "_HAS_CUPY", False)
    monkeypatch.setattr(prep, "_HAS_EDT", False)
    dst = tmp_path/"existing.lasagna.json"
    dst.write_text("untouched")
    with pytest.raises(ImportError, match="edt"):
        prep.run_preprocess_3d(
            input_path=a.path, output_path=str(dst), unet3d_checkpoint="unused.pt", device="cpu",
            pred_dt_path=a.path, tile_size=8, overlap=0, border=0, crop_xyzwhd=None,
            base_ref=a.path, on_output_start=lambda: pytest.fail("published before preflight"),
        )
    assert dst.read_text() == "untouched"


def test_backend_dispatch_and_guard(monkeypatch, tmp_path):
    # Dispatch only: no claim to have exercised GPU kernels here.
    monkeypatch.setattr(prep, "_HAS_CUPY", True)
    monkeypatch.setattr(prep, "_HAS_EDT", True)
    assert prep._pred_dt_gpu("cuda")
    assert not prep._pred_dt_gpu("mps") and not prep._pred_dt_gpu("cpu")
    monkeypatch.setattr(prep, "_HAS_CUPY", False)
    assert not prep._pred_dt_gpu("cuda")
    import json
    marker = prep._pred_dt_marker(str(tmp_path / "pred"), (9, 9, 9), 1, 2, 8, False)
    (tmp_path / ".zattrs").write_text(json.dumps({"pred_dt_builder": marker}))
    prep._check_pred_dt_resume(tmp_path, marker)
    for key, val in dict(backend="cupy", version=2, scale=1, source="other").items():
        with pytest.raises(ValueError, match="incompatible pred_dt"):
            prep._check_pred_dt_resume(tmp_path, {**marker, key: val})
