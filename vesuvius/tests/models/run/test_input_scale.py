"""vesuvius.predict --input_scale: the resampled read, the stored frame, the back-map and the refusals."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from vc_reader.reader import ZarrWriter, open_zarr

from vesuvius.data.vc_dataset import VCDataset
from vesuvius.models.run import input_scale as scale_mod
from vesuvius.models.run.blending import merge_inference_outputs
from vesuvius.models.run.finalize_outputs import FinalizeConfig, finalize_logits
from vesuvius.models.run.inference import Inferer, build_parser
from vesuvius.models.run.input_scale import ScaledReader, backmap_axis, scaled_output_path

SCALE = 1.4


def _ramp(shape, axis):
    """Value = the voxel coordinate along one axis, so an error in value is an error in voxels."""
    return np.broadcast_to(np.arange(shape[axis], dtype=np.float32).reshape(
        [-1 if a == axis else 1 for a in range(3)]), shape).copy()


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_resampled_ramp_sits_at_the_cell_centred_coordinates(axis):
    shape = (40, 36, 44)
    reader = ScaledReader(_ramp(shape, axis), SCALE)
    assert reader.shape == tuple(round(n * SCALE) for n in shape)
    values = reader[(slice(None),) * 3]
    j = np.arange(reader.shape[axis])
    expected = np.clip(j / SCALE + (1 / SCALE - 1) / 2, 0, shape[axis] - 1)
    profile = np.moveaxis(values, axis, 0)[:, 3, 3]
    np.testing.assert_allclose(profile, expected, atol=1e-4)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_ramp_resampled_and_mapped_back_returns_within_0_002_voxel(axis):
    shape = (40, 36, 44)
    reader = ScaledReader(_ramp(shape, axis), SCALE)
    scaled = reader[(slice(None),) * 3]
    maps = [backmap_axis(shape[a], SCALE, reader.shape[a]) for a in range(3)]
    back = scale_mod._interp(scaled[np.newaxis], maps, 1)[0]
    interior = tuple(slice(2, n - 2) for n in shape)
    assert np.abs(back - _ramp(shape, axis))[interior].max() <= 0.002


def test_bbox_is_the_resampled_region_and_reads_just_outside_it():
    shape = (60, 60, 60)
    bbox = (10, 58, 5, 45, 0, 60)
    reader = ScaledReader(_ramp(shape, 0), SCALE, bbox)
    assert reader.origin == (10, 5, 0) and reader.roi_shape == (48, 40, 60)
    assert reader.shape == (67, 56, 84)
    first = reader[(slice(0, 1), slice(0, 1), slice(0, 1))][0, 0, 0]
    assert first == pytest.approx(10 + (1 / SCALE - 1) / 2, abs=1e-5)  # below 10: voxel 9 is read
    assert reader.frame() == {"origin": [10, 5, 0], "roi_shape": [48, 40, 60],
                              "input_volume_shape": [60, 60, 60], "scaled_shape": [67, 56, 84]}


def test_a_patch_read_fetches_only_its_slab():
    seen = []

    class Recorder:
        shape, dtype = (200, 200, 200), np.dtype(np.uint8)

        def __getitem__(self, key):
            seen.append(key)
            return np.zeros(tuple(s.stop - s.start for s in key), np.uint8)

    ScaledReader(Recorder(), SCALE)[(slice(96, 288), slice(0, 192), slice(140, 280))]
    (z, y, x), = seen
    for sl, start, stop in ((z, 96, 288), (y, 0, 192), (x, 140, 280)):
        assert sl.start >= int(start / SCALE) - 1 and sl.stop <= int(stop / SCALE) + 2


@pytest.fixture(scope="module")
def volume_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("input_scale") / "vol.zarr"
    arr = ZarrWriter.create(path, shape=(60, 50, 70), chunks=(32, 32, 32), dtype="u1")
    arr[:] = np.random.default_rng(5).integers(0, 255, size=(60, 50, 70), dtype=np.uint8)
    return str(path)


def test_default_never_builds_a_resampled_reader(volume_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the resampler ran at the default scale")

    monkeypatch.setattr(scale_mod, "ScaledReader", refuse)
    for kwargs in ({}, {"input_scale": 1.0}):
        ds = VCDataset(input_path=volume_path, patch_size=(32, 32, 32), skip_empty_patches=False, **kwargs)
        assert ds.input_scale_frame is None and ds.input_shape == (60, 50, 70)


def test_dataset_tiles_the_resampled_bbox(volume_path):
    bbox = (5, 45, 0, 50, 10, 60)
    ds = VCDataset(input_path=volume_path, patch_size=(32, 32, 32), skip_empty_patches=False,
                   bbox=bbox, input_scale=SCALE)
    assert ds.input_shape == (56, 70, 70)
    assert ds.input_scale_frame["origin"] == [5, 0, 10]
    assert ds.non_empty_mask is None
    assert max(p[0] for p in ds.all_positions) + 32 == 56
    item = ds[0]
    assert item["data"].shape == (1, 32, 32, 32)


def _write_part(parent, part_id, logits, coords, scaled_shape, scale, frame):
    store = ZarrWriter.create(f"{parent}/logits_part_{part_id}.zarr", shape=logits.shape,
                              chunks=(1, *logits.shape[1:]), dtype=np.float16, skip_empty=True)
    store[...] = logits
    store.attrs.update(patch_size=list(logits.shape[2:]), original_volume_shape=list(scaled_shape))
    if scale != 1.0:
        store.attrs.update(input_scale=scale, input_scale_frame=frame)
    positions = ZarrWriter.create(f"{parent}/coordinates_part_{part_id}.zarr", shape=(len(coords), 3),
                                  chunks=(max(1, len(coords)), 3), dtype=np.int32)
    positions[...] = np.asarray(coords, np.int32)


@pytest.fixture
def scaled_parts(tmp_path):
    """One part on the x1.4 grid of a 20^3 bbox at (4, 6, 8) of a 32x30x34 volume, foreground logit +2."""
    frame = {"origin": [4, 6, 8], "roi_shape": [20, 20, 20], "input_volume_shape": [32, 30, 34],
             "scaled_shape": [28, 28, 28]}
    logits = np.zeros((8, 2, 16, 16, 16), np.float16)
    logits[:, 1] = 2.0
    coords = [(z, y, x) for z in (0, 12) for y in (0, 12) for x in (0, 12)]
    _write_part(tmp_path, 0, logits, coords, (28, 28, 28), SCALE, frame)
    return tmp_path, frame


def test_blend_and_finalize_maps_back_onto_the_input_grid(scaled_parts):
    parent, frame = scaled_parts
    final = f"{parent}/final.zarr"
    merge_inference_outputs(str(parent), final, num_workers=1, verbose=False,
                            finalize_config=FinalizeConfig(mode="binary"))
    out = open_zarr(final)
    assert out.shape == (1, 32, 30, 34) and out.dtype == np.uint8
    assert list(out.attrs["original_volume_shape"]) == [32, 30, 34]
    assert out.attrs["input_scale_backmapped"] is True
    values = np.asarray(out[...])[0]
    expected = int(np.clip(255 * np.exp(2.0) / (1 + np.exp(2.0)), 0, 255))
    # Blending gives the outer voxels of the resampled grid almost no Gaussian weight (as without the flag), so the
    # constant value is checked away from the bbox faces; the faces only have to be non-zero.
    assert values[8:20, 10:22, 12:24].min() >= expected - 1 and values[14, 16, 18] == expected
    assert values[4:24, 6:26, 8:28].min() > 0
    values[4:24, 6:26, 8:28] = 0
    assert not values.any()  # nothing outside the bbox
    assert not os.path.exists(scaled_output_path(final))


def test_finalize_after_blend_cuts_the_threshold_after_the_back_map(scaled_parts):
    parent, _ = scaled_parts
    blended = f"{parent}/blended.zarr"
    merge_inference_outputs(str(parent), blended, num_workers=1, verbose=False)
    assert open_zarr(blended).shape == (2, 28, 28, 28)  # blending alone stays on the resampled grid
    final = f"{parent}/final.zarr"
    finalize_logits(blended, final, mode="binary", threshold=0.5, num_workers=1, verbose=False)
    values = np.asarray(open_zarr(final)[...])[0]
    assert values.shape == (32, 30, 34)
    assert set(np.unique(values)) == {0, 255}
    assert (values[4:24, 6:26, 8:28] == 255).all()


def test_settings_that_cannot_be_mapped_back_are_refused(scaled_parts, tmp_path):
    parent, frame = scaled_parts
    with pytest.raises(ValueError, match="binary mode only"):
        merge_inference_outputs(str(parent), f"{parent}/m.zarr", num_workers=1, verbose=False,
                                finalize_config=FinalizeConfig(mode="multiclass"))
    with pytest.raises(ValueError, match="num_parts 1"):
        merge_inference_outputs(str(parent), f"{parent}/p.zarr", num_workers=1, verbose=False, num_parts=2,
                                finalize_config=FinalizeConfig(mode="binary"))
    _write_part(parent, 1, np.zeros((1, 2, 16, 16, 16), np.float16), [(0, 0, 0)], (28, 28, 28), 1.0, None)
    with pytest.raises(ValueError, match="different --input_scale"):
        merge_inference_outputs(str(parent), f"{parent}/x.zarr", num_workers=1, verbose=False,
                                finalize_config=FinalizeConfig(mode="binary"))


def test_backmap_threshold_range():
    for good in (None, 0.002, 0.2, 0.999):
        scale_mod.validate_backmap_threshold(good)
    for bad in (0.0, 0.001, 1.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="--input_scale.*--threshold_value"):
            scale_mod.validate_backmap_threshold(bad)


@pytest.mark.parametrize("threshold", [0.001, 1.0])
def test_a_threshold_the_back_map_cannot_cut_is_refused_before_any_work(scaled_parts, threshold):
    parent, _ = scaled_parts
    final = f"{parent}/final.zarr"
    with pytest.raises(ValueError, match="--threshold_value"):
        merge_inference_outputs(str(parent), final, num_workers=1, verbose=False,
                                finalize_config=FinalizeConfig(mode="binary", threshold=threshold))
    blended = f"{parent}/blended.zarr"
    merge_inference_outputs(str(parent), blended, num_workers=1, verbose=False)
    with pytest.raises(ValueError, match="--threshold_value"):
        finalize_logits(blended, final, mode="binary", threshold=threshold, num_workers=1, verbose=False)
    with pytest.raises(ValueError, match="--threshold_value"):
        scale_mod.backmap_to_input_lattice(blended, final, threshold=threshold)
    assert not os.path.exists(final) and not os.path.exists(scaled_output_path(final))


def test_the_temporary_store_path_takes_a_trailing_separator_and_a_path_object(tmp_path):
    assert scaled_output_path("runs/final.zarr/") == "runs/final.input_scale_tmp.zarr"
    assert scaled_output_path("runs/final.zarr\\") == "runs/final.input_scale_tmp.zarr"
    assert scaled_output_path(tmp_path / "final.zarr") == str(tmp_path / "final.input_scale_tmp.zarr")
    assert scaled_output_path("s3://bucket/run/final.zarr/") == "s3://bucket/run/final.input_scale_tmp.zarr"
    store = tmp_path / "final.input_scale_tmp.zarr"
    store.mkdir()
    scale_mod.remove_path(store)
    assert not store.exists()


def test_predict_cli_default_and_refusals(tmp_path):
    required = ["--model_path", "m", "--input_dir", "i", "--output_dir", "o"]
    assert build_parser().parse_args(required).input_scale == 1.0
    assert build_parser().parse_args([*required, "--input-scale", "1.4"]).input_scale == 1.4
    common = dict(model_path="m", input_dir=str(tmp_path), output_dir=str(tmp_path / "out"))
    with pytest.raises(ValueError, match="blend_in_memory"):
        Inferer(**common, input_scale=SCALE, in_memory_blend={"output_path": str(tmp_path / "f.zarr")})
    with pytest.raises(ValueError, match="save_softmax"):
        Inferer(**common, input_scale=SCALE, save_softmax=True)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="input_scale"):
            Inferer(**common, input_scale=bad)
    assert Inferer(**common).input_scale == 1.0


# One real crop, end to end, when the job that tests the flag provides it (a Paris 4 L2 zarr and a surface model).
REAL_CROP = os.environ.get("VESUVIUS_INPUT_SCALE_CROP")
REAL_MODEL = os.environ.get("VESUVIUS_INPUT_SCALE_MODEL")
REAL_BBOX = os.environ.get("VESUVIUS_INPUT_SCALE_BBOX")


@pytest.mark.skipif(not (REAL_CROP and REAL_MODEL and REAL_BBOX and os.path.exists(REAL_CROP)),
                    reason="real-crop input, model and bbox not provided")
def test_real_crop_predict_blend_finalize(tmp_path):
    bin_dir = Path(sys.executable).parent
    pred, final = tmp_path / "pred", tmp_path / "final.zarr"
    subprocess.run([str(bin_dir / "vesuvius.predict"), "--model_path", REAL_MODEL, "--input_dir", REAL_CROP,
                    "--output_dir", str(pred), "--disable_tta", "--bbox", REAL_BBOX, "--input_scale", str(SCALE)],
                   check=True)
    logits = open_zarr(str(pred / "logits_part_0.zarr"))
    assert logits.attrs["input_scale"] == SCALE
    subprocess.run([str(bin_dir / "vesuvius.blend_and_finalize"), str(pred), str(final)], check=True)
    source, out = open_zarr(REAL_CROP), open_zarr(str(final))
    assert tuple(out.shape[1:]) == tuple(source.shape)
    lo, hi = zip(*[map(int, r.split(":")) for r in REAL_BBOX.split(",")])
    values = np.asarray(out[...])[0]
    inside = values[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].copy()
    assert inside.max() > 0
    values[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = 0
    assert not values.any()
