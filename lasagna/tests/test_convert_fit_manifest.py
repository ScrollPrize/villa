"""Channel selection for legacy CZYX fit groups."""

import numpy as np
import pytest
from vc_reader.reader import ZarrWriter, open_group, open_zarr

import convert_fit_zarr_to_vc3d_omezarr as convert
from lasagna_volume import ChannelGroup, LasagnaVolume
from omezarr_pyramid import _mean_pool2x_u8, _moment_pool2x_normals


@pytest.fixture
def fit(tmp_path):
    channels = ["cos", "grad_mag", "nx", "ny"]
    data = np.random.default_rng(1).integers(1, 255, (4, 8, 8, 8), dtype=np.uint8)
    data[1, 0, 0, 0] = 0
    array = ZarrWriter.create(tmp_path / "fit.zarr", shape=data.shape, chunks=(1, 8, 8, 8), dtype=np.uint8)
    array[:] = data
    manifest = LasagnaVolume(path=tmp_path / "fit.lasagna.json", base_shape_zyx=(16, 16, 16),
                             groups={"fit": ChannelGroup("fit.zarr", 1, channels)})
    manifest.save()
    return manifest, data


def _convert(manifest, channels=None):
    convert.run_from_manifest(manifest_path=str(manifest.path), output_prefix=str(manifest.path.parent / "out"),
                              levels=3, chunk=8, workers=1, channels=channels)


def test_select_nonzero_channel_without_changing_source_or_siblings(fit, tmp_path):
    manifest, data = fit
    source = tmp_path / "fit.zarr"
    before = dict(open_zarr(source).attrs)
    sibling = tmp_path / "out_cos.ome.zarr"
    sibling.mkdir()
    (sibling / "keep").touch()
    _convert(manifest, ["grad_mag", "grad_mag"])
    out = tmp_path / "out_grad_mag.ome.zarr"
    assert set(tmp_path.glob("*.ome.zarr")) == {out, sibling}
    assert (sibling / "keep").exists()
    assert dict(open_zarr(source).attrs) == before
    assert open_group(out).attrs["vc3d_convert"]["channel_index"] == 1
    np.testing.assert_array_equal(open_zarr(out / "1")[...], data[1])
    np.testing.assert_array_equal(open_zarr(out / "2")[...], _mean_pool2x_u8(data[1], zero_overrides=True))


@pytest.mark.parametrize("channels", [["ny"], ["ny", "cos", "nx"]])
def test_selected_normals_keep_paired_reduction(fit, tmp_path, channels):
    manifest, data = fit
    _convert(manifest, channels)
    assert {p.name for p in tmp_path.glob("*.ome.zarr")} == {f"out_{ch}.ome.zarr" for ch in channels}
    for i, expected in enumerate(_moment_pool2x_normals(data[2], data[3]), start=2):
        name = manifest.groups["fit"].channels[i]
        if name in channels:
            out = tmp_path / f"out_{name}.ome.zarr"
            assert open_group(out).attrs["vc3d_convert"]["channel_index"] == i
            np.testing.assert_array_equal(open_zarr(out / "2")[...], expected)


def test_default_selection_across_groups(fit, tmp_path):
    manifest, data = fit
    manifest.groups["pred"] = ChannelGroup("pred.zarr", 1, ["other", "pred_dt"])
    manifest.save()
    array = ZarrWriter.create(tmp_path / "pred.zarr", shape=data[:2].shape, chunks=(1, 8, 8, 8), dtype=np.uint8)
    array[:] = data[:2]
    array.attrs["preprocess_params"] = {"keep": True}
    _convert(manifest)
    assert {p.name for p in tmp_path.glob("*.ome.zarr")} == {"out_cos.ome.zarr", "out_pred_dt.ome.zarr"}
    np.testing.assert_array_equal(open_zarr(tmp_path / "out_cos.ome.zarr" / "1")[...], data[0])
    np.testing.assert_array_equal(open_zarr(tmp_path / "out_pred_dt.ome.zarr" / "1")[...], data[1])


def test_levels_must_include_every_selected_input_before_writing(fit, tmp_path):
    manifest, data = fit
    manifest.groups["pred"] = ChannelGroup("pred.zarr", 3, ["pred_dt"])
    manifest.save()
    coarse = data[:1, ::4, ::4, ::4]
    array = ZarrWriter.create(tmp_path / "pred.zarr", shape=coarse.shape, chunks=coarse.shape, dtype=np.uint8)
    array[:] = coarse

    # Three levels suffice when the coarser group is not selected.
    _convert(manifest, ["cos"])
    marker = tmp_path / "out_cos.ome.zarr" / "keep"
    marker.touch()
    with pytest.raises(ValueError, match="group 'pred': --levels must be at least 4"):
        _convert(manifest)
    assert marker.exists()
    assert not (tmp_path / "out_pred_dt.ome.zarr").exists()

    convert.run_from_manifest(manifest_path=str(manifest.path), output_prefix=str(tmp_path / "out"),
                              levels=4, chunk=8, workers=1)
    np.testing.assert_array_equal(open_zarr(tmp_path / "out_pred_dt.ome.zarr" / "3")[...], coarse[0])


def test_selection_cannot_replace_another_manifest_input(fit, tmp_path):
    manifest, _ = fit
    target = tmp_path / "out_cos.ome.zarr"
    target.symlink_to(tmp_path / "fit.zarr", target_is_directory=True)
    with pytest.raises(ValueError, match="overlaps manifest input"):
        _convert(manifest, ["cos"])


def test_output_cannot_remove_a_symlink_used_by_the_manifest(fit, tmp_path):
    manifest, _ = fit
    target = tmp_path / "out_cos.ome.zarr"
    target.mkdir()
    link = target / "data"
    link.symlink_to(tmp_path / "fit.zarr", target_is_directory=True)
    manifest.groups["fit"].zarr_path = "out_cos.ome.zarr/data"
    manifest.save()
    with pytest.raises(ValueError, match="overlaps manifest input"):
        _convert(manifest, ["cos"])
    assert link.is_symlink()


@pytest.mark.parametrize("direct", [True, False])
def test_later_output_cannot_break_an_input_link_chain(fit, tmp_path, direct):
    manifest, data = fit
    first = tmp_path / "out_cos.ome.zarr"
    first.mkdir()
    marker = first / "keep"
    marker.touch()
    later = tmp_path / "out_grad_mag.ome.zarr"
    later.mkdir()
    (later / "current").symlink_to("../fit.zarr", target_is_directory=True)
    source = tmp_path / "active.zarr"
    source.symlink_to("out_grad_mag.ome.zarr/current", target_is_directory=True)
    if direct:
        ZarrWriter.open(source).attrs["preprocess_params"] = {"channels": manifest.groups["fit"].channels}
        with pytest.raises(ValueError, match="overlaps input"):
            convert.run(input_path=str(source), output_prefix=str(tmp_path / "out"), levels=1, chunk=8, workers=1)
    else:
        manifest.groups["fit"].zarr_path = source.name
        manifest.save()
        with pytest.raises(ValueError, match="overlaps manifest input"):
            _convert(manifest, ["cos", "grad_mag"])
    assert marker.exists()
    np.testing.assert_array_equal(open_zarr(source)[...], data)


@pytest.mark.parametrize("field", ["umbilicus_json", "init_shell_dir", "provenance_json"])
def test_later_output_cannot_delete_manifest_auxiliary_data(fit, tmp_path, field):
    manifest, _ = fit
    target = tmp_path / "out_grad_mag.ome.zarr"
    target.mkdir()
    asset = target / "input.json"
    asset.write_text("{}")
    path = target if field == "init_shell_dir" else asset
    setattr(manifest, field, str(path.relative_to(tmp_path)))
    manifest.save()
    with pytest.raises(ValueError, match="overlaps manifest input"):
        _convert(manifest, ["cos", "grad_mag"])
    assert not (tmp_path / "out_cos.ome.zarr").exists()
    assert asset.read_text() == "{}"


def test_unrelated_links_and_optional_manifest_paths_allow_export(fit, tmp_path):
    manifest, data = fit
    (tmp_path / "active").symlink_to("current", target_is_directory=True)
    (tmp_path / "current").symlink_to("fit.zarr", target_is_directory=True)
    manifest.groups["fit"].zarr_path = "active"
    manifest.umbilicus_json = "missing.json"
    manifest.init_shell_dir = "init"
    manifest.provenance_json = "inference.json"
    manifest.save()
    _convert(manifest, ["cos"])
    np.testing.assert_array_equal(open_zarr(tmp_path / "out_cos.ome.zarr" / "1")[...], data[0])


def test_new_output_cannot_be_nested_in_a_source(fit, tmp_path):
    manifest, _ = fit
    alias = tmp_path / "FIT.zarr"
    if not alias.exists():
        alias.symlink_to(tmp_path / "fit.zarr", target_is_directory=True)
    with pytest.raises(ValueError, match="overlaps manifest input"):
        convert.run_from_manifest(manifest_path=str(manifest.path), output_prefix=str(alias / "out"),
                                  channels=["cos"], levels=3, chunk=8, workers=1)
    assert not (alias / "out_cos.ome.zarr").exists()


def test_resolve_missing_channel_before_any_write(fit, tmp_path):
    manifest, _ = fit
    with pytest.raises(KeyError, match="missing"):
        _convert(manifest, ["cos", "missing"])
    assert not list(tmp_path.glob("*.ome.zarr"))


def test_manifest_channel_count_must_match_source(fit, tmp_path):
    manifest, _ = fit
    manifest.groups["fit"].channels.pop()
    manifest.save()
    with pytest.raises(ValueError, match="expected CZYX with 3 channels"):
        _convert(manifest, ["cos"])
    assert not list(tmp_path.glob("*.ome.zarr"))


@pytest.mark.parametrize("last, error", [
    ("cos", "duplicate channel"),
    ("nested/ny", "invalid channel name"),
    ("", "invalid channel name"),
])
def test_direct_rejects_invalid_output_names_before_writing(fit, tmp_path, last, error):
    manifest, _ = fit
    source = tmp_path / "fit.zarr"
    array = ZarrWriter.open(source)
    channels = manifest.groups["fit"].channels[:-1] + [last]
    array.attrs["preprocess_params"] = {"scaledown": 2, "channels": channels}
    first = tmp_path / "out_cos.ome.zarr"
    first.mkdir()
    marker = first / "keep"
    marker.touch()

    with pytest.raises(ValueError, match=error):
        convert.run(input_path=str(source), output_prefix=str(tmp_path / "out"),
                    levels=3, chunk=8, workers=1, base_shape=(16, 16, 16))
    assert marker.exists()
    assert list(tmp_path.glob("out_*")) == [first]


@pytest.mark.parametrize("left, right", [("cos", "COS"), ("\u00e9", "e\u0301")])
@pytest.mark.parametrize("direct", [True, False])
def test_channel_names_follow_destination_filesystem(fit, tmp_path, left, right, direct):
    manifest, data = fit
    names = ["first", left, "third", right]
    source = tmp_path / "fit.zarr"
    if direct:
        array = ZarrWriter.open(source)
        array.attrs["preprocess_params"] = {"scaledown": 2, "channels": names}
    else:
        manifest.groups["fit"].channels = names[:3] + ["fourth"]
        manifest.groups["other"] = ChannelGroup("other.zarr", 1, [right])
        manifest.save()
        other = ZarrWriter.create(tmp_path / "other.zarr", shape=data[3:].shape, chunks=data[3:].shape, dtype=np.uint8)
        other[:] = data[3:]

    def export():
        if direct:
            convert.run(input_path=str(source), output_prefix=str(tmp_path / "out"),
                        levels=3, chunk=8, workers=1, base_shape=(16, 16, 16))
        else:
            _convert(manifest, names)

    # Probe independently of the converter. On a case-sensitive volume
    # distinct spellings may legitimately represent different channels.
    (tmp_path / left).mkdir()
    marker = tmp_path / "out_first.ome.zarr" / "keep"
    marker.parent.mkdir()
    marker.touch()
    if (tmp_path / right).exists():
        with pytest.raises(ValueError, match="same output"):
            export()
        assert marker.exists()
        assert list(tmp_path.glob("out_*")) == [marker.parent]
    else:
        export()
        for i, name in enumerate(names):
            np.testing.assert_array_equal(open_zarr(tmp_path / f"out_{name}.ome.zarr" / "1")[...], data[i])


@pytest.mark.parametrize("channel", ["cos", "ny"])
def test_direct_checks_all_outputs_before_replacing_any(fit, tmp_path, channel):
    manifest, data = fit
    source = tmp_path / f"out_{channel}.ome.zarr"
    (tmp_path / "fit.zarr").rename(source)
    array = ZarrWriter.open(source)
    array.attrs["preprocess_params"] = {"scaledown": 2, "channels": manifest.groups["fit"].channels}
    first = tmp_path / "out_cos.ome.zarr"
    first.mkdir(exist_ok=True)
    sentinel = first / "keep"
    sentinel.touch()

    with pytest.raises(ValueError, match="overlaps input"):
        convert.run(input_path=str(source), output_prefix=str(tmp_path / "out"),
                    levels=3, chunk=8, workers=1, base_shape=(16, 16, 16))
    assert sentinel.exists()
    assert set(tmp_path.glob("*.ome.zarr")) == {first, source}
    np.testing.assert_array_equal(open_zarr(source)[...], data)


@pytest.mark.parametrize("shape, dtype, error", [
    ((4, 8, 8, 8), np.uint8, "expected CZYX with 2 channels"),
    ((8, 8, 8), np.uint8, "input must be"),
    ((2, 8, 8, 8), np.uint16, "input dtype must be uint8"),
])
def test_invalid_later_group_preserves_first_output(fit, tmp_path, shape, dtype, error):
    manifest, _ = fit
    manifest.groups["pred"] = ChannelGroup("pred.zarr", 1, ["other", "pred_dt"])
    manifest.save()
    ZarrWriter.create(tmp_path / "pred.zarr", shape=shape, chunks=shape, dtype=dtype)
    first = tmp_path / "out_cos.ome.zarr"
    first.mkdir()
    marker = first / "keep"
    marker.touch()

    with pytest.raises(ValueError, match=error):
        _convert(manifest, ["cos", "pred_dt"])
    assert marker.exists()
    assert set(tmp_path.glob("*.ome.zarr")) == {first}


@pytest.mark.parametrize("base_shape", [None, (16, 16, 16)])
def test_unselected_group_does_not_need_to_exist(fit, tmp_path, base_shape):
    manifest, data = fit
    manifest.base_shape_zyx = base_shape
    manifest.groups = {"pred": ChannelGroup("missing.zarr", 1, ["pred_dt"]), **manifest.groups}
    manifest.save()
    _convert(manifest, ["cos"])
    out = tmp_path / "out_cos.ome.zarr"
    assert open_zarr(out / "0").shape == (16, 16, 16)
    np.testing.assert_array_equal(open_zarr(out / "1")[...], data[0])


def test_inference_requires_the_finest_grid_even_when_unselected(fit, tmp_path):
    manifest, data = fit
    manifest.base_shape_zyx = None
    manifest.groups["pred"] = ChannelGroup("fine.zarr", 0, ["pred_dt"])
    manifest.save()
    out = tmp_path / "out_cos.ome.zarr"
    with pytest.raises(ValueError, match="Cannot determine base_shape"):
        _convert(manifest, ["cos"])
    assert not out.exists()

    # The 8³ fit alone cannot distinguish 15 from 16 at level zero.
    shape = (15, 16, 15)
    ZarrWriter.create(tmp_path / "fine.zarr", shape=(1, *shape), chunks=(1, 8, 8, 8), dtype=np.uint8)
    _convert(manifest, ["cos"])
    assert open_zarr(out / "0").shape == shape
    np.testing.assert_array_equal(open_zarr(out / "1")[...], data[0])


@pytest.mark.parametrize("base_shape", [None, (16, 16, 16)])
def test_conflicting_scale_in_later_selection_preserves_outputs(fit, tmp_path, base_shape):
    manifest, _ = fit
    manifest.base_shape_zyx = base_shape
    manifest.groups["pred"] = ChannelGroup("pred.zarr", 2, ["pred_dt"])
    manifest.save()
    shape = (1, 4, 4, 4)
    array = ZarrWriter.create(tmp_path / "pred.zarr", shape=shape, chunks=shape, dtype=np.uint8)
    array.attrs["preprocess_params"] = {"scaledown": 2}

    # An unused coarser group need not agree. Once selected it would
    # write to level 1 even though the manifest places it at level 2.
    _convert(manifest, ["cos"])
    marker = tmp_path / "out_cos.ome.zarr" / "keep"
    marker.touch()
    with pytest.raises(ValueError, match="pred.*scaledown=2.*manifest factor 4"):
        _convert(manifest, ["cos", "pred_dt"])
    assert marker.exists()
    assert not (tmp_path / "out_pred_dt.ome.zarr").exists()


def test_conflicting_scale_in_grid_source(fit, tmp_path):
    manifest, data = fit
    manifest.base_shape_zyx = None
    manifest.groups = {"fine": ChannelGroup("fine.zarr", 0, ["pred_dt"]), **manifest.groups}
    manifest.save()
    shape = (1, 16, 16, 16)
    array = ZarrWriter.create(tmp_path / "fine.zarr", shape=shape, chunks=shape, dtype=np.uint8)
    array.attrs["preprocess_params"] = {"scaledown": 2}
    with pytest.raises(ValueError, match="fine.*scaledown=2.*manifest factor 1"):
        _convert(manifest, ["cos"])
    assert not (tmp_path / "out_cos.ome.zarr").exists()

    array.attrs["preprocess_params"] = {"scaledown": 1}
    _convert(manifest, ["cos"])
    np.testing.assert_array_equal(open_zarr(tmp_path / "out_cos.ome.zarr" / "1")[...], data[0])


def test_swapped_channel_order_stops_before_export(fit, tmp_path):
    manifest, _ = fit
    array = ZarrWriter.open(tmp_path / "fit.zarr")
    array.attrs["preprocess_params"] = {"channels": ["cos", "grad_mag", "nx", "ny"]}
    manifest.groups["fit"].channels = ["grad_mag", "cos", "nx", "ny"]
    manifest.save()

    with pytest.raises(ValueError, match="fit.*preprocess_params.channels.*cos.*grad_mag.*manifest.*grad_mag.*cos"):
        _convert(manifest, ["cos"])
    assert not list(tmp_path.glob("*.ome.zarr"))


def test_stale_channel_order_in_later_selection_preserves_outputs(fit, tmp_path):
    manifest, _ = fit
    manifest.groups["labels"] = ChannelGroup("labels.zarr", 1, ["pred_dt"])
    manifest.save()
    shape = (1, 8, 8, 8)
    array = ZarrWriter.create(tmp_path / "labels.zarr", shape=shape, chunks=shape, dtype=np.uint8)
    array.attrs["preprocess_params"] = {"channels": ["normal_valid"]}

    _convert(manifest, ["cos"])
    marker = tmp_path / "out_cos.ome.zarr" / "keep"
    marker.touch()
    with pytest.raises(ValueError, match="labels.*normal_valid.*pred_dt"):
        _convert(manifest)
    assert marker.exists()
    assert not (tmp_path / "out_pred_dt.ome.zarr").exists()


def test_packed_channel_view_keeps_aliases(fit, tmp_path):
    manifest, data = fit
    array = ZarrWriter.open(tmp_path / "fit.zarr")
    physical = ["unused", "variant_presence", "variant_nx", "variant_ny"]
    array.attrs["preprocess_params"] = {"channels": physical}
    manifest.extra_fields["packed_channel_view"] = True
    manifest.groups["fit"].channels = ["unused_fit_0", "presence", "nx", "ny"]
    manifest.save()

    _convert(manifest, ["presence"])
    np.testing.assert_array_equal(open_zarr(tmp_path / "out_presence.ome.zarr" / "1")[...], data[1])
    assert open_zarr(tmp_path / "fit.zarr").attrs["preprocess_params"]["channels"] == physical


@pytest.mark.parametrize("source", ["array", "manifest"])
def test_empty_later_crop_preserves_previews(fit, tmp_path, source):
    manifest, _ = fit
    manifest.groups["labels"] = ChannelGroup("labels.zarr", 1, ["pred_dt"])
    shape = (1, 8, 8, 8)
    labels = ZarrWriter.create(tmp_path / "labels.zarr", shape=shape, chunks=shape, dtype=np.uint8)
    outside = (16, 0, 0, 4, 16, 16)
    if source == "array":
        labels.attrs["preprocess_params"] = {"crop_xyzwhd": list(outside)}
    else:
        manifest.crops = [outside]
        # The first group overrides the manifest crop and can still be exported.
        array = ZarrWriter.open(tmp_path / "fit.zarr")
        array.attrs["preprocess_params"] = {"crop_xyzwhd": [0, 0, 0, 16, 16, 16]}
    manifest.save()

    _convert(manifest, ["cos"])
    marker = tmp_path / "out_cos.ome.zarr" / "keep"
    marker.touch()
    with pytest.raises(ValueError, match="empty crop selection"):
        _convert(manifest)
    assert marker.exists()
    assert not (tmp_path / "out_pred_dt.ome.zarr").exists()


def test_manifest_crop_keeps_partial_voxels_at_both_edges(fit, tmp_path):
    manifest, data = fit
    manifest.crops = [(3, 5, 7, 4, 6, 8)]
    manifest.save()
    _convert(manifest, ["cos"])

    expected = np.zeros_like(data[0])
    expected[3:8, 2:6, 1:4] = data[0, 3:8, 2:6, 1:4]
    np.testing.assert_array_equal(open_zarr(tmp_path / "out_cos.ome.zarr" / "1")[...], expected)


def test_later_crop_must_fit_the_destination_before_writing(fit, tmp_path):
    manifest, _ = fit
    manifest.base_shape_zyx = (16, 16, 15)
    manifest.groups["pred"] = ChannelGroup("pred.zarr", 1, ["pred_dt"])
    manifest.save()
    shape = (1, 8, 8, 9)
    pred = ZarrWriter.create(tmp_path / "pred.zarr", shape=shape, chunks=shape, dtype=np.uint8)
    pred[:] = np.full(shape, 37, dtype=np.uint8)
    # [6, 9) fits the padded source but extends past the eight-voxel output.
    pred.attrs["preprocess_params"] = {"crop_xyzwhd": [12, 0, 0, 5, 16, 16]}
    _convert(manifest, ["cos"])
    marker = tmp_path / "out_cos.ome.zarr" / "keep"
    marker.touch()
    with pytest.raises(ValueError, match="group 'pred': crop ending at .* exceeds level 1"):
        _convert(manifest)
    assert marker.exists()
    assert not (tmp_path / "out_pred_dt.ome.zarr").exists()

    # Keep the last partial voxel of the odd full-resolution grid.
    pred.attrs["preprocess_params"] = {"crop_xyzwhd": [12, 0, 0, 3, 16, 16]}
    _convert(manifest)
    expected = np.zeros((8, 8, 8), dtype=np.uint8)
    expected[:, :, 6:] = 37
    np.testing.assert_array_equal(open_zarr(tmp_path / "out_pred_dt.ome.zarr" / "1")[...], expected)


def test_nonpositive_crop_grid_preserves_preview(fit, tmp_path):
    manifest, _ = fit
    _convert(manifest)
    marker = tmp_path / "out_cos.ome.zarr" / "keep"
    marker.touch()
    with pytest.raises(ValueError, match="base shape dimensions must be positive"):
        convert.run_from_manifest(manifest_path=str(manifest.path), output_prefix=str(tmp_path / "out"),
                                  levels=3, chunk=8, workers=1, base_shape=(16, 16, 0))
    assert marker.exists()
