from pathlib import Path
import ast
import json

import numpy as np
import pytest
from vc_reader.reader import ZarrWriter, open_group, open_zarr

from lasagna.compact_zarr import CompactOutputAdapter, resolve_output
from lasagna.lasagna_volume import LasagnaVolume
from lasagna.tiled_predict3d import OutputProductSpec


def product(name, channels, level=0, dtype=np.uint8):
    return OutputProductSpec(name=name, channels=channels, level=level, scaledown=2**level,
                             chunk_size=4, dtype=dtype, inference_scaledown=2**level,
                             pyramid_policy="custom")


def test_native_only_policy_and_mixed_policy_rejection(tmp_path):
    from dataclasses import replace
    p = replace(product("fiber", ["presence"]), pyramid_policy="none")
    output = CompactOutputAdapter(root=tmp_path / "native.zarr", products=(p,),
                                  n_levels=3, validity_channel="presence")
    output.prepare(base_shape_zyx=(8,8,8), ome_chunk=4)
    output.write_products_chunk([(p, {"presence": np.ones((4,4,4), np.uint8)})], chunk_origin_zyx=(0,0,0))
    output.build_pyramids(workers=1)
    assert list(open_group(tmp_path / "native.zarr/sd0").array_keys()) == ["0"]
    attrs = json.loads((tmp_path / "native.zarr/sd0/.zattrs").read_text())
    assert [d["path"] for d in attrs["multiscales"][0]["datasets"]] == ["0"]
    assert attrs["lasagna_pyramid_downsample"] == {"presence": "none"}
    with pytest.raises(ValueError, match="cannot mix"):
        CompactOutputAdapter(root=tmp_path / "mixed.zarr", products=(p, product("width", ["width"])),
                             n_levels=3, validity_channel="presence")


def test_special_reducers_do_not_compute_discarded_scalar_means(tmp_path, monkeypatch):
    from lasagna.compact_zarr import _build_compact_pyramid_chunk
    import lasagna.omezarr_pyramid as pyramid
    p = product("fiber", ["presence", "nx", "ny", "width", "grad_mag"])
    output = CompactOutputAdapter(root=tmp_path / "p.zarr", products=(p,), n_levels=2,
                                  validity_channel="presence", blank_invalid=True)
    output.prepare(base_shape_zyx=(4,4,4), ome_chunk=4)
    output.write_products_chunk([(p, {n: np.full((4,4,4), 128, np.uint8) for n in p.channel_names})],
                                chunk_origin_zyx=(0,0,0))
    calls = []
    original = pyramid._mean_pool2x_u8
    def counted(*args, **kwargs):
        calls.append(kwargs.get("zero_overrides", False))
        return original(*args, **kwargs)
    monkeypatch.setattr(pyramid, "_mean_pool2x_u8", counted)
    _build_compact_pyramid_chunk((0,0,0), source_path=str(output.array_path(p)),
        dest_path=str(output.array_path(p, 1)), names=p.channel_names,
        channel_dtypes={n: np.dtype("uint8") for n in p.channel_names}, blank_invalid=True)
    assert calls == [False, True]  # presence and magnitude only
    output.build_pyramids(workers=1)
    methods = json.loads((tmp_path / "p.zarr/sd0/.zattrs").read_text())["lasagna_pyramid_downsample"]
    assert methods == dict(presence="mean_pool2x", nx="normal_second_moment_mean_pool2x",
                          ny="normal_second_moment_mean_pool2x", width="mean_pool2x_valid_presence",
                          grad_mag="mean_pool2x_zero_overrides")


def test_touched_python_parses():
    root = Path(__file__).resolve().parents[2]
    for name in ["lasagna/compact_zarr.py", "lasagna/lasagna_volume.py", "lasagna/preprocess_cos_omezarr.py",
                 "lasagna/tiled_predict3d.py", "lasagna/demand_predict3d.py", "lasagna/inference_provenance.py",
                 "vesuvius/src/vesuvius/neural_tracing/fiber_trace_3d/infer.py",
                 "vesuvius/src/vesuvius/neural_tracing/fiber_trace_3d/live_evaluate.py"]:
        ast.parse((root / name).read_text(), filename=name)


def test_packed_atomic_blank_resume_pyramid(tmp_path):
    p = product("fiber", ["presence", "nx", "ny"])
    width = product("width", ["width"])
    output = CompactOutputAdapter(root=tmp_path / "prediction.zarr", products=(p, width),
                                  n_levels=2, validity_channel="presence", blank_invalid=True)
    output.prepare(base_shape_zyx=(5, 5, 5), ome_chunk=4)
    values = np.full((4, 4, 4), 255, np.uint8)
    presence = values.copy()
    presence[0, 0, 0] = 0
    data = [(p, dict(presence=presence, nx=values, ny=values)), (width, dict(width=values))]
    output.write_products_chunk(data, chunk_origin_zyx=(0, 0, 0))
    array = open_zarr(tmp_path / "prediction.zarr/sd0/0")
    assert array.chunks == (4, 4, 4, 4)
    assert np.array_equal(array[:, 0, 0, 0], [0, 0, 0, 0])
    assert np.array_equal(array[:, 1, 1, 1], [255]*4)
    assert output.validate_chunk((0, 0, 0))
    manifest = LasagnaVolume.load(tmp_path / "prediction.zarr")
    assert manifest.validity_channel == "presence"
    assert manifest.groups["sd0"].channels == ["presence", "nx", "ny", "width"]
    output.prepare(base_shape_zyx=(5, 5, 5), ome_chunk=4)
    with pytest.raises(ValueError, match="partial"):
        output.write_products_chunk(data[:1], chunk_origin_zyx=(0, 0, 0))
    output.build_pyramids(workers=2)
    assert ZarrWriter.open(tmp_path / "prediction.zarr/sd0/1").chunk_exists((0, 0, 0, 0))
    output.write_products_chunk(data, chunk_origin_zyx=(0, 0, 0))
    assert not ZarrWriter.open(tmp_path / "prediction.zarr/sd0/1").chunk_exists((0, 0, 0, 0))


def test_pyramid_auto_workers_progress_resume_and_exact_output(tmp_path, monkeypatch, capsys):
    import lasagna.compact_zarr as compact
    monkeypatch.setattr(compact.multiprocessing, "cpu_count", lambda: 2)
    p = product("fiber", ["presence", "nx", "ny", "width", "sheet_nx", "sheet_ny"])
    rng = np.random.default_rng(19)
    data = {name: rng.integers(0, 256, (16, 16, 16), dtype=np.uint8) for name in p.channel_names}
    data['presence'][::2] = 0
    results = []
    for workers in (1, 0):
        root = tmp_path / f"workers{workers}.zarr"
        output = CompactOutputAdapter(root=root, products=(p,), n_levels=3,
                                      validity_channel="presence", blank_invalid=True)
        output.prepare(base_shape_zyx=(16, 16, 16), ome_chunk=4)
        for z in range(0, 16, 4):
            for y in range(0, 16, 4):
                for x in range(0, 16, 4):
                    output.write_products_chunk([(p, {name: a[z:z+4,y:y+4,x:x+4] for name,a in data.items()})],
                                                chunk_origin_zyx=(z,y,x))
        output.build_pyramids(workers=workers)
        results.append([open_zarr(root / 'sd0' / str(level))[:] for level in (1,2)])
        published = root / 'sd0/1/0/0/0/0'
        modified = published.stat().st_mtime_ns
        output.build_pyramids(workers=workers)
        assert published.stat().st_mtime_ns == modified
        if workers == 0:
            dest = ZarrWriter.open(root / "sd0/1")
            dest.remove_chunk((0, 1, 1, 1))
            output.build_pyramids(workers=workers)
            np.testing.assert_array_equal(open_zarr(root / "sd0/1")[:], results[-1][0])
            assert published.stat().st_mtime_ns == modified
    for serial, parallel in zip(*results):
        np.testing.assert_array_equal(serial, parallel)
    log = capsys.readouterr().out
    assert log.count('[pyramid sd0 L1] workers=2') == 1
    assert '8/8 (100.0%)' in log
    assert 'skip_existing=8' in log
    assert 'skip_existing=7' in log
    assert 'eta ' in log


def test_scales_validity_and_zero_chunks(tmp_path):
    cos = product("cos", ["cos"])
    normal = product("normal", ["grad_mag", "nx", "ny"], level=1)
    output = CompactOutputAdapter(root=tmp_path / "normal.zarr", products=(cos, normal),
                                  n_levels=2, validity_channel="grad_mag")
    output.prepare(base_shape_zyx=(8,8,8), ome_chunk=4)
    output.write_products_chunk([(normal, {c: np.zeros((4,4,4), np.uint8) for c in normal.channel_names})],
                                chunk_origin_zyx=(0,0,0))
    assert output.product_chunk_complete(normal, chunk_origin_zyx=(0,0,0))
    manifest = LasagnaVolume.load(tmp_path / "normal.zarr")
    assert set(manifest.groups) == {"sd0", "sd1"}
    attrs = json.loads((tmp_path / "normal.zarr/.zattrs").read_text())
    del attrs["lasagna"]["validity_channel"]
    with pytest.raises(ValueError, match="validity"):
        LasagnaVolume.validate_compact(attrs["lasagna"])


def test_chunk_validity_stores_all_zero_chunks(tmp_path):
    """With validity by chunk existence, a computed chunk that is entirely zero is
    still published: its existence is what marks the voxels as predicted."""
    p = product("fiber", ["presence", "nx", "ny"])
    output = CompactOutputAdapter(root=tmp_path / "chunks.zarr", products=(p,), n_levels=1, validity_channel="chunks")
    output.prepare(base_shape_zyx=(4, 8, 4), ome_chunk=4)
    output.write_products_chunk([(p, {c: np.zeros((4, 4, 4), np.uint8) for c in p.channel_names})],
                                chunk_origin_zyx=(0, 0, 0))
    writer = ZarrWriter.open(tmp_path / "chunks.zarr/sd0/0")
    assert writer.chunk_exists((0, 0, 0, 0))
    assert not writer.chunk_exists((0, 0, 1, 0))
    manifest = LasagnaVolume.load(tmp_path / "chunks.zarr")
    assert manifest.validity_by_chunks and manifest.validity_channel == "chunks"
    with pytest.raises(ValueError, match="chunks"):
        CompactOutputAdapter(root=tmp_path / "bad.zarr", products=(product("x", ["chunks", "nx"]),),
                             n_levels=1, validity_channel="chunks").prepare(base_shape_zyx=(4, 4, 4), ome_chunk=4)
    with pytest.raises(ValueError, match="validity_channel"):
        CompactOutputAdapter(root=tmp_path / "bad2.zarr", products=(p,), n_levels=1, validity_channel="missing")


def test_output_resolution(tmp_path):
    assert resolve_output(tmp_path / "new.lasagna.json")[0].name == "new.zarr"
    old = tmp_path / "old.lasagna.json"
    old.write_text("{}")
    assert resolve_output(old)[1] == "legacy"


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_coordinate_scale_preserves_output_grid_and_boundary_chunks(tmp_path, factor):
    p = product("normal", ["grad_mag", "nx", "ny"], level=1)
    root = tmp_path / "scaled.zarr"
    output = CompactOutputAdapter(root=root, products=(p,), n_levels=3,
                                  validity_channel="grad_mag")
    kwargs = dict(base_shape_zyx=(16, 16, 16), ome_chunk=4, source_to_base=factor)
    output.prepare(**kwargs)
    values = np.full((4, 4, 4), 128, np.uint8)
    output.write_products_chunk([(p, {c: values for c in p.channel_names})],
                                chunk_origin_zyx=(4, 4, 4))
    array = open_zarr(root / "sd1/1")
    assert array.shape == (3, 8, 8, 8)
    assert np.all(array[:, 4:, 4:, 4:] == 128)
    output.prepare(**kwargs)  # Resume uses the same dimensions.
    output.build_pyramids(workers=1)
    assert open_zarr(root / "sd1/2").shape == (3, 4, 4, 4)
    attrs = json.loads((root / "sd1/.zattrs").read_text())
    assert attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"] == [1, factor*2, factor*2, factor*2]
    assert LasagnaVolume.load(root).source_to_base == factor


def test_compact_options_and_resume_encoding(tmp_path):
    p = product("fiber", ["presence", "nx", "ny"])
    width = product("width", ["width"], dtype=np.float32)
    output = CompactOutputAdapter(root=tmp_path / "p.zarr", products=(p,width),
                                  n_levels=1, validity_channel="presence", blank_invalid=False)
    kwargs = dict(base_shape_zyx=(4,4,4), ome_chunk=4, ome_compressor=None,
                  extra_fields={"width_encoding": "float32-input-voxels"})
    output.prepare(**kwargs)
    data = np.full((4,4,4), 128, np.uint8)
    output.write_products_chunk([(p, dict(presence=np.zeros_like(data), nx=data, ny=data)),
                                 (width, dict(width=np.full(data.shape, 12.5, np.float32)))],
                                chunk_origin_zyx=(0,0,0))
    packed = open_zarr(tmp_path / "p.zarr/sd0/0")
    assert packed.dtype == np.float32
    assert np.array_equal(packed[:,0,0,0], [0,128,128,12.5])
    output.prepare(**kwargs)
    with pytest.raises(ValueError, match="width_encoding"):
        output.prepare(**{**kwargs, "extra_fields": {"width_encoding": "uint8-base-voxels"}})
    path = tmp_path / "p.zarr/sd0/0/.zarray"
    metadata = json.loads(path.read_text())
    metadata["order"] = "F"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="encoding"):
        output.prepare(**kwargs)


@pytest.mark.parametrize("n_levels", [1, 3])
def test_delta3d_output_matches_blosc_and_resumes(tmp_path, n_levels):
    p = product("fiber", ["presence", "nx", "ny", "width", "sheet_nx", "sheet_ny"])
    rng = np.random.default_rng(3)
    data = {name: rng.integers(0, 40, (64, 64, 40), dtype=np.uint8) for name in p.channel_names}
    for values in data.values():
        values[:32, :32, :32] = 0  # a stored all-zero chunk
    stores = {}
    for compressor in ("blosc-zstd", "vc-delta3d"):
        root = tmp_path / f"{compressor}.zarr"
        output = CompactOutputAdapter(root=root, products=(p,), n_levels=n_levels, validity_channel="chunks")
        output.prepare(base_shape_zyx=(64, 64, 40), ome_chunk=32, ome_compressor=compressor)
        for origin in np.ndindex(2, 2, 2):
            origin = tuple(32 * i for i in origin)
            box = tuple(slice(o, o + 32) for o in origin)
            output.write_products_chunk([(p, {n: a[box] for n, a in data.items()})], chunk_origin_zyx=origin)
            assert output.validate_chunk(origin)
        output.build_pyramids(workers=1)
        output.prepare(base_shape_zyx=(64, 64, 40), ome_chunk=32, ome_compressor=None)
        stores[compressor] = root / "sd0"
    for level in range(n_levels):
        blosc, delta3d = (open_zarr(stores[c] / str(level)) for c in ("blosc-zstd", "vc-delta3d"))
        assert delta3d.compressor == {"id": "vc-delta3d", "quant": 1, "channel_axis": "first"}
        np.testing.assert_array_equal(delta3d[:], blosc[:])
    with pytest.raises(ValueError, match="incompatible encoding"):
        output.prepare(base_shape_zyx=(64, 64, 40), ome_chunk=32)


@pytest.mark.parametrize("compressor", ["blosc-zstd", "none"])
def test_resume_adds_levels_with_stored_codec(tmp_path, compressor):
    p = product("fiber", ["presence"])
    kwargs = dict(root=tmp_path / "p.zarr", products=(p,), validity_channel="chunks")
    CompactOutputAdapter(**kwargs, n_levels=2).prepare(base_shape_zyx=(16,16,16), ome_chunk=4,
                                                       ome_compressor=compressor)
    output = CompactOutputAdapter(**kwargs, n_levels=3)
    output.prepare(base_shape_zyx=(16,16,16), ome_chunk=4, ome_compressor=None)
    output.prepare(base_shape_zyx=(16,16,16), ome_chunk=4, ome_compressor=compressor)
    assert open_zarr(tmp_path / "p.zarr/sd0/2").compressor == open_zarr(tmp_path / "p.zarr/sd0/0").compressor


def test_packed_provenance(tmp_path):
    from lasagna.inference_provenance import structural_inventory
    p = product("fiber", ["presence", "nx", "ny"])
    output = CompactOutputAdapter(root=tmp_path / "p.zarr", products=(p,), n_levels=1, validity_channel="presence")
    output.prepare(base_shape_zyx=(4,4,4), ome_chunk=4)
    inventory = structural_inventory(tmp_path / "p.zarr")
    assert inventory[0]["path"] == "p.zarr/.zattrs"
    assert inventory[1]["levels"][0]["shape_czyx"] == [3,4,4,4]


def test_width_export():
    from vesuvius.neural_tracing.fiber_trace_3d.inference_adapter import FiberTrace3DPredictAdapter
    adapter = object.__new__(FiberTrace3DPredictAdapter)
    adapter.emit_normals = False
    adapter.emit_width = True
    adapter.product_prefix = "fiber"
    adapter.width_uint8_base = True
    adapter.input_to_base = 2
    p = product("fiber_width", ["width"])
    raw = np.array([[[[0., 12.5, 200.]]]], np.float32)
    values = adapter.finalize_product_slab(p, raw)["width"]
    assert values.dtype == np.uint8
    assert values.tolist() == [[[0,25,255]]]


def test_compact_demand_complete_and_warm_resume(tmp_path):
    from lasagna.demand_predict3d import DemandStore, DemandGeometry
    geometry = DemandGeometry((4,4,4), 4, 0, 0, 1, 4)
    p = product("fiber", ["presence", "nx", "ny"])
    class Model:
        output_products = (p,)
        def finalize_product_slab(self, product, raw):
            return {c: np.rint(raw[i]*255).astype(np.uint8) for i,c in enumerate(product.channel_names)}
    # Store ownership validates these logical channel locators, even though
    # packed publication uses output.array_path rather than those old locators.
    from dataclasses import replace
    from lasagna.tiled_predict3d import OutputChannelSpec
    p = replace(p, channels=tuple(OutputChannelSpec(c, str(tmp_path / c)) for c in p.channel_names))
    Model.output_products = (p,)
    model = Model()
    output = CompactOutputAdapter(root=tmp_path / "prediction.zarr", products=(p,), n_levels=1,
                                  validity_channel="presence", blank_invalid=True)
    def prepare():
        output.prepare(base_shape_zyx=(4,4,4), ome_chunk=4)
    with DemandStore(tmp_path, {"format": 3}, geometry, model, output, prepare_output=prepare) as store:
        store.request((0,0,0))
        tile = store.next_tile()
        assert tile is not None
        arrays = {"weight": np.ones((4,4,4), np.float32), "fiber": np.ones((3,4,4,4), np.float32)}
        store.complete(tile, arrays)
        assert store._cached_chunk_complete((0,0,0))
        assert len(tuple(store._chunk_files((0,0,0)))) == 1
    with DemandStore(tmp_path, {"format": 3}, geometry, model, output, prepare_output=prepare) as store:
        store.request((0,0,0))
        assert store.stats["warm_chunks"] == 1


@pytest.mark.parametrize("with_distance,source_to_base,shape", [
    (False, 1., (8,8,8)), (True, 1., (8,8,8)), (False, 2., (8,8,8)), (True, 2., (8,8,8)),
    # Not divisible by the output scale: the stored levels round up.
    (False, 1., (13,11,9)), (True, 1., (13,11,9)),
])
def test_compact_lasagna_full_volume_matches_legacy(tmp_path, monkeypatch, with_distance, source_to_base, shape):
    import torch
    from lasagna import preprocess_cos_omezarr as module
    events = []
    class Model:
        def __call__(self, x):
            events.append("model")
            return torch.full((x.shape[0], 8, *x.shape[-3:]), .2, device=x.device)
    monkeypatch.setattr(module.LasagnaCosPredict3DAdapter, "load_model", lambda self, device: Model())
    def distance(**kwargs):
        events.append("distance")
        kwargs["output_level_arr"][:] = 91
    monkeypatch.setattr(module, "_compute_pred_dt_slab", distance)
    source = tmp_path / "input.zarr"
    ZarrWriter.create(source, shape=shape, chunks=(4,4,4), dtype="uint8")[:] = 50
    for fmt in ("legacy", "compact"):
        events.clear()
        dest = tmp_path / fmt / "output.lasagna.json"
        module.run_preprocess_3d(input_path=str(source), output_path=str(dest), output_format=fmt,
            unet3d_checkpoint="unused.pt", device="cpu", crop_xyzwhd=None, tile_size=8, overlap=0, border=0,
            cos_scaledown=1, scaledown=2, base_ref=str(source), base_scale=0, n_levels=3, ome_chunk=4,
            flush_workers=0, accumulator_workers=0, pred_dt_path=str(source) if with_distance else None,
            source_to_base=source_to_base)
        if with_distance:
            assert (events.index("distance") < events.index("model")) == (fmt == "compact")
    packed_root = tmp_path / "compact/output.zarr"
    manifest = LasagnaVolume.load(packed_root)
    assert manifest.validity_channel == "grad_mag"
    assert set(manifest.groups) == {"sd0", "sd1"}
    assert not (tmp_path / "compact/.output_pred_dt.staging.zarr").exists()
    assert not (tmp_path / "compact/output_pred_dt.ome.zarr").exists()
    for group in manifest.groups.values():
        for level in range(group.scaledown, 3):
            packed = open_zarr(packed_root / f"sd{group.scaledown}/{level}")
            for i, channel in enumerate(group.channels):
                legacy = open_zarr(tmp_path / f"legacy/output_{channel}.ome.zarr/{level}")
                assert np.array_equal(packed[i], legacy[:])
    # Every finest voxel is predicted, the last partial one included.
    normals = open_zarr(packed_root / "sd1/1")
    assert normals.shape == (3, *((n + 1) // 2 for n in shape))
    assert (normals[manifest.groups["sd1"].channels.index("grad_mag")] != 0).all()


def test_compact_publication_benchmark(tmp_path):
    import time
    from lasagna.tiled_predict3d import create_product_omezarr_groups, OmeZarrOutputAdapter, OutputChannelSpec
    p = OutputProductSpec(name="fiber", channels=tuple(OutputChannelSpec(c, str(tmp_path / c))
        for c in ("presence", "nx", "ny")), level=0, scaledown=1, inference_scaledown=1, chunk_size=64)
    create_product_omezarr_groups(products=(p,), base_shape_zyx=(64,64,64), n_levels=1, ome_chunk=64)
    legacy = OmeZarrOutputAdapter(products=(p,), n_levels=1)
    compact = CompactOutputAdapter(root=tmp_path / "compound.zarr", products=(p,), n_levels=1, validity_channel="presence")
    compact.prepare(base_shape_zyx=(64,64,64), ome_chunk=64)
    rng = np.random.default_rng(17)
    data = {c: rng.integers(0,256,(64,64,64),dtype=np.uint8) for c in p.channel_names}
    measured = {"legacy": [], "compact": []}
    for i in range(23):
        for name, output in (("legacy", legacy), ("compact", compact)):
            start = time.perf_counter()
            output.write_products_chunk([(p,data)], chunk_origin_zyx=(0,0,0))
            if i >= 3:
                measured[name].append((time.perf_counter()-start)*1000)
    print("publication benchmark: one CPU caller, 64^3, three random uint8 channels, blosc-zstd, 3 warmups + 20 measured writes")
    for name, times in measured.items():
        print(name, "mean/p50/p95 ms", np.mean(times), *np.percentile(times,[50,95]))
    assert np.array_equal(open_zarr(tmp_path / "compound.zarr/sd0/0")[:],np.stack(list(data.values())))


def test_compact_live_store_native_trace(tmp_path):
    native = pytest.importorskip("vc.fiber_trace")
    from lasagna.demand_predict3d import DemandGeometry
    from vesuvius.neural_tracing.fiber_trace_3d.live_evaluate import create_demand_store
    config = {"model_3d": {"input_channels": 1, "output_channels": 7, "direction_branch_count": 1,
                           "features_per_stage": [2,4], "strides": [[1,1,1],[2,2,2]], "normalization": "group"},
              "training": {"mixed_precision": "off"}}
    geometry = DemandGeometry((4,4,4),4,0,0,1,4)
    with create_demand_store(tmp_path, {"base_shape": [4,4,4]}, {"test": "compound"},
                             geometry, config, None, 0, {}) as store:
        store.request((0,0,0))
        tile = store.next_tile()
        p, = store.products
        raw = np.full((7,4,4,4), .5, np.float32)
        raw[6] = 1
        store.complete(tile, {"weight": np.ones((4,4,4), np.float32), p.name: raw})
        assert len(tuple(store._chunk_files((0,0,0)))) == 1
        field = native.open_prediction_field(str(tmp_path / "prediction.zarr"), scaledown_power=0)
        trace = native.TraceConfig(step_voxels=1., beam_width=1, beam_lookahead_steps=1, parallel_threads=1,
                                   smoothness_weight=0., smoothness_normal_weight=0., smoothness_tangent_weight=0.,
                                   cumulative_smoothness_tangent_weight=0.)
        result = native.trace_extrapolation(field, [1.,1.,1.], [1.,0.,0.], 1., trace)
        assert len(result.points) >= 1


def test_compact_tta_and_mixed_views(tmp_path):
    from vesuvius.neural_tracing.fiber_trace_3d.tta import selected_manifest
    from vesuvius.neural_tracing.fiber_trace_3d.mixed_inference import write_mixed_manifest
    native = pytest.importorskip("vc.fiber_trace")
    groups = []
    for variant in ("mean", "median"):
        groups.append(product(variant, [variant + "_" + c for c in ("presence", "nx", "ny")]))
    tta_root = tmp_path / "tta/prediction.zarr"
    tta = CompactOutputAdapter(root=tta_root, products=groups, n_levels=1, validity_channel="mean_presence")
    tta.prepare(base_shape_zyx=(4,4,4), ome_chunk=4)
    view = selected_manifest(tta_root, "mean")
    field = native.open_prediction_field(str(view), scaledown_power=0)
    assert field.option_count == 1
    roots = []
    for role, p in enumerate((product("fiber",["presence","nx","ny"]),
                              product("embedding",["presence","embedding_000","embedding_001"], dtype=np.float32))):
        root = tmp_path / str(role) / "prediction.zarr"
        out = CompactOutputAdapter(root=root, products=(p,), n_levels=1, validity_channel="presence")
        out.prepare(base_shape_zyx=(4,4,4), ome_chunk=4)
        (root.parent / "cache_identity.json").write_text(json.dumps({"identity": {"source": {"same": True}}}))
        roots.append(root)
    mixed = write_mixed_manifest(tmp_path / "mixed", *roots)
    field = native.open_prediction_field(str(mixed), scaledown_power=0)
    assert field.option_count == 1


def test_compact_float_native_trace(tmp_path):
    native = pytest.importorskip("vc.fiber_trace")
    p = product("fiber", ["presence", "nx", "ny"])
    width = product("width", ["width"], dtype=np.float32)
    root = tmp_path / "p.zarr"
    output = CompactOutputAdapter(root=root, products=(p,width), n_levels=1, validity_channel="presence")
    output.prepare(base_shape_zyx=(4,4,4), ome_chunk=4,
                   extra_fields={"width_encoding": "float32-input-voxels"})
    ones = np.ones((4,4,4), np.float32)
    output.write_products_chunk([(p, dict(presence=(255*ones).astype(np.uint8),
                                          nx=(255*ones).astype(np.uint8), ny=(128*ones).astype(np.uint8))),
                                 (width, dict(width=12.5*ones))], chunk_origin_zyx=(0,0,0))
    field = native.open_prediction_field(str(root), scaledown_power=0, enable_width=True)
    config = native.TraceConfig(step_voxels=1., beam_width=1, beam_lookahead_steps=1,
                                parallel_threads=1, width_relative_tolerance=.4,
                                smoothness_weight=0., smoothness_normal_weight=0., smoothness_tangent_weight=0.,
                                cumulative_smoothness_tangent_weight=0.)
    result = native.trace_extrapolation(field, [1.,1.,1.], [1.,0.,0.], 1., config)
    assert len(result.points) > 1
