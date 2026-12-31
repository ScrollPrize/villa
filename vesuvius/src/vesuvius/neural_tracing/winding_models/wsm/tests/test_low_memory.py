"""The low-memory forward pass agrees with `AtlasV9Model.forward` within the tolerances below."""
from __future__ import annotations

import copy
import gc
import json
import weakref
from functools import partial

import numpy as np
import pytest
import torch

from vc_reader.reader import ZarrWriter, create_group, open_zarr
from vesuvius.neural_tracing.winding_models.kernels.phasor import phasor_demod_pool_3d
from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d
from vesuvius.neural_tracing.winding_models.wsm import infer_volume, low_memory
from vesuvius.neural_tracing.winding_models.wsm.model import AtlasV9Model

KEYS = ("band", "Q", "phi_96", "base_192", "base_96", "phasor_delta_96", "snap_192", "phi_192")
TOLERANCE = {"cpu": 5e-5, "cuda": 1e-3}  # with the full-resolution map in `float32`
# Chosen, not derived; set from the first run. `float16` rounds a stored value by at most 2**-11 of its size, and the
# full-resolution map is rounded four times. How much of this reaches `band`, `Q`, and the phase depends on the weights
# of the later layers, so the storage format alone gives no limit.
FLOAT16_TOLERANCE = 5e-3
# In turns. The factor 4 is chosen, not derived; set from the first run. The rounding of the files is much smaller. A
# phase tile holds steps of span / 32760, where span is the largest distance from the mean of the tile. Two files add at
# most half a step each, so 3.1e-5 turns for a span of one turn. The merged phase is `float32`.
PHASE_TOLERANCE = 4 * FLOAT16_TOLERANCE


def _device(name: str) -> str:
    if name == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    return name


def _model(device: str = "cpu", **kwargs) -> AtlasV9Model:
    torch.manual_seed(0)
    model = AtlasV9Model(init_backbone="none", **kwargs).eval()
    # Some layers start at zero or close to it. Give them weights, so that every branch reaches the output.
    last = [model.heads["delta_phi_48"], model.heads["delta_phi_96"]]
    if model.pooled_phasor_grid:
        last.append(model.heads["phasor"].out_proj)
    if "snap" in model.heads:
        last.append(model.heads["snap"].out_proj)
    for conv in last:
        torch.nn.init.normal_(conv.weight, std=0.01)
    for name, p in model.backbone.named_parameters():
        if "gamma" in name:
            p.data.fill_(0.3)
    return model.to(device)


def _ct(*shape: int, device: str = "cpu", batch: int = 1) -> torch.Tensor:
    ct = torch.randint(0, 256, (batch, 1, *shape), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    ct[:, :, :5] = 0
    return ct.to(device)


def _make_synthetic_zarr_volume(root, shape):
    """Made-up noise in a cylinder, and zeros outside it."""
    d, h, w = shape
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    inside = np.hypot(yy - h * 0.5, xx - w * 0.5) <= min(h, w) * 0.45
    ct = np.random.default_rng(12345).integers(30, 230, size=shape, dtype=np.uint8) * inside[None]
    path = root / "synth.zarr"
    create_group(path, attrs={"multiscales": [{"datasets": [{"path": "0"}]}]}, version=2, overwrite=True)
    writer = ZarrWriter.create(
        path / "0", shape=shape, chunks=(32, 32, 32), dtype="uint8", version=2, overwrite=True
    )
    writer[:] = ct.astype(np.uint8)
    return path


def _low(model, fp32: bool = True):
    low = copy.deepcopy(model)
    low_memory.enable_low_memory(low, fp32=fp32, self_check=False)
    return low


def _compare(model, ct, atol: float, fp32: bool = True, **kwargs) -> None:
    low = _low(model, fp32)
    with torch.no_grad():
        want, got = model(ct, **kwargs), low(ct, **kwargs)
    for key in KEYS:
        assert (key in want) == (key in got)
        if key in want:
            error = (got[key].float() - want[key].float()).abs().max()
            assert error <= atol, f"{key}: the largest difference is {error:.1e}, above {atol:.1e}"


@pytest.fixture
def small(monkeypatch):
    """Limits that split every step at 32^3. To use `slab`, a test sets `planes` to None."""
    monkeypatch.setattr(low_memory.LIMITS, "slab", low_memory.LIMITS.slab)  # undoes a change by a test
    for name, value in low_memory.CHECK_LIMITS.items():
        monkeypatch.setattr(low_memory.LIMITS, name, value)
    return low_memory.LIMITS


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_matches_forward(device, small):
    device = _device(device)
    _compare(_model(device, pooled_phasor_grid=16), _ct(32, 32, 32, device=device), TOLERANCE[device])


def test_float16_storage(small):
    _compare(_model(pooled_phasor_grid=16), _ct(32, 32, 32), FLOAT16_TOLERANCE, fp32=False)


@pytest.mark.parametrize("extra_dilations", [(), (8,)])
@pytest.mark.parametrize("fp32", [True, False])
def test_snap_head(fp32, extra_dilations, small):
    """The snap head has dilated convolutions, so a slab reads more planes: 7, or 15 with the fourth convolution."""
    model = _model(pooled_phasor_grid=16, phase_snap_width=4, phase_snap_extra_dilations=extra_dilations)
    assert low_memory._halo(model.heads["snap"]) == (15 if extra_dilations else 7)
    _compare(model, _ct(48, 48, 48), TOLERANCE["cpu"] if fp32 else FLOAT16_TOLERANCE, fp32=fp32)


def test_snap_head_reads_slabs(small):
    small.planes = 3
    low = _low(_model(pooled_phasor_grid=16, phase_snap_width=4))
    shapes = []
    low.heads["snap"].inp.register_forward_pre_hook(_note_shape(shapes))
    with torch.no_grad():
        low(_ct(48, 48, 48))
    assert len(shapes) == 16 and max(s[2] for s in shapes) == 3 + 2 * 7


@pytest.mark.parametrize(
    "kwargs, name", [({"decoder_ctx_48": True}, "decoder_ctx_48"), ({"decoder_ctx_96": True}, "decoder_ctx_96"),
                     ({"widths": (256, 128, 128, 64)}, "wider 96")]
)
def test_refuses_a_model_that_it_does_not_repeat(kwargs, name):
    with pytest.raises(ValueError, match=name):
        low_memory.enable_low_memory(AtlasV9Model(init_backbone="none", **kwargs))


def test_deep_volume(small):
    """More than 128 planes, in slabs that don't divide the depth."""
    small.planes, small.slab = None, 5 * 64 * 16 * 16
    _compare(_model(), _ct(168, 16, 16), TOLERANCE["cpu"])


def test_batch_of_two_cubes(small):
    """`GroupNorm` takes its statistics for each cube on its own."""
    small.planes, small.slab = None, 3 * 64 * 16 * 16
    ct = _ct(16, 16, 16, batch=2)
    ct[1] //= 4
    ct[1, :, :, 8:] = 0
    _compare(_model(pooled_phasor_grid=8), ct, TOLERANCE["cpu"])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_channels_last(device, small):
    device = _device(device)
    model = _model(device, pooled_phasor_grid=16)
    model.enable_channels_last_3d()
    _compare(model, _ct(32, 32, 32, device=device), 1e-3)  # other kernels, so other rounding, also on the processor


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bfloat16_autocast(device, small):
    """`bfloat16` rounding is larger than a useful fixed tolerance, so compare both paths with the `float32` result."""
    device = _device(device)
    small.conv_bytes = low_memory.Limits.conv_bytes
    model, ct = _model(device), _ct(32, 32, 32, device=device)
    if device == "cuda":
        model.enable_channels_last_3d()
    low = _low(model, fp32=False)
    with torch.no_grad():
        exact = model(ct)
        with torch.autocast(device, dtype=torch.bfloat16):
            try:
                usual = model(ct)
            except (RuntimeError, NotImplementedError) as e:
                pytest.skip(f"the usual forward pass doesn't run with bfloat16 here: {e}")
            got = low(ct)
    for key in ("band", "Q", "phi_96"):
        assert got[key].isfinite().all()
        error, limit = ((x[key].float() - exact[key].float()).abs().max() for x in (got, usual))
        assert 0 < error <= low_memory.BFLOAT16_FACTOR * limit, f"{key}: {error:.1e}, usual forward pass {limit:.1e}"


@pytest.mark.parametrize("conv_bytes", [2048, 1 << 20])  # two channels and one plane for each step, or all at once
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dilation", [1, 2, 4])
def test_conv3d_in_parts(dilation, stride, bias, conv_bytes, monkeypatch):
    monkeypatch.setattr(low_memory.LIMITS, "conv_bytes", conv_bytes)
    torch.manual_seed(0)
    conv = torch.nn.Conv3d(8, 6, 3, stride=stride, padding=dilation, dilation=dilation, bias=bias)
    x = torch.randn(2, 8, 9, 12, 10)
    with torch.no_grad():
        torch.testing.assert_close(low_memory._conv3d(conv, x), conv(x), rtol=0, atol=1e-5)


def test_slabs_cover_each_plane_once():
    for depth in range(1, 200):
        for step in (0, 1, 3, 7, 12, 128, 200):
            assert [z for a, b in low_memory._slabs(depth, step) for z in range(a, b)] == list(range(depth))


def _note_shape(shapes: list):
    """A hook that notes the shape of a map. The low-memory heads also pass an object that isn't a map."""

    def hook(_, args):
        if isinstance(args[0], torch.Tensor):
            shapes.append(args[0].shape)

    return hook


def test_no_layer_reads_a_whole_map(small):
    """At full resolution, each convolution reads less than a quarter of the depth. The slabs have as many planes as in
    a tile of 192^3. The deepest read is 28 planes, so a cube of 32^3 is too small for this test. Some layers read a
    whole map of half resolution or less, and this test leaves them out.

    The 28 planes: a slab of the second stage of the embedding has 3 planes. The stage has 4 convolutions of 3^3, so it
    reads 3 + 2 * 4 = 11 planes of half resolution, which are 22 planes of full resolution. The stem and the first stage
    have 3 convolutions before that, so the first one reads 22 + 2 * 3 = 28. A halo that is 3 too large gives 34, which
    is above the limit of 128 / 4 = 32."""
    assert low_memory.Limits.slab < 4 * 64 * 192**2  # at most 3 planes in a slab of the largest map
    small.planes, small.slab = None, 3 * 64 * 16 * 16
    model, depth = _model(), 128
    largest = []
    for m in (model, _low(model)):
        shapes = []
        for conv in m.modules():
            if isinstance(conv, torch.nn.Conv3d):
                conv.register_forward_pre_hook(_note_shape(shapes))
        with torch.no_grad():
            m(_ct(depth, 16, 16))
        largest.append(max(s[2] for s in shapes if s[-1] == 16))
    assert largest[0] == depth
    assert largest[1] < depth / 4, f"a convolution reads {largest[1]} of {depth} planes"


def test_phase_only_and_input_checks(small):
    model = _model(pooled_phasor_grid=16)
    _compare(model, _ct(32, 32, 32), TOLERANCE["cpu"], phase_only=True)
    low_memory.enable_low_memory(model, self_check=False)
    with torch.no_grad(), pytest.raises(ValueError, match="cubic"):
        model(_ct(32, 32, 48))
    with pytest.raises(RuntimeError, match="no_grad"):
        model(_ct(32, 32, 32))


def test_float16_overflow_stops_the_run():
    x = torch.full((1, 4, 4, 2, 2), 1e5)
    norm = partial(low_memory._group_norm, torch.nn.GroupNorm(2, 4), depth=4, step=2)
    norm(low_memory._planes(x), store=torch.float32)
    with pytest.raises(RuntimeError, match="65504.*NaN or infinity"):
        norm(low_memory._planes(x.half()), store=torch.float16)


def test_float16_overflow_in_the_last_write_stops_the_run(small):
    """Only the sum at the end of the last decoder block is too large for `float16`."""
    model, ct = _model(), _ct(32, 32, 32)
    model.decoder.block_192.skip.weight.data *= 1e8
    with torch.no_grad():
        _low(model)(ct)
        with pytest.raises(RuntimeError, match="65504"):
            _low(model, fp32=False)(ct)


def test_only_this_model_changes_and_only_once():
    model, other = _model(pooled_phasor_grid=16), _model(pooled_phasor_grid=16)
    assert low_memory.enable_low_memory(model, self_check=False) == "float16"
    before = {name: m.__dict__.get("forward") for name, m in model.named_modules()}
    assert low_memory.enable_low_memory(model) == "float16"
    with pytest.raises(ValueError, match="already stores its map in float16"):
        low_memory.enable_low_memory(model, fp32=True)
    assert before == {name: m.__dict__.get("forward") for name, m in model.named_modules()}
    assert not any("forward" in m.__dict__ for m in other.modules())
    assert other._atlas_upsample is trilinear_upsample_3d and other.heads["phasor"].demod_pool is phasor_demod_pool_3d


@pytest.mark.parametrize("grid, side", [(0, 32), (12, 48), (16, 32), (24, 48)])
def test_self_check_accepts_each_grid(grid, side, capsys):
    limits = dict(vars(low_memory.LIMITS))
    low_memory.enable_low_memory(_model(pooled_phasor_grid=grid))
    assert f"self-check on {side}^3 with float16 storage and float32 arithmetic" in capsys.readouterr().out
    assert vars(low_memory.LIMITS) == limits


def test_self_check_splits_every_step(monkeypatch):
    """At 32^3, the maps have 4, 8, 16, and 32 planes. Each step that takes its planes from `_step` has two slabs or
    more."""

    class Planes(int):
        """A result of `_step`. The class tells `slabs` who made the number."""

    counts = []

    def slabs(depth, step, real=low_memory._slabs):
        result = real(depth, step)
        if isinstance(step, Planes):
            counts.append((depth, len(result)))
        return result

    monkeypatch.setattr(low_memory, "_slabs", slabs)
    monkeypatch.setattr(low_memory, "_step", lambda *args, real=low_memory._step: Planes(real(*args)))
    low_memory.enable_low_memory(_model(pooled_phasor_grid=16))
    assert {depth for depth, _ in counts} == {4, 8, 16, 32}
    assert all(n >= 2 for _, n in counts), sorted(set(counts))


def test_self_check_with_bfloat16_autocast(monkeypatch, capsys):
    """The tiles on CUDA run with this autocast. The check runs the usual path in `float32` and with autocast, and then
    the slabs with autocast."""
    monkeypatch.setitem(low_memory.CHECK_LIMITS, "conv_bytes", low_memory.Limits.conv_bytes)
    model, seen = _model(), []
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        try:
            model(_ct(32, 32, 32))
        except (RuntimeError, NotImplementedError) as e:
            pytest.skip(f"the usual forward pass doesn't run with bfloat16 here: {e}")
    model.register_forward_pre_hook(lambda *args: seen.append(torch.is_autocast_enabled("cpu")))
    low_memory.enable_low_memory(model, autocast=torch.bfloat16)
    assert seen == [False, True, True]
    assert "self-check on 32^3 with float16 storage and bfloat16 autocast" in capsys.readouterr().out


def test_self_check_stops_a_wrong_result(monkeypatch):
    low_memory.enable_low_memory(_model(pooled_phasor_grid=16))
    monkeypatch.setattr(low_memory, "_halo", lambda *modules: 0)
    with pytest.raises(RuntimeError, match="no longer matches.*leave out --low-memory"):
        low_memory.enable_low_memory(_model(pooled_phasor_grid=16))


def test_command_refuses_before_the_output_changes(tmp_path, monkeypatch):
    zpath = _make_synthetic_zarr_volume(tmp_path, (32, 32, 32))
    old, full = tmp_path / "out" / "fields.zarr", tmp_path / "full.pt"
    old.mkdir(parents=True)
    (old / "old").touch()
    run = partial(
        infer_volume.run_volume_inference,
        volume=str(zpath), out_dir=tmp_path / "out", volume_scale=0, side=32, overlap=8, chunk_size=32, gpus=[None],
        emit_tifxyz=False, low_memory=True, overwrite=True,
    )
    with pytest.raises(ValueError, match="model_override"):
        run(model_override=torch.nn.Identity())
    torch.save({"cfg": {"pooled_phasor_grid": 16}, "model": _model(pooled_phasor_grid=16).state_dict()}, full)
    with pytest.raises(ValueError, match="multiple of 16"):
        run(ckpt=full, side=40)
    monkeypatch.setattr(low_memory, "_halo", lambda *modules: 0)
    with pytest.raises(RuntimeError, match="self-check"):
        run(ckpt=full)
    # A wrong volume path stops the run before the model loads.
    loads = []
    monkeypatch.setattr(infer_volume, "load_atlas_checkpoint", lambda *args, **kwargs: loads.append(args))
    with pytest.raises(Exception):
        run(ckpt=full, volume=str(tmp_path / "missing.zarr"))
    assert not loads and [p.name for p in old.iterdir()] == ["old"]


def test_command_frees_the_model_before_stage_2(tmp_path, monkeypatch):
    """The patched model refers to itself. Python's automatic collector is off here, so that it can't hide a leak."""
    zpath = _make_synthetic_zarr_volume(tmp_path, (32, 32, 32))
    ckpt, models, alive = tmp_path / "model.pt", [], []
    torch.save({"cfg": {"ct_norm": "zscore_nonzero"}, "model": _model().state_dict()}, ckpt)

    def enable(model, real=low_memory.enable_low_memory, **kwargs):
        models.append(weakref.ref(model))
        return real(model, **kwargs)

    def stage2(*args, real=infer_volume.run_stage2_phase_sync, **kwargs):
        alive.append(models[0]() is not None)
        return real(*args, **kwargs)

    monkeypatch.setattr(low_memory, "enable_low_memory", enable)
    monkeypatch.setattr(infer_volume, "run_stage2_phase_sync", stage2)
    gc.disable()
    try:
        infer_volume.run_volume_inference(
            volume=str(zpath), out_dir=tmp_path / "out", ckpt=ckpt, volume_scale=0, side=32, overlap=8, chunk_size=32,
            gpus=[None], emit_tifxyz=False, low_memory=True,
        )
    finally:
        gc.enable()
    assert alive == [False]


def test_tile_without_a_phasor_head_uses_the_slabs(small):
    """`predict_tile_batch` enlarges `phi_96` itself if the model has no phasor head."""
    model, ct = _model(), _ct(32, 32, 32)[0].numpy()
    low, sizes = _low(model), []
    low._atlas_upsample = lambda x, size, real=low._atlas_upsample: (sizes.append(size), real(x, size))[1]
    want, got = (infer_volume.predict_tile_batch(m, ct, torch.device("cpu")) for m in (model, low))
    assert (32, 32, 32) in sizes
    assert np.abs(got["band_u8"].astype(np.int16) - want["band_u8"].astype(np.int16)).max() <= 1


@pytest.mark.parametrize("tta", ["z_plus_side_2", "axis_up_3", "axis_up_3_median"])
@pytest.mark.parametrize("snap", [0, 4])
def test_tile_with_several_views(tta, snap, small):
    """The views run one after another, and the fused fields agree. Only the outputs of one view are in memory."""
    model, ct = _model(pooled_phasor_grid=16, phase_snap_width=snap), _ct(32, 32, 32)[0].numpy()
    low, alive = _low(model, fp32=False), []

    def forward(x, real=low.forward):
        gc.collect()
        assert not any(ref() is not None for ref in alive), "the outputs of an earlier view are still in memory"
        out = real(x)
        alive.extend(weakref.ref(out[k]) for k in ("base_192", "delta_phi_192"))
        return out

    low.forward = forward
    want, got = (infer_volume.predict_tile_batch(m, ct, torch.device("cpu"), tta=tta) for m in (model, low))
    assert len(alive) == 2 * (2 if tta == "z_plus_side_2" else 3)
    assert np.abs(got["band_u8"].astype(np.int16) - want["band_u8"].astype(np.int16)).max() <= 2
    assert np.abs(got["Q"] - want["Q"]).max() <= FLOAT16_TOLERANCE
    assert _turns(got["phi_96"], want["phi_96"]) <= PHASE_TOLERANCE


def test_command_uses_the_option(tmp_path, monkeypatch, capsys):
    """Run the whole pipeline on one tile, without and with the option. Without the call of `enable_low_memory`, no
    self-check is printed."""
    zpath = _make_synthetic_zarr_volume(tmp_path, (32, 32, 32))
    ckpt = tmp_path / "model.pt"
    cfg = {"pooled_phasor_grid": 16, "ct_norm": "zscore_nonzero"}
    torch.save({"cfg": cfg, "model": _model(pooled_phasor_grid=16).state_dict()}, ckpt)
    enabled, worker_calls = [], []

    def enable(model, real=low_memory.enable_low_memory, **kwargs):
        enabled.append(kwargs)
        return real(model, **kwargs)

    def worker(*args, real=infer_volume._stage1_worker, **kwargs):
        worker_calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(low_memory, "enable_low_memory", enable)
    monkeypatch.setattr(infer_volume, "_stage1_worker", worker)
    fields = []
    for low in (False, True):
        out = tmp_path / f"out_{low}"
        summary = infer_volume.run_volume_inference(
            volume=str(zpath), out_dir=out, ckpt=ckpt, volume_scale=0, side=32, overlap=8, chunk_size=32,
            gpus=[None], batch_size=1, emit_tifxyz=False, overwrite=True, low_memory=low, tta="none",
        )
        assert ("self-check on 32^3" in capsys.readouterr().out) == low
        assert summary["stage1"][0]["inferred"] == 1
        stored = {k: np.asarray(open_zarr(str(out / f"fields.zarr/{k}"))[:]) for k in ("band", "Q", "phase")}
        fields.append({k: v.astype(np.float32) for k, v in stored.items()})
    want, got = fields
    assert want["band"].any() and want["Q"].any() and want["phase"].any()
    # In stored units. Each limit is `FLOAT16_TOLERANCE` in these units, plus the rounding of the stored value.
    assert np.abs(got["band"] - want["band"]).max() <= 2
    assert np.abs(got["Q"] - want["Q"]).max() <= 1
    inside = want["phase"] != 0
    turns = (got["phase"] - want["phase"])[inside]
    assert np.abs(turns - np.round(np.median(turns))).max() <= PHASE_TOLERANCE

    # With several GPUs, each worker loads the model itself. Run one without tiles.
    assert enabled == [{"fp32": False, "autocast": None}]
    _, gpu_id, _, band_chunks, q_chunks, worker_cfg = worker_calls[-1]
    infer_volume._stage1_worker(1, gpu_id, [], band_chunks, q_chunks, {**worker_cfg, "fp32": True})
    assert enabled[1:] == [{"fp32": True, "self_check": False}]


def test_command_line_passes_the_option(monkeypatch):
    seen = {}
    monkeypatch.setattr(infer_volume, "run_volume_inference", lambda **kwargs: seen.update(kwargs))
    infer_volume.main(["--volume", "v.zarr", "--ckpt", "m.pt", "--out", "o", "--gpus", "cpu", "--low-memory", "--fp32"])
    assert seen["low_memory"] is True and seen["fp32"] is True


def _command(tmp_path, **kwargs):
    """The command on tiles of 32^3, as a function that takes the other arguments."""
    usual = dict(
        out_dir=tmp_path / "out", volume_scale=0, side=32, overlap=8, chunk_size=32, gpus=[None], batch_size=1,
        emit_tifxyz=False, keep_scratch=True, tta="none",
    )
    return partial(infer_volume.run_volume_inference, **{**usual, **kwargs})


def _no_tiles(*args, **kwargs):
    """Test double for `_stage1_worker`: it runs no tile."""
    return {"inferred": 0, "empty_skipped": 0, "surfaces": 0}


def _without_a_model(monkeypatch, grid: int = 0) -> None:
    """Test doubles for the model, `enable_low_memory`, and the worker. The rest of the command is real, so these tests
    cover only what the command does around the model."""
    model = torch.nn.Identity()
    model.pooled_phasor_grid = grid
    monkeypatch.setattr(infer_volume, "load_atlas_checkpoint", lambda *args, **kwargs: (model, {}))
    monkeypatch.setattr(low_memory, "enable_low_memory", lambda model, **kwargs: None)
    monkeypatch.setattr(infer_volume, "_stage1_worker", _no_tiles)


def test_command_refuses_old_offsets_for_new_tiles(tmp_path, monkeypatch):
    """The signs and offsets of an earlier run fit only the tiles of that run."""
    _without_a_model(monkeypatch)
    zpath = _make_synthetic_zarr_volume(tmp_path, (32, 32, 32))
    run = _command(tmp_path, volume=str(zpath), ckpt="model.pt", low_memory=True)
    with pytest.raises(ValueError, match="add --resume-from-stage2"):
        run(reuse_stage2_sync=True)
    assert not (tmp_path / "out").exists()
    run()
    run(reuse_stage2_sync=True, resume_from_stage2=True)


def test_command_names_the_processor_without_cuda(tmp_path, monkeypatch):
    _without_a_model(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    zpath = _make_synthetic_zarr_volume(tmp_path, (32, 32, 32))
    run = _command(tmp_path, volume=str(zpath), ckpt="model.pt", low_memory=True)
    with pytest.raises(ValueError, match="--gpus cpu"):
        run(gpus=[0])
    assert not (tmp_path / "out").exists()
    run(gpus=None)


@pytest.mark.parametrize(
    "gpus, fp32, autocast", [([0], False, torch.bfloat16), ([0], True, None), ([None], False, None)]
)
def test_command_passes_the_precision_of_the_tiles(gpus, fp32, autocast, tmp_path, monkeypatch):
    """The self-check gets the autocast that `predict_tile_batch` uses. The model and the worker are test doubles, so
    nothing runs on CUDA."""
    _without_a_model(monkeypatch)
    seen = []
    monkeypatch.setattr(low_memory, "enable_low_memory", lambda model, **kwargs: seen.append(kwargs))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    zpath = _make_synthetic_zarr_volume(tmp_path, (32, 32, 32))
    _command(tmp_path, volume=str(zpath), ckpt="model.pt", low_memory=True, gpus=gpus, fp32=fp32)()
    assert seen == [{"fp32": fp32, "autocast": autocast}]


@pytest.mark.parametrize("grid, side, multiple", [(0, 36, 8), (12, 36, 24), (12, 40, 24), (16, 40, 16)])
def test_command_refuses_a_side_that_does_not_fit(grid, side, multiple, tmp_path, monkeypatch):
    """The side must be a multiple of 8 and of the grid. In each case, `side` meets at most one of the two."""
    _without_a_model(monkeypatch, grid)
    zpath = _make_synthetic_zarr_volume(tmp_path, (32, 32, 32))
    old = tmp_path / "out" / "fields.zarr" / "old"
    old.parent.mkdir(parents=True)
    old.touch()
    run = _command(tmp_path, volume=str(zpath), ckpt="model.pt", overwrite=True, low_memory=True)
    with pytest.raises(ValueError, match=f"multiple of {multiple} "):
        run(side=side)
    assert old.exists()
    assert run(side=48)["tile_side"] == 48  # a multiple of 8, 12, and 16


def test_command_frees_the_checked_model_before_the_workers_load(tmp_path, monkeypatch):
    """With several GPUs, the parent process only checks the model. Two entries for the processor take the same branch,
    and one tile needs one worker, so no process starts. The worker is a test double. Python's automatic collector is
    off, so that it can't hide a leak."""
    zpath = _make_synthetic_zarr_volume(tmp_path, (32, 32, 32))
    ckpt, models, calls = tmp_path / "model.pt", [], []
    torch.save({"cfg": {"ct_norm": "zscore_nonzero"}, "model": _model().state_dict()}, ckpt)

    def enable(model, real=low_memory.enable_low_memory, **kwargs):
        models.append(weakref.ref(model))
        return real(model, self_check=False, **kwargs)

    def worker(*args, model_override=None, **kwargs):
        calls.append((models[0]() is None, model_override is None))
        return _no_tiles()

    monkeypatch.setattr(low_memory, "enable_low_memory", enable)
    monkeypatch.setattr(infer_volume, "_stage1_worker", worker)
    gc.disable()
    try:
        _command(tmp_path, volume=str(zpath), ckpt=ckpt, gpus=[None, None], low_memory=True)()
    finally:
        gc.enable()
    assert calls == [(True, True)]


# How many chunks of `band`, `Q`, and phase pass through a spill, for a volume of 56^3 or 55^3 with chunks of 16^3 and
# `max_ram_chunks=1`. The tiles start at 0 and 24 on each axis.
# `band`: 56 / 16 gives 4 chunks for each axis (55 too). The tile at 0 has voxels 0 to 31, so chunks 0 and 1. The tile
# at 24 has voxels 24 to 55, so chunks 1, 2, and 3. Only chunk 1 has both. So 3^3 = 27 of the 4^3 = 64 chunks have one
# tile, and 64 - 27 = 37 have more.
# `Q` and phase, at half resolution: 28 / 16 gives 2 chunks for each axis. The tile at 0 has voxels 0 to 15, so chunk 0.
# The tile at 12 has voxels 12 to 27, so chunks 0 and 1. Chunk 1 has one tile, and chunk 0 has both. So 1^3 = 1 of the
# 2^3 = 8 chunks has one tile, and 8 - 1 = 7 have more.
# A chunk with one tile is finished in one step and is written directly. A chunk that waits for another tile leaves the
# memory as soon as the next chunk needs the only place, so it passes through a spill.
SPILLED = (37, 7, 7)


def _volume_without_background(root, shape):
    """Made-up noise without zeros, so that the tiles must fill each voxel of the output, up to the edges. The noise
    gets brighter along each axis. Each tile normalizes its own values, so two tiles see the voxels that they share
    differently. The ranges (0 to 40 for each axis, and noise of 30 to 109) are chosen, not derived. The sum is at most
    229, so it fits in `uint8`."""
    ramp = sum(np.meshgrid(*(np.linspace(0, 40, n) for n in shape), indexing="ij"))
    ct = (ramp + np.random.default_rng(2).integers(30, 110, size=shape)).astype(np.uint8)
    path = root / "full.zarr"
    create_group(path, attrs={"multiscales": [{"datasets": [{"path": "0"}]}]}, version=2, overwrite=True)
    chunks = tuple(min(32, n) for n in shape)
    writer = ZarrWriter.create(path / "0", shape=shape, chunks=chunks, dtype="uint8", version=2, overwrite=True)
    writer[:] = ct
    return path


def _fields(out) -> dict[str, np.ndarray]:
    stored = {k: np.asarray(open_zarr(str(out / f"fields.zarr/{k}"))[:]) for k in ("band", "Q", "phase")}
    return {k: v.astype(np.float32) for k, v in stored.items()}


def _turns(got: np.ndarray, want: np.ndarray) -> float:
    """The largest phase difference, without a shift of the whole array by whole turns."""
    turns = got - want
    return float(np.abs(turns - np.round(np.median(turns))).max())


def _check_tiles(tmp_path, monkeypatch, shape, n_tiles: int, chunk_size: int, spilled: tuple[int, int, int]):
    """Run the command without and with the option on the small model with random weights. Compare each tile, and then
    the merged fields. `spilled` is how many chunks of `band`, `Q`, and phase must pass through a spill. Return the
    phase tiles and the full-resolution bands of the tiles, each for the run without and with the option."""
    ckpt = tmp_path / "model.pt"
    cfg = {"pooled_phasor_grid": 16, "ct_norm": "zscore_nonzero"}
    torch.save({"cfg": cfg, "model": _model(pooled_phasor_grid=16).state_dict()}, ckpt)
    run = _command(
        tmp_path, volume=str(_volume_without_background(tmp_path, shape)), ckpt=ckpt, chunk_size=chunk_size,
        max_ram_chunks=1,  # a chunk that waits for another tile passes through `bq_spill` or `ph_spill`
        umbilicus_yx=(-100.0, -100.0),  # outside the volume, so that no branch cut crosses a tile
    )
    bands = []

    def predict(*args, real=infer_volume.predict_tile_batch, **kwargs):
        result = real(*args, **kwargs)
        bands[-1].append(result["band_u8"][0].astype(np.int16))  # each batch has one tile, in the order of the index
        return result

    monkeypatch.setattr(infer_volume, "predict_tile_batch", predict)
    outs = usual, low = tmp_path / "usual", tmp_path / "low"
    for out in outs:
        bands.append([])
        summary = run(out_dir=out, low_memory=out == low)
        assert summary["stage1"][0]["inferred"] == n_tiles
        merged = summary["band_merged_chunks"], summary["q_merged_chunks"], summary["stage3_phase"]["merged_chunks"]
        assert merged == spilled

    # Each limit is the one of `test_command_uses_the_option`. A merged value is a weighted mean of tile values, so it
    # doesn't differ more than the tiles do.
    load = infer_volume._load_phase_tile
    tiles = [[load(p) for p in sorted((out / "scratch" / "phase_tiles").glob("t*.bin"))] for out in outs]
    assert len(tiles[0]) == len(tiles[1]) == n_tiles
    turns = []  # the whole turns by which the low-memory run moved each tile, before stage 2
    for i, ((want_phi, _, want_fg), (got_phi, _, got_fg)) in enumerate(zip(*tiles)):
        assert np.array_equal(got_fg, want_fg), f"tile {i}: the foreground differs"
        error = _turns(got_phi[want_fg], want_phi[want_fg])
        assert error <= PHASE_TOLERANCE, f"tile {i}: the phase differs by {error:.1e} turns"
        turns.append(float(np.round(np.median(got_phi[want_fg] - want_phi[want_fg]))))
    want, got = (_fields(out) for out in outs)
    assert want["band"].any() and want["Q"].any()
    assert np.abs(got["band"] - want["band"]).max() <= 2
    assert np.abs(got["Q"] - want["Q"]).max() <= 1
    assert want["phase"].all() and got["phase"].all()  # no voxel is left out

    # Stage 2 between tiles, each run with its own signs and shifts. Stage 3 writes sign * phase + shift for each tile.
    # `flipped` lists the tiles with another sign. `moved` lists the tiles that the low-memory run moved by whole turns,
    # either before stage 2, or in the result and not together with the other tiles.
    syncs = [json.loads((out / "phase_sync.json").read_text()) for out in outs]
    signs = [[sync["signs"][str(i)] for i in range(n_tiles)] for sync in syncs]
    shifts = [[sync["offsets"][str(i)] + sync["c_global"] for i in range(n_tiles)] for sync in syncs]
    flipped = [i for i in range(n_tiles) if signs[0][i] != signs[1][i]]
    placed = [[signs[r][i] * tiles[r][i][0] + shifts[r][i] for i in range(n_tiles)] for r in (0, 1)]
    moves = [float(np.median(b - a)) for a, b in zip(*placed)]
    together = np.round(np.median(moves))
    moved = [i for i in range(n_tiles) if i not in flipped and (turns[i] or np.round(moves[i] - together))]
    error = got["phase"] - want["phase"]
    error = np.abs(error - np.round(np.median(error)))
    print(
        f"{n_tiles} tiles, phase after stage 2: the largest difference is {error.max():.1e} turns, the 99.9th "
        f"percentile is {np.quantile(error, 0.999):.1e} turns, voxels compared: {error.size}, tiles with another sign: "
        f"{flipped or 'none'}, tiles moved by whole turns: {moved or 'none'}"
    )

    # Stage 3 alone: merge the tiles of the low-memory run again, with the signs and shifts of the other run. This
    # undoes a different sign. If a tile moved by whole turns before stage 2, its shift takes them back.
    offsets = {str(i): syncs[0]["offsets"][str(i)] - signs[0][i] * turns[i] for i in range(n_tiles)}
    (low / "phase_sync.json").write_text(json.dumps({**syncs[0], "offsets": offsets}))
    run(out_dir=low, resume_from_stage2=True, reuse_stage2_sync=True)
    assert _turns(_fields(low)["phase"], want["phase"]) <= PHASE_TOLERANCE

    # The sign and the whole turns of a tile are free. The two runs can differ in them only if both choices are almost
    # equally good. `phase_sync.json` holds the signs, the offsets, and counts of edges. It doesn't hold how close a
    # choice was, so this test can't accept a difference, and a person must look at it.
    checked = f"each tile, the bands, Q, and stage 3 agree after undoing it. z2_stats: {[s['z2_stats'] for s in syncs]}"
    assert not flipped, f"ambiguous: sign differs, no margin recorded. Tiles {flipped} of {n_tiles}; {checked}"
    assert not moved, (
        f"ambiguous: whole turns differ, no margin recorded. Tiles {moved} of {n_tiles}, turns before stage 2 {turns}, "
        f"moves in the result {[round(m, 3) for m in moves]}; {checked}"
    )
    return tiles, bands


def test_command_merges_several_tiles(tmp_path, monkeypatch):
    """2 x 2 x 2 tiles that overlap by 8 voxels and end at the edges of the volume. After the comparison, check that the
    volume is suitable: a wrong weight, or the phase file of another tile, must change the result by more than the
    limits."""
    shape = (56, 56, 56)
    specs = infer_volume.build_tile_specs(shape, (0, 0, 0, *shape), side=32, stride=24, chunk_size=16)
    assert len(specs) == 8 and all(s.valid_shape_zyx == (32, 32, 32) for s in specs)
    tiles, bands = _check_tiles(tmp_path, monkeypatch, shape, 8, chunk_size=16, spilled=SPILLED)

    # Wrong weights. Take the tiles at z = 0 and z = 24, and the 8 planes that they share (24 to 31). For y and x from 8
    # to 23, no other tile has these voxels, and the weights along y and x are 1. In plane j, the tile at 0 is 7 - j
    # planes from its end, and the tile at 24 is j planes from its start. With w(k) = sin^2(pi / 2 * (k + 0.5) / 8)
    # (`_raised_cosine_taper_3d`, margin 8), the weights are w(7 - j) and w(j). Their sum is 1, so
    #     merged band = w(7 - j) * near + (1 - w(7 - j)) * far.
    # With another share s in place of w(7 - j), the merged band changes by (s - w(7 - j)) * (near - far). Swapped
    # weights have s = w(j), so the size of the factor is 0.98, 0.83, 0.56, and 0.20 for j = 0 to 3, and the same in
    # reverse for j = 4 to 7. Equal weights have s = 1/2, and half of this factor.
    # The limit is 2 steps. The tiles of the two runs differ by up to 2 steps, which can hide a part of the change, and
    # the rounding of the two merged values can hide 1 more. So a change above 2 + 2 + 1 = 5 steps is always seen. The
    # code also adds 1e-4 to each weight. Added constants that move a share by up to 1.1e-3 change the band by less than
    # 0.3 of 255 steps. So one voxel above 5.3 steps is enough.
    for want_band, got_band in zip(*bands):
        assert np.abs(got_band - want_band).max() <= 2
    band = {s.origin_zyx: bands[1][s.idx] for s in specs}
    near, far = band[0, 0, 0][24:, 8:24, 8:24], band[24, 0, 0][:8, 8:24, 8:24]
    w = np.sin(np.pi / 2 * (np.arange(8) + 0.5) / 8) ** 2
    for name, share in (("swapped", w), ("equal", np.full(8, 0.5))):
        change = np.abs((share - w[::-1])[:, None, None] * (near - far))
        seen = int((change > 5.3).sum())
        print(f"{name} weights show in {seen} of {change.size} voxels, the largest change is {change.max():.1f} steps")
        assert seen, f"unsuitable test volume: the bands of two tiles agree so well that {name} weights don't show"

    # Phase files of two neighbors, swapped. Let d be the difference of the two phase tiles. Whatever whole turns are
    # taken off, the largest difference is at least half of the range of d. The low-memory run can hide PHASE_TOLERANCE
    # of it, and the rest must be above PHASE_TOLERANCE. So the range must be above 4 * PHASE_TOLERANCE.
    spread = max(float(np.ptp(tiles[0][i][0] - tiles[0][i ^ 1][0])) for i in range(8))
    print(f"phase of two neighbors: the range of the difference is up to {spread:.1e} turns")
    assert spread > 4 * PHASE_TOLERANCE, "unsuitable test volume: swapped phase tiles don't show"


@pytest.mark.parametrize(
    "shape, n_tiles, last, chunk_size, spilled",
    [((55, 55, 55), 8, (31, 31, 31), 16, SPILLED), ((21, 23, 25), 1, (21, 23, 25), 8, (0, 0, 0))],
)
def test_command_merges_partial_tiles(shape, n_tiles, last, chunk_size, spilled, tmp_path, monkeypatch):
    """The last tile of each axis hangs over the edge of the volume. The second volume is smaller than one tile. `last`
    is the part of the last tile that lies in the volume.

    With chunks of 8^3, the second volume has 3 x 3 x 4 chunks of `band`, and 2 x 2 x 2 chunks of `Q` and phase (11 x 12
    x 13 voxels). So each field crosses a chunk border. One tile finishes each chunk in one step, so nothing spills."""
    specs = infer_volume.build_tile_specs(shape, (0, 0, 0, *shape), side=32, stride=24, chunk_size=chunk_size)
    assert len(specs) == n_tiles and specs[-1].valid_shape_zyx == last
    _check_tiles(tmp_path, monkeypatch, shape, n_tiles, chunk_size, spilled)
