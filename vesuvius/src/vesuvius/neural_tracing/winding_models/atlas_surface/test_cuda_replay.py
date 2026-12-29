"""Contract tests for the checked CUDA predictor. No model download required."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch

from vesuvius.neural_tracing.winding_models.atlas_surface import _cuda_replay as replay


def _worker(
    monkeypatch,
    mismatch=False,
    *,
    version="2.12.1+cu130",
    gpu="NVIDIA GeForce RTX 4090",
    device="cuda",
    **flags,
):
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: gpu)
    calls = []

    def eager(a):
        calls.append("eager")
        return {"Q": np.zeros(1, "f4"), "phi_192_f16": None}

    def capture(*args):
        calls.append("capture")

        def predict(a):
            calls.append("replay")
            return {
                "Q": np.array([-0.0 if mismatch else 0.0], "f4"),
                "phi_192_f16": None,
            }

        return predict

    monkeypatch.setattr(replay, "_Replay", capture)
    cfg = dict(
        cuda_replay="auto",
        fp32=False,
        compile_model=False,
        emit_tifxyz=False,
        q_phase_half_res=True,
        batch_size=4,
        side=192,
    )
    model = SimpleNamespace(
        training=False,
        _channels_last_3d=True,
        pooled_phasor_grid=16,
        ct_norm="zscore_nonzero",
        decoder_96_only=False,
        vit_attention_mode="full",
        backbone=SimpleNamespace(blocks=range(10)),
        heads={"Q": SimpleNamespace(fp32_out=True)},
    )
    return replay.checked_predictor(
        model, torch.device(device), eager, None, cfg | flags
    ), calls


@pytest.mark.parametrize("version", ["2.5.1+cu124", "2.12.1+cu130"])
def test_reuse_and_eager_tail(monkeypatch, version):
    predict, calls = _worker(monkeypatch, version=version)
    batch = np.broadcast_to(np.uint8(0), (4, 192, 192, 192))
    predict(batch)
    predict(batch)
    predict(batch[:1])
    predict(np.empty((0,), dtype=np.uint16))
    assert calls == ["eager", "capture", "replay", "replay", "eager", "eager"]


def test_auto_skips_non_uint8_but_on_requires_replay_for_full_batches(monkeypatch):
    batch = np.broadcast_to(np.uint16(0), (4, 192, 192, 192))
    predict, calls = _worker(monkeypatch)
    predict(batch)
    assert calls == ["eager"]
    predict, calls = _worker(monkeypatch, cuda_replay="on")
    predict(batch[:1])
    with pytest.raises(ValueError, match="uint8"):
        predict(batch)
    assert calls == ["eager"]


def test_auto_keeps_errors_after_capture_visible(monkeypatch):
    predict, calls = _worker(monkeypatch)

    def capture(*args):
        batches = iter([{"Q": np.zeros(1, "f4"), "phi_192_f16": None}])

        def run(batch):
            result = next(batches, None)
            if result is None:
                raise RuntimeError("replay failed")
            return result

        return run

    monkeypatch.setattr(replay, "_Replay", capture)
    batch = np.broadcast_to(np.uint8(0), (4, 192, 192, 192))
    predict(batch)
    with pytest.raises(RuntimeError, match="replay failed"):
        predict(batch)
    assert calls == ["eager"]


def test_on_raises_for_mismatch(monkeypatch):
    predict, calls = _worker(monkeypatch, mismatch=True, cuda_replay="on")
    for _ in range(2):
        with pytest.raises(ValueError, match="byte comparison for Q"):
            predict(np.broadcast_to(np.uint8(0), (4, 192, 192, 192)))
    assert calls.count("eager") == 2


@pytest.mark.parametrize(
    "flags",
    [
        dict(fp32=True),
        dict(compile_model=True),
        dict(emit_tifxyz=True),
        dict(batch_size=2),
        dict(side=128),
        dict(q_phase_half_res=False),
    ],
)
def test_incompatible_modes(monkeypatch, flags):
    predict, calls = _worker(monkeypatch, **flags)
    predict(np.broadcast_to(np.uint8(0), (4, 192, 192, 192)))
    assert calls == ["eager"]
    with pytest.raises(ValueError, match="CUDA replay"):
        _worker(monkeypatch, cuda_replay="on", **flags)


@pytest.mark.parametrize(
    "flags",
    [
        dict(device="cpu"),
        dict(cuda_replay="off"),
        dict(use_raw_model=True),
        dict(version="2.12.1+cu128"),
        dict(gpu="NVIDIA GeForce RTX 4090 Laptop GPU"),
    ],
)
def test_auto_bypasses_untested_stacks_and_off(monkeypatch, flags):
    predict, calls = _worker(monkeypatch, **flags)
    predict(np.broadcast_to(np.uint8(0), (4, 192, 192, 192)))
    assert calls == ["eager"]


def test_auto_returns_eager_bytes_and_disables_after_mismatch(monkeypatch):
    predict, calls = _worker(monkeypatch, mismatch=True)
    batch = np.broadcast_to(np.uint8(0), (4, 192, 192, 192))
    with pytest.warns(RuntimeWarning, match="byte comparison for Q"):
        result = predict(batch)
    assert not np.signbit(result["Q"]).any()
    predict(batch)
    assert calls == ["eager", "capture", "replay", "eager"]


@pytest.mark.parametrize("mode", ["auto", "on"])
def test_capture_failure(monkeypatch, mode):
    predict, calls = _worker(monkeypatch, cuda_replay=mode)

    def fail(*args):
        calls.append("capture")
        raise RuntimeError("capture failed")

    monkeypatch.setattr(replay, "_Replay", fail)
    batch = np.broadcast_to(np.uint8(0), (4, 192, 192, 192))
    if mode == "on":
        with pytest.raises(RuntimeError, match="capture failed"):
            predict(batch)
    else:
        with pytest.warns(RuntimeWarning, match="capture failed"):
            assert predict(batch)["Q"].shape == (1,)
        predict(batch)
        assert calls == ["eager", "capture", "eager"]


@pytest.mark.parametrize(
    "args,expected",
    [
        ([], "auto"),
        (["--cuda-replay"], "on"),
        (["--cuda-replay", "off"], "off"),
        (["--cuda-replay", "auto"], "auto"),
        (["--cuda-replay", "on"], "on"),
    ],
)
def test_cli_mode(args, expected):
    from vesuvius.neural_tracing.winding_models.atlas_surface import infer_volume as iv

    parsed = iv._parse_args(
        ["--volume", "in", "--ckpt", "model", "--out", "out", *args]
    )
    assert parsed.cuda_replay == expected


def test_api_default_and_invalid_mode(tmp_path):
    import inspect
    from vesuvius.neural_tracing.winding_models.atlas_surface import infer_volume as iv

    assert (
        inspect.signature(iv.run_volume_inference).parameters["cuda_replay"].default
        == "auto"
    )
    with pytest.raises(ValueError, match="cuda_replay"):
        iv.run_volume_inference(
            volume="in", ckpt="model", out_dir=tmp_path / "out", cuda_replay="never"
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "other", [np.array([0], dtype=np.float16), np.array([[0]], dtype=np.float32), None]
)
def test_comparison_includes_dtype_shape_and_presence(other):
    with pytest.raises(ValueError):
        replay._check_outputs(dict(Q=np.zeros(1, "f4")), dict(Q=other))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rotary_padding_matches_backbone():
    from dinovol_2.model.rope import apply_rotary_embedding
    from vesuvius.neural_tracing.winding_models.atlas_surface import (
        _replay_kernels as kernels,
    )

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("CUDA BF16 required")
    g = torch.Generator(device="cuda").manual_seed(846)
    x = torch.randn(
        4, 13829, 10, 48, device="cuda", generator=g, dtype=torch.bfloat16
    ).transpose(1, 2)
    x[:, :, :5, ::2] = -0.0
    angles = torch.randn(10, 13824, 48, device="cuda", generator=g)
    rope = (angles.sin(), angles.cos())
    expected = torch.nn.functional.pad(
        apply_rotary_embedding(x, rope, prefix_tokens=5), (0, 16)
    )
    got = kernels.pad_rotate(x, rope)
    assert torch.equal(expected.view(torch.int16), got.view(torch.int16))


def test_wsm_replay_real_volume(monkeypatch):
    """Opt-in native CUDA parity test on an ordered uint8 NPY of real WSM input tiles."""
    import hashlib
    import os
    from time import perf_counter
    from statistics import median
    from vesuvius.neural_tracing.winding_models.atlas_surface import infer_volume as iv

    if not os.getenv("WSM_REPLAY_TILES") or not os.getenv("WSM_REPLAY_CKPT"):
        pytest.skip(
            "Set WSM_REPLAY_TILES and WSM_REPLAY_CKPT to run this GPU comparison"
        )
    batch = np.load(os.environ["WSM_REPLAY_TILES"], mmap_mode="c", allow_pickle=False)
    assert (
        batch.ndim == 4
        and batch.shape[1:] == (192, 192, 192)
        and batch.dtype == np.uint8
    )
    assert len(batch) >= 8 and len(batch) % 4 == 0
    # Match the production CUDA worker and restore these settings after the test.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    device = torch.device("cuda", torch.cuda.current_device())
    model, _ = iv.load_atlas_checkpoint(
        os.environ["WSM_REPLAY_CKPT"], device, use_ema=True
    )

    def eager(a):
        return iv.predict_tile_batch(
            model, a, device, use_bf16=True, q_half_res=True, emit_tifxyz=False
        )

    cfg = dict(
        cuda_replay="on",  # Never time a silent fallback against itself.
        fp32=False,
        compile_model=False,
        emit_tifxyz=False,
        q_phase_half_res=True,
        batch_size=4,
        side=192,
    )

    def fingerprint(out):
        assert out["phi_192_f16"] is None
        arrays = {k: v for k, v in out.items() if v is not None}
        assert set(arrays) == {"band_u8", "band_96_u8", "fg_96", "Q", "phi_96"}
        assert all(np.isfinite(v).all() for v in arrays.values() if v.dtype.kind == "f")
        return {
            k: (v.shape, v.dtype.str, hashlib.sha256(np.ascontiguousarray(v)).digest())
            for k, v in arrays.items()
        }

    # The eager worker can allocate 18 GB. Do not retain a captured graph
    # while measuring eager inference on the same 24 GB card.
    reference = {}
    timings = {"eager": [], "replay": []}
    for run in range(3):
        for name in ("eager", "replay") if run % 2 == 0 else ("replay", "eager"):
            predict = (
                eager
                if name == "eager"
                else replay.checked_predictor(
                    model, device, eager, iv._project_batch, cfg
                )
            )
            torch.cuda.synchronize(device)
            start = perf_counter()
            first = predict(batch[:4])
            torch.cuda.synchronize(device)
            warmup = perf_counter() - start
            elapsed = 0.0
            for i in range(0, len(batch), 4):
                a = batch[i : i + 4].copy()
                torch.cuda.synchronize(device)
                start = perf_counter()
                out = predict(a)
                torch.cuda.synchronize(device)
                elapsed += perf_counter() - start
                result = fingerprint(out)
                if name == "eager" and run == 0:
                    reference[i] = result
                assert result == reference[i], (name, run, i)
                del out
            # Replays must not overwrite previously returned host arrays.
            assert fingerprint(first) == reference[0]
            print(f"{name} first call {warmup:.2f}s, {len(batch)} tiles {elapsed:.2f}s")
            timings[name].append(elapsed)
            del first, predict
            torch.cuda.empty_cache()
    baseline, optimized = median(timings["eager"]), median(timings["replay"])
    print(
        f"Median eager {baseline:.2f}s, replay {optimized:.2f}s, {baseline / optimized:.3f}x"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("layout", [torch.channels_last_3d, torch.contiguous_format])
def test_half_resolution_q(layout):
    from vesuvius.neural_tracing.winding_models.atlas_surface import (
        _replay_kernels as kernels,
    )

    g = torch.Generator(device="cuda").manual_seed(846)
    q = torch.randn(4, 5, 192, 192, 192, device="cuda", generator=g).contiguous(
        memory_format=layout
    )
    fg = (torch.rand(4, 192, 192, 192, device="cuda", generator=g) > 0.42).float()
    fg[:, :16] = 0
    q[:, :, 0:16:2] = -0.0
    count = torch.nn.functional.avg_pool3d(fg[:, None], 2, 2)
    ref = torch.nn.functional.avg_pool3d(q * fg[:, None], 2, 2) / count.clamp_min(1e-6)
    got = kernels.project_q(q, fg)
    assert torch.equal(ref.view(torch.int32), got.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_attention_inputs():
    from dinovol_2.model.rope import apply_rotary_embedding
    from vesuvius.neural_tracing.winding_models.atlas_surface import (
        _replay_kernels as kernels,
    )

    if torch.__version__ not in (
        "2.5.1+cu124",
        "2.12.1+cu130",
    ) or torch.cuda.get_device_capability() != (
        8,
        9,
    ):
        pytest.skip("Only selected on the tested SM89 builds")
    g = torch.Generator(device="cuda").manual_seed(846)
    raw = torch.randn(4, 13829, 1440, device="cuda", generator=g, dtype=torch.bfloat16)
    raw[:, :5, ::2] = -0.0
    weights = [torch.randn(48, device="cuda", generator=g) for _ in range(2)]
    angles = torch.randn(10, 13824, 48, device="cuda", generator=g)
    rope = (angles.sin(), angles.cos())
    q, k, v = raw.reshape(4, 13829, 3, 10, 48).permute(2, 0, 3, 1, 4).unbind()

    def transform(a, w):
        t = torch.nn.functional.rms_norm(a, (48,), w.to(a.dtype), eps=1e-6)
        return torch.nn.functional.pad(
            apply_rotary_embedding(t.type_as(v), rope, prefix_tokens=5), (0, 16)
        )

    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref = (
            transform(q, weights[0]),
            transform(k, weights[1]),
            torch.nn.functional.pad(v, (0, 16)),
        )
        out = kernels.assemble(raw, rope, weights)
    for a, b in zip(ref, out, strict=True):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
