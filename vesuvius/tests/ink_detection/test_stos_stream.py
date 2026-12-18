"""Tests for the opt-in CUDA/Triton streaming STOS backend."""

from __future__ import annotations

import os
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from vesuvius.ink_detection.stos.stream import __main__ as cli
from vesuvius.ink_detection.stos.stream.windows import Windows, plan, stream

torch = pytest.importorskip("torch")


class _MockVolume:
    def __init__(self):
        self.shape = (144, 157, 119)
        self.chunks = (47, 59, 43)
        self.dtype = np.uint8
        self.a = np.random.default_rng(7).integers(0, 256, self.shape, dtype=np.uint8)
        self.a[:47, :59, :43] = 0
        self.reads = []

    def read_regions(self, regions, out):
        for (p, n), dest in zip(regions, out, strict=True):
            self.reads.append((p, n))
            dest[:] = self.a[tuple(slice(i, i + j) for i, j in zip(p, n, strict=True))]


def test_surface_normals_at_masked_boundary_and_island():
    y, x = np.indices((7, 8))
    xyz = np.stack([x + 5.0, 2.0 * y + 5.0, 3 * x - y + 55.0], axis=-1)
    valid = np.zeros(y.shape, bool)
    valid[1:5, 1:7] = True
    valid[2, 4] = False
    valid[6, 3] = True
    xyz[~valid] = -1
    n = cli.normals(xyz, valid)
    assert np.isnan(n[~valid]).all() and np.isnan(n[6, 3]).all()
    both = valid.copy()
    both[6, 3] = False
    both[1, 4] = False  # only one vertical neighbor, a hole
    assert np.isnan(n[1, 4]).all()
    expected = np.array([-6.0, 1.0, 2.0]) / np.sqrt(41)
    np.testing.assert_allclose(n[both], np.broadcast_to(expected, n[both].shape), rtol=1e-12)
    assert (xyz[~valid] == -1).all()
    assert np.isnan(cli.normals(xyz[:1], valid[:1])).all()


def test_command_keeps_signed_offsets_and_overwrite_semantics(tmp_path, monkeypatch):
    p = tmp_path / "scores.npz"
    ck = tmp_path / "weights.pt"
    ck.write_bytes(b"")
    args = [
        "--tifxyz",
        "surface",
        "--volume",
        "volume",
        "--checkpoint",
        str(ck),
        "--out",
        str(p),
        "--precision",
        "bf16",
        "--surface-offsets",
        "-1",
        "0",
        "1.375",
    ]
    calls = []

    def predict(a):
        calls.append(a)
        return np.full((3, 3, 4), 0.255, np.float32)

    monkeypatch.setattr(cli, "predict", predict)
    cli.main(args)
    assert len(calls) == 1 and calls[0].precision == "bf16"
    assert calls[0].tifxyz == Path("surface")
    with np.load(p, allow_pickle=False) as z:
        assert z["prob_DHW"].shape == (3, 3, 4)
        np.testing.assert_array_equal(z["offsets"], [-1.0, 0.0, 1.375])
    before = p.read_bytes()
    with pytest.raises(ValueError, match="exists"):
        cli.main(args)
    assert len(calls) == 1 and before == p.read_bytes()
    cli.main(args + ["--overwrite"])
    assert len(calls) == 2
    p.unlink()
    p.symlink_to(tmp_path / "gone")
    with pytest.raises(ValueError, match="file path"):
        cli.main(args)
    assert len(calls) == 2
    p.unlink()
    p.mkdir()
    with pytest.raises(ValueError, match="file path"):
        cli.main(args + ["--overwrite"])
    assert len(calls) == 2
    p.rmdir()
    for extra in [["--surface-offsets", "nan"], ["--scale", "0"], ["--cache-mib", "-1"], ["--batch-size", "0"]]:
        with pytest.raises(ValueError):
            cli.main(args + extra)
    assert not p.exists() and len(calls) == 2


def test_optional_checkpoint_sha256_verified_before_load(tmp_path):
    ck = tmp_path / "weights.pt"
    ck.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        cli.main(
            [
                "--tifxyz",
                "surface",
                "--volume",
                "missing",
                "--checkpoint",
                str(ck),
                "--checkpoint-sha256",
                "0" * 64,
                "--precision",
                "fp16",
                "--out",
                str(tmp_path / "scores.npz"),
            ]
        )


@pytest.mark.parametrize("capacity", [0, 1, 16])
def test_window_cache_and_clipping(capacity):
    v = _MockVolume()
    keys = [(-64, 0, -64), (64, 64, 64), (128, 128, 64), (0, 0, 0), (0, 0, 0), (192, 0, 0)]
    w = Windows(v, capacity)
    expected = np.pad(v.a, ((64, 320),) * 3)
    target = np.full((len(keys), 128, 128, 128), 42, np.uint8)
    for _ in range(2):
        w.load(keys, target)
        for loc, got in zip(keys, target, strict=True):
            crop = expected[tuple(slice(i + 64, i + 192) for i in loc)]
            np.testing.assert_array_equal(got, crop)
        assert w.size <= capacity * 2**20
        target.fill(55)
    if capacity == 16:
        assert len(v.reads) == len(set(v.reads))
    else:
        assert len(v.reads) > len(set(v.reads))


def _brute_origins(points):
    return {
        k
        for p in points
        if np.isfinite(p).all() and np.min(p) >= 0
        for k in product(*(range(int(x // 64) * 64 - 64, int(x // 64) * 64 + 1, 64) for x in p[::-1]))
        if np.max(p[::-1] - k) <= 124
    }


@pytest.mark.parametrize("batch", [1, 7, 16])
def test_distinct_windows_and_all_contributors(batch):
    x = np.random.default_rng(77).uniform(0.0, 260.0, (490, 3))
    x[0] = x[1] = [0, 0, 0]
    x[2:5] = [[60, 60, 60], [np.nextafter(np.float32(60), np.float32(61)), 32, 128], [63.5, 64, 124]]
    x[5] = [np.nan, 7, 3]
    x[6] = [-1, 7, 3]
    x[7:233] = [65, 66, 108]
    n = np.zeros_like(x)
    n[:, 2] = 1
    offsets = (-4, 0, 2, 0)
    p = plan(x, n, offsets, batch, torch.device("cpu"))
    a = np.concatenate([x + d * n for d in offsets]).astype("f")
    assert p.origins == sorted(_brute_origins(a))
    ij = np.flatnonzero((np.isfinite(a) & (a >= 0)).all(axis=1))
    np.testing.assert_array_equal(np.sort(p.dst.numpy()), ij)
    np.testing.assert_array_equal(p.points.numpy(), a[p.dst.numpy(), ::-1])
    used = set()
    for b, rows in enumerate(p.blocks):
        for window, start, end, z, y, k in rows.tolist():
            origin = (z, y, k)
            assert p.origins[b * batch + window] == origin
            assert 1 <= end - start <= 256
            for idx in range(start, end):
                pair = origin, int(p.dst[idx])
                assert pair not in used
                used.add(pair)
    valid = {(o, i) for i in ij for o in _brute_origins([a[i]])}
    got = {(o, i) for o, i in used if np.min(a[i, ::-1] - o) >= 0 and np.max(a[i, ::-1] - o) <= 124}
    assert got == valid


def test_no_sampleable_points_yields_no_windows():
    x = np.array([[5.0, 5, 5], [6, 5, 5], [7, 5, 5]])
    p = plan(x, cli.normals(x[None], np.ones((1, 3), bool))[0], (2.0,), 4, torch.device("cpu"))
    assert len(p.points) == 0 and p.origins == [] and p.blocks == ()
    assert list(stream(_MockVolume(), p.origins, 4, torch.device("cpu"), 0)) == []


def test_reject_other_models_and_cpu_without_mutating_model():
    from vesuvius.ink_detection.stos import model as m
    from vesuvius.ink_detection.stos.stream.surface import Engine

    with torch.device("meta"):
        teacher = m.stos(m.stos_config(ink_head="linear"))
        other = m.stos(m.stos_config()).eval()
    with pytest.raises(ValueError, match="eval"):
        Engine(teacher, precision="bf16")
    assert teacher.training
    with pytest.raises(ValueError, match="linear"):
        Engine(other, precision="fp16")
    with pytest.raises(ValueError, match="precision"):
        Engine(teacher.eval(), precision="auto")
    with pytest.raises(ValueError, match="CUDA"):
        Engine(teacher, precision="bf16")


def test_input_validation_semantics():
    from vesuvius.ink_detection.stos.stream.surface import inputs

    a = np.ones((2, 5, 3), dtype=float)
    a[0, 0] = np.nan
    mask = np.ones((2, 5), bool)
    mask[0, 0] = False
    n = a.copy()
    x, v = inputs(a, n, mask, (1.0, 0.0), 16, 512)
    np.testing.assert_array_equal(x, a[mask])
    np.testing.assert_array_equal(v, n[mask])
    assert inputs(a, None, mask, (0.0,), 16, 0)[1] is None
    for p in [
        (a, n, ~(mask | ~mask), (1.0,), 16, 0),
        (a, n, mask.astype(float), (0.0,), 16, 0),
        (a[:, :3, :], n, mask, (1.0,), 16, 0),
        (a, None, mask, (-1,), 16, 0),
        (a, n, mask, (), 16, 0),
        (a, n, mask, (np.inf,), 1, 1),
        (a, n, mask, (0.0,), 0, 1),
        (a, n, mask, (0.0,), 1, -1),
    ]:
        with pytest.raises(ValueError):
            inputs(*p)


def _triton_device():
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    pytest.skip("Requires CUDA or TRITON_INTERPRET=1")


@pytest.mark.parametrize("side,channels", [(4, 160), (8, 128), (16, 32), (32, 16)])
def test_triton_normalize_in_place(side, channels):
    device = _triton_device()
    from vesuvius.ink_detection.stos.stream import _ops

    rng = torch.Generator(device=device).manual_seed(264)
    x = torch.randn(1, side, side, side, channels, device=device, generator=rng).permute(0, 4, 1, 2, 3)
    x[:, 0] = 0.0
    x[:, 1] += 53
    gain = torch.linspace(-1, 1, channels, device=device)
    bias = -gain / 2
    r = torch.randn(*x.shape, device=device, generator=rng).contiguous(memory_format=torch.channels_last_3d)
    y = x - x.mean((2, 3, 4), keepdim=True)
    y = y * torch.rsqrt(y.square().mean((2, 3, 4), keepdim=True) + 1e-5)
    expected = torch.nn.functional.leaky_relu(
        y * gain[:, None, None, None] + bias[:, None, None, None] + r, 0.01
    )
    actual = _ops.normalize(x, gain, bias, r, True)
    assert actual.data_ptr() == x.data_ptr()
    torch.testing.assert_close(actual, expected, atol=5e-5, rtol=1e-4)


def test_triton_prepare_empty_tiles_and_valid_zeroes():
    device = _triton_device()
    from vesuvius.ink_detection.stos.stream import _ops

    a = torch.zeros(1, 2, 16, 16, dtype=torch.uint8, device=device)
    a[0, 1, 8, 7] = 101
    a[0, 0, 2, 10] = 255
    x, m = _ops.prepare(a, torch.float32)
    torch.testing.assert_close(x[:, 0], a.float() / 255)
    ok = a.reshape(1, 2, 2, 8, 2, 8).amax((3, 5)) != 0
    torch.testing.assert_close(m.bool(), ok)
    torch.testing.assert_close(x[:, 1], ok.repeat_interleave(8, 2).repeat_interleave(8, 3).float())
    assert x.is_contiguous(memory_format=torch.channels_last_3d)


def test_triton_sample_windows_reach_tile_validity_and_duplicates():
    device = _triton_device()
    from vesuvius.ink_detection.stos.stream import _ops

    x = np.array(
        [[0, 0, 0], [3, 4, 1], [7.5, 5, 3], [124, 124, 124], [125, 0, 1], [64, 64, 64], [75.25, 55.5, 72.6]],
        dtype="d",
    )
    x = np.repeat(x, 50, axis=0)
    p = plan(x, None, (0,), 4, device)
    total = torch.zeros(len(x), dtype=torch.float64, device=device)
    weights = torch.zeros_like(total)
    ramp = torch.arange(32**3, device=device, dtype=torch.float32).reshape(32, 32, 32) / 32768
    ref = np.zeros((2, len(x)))
    for i, blocks in enumerate(p.blocks):
        origin = p.origins[4 * i : 4 * i + 4]
        fields = torch.stack([ramp + j for j in range(len(origin))])
        valid = torch.ones(len(origin), 128, 16, 16, dtype=torch.uint8, device=device)
        valid[:, :, :, 0] = 0
        _ops.accumulate(fields, valid, p.points, p.dst, blocks, total, weights)
        for j, o in enumerate(origin):
            local = x[:, ::-1].astype("f") - np.array(o, "f")
            keep = (local >= 0).all(axis=1) & (local <= 124).all(axis=1) & (local[:, 2] >= 7.5)
            t = local[keep].astype(float)
            w = np.exp(-((t - 63.5) ** 2).sum(1) / 512)
            ref[0, keep] += w * (j + t @ [1024.0, 32.0, 1.0] / (4 * 32768))
            ref[1, keep] += w
    np.testing.assert_allclose(weights.cpu().numpy(), ref[1], rtol=1e-6, atol=1e-11)
    np.testing.assert_allclose(total.cpu().numpy(), ref[0], rtol=1e-6, atol=1e-11)


def test_triton_point_just_outside_reach_gets_no_vote():
    device = _triton_device()
    from vesuvius.ink_detection.stos.stream import _ops

    x = np.array([[60, 10, 10], [np.nextafter(np.float32(60), np.float32(61)), 10, 10]])
    p = plan(x, None, (0,), 16, device)
    field = torch.zeros((len(p.origins), 32, 32, 32), device=device)
    valid = torch.zeros((len(p.origins), 128, 16, 16), dtype=torch.uint8, device=device)
    valid[p.origins.index((0, 0, -64))] = 1
    total = torch.zeros(2, dtype=torch.float64, device=device)
    weights = torch.zeros_like(total)
    _ops.accumulate(field, valid, p.points, p.dst, p.blocks[0], total, weights)
    assert weights[0] > 0 and weights[1] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_cuda_empty_volume_and_no_mutation():
    pytest.importorskip("triton")
    from vesuvius.ink_detection.stos import model as m
    from vesuvius.ink_detection.stos.stream.surface import Engine

    class Empty:
        shape = chunks = (128,) * 3
        dtype = np.uint8

        def read_regions(self, regions, out):
            for a in out:
                a.fill(0)

    original = m.stos(m.stos_config(ink_head="linear")).eval().cuda()
    before = original.encoder.stem[0].convolution.conv.weight.detach().clone()
    rng = torch.get_rng_state()
    setting = torch.backends.cudnn.benchmark
    fast = Engine(original, precision="bf16")
    x = np.full((1, 2, 3), 61.0, float)
    scores = fast.predict(Empty(), x, None, np.ones((1, 2), bool), (0.0,), batch_size=1)
    assert scores.shape == (1, 1, 2) and np.isnan(scores).all()
    torch.testing.assert_close(original.encoder.stem[0].convolution.conv.weight, before, rtol=0, atol=0)
    assert setting == torch.backends.cudnn.benchmark
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@torch.no_grad()
def test_cuda_complete_linear_field_matches_reference():
    pytest.importorskip("triton")
    from vesuvius.ink_detection.stos import model as m
    from vesuvius.ink_detection.stos.stream.surface import Engine

    mm, conv = torch.backends.cuda.matmul, torch.backends.cudnn
    saved = (mm.allow_tf32, conv.allow_tf32)
    try:
        mm.allow_tf32 = conv.allow_tf32 = False
        with torch.random.fork_rng():
            torch.manual_seed(93)
            model = m.stos(m.stos_config(ink_head="linear")).eval().cuda()
            raw = torch.randint(0, 256, (2, 128, 128, 128), device="cuda", dtype=torch.uint8)
            raw[0, :, :48, :] = 0
            raw[1, 33:55, 40:72, 40:80] = 0
            valid = raw.reshape(2, 128, 16, 8, 16, 8).amax(dim=(3, 5)) > 0
            shown = valid.repeat_interleave(8, 2).repeat_interleave(8, 3)
            field = model(raw.float() / 255.0, shown)
            expected = model.ink(field.permute(0, 2, 3, 4, 1).reshape(-1, 48)).reshape(2, 32, 32, 32)
            fast = Engine(model, precision="fp32")
            model.ink.linear.weight.zero_()
            actual, seen = fast._forward(raw)
            torch.testing.assert_close(seen.bool(), valid)
            assert expected.std().item() > 0.001
            np.testing.assert_allclose(actual[:, 0].cpu().numpy(), expected.cpu().numpy(), rtol=0, atol=2e-4)
    finally:
        mm.allow_tf32, conv.allow_tf32 = saved
