"""Unit tests for shared Zarr volume tracing and CT-refit / local-acceptance verification."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from vesuvius.neural_tracing.tracers.sheets.tracing import inference
from vesuvius.neural_tracing.tracers.sheets.tracing.ct_accept import (
    Local,
    SurfaceNet,
    Trust,
    accept,
    consensus,
    local_tracer,
    refit,
)
from vesuvius.neural_tracing.tracers.sheets.tracing.ct_accept import __main__ as cli


def _flat_rollout(rows: int = 13, cols: int = 37, offset: tuple[float, float, float] = (100.0, 200.0, 300.0)):
    ox, oy, oz = offset
    r = np.arange(rows, dtype=np.float64)[:, None] * 20.0
    c = np.arange(cols, dtype=np.float64)[None, :] * (360.0 / (cols - 1))
    xyz = np.stack(
        [
            ox + np.broadcast_to(c, (rows, cols)),
            oy + np.broadcast_to(r, (rows, cols)),
            np.full((rows, cols), oz, dtype=np.float64),
        ],
        axis=-1,
    )
    return xyz


def test_trace_reuses_passed_volume_without_opening_zarr(monkeypatch):
    opened = []

    def fail_open(*args, **kwargs):
        opened.append((args, kwargs))
        raise AssertionError("open_zarr should not be called when volume is supplied")

    class FakeVolume:
        shape = (128, 128, 128)

        def read_region(self, origin, size):
            return np.zeros(tuple(int(s) for s in size), dtype=np.uint8)

    class FakeTracer:
        def __init__(self, model, cfg, device):
            self.cfg = cfg

        def output_columns(self, pos, conf, dense=None):
            return pos, conf

        def step(self, front, block, origin, fiber_inputs):
            return types.SimpleNamespace(dense=None)

        def advance(self, front, out):
            return inference.Front(front.pos + 20.0, front.pos, torch.zeros_like(front.conf))

    class DummyModel(torch.nn.Module):
        pass

    cfg = types.SimpleNamespace(
        data=types.SimpleNamespace(volume="unused", volume_level=0, step=20.0, front_points=3, fiber_follow=False),
        model=types.SimpleNamespace(fiber_tokens=0),
        trace=types.SimpleNamespace(confidence_threshold=0.5, spline_samples=6),
    )
    monkeypatch.setattr(inference, "open_zarr", fail_open)
    monkeypatch.setattr(inference, "Tracer", FakeTracer)
    monkeypatch.setattr(inference, "view_radius", lambda m: 8)

    seed = np.array([[20.0, 20.0, 20.0], [40.0, 20.0, 20.0], [60.0, 20.0, 20.0]])
    direction = np.tile([0.0, 1.0, 0.0], (3, 1))
    rows, confs = inference.trace(DummyModel(), cfg, seed, direction, 2, torch.device("cpu"), volume=FakeVolume())
    assert not opened
    assert rows.shape == (1, 3, 3) and confs.shape == (1, 3)


def test_trace_in_pieces_forwards_shared_volume(monkeypatch):
    seen_volumes = []
    sentinel = object()

    def fake_trace(model, cfg, seed, direction, steps, device, **kwargs):
        seen_volumes.append(kwargs.get("volume"))
        cols = (len(seed) - 1) * cfg.trace.spline_samples + 1
        return np.zeros((2, cols, 3), np.float32), np.ones((2, cols), np.float32)

    cfg = types.SimpleNamespace(
        data=types.SimpleNamespace(point_spacing=60.0),
        trace=types.SimpleNamespace(spline_samples=6, confidence_threshold=0.3),
    )
    monkeypatch.setattr(inference, "trace", fake_trace)

    seed = np.stack([np.arange(11, dtype=float) * 60.0, np.zeros(11), np.zeros(11)], axis=-1)
    direction = np.tile([0.0, 1.0, 0.0], (11, 1))
    inference.trace_in_pieces(
        None, cfg, seed, direction, 3, torch.device("cpu"), piece_points=7, piece_stride=2, volume=sentinel
    )
    assert len(seen_volumes) == 3 and all(v is sentinel for v in seen_volumes)


def test_consensus_refit_and_translation_invariant_features():
    villa1 = _flat_rollout(13, 37, offset=(100.0, 200.0, 300.0))
    local1 = _flat_rollout(13, 61, offset=(100.0, 200.0, 300.0))
    conf = np.full((13, 37), 0.85, dtype=np.float64)
    local_conf = np.full((13, 61), 0.95, dtype=np.float64)

    prop1 = consensus.combine(villa1, conf, local1)
    assert prop1.keep.all()
    np.testing.assert_allclose(prop1.distance, 0.0, atol=1e-6)
    np.testing.assert_allclose(prop1.cosine, 1.0, atol=1e-6)

    valid, basis = refit.lattice(prop1.xyz)
    assert not valid[0].any() and valid[1:].all()
    logits = np.zeros((len(basis), 25), dtype=np.float32)
    logits[:, 12] = 6.0  # Strong zero-offset peak -> near-zero risk
    ext1 = refit.correct(prop1, conf, logits)
    assert ext1.keep.all()
    np.testing.assert_allclose(ext1.xyz, villa1, atol=1e-4)

    sig1 = accept.features(prop1, conf, local1, local_conf, logits, logits)
    assert sig1.shape == (13, 37, 77) and np.isfinite(sig1).all()

    # Translate the entire surface by +4096 voxels on all axes: features must stay identical.
    shift = (4196.0, 4296.0, 4396.0)
    prop2 = consensus.combine(_flat_rollout(13, 37, offset=shift), conf, _flat_rollout(13, 61, offset=shift))
    sig2 = accept.features(prop2, conf, _flat_rollout(13, 61, offset=shift), local_conf, logits, logits)
    np.testing.assert_allclose(sig1, sig2, atol=1e-5, rtol=1e-5)


def test_accept_choose_cuts_off_disconnected_surface_after_rejected_row():
    xyz = _flat_rollout(13, 37).astype(np.float32)
    frame = np.ones((13, 37), dtype=bool)
    frame[0] = False
    logits = np.zeros((13, 37, 4), dtype=np.float32)
    logits[..., 0] = 6.0   # High close-vertex logit everywhere
    logits[..., 1] = -6.0  # Low distant-vertex logit everywhere
    # Reject row 5 completely: rows 6..12 must be dropped because they are disconnected from row 0.
    logits[5, :, 0] = -10.0
    logits[5, :, 1] = 10.0

    keep = accept.choose(xyz, frame, logits)
    assert keep[:5].all()
    assert not keep[5:].any()


def test_networks_shapes_and_local_rollout_smoke():
    local_net = Local().eval()
    ct = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
    out_local = local_net(ct)
    assert out_local.shape == (2, 12, 57) and torch.isfinite(out_local).all()

    surf_net = SurfaceNet().eval()
    sec = torch.randint(0, 256, (4, 41, 9, 9), dtype=torch.uint8)
    out_surf = surf_net(sec)
    assert out_surf.shape == (4, 25) and torch.isfinite(out_surf).all()

    trust_net = Trust(width=48).eval()
    sig = torch.zeros((1, 13, 37, 77), dtype=torch.float32)
    out_trust = trust_net(sig)
    assert out_trust.shape == (1, 13, 37, 4) and torch.isfinite(out_trust).all()

    class ConstVol:
        shape = (200, 600, 600)

        def read_region(self, origin, size):
            return np.full(tuple(int(s) for s in size), 120, dtype=np.uint8)

    seed = np.stack([100.0 + np.arange(7) * 60.0, np.full(7, 100.0), np.full(7, 100.0)], axis=-1)
    direction = np.tile([0.0, 1.0, 0.0], (7, 1))
    rows, probs = local_tracer.trace_local(
        ConstVol(),
        lambda x: np.zeros((len(x), 12, 57), dtype=np.float32),
        seed,
        direction,
        steps=2,
    )
    assert rows.shape == (3, 61, 3) and probs.shape == (3, 61)


def test_resolve_weights_passes_safetensors_patterns(tmp_path, monkeypatch):
    from vesuvius.neural_tracing.tracers.sheets.tracing.ct_accept import pipeline

    seen = []

    def fake_hub_folder(repo, patterns=("*.pt",)):
        seen.append((repo, tuple(patterns)))
        return tmp_path

    monkeypatch.setattr(pipeline, "hub_folder", fake_hub_folder)
    got = pipeline.resolve_weights("CanadaApollo6/sheet-tracer-ct-accept")
    assert got == tmp_path
    assert seen == [(("CanadaApollo6/sheet-tracer-ct-accept", None), ("*.safetensors", "SHA256SUMS"))]
    assert pipeline.resolve_weights(tmp_path) == tmp_path
    with pytest.raises(FileNotFoundError):
        pipeline.resolve_weights(tmp_path / "missing")


def test_cli_validates_threshold_and_existing_output(tmp_path):
    existing = tmp_path / "out"
    existing.mkdir()
    with pytest.raises(ValueError, match="threshold"):
        cli.main(["--volume", "v.zarr", "--out", str(tmp_path / "new"), "--threshold", "1.0"])
    with pytest.raises(FileExistsError, match="already exists"):
        cli.main(["--volume", "v.zarr", "--out", str(existing)])
