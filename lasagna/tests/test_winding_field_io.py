"""Read actual native chunks and compare shared profile samples on bounded fixtures."""
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
from threading import Thread

import numpy as np
import pytest
from vc_reader.reader import ZarrWriter, create_group, open_zarr

from lasagna import local_winding_continuity as continuity
from lasagna import winding_phase_field as phase


@contextmanager
def serve(path):
    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(path))) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def compact_volume(root, version, validity, compressor, shards=None):
    group = create_group(root, version=version)
    # Density intentionally occupies slot 2 instead of slot 0.
    group.attrs["lasagna"] = {
        "version": 3, "source_to_base": 1, "base_shape_zyx": [8, 8, 16],
        "validity_channel": validity, "grad_mag_factor": .25, "grad_mag_encode_scale": 1000,
        "groups": {"sd0": {"zarr": "sd0/0", "scaledown": 0, "channels": ["ny", "nx", "grad_mag"]}},
    }
    return ZarrWriter.create(root / "sd0/0", shape=(3, 8, 8, 16), chunks=(3, 8, 8, 8),
                             dtype="uint8", version=version, compressor=compressor, shards=shards,
                             skip_empty=False)


# Recreate these two stored chunks with the official ScrollPrize/vc-delta3d
# v0.3.2 (427248122a088bad7d5b1209ea55c311de3378bb) encoder:
#   raw = bytes([64])*s**3 + bytes([192])*s**3 + bytes(grad)
#   grad = bytearray([100])*s**3, except grad[(2*s+2)*s+2] = 0
#   _codec.compress_channels(raw, s, s, s, 3, False, 1, 1, "fast")
# The official encoder also independently round-tripped the exact inputs.
# PyPI cp313 Linux x86_64 wheel SHA-256:
# 39e7769707c9c20e61d687433385b92aa253aa3aff0dc03753984cfb4ee4da08
_CODEC_FIXTURES = [
    (8, b"D3D1", "761c885c1cd8d8b3aa66e685a97a6bffe5170ea3af9eb64c731f7f723a8c88bb",
     "f48f2f021996e964422042973a6d2f98534585468e6c57654a3cf3595985fd5b"),
    (32, b"NGI1", "f56f66cefcc50e6df85734f3f059ee0fc42baee0ee3769b98ac0d03394ef1cfe",
     "767e019250fb74be2a7b8648aabcc9f465caa66f880d9c793d06d361adae0e44"),
]


@pytest.mark.parametrize("zarr_version", [2, 3])
@pytest.mark.parametrize("side,magic,encoded_sha,raw_sha", _CODEC_FIXTURES)
def test_packed_compact_delta3d_with_shuffled_channels(tmp_path, zarr_version, side, magic,
                                                      encoded_sha, raw_sha):
    """Exercise the actual 4D reader, independent of the fixture writer's version."""
    root = tmp_path / "volume.zarr"
    array = root / "sd0" / "0"
    array.mkdir(parents=True)
    spec = {"version": 3, "source_to_base": 1, "base_shape_zyx": [side, side, 2 * side],
            "validity_channel": "grad_mag", "grad_mag_factor": .25, "grad_mag_encode_scale": 1000,
            "groups": {"sd0": {"zarr": "sd0/0", "scaledown": 0, "channels": ["ny", "nx", "grad_mag"]}}}
    shape, chunks = [3, side, side, 2 * side], [3, side, side, side]
    config = {"quant": 1, "channel_axis": "first"}
    if zarr_version == 2:
        for group in (root, array.parent):
            (group / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
        (root / ".zattrs").write_text(json.dumps({"lasagna": spec}))
        meta = {"zarr_format": 2, "shape": shape, "chunks": chunks, "dtype": "|u1",
                "fill_value": 0, "filters": None, "order": "C", "dimension_separator": "/",
                "compressor": {"id": "vc-delta3d", **config}}
        (array / ".zarray").write_text(json.dumps(meta))
        key = array / "0/0/0/0"
    else:
        for group, attrs in ((root, {"lasagna": spec}), (array.parent, {})):
            (group / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group",
                                                        "attributes": attrs}))
        meta = {"zarr_format": 3, "node_type": "array", "shape": shape, "data_type": "uint8",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunks}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 0, "attributes": {},
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}},
                           {"name": "vc-delta3d", "configuration": config}]}
        (array / "zarr.json").write_text(json.dumps(meta))
        key = array / "c/0/0/0/0"
    fixture = Path(__file__).parent / "data/offset_ct_snap" / f"vc-delta3d-czyx-{side}.bin"
    payload = fixture.read_bytes()
    assert payload[:4] == magic and hashlib.sha256(payload).hexdigest() == encoded_sha
    key.parent.mkdir(parents=True)
    key.write_bytes(payload)
    with open_zarr(array) as reader:
        raw = reader[:, :, :, :side]
    assert hashlib.sha256(raw.tobytes()).hexdigest() == raw_sha
    field = phase.WindingDensity(root, [0, 0, 0], [2 * side - 1, side - 1, side - 1], normals=True)
    assert field.values[1, 1, 1] == pytest.approx(.025)
    assert field.normals[0][1, 1, 1] == pytest.approx(64 / 127)
    assert field.normals[1][1, 1, 1] == pytest.approx(-64 / 127)
    assert np.isnan(field.normals[0][2, 2, 2])
    assert np.isnan(field.values[2, 2, 2])
    assert np.isnan(field.values[:, :, side:]).all()


def test_chunk_validity_distinguishes_stored_zero_from_missing_inner_shard(tmp_path):
    root = tmp_path / "volume.zarr"
    writer = compact_volume(root, 3, "chunks", None, shards=(3, 8, 8, 16))
    tile = np.zeros((3, 8, 8, 8), np.uint8)
    tile[:2] = 128
    writer[:, :, :, :8] = tile
    field = phase.WindingDensity(root, [0, 0, 0], [15, 7, 7], normals=True)
    assert np.all(field.values[:, :, :8] == 0.0)
    assert np.all(field.normals[0][:, :, :8] == 0.0)
    assert np.isnan(field.values[:, :, 8:]).all()
    assert np.isnan(field.normals[0][:, :, 8:]).all()


def test_http_sidecar_and_dotted_chunks_with_nonzero_fill(tmp_path):
    path = tmp_path / "density"
    writer = ZarrWriter.create(path, shape=(8, 8, 16), chunks=(8, 8, 8), dtype="uint8",
                               separator=".", fill_value=100, compressor=None, skip_empty=False)
    writer[:, :, :8] = np.full((8, 8, 8), 100, np.uint8)
    (tmp_path / "field.lasagna.json").write_text(json.dumps({
        "version": 2, "source_to_base": 1, "grad_mag_factor": .25, "grad_mag_encode_scale": 1000,
        "groups": {"grad_mag": {"zarr": "density", "scaledown": 0, "channels": ["grad_mag"]}},
    }))
    with serve(tmp_path) as host:
        field = phase.WindingDensity(host + "/field.lasagna.json", [0, 0, 0], [15, 7, 7])
    assert field.values[1, 1, 1] == pytest.approx(.025)
    assert np.isnan(field.values[:, :, 8:]).all()


def test_rejects_unrelated_fiber_validity(tmp_path):
    p = tmp_path / "fiber.lasagna.json"
    p.write_text(json.dumps({"version": 2, "validity_channel": "presence", "groups": {
        "grad_mag": {"zarr": "grad_mag", "scaledown": 0, "channels": ["grad_mag"]},
        "presence": {"zarr": "presence", "scaledown": 0, "channels": ["presence"]}}}))
    with pytest.raises(ValueError, match="validity"):
        phase.WindingDensity(p, [0, 0, 0], [3, 3, 3])


def test_shared_profiles_match_resampling_for_mixed_normal_sign(monkeypatch):
    volume = np.random.default_rng(0).integers(0, 255, (150, 16, 16), dtype=np.uint8)
    plane = np.array([[[4., 5., 70.5], [8., 5., 70.5]], [[4., 9., 70.5], [8., 9., 70.5]]])
    normals = np.zeros_like(plane)
    normals[..., 2] = 1
    reverse = normals.copy()
    reverse[1] *= -1
    offsets = np.arange(-40, 101, dtype=np.float32)
    second = np.arange(-50, 51, dtype=np.float32)
    origin = np.zeros(3)
    roi = np.array([[0, 0, 1], [16, 16, 120]])
    original = continuity._profiles
    calls = []
    def observed(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(continuity, "_profiles", observed)
    cache = continuity.FitProfiles(plane, volume, origin, roi)
    np.testing.assert_array_equal(cache.sample(normals, offsets), original(plane, normals, offsets, volume, origin, roi))
    np.testing.assert_array_equal(cache.sample(reverse, second), original(plane, reverse, second, volume, origin, roi))
    assert len(calls) == 1


def test_compact_normals_keep_equivalent_opposite_axes_at_the_seam(tmp_path):
    from lasagna.oriented_winding_flow import OrientedField

    root = tmp_path / "normal.zarr"
    writer = compact_volume(root, 3, "grad_mag", None)
    tile = np.zeros((3, 8, 8, 8), np.uint8)
    tile[0] = 128
    tile[1, :, :, :4] = 255  # +X axis
    tile[1, :, :, 4:] = 1    # -X represents exactly the same sheet normal
    tile[2] = 100
    writer[:, :, :, :8] = tile
    xyz = np.array([[[3.5, 3.0, 3.0]]])
    field = OrientedField(root, xyz, xyz)
    for sign in (-1., 1.):
        incoming = np.array([[[sign, 0., 0.]]])
        direction, magnitude, supported = field.vector(xyz, incoming)
        assert supported.item()
        np.testing.assert_allclose(direction, incoming, atol=1e-6)
        assert magnitude.item() == pytest.approx(.025)


def test_local_sidecar_withholds_remote_array_errors(tmp_path, monkeypatch):
    import vc_reader.reader as reader

    def fail(location):
        raise RuntimeError(f"GET {location} -> secret-body")
    monkeypatch.setattr(reader, "open_zarr", fail)
    p = tmp_path / "field.lasagna.json"
    p.write_text(json.dumps({"version": 2, "groups": {"grad_mag": {
        "zarr": "https://user:token@example.invalid/density?sig=x", "scaledown": 0, "channels": ["grad_mag"]}}}))
    with pytest.raises(ValueError) as error:
        phase.WindingDensity(p, [0, 0, 0], [3, 3, 3])
    assert str(error.value) == "Cannot read remote Lasagna winding field (RuntimeError)"
