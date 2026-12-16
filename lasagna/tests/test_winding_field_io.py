"""Read actual native chunks and compare shared profile samples on bounded fixtures."""
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import importlib.util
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


def separate_normal_field(root, *, ny_shape=(8, 8, 16), ny_scaledown=0):
    groups = {}
    for name, value in (("grad_mag", 100), ("nx", 255), ("ny", 128)):
        shape = ny_shape if name == "ny" else (8, 8, 16)
        path = root / (name + ".zarr")
        ZarrWriter.create(path, shape=shape, chunks=(4, 4, 4), dtype="uint8",
                          compressor=None)[:] = np.full(shape, value, dtype=np.uint8)
        groups[name] = {"zarr": path.name, "scaledown": ny_scaledown if name == "ny" else 0,
                        "channels": [name]}
    manifest = root / "field.lasagna.json"
    manifest.write_text(json.dumps({"version": 2, "grad_mag_factor": .25, "groups": groups}))
    return manifest


@pytest.mark.parametrize("packed", [False, True], ids=["separate", "packed"])
def test_normal_grid_check_reads_only_the_density_crop(tmp_path, monkeypatch, packed):
    import vc_reader.reader as reader

    spatial = (slice(0, 8), slice(0, 8), slice(0, 16))
    if packed:
        manifest = tmp_path / "compact.zarr"
        writer = compact_volume(manifest, 3, "grad_mag", None)
        writer[:] = np.full((3, 8, 8, 16), 100, np.uint8)
        density_path = manifest / "sd0/0"
        expected_groups = {density_path}
        expected_key = (slice(2, 3),) + spatial  # grad_mag is last in this manifest
    else:
        manifest = separate_normal_field(tmp_path)
        density_path = tmp_path / "grad_mag.zarr"
        expected_groups = {density_path, tmp_path / "nx.zarr", tmp_path / "ny.zarr"}
        expected_key = spatial

    opened, reads = [], []

    class ObservedReader:
        def __init__(self, path):
            self.path = Path(path)
            self.reader = open_zarr(path)
            opened.append(self.path)

        def __getattr__(self, name):
            return getattr(self.reader, name)

        def __getitem__(self, key):
            reads.append((self.path, key))
            return self.reader[key]

    monkeypatch.setattr(reader, "open_zarr", ObservedReader)
    field = phase.WindingDensity(manifest, [0, 0, 0], [15, 7, 7], check_normal_grid=True)
    assert set(opened) == expected_groups
    assert reads == [(density_path, expected_key)]
    assert field.normals == []
    np.testing.assert_allclose(field.values, .025)


@pytest.mark.parametrize(("shape", "scale"), [((8, 7, 16), 0), ((8, 8, 16), 1)],
                         ids=["different-shape", "different-spacing"])
def test_oriented_field_refuses_mismatched_normal_grid_before_sampling(tmp_path, monkeypatch, shape, scale):
    from lasagna import oriented_winding_flow as flow

    manifest = separate_normal_field(tmp_path, ny_shape=shape, ny_scaledown=scale)
    points = np.array([[3., 3., 3.]])

    def unexpected_sampler(*args, **kwargs):
        pytest.fail("native sampler opened before the grid mismatch was rejected")

    monkeypatch.setattr(flow, "require_normal_sampler", lambda: unexpected_sampler)
    with pytest.raises(ValueError, match="different native coordinate grids"):
        flow.OrientedField(manifest, points, points)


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


def native_normal_sampler():
    if importlib.util.find_spec("vc") is None or importlib.util.find_spec("vc.volume") is None:
        pytest.skip("vc.volume is not installed")
    from vc import volume
    if not hasattr(volume, "NormalSampler"):
        pytest.skip("This VC build lacks NormalSampler")
    return volume.NormalSampler


def test_compact_normals_keep_equivalent_opposite_axes_at_the_seam(tmp_path):
    from lasagna.oriented_winding_flow import OrientedField

    native_normal_sampler()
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


def test_compact_and_external_manifest_normals_match_at_sign_boundary(tmp_path):
    from lasagna.oriented_winding_flow import OrientedField

    native_normal_sampler()
    # Identical data: nx=255 (+X) on x<4, nx=1 (-X) on x>=4, ny=128, grad_mag=100
    # with one invalid zero-density voxel at (1, 1, 1).
    ny = np.full((8, 8, 8), 128, dtype=np.uint8)
    nx = np.full((8, 8, 8), 255, dtype=np.uint8)
    nx[:, :, 4:] = 1
    gm = np.full((8, 8, 8), 100, dtype=np.uint8)
    gm[1, 1, 1] = 0

    # 1) Compact v3 layout
    compact_root = tmp_path / "compact.zarr"
    writer = compact_volume(compact_root, 3, "grad_mag", None)
    tile = np.stack((ny, nx, gm), axis=0)
    writer[:, :, :, :8] = tile

    # 2) External .lasagna.json v2 layout with separate ZYX arrays
    ext_dir = tmp_path / "external"
    ext_dir.mkdir()
    groups = {}
    for name, arr in (("grad_mag", gm), ("nx", nx), ("ny", ny)):
        arr_dir = ext_dir / f"{name}.zarr"
        ZarrWriter.create(arr_dir, shape=(8, 8, 8), chunks=(4, 4, 4), dtype="|u1", compressor=None)[:] = arr
        groups[name] = {"zarr": arr_dir.name, "scaledown": 0, "channels": [name]}
    ext_manifest = ext_dir / "field.lasagna.json"
    ext_manifest.write_text(json.dumps({
        "version": 2,
        "source_to_base": 1.0,
        "base_shape_zyx": [8, 8, 8],
        "grad_mag_encode_scale": 1000.0,
        "grad_mag_factor": 0.25,
        "groups": groups,
    }))

    points = np.array([[[3.5, 3.0, 3.0], [3.25, 3.0, 3.0], [1.0, 1.0, 1.0]]])
    f_compact = OrientedField(compact_root, points, points)
    f_external = OrientedField(ext_manifest, points, points)
    for sign in (-1.0, 1.0):
        incoming = np.broadcast_to(np.array([[[sign, 0.0, 0.0]]]), points.shape).copy()
        d_c, m_c, ok_c = f_compact.vector(points, incoming)
        d_e, m_e, ok_e = f_external.vector(points, incoming)
        assert ok_c.tolist() == [[True, True, False]]
        np.testing.assert_array_equal(ok_e, ok_c)
        np.testing.assert_allclose(d_e, d_c, atol=1e-6)
        np.testing.assert_allclose(d_e[0, :2], incoming[0, :2], atol=1e-6)
        np.testing.assert_allclose(m_e, m_c, atol=1e-6)


@pytest.mark.parametrize(("right_nx", "right_ny"), [(128, 255), (139, 254)],
                         ids=["orthogonal", "near-orthogonal"])
def test_transport_uses_the_native_axis_at_a_change_of_direction(tmp_path, right_nx, right_ny):
    from lasagna.oriented_winding_flow import OrientedField

    sampler_type = native_normal_sampler()
    root = tmp_path / "changing-axis.zarr"
    writer = compact_volume(root, 3, "grad_mag", None)
    tile = np.full((3, 8, 8, 8), 128, dtype=np.uint8)
    tile[1, :, :, :4] = 255
    tile[1, :, :, 4:] = right_nx
    tile[0, :, :, 4:] = right_ny
    tile[2] = 100
    writer[:, :, :, :8] = tile

    points = np.array([[3.5, 3, 3], [3.25, 3, 3], [4, 3, 3]], dtype=np.float32)
    incoming = np.broadcast_to([.6, -.8, 0.], points.shape)
    axes, valid = sampler_type(str(root)).sample(points, threads=1)
    assert valid.all()
    cosine = (axes * incoming).sum(axis=-1)
    np.testing.assert_array_equal(np.abs(cosine) >= .65, [False, False, True])
    field = OrientedField(root, points, points)
    np.testing.assert_allclose(field.density.sample(points), .025)
    for sign in (-1., 1.):
        direction, _, supported = field.vector(points, sign * incoming)
        np.testing.assert_array_equal(supported, [False, False, True])
        np.testing.assert_array_equal(direction[:2], sign * incoming[:2])
        np.testing.assert_allclose(direction[2], np.sign(sign * cosine[2]) * axes[2], atol=1e-6)


def test_oriented_field_delegates_to_shared_vc_normal_sampler_when_installed(tmp_path, monkeypatch):
    import sys
    import types
    from lasagna.oriented_winding_flow import OrientedField

    root = tmp_path / "normal_shared.zarr"
    writer = compact_volume(root, 3, "grad_mag", None)
    tile = np.zeros((3, 8, 8, 8), np.uint8)
    tile[0] = 128
    tile[1] = 255
    tile[2] = 100
    writer[:, :, :, :8] = tile

    calls = []

    class _FakeNormalSampler:
        def __init__(self, manifest, cache_root="", normal_source="lasagna"):
            calls.append(("init", manifest, cache_root, normal_source))

        def sample(self, pts, threads=1):
            calls.append(("sample", len(pts), threads))
            out = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(pts), 1))
            valid = np.ones(len(pts), dtype=bool)
            if len(pts) > 1:
                valid[-1] = False
            return out, valid

    fake_vc = types.ModuleType("vc")
    fake_vc_vol = types.ModuleType("vc.volume")
    fake_vc_vol.NormalSampler = _FakeNormalSampler
    fake_vc.volume = fake_vc_vol
    monkeypatch.setitem(sys.modules, "vc", fake_vc)
    monkeypatch.setitem(sys.modules, "vc.volume", fake_vc_vol)

    pts = np.array([[[3.5, 3.0, 3.0], [4.0, 3.0, 3.0]]])
    field = OrientedField(root, pts, pts)
    assert field._normal_sampler is not None
    assert field.density.normals == []
    incoming = np.array([[[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]])
    direction, magnitude, supported = field.vector(pts, incoming)
    assert any(c[0] == "init" for c in calls)
    assert any(c[0] == "sample" for c in calls)
    assert supported.tolist() == [[True, False]]
    np.testing.assert_allclose(direction[0, 0], [-1.0, 0.0, 0.0], atol=1e-6)
    assert magnitude[0, 0] == pytest.approx(0.025)


def test_oriented_field_passes_cache_root_for_remote_manifest(tmp_path, monkeypatch):
    import sys
    import types
    import vc_reader.reader as reader
    from lasagna.oriented_winding_flow import OrientedField

    local_dir = tmp_path / "remote_backed"
    local_dir.mkdir()
    arrays = {}
    for name, value in (("grad_mag", 100), ("nx", 255), ("ny", 128)):
        arr_dir = local_dir / f"{name}.zarr"
        ZarrWriter.create(arr_dir, shape=(8, 8, 8), chunks=(4, 4, 4), dtype="|u1", compressor=None)[:] = np.full(
            (8, 8, 8), value, dtype=np.uint8)
        arrays[name] = arr_dir

    remote_manifest = "https://user:pass@example.invalid/secret_path/PHerc0139/field.lasagna.json"
    spec = {
        "version": 2,
        "source_to_base": 1.0,
        "base_shape_zyx": [8, 8, 8],
        "grad_mag_encode_scale": 1000.0,
        "grad_mag_factor": 0.25,
        "groups": {
            name: {"zarr": f"{name}.zarr", "scaledown": 0, "channels": [name]}
            for name in ("grad_mag", "nx", "ny")
        },
    }
    monkeypatch.setattr(
        phase,
        "_manifest",
        lambda loc: ("https://user:pass@example.invalid/secret_path/PHerc0139", spec),
    )
    real_open_zarr = reader.open_zarr
    monkeypatch.setattr(
        reader,
        "open_zarr",
        lambda loc, *a, **kw: real_open_zarr(arrays[loc.rsplit("/", 1)[-1].removesuffix(".zarr")], *a, **kw),
    )

    seen_cache_roots = []

    class _RemoteRequiringNormalSampler:
        def __init__(self, manifest, cache_root="", normal_source="lasagna"):
            if not cache_root or not Path(cache_root).is_dir():
                raise RuntimeError(f"Remote Lasagna manifest requires --remote-cache-dir: {manifest}")
            if "://" in manifest:
                raise AssertionError("Remote manifest URL must be materialized locally to avoid native stderr credential logging")
            seen_cache_roots.append((manifest, cache_root, json.loads(Path(manifest).read_text(encoding="utf-8"))))

        def sample(self, pts, threads=1):
            out = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(pts), 1))
            return out, np.ones(len(pts), dtype=bool)

    fake_vc = types.ModuleType("vc")
    fake_vc_vol = types.ModuleType("vc.volume")
    fake_vc_vol.NormalSampler = _RemoteRequiringNormalSampler
    fake_vc.volume = fake_vc_vol
    monkeypatch.setitem(sys.modules, "vc", fake_vc)
    monkeypatch.setitem(sys.modules, "vc.volume", fake_vc_vol)

    pts = np.array([[[3.5, 3.0, 3.0]]])
    field = OrientedField(remote_manifest, pts, pts)
    assert len(seen_cache_roots) == 1
    mat_path, cache_root, mat_spec = seen_cache_roots[0]
    assert Path(mat_path).is_file()
    assert Path(cache_root).is_dir()
    assert mat_spec["groups"]["nx"]["zarr"] == "https://user:pass@example.invalid/secret_path/PHerc0139/nx.zarr"
    direction, magnitude, supported = field.vector(pts, np.array([[[1.0, 0.0, 0.0]]]))
    assert supported.tolist() == [[True]]
    np.testing.assert_allclose(direction[0, 0], [1.0, 0.0, 0.0], atol=1e-6)
    assert magnitude[0, 0] == pytest.approx(0.025)


def test_oriented_field_materializes_remote_compact_v3_root_for_native_sampler(tmp_path, monkeypatch):
    import sys
    import types
    import vc_reader.reader as reader
    from lasagna.oriented_winding_flow import OrientedField

    compact_root = tmp_path / "compact_v3.zarr"
    writer = compact_volume(compact_root, 3, "grad_mag", None)
    tile = np.zeros((3, 8, 8, 8), np.uint8)
    tile[0] = 128
    tile[1] = 255
    tile[2] = 100
    writer[:, :, :, :8] = tile

    remote_root = "https://example.invalid/scroll/compact_v3.zarr"
    spec = {
        "version": 3,
        "source_to_base": 1.0,
        "base_shape_zyx": [8, 8, 8],
        "validity_channel": "grad_mag",
        "grad_mag_encode_scale": 1000.0,
        "grad_mag_factor": 0.25,
        "groups": {
            "sd0": {"zarr": "sd0/0", "scaledown": 0, "channels": ["ny", "nx", "grad_mag"]},
        },
    }
    monkeypatch.setattr(phase, "_manifest", lambda loc: (remote_root, spec))
    real_open_zarr = reader.open_zarr
    monkeypatch.setattr(
        reader,
        "open_zarr",
        lambda loc, *a, **kw: real_open_zarr(compact_root / "sd0" / "0", *a, **kw),
    )

    seen = []

    class _CompactNativeSampler:
        def __init__(self, manifest, cache_root="", normal_source="lasagna"):
            assert "://" not in manifest
            assert Path(manifest).is_file()
            assert Path(cache_root).is_dir()
            seen.append(json.loads(Path(manifest).read_text(encoding="utf-8")))

        def sample(self, pts, threads=1):
            out = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(pts), 1))
            return out, np.ones(len(pts), dtype=bool)

    fake_vc = types.ModuleType("vc")
    fake_vc_vol = types.ModuleType("vc.volume")
    fake_vc_vol.NormalSampler = _CompactNativeSampler
    fake_vc.volume = fake_vc_vol
    monkeypatch.setitem(sys.modules, "vc", fake_vc)
    monkeypatch.setitem(sys.modules, "vc.volume", fake_vc_vol)

    pts = np.array([[[3.5, 3.0, 3.0]]])
    field = OrientedField(remote_root, pts, pts)
    assert len(seen) == 1
    assert seen[0]["version"] == 3
    assert seen[0]["groups"]["sd0"]["zarr"] == "https://example.invalid/scroll/compact_v3.zarr/sd0/0"
    direction, magnitude, supported = field.vector(pts, np.array([[[1.0, 0.0, 0.0]]]))
    assert supported.tolist() == [[True]]
    np.testing.assert_allclose(direction[0, 0], [1.0, 0.0, 0.0], atol=1e-6)
    assert magnitude[0, 0] == pytest.approx(0.025)


def test_local_sidecar_with_remote_auxiliary_group_passes_cache_and_redacts_native_error(tmp_path, monkeypatch):
    import sys
    import types
    from lasagna.oriented_winding_flow import OrientedField

    sidecar_dir = tmp_path / "mixed_sidecar"
    sidecar_dir.mkdir()
    groups = {}
    for name, value in (("grad_mag", 100), ("nx", 255), ("ny", 128)):
        arr_dir = sidecar_dir / f"{name}.zarr"
        ZarrWriter.create(arr_dir, shape=(8, 8, 8), chunks=(4, 4, 4), dtype="|u1", compressor=None)[:] = np.full(
            (8, 8, 8), value, dtype=np.uint8)
        groups[name] = {"zarr": arr_dir.name, "scaledown": 0, "channels": [name]}
    secret_url = "https://user:secret@example.invalid/cos.zarr?token=TOPSECRET"
    groups["cos"] = {"zarr": secret_url, "scaledown": 0, "channels": ["cos"]}
    manifest = sidecar_dir / "field.lasagna.json"
    manifest.write_text(json.dumps({
        "version": 2,
        "source_to_base": 1.0,
        "base_shape_zyx": [8, 8, 8],
        "grad_mag_encode_scale": 1000.0,
        "grad_mag_factor": 0.25,
        "groups": groups,
    }))

    seen_cache_roots = []

    class _AcceptingNativeSampler:
        def __init__(self, loc, cache_root="", normal_source="lasagna"):
            if not cache_root or not Path(cache_root).is_dir():
                raise RuntimeError(f"Remote Lasagna group requires a remote cache directory: {secret_url}")
            seen_cache_roots.append(cache_root)

        def sample(self, pts, threads=1):
            return np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(pts), 1)), np.ones(len(pts), dtype=bool)

    fake_vc = types.ModuleType("vc")
    fake_vc_vol = types.ModuleType("vc.volume")
    fake_vc_vol.NormalSampler = _AcceptingNativeSampler
    fake_vc.volume = fake_vc_vol
    monkeypatch.setitem(sys.modules, "vc", fake_vc)
    monkeypatch.setitem(sys.modules, "vc.volume", fake_vc_vol)

    pts = np.array([[[3.5, 3.0, 3.0]]])
    field = OrientedField(manifest, pts, pts)
    assert field._remote is True
    assert len(seen_cache_roots) == 1
    assert Path(seen_cache_roots[0]).is_dir()

    class _FailingNativeSampler:
        def __init__(self, loc, cache_root="", normal_source="lasagna"):
            raise RuntimeError(f"Cannot fetch auxiliary group: {secret_url}")

    fake_vc_vol.NormalSampler = _FailingNativeSampler
    with pytest.raises(ValueError) as err:
        OrientedField(manifest, pts, pts)
    assert str(err.value) == "Cannot read remote Lasagna winding field (RuntimeError)"
    assert "TOPSECRET" not in str(err.value)
    assert "example.invalid" not in str(err.value)
