"""Local compact v3 stores resolve channel paths from the .zarr root."""
import numpy as np
import pytest
import torch
from vc_reader.reader import ZarrWriter, create_group

import fit_data
from lasagna_volume import ChannelGroup, LasagnaVolume


def _write_compact_fixture(root, *, sd1_shape=(1, 8, 8, 8), sd1_val=31, sd2_vals=(41, 140, 120)):
    create_group(root)
    sd1 = ChannelGroup("sd1/1", 1, ["cos"])
    sd2 = ChannelGroup("sd2/2", 2, ["grad_mag", "nx", "ny"])
    LasagnaVolume(
        path=root,
        version=3,
        base_shape_zyx=(16, 16, 16),
        groups={"sd1": sd1, "sd2": sd2},
        validity_channel="grad_mag",
    ).save()
    a1 = ZarrWriter.create(root / sd1.zarr_path, shape=sd1_shape, chunks=sd1_shape, dtype="uint8")
    a1[:] = np.full(sd1_shape, sd1_val, dtype=np.uint8)
    a2 = ZarrWriter.create(root / sd2.zarr_path, shape=(3, 4, 4, 4), chunks=(3, 4, 4, 4), dtype="uint8")
    buf = np.empty((3, 4, 4, 4), dtype=np.uint8)
    for idx, val in enumerate(sd2_vals):
        buf[idx] = val
    a2[:] = buf
    return sd1, sd2


def test_compact_local_readers_and_streaming_resolve_inside_store(tmp_path):
    root = tmp_path / "vol.zarr"
    sd1, sd2 = _write_compact_fixture(root)

    # Same-shaped sibling arrays beside vol.zarr must never be opened for a v3 store.
    bad1 = ZarrWriter.create(tmp_path / sd1.zarr_path, shape=(1, 8, 8, 8), chunks=(1, 8, 8, 8), dtype="uint8")
    bad1[:] = np.full((1, 8, 8, 8), 77, dtype=np.uint8)
    bad2 = ZarrWriter.create(tmp_path / sd2.zarr_path, shape=(3, 4, 4, 4), chunks=(3, 4, 4, 4), dtype="uint8")
    bad2[:] = np.full((3, 4, 4, 4), 88, dtype=np.uint8)

    vol = LasagnaVolume.load(root)
    for group in (sd1, sd2):
        source = fit_data.resolve_streaming_zarr_source(vol, group)
        assert not source.remote
        assert source.zarr_path == str((root / group.zarr_path).resolve())

    one, spacing = fit_data.load_single_channel(path=str(root), device=torch.device("cpu"), channel="cos")
    assert spacing == (2.0, 2.0, 2.0)
    assert torch.all(one == 31)

    dense = fit_data.load_3d(path=str(root), device=torch.device("cpu"), cuda_gridsample=False)
    assert torch.all(dense.cos == 31)
    assert torch.all(dense.grad_mag == 41)
    assert torch.all(dense.nx == 140)
    assert torch.all(dense.ny == 120)

    stream = fit_data.load_3d_streaming(path=str(root), device=torch.device("cpu"))
    assert set(stream.sparse_caches) == {"sd1", "sd2"}
    xs = torch.tensor([4.0, 8.0, 12.0], dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(xs, xs, xs, indexing="ij"), dim=-1)
    for cache in stream.sparse_caches.values():
        cache.prefetch(grid, stream.origin_fullres, stream._spacing_for(cache.channels[0]))
        cache.sync()
    out_d = dense.grid_sample_fullres(grid)
    out_s = stream.grid_sample_fullres(grid)
    for ch in ("cos", "grad_mag", "nx", "ny"):
        torch.testing.assert_close(getattr(out_s, ch), getattr(out_d, ch), atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("catalog", [True, False])
def test_compact_readers_reject_remote_cache(tmp_path, catalog):
    root = tmp_path / "vol.zarr"
    sd1, _ = _write_compact_fixture(root)
    if catalog:
        (tmp_path / "lasagna-remote.json").write_text(
            '{"manifest_file":"vol.zarr/.zattrs","artifact_url":"https://example.test/artifact"}'
        )
    else:
        (root / sd1.zarr_path / ".zattrs").write_text(
            '{"vc_reader":{"source_url":"https://example.test/artifact/vol.zarr/sd1/1"}}'
        )

    device = torch.device("cpu")
    with pytest.raises(ValueError, match="remote cache"):
        fit_data.load_single_channel(path=str(root), device=device, channel="cos")
    with pytest.raises(ValueError, match="remote cache"):
        fit_data.load_3d(path=str(root), device=device)
    with pytest.raises(ValueError, match="remote cache"):
        fit_data.load_3d_streaming(path=str(root), device=device)


def test_legacy_v2_manifest_still_resolves_beside_manifest(tmp_path):
    manifest = tmp_path / "vol.lasagna.json"
    cos = ChannelGroup("cos.ome.zarr/1", 1, ["cos"])
    gm = ChannelGroup("grad_mag.ome.zarr/2", 2, ["grad_mag"])
    nx = ChannelGroup("nx.ome.zarr/2", 2, ["nx"])
    ny = ChannelGroup("ny.ome.zarr/2", 2, ["ny"])
    LasagnaVolume(
        path=manifest,
        version=2,
        groups={"cos": cos, "grad_mag": gm, "nx": nx, "ny": ny},
    ).save()
    for group, shape, val in (
        (cos, (8, 8, 8), 29),
        (gm, (4, 4, 4), 53),
        (nx, (4, 4, 4), 130),
        (ny, (4, 4, 4), 125),
    ):
        arr = ZarrWriter.create(tmp_path / group.zarr_path, shape=shape, chunks=shape, dtype="uint8")
        arr[:] = np.full(shape, val, dtype=np.uint8)

    assert fit_data.get_preprocessed_params(str(manifest))["base_shape_zyx"] == (16, 16, 16)
    vol = LasagnaVolume.load(manifest)
    source = fit_data.resolve_streaming_zarr_source(vol, cos)
    assert not source.remote
    assert source.zarr_path == str((tmp_path / cos.zarr_path).resolve())

    one, _ = fit_data.load_single_channel(path=str(manifest), device=torch.device("cpu"), channel="cos")
    dense = fit_data.load_3d(path=str(manifest), device=torch.device("cpu"), cuda_gridsample=False)
    assert torch.all(one == 29) and torch.all(dense.cos == 29)
    assert torch.all(dense.grad_mag == 53)
    assert torch.all(dense.nx == 130)
    assert torch.all(dense.ny == 125)
