import os

import numpy as np
import pytest

from vc_tomography.omezarr import OmeZarrWriter, to_uint8


@pytest.mark.parametrize("compression,dtype", [("none", np.float32), ("zlib", np.float32), ("none", np.uint8),
                                               ("vc-delta3d", np.uint8)])
def test_roundtrip_any_slab_order(tmp_path, compression, dtype):
    if compression == "vc-delta3d":
        from vc_tomography import _core
        if not _core.delta3d_available():
            pytest.skip("built without vc-delta3d")
    rng = np.random.default_rng(0)
    vol = (rng.random((37, 45, 61)) * 200).astype(dtype)
    vol[:, :, :32] = 0                                     # empty chunks: must not be written
    w = OmeZarrWriter(str(tmp_path / "v.zarr"), vol.shape, dtype, chunks=(8, 16, 32), voxel_size_um=2.0,
                      origin_zyx=(10, 20, 30), levels=3, compression=compression)
    for z0, z1 in [(16, 30), (0, 5), (30, 37), (5, 16)]:   # out of order, unaligned slabs
        w.write(z0, vol[z0:z1])
    w.close()
    np.testing.assert_array_equal(w.read(0, 0, 37), vol)
    assert w.read(1, 0, w.level_shapes[1][0]).shape == (19, 23, 31)
    assert w.n_skipped > 0 and not os.path.exists(tmp_path / "v.zarr" / "0" / "0" / "0" / "0")
    if compression == "vc-delta3d":
        return  # zarr-python has no vc-delta3d codec registered
    zarr = pytest.importorskip("zarr")
    g = zarr.open_group(str(tmp_path / "v.zarr"), mode="r")
    np.testing.assert_array_equal(g["0"][:], vol)
    ms = g.attrs["multiscales"][0]
    assert ms["datasets"][0]["coordinateTransformations"][1]["translation"] == [20.0, 40.0, 60.0]
    assert len(ms["datasets"]) == 3


def test_to_uint8_window():
    np.testing.assert_array_equal(to_uint8(np.array([-1, -0.03, 0.145, 1.0], np.float32)), [0, 0, 255, 255])


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_pyramid_level_is_the_mean_of_the_voxels_inside(tmp_path, dtype):
    """level 1 voxel = the mean of its 2 x 2 x 2 block's voxels that lie in level 0 (an odd edge averages fewer),
    uint8 rounded half to even (vcr::zarr::writePyramidLevel)"""
    rng = np.random.default_rng(4)
    vol = (rng.random((9, 11, 13)) * 250).astype(dtype)
    w = OmeZarrWriter(str(tmp_path / "p.zarr"), vol.shape, dtype, chunks=(4, 4, 8), levels=2)
    w.write(0, vol)
    w.close()
    v = vol.astype(np.float64)
    want = np.zeros((5, 6, 7))
    for z in range(5):
        for y in range(6):
            for x in range(7):
                want[z, y, x] = v[2 * z:2 * z + 2, 2 * y:2 * y + 2, 2 * x:2 * x + 2].mean()
    got = w.read(1, 0, 5)
    if dtype == np.uint8:
        np.testing.assert_array_equal(got, np.rint(want).astype(np.uint8))
    else:
        np.testing.assert_allclose(got, want, rtol=1e-6)


@pytest.mark.parametrize("preset", ["fast", "slow", "delta"])
def test_delta3d_presets_round_trip(tmp_path, preset):
    vol = np.random.default_rng(5).integers(0, 255, (64, 64, 64), dtype=np.uint8)
    w = OmeZarrWriter(str(tmp_path / f"{preset}.zarr"), vol.shape, np.uint8, chunks=(32, 32, 32), levels=2,
                      compression="vc-delta3d", delta3d_preset=preset)
    w.write(0, vol)
    w.close()
    np.testing.assert_array_equal(w.read(0, 0, 64), vol)
    with pytest.raises((ValueError, RuntimeError), match="predictor"):
        OmeZarrWriter(str(tmp_path / "bad.zarr"), vol.shape, np.uint8, chunks=(32, 32, 32), compression="vc-delta3d",
                      delta3d_preset="fastest")


def _chunk_files(root):
    """{relative path: bytes} of a store's chunk files (not its metadata, not the parts' records)"""
    out = {}
    for dirpath, _, names in os.walk(root):
        for n in names:
            rel = os.path.relpath(os.path.join(dirpath, n), root)
            if not n.startswith(".") and not rel.startswith("vc_tomography_parts"):
                with open(os.path.join(dirpath, n), "rb") as f:
                    out[rel] = f.read()
    return out


@pytest.mark.parametrize("compression,dtype", [("none", np.float32), ("vc-delta3d", np.uint8)])
def test_a_volume_written_in_parts_is_the_volume_written_whole(tmp_path, compression, dtype):
    """parts written into stores of their own (as on machines of their own), copied over each other and assembled:
    the same chunk files, byte for byte, as one writer's, and the same multiscales"""
    import json
    import shutil
    from vc_tomography import _core
    from vc_tomography.omezarr import assemble_parts
    if compression == "vc-delta3d" and not _core.delta3d_available():
        pytest.skip("built without vc-delta3d")
    rng = np.random.default_rng(7)
    vol = (rng.random((45, 21, 27)) * 200).astype(dtype)
    vol[:, :, :8] = 0                                       # empty chunks
    opts = dict(chunks=(4, 8, 8), voxel_size_um=2.0, origin_zyx=(100, 3, 5), levels=4, compression=compression,
                attrs={"vc_tomography_calibration": {"geometry": "g"}})
    whole = OmeZarrWriter(str(tmp_path / "whole.zarr"), vol.shape, dtype, name="v.zarr", **opts)
    whole.write(0, vol)
    whole.close()
    merged = tmp_path / "merged" / "v.zarr"
    for k, (z0, z1) in enumerate([(12, 36), (0, 12), (36, 45)]):   # (not on level 1's z-chunks of 8 slices)
        part = tmp_path / f"part{k}" / "v.zarr"
        w = OmeZarrWriter(str(part), vol.shape, dtype, part=(z0, z1),
                          **{**opts, "attrs": {**opts["attrs"], "vc_tomography": {"z": [z0, z1], "run": k}}})
        with pytest.raises(Exception, match="outside the part"):
            w.write(0 if z0 else z1, vol[:1])
        w.write(z0, vol[z0:z1])
        w.close()
        assert not (part / ".zattrs").exists()             # (a reader finds no volume before it is assembled)
        shutil.copytree(part, merged, dirs_exist_ok=True)
    assert assemble_parts(str(merged), plan_only=True)["first_shared_level"] == 1
    said = assemble_parts(str(merged))
    assert said["parts"] == [(0, 12), (12, 36), (36, 45)] and said["gaps"] == [] and said["chunks_written"] > 0
    assert _chunk_files(merged) == _chunk_files(tmp_path / "whole.zarr")
    got, want = (json.loads((p / ".zattrs").read_text()) for p in (merged, tmp_path / "whole.zarr"))
    assert got["multiscales"] == want["multiscales"] and got["vc_tomography_calibration"] == {"geometry": "g"}
    assert [p["z"] for p in got["vc_tomography_parts"]] == [[0, 12], [12, 36], [36, 45]]
    assert [p["vc_tomography"]["run"] for p in got["vc_tomography_parts"]] == [1, 0, 2]


def test_parts_must_be_of_one_volume_and_cover_it(tmp_path):
    from vc_tomography.omezarr import assemble_parts
    vol = np.ones((16, 8, 8), np.uint8)
    with pytest.raises(Exception, match="z-chunk"):
        OmeZarrWriter(str(tmp_path / "x.zarr"), vol.shape, np.uint8, chunks=(4, 8, 8), part=(2, 8))
    root = str(tmp_path / "v.zarr")
    for (z0, z1), window in [((0, 4), [0, 1]), ((8, 16), [0, 1])]:
        w = OmeZarrWriter(root, vol.shape, np.uint8, chunks=(4, 8, 8), levels=2, part=(z0, z1), attrs={"window": window})
        w.write(z0, vol[z0:z1])
        w.close()
    with pytest.raises(Exception, match=r"no part holds slices \[4, 8\)"):
        assemble_parts(root)
    w = OmeZarrWriter(root, vol.shape, np.uint8, chunks=(4, 8, 8), levels=2, part=(4, 8), attrs={"window": [0, 2]})
    w.write(4, vol[4:8])
    w.close()
    with pytest.raises(Exception, match="not of one volume"):
        assemble_parts(root)
