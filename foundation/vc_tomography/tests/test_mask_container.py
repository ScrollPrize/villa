"""vc_tomography.mask_container: the placement of a binned preview's mask on the full-resolution grid (geom), the
container written for --reference_volume (write), and its check against ReferenceMask (verify), with whole and
half-voxel offsets; and a slab run of vc_tomography_reconstruct masked by a written container."""
import json

import numpy as np
import pytest
import tifffile

from vc_tomography import mask_container as mc

from test_reconstruct_tool import TOOL, _run, acquisition  # noqa: F401  (acquisition: the module's fixture)


def manifests(B, lo_s, hi_s, n_s, lo_b, hi_b, n_b, pixel_um=8.0):
    """the parts of a full-resolution and a bin-B preview manifest.json that geom reads"""
    def one(lo, hi, n, um):
        return {"doable_view_heights": [lo, hi], "calibration": {"fingerprint": f"fp{n}"},
                "provenance": {"reconstructor": {"grid_size": n}, "pixel_size_m": um * 1e-6, "resolved_rot_center": n / 2,
                               "geometry": {"sha256": "geo"}}}
    return one(lo_s, hi_s, n_s, pixel_um), one(lo_b, hi_b, n_b, B * pixel_um)


def test_geom_reproduces_known_placements():
    # PHerc1482 m7 (8.139 um, bin 8): full heights [999, 7250), grid 6467; preview [125, 904), grid 808
    g = mc.geom(*manifests(8, 999, 7250, 6467, 125, 904, 808, 8.139))
    assert (g["B"], g["tz"], g["txy"]) == (8, 4.5, 5.0)
    assert mc.binned_shape(g) == (779, 808, 808) and g["hi_s"] - g["lo_s"] == 6251
    assert g["v_um"] == pytest.approx(8.139) and (g["fp_s"], g["fp_b"]) == ("geo", "geo")
    assert (g["ifp_s"], g["ifp_b"]) == ("fp6467", "fp808")
    # half a voxel in xy as well (PHerc0125's placement): an even full grid, 8 n_b + 4 wide
    g = mc.geom(*manifests(8, 801, 6400, 5604, 100, 800, 700))
    assert (g["B"], g["tz"], g["txy"]) == (8, 2.5, 5.5)
    full, preview = manifests(8, 801, 6400, 5604, 100, 800, 700)
    preview["provenance"]["pixel_size_m"] *= 1.01
    with pytest.raises(AssertionError, match="not an integer bin"):
        mc.geom(full, preview)


def test_geom_reads_manifest_files(tmp_path):
    for name, m in zip(("full", "preview"), manifests(8, 801, 6400, 5604, 100, 800, 700)):
        (tmp_path / f"{name}.json").write_text(json.dumps(m))
    g = mc.geom(str(tmp_path / "full.json"), tmp_path / "preview.json")
    assert (g["tz"], g["txy"]) == (2.5, 5.5)


# (B, lo_s, hi_s, n_s, lo_b, hi_b, n_b) -> (tz, txy)
PLACEMENTS = {
    "half_xy_and_z": ((8, 41, 111, 116, 5, 14, 14), (2.5, 5.5)),      # PHerc0125's offsets
    "whole_xy": ((8, 39, 109, 115, 5, 14, 14), (4.5, 5.0)),           # PHerc1482 m7's
    "odd_bin": ((3, 29, 65, 41, 10, 22, 14), (2.0, 0.5)),            # whole z, half xy
    "beyond_the_grid": ((4, 37, 80, 60, 10, 22, 14), (4.5, 3.5)),     # the level ends before the grid: clamped
}


@pytest.mark.parametrize("case", list(PLACEMENTS))
def test_write_then_verify(tmp_path, case):
    shape, (tz, txy) = PLACEMENTS[case]
    g = mc.geom(*manifests(*shape))
    assert (g["tz"], g["txy"]) == (tz, txy)
    rng = np.random.default_rng(len(case))
    fin = rng.random(mc.binned_shape(g)) > 0.5                       # boundaries everywhere
    attrs = mc.write(str(tmp_path / "mask.zarr"), fin, g, provenance={"method": "test"})
    v = attrs["vc_mask"]
    assert v["method"] == "test" and v["full_shape"] == [shape[2] - shape[1], shape[3], shape[3]]
    assert v["level1_placement_full_voxels"]["offset_zyx"] == [tz, txy, txy] and v["kept_voxels_binned"] == int(fin.sum())
    assert not any((tmp_path / "mask.zarr" / "0").glob("[0-9]*"))   # level 0: metadata alone
    res = mc.verify(str(tmp_path / "mask.zarr"), fin, g, n_random=300)
    assert res["single_voxel_mismatches"] == 0 and res["blocks"] and all(b["mismatches"] == 0 for b in res["blocks"])
    # the check fails on a mask other than the one written
    with pytest.raises(AssertionError):
        mc.verify(str(tmp_path / "mask.zarr"), ~fin, g, n_random=300)
    # write replaces a container
    mc.write(str(tmp_path / "mask.zarr"), ~fin, g)
    mc.verify(str(tmp_path / "mask.zarr"), ~fin, g, n_random=50)


def test_intended_index_is_the_nearest_level_voxel():
    g = dict(B=8, tz=2.5, txy=5.0)
    # z: level voxel k centred at 8k + 2.5, so slices -1.5 .. 6.5 -> 0 (clamped below), 7 .. 14 -> 1;
    # y / x: centred at 8i + 5, the tie 9 to the lower one
    p = np.array([[0, 0, 0], [6, 9, 10], [7, 10, 9], [14, 17, 18], [15, 18, 17], [1000, 1000, 1000]])
    np.testing.assert_array_equal(mc.intended_index(p, g, (5, 6, 7)),
                                  [[0, 0, 0], [0, 0, 1], [1, 1, 0], [1, 1, 2], [2, 2, 1], [4, 5, 6]])


def test_smooth_keeps_the_mask_and_closes_it():
    pytest.importorskip("scipy")
    m = np.zeros((12, 40, 40), bool)
    m[2:10, 10:30, 10:30] = True
    m[4:8, 18:22, 18:22] = False                                      # a cavity: filled slice by slice
    m[6, 10:30, 20] = False                                           # a one-voxel cut: closed
    fin, stats = mc.smooth(m, close_r=2, dil=1)
    assert fin[m].all() and fin[4:8, 18:22, 18:22].all() and fin[6, 10:30, 20].all()
    assert not fin[:, :5].any() and stats["in_voxels"] == int(m.sum()) and stats["final_voxels"] == int(fin.sum())
    fin_zero, _ = mc.smooth(m, close_r=2, dil=1, z_edge="zero")
    assert fin_zero.shape == m.shape


@pytest.mark.skipif(TOOL is None, reason="vc_tomography_reconstruct is not built")
def test_a_slab_run_is_masked_at_the_intended_voxels(tmp_path, acquisition):
    """vc_tomography_reconstruct --reference_volume CONTAINER --reference_scale 1: a uint8 pixel is kept exactly where
    the nearest level-1 voxel of the container keeps it, for bins 4 (half-voxel z) and 3 (half-voxel xy)"""
    z0, z1, roi = 100, 104, (100, 164, 90, 150)
    args = ["--z", str(z0), str(z1), "--roi", *map(str, roi), "--chunk", "2", "--format", "tiff", "--u8_window", "0", "0.1"]
    _run(tmp_path, acquisition, *args, "--uint8_only", "--tag", "plain")
    full = json.loads((tmp_path / "plain" / "manifest.json").read_text())
    lo_s, hi_s = full["doable_view_heights"]
    N = full["provenance"]["reconstructor"]["grid_size"]
    plain = np.stack([tifffile.imread(tmp_path / "plain" / "uint8" / f"z{z:05d}.tif") for z in range(z0, z1)])
    zz, yy, xx = np.meshgrid(np.arange(z0, z1), np.arange(roi[2], roi[3]), np.arange(roi[0], roi[1]), indexing="ij")
    for B in (4, 3):
        lo_b = (lo_s + 1) // B
        n_b = N // B + 2
        if B % 2 and (N - 1 - B * (n_b - 1)) % 2 == 0:
            n_b += 1                                                   # (an odd bin: half a voxel in xy)
        preview = json.loads(json.dumps(full))
        preview["doable_view_heights"] = [lo_b, lo_b + (hi_s - lo_s) // B + 2]
        preview["provenance"]["reconstructor"]["grid_size"] = n_b
        preview["provenance"]["pixel_size_m"] *= B
        g = mc.geom(full, preview)
        assert g["B"] == B and (g["tz"] % 1 == 0.5 if B == 4 else g["txy"] % 1 == 0.5), g
        fin = np.random.default_rng(B).random(mc.binned_shape(g)) > 0.4
        out = tmp_path / f"mask{B}.zarr"
        mc.write(str(out), fin, g)
        mc.verify(str(out), fin, g, n_random=200)
        tag = f"masked{B}"
        _run(tmp_path, acquisition, *args, "--uint8_only", "--reference_volume", str(out), "--reference_scale", "1", "--tag", tag)
        masked = np.stack([tifffile.imread(tmp_path / tag / "uint8" / f"z{z:05d}.tif") for z in range(z0, z1)])
        k = mc.intended_index(np.stack([zz, yy, xx], -1), g, fin.shape)
        keep = fin[k[..., 0], k[..., 1], k[..., 2]]
        assert (keep & (plain != 0)).sum() > 100 and (~keep & (plain != 0)).sum() > 100     # both sides seen
        np.testing.assert_array_equal(masked, np.where(keep, plain, 0))
        assert json.loads((tmp_path / tag / "manifest.json").read_text())["reference_volume"]["level_shape"] == list(fin.shape)


def test_a_preview_of_another_geometry_is_refused(tmp_path):
    full, preview = manifests(8, 801, 6400, 5604, 100, 800, 700)
    preview["provenance"]["geometry"]["sha256"] = "other"
    g = mc.geom(full, preview)
    with pytest.raises(ValueError, match="geometry other"):
        mc.write(str(tmp_path / "mask.zarr"), np.ones(mc.binned_shape(g), bool), g)
