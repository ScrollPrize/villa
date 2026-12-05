"""Exercise the actual predictor with a real local Zarr and known synthetic windings."""
import numpy as np
import pytest
from scipy import ndimage
from vc_reader.reader import ZarrWriter, create_group

from lasagna import offset_ct_snap as engine
from lasagna.tests import test_spatial_winding_vote as native_control
from lasagna.tests.test_winding_field_io import native_normal_sampler


def make_planar_field(root, native_shape, period):
    level = 4
    spacing = 2 ** level
    grid = tuple((size - 1) // spacing + 2 for size in native_shape)
    factor, encoding = .25, 1000
    group = create_group(root, version=3)
    group.attrs["lasagna"] = {
        "version": 3, "source_to_base": 1, "base_shape_zyx": list(native_shape),
        "validity_channel": "grad_mag", "grad_mag_factor": factor,
        "grad_mag_encode_scale": encoding,
        "groups": {"sd4": {"zarr": "sd4/4", "scaledown": level,
                           "channels": ["ny", "nx", "grad_mag"]}},
    }
    # The known normal is +Z. Its first two encoded components are zero.
    values = np.full((3, *grid), 128, dtype=np.uint8)
    values[2] = round(encoding / (period * factor))
    writer = ZarrWriter.create(root / "sd4/4", shape=values.shape, chunks=(3, 8, 8, 8),
                               dtype="uint8", version=3, compressor=None, skip_empty=False)
    writer[:] = values


@pytest.mark.parametrize("full", [False, True], ids=["explicit_field_default", "full"])
def test_field_predictor_preserves_the_known_adjacent_sheet(tmp_path, full):
    native_normal_sampler()
    start, fit, volume = native_control.PublicOffsetSurfaceIntegration.phantom(False)
    field = tmp_path / "planar_field.zarr"
    make_planar_field(field, volume.shape, float(fit[0, 0, 2] - start[0, 0, 2]))
    direction = 1 if np.median(engine.step_normal(start, 1.)[..., 2]) > 0 else -1
    result = engine.snap_offset_surface(
        start, fit, volume, np.zeros(3), direction, winding_field=field,
        allow_march_fallback=full, smooth_within_paper=full, repair_start_pockets=full)
    domain, live = result["domain"], result["state"] > 0
    assert result["accepted"] and domain.all() and live.all()
    xyz = np.asarray(result["xyz"], dtype=np.float32)
    np.testing.assert_allclose(xyz, fit, atol=.5, rtol=0.)
    # Independent checks on actual published vertices in this four-voxel grid.
    assert all(np.max(np.linalg.norm(np.diff(xyz, axis=axis), axis=-1)) <= 8. for axis in (0, 1))
    corners, right, down = xyz[:-1, :-1], xyz[:-1, 1:], xyz[1:, :-1]
    opposite = xyz[1:, 1:]
    assert np.all(np.cross(right - corners, down - corners)[..., 2] > 0.)
    assert np.all(np.cross(down - opposite, right - opposite)[..., 2] > 0.)
    ct = ndimage.map_coordinates(volume, xyz[..., ::-1].transpose(2, 0, 1),
                                 order=1, output=np.float64, prefilter=False)
    evidence = result["evidence"]
    assert np.all(ct > result["paper_threshold"])
    assert np.all(np.rint(ct) > evidence["native_material"]["paper_threshold_uint8"])
    geometry = evidence["mesh_integrity"]
    assert geometry["final_delivered"] == live.size
    assert geometry["edge_violations_after"] == geometry["face_violations_after"] == 0
    assert geometry["dark_after"] == 0
    observation = evidence["local_continuity"]["oriented_field_roundtrip"]
    assert observation["transported_start_anchors"] == live.size
    assert observation["supported_roundtrips"] == live.size
    if full:
        assert geometry["regional_registration"]["accepted_components"] == 0
    else:
        assert "regional_registration" not in geometry
