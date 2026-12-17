"""The explicit release and CUDA reconstructor destruction free the calling thread's median scratch."""
import gc
import json

import numpy as np

import vc_tomography
from vc_tomography import _core
from vc_tomography.recon import HelicalRecon

from helpers import cuda_only
from test_reconstruct_scans_side_by_side import _geometry, acquisition  # noqa: F401 (a fixture)


def fill_scratch():
    vc_tomography.release_device_scratch()
    frames = np.ones((2, 64, 64), np.float32)
    result = vc_tomography.apply_filters(frames, [{"type": "median", "radius": 1}], 0, device="cuda")
    np.testing.assert_array_equal(result, frames)
    assert _core._median_scratch_bytes() == frames.nbytes


@cuda_only
def test_release_device_scratch():
    for _ in range(2):
        fill_scratch()
        vc_tomography.release_device_scratch()
        assert _core._median_scratch_bytes() == 0


@cuda_only
def test_a_reconstructors_end_releases_it(tmp_path, acquisition):  # noqa: F811
    root, masters, n = acquisition
    path = tmp_path / "geometry.json"
    path.write_text(json.dumps(_geometry(masters, n), default=float))

    def reconstruct():
        r = HelicalRecon(root / "projections", cache_dir=str(tmp_path / "cache"), device="cuda",
                         params=dict(geometry=str(path), sharpness_weighting="off"), log=lambda *a: None)
        h = (r.lo + r.hi) // 2
        assert np.isfinite(r.reconstruct_heights(h, h + 1)).all()
        del r
        gc.collect()                                   # (HelicalRecon holds a reference cycle)

    fill_scratch()
    reconstruct()
    assert _core._median_scratch_bytes() == 0
