import pytest

import vc_tomography


@pytest.fixture(scope="session", autouse=True)
def isolate_projection_cache():
    """Keep local HTTP fixtures and subprocesses independent of real scan caches."""
    with pytest.MonkeyPatch.context() as env:
        for option in ("PROJECTION_CACHE", "CACHE_OFFLINE", "CACHE_MAX_BYTES", "CACHE_MIN_FREE_BYTES"):
            env.delenv("VC_TOMOGRAPHY_" + option, raising=False)
        yield


@pytest.fixture(params=vc_tomography.devices())
def device(request):
    """Each device this build can use: "cpu", and "cuda" when a GPU is usable."""
    return request.param
