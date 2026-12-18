"""A trace on an Apple GPU (``--device mps``). MPS has no float64: the decision history (float64 in numpy) was moved to
the device before ``.float()``, and the sequence follower computes its history poses in float64, so a trace on MPS
stopped at the first decision."""
import copy

import numpy as np
import pytest
import torch

from model_fixtures import ct_volume
from vesuvius.neural_tracing.tracers.fibers.tracing.trace import FiberTracer, TraceParams

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs an Apple GPU (MPS)')


def _trace(model, tmp_path, device, n_commit):
    tracer = FiberTracer(copy.deepcopy(model).to(device), *ct_volume(tmp_path/device), model.cfg.fine,
                         model.cfg.n_history, TraceParams(n_commit=n_commit, max_len=4., confidence=0.), device=device)
    try:
        return tracer.trace(np.array([[24., 24., 24.], [24.3, 23.8, 24.1]]), np.array([[.3, .4, .8660254]]*2))
    finally:
        tracer.close()


def _same_trace_on_mps_and_cpu(model, tmp_path, n_commit):
    model = model.eval()
    cpu_paths, cpu_reasons = _trace(model, tmp_path, 'cpu', n_commit)
    mps_paths, mps_reasons = _trace(model, tmp_path, 'mps', n_commit)
    assert mps_reasons == cpu_reasons == ['max_len']*2
    for a, b in zip(cpu_paths, mps_paths):
        assert len(a) == len(b) > 1
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=0, atol=1e-3)


def test_regression_follower_traces_on_mps_as_on_cpu(tmp_path):
    from test_crop_transformer import small
    _same_trace_on_mps_and_cpu(small(), tmp_path, n_commit=2)


def test_sequence_follower_traces_on_mps_as_on_cpu(tmp_path):
    from test_sequence import small_model
    _same_trace_on_mps_and_cpu(small_model(), tmp_path, n_commit=1)
