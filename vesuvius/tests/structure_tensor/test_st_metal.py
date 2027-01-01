"""Tests for vesuvius.structure_tensor.st_metal on Apple MPS."""

import importlib.util
import os
from pathlib import Path
import pytest
import torch

try:
    from vesuvius.structure_tensor.st_metal import compute_eigenvectors_metal, st_metal_available
except ImportError:
    _st_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "vesuvius"
        / "structure_tensor"
        / "st_metal.py"
    )
    _spec = importlib.util.spec_from_file_location("st_metal", _st_path)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    compute_eigenvectors_metal = _mod.compute_eigenvectors_metal
    st_metal_available = _mod.st_metal_available

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS device not available",
)


def test_constant_diagonal_block_mps():
    dz, dy, dx = 4, 4, 4
    block = torch.zeros((6, dz, dy, dx), dtype=torch.float32, device="mps")
    block[0].fill_(3.0)  # Jzz
    block[3].fill_(2.0)  # Jyy
    block[5].fill_(1.0)  # Jxx

    eigvals, eigvecs = compute_eigenvectors_metal(block)
    torch.mps.synchronize()
    assert eigvals.shape == (3, dz, dy, dx)
    assert eigvecs.shape == (9, dz, dy, dx)
    assert torch.allclose(eigvals[0].cpu(), torch.full((dz, dy, dx), 1.0), atol=1e-5)
    assert torch.allclose(eigvals[1].cpu(), torch.full((dz, dy, dx), 2.0), atol=1e-5)
    assert torch.allclose(eigvals[2].cpu(), torch.full((dz, dy, dx), 3.0), atol=1e-5)

    v = eigvecs.cpu().view(3, 3, dz, dy, dx)
    comps = torch.argmax(v.abs(), dim=1)
    assert torch.all(comps[0] == 2)
    assert torch.all(comps[1] == 1)
    assert torch.all(comps[2] == 0)


def test_handles_zeros_nans_infs_and_repeated_eigenvalues():
    torch.manual_seed(0)
    mats = [torch.zeros((3, 3))]
    m_nan = torch.eye(3)
    m_nan[0, 1] = float("nan")
    m_nan[1, 0] = float("inf")
    mats.append(m_nan)
    for eigs in ([5.0, 5.0, 5.0], [2.0, 2.0, 1.0], [3.0, 1.0, 1.0]):
        Q, _ = torch.linalg.qr(torch.randn(3, 3))
        mats.append(Q @ torch.diag(torch.tensor(eigs)) @ Q.T)
    M = torch.stack(mats, dim=0)
    K = M.shape[0]
    block = torch.stack(
        [M[:, 0, 0], M[:, 0, 1], M[:, 0, 2], M[:, 1, 1], M[:, 1, 2], M[:, 2, 2]],
        dim=0,
    ).view(6, 1, 1, K)

    w, v = compute_eigenvectors_metal(block.to("mps"))
    torch.mps.synchronize()
    assert torch.isfinite(w).all() and torch.isfinite(v).all()
    assert torch.all(w[:, 0, 0, 0] == 0.0)
    v_mat = v.cpu().view(3, 3, K).permute(2, 1, 0)[2:]
    ortho = (torch.bmm(v_mat.transpose(1, 2), v_mat) - torch.eye(3)).abs().max().item()
    assert ortho < 1e-4


def test_opt_out_env_var():
    block = torch.ones((6, 2, 2, 2), dtype=torch.float32, device="mps")
    prev = os.environ.get("VESUVIUS_ST_METAL")
    try:
        os.environ["VESUVIUS_ST_METAL"] = "0"
        assert not st_metal_available(block)
        os.environ["VESUVIUS_ST_METAL"] = "1"
        assert st_metal_available(block)
    finally:
        if prev is None:
            os.environ.pop("VESUVIUS_ST_METAL", None)
        else:
            os.environ["VESUVIUS_ST_METAL"] = prev
