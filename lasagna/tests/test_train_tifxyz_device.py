"""train_tifxyz without CUDA: picks cuda, else mps, else cpu when --device is not given,
derives its labels with vc_reader's EDT when the masks are not on CUDA (CuPy needs CUDA),
and gets the same targets on MPS as on the CPU."""
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from scipy.ndimage import distance_transform_edt

LASAGNA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LASAGNA_ROOT))

import tifxyz_labels as L  # noqa: E402
import train_tifxyz as T  # noqa: E402

needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


@pytest.mark.parametrize(
    "cuda, mps, expected",
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_default_device_order(cuda, mps, expected):
    with mock.patch.object(torch.cuda, "is_available", return_value=cuda), \
         mock.patch.object(torch.backends.mps, "is_available", return_value=mps):
        assert T.default_device() == expected


def _main_device(argv, cuda=False, mps=True):
    """The device main() hands to train()."""
    args = ["train_tifxyz.py", "--config", "c.json"] + argv
    with mock.patch.object(torch.cuda, "is_available", return_value=cuda), \
         mock.patch.object(torch.backends.mps, "is_available", return_value=mps), \
         mock.patch.object(T, "train") as train, \
         mock.patch.object(sys, "argv", args):
        T.main()
    return train.call_args.kwargs["device"]


def test_main_without_device_uses_mps():
    assert _main_device([]) == "mps"


def test_main_cpu_only_machine_stays_on_cpu():
    assert _main_device([], mps=False) == "cpu"


def test_main_explicit_device_wins():
    assert _main_device(["--device", "cpu"]) == "cpu"


def _blob_mask(shape=(12, 14, 16), seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(shape, generator=g) > 0.2).to(torch.uint8)


def test_edt_without_cuda_matches_scipy():
    m = _blob_mask()
    ref = distance_transform_edt(m.numpy())
    dt = L.edt_torch(m)
    assert dt.dtype == torch.float32 and dt.device.type == "cpu"
    np.testing.assert_allclose(dt.numpy(), ref, atol=1e-6)


def test_edt_with_indices_without_cuda_matches_scipy():
    m = _blob_mask(seed=1)
    ref_dt, ref_idx = distance_transform_edt(m.numpy(), return_indices=True)
    dt, idx = L.edt_torch_with_indices(m)
    assert dt.dtype == torch.float32 and idx.dtype == torch.int64
    assert idx.shape == (3, *m.shape)
    np.testing.assert_allclose(dt.numpy(), ref_dt, atol=1e-6)
    # Every index points at a background voxel at exactly that distance.
    zyx = np.indices(m.shape)
    d_from_idx = np.sqrt(((idx.numpy() - zyx) ** 2).sum(0))
    np.testing.assert_allclose(d_from_idx, ref_dt, atol=1e-6)
    assert (m.numpy()[tuple(idx.numpy())] == 0).all()


@needs_mps
def test_edt_results_stay_on_mps():
    m = _blob_mask(seed=2)
    dt, idx = L.edt_torch_with_indices(m.to("mps"))
    assert dt.device.type == "mps" and idx.device.type == "mps"
    np.testing.assert_allclose(dt.cpu().numpy(), L.edt_torch(m).numpy(), atol=0)


def _plane_batch(Z=32, Y=32, X=32, planes=(8, 16, 24)):
    """One collated sample with three parallel z-planes in one chain (normals along z)."""
    masks = torch.zeros(len(planes), Z, Y, X)
    for i, z in enumerate(planes):
        masks[i, z] = 1.0
    nv = (masks.sum(0) > 0).float()
    # Structure-tensor moments n n^T for n = (z=1, y=0, x=0) on the surface voxels.
    tm = torch.zeros(6, Z, Y, X)
    tm[0] = nv
    return {
        "image": torch.rand(1, 1, Z, Y, X),
        "surface_masks": [masks],
        "surface_chain_info": [[{"chain": 0, "pos": i} for i in range(len(planes))]],
        "tensor_moments": tm.unsqueeze(0),
        "normals_valid": nv[None, None],
    }


def test_compute_batch_targets_runs_without_cuda():
    out = T.compute_batch_targets(_plane_batch(), torch.device("cpu"))
    targets, validity = out[0], out[1]
    assert targets.shape == (1, 8, 32, 32, 32) and torch.isfinite(targets).all()
    assert validity.sum() > 0


@needs_mps
def test_compute_batch_targets_mps_matches_cpu():
    batch = _plane_batch()
    cpu = T.compute_batch_targets(batch, torch.device("cpu"))
    mps = T.compute_batch_targets(batch, torch.device("mps"))
    for a, b in zip(cpu[:5], mps[:5]):
        assert b.device.type == "mps"
        torch.testing.assert_close(b.cpu().float(), a.float(), atol=1e-4, rtol=1e-4)


def _add_flat_cages(batch, planes=(8, 16, 24), step=8):
    """Cage control grids for the z-planes: 5x5 points every 8 voxels, normals along z."""
    Z, Y, X = batch["image"].shape[2:]
    yy, xx = torch.meshgrid(torch.arange(Y, dtype=torch.float32),
                            torch.arange(X, dtype=torch.float32), indexing="ij")
    pos, nrm, rc, rcw = [], [], [], []
    for z in planes:
        gy, gx = torch.meshgrid(torch.arange(0, Y + 1, step, dtype=torch.float32),
                                torch.arange(0, X + 1, step, dtype=torch.float32), indexing="ij")
        pos.append(torch.stack([torch.full_like(gy, z), gy, gx], -1))
        nrm.append(torch.tensor([1.0, 0.0, 0.0]).expand(*gy.shape, 3).clone())
        r = torch.zeros(2, Z, Y, X)
        r[0, z], r[1, z] = yy / step, xx / step
        w = torch.zeros(Z, Y, X)
        w[z] = 1.0
        rc.append(r)
        rcw.append(w)
    batch.update(cage_ctrl_pos=[pos], cage_ctrl_normals=[nrm],
                 cage_grid_rc=[rc], cage_grid_rc_w=[rcw])
    return batch


def _deform(device, autocast):
    torch.manual_seed(0)
    batch = _add_flat_cages(_plane_batch())
    out = T.compute_batch_targets(batch, torch.device(device))
    targets, validity = out[0], out[1]
    dts, bfrac, blo, bhi = out[8:12]
    # The prediction sees every surface one voxel deeper, so the cage has something to fix.
    pred = torch.roll(targets[:, 0:2], shifts=1, dims=2)
    with torch.amp.autocast(device, dtype=torch.bfloat16, enabled=autocast):
        return T._cage_deform_inner_loop(
            pred_cos_gm=pred, targets=targets, validity=validity, batch=batch,
            dts_batch=dts, n_iters=3, inner_lr=10.0, max_frac=0.3,
            bracket_frac=bfrac, bracket_lo=blo, bracket_hi=bhi,
        )


def test_cage_deform_runs_without_cuda():
    warped_cg, warped_v, ratio = _deform("cpu", autocast=False)
    assert warped_cg.dtype == torch.float32 and torch.isfinite(warped_cg).all()
    assert ratio < 1.0  # the cage moved the targets towards the prediction


@needs_mps
def test_cage_deform_under_mps_autocast_matches_cpu_fp32():
    cpu = _deform("cpu", autocast=False)
    mps = _deform("mps", autocast=True)
    assert mps[0].dtype == torch.float32
    torch.testing.assert_close(mps[0].cpu(), cpu[0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mps[1].cpu(), cpu[1])
    assert abs(mps[2] - cpu[2]) < 1e-4


class _SynthDataset(torch.utils.data.Dataset):
    """TifxyzLasagnaDataset stand-in: three flat surfaces per 32^3 patch, with cage grids."""

    scale_aug_prob = 0.0
    scale_aug_factor = 2
    volume_groups = {}

    def __init__(self, config, **kwargs):
        self.P = int(config["patch_size"])

    def __len__(self):
        return 12

    def __getitem__(self, i):
        P = self.P
        planes = (P // 4 + i % 3, P // 2, 3 * P // 4 - i % 2)
        b = _add_flat_cages(_plane_batch(P, P, P, planes), planes, step=P // 4)
        img = torch.rand(1, P, P, P, generator=torch.Generator().manual_seed(i)) * 0.2
        for z in planes:
            img[0, z] += 0.8
        return {
            "image": img, "tensor_moments": b["tensor_moments"][0],
            "normals_valid": b["normals_valid"][0], "padding_mask": torch.ones(1, P, P, P),
            "num_surfaces": len(planes), "surface_masks": b["surface_masks"][0],
            "surface_chain_info": b["surface_chain_info"][0],
            "patch_info": {"dataset_name": "synth", "patch_idx": i},
            **{k: b[k][0] for k in ("cage_ctrl_pos", "cage_ctrl_normals",
                                    "cage_grid_rc", "cage_grid_rc_w")},
        }


@pytest.mark.parametrize("device, precision", [
    ("cpu", "fp32"),
    pytest.param("mps", "bf16", marks=needs_mps),
])
def test_train_end_to_end_without_cuda(tmp_path, device, precision):
    """Two epochs on synthetic patches with in-process loading (--num-workers 0)."""
    cfg = tmp_path / "cfg.json"
    cfg.write_text("{}")
    with mock.patch.object(T, "TifxyzLasagnaDataset", _SynthDataset):
        T.train(config_path=str(cfg), log_dir=str(tmp_path / "runs"), run_name="t",
                epochs=2, batch_size=1, patch_size=32, num_workers=0, device=device,
                precision=precision, deform_inner_iters=2, himag_filter=False)
    (run_dir,) = (tmp_path / "runs").iterdir()
    ckpts = list(run_dir.glob("*.pt"))
    assert ckpts, list(run_dir.iterdir())
