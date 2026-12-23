"""Air as background: mask rule, loss weighting and training wiring."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from vesuvius.neural_tracing.winding_models.atlas_surface.air_labels import (
    MIN_VOXELS,
    R_KEEP,
    R_SOLID,
    air_background_loss,
    air_mask,
    grey_levels,
)

LEVELS = torch.tensor([50.0, 120.0])


def _slab_crop(s: int = 48):
    """Papyrus below z=16, air above; no fibre and no label anywhere."""
    ct = torch.full((s, s, s), 50, dtype=torch.uint8)
    ct[:16] = 120
    return ct.cuda(), torch.zeros((s, s, s), dtype=torch.uint8).cuda(), torch.zeros((s, s, s), dtype=torch.bool).cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="vc_reader distance transform needs CUDA")
def test_air_mask_keeps_its_distances_and_drops_small_or_unknown_air():
    ct, p, lab = _slab_crop()
    m = int(R_KEEP)
    air = air_mask(ct, p, LEVELS, lab)
    z = air.any(-1).any(-1).nonzero()[:, 0]
    assert 15 + R_SOLID < int(z.min()) <= 15 + R_SOLID + 3                # smoothing may add a little more distance
    assert int(z.max()) == 48 - m - 1 and not air[:, :m].any() and not air[:, :, -m:].any()

    # one fibre voxel, one label voxel and one bright voxel each clear a ball; AFV "missing" (255) counts as fibre
    grid = torch.stack(torch.meshgrid(*(torch.arange(48, device="cuda"),) * 3, indexing="ij")).float()
    for value in (32, 255):
        q = p.clone()
        q[32, 24, 24] = value
        gone = air & ~air_mask(ct, q, LEVELS, lab)
        d = (grid - torch.tensor([32.0, 24, 24], device="cuda").view(3, 1, 1, 1)).norm(dim=0)
        assert torch.equal(gone, air & (d <= R_KEEP))
    q = p.clone()
    q[32, 24, 24] = 24                                                     # P <= 0.1 is allowed
    assert torch.equal(air_mask(ct, q, LEVELS, lab), air)
    lab2 = lab.clone()
    lab2[32, 24, 24] = True
    assert not air_mask(ct, p, LEVELS, lab2)[30:35, 24, 24].any()
    ct2 = ct.clone()
    ct2[32, 24, 24] = 100
    assert not air_mask(ct2, p, LEVELS, lab)[30:35, 24, 24].any()

    small = torch.full_like(ct, 120)
    small[18:32, 18:32, 18:32] = 50                                        # leaves a core of under MIN_VOXELS voxels
    assert 0 < 8 ** 3 and (14 - 2 * int(R_SOLID)) ** 3 <= MIN_VOXELS + 12 and not air_mask(small, p, LEVELS, lab).any()
    assert not air_mask(torch.full_like(ct, 120), p, LEVELS, lab).any()    # solid papyrus
    assert not air_mask(ct, p, torch.tensor([float("nan")] * 2), lab).any()
    assert air_mask(torch.zeros_like(ct), p, LEVELS, lab)[24, 24, 24]      # masked-out scan area


def test_air_background_loss_weighs_voxels_and_never_outweighs_the_labels():
    logits = torch.zeros(2, 1, 8, 8, 8, requires_grad=True)
    air = torch.zeros(2, 8, 8, 8, dtype=torch.bool)
    air[0, :1] = True                                                      # 64 voxels in cube 0, none in cube 1
    ln2 = float(np.log(2.0))
    loss = air_background_loss(logits, air, torch.tensor([[1000.0], [1000.0]]), 0.15)
    assert float(loss) == pytest.approx(0.5 * 64 * ln2 * 0.15 / 1000.0, rel=1e-5)
    loss.backward()
    assert (logits.grad[0, 0][air[0]] > 0).all() and not logits.grad[0, 0][~air[0]].any() and not logits.grad[1].any()
    for labels in (0.0, 1.0):                                              # few or no labels: at most one full mean
        assert float(air_background_loss(logits, air, torch.full((2, 1), labels), 0.15)) == pytest.approx(0.5 * ln2)
    assert float(air_background_loss(logits, torch.zeros_like(air), torch.zeros(2, 1), 0.15)) == 0.0


def test_grey_levels_need_two_clear_peaks():
    x = np.arange(256)
    peak = lambda c, w, h: h * np.exp(-0.5 * ((x - c) / w) ** 2)
    assert grey_levels(peak(52, 5, 1.0) + peak(120, 14, 1.0)) == (52, 120)
    assert grey_levels(peak(129, 20, 1.0)) is None


def test_config_needs_afv_labels_for_air():
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import load_v9_config

    assert load_v9_config(None)["air_levels"] == {}                        # off by default
    with pytest.raises(ValueError, match="air_afv_dir"):
        load_v9_config(None, extra_defaults={"air_levels": {"a": [50, 120]}})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="vc_reader distance transform needs CUDA")
def test_training_step_pushes_band_and_fibres_down_in_air_only():
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import _V9TrainStepModule, load_v9_config

    cfg = load_v9_config(None, extra_defaults={"fiber_loss_weight": 0.25, "fiber_body_weight": 0.5})
    ct, p, _ = _slab_crop()
    code = torch.zeros((1, 48, 48, 48), dtype=torch.uint8, device="cuda")
    code[:, 14:18] = 1
    fib = torch.full((1, 6, 48, 48, 48), 255, dtype=torch.uint8)
    fib[:, 0, 14:16, 20:24] = 248
    band = torch.zeros(1, 1, 48, 48, 48, device="cuda", requires_grad=True)
    fiber = torch.zeros(1, 14, 48, 48, 48, device="cuda", requires_grad=True)
    batch = {"air_ct": ct[None].cpu(), "air_fiber_p": p[None].cpu(), "air_levels": LEVELS[None], "fiber_code": fib}
    loss, m = _V9TrainStepModule._air_loss(None, {"band": band, "fiber": fiber}, batch, code,
                                           torch.zeros_like(code), cfg)
    loss.backward()
    air = air_mask(ct, p, LEVELS, (code[0] == 1) | (fib[0, 0].cuda() != 255))
    assert air.any() and float(m["air_share"]) == pytest.approx(float(air.float().mean()))
    assert torch.equal(band.grad[0, 0] > 0, air)
    for c in range(14):
        assert torch.equal(fiber.grad[0, c] > 0, air if c in (0, 1, 12, 13) else torch.zeros_like(air)), c
