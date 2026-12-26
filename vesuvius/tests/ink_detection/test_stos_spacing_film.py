from __future__ import annotations

import numpy as np
import torch

from tests.ink_detection.test_stos_infer import _ArrayVolume
from vesuvius.ink_detection.stos.data import ScrollSpec, crop_spacing_V
from vesuvius.ink_detection.stos.infer import infer_bbox
from vesuvius.ink_detection.stos.model import ink_loss, sample_field_batch, stos, stos_config


def _film_grad(model: stos, spacing) -> float:
    ct = torch.rand(2, 32, 32, 32, generator=torch.Generator().manual_seed(1))
    q, y, w = torch.rand(2, 50, 3) * 24, torch.rand(2, 50) > 0.5, torch.ones(2, 50) / 100
    model.zero_grad()
    feats = sample_field_batch(model(ct, torch.ones_like(ct, dtype=torch.bool), spacing), q, 4)
    ink_loss(model.ink, feats.flatten(0, 1), y.flatten(0, 1), w.flatten(0, 1)).backward()
    return sum(float(p.grad.abs().sum()) for n, p in model.named_parameters() if n.endswith("film.2.weight"))


def test_level_zero_output_is_unchanged_and_level_two_reaches_the_film() -> None:
    torch.manual_seed(0)
    model = stos(stos_config(widths=(4, 4, 8, 8, 8, 8), field_width=8, ink_head="linear", view_side=32)).eval()
    volume = _ArrayVolume(np.random.default_rng(3).integers(40, 220, size=(32, 32, 32), dtype=np.uint8))
    kw = dict(batch_size=1, step=16, device=torch.device("cpu"), use_autocast=False, output_stride=4)
    default = infer_bbox(model, volume, (0, 0, 0, 32, 32, 32), **kw)
    level_zero = infer_bbox(model, volume, (0, 0, 0, 32, 32, 32), spacing=2.0**0, **kw)
    np.testing.assert_array_equal(default, level_zero)
    specs = [ScrollSpec(name="s", volume="v", labels="l", resolution=2)]
    assert _film_grad(model, None) == 0.0  # what train.py fed before: the layer cannot learn
    assert _film_grad(model, crop_spacing_V(specs, [0, 0], torch.device("cpu"))) > 0.0
