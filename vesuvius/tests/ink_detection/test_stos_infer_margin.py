import numpy as np
import torch

from vesuvius.ink_detection.stos import infer
from vesuvius.ink_detection.stos.model import stos, stos_config


class ArrayVolume:
    def __init__(self, a):
        self.a, self.shape, self.dtype = a, a.shape, a.dtype

    def read_regions(self, regions, out):
        for (st, sz), o in zip(regions, out):
            o[...] = self.a[tuple(slice(s, s + n) for s, n in zip(st, sz))]


def test_margin_removes_the_face_effect():
    torch.manual_seed(0)
    model = stos(stos_config(widths=(4, 4, 8, 8, 8, 8), field_width=8, ink_head="linear", view_side=32)).eval()
    vol = ArrayVolume(np.random.default_rng(0).integers(0, 256, (96, 96, 96), dtype=np.uint8))
    run = lambda box, **kw: infer.infer_bbox(model, vol, box, batch_size=4, step=16, device=torch.device("cpu"),
                                             use_autocast=False, output_stride=4, **kw).astype(np.float64)
    ref = run((0, 0, 0, 96, 96, 96))[4:20, 4:20, 4:20]
    plain, margin = run((16, 16, 16, 80, 80, 80)), run((16, 16, 16, 80, 80, 80), margin=4)
    assert plain.shape == margin.shape == ref.shape
    assert np.abs(margin - ref).mean() < 0.5 * np.abs(plain - ref).mean()
