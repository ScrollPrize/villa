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


def test_tile_starts_global_are_multiples_of_step_and_cover_the_interval():
    for start, stop in ((0, 10), (3, 30), (-5, 12), (17, 18)):
        starts = infer.tile_starts_global(start, stop, 7, 4)
        assert all(s % 4 == 0 for s in starts)
        covered = {c for s in starts for c in range(s, s + 7)}
        assert set(range(start, stop)) <= covered
        assert all(start - 7 < s < stop for s in starts)


def test_global_grid_makes_overlapping_boxes_agree():
    torch.manual_seed(0)
    model = stos(stos_config(widths=(4, 4, 8, 8, 8, 8), field_width=8, ink_head="linear", view_side=32)).eval()
    vol = ArrayVolume(np.random.default_rng(0).integers(1, 256, (112, 112, 112), dtype=np.uint8))
    run = lambda box, **kw: infer.infer_bbox(model, vol, box, batch_size=4, step=16, device=torch.device("cpu"),
                                             use_autocast=False, output_stride=4, **kw).astype(np.float64)
    a_box, b_box = (16, 16, 16, 80, 80, 80), (28, 28, 28, 92, 92, 92)
    overlap = lambda a, b: (a[3:, 3:, 3:], b[:13, :13, :13])
    plain = overlap(run(a_box), run(b_box))
    grid = overlap(run(a_box, global_grid=True), run(b_box, global_grid=True))
    assert np.abs(plain[0] - plain[1]).max() > 1e-3
    assert np.abs(grid[0] - grid[1]).max() < 1e-6
    assert np.array_equal(run(a_box), run(a_box, global_grid=False))
