"""The tile loader's spawned workers must exit without the DataLoader's 5 s join timeout (macOS)."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.mark.skipif(sys.platform != "darwin", reason="the join timeout is only hit on macOS")
def test_tile_loader_workers_exit_without_the_join_timeout(monkeypatch):
    pytest.importorskip("torch")
    import inference

    for name, value in dict(workers=2, tile_size=64, size=64, stride=32, batch_size=2, num_parts=1, part_id=0).items():
        monkeypatch.setattr(inference.CFG, name, value)
    source = inference.LayersSource(np.full((128, 128, 4), 100, np.uint8))
    loader, _, _ = inference.create_inference_dataloader(source, None, False)
    batches = iter(loader)
    assert len(list(batches)) > 0
    started = time.perf_counter()
    del batches, loader
    # 5 s for each of the two workers without the fix.
    assert time.perf_counter() - started < 4.0
