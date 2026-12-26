from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vesuvius.ink_detection.inference import infer, resident


def test_explicit_zero_loader_threads_disables_automatic_loader():
    args = infer.parse_args(["v", "m", "out.tif", "--loader-threads", "0"])
    assert args.loader_threads == 0
    assert not args.auto_loader


@pytest.mark.parametrize("axis", [0, 2])
def test_occupancy_reduces_the_input_directly(axis):
    a = np.zeros((3, 5, 6), dtype=np.uint8)
    a[1, 3, 4] = 255
    volume = np.moveaxis(a, 0, axis)
    np.testing.assert_array_equal(infer.compute_nonempty_mask_from_lowres_array(volume),
                                  (volume != 0).any(axis=axis))


def test_encode_only_after_final_contribution():
    output = np.zeros((2, 4), dtype=np.uint8)
    weights = np.array([[1, 0], [1e-8, .25]], dtype=np.float32)
    acc = infer.ChunkAccumulator(
        shape=output.shape, chunk_shape=(2, 2), prob_sum_store=output,
        weight_sum_store=None, contribution_counts={infer.ChunkKey(0, 0): 2, infer.ChunkKey(0, 1): 1},
    )
    acc.add_tile(y0=0, x0=0, tile=np.full((2, 2), .1, np.float32), tile_weights=weights)
    assert not output.any() and len(acc.buffers) == 1
    acc.skip_tile(y0=0, x0=2, valid_h=2, valid_w=2)
    acc.add_tile(y0=0, x0=0, tile=np.full((2, 2), .9, np.float32), tile_weights=weights)
    np.testing.assert_array_equal(output, [[127, 0, 0, 0], [0, 127, 0, 0]])
    assert not acc.buffers and not acc.seen_counts


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_robust_tables(device):
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 256, (8, 3, 16, 16), dtype=np.uint8)
    raw[0] = 0
    raw[1] = 47
    raw[2, :2] = 0
    raw[3].ravel()[:384] = 0
    raw[3].ravel()[384:] = 255
    raw[4, :, :15] = 0
    raw[5] %= 7
    actual, keep = resident._normalize(torch.from_numpy(raw).to(device), infer.normalize_flat_patch)
    expected = np.stack([infer.normalize_flat_patch(p, "tifxyz_robust") for p in raw])
    np.testing.assert_array_equal(actual[:, 0].cpu().numpy(), expected)
    np.testing.assert_array_equal(keep, raw.any(axis=(1, 2, 3)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("layers", [[1, 2, 3], [3, 2, 1]])
def test_resident_order_and_edges(monkeypatch, layers):
    reads = []

    class Volume(np.ndarray):
        chunks = (5, 16, 16)

        def __getitem__(self, key):
            if self.shape == (5, 37, 45) and isinstance(key, tuple) and len(key) == 3:
                reads.append(key[1].start)
            return super().__getitem__(key)

    volume = np.random.default_rng(3).integers(0, 256, (5, 37, 45), dtype=np.uint8).view(Volume)
    volume[:, :16, :16] = 0
    blocks = infer.iter_blocks(image_shape=(37, 45), patch_size=16, stride=8,
                               mask_lowres=None, occupancy_scale=(1, 1))
    weights = infer.compute_importance_map_2d(patch_size=(16, 16), mode="hann").numpy()
    sizes = []

    def model(x):
        sizes.append(len(x))
        return x[:, :, 0]

    config = SimpleNamespace(model=model, amp_dtype=torch.float16)
    monkeypatch.setattr(resident, "groups", lambda blocks, d, s, n:
                        (blocks[i:i+n] for i in range(0, len(blocks), n)))
    reads.clear()
    actual = resident.predict(volume, layers, blocks, weights, config, torch.device("cuda"),
                              4, infer.normalize_flat_patch, infer.logits_to_probabilities)
    assert sizes[0] == 3
    assert reads == [0, 16, 32]
    sums = np.zeros((37, 45), np.float32)
    counts = np.zeros_like(sums)
    for b in blocks:
        region = np.s_[b.y0:b.y0 + 16, b.x0:b.x0 + 16]
        patch = np.asarray(volume)[layers][:, region[0], region[1]]
        if patch.any():
            norm = infer.normalize_flat_patch(patch, "tifxyz_robust")
            sums[region] += torch.tensor(norm[0], device="cuda").sigmoid().cpu().numpy() * weights
            counts[region] += weights
    np.divide(sums, counts, out=sums, where=counts > 1e-6)
    np.testing.assert_array_equal(actual, (sums.clip(0, 1) * 255).astype(np.uint8))


@pytest.mark.parametrize("direction", ["forward", "reverse"])
@pytest.mark.parametrize("budget", [1, 8192])
def test_small_budget_or_cuda_oom_uses_bounded_loader(monkeypatch, tmp_path, budget, direction):
    class Volume(np.ndarray):
        chunks = (3, 16, 16)

    volume = np.ones((3, 32, 32), dtype=np.uint8).view(Volume)
    monkeypatch.setattr(infer, "open_volume_root", lambda path: volume)
    monkeypatch.setattr(infer, "select_volume_level", lambda *a, **k: volume)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (8 << 30, 8 << 30))
    called = []

    def oom(*args):
        called.append(True)
        raise torch.OutOfMemoryError()

    def inspect_loader(**kw):
        assert isinstance(kw["loader"], infer.ThreadedBatchLoader)
        called.append("bounded")

    monkeypatch.setattr(resident, "predict", oom)
    monkeypatch.setattr(infer, "run_block_inference", inspect_loader)
    monkeypatch.setattr(infer, "write_output_tiff", lambda *args: None)
    args = infer.parse_args(["v", "m", "out.tif", "--gpus", "0", "--resident-mib", str(budget)])
    config = infer.ConfiguredModel(None, 16, 3, "tifxyz_robust", torch.float16)
    infer.infer_single_zarr(args=args, input_zarr="v", configured_model=config,
                           device=torch.device("cuda"), output_tiff=tmp_path / "out.tif",
                           layer_direction=direction)
    assert called == (["bounded"] if budget == 1 else [True, "bounded"])
