"""networks/denoising: the network's tiling, slabs and runs of slices, and its device. Needs PyTorch (`uv sync --extra
denoise`; skipped without it); on the host (and on CUDA or an Apple GPU where there is one), small sizes."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

try:
    import torch
    import torch.nn.functional as F
except ImportError as e:      # (not there, or another Python's build of it on the path)
    pytest.skip("PyTorch cannot be imported here: %s" % str(e).splitlines()[0], allow_module_level=True)

DENOISING = Path(__file__).resolve().parents[1] / "networks" / "denoising"


def load(name):
    spec = importlib.util.spec_from_file_location(name, DENOISING / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


n2i = load("noise2inverse")


def random_net(scales=2, width=4, seed=0):
    torch.manual_seed(seed)
    net = n2i.UNet3d(width, scales)
    torch.nn.init.normal_(net.out.weight, std=0.5)      # (a new network's last layer is 0: it gives its input back)
    net.amp = "bf16"
    return net.eval()


def test_new_network_gives_its_input_back():
    x = torch.randn(1, 1, 8, 16, 16)
    with torch.no_grad():
        assert torch.equal(n2i.UNet3d(4, 2)(x), x)


def test_tiles_agree_with_the_whole_volume_away_from_its_ends():
    # the halo (16) is wider than the network's reach, so a tile's kept part is what the whole volume gives
    net = random_net()
    v = torch.randn(8, 80, 72)
    with torch.no_grad():
        whole = net(v[None, None] * n2i.SCALE)[0, 0] / n2i.SCALE
    tiled = n2i.run_tiled(net, v, tile=32, halo=16)
    assert tiled.shape == v.shape
    assert float((whole - v).abs().max()) > 0.01        # the network does change its input
    np.testing.assert_allclose(tiled[:, 16:-16, 16:-16].numpy(), whole[:, 16:-16, 16:-16].numpy(), atol=1e-5)


def test_slab_is_run_tiled_in_the_window():
    net = random_net(seed=1)
    v = torch.randn(8, 80, 72) * 0.1
    lo, hi = -0.2, 0.3
    tiled = n2i.run_tiled(net, v, tile=32, halo=16).numpy()
    want = np.clip((tiled[2:6] - lo) / (hi - lo), 0, 1) * 255
    got = n2i.slab_to_uint8(net, v.numpy(), 2, 6, lo, hi, torch.device("cpu"), tile=32, halo=16)
    assert got.dtype == np.uint8 and got.shape == (4, 80, 72)
    assert np.abs(got.astype(np.float64) - want).max() <= 0.5 + 1e-3


@pytest.mark.parametrize("n", [64, 100, 112, 150])
def test_run_takes_each_slice_from_its_slab(n, monkeypatch):
    """slabs step by KEEP from the run's start; a slab gives its slices up to HALO_Z from its far end, the last slab
    (the run's last SLAB slices when the next does not fit) to the run's end"""
    S, K, H = n2i.SLAB, n2i.KEEP, n2i.HALO_Z
    calls = []

    def fake(net, vol, k0, k1, lo, hi, dev, **kw):      # slice k of a slab -> the run's index of it
        first = int(vol[0, 0, 0])
        calls.append((first, k0, k1))
        return np.full((k1 - k0, 1, 1), 0, np.uint8) + (first + np.arange(k0, k1, dtype=np.uint8))[:, None, None]

    monkeypatch.setattr(n2i, "slab_to_uint8", fake)
    vol = np.arange(n, dtype=np.float32)[:, None, None] * np.ones((1, 1, 1), np.float32)
    out = n2i.run_to_uint8(None, vol, 0, 1, None)
    assert np.array_equal(out[:, 0, 0], np.arange(n, dtype=np.uint8))        # every slice once, from its own index
    starts = [c[0] for c in calls]
    assert starts[0] == 0 and starts[-1] == n - S and all(b - a <= K for a, b in zip(starts, starts[1:]))
    for first, k0, k1 in calls[:-1]:
        assert first + k1 == first + S - H                                   # a slab that is not the last stops HALO_Z short
    with pytest.raises(ValueError):
        n2i.run_to_uint8(None, vol[: S - 1], 0, 1, None)


def test_saved_network_loads_with_its_size_and_the_first_models_layer_names(tmp_path):
    net = random_net(scales=3)
    x = torch.randn(1, 1, 8, 16, 16)
    with torch.no_grad():
        want = net(x)
    torch.save(dict(state=net.state_dict(), width=4, scales=3, amp="bf16"), tmp_path / "model.pt")
    loaded = n2i.load_net(tmp_path / "model.pt", torch.device("cpu"))
    assert loaded.amp == "bf16" and not loaded.training
    with torch.no_grad():
        assert torch.equal(loaded(x), want)
    # the first models: three scales under the names e1, e2, mid, d1, d2 and no `scales`
    old = {"enc.0": "e1", "enc.1": "e2", "enc.2": "mid", "dec.0": "d1", "dec.1": "d2"}
    state = {(old[k[:5]] + k[5:] if k[:5] in old else k): v for k, v in net.state_dict().items()}
    torch.save(dict(state=state, width=4), tmp_path / "old.pt")
    with torch.no_grad():
        assert torch.equal(n2i.load_net(tmp_path / "old.pt", torch.device("cpu"))(x), want)


def devices():
    """the devices the network can run on here: the CPU, and CUDA or an Apple GPU where there is one"""
    out = ["cpu"]
    if torch.cuda.is_available():
        out.append("cuda")
    if torch.backends.mps.is_available():
        out.append("mps")
    return out


def test_auto_device_is_cuda_then_an_apple_gpu_then_the_cpu(monkeypatch):
    for cuda, mps, want in ((True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
        assert n2i.pick_device("auto").type == want
    assert n2i.pick_device("cpu").type == "cpu"


def test_the_cpu_runs_in_single_precision():
    # (half precision on the CPU is many times slower; a GPU runs the precision the network was trained in)
    net = random_net()
    assert net.amp == "bf16"
    x = torch.randn(1, 1, 8, 16, 16)
    with torch.no_grad():
        want = net(x)
        with n2i.amp(torch.device("cpu"), n2i.AMP[net.amp]):
            got = net(x)
    assert got.dtype == torch.float32 and torch.equal(got, want)


def save_slab(path, seed, n=(8, 64, 64)):
    """a slab as reconstruct_block.py writes it: a sample and, in its halves, independent noise"""
    rng = np.random.default_rng(seed)
    sample = rng.normal(0, 0.05, n).astype(np.float32)
    even, odd = (sample + rng.normal(0, 0.02, n).astype(np.float32) for _ in range(2))
    np.savez(path, even=even, odd=odd, full=(even + odd) / 2, heights=np.arange(n[0]), roi=np.array([0, n[2], 0, n[1]]),
             filters="none", backprojector="test")


@pytest.mark.parametrize("dev", devices())
def test_train_and_apply_on_each_device(dev, tmp_path, monkeypatch):
    """train, apply and slices run on the device asked for (on a machine without CUDA they used to stop at the first
    line: the device was always `cuda`)"""
    save_slab(tmp_path / "a.npz", 0)
    save_slab(tmp_path / "t.npz", 1)

    def run(*args):
        monkeypatch.setattr("sys.argv", ["noise2inverse.py", *map(str, args)])
        n2i.main()

    run("train", "--slabs", tmp_path / "a.npz", "--out", tmp_path / "net", "--width", 4, "--scales", 2, "--patch", 16,
        "--patch_z", 8, "--batch", 2, "--minutes", 0.02, "--report", 10 ** 9, "--device", dev)
    saved = torch.load(tmp_path / "net" / "model.pt", map_location="cpu")
    assert saved["steps"] > 0 and all(torch.isfinite(v).all() for v in saved["state"].values())
    run("apply", "--model", tmp_path / "net" / "model.pt", "--block", tmp_path / "t.npz", "--out", tmp_path / "out.npz",
        "--device", dev)
    out = np.load(tmp_path / "out.npz")
    assert out["even"].shape == (8, 64, 64) and np.isfinite(out["full_direct"]).all()
    run("slices", "--model", tmp_path / "net" / "model.pt", "--block", tmp_path / "t.npz", "--out", tmp_path / "tif",
        "--name", "t", "--slices", 0, "--window", -0.2, 0.2, "--device", dev)
    assert (tmp_path / "tif" / "h+0000_t_uint8.tif").exists()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
def test_apple_gpu_agrees_with_the_cpu():
    # the GPU in the network's half precision (fp16 here) against the CPU in single precision
    net = random_net(seed=2)
    net.amp = "fp16"
    v = torch.randn(8, 80, 72)
    cpu = n2i.run_tiled(net, v, tile=32, halo=16)
    gpu = n2i.run_tiled(net.to("mps"), v.to("mps"), tile=32, halo=16).cpu()
    change = float((cpu - v).abs().max())
    assert change > 0.01
    assert float((gpu - cpu).abs().max()) < 1e-2 * change
