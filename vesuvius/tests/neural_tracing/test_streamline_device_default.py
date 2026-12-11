import pytest
import torch

from vesuvius.neural_tracing.inference import infer_streamline as streamline


_REQUIRED = ["--tifxyz-path", "in", "--checkpoint-path", "ckpt.pth", "--output-dir", "out"]
_HAS_MPS = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()


def _set_backends(monkeypatch, cuda, mps):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize(
    "cuda, mps, expected",
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_default_device_prefers_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, expected):
    _set_backends(monkeypatch, cuda, mps)
    assert streamline._default_device() == expected


def test_explicit_device_is_kept():
    args = streamline._parse_args(_REQUIRED + ["--device", "cpu"])
    assert args.device == "cpu"


@pytest.mark.parametrize("cuda, mps, expected", [(False, True, "mps"), (False, False, "cpu")])
def test_run_without_cuda_resolves_device_before_the_cuda_check(monkeypatch, cuda, mps, expected):
    # Before this change --device defaulted to "cuda", so a machine without CUDA
    # stopped with "Requested CUDA device 'cuda'" unless --device was passed.
    _set_backends(monkeypatch, cuda, mps)
    seen = {}

    class _Stop(Exception):
        pass

    def fake_load_checkpoint(path):
        raise _Stop()

    real_init = streamline._initialize_distributed

    def spy_init(args):
        seen["device"] = args.device
        return real_init(args)

    monkeypatch.setattr(streamline, "_initialize_distributed", spy_init)
    monkeypatch.setattr(streamline, "load_checkpoint", fake_load_checkpoint)
    for name in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(_Stop):
        streamline.run_from_args(streamline._parse_args(_REQUIRED))
    assert seen["device"] == expected


@pytest.mark.parametrize(
    "device, expected",
    [("cuda", "cuda"), ("cuda:1", "cuda"), ("mps", "mps"), ("mps:0", "mps"), ("cpu", "cpu")],
)
def test_autocast_device_type_follows_the_device(device, expected):
    assert streamline._autocast_device_type(device) == expected
    assert streamline._autocast_device_type(torch.device(device)) == expected


class _Conv(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv3d(2, 3, 3, padding=1)

    def forward(self, x):
        return {"velocity_dir": self.conv(x)}


def test_cpu_amp_path_is_unchanged(monkeypatch):
    monkeypatch.setattr(streamline, "DEVICE", "cpu")
    torch.manual_seed(0)
    model = _Conv().eval()
    x = torch.rand(1, 2, 4, 8, 8)
    with torch.inference_mode():
        out = streamline._run_model_once(model, x, True, torch.bfloat16)["velocity_dir"]
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            ref = model(x)["velocity_dir"]
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, ref)


@pytest.mark.skipif(not _HAS_MPS, reason="needs an Apple GPU")
@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
def test_mps_amp_autocasts_on_mps(amp_dtype):
    # The old code passed device_type="cpu" for mps tensors, which leaves the
    # mps forward in fp32 and ignores the checkpoint's mixed_precision.
    torch.manual_seed(0)
    model = _Conv().eval().to("mps")
    x = torch.rand(1, 2, 4, 8, 8, device="mps")
    with torch.inference_mode():
        out = streamline._run_model_once(model, x, True, amp_dtype)["velocity_dir"]
        ref = model(x)["velocity_dir"]
    assert out.dtype == amp_dtype
    tol = 1e-2 if amp_dtype == torch.float16 else 5e-2
    assert torch.allclose(out.float().cpu(), ref.float().cpu(), atol=tol, rtol=tol)


@pytest.mark.skipif(not _HAS_MPS, reason="needs an Apple GPU")
def test_amp_disabled_stays_fp32_on_mps():
    model = _Conv().eval().to("mps")
    x = torch.rand(1, 2, 4, 8, 8, device="mps")
    with torch.inference_mode():
        out = streamline._run_model_once(model, x, False, torch.float16)["velocity_dir"]
    assert out.dtype == torch.float32
