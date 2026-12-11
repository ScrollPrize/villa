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


def _spy_compile(monkeypatch):
    calls = []

    def fake_compile(model):
        calls.append(model)
        return model

    monkeypatch.setattr(torch, "compile", fake_compile)
    return calls


@pytest.mark.parametrize("compile_model", [True, False])
def test_mps_swaps_conv3d_and_skips_compile(monkeypatch, compile_model):
    from vesuvius.models.utilities.mps_conv3d import MPSConv3d

    monkeypatch.delenv("VESUVIUS_MPS_NATIVE_CONV3D", raising=False)
    calls = _spy_compile(monkeypatch)
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *a, **k: self)
    model = _Conv()
    with pytest.warns(UserWarning, match="Skipping torch.compile") if compile_model else _no_warning():
        prepared = streamline._prepare_model(model, "mps", compile_model)
    assert prepared is model
    assert type(model.conv) is MPSConv3d
    assert calls == []


@pytest.mark.parametrize("device, env", [("cpu", None), ("cuda", None), ("mps", "1")])
def test_native_conv3d_compiles_as_before(monkeypatch, device, env):
    if env is None:
        monkeypatch.delenv("VESUVIUS_MPS_NATIVE_CONV3D", raising=False)
    else:
        monkeypatch.setenv("VESUVIUS_MPS_NATIVE_CONV3D", env)
    calls = _spy_compile(monkeypatch)
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *a, **k: self)
    model = _Conv()
    streamline._prepare_model(model, device, True)
    assert type(model.conv) is torch.nn.Conv3d
    assert calls == [model]


def test_swapped_conv_matches_native_on_cpu():
    # The swapped class runs the same convolution; on CPU its forward matches Conv3d.
    torch.manual_seed(0)
    native = _Conv().eval()
    swapped = _Conv().eval()
    swapped.load_state_dict(native.state_dict())
    from vesuvius.models.utilities.mps_conv3d import speed_up_3d_convs

    assert speed_up_3d_convs(swapped) == 1
    x = torch.rand(1, 2, 6, 10, 10)
    with torch.inference_mode():
        a = native(x)["velocity_dir"]
        b = swapped(x)["velocity_dir"]
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _HAS_MPS, reason="needs an Apple GPU")
def test_prepared_model_matches_cpu_on_mps(monkeypatch):
    monkeypatch.delenv("VESUVIUS_MPS_NATIVE_CONV3D", raising=False)
    torch.manual_seed(0)
    ref_model = _Conv().eval()
    model = _Conv().eval()
    model.load_state_dict(ref_model.state_dict())
    with pytest.warns(UserWarning):
        model = streamline._prepare_model(model, "mps", True)
    x = torch.rand(1, 2, 6, 10, 10)
    with torch.inference_mode():
        out = model(x.to("mps"))["velocity_dir"].cpu()
        ref = ref_model(x)["velocity_dir"]
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)


class _no_warning:
    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("error")

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


class _ConvUp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv3d(2, 4, 3, padding=1)
        self.up = torch.nn.ConvTranspose3d(4, 3, 2, stride=2)

    def forward(self, x):
        return {"velocity_dir": self.up(self.conv(x))}


@pytest.mark.parametrize(
    "device, amp_enabled, model_cls, compiles",
    [
        ("mps", True, _ConvUp, False),
        ("mps", False, _ConvUp, True),
        ("mps", True, _Conv, True),
        ("cpu", True, _ConvUp, True),
        ("cuda", True, _ConvUp, True),
    ],
)
def test_native_mps_amp_skips_compile_only_with_conv_transpose3d(monkeypatch, device, amp_enabled, model_cls, compiles):
    monkeypatch.setenv("VESUVIUS_MPS_NATIVE_CONV3D", "1")
    calls = _spy_compile(monkeypatch)
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *a, **k: self)
    model = model_cls()
    with _no_warning() if compiles else pytest.warns(UserWarning, match="mixed precision"):
        streamline._prepare_model(model, device, True, amp_enabled=amp_enabled)
    assert calls == ([model] if compiles else [])


@pytest.mark.skipif(not _HAS_MPS, reason="needs an Apple GPU")
def test_native_mps_bf16_with_compile_runs(monkeypatch):
    # Compiled, this model fails on MPS under bf16 autocast:
    # "ConvTranspose 3D with BF16 or FP16 types is not supported on MPS".
    monkeypatch.setenv("VESUVIUS_MPS_NATIVE_CONV3D", "1")
    torch.manual_seed(0)
    ref_model = _ConvUp().eval()
    model = _ConvUp().eval()
    model.load_state_dict(ref_model.state_dict())
    with pytest.warns(UserWarning, match="mixed precision"):
        model = streamline._prepare_model(model, "mps", True, amp_enabled=True)
    x = torch.rand(1, 2, 4, 8, 8)
    with torch.inference_mode():
        out = streamline._run_model_once(model, x.to("mps"), True, torch.bfloat16)["velocity_dir"].float().cpu()
        ref = ref_model(x)["velocity_dir"]
    assert torch.allclose(out, ref, atol=5e-2, rtol=5e-2)
