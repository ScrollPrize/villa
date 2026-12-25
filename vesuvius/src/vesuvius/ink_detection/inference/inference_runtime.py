"""Device, AMP, DataParallel, and compilation policy shared by inference commands."""

from __future__ import annotations

import io
import itertools
import logging
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch._dynamo.exc import BackendCompilerFailed
from torch._inductor.exc import TritonMissing

from vesuvius.ink_detection.models.input_padding import center_pad_input_depth
from vesuvius.models.utilities.compilation import has_triton
from vesuvius.models.utilities.get_accelerator import get_accelerator


LOGGER = logging.getLogger(__name__)


def iter_mirror_axes(allowed_axes: Sequence[int]) -> list[tuple[int, ...]]:
    """Enumerate mirror variants in combination order, including identity."""

    allowed = tuple(int(axis) for axis in allowed_axes)
    return [
        axes
        for count in range(len(allowed) + 1)
        for axes in itertools.combinations(allowed, count)
    ]


def flip_spatial(tensor, axes: Sequence[int]):
    """Flip tensor BCZYX spatial dimensions named by ZYX axis indices."""

    if not axes:
        return tensor
    return torch.flip(tensor, dims=[int(axis) + 2 for axis in axes])


class TargetModel(nn.Module):
    """Project the configured ink target to one logits tensor."""

    def __init__(
        self,
        model: nn.Module,
        *,
        input_pad_depth_to: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.input_pad_depth_to = input_pad_depth_to

    def forward(self, image_BCZYX: torch.Tensor) -> torch.Tensor:
        image_BCZYX = center_pad_input_depth(
            image_BCZYX, self.input_pad_depth_to
        )
        outputs = self.model(image_BCZYX)
        if not isinstance(outputs, Mapping):
            raise TypeError(
                "Ink model must return a target mapping, got "
                f"{type(outputs).__name__}"
            )
        if "ink" not in outputs:
            raise KeyError(
                f"Ink model output is missing 'ink'; available: {sorted(outputs)}"
            )
        logits = outputs["ink"]
        if isinstance(logits, (list, tuple)):
            if not logits:
                raise ValueError(
                    "Ink model returned an empty deep-supervision output"
                )
            logits = logits[0]
        if not isinstance(logits, torch.Tensor):
            raise TypeError(
                f"Ink logits must be a tensor, got {type(logits).__name__}"
            )
        return logits


def parse_gpu_ids(value: str | None) -> tuple[int, ...]:
    """Parse a unique comma-separated CUDA device list."""

    if value is None or not str(value).strip():
        return ()
    parsed: list[int] = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            raise ValueError("--gpus must be a comma-separated list such as 0,1")
        try:
            device_id = int(item)
        except ValueError as exc:
            raise ValueError(f"--gpus entries must be integers, got {item!r}") from exc
        if device_id < 0:
            raise ValueError(
                f"--gpus entries must be nonnegative, got {device_id}"
            )
        if device_id in parsed:
            raise ValueError(f"--gpus contains duplicate device id {device_id}")
        parsed.append(device_id)
    return tuple(parsed)


def checkpoint_amp_dtype(
    checkpoint: Any,
    source: str | Path = "<memory>",
) -> torch.dtype | None:
    """Read the optional training mixed-precision dtype from checkpoint config."""

    if not isinstance(checkpoint, Mapping) or not isinstance(
        checkpoint.get("config"), Mapping
    ):
        return None
    value = checkpoint["config"].get("mixed_precision")
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"no", "none", "false", "off", "disabled"}:
        return None
    LOGGER.warning(
        "Checkpoint %s has unknown mixed_precision=%r; using default autocast dtype",
        source,
        value,
    )
    return None


def resolve_amp_dtype(
    requested: str,
    checkpoint: Any,
    source: str | Path = "<memory>",
) -> torch.dtype | None:
    """Resolve a CLI AMP request, with auto delegated to checkpoint config."""

    normalized = str(requested).strip().lower()
    if normalized == "default":
        return None
    if normalized == "fp16":
        return torch.float16
    if normalized == "bf16":
        return torch.bfloat16
    if normalized == "auto":
        return checkpoint_amp_dtype(checkpoint, source)
    raise ValueError(f"Unsupported --amp-dtype value {requested!r}")


class _CompiledWithEagerFallback(nn.Module):
    """A compiled model that drops to eager on a backend compilation failure.

    ``torch.compile`` compiles nothing when it is called: it returns a wrapper,
    and the backend runs on a forward. A new batch shape can trigger another
    compilation even after earlier forwards succeeded, so every compiled call
    stays guarded. Compiler failures disable compilation for this wrapper;
    ordinary model errors propagate without retrying the model in eager mode.
    TritonMissing is raised directly by Inductor on some installations rather
    than being wrapped in BackendCompilerFailed.

    The eager module is the registered child, so ``.to()`` and ``.eval()``
    behave as before; the compiled wrapper holds that same module, and
    registering it as well would duplicate every parameter.
    """

    def __init__(self, eager_model: nn.Module, compiled_model: nn.Module) -> None:
        super().__init__()
        self.model = eager_model
        object.__setattr__(self, "_compiled_model", compiled_model)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        compiled_model = self._compiled_model
        if compiled_model is None:
            return self.model(*args, **kwargs)
        try:
            return compiled_model(*args, **kwargs)
        except (BackendCompilerFailed, TritonMissing) as exc:
            LOGGER.warning(
                "torch.compile backend failed during forward (%s); continuing eagerly", exc
            )
            object.__setattr__(self, "_compiled_model", None)
            return self.model(*args, **kwargs)


def _uses_cuda(model: nn.Module) -> bool:
    return any(parameter.is_cuda for parameter in model.parameters())


def maybe_compile_model(
    model: nn.Module,
    *,
    enabled: bool,
    mode: str,
) -> tuple[nn.Module, bool]:
    """Return the model and whether compilation was set up.

    The flag reports that ``torch.compile`` accepted the model, not that the
    backend works: the backend does not run until the first forward, which is
    why the returned module carries its own fallback.
    """

    if not enabled:
        return model, False
    compile_fn = getattr(torch, "compile", None)
    if compile_fn is None:
        LOGGER.warning("torch.compile is unavailable; continuing eagerly")
        return model, False
    if _uses_cuda(model) and not has_triton():
        # Inductor needs Triton for CUDA kernels. Without it (e.g. native Windows),
        # compilation only fails at the first forward, after tracing has been paid for.
        LOGGER.info("Triton is not installed; skipping torch.compile for the CUDA model")
        return model, False
    try:
        compiled_model = compile_fn(model, mode=str(mode), fullgraph=False, dynamic=False)
    except Exception as exc:
        LOGGER.warning("torch.compile failed (%s); continuing eagerly", exc)
        return model, False
    return _CompiledWithEagerFallback(model, compiled_model), True


DEVICE_CHOICES = ("auto", "cpu", "mps", "cuda")
# Flat inference only: the forward runs through ONNX Runtime, see DirectMLModel.
FLAT_DEVICE_CHOICES = (*DEVICE_CHOICES, "directml")


class DirectMLModel(nn.Module):
    """Run the forward on a DirectX 12 GPU through ONNX Runtime's DirectML provider.

    DirectML drives any DirectX 12 adapter on Windows, including AMD and Intel
    integrated graphics that torch has no device for. The torch model is
    exported to ONNX on the first batch, because the patch shape is only known
    then. Inputs and outputs stay CPU tensors, so normalisation, mirror TTA and
    blending run exactly as they do for ``--device cpu``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        adapter: int = 0,
        providers: Sequence[Any] | None = None,
    ) -> None:
        super().__init__()
        self.model = model.eval()
        self.providers = (
            list(providers)
            if providers is not None
            else [("DmlExecutionProvider", {"device_id": str(int(adapter))})]
        )
        self._session: Any = None
        self._input_shape: tuple[int, ...] | None = None

    def _build_session(self, example_BCZYX: torch.Tensor) -> None:
        import onnxruntime as ort

        buffer = io.BytesIO()
        torch.onnx.export(
            self.model,
            (example_BCZYX,),
            buffer,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        options = ort.SessionOptions()
        # DirectML needs both of these; they are harmless for other providers.
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # Without enable_fallback=0, ONNX Runtime silently retries on CPU when the provider fails.
        self._session = ort.InferenceSession(
            buffer.getvalue(), sess_options=options, providers=self.providers, enable_fallback=0
        )
        self._input_shape = tuple(example_BCZYX.shape[1:])
        LOGGER.info(
            "ONNX Runtime providers in use: %s", ", ".join(self._session.get_providers())
        )

    def forward(self, image_BCZYX: torch.Tensor) -> torch.Tensor:
        image_BCZYX = image_BCZYX.detach().to("cpu", torch.float32)
        if self._session is None:
            self._build_session(image_BCZYX[:1])
        if tuple(image_BCZYX.shape[1:]) != self._input_shape:
            raise ValueError(
                "--device directml exports the model for one patch shape; got "
                f"{tuple(image_BCZYX.shape[1:])} after {self._input_shape}"
            )
        (logits,) = self._session.run(["logits"], {"image": image_BCZYX.numpy()})
        return torch.from_numpy(logits)


def _prepare_directml_model(model: nn.Module, requested: Sequence[int]) -> nn.Module:
    if sys.platform != "win32":
        raise ValueError("--device directml needs Windows; DirectML runs on DirectX 12")
    if len(requested) > 1:
        raise ValueError("--device directml runs on one adapter; pass a single index to --gpus")
    try:
        import onnx  # noqa: F401  (torch.onnx.export needs it)
        import onnxruntime as ort
    except ImportError as error:
        raise ValueError(
            "--device directml needs two extra packages: "
            "uv pip install onnx onnxruntime-directml"
        ) from error
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise ValueError(
            "The installed onnxruntime has no DirectML provider; install "
            "onnxruntime-directml instead of onnxruntime"
        )
    adapter = requested[0] if requested else 0
    model = model.to("cpu").float()
    members = getattr(model, "members", None)
    if isinstance(members, nn.ModuleList):
        # One graph per ensemble member keeps every export under protobuf's 2 GiB limit.
        model.members = nn.ModuleList(
            DirectMLModel(member, adapter=adapter) for member in members
        )
        return model
    return DirectMLModel(model, adapter=adapter)


def prepare_model_for_inference(
    model: nn.Module,
    *,
    gpu_ids: Sequence[int],
    compile_model: bool,
    compile_mode: str,
    device_type: str = "auto",
) -> tuple[nn.Module, torch.device]:
    """Move, optionally wrap, and optionally compile an inference model."""

    requested = tuple(int(device_id) for device_id in gpu_ids)
    compile_enabled = bool(compile_model)
    if device_type not in FLAT_DEVICE_CHOICES:
        raise ValueError(
            f"--device must be one of {', '.join(FLAT_DEVICE_CHOICES)}, got {device_type!r}"
        )
    if device_type == "directml":
        return _prepare_directml_model(model, requested), torch.device("cpu")
    if requested and device_type not in ("auto", "cuda"):
        raise ValueError(f"--gpus selects CUDA devices; it cannot be combined with --device {device_type}")
    if requested:
        if not torch.cuda.is_available():
            raise ValueError("--gpus was provided, but CUDA is unavailable")
        visible = int(torch.cuda.device_count())
        invalid = [device_id for device_id in requested if device_id >= visible]
        if invalid:
            raise ValueError(
                f"Requested CUDA device ids {invalid!r} are unavailable; "
                f"visible device count is {visible}"
            )
        device = torch.device(f"cuda:{requested[0]}")
    elif device_type == "auto":
        # get_accelerator() tries cuda first, so CUDA hosts resolve exactly as before;
        # it adds mps for Apple Silicon, which otherwise fell back to cpu here.
        device = get_accelerator()
    elif device_type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("--device cuda was requested, but CUDA is unavailable")
        device = torch.device("cuda")
    elif device_type == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("--device mps was requested, but MPS is unavailable")
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model = model.to(device)
    if len(requested) > 1:
        compile_enabled = False
        model = nn.DataParallel(
            model,
            device_ids=list(requested),
            output_device=requested[0],
        )
    model, compile_enabled = maybe_compile_model(
        model,
        enabled=compile_enabled,
        mode=compile_mode,
    )
    return model, device
