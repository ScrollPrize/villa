"""Device, AMP, DataParallel, and compilation policy shared by inference commands."""

from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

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
        from torch._dynamo.exc import BackendCompilerFailed
        from torch._inductor.exc import TritonMissing

        try:
            return compiled_model(*args, **kwargs)
        except (BackendCompilerFailed, TritonMissing) as exc:
            LOGGER.warning(
                "torch.compile backend failed during forward (%s); continuing eagerly", exc
            )
            object.__setattr__(self, "_compiled_model", None)
            return self.model(*args, **kwargs)


class CudaGraphModel(nn.Module):
    """Replay one CUDA forward for matching batches, running other shapes eagerly.

    The model must be in eval mode, deterministic and without data-dependent
    Python branches. Use one inference stream and keep model weights fixed.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self._recorded = None
        self._disabled = False

    def reset(self) -> None:
        """Release the graph and its static buffers between inference jobs."""
        self._recorded = None

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        if self._disabled:
            return self.model(batch)
        key = (batch.shape, batch.dtype, batch.device,
               torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
        try:
            if self._recorded is None or batch.shape[0] > self._key[0][0]:
                self.reset()
                with torch.cuda.device(batch.device):
                    self._record(batch)
                self._key = key
            if key == self._key:
                with torch.cuda.device(batch.device):
                    return self._replay(batch)
            return self.model(batch)
        except torch.OutOfMemoryError:
            reason = "out of memory"
        except torch.AcceleratorError as exc:
            if self._recorded is not None:
                raise
            reason = str(exc)
        # Leave the exception handler first so its traceback releases the buffers.
        self.reset()
        self._disabled = True
        LOGGER.warning("Not using a CUDA graph (%s); continuing eagerly", reason)
        return self.model(batch)

    def _replay(self, batch: torch.Tensor) -> torch.Tensor:
        graph, static_input, static_output = self._recorded
        static_input.copy_(batch)
        graph.replay()
        return static_output.clone()  # the next replay overwrites static_output

    def _record(self, batch: torch.Tensor) -> None:
        current = torch.cuda.current_stream(batch.device)
        stream = torch.cuda.Stream(device=batch.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.model(batch)
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        static_input = batch.clone()
        try:
            # Do not reuse cached casts or capture loader threads pinning memory.
            with torch.autocast(
                "cuda", dtype=torch.get_autocast_dtype("cuda"),
                enabled=torch.is_autocast_enabled("cuda"), cache_enabled=False,
            ), torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                static_output = self.model(static_input)
        except (torch.AcceleratorError, torch.OutOfMemoryError):
            # capture_end can fail before restoring the stream and leave a
            # pending CUDA error for the next launch.
            torch.cuda.set_stream(current)
            try:
                batch.new_zeros(1)
            except torch.AcceleratorError:
                pass
            raise
        self._recorded = graph, static_input, static_output



def _uses_cuda(model: nn.Module) -> bool:
    return any(parameter.is_cuda for parameter in model.parameters())


def _cuda_compile_settings(mode: str) -> dict:
    """``mode`` plus the options that make every compilation compute the same values.

    By default Inductor times several block sizes of each pointwise kernel at its
    first use and keeps the fastest. The timing is noisy and the block size changes
    the rounding, so two compilations of one model differed in some output pixels.
    """

    from torch import _inductor

    fixed = {"triton.autotune_pointwise": False, "deterministic": True}
    known = _inductor.list_options()
    # torch.compile takes a mode or options, not both.
    return {"options": {**_inductor.list_mode_options(mode),
                        **{name: value for name, value in fixed.items() if name in known}}}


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
        settings = _cuda_compile_settings(str(mode)) if _uses_cuda(model) else {"mode": str(mode)}
        compiled_model = compile_fn(model, fullgraph=False, dynamic=False, **settings)
    except Exception as exc:
        LOGGER.warning("torch.compile failed (%s); continuing eagerly", exc)
        return model, False
    return _CompiledWithEagerFallback(model, compiled_model), True


DEVICE_CHOICES = ("auto", "cpu", "mps", "cuda")


def prepare_model_for_inference(
    model: nn.Module,
    *,
    gpu_ids: Sequence[int],
    compile_model: bool,
    compile_mode: str,
    device_type: str = "auto",
    use_cuda_graph: bool = False,
) -> tuple[nn.Module, torch.device]:
    """Move, optionally wrap, and optionally compile an inference model."""

    requested = tuple(int(device_id) for device_id in gpu_ids)
    compile_enabled = bool(compile_model)
    if device_type not in DEVICE_CHOICES:
        raise ValueError(
            f"--device must be one of {', '.join(DEVICE_CHOICES)}, got {device_type!r}"
        )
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
    if (
        use_cuda_graph
        and device.type == "cuda"
        and not compile_enabled
        and not isinstance(model, nn.DataParallel)
        and not model.training
    ):
        model = CudaGraphModel(model)
    return model, device
