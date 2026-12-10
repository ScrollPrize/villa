"""Loading and restoration of ink training checkpoint payloads."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from vesuvius.ink_detection.config import InkConfig


def resolve_checkpoint_path(
    checkpoint_path: str | Path | None,
    config_path: str | Path | None = None,
) -> Path | None:
    """Resolve a configured checkpoint relative to its JSON file."""

    if checkpoint_path in (None, ""):
        return None
    expanded = Path(os.path.expanduser(str(checkpoint_path)))
    if config_path is not None and not expanded.is_absolute():
        config_directory = Path(
            os.path.dirname(os.path.abspath(str(config_path)))
        )
        expanded = config_directory / expanded
    return expanded


TRUST_CHECKPOINTS_ENV = "VESUVIUS_TRUST_CHECKPOINTS"


def torch_load_checkpoint(path: str | Path) -> Any:
    """``torch.load`` on CPU that refuses to run code stored in the file.

    Checkpoints are unpickled with ``weights_only=True``: tensors, numbers,
    strings and plain containers load; anything that would import and call
    other Python objects is refused. Set ``VESUVIUS_TRUST_CHECKPOINTS=1`` to
    load a file you trust that needs more.
    """

    if os.environ.get(TRUST_CHECKPOINTS_ENV) == "1":
        return torch.load(str(path), map_location="cpu", weights_only=False)
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as error:
        lines = str(error).splitlines()
        reason = next(
            (line.strip() for line in lines if "Unsupported global" in line),
            lines[0] if lines else "",
        )
        raise pickle.UnpicklingError(
            f"Checkpoint {str(path)!r} holds Python objects beyond tensors and "
            "plain containers, so it was not loaded: unpickling it could run "
            f"code. If you trust its source, set {TRUST_CHECKPOINTS_ENV}=1 and "
            f"retry. ({reason})"
        ) from error


def load_checkpoint(
    checkpoint_path: str | Path,
) -> Any:
    """Load a checkpoint on CPU without interpreting its payload."""

    resolved = resolve_checkpoint_path(checkpoint_path)
    if resolved is None or not resolved.exists():
        raise FileNotFoundError(f"Checkpoint not found: {resolved}")
    return torch_load_checkpoint(resolved)


def load_model_state(
    model: nn.Module,
    model_state: Mapping[str, Any],
) -> None:
    """Load state after trying direct, DDP-stripped, and DDP-prefixed keys."""

    try:
        model.load_state_dict(model_state)
        return
    except RuntimeError as direct_error:
        stripped_state = {
            (
                str(key)[len("module.") :]
                if str(key).startswith("module.")
                else str(key)
            ): value
            for key, value in model_state.items()
        }
        if any(str(key).startswith("module.") for key in model_state):
            try:
                model.load_state_dict(stripped_state)
                return
            except RuntimeError:
                pass

        prefixed_state = {
            (
                str(key)
                if str(key).startswith("module.")
                else f"module.{key}"
            ): value
            for key, value in model_state.items()
        }
        if any(not str(key).startswith("module.") for key in model_state):
            model.load_state_dict(prefixed_state)
            return
        raise direct_error


def restore_training_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    checkpoint: Mapping[str, Any],
    checkpoint_path: str | Path,
    *,
    load_weights_only: bool = False,
    ema_model: nn.Module | None = None,
) -> tuple[int, int]:
    """Restore training state and return the next step and EMA optimizer step."""

    model_state = checkpoint.get("model")
    if model_state is None:
        raise ValueError(f"Checkpoint {str(checkpoint_path)!r} is missing 'model'")
    load_model_state(model, model_state)
    if load_weights_only:
        return 0, 0

    if "optimizer" not in checkpoint:
        raise KeyError(f"Checkpoint missing optimizer state: {checkpoint_path}")
    if "lr_scheduler" not in checkpoint:
        raise KeyError(f"Checkpoint missing lr_scheduler state: {checkpoint_path}")
    if "step" not in checkpoint:
        raise KeyError(f"Checkpoint missing step: {checkpoint_path}")

    optimizer.load_state_dict(checkpoint["optimizer"])
    lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
    optimizer_step = 0
    if ema_model is not None:
        ema_model_state = checkpoint.get("ema_model")
        if ema_model_state is not None:
            ema_model.load_state_dict(ema_model_state)
            optimizer_step = int(checkpoint.get("ema_optimizer_step", 0))
    return int(checkpoint["step"]) + 1, optimizer_step


def select_inference_weights(
    checkpoint: Mapping[str, Any],
    *,
    source: str | Path = "<memory>",
) -> tuple[str, Mapping[str, Any]]:
    """Select one supported inference state container by compatibility priority."""

    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Checkpoint {str(source)!r} must contain a mapping")
    # Unlike the reference's fail-soft root selection, an empty checkpoint must
    # not let inference continue with randomly initialized model weights.
    if not checkpoint:
        raise ValueError(f"Checkpoint {str(source)!r} is empty")
    candidates = ("ema_model", "state_dict", "model_state_dict", "model")
    for name in candidates:
        model_state = checkpoint.get(name)
        if isinstance(model_state, Mapping):
            if not model_state:
                raise ValueError(
                    f"Checkpoint {str(source)!r} model state {name!r} is empty"
                )
            return name, model_state
    if all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return "<root>", checkpoint
    raise ValueError(
        f"Checkpoint {str(source)!r} has no supported model state; expected "
        + ", ".join(candidates)
    )


def config_from_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    source: str | Path = "<memory>",
) -> InkConfig:
    """Reconstruct the typed configuration when a checkpoint stores one."""

    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Checkpoint {str(source)!r} must contain a mapping")
    if "config" not in checkpoint:
        raise KeyError(
            f"Checkpoint {str(source)!r} is missing required field 'config'"
        )
    return InkConfig.from_mapping(checkpoint["config"])
