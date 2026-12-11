import math
import os
import warnings
from datetime import datetime

import torch

from vesuvius.models.utilities.compilation import has_triton
from vesuvius.neural_tracing.inference.displacement_tta import run_model_tta
from vesuvius.neural_tracing.nets.models import load_checkpoint, resolve_checkpoint_path
from vesuvius.models.utilities.mps_conv3d import ENV_KEEP_NATIVE, speed_up_3d_convs_on_mps


def _positive_finite_float_or_none(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0.0:
        return None
    return value


AUTO_DISPLACEMENT_SCALE = "auto"


def is_auto_displacement_scale(value):
    """True when a --displacement-scale value asks for checkpoint derivation."""
    return isinstance(value, str) and value.strip().lower() == AUTO_DISPLACEMENT_SCALE


def resolve_displacement_scale(displacement_scale, model_config, inference_voxel_size_um):
    """Resolve the factor applied to predicted displacement vectors (#1149).

    Displacement checkpoints predict offsets in voxels of their training
    volumes, so applying them to a volume with a different voxel size may need
    rescaling by training_voxel_size_um / inference_voxel_size_um to preserve
    the physical hop length. Whether that is the intended contract is still an
    open question in #1149, so scaling is strictly opt-in here.

    ``displacement_scale`` accepts:

    * ``None`` (no flag): scale 1.0, matching current behavior exactly. A
      warning is emitted only when the checkpoint advertises a training voxel
      size that differs from the inference one, so a real mismatch is not
      silent.
    * a positive float: used as given.
    * ``"auto"``: derive training_voxel_size_um / inference_voxel_size_um from
      the checkpoint config, erroring if either value is unavailable.

    Returns (scale, source) with source one of "cli", "auto", or "default".
    """
    training_voxel_size_um = None
    if isinstance(model_config, dict):
        training_voxel_size_um = _positive_finite_float_or_none(model_config.get("training_voxel_size_um"))
    inference_voxel_size_um = _positive_finite_float_or_none(inference_voxel_size_um)
    derived_scale = None
    if training_voxel_size_um is not None and inference_voxel_size_um is not None:
        derived_scale = training_voxel_size_um / inference_voxel_size_um

    if is_auto_displacement_scale(displacement_scale):
        if derived_scale is None:
            missing = (
                "the checkpoint config does not store 'training_voxel_size_um'"
                if training_voxel_size_um is None
                else "the inference voxel size is unknown (pass --tifxyz-voxel-size-um)"
            )
            raise ValueError(f"--displacement-scale auto cannot derive a scale because {missing}.")
        return derived_scale, "auto"

    if displacement_scale is not None:
        scale = float(displacement_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"displacement scale must be a positive finite number, got {displacement_scale!r}")
        if derived_scale is not None and not math.isclose(scale, derived_scale, rel_tol=1e-3):
            warnings.warn(
                f"--displacement-scale {scale:.6g} differs from the checkpoint-derived value "
                f"{derived_scale:.6g} (training_voxel_size_um={training_voxel_size_um:.6g}, "
                f"inference voxel size={inference_voxel_size_um:.6g} um); using the explicit value.",
                stacklevel=2,
            )
        return scale, "cli"

    if derived_scale is not None and not math.isclose(derived_scale, 1.0, rel_tol=1e-3):
        warnings.warn(
            f"Checkpoint reports training_voxel_size_um={training_voxel_size_um:.6g} but inference runs "
            f"at {inference_voxel_size_um:.6g} um. Displacements are applied unscaled (unchanged "
            f"behavior); pass --displacement-scale {derived_scale:.6g} or --displacement-scale auto to "
            "rescale them. See issue #1149.",
            stacklevel=2,
        )
    return 1.0, "default"


# MPS copies a strided tensor with a 32-bit element count (gatherViewTensor in torch 2.12.1's View.mm), so a feature
# map past 2**32 elements comes out mostly unwritten, and int32 indexing elsewhere stops at 2**31. Copy's default
# forward (4 crops x 2 TTA variants of 128 x 384 x 384) reaches 9.7e9 elements in the full-resolution decoder concat.
MPS_MAX_MAP_ELEMENTS = 2**31 - 1


def _forward_recording_widest_map(model_obj, inputs):
    """``model_obj(inputs)`` and the largest number of elements any module received or returned."""
    widest = inputs.numel()

    def record(_module, args, output):
        nonlocal widest
        for t in (*args, output):
            if torch.is_tensor(t):
                widest = max(widest, t.numel())

    handles = [m.register_forward_hook(record) for m in model_obj.modules()]
    try:
        output = model_obj(inputs)
    finally:
        for handle in handles:
            handle.remove()
    return output, widest


def _is_mps_out_of_memory(exc):
    """torch raises a plain RuntimeError when the MPS allocator passes its watermark; ours keep it as the cause."""
    while exc is not None:
        if "MPS backend out of memory" in str(exc):
            return True
        exc = exc.__cause__
    return False


def _displacement_on_mps_in_parts(model_obj, inputs, model_state):
    """Copy's forward on MPS, split along the batch so no feature map passes ``MPS_MAX_MAP_ELEMENTS``.

    The first forward for an input shape runs one sample and measures its widest map; later forwards take as many
    samples as fit. A part that runs out of MPS memory is retried at half the size, and that size is kept for the
    shape. The samples are independent in eval, so the parts give the same displacement as one forward.
    """
    widest_by_shape = model_state.setdefault("mps_widest_map_per_sample", {})
    samples_by_shape = model_state.setdefault("mps_samples_per_forward", {})
    key = tuple(inputs.shape[1:])
    parts = []
    start = 0
    if key not in widest_by_shape:
        try:
            output, widest = _forward_recording_widest_map(model_obj, inputs[:1])
        except RuntimeError as exc:
            if not _is_mps_out_of_memory(exc):
                raise
            raise RuntimeError(
                f"One {list(inputs.shape[2:])} crop does not fit in this GPU's memory; pass a smaller "
                f"--crop-size or --device cpu."
            ) from exc
        if widest > MPS_MAX_MAP_ELEMENTS:
            raise RuntimeError(
                f"One {list(inputs.shape[2:])} crop needs a {widest}-element feature map, past the "
                f"{MPS_MAX_MAP_ELEMENTS} that MPS copies correctly; pass a smaller --crop-size or --device cpu."
            )
        widest_by_shape[key] = widest
        parts.append(output.get("displacement", None))
        start = 1
    step = max(1, MPS_MAX_MAP_ELEMENTS // widest_by_shape[key])
    step = min(step, samples_by_shape.get(key, step))
    i = start
    n = int(inputs.shape[0])
    while i < n:
        out_of_memory = False
        try:
            output = model_obj(inputs[i:i + step])
        except RuntimeError as exc:
            if step == 1 or not _is_mps_out_of_memory(exc):
                raise
            out_of_memory = True
        if out_of_memory:
            # Outside the handler, so the failed forward's buffers are no longer referenced by the traceback.
            step = max(1, min(step, n - i) // 2)
            samples_by_shape[key] = step
            torch.mps.empty_cache()
            continue
        parts.append(output.get("displacement", None))
        output = None
        i += step
    if any(p is None for p in parts):
        return None
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def predict_displacement(args, model_state, model_inputs, use_tta=None, profiler=None, non_blocking=False):
    """Copy's displacement for ``model_inputs``; an automatic MPS run that runs out of memory continues on the CPU.

    ``model_inputs`` may be on the CPU: they are moved to ``args.device`` here (``non_blocking`` for pinned CUDA
    input), inside the recovery below. With ``args.device_auto`` (``--device`` omitted), an MPS allocator failure in
    that upload, one that remains after the forward parts shrink to one sample, or one in the TTA merge reloads the
    model on the CPU in ``model_state``, sets ``args.device`` to ``"cpu"`` for later batches and repeats this batch
    there. An explicit ``--device`` is never changed. Without ``args.device`` the inputs are used where they are.
    """
    if getattr(args, "device", None) is None:
        return _predict_displacement_on(args, model_state, model_inputs, use_tta, profiler)
    if not getattr(args, "device_auto", False) or not str(args.device).startswith("mps"):
        return _predict_displacement_on(
            args, model_state, model_inputs.to(args.device, non_blocking=non_blocking), use_tta, profiler
        )
    try:
        return _predict_displacement_on(args, model_state, model_inputs.to(args.device), use_tta, profiler)
    except RuntimeError as exc:
        if not _is_mps_out_of_memory(exc):
            raise
    _reload_on_cpu(
        args,
        model_state,
        f"Copy ran out of GPU memory on a batch of {int(model_inputs.shape[0])} {list(model_inputs.shape[2:])} "
        "crops; continuing on the CPU. Pass --device mps with a smaller --batch-size or --crop-size to use the GPU.",
    )
    return _predict_displacement_on(args, model_state, model_inputs.cpu(), use_tta, profiler)


def _predict_displacement_on(args, model_state, model_inputs, use_tta=None, profiler=None):
    model = model_state["model"]
    amp_enabled = model_state["amp_enabled"]
    amp_dtype = model_state["amp_dtype"]
    if use_tta is None:
        use_tta = bool(getattr(args, "tta", True))

    def run_single_model_pass(model_obj, model_inputs_batch, amp_enabled_flag, amp_dtype_flag):
        with torch.inference_mode():
            if model_inputs_batch.device.type == "mps" and not model_state.get("compiled", False):
                return _displacement_on_mps_in_parts(model_obj, model_inputs_batch, model_state)
            if amp_enabled_flag:
                with torch.autocast(device_type="cuda", dtype=amp_dtype_flag):
                    output = model_obj(model_inputs_batch)
            else:
                output = model_obj(model_inputs_batch)
        return output.get("displacement", None)

    if use_tta:
        return run_model_tta(
            model,
            model_inputs,
            amp_enabled,
            amp_dtype,
            get_displacement_result=run_single_model_pass,
            merge_method=getattr(args, "tta_merge_method", "vector_geomedian"),
            transform_mode=getattr(args, "tta_transform", "mirror"),
            outlier_drop_thresh=getattr(args, "tta_outlier_drop_thresh", 1.25),
            outlier_drop_min_keep=getattr(args, "tta_outlier_drop_min_keep", 4),
            tta_batch_size=getattr(args, "tta_batch_size", 2),
            profiler=profiler,
            input_vector_channel_starts=(
                (2, 5)
                if model_state.get("model_config", {}).get("use_triplet_direction_priors", False)
                and int(model_inputs.shape[1]) == 8
                else ()
            ),
        )

    return run_single_model_pass(model, model_inputs, amp_enabled, amp_dtype)


def load_model(args):
    checkpoint_path = args.checkpoint_path
    if checkpoint_path is None:
        raise RuntimeError("checkpoint_path not set; provide a trained rowcol_cond checkpoint.")

    model, model_config = load_checkpoint(checkpoint_path)
    moved = False
    try:
        model.to(args.device)
        moved = True
    except RuntimeError as exc:
        if not (getattr(args, "device_auto", False) and str(args.device).startswith("mps")
                and _is_mps_out_of_memory(exc)):
            raise
    if not moved:
        model.to("cpu")
        torch.mps.empty_cache()
        warnings.warn("Copy's model does not fit in this GPU's memory; running Copy on the CPU.", stacklevel=2)
        args.device = "cpu"
    model.eval()
    swapped = speed_up_3d_convs_on_mps(model, args.device)
    compile_requested = bool(getattr(args, "compile_model", False))
    compile_mode = str(getattr(args, "compile_mode", "default"))
    compiled = False
    if compile_requested and swapped:
        # With torch 2.12.1, Inductor generates a Metal kernel for the instance norm after a swapped convolution that
        # references an out-of-scope variable, and Copy has no eager retry. vesuvius.predict and ink inference (#2775)
        # do not compile the 2D-kernel model on MPS either.
        warnings.warn(
            f"Skipping torch.compile for the 2D-kernel 3D convolutions on MPS ({ENV_KEEP_NATIVE}=1 keeps native conv3d "
            "and compile).",
            stacklevel=2,
        )
    elif compile_requested and str(args.device).startswith("cuda") and not has_triton():
        # Inductor needs Triton for CUDA (absent on native Windows) and would only fail at the first forward.
        warnings.warn("Triton is not installed; running the CUDA model without torch.compile.", stacklevel=2)
    elif compile_requested:
        model = torch.compile(model, mode=compile_mode)
        compiled = True

    expected_in_channels = int(model_config.get("in_channels", 3))
    mixed_precision = str(model_config.get("mixed_precision", "no")).lower()
    amp_enabled = False
    amp_dtype = torch.float16
    if args.device.startswith("cuda") and mixed_precision in ("bf16", "fp16", "float16"):
        amp_enabled = True
        amp_dtype = torch.bfloat16 if mixed_precision == "bf16" else torch.float16

    ckpt_name = os.path.splitext(os.path.basename(str(checkpoint_path)))[0]
    timestamp = datetime.now().strftime("%H%M%S")
    tifxyz_uuid = f"displacement_tifxyz_{ckpt_name}_{timestamp}"

    return {
        "model": model,
        "model_config": model_config,
        "checkpoint_path": checkpoint_path,
        "expected_in_channels": expected_in_channels,
        "amp_enabled": amp_enabled,
        "amp_dtype": amp_dtype,
        "compile_requested": compile_requested,
        "compile_mode": compile_mode,
        "compiled": compiled,
        "tifxyz_uuid": tifxyz_uuid,
    }


def fall_back_to_cpu_unless_one_crop_fits(args, model_state, crop_size):
    """Keep an automatic MPS choice only if one ``crop_size`` forward runs there; otherwise reload on the CPU.

    ``args.device_auto`` is set when ``--device`` was omitted (the CLI and VC3D's Copy preset). The check runs one
    zero sample through the loaded model before any batch, since activation memory depends on the shape only, and
    records its widest map so the first batch skips its own measurement. A full batch can still need more memory than
    one sample; ``predict_displacement`` handles that by shrinking the forward parts and then continuing on the CPU.
    An explicit ``--device`` is never changed.
    """
    if not getattr(args, "device_auto", False) or not str(args.device).startswith("mps"):
        return model_state
    model = model_state["model"]
    shape = (int(model_state["expected_in_channels"]), *(int(v) for v in crop_size))
    reason = None
    try:
        with torch.inference_mode():
            probe = torch.zeros((1, *shape), device=args.device)
            if model_state.get("compiled", False):
                model(probe)
                widest = None
            else:
                _, widest = _forward_recording_widest_map(model, probe)
    except RuntimeError as exc:
        if not _is_mps_out_of_memory(exc):
            raise
        reason = "does not fit in this GPU's memory"
    else:
        if widest is not None and widest > MPS_MAX_MAP_ELEMENTS:
            reason = f"needs a {widest}-element feature map, past the {MPS_MAX_MAP_ELEMENTS} that MPS copies correctly"
        elif widest is not None:
            model_state.setdefault("mps_widest_map_per_sample", {})[shape] = widest
    if reason is None:
        return model_state
    probe = model = None
    return _reload_on_cpu(
        args,
        model_state,
        f"One {list(crop_size)} crop {reason}; running Copy on the CPU. Pass --device mps with a smaller "
        "--crop-size to use the GPU.",
    )


def _reload_on_cpu(args, model_state, message):
    """Release the MPS model, warn with ``message`` and load the model on the CPU into the same ``model_state``.

    The dict is updated in place because the Copy runner keeps its reference for the remaining batches.
    """
    model_state.clear()
    torch.mps.empty_cache()
    warnings.warn(message, stacklevel=3)
    args.device = "cpu"
    model_state.update(load_model(args))
    return model_state


def load_checkpoint_config(checkpoint_path):
    if checkpoint_path is None:
        raise RuntimeError("checkpoint_path not set; provide a trained rowcol_cond checkpoint.")
    resolved_path = resolve_checkpoint_path(checkpoint_path)
    checkpoint = torch.load(resolved_path, map_location="cpu", weights_only=False)
    model_config = checkpoint.get("config")
    if model_config is None:
        raise RuntimeError(f"'config' not found in checkpoint: {resolved_path}")
    return model_config, str(resolved_path)
