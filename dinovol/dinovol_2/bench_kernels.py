"""Isolated microbenchmarks and parity checks for DINOVOL's optional CUDA kernels.

Three benchmarks, each run separately for the PyTorch reference path and the
Triton kernel path, sequentially on an idle GPU:

``channel_norm``
    The Triton CNN channel normalization (``dinovol_2.ops.channel_norm``: fused
    normalization, affine, optional residual and ReLU with a bounded backward)
    against ``channel_norm.reference``.  ``--backend torch --compile`` benchmarks
    the compiled PyTorch reference.  Synthetic activations only; this does not
    predict whole-model peak memory.

``interpolation``
    Forward-only cross-view teacher interpolation and selection
    (``dinovol_2.ops.selected_interpolation``) against
    ``sample_selected_grid_points``.  Pass ``--features`` (written by
    ``validate_real_kernels``) to benchmark identical real features without I/O
    or backbone time; omit it for seeded synthetic inputs.

``ibot``
    The tiled iBOT masked loss including all three Sinkhorn iterations, loss
    forward and backward (``dinovol_2.loss.ibot_patch_loss.iBOTPatchLoss`` with
    ``ibot_kernel_backend='triton'``) against the PyTorch reference.  ``--compile``
    uses regular Inductor compilation (``mode="default"``) for the PyTorch
    baseline; the Triton backend supplies its own kernels.  Omitting ``--features``
    benchmarks seeded synthetic inputs (BF16 by default); ``--rows``, ``--dim``,
    ``--prototypes`` and ``--chunk-size`` control the iBOT workload.

Timings are synchronized wall time after ``--warmup`` runs, over ``--iterations``
runs, excluding compilation and profiling.  When the Triton backend runs, a
separate pass compares its outputs and gradients with the PyTorch reference
relative L2 / maximum absolute difference.  Use ``--profile`` to print a
torch.profiler key-averages table for one extra run.

CUDA access is required.  No dependencies are installed by these commands.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

if __package__ in (None, ""):
    _CHECKOUT_ROOT = Path(__file__).resolve().parents[1]
    if str(_CHECKOUT_ROOT) not in sys.path:
        sys.path.insert(0, str(_CHECKOUT_ROOT))

import torch

from dinovol_2.loss.ibot_patch_loss import iBOTPatchLoss
from dinovol_2.ops import channel_norm as channel_norm_op
from dinovol_2.ops.point_embeddings import sample_selected_grid_points

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def _dtype(name: str) -> torch.dtype:
    if name not in DTYPES:
        raise argparse.ArgumentTypeError(f"dtype must be one of {', '.join(DTYPES)}")
    return DTYPES[name]


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def _require_triton():
    if not _triton_available():
        raise SystemExit("Triton is not installed: install triton to run the Triton backend.")
    from dinovol_2.ops import selected_interpolation

    if not selected_interpolation.available():
        raise SystemExit("Triton is not available in this environment.")


def _device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for bench_kernels and no CUDA device is available.")
    return device


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_reset(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_allocated(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / (1024 ** 2)


def _seeded_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def _parity(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    a = actual.detach().float()
    e = expected.detach().float()
    difference = (a - e).abs()
    denominator = e.norm().clamp(min=1e-30)
    cosine = torch.nn.functional.cosine_similarity(a.flatten(), e.flatten(), dim=0).item() \
        if a.numel() > 1 and e.numel() > 1 and a.norm() > 0 and e.norm() > 0 else float("nan")
    return {
        "max_abs": float(difference.max().item()) if difference.numel() else 0.0,
        "rel_l2": float(((a - e).norm() / denominator).item()),
        "cosine": float(cosine),
    }


@dataclass
class Timing:
    backend: str
    dtype: str
    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    peak_mib: float | None
    parity: dict[str, dict[str, float]] | None = None


def _measure(run: Callable[[], Any], *, warmup: int, iterations: int, device: torch.device,
             backend: str, dtype: str, profile: bool = False) -> Timing:
    for _ in range(max(0, warmup)):
        run()
    _sync(device)
    times: list[float] = []
    _peak_reset(device)
    for _ in range(max(1, iterations)):
        _sync(device)
        start = time.perf_counter()
        run()
        _sync(device)
        times.append((time.perf_counter() - start) * 1000.0)
    peak = _peak_allocated(device)
    if profile:
        _profile(run, device)
    return Timing(
        backend=backend, dtype=dtype,
        mean_ms=statistics.fmean(times), median_ms=statistics.median(times),
        min_ms=min(times), max_ms=max(times), peak_mib=peak,
    )


def _profile(run: Callable[[], Any], device: torch.device) -> None:
    activities = [torch.profiler.ProfilerActivity.CPU]
    sort_by = "self_cpu_time_total"
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
        sort_by = "self_cuda_time_total"
    with torch.profiler.profile(activities=activities) as prof:
        run()
        _sync(device)
    print(prof.key_averages().table(sort_by=sort_by, row_limit=15))


def _report(title: str, rows: list[Timing]) -> None:
    print(f"\n{title}")
    header = f"{'Backend':<28} {'Mean / median ms':>20} {'Min–max ms':>18} {'Peak allocated MiB':>20}"
    print(header)
    print("-" * len(header))
    for row in rows:
        label = f"{row.backend} ({row.dtype})"
        peak = "n/a" if row.peak_mib is None else f"{row.peak_mib:.1f}"
        print(f"{label:<28} {row.mean_ms:>9.3f} / {row.median_ms:<8.3f} "
              f"{row.min_ms:>7.3f}–{row.max_ms:<8.3f} {peak:>20}")
        if row.parity:
            for name, diff in row.parity.items():
                print(f"    parity {name}: max|Δ|={diff['max_abs']:.3e} rel L2={diff['rel_l2']:.3e} "
                      f"cosine={diff['cosine']:.6f}")


# --------------------------------------------------------------------------- #
# channel_norm


def _channel_norm_inputs(args, device: torch.device, dtype: torch.dtype):
    generator = _seeded_generator(device, args.seed)
    shape = (args.batch_size, args.dim, args.spatial_size, args.spatial_size, args.spatial_size)

    def noise(requires_grad=False):
        value = torch.randn(shape, device=device, dtype=dtype, generator=generator)
        value = value.to(memory_format=torch.channels_last_3d)
        if requires_grad:
            value.requires_grad_(True)
        return value

    x = noise(requires_grad=True)
    weight = torch.randn(args.dim, device=device, dtype=torch.float32, generator=generator).requires_grad_(True)
    bias = torch.randn(args.dim, device=device, dtype=torch.float32, generator=generator).requires_grad_(True)
    residual = noise(requires_grad=True) if args.residual else None
    grad_out = noise()
    return x, weight, bias, residual, grad_out


def run_channel_norm(args) -> int:
    device = _device(args.device)
    dtype = args.dtype
    eps, relu = args.eps, bool(args.relu)

    if args.backend == "triton":
        _require_triton()
        if not torch.cuda.is_available():
            raise SystemExit("The Triton channel_norm kernel needs a CUDA device.")

    def build(backend: str):
        x, weight, bias, residual, grad_out = _channel_norm_inputs(args, device, dtype)
        tensors = [t for t in (x, weight, bias, residual) if t is not None]
        if backend == "torch":
            reference = channel_norm_op.reference

            def forward(x_, w_, b_, r_):
                return reference(x_, w_, b_, eps, r_, relu)

            if args.compile:
                forward = torch.compile(forward, backend="inductor", mode="default", dynamic=False)
        else:
            if not channel_norm_op.supported(x, weight, bias, residual):
                raise SystemExit("dinovol_2.ops.channel_norm.supported() is false for these inputs.")

            def forward(x_, w_, b_, r_):
                return channel_norm_op.channel_norm(x_, w_, b_, eps, r_, relu)

        def run():
            for tensor in tensors:
                tensor.grad = None
            output = forward(x, weight, bias, residual)
            output.backward(grad_out)
            return output

        return run, tensors

    run, tensors = build(args.backend)
    parity = None
    if args.backend == "triton":
        # One parity pass against the PyTorch reference on identical inputs.
        x, weight, bias, residual, grad_out = _channel_norm_inputs(args, device, dtype)
        leaves = [t for t in (x, weight, bias, residual) if t is not None]
        for tensor in leaves:
            tensor.grad = None
        torch_output = channel_norm_op.reference(x, weight, bias, eps, residual, relu)
        torch_output.backward(grad_out)
        torch_grads = [tensor.grad.detach().clone() for tensor in leaves]
        for tensor in leaves:
            tensor.grad = None
        triton_output = channel_norm_op.channel_norm(x, weight, bias, eps, residual, relu)
        triton_output.backward(grad_out)
        parity = {"output": _parity(triton_output, torch_output)}
        for name, tensor, expected in zip(("dx", "dweight", "dbias", "dresidual"), leaves, torch_grads):
            parity[name] = _parity(tensor.grad, expected)

    timing = _measure(run, warmup=args.warmup, iterations=args.iterations, device=device,
                      backend=f"{args.backend}{' + compile' if args.compile else ''}",
                      dtype=args.dtype_name, profile=args.profile)
    timing.parity = parity
    _report(f"channel_norm: dim={args.dim} spatial={args.spatial_size} "
            f"batch={args.batch_size} residual={bool(args.residual)} relu={relu} eps={eps}", [timing])
    return 0


# --------------------------------------------------------------------------- #
# interpolation


def _synthetic_interpolation(args, device, dtype):
    generator = _seeded_generator(device, args.seed)
    batch = 2
    grid_size = args.grid_size
    points = max(args.points, math.ceil(args.rows / batch))
    grid = torch.randn((batch, grid_size, grid_size, grid_size, args.dim), device=device, dtype=dtype,
                       generator=generator)
    coordinates = torch.rand((batch, points, 3), device=device, dtype=torch.float32,
                             generator=generator) * (args.source_size - 1)
    indices = torch.randperm(batch * points, device=device, generator=generator)[:args.rows].long()
    source_rows = torch.arange(batch, device=device, dtype=torch.long)
    return {"grid": grid, "coordinates": coordinates, "input_shape": (args.source_size,) * 3,
            "indices": indices, "source_rows": source_rows}


def _load_features(path: str, device: torch.device, **defaults):
    fixture = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(fixture, dict):
        raise SystemExit(f"{path}: expected a dictionary fixture")
    return {key: (value.to(device) if isinstance(value, torch.Tensor) else value)
            for key, value in {**defaults, **fixture}.items()}


def run_interpolation(args) -> int:
    device = _device(args.device)
    dtype = args.dtype
    if args.features:
        features = _load_features(args.features, device)
        grid = features["grid"].to(device=device, dtype=dtype).contiguous()
        coordinates = features["coordinates"].to(device=device, dtype=torch.float32).contiguous()
        input_shape = tuple(int(v) for v in features["input_shape"])
        indices = features["indices"].to(device=device, dtype=torch.long).contiguous()
        source_rows = features["source_rows"].to(device=device, dtype=torch.long).contiguous()
        source = Path(args.features).name
    else:
        features = _synthetic_interpolation(args, device, dtype)
        grid, coordinates = features["grid"], features["coordinates"]
        input_shape, indices, source_rows = features["input_shape"], features["indices"], features["source_rows"]
        source = "seeded synthetic"

    if args.backend == "triton":
        _require_triton()
        if grid.device.type != "cuda":
            raise SystemExit("The Triton interpolation kernel needs a CUDA device.")
        from dinovol_2.ops.selected_interpolation import sample_selected

        def fn():
            return sample_selected(grid, coordinates, input_shape, indices, source_rows)
    else:
        def fn():
            return sample_selected_grid_points(grid, coordinates, input_shape, indices, source_rows, use_triton=False)

    parity = None
    if args.backend == "triton":
        expected = sample_selected_grid_points(grid, coordinates, input_shape, indices, source_rows, use_triton=False)
        parity = {"output": _parity(fn(), expected)}

    timing = _measure(fn, warmup=args.warmup, iterations=args.iterations, device=device,
                      backend=args.backend, dtype=args.dtype_name, profile=args.profile)
    timing.parity = parity
    _report(f"interpolation: source={source} rows={indices.numel()} dim={grid.shape[-1]} "
            f"grid={tuple(grid.shape[:4])} input={input_shape}", [timing])
    return 0


# --------------------------------------------------------------------------- #
# ibot


def _ibot_inputs(args, device, dtype):
    generator = _seeded_generator(device, args.seed)

    def features(rows, width, requires_grad=False):
        tensor = torch.randn((rows, width), device=device, dtype=dtype, generator=generator)
        if requires_grad:
            tensor.requires_grad_(True)
        return tensor.contiguous()

    return {
        "student_features": features(args.rows, args.dim, requires_grad=True),
        "student_weight": features(args.prototypes, args.dim, requires_grad=True),
        "teacher_features": features(args.rows, args.dim),
        "teacher_weight": features(args.prototypes, args.dim),
        "masks_weight": torch.full((args.rows,), 1.0 / args.rows, device=device, dtype=torch.float32),
        "normalizer": args.rows,
    }


def _ibot_run(loss_module, data, n_masked_tensor, teacher_temp, device):
    student_features, student_weight = data["student_features"], data["student_weight"]
    masks = torch.ones((int(data["normalizer"]), 1), device=device, dtype=torch.bool)

    def run():
        student_features.grad = None
        student_weight.grad = None
        log_prototype_scales = loss_module.sinkhorn_knopp_prototype_scales(
            data["teacher_features"], data["teacher_weight"], teacher_temp, n_masked_tensor)
        loss = loss_module.forward_masked_from_features(
            student_features, student_weight, data["teacher_features"], data["teacher_weight"],
            log_prototype_scales, teacher_temp, student_masks_flat=masks, masks_weight=data["masks_weight"])
        loss.backward()
        return loss

    return run


def run_ibot(args) -> int:
    device = _device(args.device)
    dtype = args.dtype
    if args.features:
        data = _load_features(args.features, device)
        for key in ("student_features", "student_weight", "teacher_features", "teacher_weight", "masks_weight"):
            data[key] = data[key].to(device=device, dtype=dtype if key != "masks_weight" else torch.float32)
        data["student_features"].requires_grad_(True)
        data["student_weight"].requires_grad_(True)
        data.setdefault("normalizer", int(data["student_features"].shape[0]))
        source = Path(args.features).name
    else:
        data = _ibot_inputs(args, device, dtype)
        source = "seeded synthetic"
    rows, dim = data["student_features"].shape
    prototypes = data["student_weight"].shape[0]

    if args.backend == "triton":
        _require_triton()
        if device.type != "cuda":
            raise SystemExit("The Triton iBOT kernels need a CUDA device.")
        if dtype not in (torch.float16, torch.bfloat16):
            raise SystemExit("The Triton iBOT kernels require float16 or bfloat16 features.")

    loss_module = iBOTPatchLoss(prototypes, masked_loss_chunk_size=args.chunk_size,
                                kernel_backend="triton" if args.backend == "triton" else "torch").to(device)
    if args.backend == "torch" and args.compile:
        loss_module.compile_kernels(backend="inductor", mode="default")
    n_masked_tensor = torch.tensor([rows], device=device, dtype=torch.long)
    run = _ibot_run(loss_module, data, n_masked_tensor, args.teacher_temp, device)

    parity = None
    if args.backend == "triton":
        reference_module = iBOTPatchLoss(prototypes, masked_loss_chunk_size=args.chunk_size,
                                         kernel_backend="torch").to(device)
        reference_data = {key: (value.detach().clone() if isinstance(value, torch.Tensor) else value)
                          for key, value in data.items() if key != "normalizer"}
        reference_data["normalizer"] = data["normalizer"]
        reference_data["student_features"].requires_grad_(True)
        reference_data["student_weight"].requires_grad_(True)
        reference_run = _ibot_run(reference_module, reference_data, n_masked_tensor, args.teacher_temp, device)
        with torch.no_grad():
            triton_scales = loss_module.sinkhorn_knopp_prototype_scales(
                data["teacher_features"], data["teacher_weight"], args.teacher_temp, n_masked_tensor)
            torch_scales = reference_module.sinkhorn_knopp_prototype_scales(
                reference_data["teacher_features"], reference_data["teacher_weight"], args.teacher_temp,
                n_masked_tensor)
        triton_loss = run()
        torch_loss = reference_run()
        parity = {
            "loss": _parity(triton_loss, torch_loss),
            "sinkhorn_log_scales": _parity(triton_scales, torch_scales),
            "d_student_features": _parity(data["student_features"].grad, reference_data["student_features"].grad),
            "d_student_weight": _parity(data["student_weight"].grad, reference_data["student_weight"].grad),
        }

    timing = _measure(run, warmup=args.warmup, iterations=args.iterations, device=device,
                      backend=args.backend, dtype=args.dtype_name, profile=args.profile)
    timing.parity = parity
    _report(f"ibot: source={source} rows={rows} dim={dim} prototypes={prototypes} "
            f"chunk_size={args.chunk_size} teacher_temp={args.teacher_temp}", [timing])
    return 0


# --------------------------------------------------------------------------- #
# CLI


def _add_common(parser: argparse.ArgumentParser, *, default_dtype: str) -> None:
    parser.add_argument("--backend", choices=("torch", "triton"), default="torch")
    parser.add_argument("--compile", action="store_true",
                        help="Compile the PyTorch reference with torch.compile (backend='inductor', mode='default').")
    parser.add_argument("--dtype", type=_dtype, default=_dtype(default_dtype))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--seed", type=int, default=0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bench_kernels", description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)

    channel_norm = subparsers.add_parser("channel_norm", help="CNN channel normalization kernel benchmark.")
    _add_common(channel_norm, default_dtype="bfloat16")
    channel_norm.add_argument("--dim", type=int, default=64, help="Channels.")
    channel_norm.add_argument("--spatial-size", type=int, default=32, help="D = H = W of the activation.")
    channel_norm.add_argument("--batch-size", type=int, default=2)
    channel_norm.add_argument("--eps", type=float, default=1e-6)
    channel_norm.add_argument("--residual", action="store_true", help="Fuse a residual add.")
    channel_norm.add_argument("--relu", action="store_true", help="Fuse a ReLU.")

    interpolation = subparsers.add_parser("interpolation", help="Cross-view interpolation + selection benchmark.")
    _add_common(interpolation, default_dtype="float32")
    interpolation.add_argument("--features", default=None, help="Fixture .pt written by validate_real_kernels.")
    interpolation.add_argument("--rows", type=int, default=6000, help="Selected points (synthetic input).")
    interpolation.add_argument("--dim", type=int, default=256, help="Feature channels (synthetic input).")
    interpolation.add_argument("--grid-size", type=int, default=24, help="Token grid side (synthetic input).")
    interpolation.add_argument("--points", type=int, default=2048, help="Points per view (synthetic input).")
    interpolation.add_argument("--source-size", type=int, default=192, help="Input voxel side (synthetic input).")

    ibot = subparsers.add_parser("ibot", help="Tiled iBOT loss + Sinkhorn + backward benchmark.")
    _add_common(ibot, default_dtype="bfloat16")
    ibot.add_argument("--features", default=None, help="Fixture .pt written by validate_real_kernels.")
    ibot.add_argument("--rows", type=int, default=6000, help="Masked rows (synthetic input).")
    ibot.add_argument("--dim", type=int, default=256, help="Bottleneck width (synthetic input).")
    ibot.add_argument("--prototypes", type=int, default=131072, help="Prototype count (synthetic input).")
    ibot.add_argument("--chunk-size", type=int, default=4096, help="Row chunk size.")
    ibot.add_argument("--teacher-temp", type=float, default=0.07)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.dtype_name = str(args.dtype).removeprefix("torch.")
    if args.command == "channel_norm":
        return run_channel_norm(args)
    if args.command == "interpolation":
        return run_interpolation(args)
    return run_ibot(args)


if __name__ == "__main__":
    sys.exit(main())
