"""Native, per-rank CT augmentation for paired fine and context crops."""
from contextlib import nullcontext
from functools import lru_cache

import torch
from vc_reader import transforms as A


# Fixed order independent of JSON serialization. Noise is in fractions of the uint8 range.
_EFFECTS = ("Gamma", "LocalContrast", "BiasField", "LocalSmoothing", "OrientedBlur",
            "UnsharpMask", "LowResolution", "LocalGamma", "GaussianNoise")


def _operations(config):
    if not isinstance(config, dict) or not config or set(config) - {"GaussianBlur", *_EFFECTS}:
        raise ValueError("native_ct_aug must specify supported CT intensity transforms")
    ops = {}
    for name, options in config.items():
        if not isinstance(options, dict) or not 0 <= options.get("p", -1) <= 1:
            raise ValueError(f"native_ct_aug.{name} needs a probability p in [0,1]")
        args = {k: tuple(v) if isinstance(v, list) else v for k, v in options.items()}
        if name == "GaussianBlur":
            # Same kernel for the image and its support, as in the normalized CPU convolution.
            args.update(shared=True, shared_axes=True, boundary="nearest", truncate=4, full_width=False)
        ops[name] = getattr(A, name)(**args)
    return ops


def _run(pipeline, images, seeds):
    if images.is_cuda:
        return pipeline.batch({"image": images}, seeds=seeds, device=images.device)["image"]
    return torch.stack([pipeline({"image": x}, seed=seed)["image"] for x, seed in zip(images, seeds, strict=True)])


@lru_cache(maxsize=192)
def _orientation(device, flips, perm):
    # All choices were already sampled by the worker and applied to sparse and dense labels.
    axes = "".join(axis for axis, flip in zip("zyx", flips) if flip)
    ops = [A.Flip(axes=axes, p_axis=1.)] if axes else []
    if perm != (0, 1, 2):
        ops.append(A.Transpose(order="".join("zyx"[i] for i in perm)))
    return A.Pipeline(ops, backend=device.type, compact=False) if ops else None


class NativeCTAugment:
    """Construct in the trainer. Workers supply raw CT, exact orientation and two replay seeds."""

    def __init__(self, config):
        self.ops = _operations(config)
        self.pipelines = {}

    def _pipelines(self, device):
        if device not in self.pipelines:
            blur = self.ops.get("GaussianBlur")
            effects = [self.ops[k] for k in _EFFECTS if k in self.ops]
            self.pipelines[device] = (
                A.Pipeline([blur], backend=device.type, compact=False) if blur else None,
                A.Pipeline(effects, backend=device.type, compact=False) if effects else None,
            )
        return self.pipelines[device]

    @torch.no_grad()
    def __call__(self, batch, device):
        # A prefetched batch already owns its CUDA device. Only host batches need the rank's device.
        fine, context = batch["ct"], batch["context_ct"]
        if fine.device != context.device or fine.shape != context.shape:
            raise ValueError("Fine and context batches must share a device and shape")
        if fine.dtype != torch.uint8 or context.dtype != torch.uint8:
            raise ValueError("native_ct_aug expects raw uint8 CT at both resolutions")
        if not fine.is_cuda:
            fine = fine.to(device, non_blocking=True)
            context = context.to(fine.device, non_blocking=True)
        device = fine.device
        with torch.cuda.device(device) if fine.is_cuda else nullcontext():
            blur, effects = self._pipelines(device)
            views = torch.stack((fine, context), dim=1)
            aligned, seeds = [], []
            for pair, (flips, perm, pair_seeds) in zip(views, batch["ct_aug_plan"], strict=True):
                spatial = _orientation(device, tuple(flips), tuple(perm))
                pair = pair[:, None]
                aligned.append(_run(spatial, pair, [0, 0]) if spatial else pair.float())
                seeds.extend(pair_seeds)
            x = torch.cat(aligned).div_(255.)
            valid = x > 0
            if blur:
                # Separate seed stream so blur is independent of the first intensity effect.
                blurred = _run(blur, torch.cat((x, valid), dim=1), [s ^ (1 << 63) for s in seeds])
                x = (blurred[:, :1] / blurred[:, 1:].clamp_min(1e-4)).masked_fill_(~valid, 0.)
            if effects:
                x = _run(effects, x, seeds)
            # Zeros encode padding in both normalization and the losses.
            x = x.mul_(255.).round_().clamp_(1, 255).masked_fill_(~valid, 0).byte()
            batch["ct"] = x[::2, 0].contiguous()
            batch["context_ct"] = x[1::2, 0].contiguous()
            del batch["ct_aug_plan"]

            for ct_key, plan_key in (
                ("pair_ct", "pair_ct_aug_plan"),
                ("coarse_pair_ct", "coarse_pair_ct_aug_plan"),
            ):
                if ct_key in batch and plan_key in batch:
                    vols = batch[ct_key]
                    if vols.dtype != torch.uint8:
                        raise ValueError(f"native_ct_aug expects raw uint8 {ct_key}")
                    if vols.device != device:
                        vols = vols.to(device, non_blocking=True)
                    p_aligned, p_seeds = [], []
                    for vol, (flips, perm, v_seeds) in zip(vols, batch[plan_key], strict=True):
                        spatial = _orientation(device, tuple(flips), tuple(perm))
                        v1 = vol[None, None]
                        p_aligned.append(_run(spatial, v1, [0]) if spatial else v1.float())
                        p_seeds.extend(v_seeds)
                    px = torch.cat(p_aligned).div_(255.)
                    pvalid = px > 0
                    if blur:
                        pbl = _run(blur, torch.cat((px, pvalid), dim=1), [s ^ (1 << 63) for s in p_seeds])
                        px = (pbl[:, :1] / pbl[:, 1:].clamp_min(1e-4)).masked_fill_(~pvalid, 0.)
                    if effects:
                        px = _run(effects, px, p_seeds)
                    px = px.mul_(255.).round_().clamp_(1, 255).masked_fill_(~pvalid, 0).byte()
                    batch[ct_key] = px[:, 0].contiguous()
                    del batch[plan_key]
