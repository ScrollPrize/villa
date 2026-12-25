"""Ordered inference over a rolling band of uint8 ZYX chunks."""

import numpy as np
import torch


def _tables(flat):
    """Match vc_reader robust normalization for uint8 bins, including linear ranks."""
    n = flat.size(1)
    count = torch.zeros((len(flat), 256), device=flat.device, dtype=torch.int32)
    count.scatter_add_(1, flat, count.new_ones(()).expand_as(flat))
    cumulative = count.cumsum(1)

    def percentile(q, values, counts=cumulative):
        index = n * q + (1 - q) - 1
        k = int(index)
        pair = torch.stack(((counts <= k).sum(1), (counts <= min(k + 1, n - 1)).sum(1)), 1)
        a, b = values.gather(1, pair).split(1, dim=1)
        t = index - k
        return b - (b - a) * (1 - t) if t >= .5 else a + (b - a) * t

    bins = torch.arange(256, device=flat.device, dtype=torch.double).expand_as(count)
    low, high = percentile(.01, bins), percentile(.99, bins)
    clipped = bins.clamp(low, high).float().double()
    centered = clipped - percentile(.5, clipped)
    deviations, order = centered.abs().sort(1)
    scale = 1.4826 * percentile(.5, deviations, count.gather(1, order).cumsum(1))
    # For zero MAD the reference sums squared differences in voxel order.
    exceptional = (scale < 1e-6) & (high != low)
    return (centered / scale.clamp_min(1e-6)).float(), count[:, 0] != n, exceptional[:, 0]


def _normalize(raw, normalize):
    indices = raw.flatten(1).int()
    table, keep, exceptional = _tables(indices)
    values = table.gather(1, indices).view_as(raw)
    del indices
    flags = torch.stack((keep, exceptional), 1).cpu().numpy()
    exceptional_rows = np.flatnonzero(flags[:, 1])
    if len(exceptional_rows):
        indices = torch.as_tensor(exceptional_rows, device=raw.device)
        patches = raw.index_select(0, indices).cpu().numpy()
        fixed = np.stack([normalize(p, "tifxyz_robust") for p in patches])
        values.index_copy_(0, indices, torch.from_numpy(fixed).to(raw.device))
    return values.unsqueeze(1), flags[:, 0]


def groups(blocks, depth, size, batch):
    count = max(batch, (16 * 1024**2 // (depth * size**2 * batch)) * batch)
    for offset in range(0, len(blocks), count):
        yield blocks[offset:offset + count]


@torch.inference_mode()
def predict(volume, layers, blocks, weights, configured, device, batch, normalize, probabilities):
    depth, height, width = len(layers), *volume.shape[1:]
    size = len(weights)
    start, reverse = int(min(layers)), layers[0] > layers[-1]
    rows = volume.chunks[1]
    result = np.zeros((height, width), dtype=np.uint8)
    top = end = 0

    def finish(stop):
        if stop > top:
            p, w = sums[:, :stop - top]
            p.div_(w.masked_fill_(w <= 1e-6, 1))
            result[top:stop] = p.clamp_(0, 1).mul_(255).byte().cpu().numpy()

    kernel = torch.from_numpy(weights).to(device)
    for part in groups(blocks, depth, size, batch):
        # Blocks are row-major. Future batches cannot contribute above the new band.
        if part[-1].y0 + size > end:
            first = part[0].y0 // rows * rows
            last = min(height, ((part[-1].y0 + size + rows - 1) // rows) * rows)
            finish(min(first, end))
            overlap = max(0, end - first)
            data = torch.empty((depth, last - first, width), device=device, dtype=torch.uint8)
            state = torch.zeros((2, last - first, width), device=device)
            if overlap:
                data[:, :overlap].copy_(source[:, -overlap:])
                state[:, :overlap].copy_(sums[:, -overlap:])
            source, sums, top, end = data, state, first, last
            for row in range(top + overlap, end, rows):
                strip = torch.from_numpy(np.asarray(volume[start:start + depth, row:row + rows, :]))
                source[:, row-top:row-top+rows].copy_(strip.flip(0) if reverse else strip)
                del strip
        windows = source.unfold(1, size, 1).unfold(2, size, 1).permute(1, 2, 0, 3, 4)
        y, x = torch.tensor([(b.y0 - top, b.x0) for b in part], device=device).T
        images, keep = _normalize(windows[y, x], normalize)
        del windows
        for i in range(0, len(part), batch):
            # Preserve the original batch boundaries even around empty patches.
            selected = np.flatnonzero(keep[i:i + batch]).tolist()
            if not selected:
                continue
            inputs = images[i:i + batch]
            if len(selected) != len(inputs):
                inputs = inputs[selected]
            with torch.autocast("cuda", dtype=configured.amp_dtype):
                logits = configured.model(inputs)
                tiles = probabilities(logits, image_hw=(size, size))[:, 0]
            # Separate multiplication and ordered additions avoid FMA and atomics.
            for j, tile in zip(selected, (tiles * kernel).unbind()):
                b = part[i + j]
                region = (slice(b.y0 - top, b.y0 - top + size), slice(b.x0, b.x0 + size))
                sums[0][region].add_(tile)
                sums[1][region].add_(kernel)
            del inputs
        del images
    finish(end)
    return result
