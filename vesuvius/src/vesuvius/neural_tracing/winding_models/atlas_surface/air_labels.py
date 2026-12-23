"""Conservative air labels: voxels that are certainly not papyrus, used as background for the sheet band and the fibres.

A voxel is air only if all of these hold (`air_mask`):
  - its lightly smoothed CT is at most `FRAC` of the way from the scroll's air grey level to its papyrus grey level,
    and so is everything within `R_SOLID` voxels;
  - the AFV fibre model gives P(H), P(V) <= `P_MAX` everywhere within `R_KEEP` voxels (no AFV output counts as fibre);
  - no sheet or fibre label lies within `R_KEEP` voxels;
  - it is at least `R_KEEP` voxels inside the crop, and in a piece of at least `MIN_VOXELS` voxels.

The grey levels are per scroll, because many crops are too tightly packed to show an air peak of their own. Print them for
the training config (`air_levels`) with:

    python -u -m vesuvius.neural_tracing.winding_models.atlas_surface.air_labels --index <window_index.json> \
        --cache-dir <volume_cache>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

FRAC = 0.25
R_SOLID = 3.0
R_KEEP = 4.0
P_MAX_CODE = 24      # P <= 0.1 in the label store's code (`fiber_labels`: round(31 p) * 8, 255 = missing)
MIN_VOXELS = 500


@torch.no_grad()
def air_mask(ct: torch.Tensor, fiber_p: torch.Tensor, levels: torch.Tensor, labelled: torch.Tensor) -> torch.Tensor:
    """Air voxels of one crop, bool (Z, Y, X); CUDA only (vc_reader's exact distance transform, ~3 ms for 192³).

    ct: (Z, Y, X) CT without intensity augmentation; fiber_p: uint8 max of the AFV P(H) and P(V) codes;
    levels: (air, papyrus) grey levels, NaN = unknown (no air); labelled: bool, voxels with a sheet or fibre label."""
    from vc_reader import transforms as vt

    if not bool(torch.isfinite(levels).all()):
        return torch.zeros(ct.shape, dtype=torch.bool, device=ct.device)
    lo, hi = levels.float().to(ct.device)
    x = ct.float()
    smooth = vt.GaussianBlur(sigma=1.0, full_width=False, truncate=4)(x[None])[0]
    edt = vt.DistanceTransform(mode="inside")

    def farther(b: torch.Tensor, r: float) -> torch.Tensor:
        return torch.where(b.any(), edt((~b)[None])[0] > r, True)

    # A single clearly bright voxel also counts as solid, even where the smoothing hides it.
    solid = (smooth > lo + FRAC * (hi - lo)) | (x > lo + 2 * FRAC * (hi - lo))
    air = farther(solid, R_SOLID) & farther((fiber_p > P_MAX_CODE) | labelled, R_KEEP)
    m = int(R_KEEP)
    inner = torch.zeros_like(air)
    inner[m:-m, m:-m, m:-m] = True       # what lies just outside the crop is unknown
    air &= inner
    lab = vt.ConnectedComponents(connectivity=6)(air.to(torch.uint8)[None])[0].long()
    size = torch.bincount(lab.view(-1))
    return air & (size >= MIN_VOXELS)[lab]


def air_background_loss(logits: torch.Tensor, air: torch.Tensor, labelled_weight: torch.Tensor,
                        voxel_weight: float) -> torch.Tensor:
    """BCE towards 0 of `logits` (B, C, Z, Y, X) on `air` (B, Z, Y, X), summed over C and averaged over the batch.

    Each air voxel weighs `voxel_weight` relative to one voxel of the channel's labels in that crop, whose total weight is
    `labelled_weight` (B, C); all air voxels of a crop together weigh at most as much as those labels. The label losses
    themselves are per-crop means and stay as they are, so a crop that is mostly air does not dilute them."""
    n = air.sum(dim=(1, 2, 3)).float()[:, None]
    scale = torch.minimum(float(voxel_weight) / labelled_weight.float().clamp_min(1e-6), 1.0 / n.clamp_min(1.0))
    per = (F.softplus(logits.float()) * air[:, None]).sum(dim=(2, 3, 4))
    return (per * scale).sum(1).mean()


def grey_levels(hist: np.ndarray) -> tuple[int, int] | None:
    """(air, papyrus) grey levels from a 256-bin histogram of smoothed uint8 CT, or None without two clear peaks."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    peaks, _ = find_peaks(gaussian_filter1d(hist / max(hist.sum(), 1), 2), prominence=2e-4)
    if len(peaks) < 2 or peaks[0] >= 70 or peaks[1] - peaks[0] <= 30:
        return None
    return int(peaks[0]), int(peaks[1])


def main() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from scipy.ndimage import gaussian_filter
    from vc_reader.reader import open_zarr

    ap = argparse.ArgumentParser(description="Print the per-scroll air and papyrus grey levels for `air_levels`")
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--windows", type=int, default=20, help="random training windows per scroll")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    index = json.loads(args.index.read_text())
    lows: dict[int, list] = {}
    for w in index["train_windows"]:
        lows.setdefault(int(w["scroll_idx"]), []).append([int(v) for v in w["low_xyz"][::-1]])

    def one(k: int):
        s = index["scrolls"][k]
        vol = open_zarr(s["volume"], level=int(s.get("volume_level", 0)), cache_dir=args.cache_dir, threads=1,
                        connections=2, cache_writes=False)
        rng, hist = np.random.default_rng(k), np.zeros(256)
        for i in rng.permutation(len(lows[k]))[:args.windows]:
            z, y, x = (v + 48 for v in lows[k][i])
            ct = np.asarray(vol[z:z + 96, y:y + 96, x:x + 96])
            if ct.dtype != np.uint8:
                return s["scroll"], None
            g = gaussian_filter(ct.astype(np.float32), 1.0)[ct > 0]
            hist += np.bincount(np.rint(g).astype(int), minlength=256)
        return s["scroll"], grey_levels(hist)

    t0, out = time.time(), {}
    with ThreadPoolExecutor(args.workers) as ex:
        for i, (scroll, lv) in enumerate(ex.map(one, sorted(lows))):
            print(f"{i + 1}/{len(lows)} {scroll} {lv or 'no clear air peak: gets no air labels'} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if lv is not None:
                out[scroll] = list(lv)
    print(json.dumps({"air_levels": out}))


if __name__ == "__main__":
    main()
