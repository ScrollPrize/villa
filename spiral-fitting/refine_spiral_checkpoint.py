#!/usr/bin/env python3
"""Move a fitted Spiral checkpoint onto TIFXYZ patches, without training.

    python refine_spiral_checkpoint.py checkpoint_fitted.ckpt patches/ refined/

A patch follows one sheet, so in a perfect fit all its points lie on one winding. This script
measures how far each patch is from the winding nearest to it and solves once for one smooth
radial shift of all windings that closes these distances. That takes minutes on a CPU.
``refined/`` receives:

    checkpoint_refined.ckpt            the checkpoint with new gap logits
    windings/spiral-checkpoint.tifxyz  the moved windings as one surface
    report.json                        patch area on one winding, before and after
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import torch
import torch.nn.functional as F

from checkpoint_io import load_checkpoint_cpu, model_state_sha256
from devices import fit_device
from fit_session import fit_level_scale
from flatten_spiral_checkpoint import (
    _build_model, _checkpoint_config, _export_source_surface, _resolve_umbilicus)
from gap_parameterization import inverse_softplus
from satisfaction_metrics import get_patch_satisfied_areas
from spiral_helpers import prepare_patch_for_fit
from tifxyz import load_tifxyz


TWO_PI = 2.0 * np.pi
CHUNK_SIZE = 16384  # points transformed at once

# A patch longer than this is cut into tiles: no tile may reach further than half a turn from its
# middle, and a large patch should count more than a small one.
MAX_TILE_SIZE = 1000.0  # voxels
POINTS_PER_TILE = 40

# The shift is solved on a grid over angle, z and radius. These values were tuned once, on
# Scroll 1, and then kept for every other scroll.
GRID_ANGLES = 64  # nodes per turn
GRID_Z_STEP = 133.13512  # voxels
GRID_RADIUS_STEP = 0.5  # windings
RADIAL_STIFFNESS = 0.22126  # the stiffness along angle and z is 1
PULL_TO_ZERO = 0.01
OUTLIER_DISTANCE = 0.12245  # windings; points further off count less
WORST_TILES_LEFT_OUT = 0.2
APPLIED_PART = 0.75

# The model keeps a minimum gap between windings. If the shift asks for less in more places than
# this, the patches and the fit do not belong together.
MAX_CLOSED_GAPS = 0.005


def _load_patches(root: Path, z_begin: int, z_end: int, erode_cells: int):
    """Load the patches that reach into the z range, prepared as the fit prepares them."""
    folders = [meta.parent for meta in sorted(root.glob("*/meta.json"))]
    patches = []
    for folder in folders:
        try:
            patch = load_tifxyz(str(folder))
        except AssertionError:  # not one whole grid cell: the fit leaves such a patch out too
            continue
        if prepare_patch_for_fit(patch, z_begin, z_end, erode_cells) is None:
            patches.append(patch)
    if not patches:
        raise ValueError(f"no TIFXYZ patch in {root} reaches into z [{z_begin}, {z_end})")
    print(f"[refine] {len(patches)} of {len(folders)} patches in {root} can be used", flush=True)
    return patches


def _sample_tiles(patches, z_begin: int, z_end: int):
    """Return points spread evenly over each tile, and the number of the tile of each point."""
    points = []
    for patch in patches:
        rows, columns = (
            np.array_split(np.arange(count), 1 + int((count - 1) / scale // MAX_TILE_SIZE))
            for count, scale in zip(patch.zyxs.shape[:2], patch.scale.tolist()))
        for i, j in itertools.product(rows, columns):
            tile = patch.zyxs[i[0]:i[-1] + 1, j[0]:j[-1] + 1]
            tile = tile[(tile[..., 0] >= z_begin) & (tile[..., 0] < z_end)]
            if len(tile) >= 4:
                chosen = np.linspace(0, len(tile) - 1, POINTS_PER_TILE).astype(int)
                points.append(tile[np.unique(chosen)])
    if not points:
        raise ValueError("the patches have too few points in the z range")
    return torch.cat(points), np.repeat(np.arange(len(points)), [len(p) for p in points])


class _ShiftGrid:
    """Nodes over angle (which goes round), z and radius that carry the shift."""

    def __init__(self, z_begin, z_end, inner_radius, outer_radius):
        self.first_z = z_begin - GRID_Z_STEP
        self.first_radius = inner_radius - 3 * GRID_RADIUS_STEP
        self.shape = (GRID_ANGLES,
                      math.ceil((z_end - z_begin) / GRID_Z_STEP) + 3,
                      math.ceil((outer_radius - inner_radius) / GRID_RADIUS_STEP) + 7)

    def interpolation(self, angle, z, radius):
        """Sparse matrix that turns values at the nodes into trilinear values at points."""
        num_angles, num_z, num_radii = self.shape
        position = np.stack([
            (angle % TWO_PI) / TWO_PI * num_angles,
            np.clip((z - self.first_z) / GRID_Z_STEP, 0, num_z - 1 - 1e-6),
            np.clip((radius - self.first_radius) / GRID_RADIUS_STEP, 0, num_radii - 1 - 1e-6)])
        a, b, c = np.floor(position).astype(np.int64)
        u, v, w = position - np.floor(position)
        nodes, weights = [], []
        for i, j, k in itertools.product((0, 1), repeat=3):
            nodes.append((((a + i) % num_angles) * num_z + b + j) * num_radii + c + k)
            weights.append((u if i else 1 - u) * (v if j else 1 - v) * (w if k else 1 - w))
        return scipy.sparse.csr_matrix(
            (np.stack(weights, 1).ravel(), np.stack(nodes, 1).ravel(),
             np.arange(0, 8 * len(angle) + 1, 8)), shape=(len(angle), math.prod(self.shape)))

    def stiffness(self):
        """Sparse matrix of the cost of differences between neighbouring nodes."""
        def along(count, goes_round=False):
            step = np.roll(np.eye(count), 1, axis=1) - np.eye(count)
            step = step if goes_round else step[:-1]
            return scipy.sparse.csr_matrix(step.T @ step)

        num_angles, num_z, num_radii = self.shape
        cost = scipy.sparse.kronsum(RADIAL_STIFFNESS * along(num_radii), along(num_z))
        cost = scipy.sparse.kronsum(cost, along(num_angles, goes_round=True))
        return cost + PULL_TO_ZERO * scipy.sparse.identity(math.prod(self.shape))


def _median_per_tile(values, tile_ids):
    order = np.lexsort((values, tile_ids))
    counts = np.bincount(tile_ids)
    return values[order][np.cumsum(counts) - counts + (counts - 1) // 2]


def _solve_shift(spiral_zyxs, dr_per_winding, tile_ids, z_begin, z_end):
    """Return the grid and the shift at its nodes, in windings, for points in spiral space."""
    z, y, x = spiral_zyxs.T
    angle = np.arctan2(y, x) % TWO_PI
    radius = np.hypot(y, x) / dr_per_winding
    # Along a winding the radius grows by one winding per turn. Without that growth the winding
    # number is left, which is a whole number wherever the fit is perfect.
    middle = np.arctan2(np.bincount(tile_ids, np.sin(angle)),
                        np.bincount(tile_ids, np.cos(angle))) % TWO_PI
    middle = middle[tile_ids]
    winding = radius - (middle + (angle - middle + np.pi) % TWO_PI - np.pi) / TWO_PI
    # THE IDEA: a tile belongs on the whole winding nearest to it. What each of its points lacks
    # to that winding is the shift wanted at that place.
    wanted = np.rint(_median_per_tile(winding, tile_ids))[tile_ids] - winding

    grid = _ShiftGrid(z_begin, z_end, *np.quantile(radius, (0.0005, 0.9995)))
    at_points = grid.interpolation(angle, z, radius)
    stiffness = grid.stiffness()

    def least_squares(shift, use):
        """The smooth shift nearest to the wanted one; outliers count less in each round."""
        trust = 1.0
        for _ in range(6):
            weight = use * trust
            matrix = (at_points.T @ scipy.sparse.diags(weight) @ at_points + stiffness).tocsr()
            shift, _ = scipy.sparse.linalg.cg(
                matrix, at_points.T @ (weight * wanted), x0=shift, rtol=1e-5, maxiter=800,
                M=scipy.sparse.diags(1.0 / matrix.diagonal()))
            missing = np.abs(at_points @ shift - wanted)
            trust = 1.0 / (1.0 + (missing / OUTLIER_DISTANCE) ** 2)
        return shift

    shift = least_squares(np.zeros(at_points.shape[1]), np.ones(len(wanted)))
    # Some patches are wrong: leave out the tiles that fit worst and solve again.
    missing = _median_per_tile(np.abs(wanted - at_points @ shift), tile_ids)
    good = missing <= np.quantile(missing, 1 - WORST_TILES_LEFT_OUT)
    shift = least_squares(shift, good[tile_ids].astype(float))
    return grid, APPLIED_PART * shift.reshape(grid.shape)


def _shifted_gap_logits(transform, dr_per_winding, grid, shift):
    """Write the shift into the gap logits, which place the windings in the checkpoint.

    The new gap between two windings is the distance, in the old fit, between the two places that
    the shift moves onto them. Also returns the fraction of gaps the model would not allow.
    """
    gaps = transform.inv.parts[0]  # GapExpandingTransform
    logits = torch.empty_like(gaps.params.logits)
    num_z, num_logits = logits.shape[2:]
    # Winding and turn (0 to 1) of every logit of a row, as GapExpandingTransform reads them.
    first = gaps.params.winding_first_logit_idx.cpu().numpy().astype(np.float64)
    position = np.arange(num_logits) * (first[-1] / (num_logits - 1))
    winding = np.minimum(np.searchsorted(first, position, side="right") - 1, len(first) - 2)
    turn = (position - first[winding]) / np.diff(first)[winding]
    angle = turn * TWO_PI

    def old_radius(z, radius):
        source = radius
        for _ in range(10):  # find the place that the shift moves to this radius
            source = radius - grid.interpolation(angle, z, source) @ shift.ravel()
        source = np.where(radius < 1, radius, source)  # the model fixes winding 0
        zyxs = np.stack([z, np.sin(angle) * source * dr_per_winding,
                         np.cos(angle) * source * dr_per_winding], axis=-1)
        zyxs = gaps(torch.as_tensor(zyxs, dtype=torch.float32, device=logits.device))
        return torch.linalg.norm(zyxs[:, 1:], dim=-1).cpu().double()

    closed = 0
    smallest = gaps.min_gap + 0.05
    bias = torch.tensor(gaps.softplus_bias, dtype=torch.float64)
    for row, z in enumerate(np.linspace(float(gaps.min_z), float(gaps.max_z), num_z)):
        z = np.full(num_logits, z)
        gap = old_radius(z, winding + turn + 1) - old_radius(z, winding + turn)
        closed += int((gap < smallest).sum())
        # The inverse of gap_parameterization.lower_bounded_gap.
        ratio = (gap.clamp_min(smallest) - gaps.min_gap) / (dr_per_winding - gaps.min_gap)
        latent = (inverse_softplus(ratio * F.softplus(bias)) - bias) / gaps.softplus_scale
        logits[0, 0, row] = latent / gaps.gap_expander_lr_scale
    return logits.cpu(), closed / logits.numel()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Move a fitted Spiral checkpoint onto TIFXYZ patches, without training.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("patches", type=Path, help="folder of TIFXYZ patches")
    parser.add_argument("output", type=Path)
    parser.add_argument("--held-out", type=Path,
                        help="folder of TIFXYZ surfaces to measure on but not to use")
    parser.add_argument("--umbilicus", type=Path,
                        help="umbilicus.json (auto-detected when omitted)")
    parser.add_argument("--device", default="cpu",
                        help="Torch device of the model (default: cpu)")
    parser.add_argument("--voxel-size-um", type=float, default=9.6,
                        help="source voxel size written to TIFXYZ metadata (default: 9.6)")
    return parser.parse_args(argv)


@torch.inference_mode()
def main(argv=None) -> int:
    args = _parse_args(argv)
    checkpoint_path = args.checkpoint.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    device = fit_device(args.device)
    umbilicus = _resolve_umbilicus(checkpoint_path, args.umbilicus)
    checkpoint = load_checkpoint_cpu(str(checkpoint_path))
    config = _checkpoint_config(checkpoint)
    if fit_level_scale(config) != 1:
        raise ValueError("fits of a coarser volume level are not supported")
    z_range = int(checkpoint["z_begin"]), int(checkpoint["z_end"])

    erode_cells = int(config.get("patch_erode_patches", 0))
    surfaces = {"patches": _load_patches(args.patches, *z_range, erode_cells)}
    if args.held_out is not None:
        surfaces["held_out"] = _load_patches(args.held_out, *z_range, 0)
    report = {name: {"count": len(patches)} for name, patches in surfaces.items()}

    def measure(model, when):
        for name, patches in surfaces.items():
            _, satisfied, total, *_ = get_patch_satisfied_areas(
                model.get_slice_to_spiral_transform(), model.get_dr_per_winding(),
                patches, *z_range)
            fraction = float(satisfied.sum() / total.sum())
            report[name][f"satisfied_area_{when}"] = round(fraction, 4)
            print(f"[refine] {when}: {fraction:.2%} of the area of {len(patches)} {name} "
                  "lies on one winding", flush=True)

    model = _build_model(checkpoint, config, umbilicus, device)
    measure(model, "before")
    transform = model.get_slice_to_spiral_transform()
    dr_per_winding = float(model.get_dr_per_winding())
    points, tile_ids = _sample_tiles(surfaces["patches"], *z_range)
    spiral_zyxs = torch.cat([transform(p.to(device)).cpu() for p in points.split(CHUNK_SIZE)])
    grid, shift = _solve_shift(
        spiral_zyxs.numpy().astype(np.float64), dr_per_winding, tile_ids, *z_range)
    logits, closed = _shifted_gap_logits(transform, dr_per_winding, grid, shift)
    if closed > MAX_CLOSED_GAPS:
        raise RuntimeError(f"{closed:.1%} of the gaps between windings would close: "
                           "the patches and the fit do not belong together")
    del model, transform

    state = {**checkpoint["spiral_and_transform"], "gap_expander_params.logits": logits}
    checkpoint = {**checkpoint, "spiral_and_transform": state,
                  "model_state_sha256": model_state_sha256(state, (), *z_range)}
    model = _build_model(checkpoint, config, umbilicus, device)
    measure(model, "after")
    del model

    output.mkdir(parents=True)
    torch.save(checkpoint, output / "checkpoint_refined.ckpt")
    _export_source_surface(checkpoint, config, umbilicus, output / "windings", device=device,
                           voxel_size_um=args.voxel_size_um, chunk_size=CHUNK_SIZE)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
