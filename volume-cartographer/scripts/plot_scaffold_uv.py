#!/usr/bin/env python3
"""Draw the UV layout vc_scaffold_solve wrote (its `uv.output`) as a PDF.

    plot_scaffold_uv.py <uv.json> <out.pdf> [--mismatch-vx 20] [--row-aspect 5]

The fibers as laid out on the unrolled sheet, to scale in voxels: H fibers red,
V fibers blue, the winding borders grey with their numbers, U wrapped into rows
about --row-aspect times as wide as high. A same-winding
crossing whose two fibers lie farther apart than --mismatch-vx is drawn as a
black connection with that distance.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("uv")
    parser.add_argument("pdf")
    parser.add_argument("--mismatch-vx", type=float, default=20.0)
    parser.add_argument("--row-aspect", type=float, default=5.0)
    parser.add_argument("--preview", help="also write a small raster image here")
    args = parser.parse_args()

    uv = json.load(open(args.uv))
    fibers, crossings = uv["fibers"], uv["crossings"]
    lines = {0: [], 1: []}
    for family, us, vs in zip(fibers["family"], fibers["line_u_vx"], fibers["line_v_vx"]):
        lines[family].append(np.column_stack([us, vs]))
    every = np.concatenate(lines[0] + lines[1])
    lo, hi = every.min(0), every.max(0)
    pad = 0.02 * (hi[1] - lo[1])
    # Rows of equal U length, to scale, each about --row-aspect times as wide as high.
    rows = max(1, int(np.ceil((hi[0] - lo[0]) / (args.row_aspect * (hi[1] - lo[1] + 2 * pad)))))
    span = (hi[0] - lo[0]) / rows
    width_in = 40.0
    row_in = width_in * (hi[1] - lo[1] + 2 * pad) / (span + 2 * pad)
    figure, grid = plt.subplots(rows, 1, figsize=(width_in, rows * (row_in + 0.6) + 0.8), squeeze=False)

    borders = np.concatenate([[0.0], np.cumsum(uv["widths_vx"])])
    shift = uv.get("winding_shift", 0)
    du, dv = np.array(crossings["du_vx"]), np.array(crossings["dv_vx"])
    at = np.column_stack([crossings["u_a_vx"], crossings["v_a_vx"]])
    same = (np.array(crossings["parallel"]) == 0) & (np.array(crossings["target"]) == 0)
    distance = np.hypot(du, dv)
    far = same & (distance > args.mismatch_vx)
    for row, axes in enumerate(grid[:, 0]):
        left, right = lo[0] + row * span - pad, lo[0] + (row + 1) * span + pad
        for k, border in enumerate(borders):
            if left <= border <= right:
                axes.axvline(border, color="0.8", linewidth=0.4, zorder=0)
                axes.text(border, hi[1] + pad * 0.9, f" {k - shift}", fontsize=7, color="0.45", va="top")
        axes.add_collection(LineCollection(lines[0], colors="#d62728", linewidths=0.4))
        axes.add_collection(LineCollection(lines[1], colors="#1f77b4", linewidths=0.4))
        axes.scatter(at[same, 0], at[same, 1], s=1.0, color="0.2", linewidths=0, zorder=3)
        axes.add_collection(LineCollection([[p, p + d] for p, d in zip(at[far], np.column_stack([du, dv])[far])],
                                           colors="black", linewidths=0.9, zorder=4))
        for p, d in zip(at[far], distance[far]):
            if left <= p[0] <= right:
                axes.text(p[0], p[1], f" {d:.0f}", fontsize=5, zorder=5)
        axes.set_xlim(left, right)
        axes.set_ylim(lo[1] - pad, hi[1] + pad)
        axes.set_aspect("equal")
        axes.set_ylabel("V, height (vx)")
    grid[-1, 0].set_xlabel("U along the unrolled sheet (voxels); grey: winding borders with their numbers")
    grid[0, 0].set_title(f"UV layout: {len(lines[0])} H fibers (red), {len(lines[1])} V fibers (blue), "
                         f"{int(same.sum())} same-winding crossings (dots), {int(far.sum())} farther apart than "
                         f"{args.mismatch_vx:g} vx (black, distance in vx; largest {distance[same].max():.0f} vx)",
                         fontsize=10)
    figure.tight_layout()
    figure.savefig(args.pdf)
    if args.pdf.endswith(".pdf") and args.preview:
        figure.savefig(args.preview, dpi=30)
    print(f"{args.pdf}: {len(lines[0])} H, {len(lines[1])} V, same-winding {int(same.sum())}, "
          f"over {args.mismatch_vx:g} vx: {int(far.sum())}, U {lo[0]:.0f}..{hi[0]:.0f}, V {lo[1]:.0f}..{hi[1]:.0f}")


if __name__ == "__main__":
    main()
