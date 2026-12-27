"""Display a shared context prediction and its central fine field in the same winding frame."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def _aligned_context(phi_context, phi_fine, ct, *, fine_origin_cells=None):
    """Fix only the free sign and offset for display. Preserve the size of a turn."""
    side = ct.shape[0]
    # Both CT arrays have the same side. Each context pixel covers two fine voxels.
    coarse = F.interpolate(torch.as_tensor(phi_context)[None, None].float(), size=ct.shape,
                           mode="trilinear", align_corners=False)[0, 0].numpy()
    if fine_origin_cells is None:
        oz = oy = ox = side // 4
    else:
        oz, oy, ox = (8 * int(v) for v in fine_origin_cells)
    half = side // 2
    center = coarse[oz : oz + half, oy : oy + half, ox : ox + half]
    fine = F.avg_pool3d(torch.as_tensor(phi_fine)[None, None].float(), 2)[0, 0].numpy()
    support = F.avg_pool3d(torch.as_tensor(ct)[None, None].float().ne(0).float(), 2)[0, 0].numpy()
    valid = (support == 1) & np.isfinite(center) & np.isfinite(fine)
    if not valid.any():
        return coarse, "No valid overlap for alignment"
    x, y = center[valid], fine[valid]
    sign = -1 if np.sum((x - x.mean()) * (y - y.mean())) < 0 else 1
    offset = float(np.median(y - sign * x))
    return sign * coarse + offset, f"Display alignment   sign {sign:+d}   offset {offset:+.2f} turns"


def save_context_figure(path, ct, phi_fine, context_ct, phi_context, title, z_slice, y_slice, *, fine_origin_cells=None):
    """One row per orthogonal slice. The fourth panel magnifies the boxed region."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.colors import Normalize

    side = ct.shape[0]
    coarse, alignment = _aligned_context(phi_context, phi_fine, ct, fine_origin_cells=fine_origin_cells)
    if fine_origin_cells is None:
        mids = (side // 4, side // 4, side // 4)
    else:
        mids = tuple(8 * int(v) for v in fine_origin_cells)
    limits = []
    windows = []
    for image, field in ((context_ct, coarse), (ct, phi_fine)):
        valid = (image > 0) & np.isfinite(field)
        limits.append(np.percentile(field[valid], [.1, 99.9]) if valid.any() else [-1, 1])
        windows.append(np.percentile(image[valid], [1, 99]) if valid.any() else [0, 255])
    low, high = int(np.floor(np.min(limits))), int(np.ceil(np.max(limits)))
    high = max(high, low + 1)
    norm = Normalize(low, high)
    cmap = plt.get_cmap("turbo")
    levels = np.arange(low, high + 1, max(1, int(np.ceil((high - low) / 64))))
    fig, axes = plt.subplots(3, 4, figsize=(16, 13.4), facecolor="#101923")
    fig.subplots_adjust(left=.05, right=.96, top=.89, bottom=.073, hspace=.045, wspace=.035)
    fig.suptitle(title, y=.981, color="white", fontsize=17, fontweight="bold")
    fig.text(.5, .943, f"Context {2*side}³  ·  {phi_context.shape[0]}³ grid   |   "
             f"Box {side}³   |   {alignment}", ha="center", color="#b9cbdc", fontsize=11)
    for ax, label in zip(axes[0], ("Context CT", "Coarse field  ·  turns", "Coarse contours", "Fine contours  ·  2× zoom")):
        ax.set_title(label, fontsize=13, color="white", pad=9)
    for axis, (plane, index) in enumerate(zip(("XY", "XZ", "YZ"), (z_slice, y_slice, side // 2))):
        ci = mids[axis] + index // 2
        other = [a for a in range(3) if a != axis]
        rect_y, rect_x = mids[other[0]], mids[other[1]]
        axes[axis, 0].text(-.05, .5, f"{plane}   ·   {'ZYX'[axis]} = {index}", transform=axes[axis, 0].transAxes,
                           ha="center", va="center", rotation=90, fontsize=12, color="white")
        for col, ax in enumerate(axes[axis]):
            zoom = col == 3
            img = (ct if zoom else context_ct).take(index if zoom else ci, axis=axis)
            phi = (phi_fine if zoom else coarse).take(index if zoom else ci, axis=axis)
            values = np.ma.masked_where((img == 0) | ~np.isfinite(phi), phi)
            vmin, vmax = windows[int(zoom)]
            ax.imshow(img, cmap="gray", vmin=vmin, vmax=max(vmin + 1, vmax), interpolation="nearest")
            if col == 1:
                ax.imshow(values, cmap=cmap, norm=norm, interpolation="nearest")
            elif col >= 2 and values.count():
                visible = levels[(levels > values.min()) & (levels < values.max())]
                if len(visible):
                    ax.contour(values, levels=visible, colors=cmap(norm(visible)), linewidths=1.35)
            if not zoom:
                for color, width in (("black", 2.8), ("white", 1.4)):
                    ax.add_patch(Rectangle((rect_x - .5, rect_y - .5), side // 2, side // 2, fill=False,
                                           edgecolor=color, linewidth=width, linestyle="--"))
            ax.set_axis_off()
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([.22, .044, .56, .011]),
                       orientation="horizontal")
    bar.ax.tick_params(colors="white", labelsize=9)
    bar.set_label("Winding number in the fine field's frame", color="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=135, facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)
