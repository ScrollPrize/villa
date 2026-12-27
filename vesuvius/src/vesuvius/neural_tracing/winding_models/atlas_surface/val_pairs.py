"""Held-out check of neighbour conditioning: one crop predicted alone and again given the overlapping crop's prediction.

As in training, the neighbour lies one stride away along one axis and is itself predicted without a neighbour. A lower
overlap disagreement only helps if accuracy against the labels holds, since a crop can agree by copying mistakes; both
are recorded for the same crop with and without the neighbour.
"""
from __future__ import annotations

import numpy as np
import torch

from vesuvius.neural_tracing.winding_models.atlas_surface import neighbors

LABEL_METRICS = ("cert_anchor_recall", "extract_recall", "extract_err", "wrap_count_exact_acc")


def pair_windows(windows: list[dict], count: int) -> list[dict]:
    """Up to `count` high-Z windows with two or more certified wraps, evenly spread over the list (and so over ranks)."""
    eligible = [
        w for w in windows if w.get("val_source") == "highz"
        and len({int(k) for k in (w.get("wrap_ids") or {}).values() if int(k) >= 0}) >= 2
    ]
    picks = np.linspace(0, len(eligible) - 1, min(count, len(eligible))).round().astype(int) if eligible else []
    return [eligible[i] for i in picks]


def read_pairs(dataset, windows: list[dict], stride: int) -> dict:
    """`{(scroll, low_xyz): (neighbour CT, shift_zyx)}`, skipping windows without a readable neighbour.

    Sideways and upward shifts only: a neighbour of a high-Z window then stays above the training cutoff.
    """
    pairs = {}
    for w in windows:
        si, low = int(w["scroll_idx"]), np.asarray(w["low_xyz"][::-1], dtype=np.int64)
        shifts = [(0, 0, stride), (0, 0, -stride), (0, stride, 0), (0, -stride, 0), (stride, 0, 0)]
        for i in np.random.default_rng([si, *low.tolist()]).permutation(len(shifts)):
            ct = dataset._read_ct(dataset._get_volume(si), si, low + shifts[i])
            if ct is not None:
                pairs[dataset.scrolls[si]["scroll"], tuple(int(v) for v in w["low_xyz"])] = (
                    torch.from_numpy(np.ascontiguousarray(ct)), shifts[i])
                break
    return pairs


@torch.no_grad()
def score_pair(model, ct, out, index: int, alone: dict, pair, evaluate) -> tuple[dict, dict]:
    """Metrics and the fields to draw. `evaluate(out, index)` scores a prediction against the labels of this crop."""
    neighbor_ct, shift = pair
    source_ct = neighbor_ct[None].to(ct.device)
    with torch.amp.autocast(device_type=ct.device.type, dtype=torch.bfloat16, enabled=ct.device.type == "cuda"):
        source = model(source_ct)
        features = neighbors.prediction_features(source, source_ct)
        condition = torch.zeros_like(features)
        neighbors.add_neighbor(condition[0], features[0], shift)
        given = model(ct[None], neighbor=condition)
    phi = out["phi_192"][index:index + 1]
    metrics = {
        "pair_cubes": 1.,
        "pair_overlap_alone": float(neighbors.overlap_loss(phi, condition)),
        "pair_overlap_given": float(neighbors.overlap_loss(given["phi_192"], condition)),
    }
    with_neighbor = evaluate(given, 0)
    for key in LABEL_METRICS:
        metrics[f"pair_{key}_alone"], metrics[f"pair_{key}_given"] = alone[key], with_neighbor[key]
    return metrics, dict(phi_neighbor=source["phi_192"][0, 0], phi_alone=phi[0, 0], phi_given=given["phi_192"][0, 0],
                         ct_neighbor=source_ct[0], ct=ct, band=features[0, 1], shift=shift)


def pair_line(step: int, vm: dict) -> str:
    def change(key, fmt):
        return f"{vm.get(f'pair_{key}_alone', float('nan')):{fmt}}->{vm.get(f'pair_{key}_given', float('nan')):{fmt}}"

    return (f"[PAIR {step:06d}] {int(vm.get('pair_cubes', 0))} crops alone->given neighbour: "
            f"overlap={change('overlap', '.4f')} anchor_rec={change('cert_anchor_recall', '.2%')} "
            f"rec={change('extract_recall', '.2%')} err={change('extract_err', '.3f')}vx "
            f"wc_acc={change('wrap_count_exact_acc', '.2%')}")


def pair_figure_job(path, fields: dict, metrics: dict, title: str, z: int, y: int) -> dict:
    """Cut the drawn plane (the one holding the shift) out of the volumes, on the CPU."""
    shift = fields["shift"]
    vertical = shift[0] != 0
    plane = (lambda v, s=1: v[:, y // s]) if vertical else (lambda v, s=1: v[z // s])
    cut = {k: plane(fields[k]).float().cpu().numpy() for k in ("phi_neighbor", "phi_alone", "phi_given", "ct_neighbor", "ct")}
    return dict(path=path, title=title, metrics=metrics, band=plane(fields["band"], 2).float().cpu().numpy(),
                shift=(shift[0], shift[2]) if vertical else shift[1:],
                axes_names=("z", "x") if vertical else ("y", "x"), where=f"y={y}" if vertical else f"z={z}", **cut)


def save_pair_figure(*, path, title, metrics, band, shift, axes_names, where, phi_neighbor, phi_alone, phi_given,
                     ct_neighbor, ct) -> None:
    """Top: crop alone. Bottom: crop given its neighbour. Left: both crops in place. Middle: overlap. Right: disagreement."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    side = ct.shape[0]
    origin = [min(0, s) for s in shift]                     # canvas corner in this crop's frame
    canvas = np.zeros([side + abs(s) for s in shift], np.float32)
    at_crop, at_near = [-o for o in origin], [s - o for s, o in zip(shift, origin)]
    canvas[at_near[0]:at_near[0] + side, at_near[1]:at_near[1] + side] = ct_neighbor
    canvas[at_crop[0]:at_crop[0] + side, at_crop[1]:at_crop[1] + side] = ct
    lo, hi = np.percentile(canvas[canvas > 0], [2, 98]) if (canvas > 0).any() else (0, 1)
    box = [max(a, b) for a, b in zip(at_crop, at_near)]
    size = [side - abs(s) for s in shift]
    half = [slice(max(0, s) // 2, (side + min(0, s)) // 2) for s in shift]
    near = [slice(max(0, -s) // 2, (side + min(0, -s)) // 2) for s in shift]

    def lines(ax, phi, image, corner, color):
        phi = np.where(image > 0, phi, np.nan)
        if np.isfinite(phi).any():
            levels = np.arange(np.ceil(np.nanmin(phi)), np.floor(np.nanmax(phi)) + 1)
            if len(levels):
                rows, cols = (np.arange(side) + c for c in corner)
                ax.contour(cols, rows, phi, levels=levels, colors=color, linewidths=1.1, linestyles="solid")

    def position(phi):
        c = np.cos(2 * np.pi * phi)
        return (c[::2, ::2] + c[1::2, ::2] + c[::2, 1::2] + c[1::2, 1::2]) / 4

    fig, axes = plt.subplots(2, 3, figsize=(19, 12), layout="constrained")
    for row, (phi, name, key) in enumerate(((phi_alone, "alone", "alone"), (phi_given, "given its neighbour", "given"))):
        for ax in axes[row, :2]:
            ax.imshow(canvas, cmap="gray", vmin=lo, vmax=hi)
            lines(ax, phi_neighbor, ct_neighbor, at_near, "#00c8ff")
            lines(ax, phi, ct, at_crop, "#ff8c1a")
        axes[row, 0].add_patch(Rectangle((box[1] - .5, box[0] - .5), size[1], size[0], fill=False, ec="#ffe14d", lw=1.2, ls="--"))
        axes[row, 0].set_title(f"Crop predicted {name}")
        axes[row, 1].set(xlim=(box[1] - .5, box[1] + size[1] - .5), ylim=(box[0] + size[0] - .5, box[0] - .5))
        axes[row, 1].set_title("Overlap, enlarged")
        weight = band[tuple(near)] ** 2
        error = np.abs(position(phi)[tuple(half)] - position(phi_neighbor)[tuple(near)]) * weight
        im = axes[row, 2].imshow(error, cmap="magma", vmin=0, vmax=1)
        axes[row, 2].set_title(f"Disagreement on the neighbour's sheets\nwhole overlap {metrics[f'pair_overlap_{key}']:.4f} | "
                               f"anchor recall {metrics[f'pair_cert_anchor_recall_{key}']:.1%} | "
                               f"error {metrics[f'pair_extract_err_{key}']:.2f} vx")
        fig.colorbar(im, ax=axes[row, 2], fraction=.046)
        for ax in axes[row]:
            ax.set(xticks=[], yticks=[], xlabel=axes_names[1], ylabel=axes_names[0])
    axes[0, 0].legend(handles=[Line2D([], [], color="#00c8ff", label="neighbour's sheets"),
                               Line2D([], [], color="#ff8c1a", label="this crop's sheets")], loc="upper left")
    fig.suptitle(f"{title} | {where}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
