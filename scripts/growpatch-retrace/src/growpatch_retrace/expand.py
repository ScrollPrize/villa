"""Continue beyond a reviewed chart while freezing the complete old rectangle.

Reconstruct the larger chart from the same measurement and frame. Cut away
incompatible new seams and disconnected new faces. Never touch a previous
coordinate, abstention or diagnostic. No assumptions about sheet identity.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from .geometry import cells, incident, inspect, Unsupported
from .mesh import channel, fingerprint, read_xyz, verify, write
from .solver import Result, retrace
from .volume import volume

MAPS = ("measured", "agreement", "spread", "support", "heights")
FIELDS = (
    "seed",
    "frame",
    "shape",
    "origin",
    "volume_id",
    "voxel_um",
    "input_dtype",
    "input_sha256",
    "kind",
)


def _window(parent, child):
    n, m = len(parent), len(child)
    if not (
        17 <= n < m <= 129
        and n % 2
        and m % 2
        and parent.shape == (n, n, 3)
        and child.shape == (m, m, 3)
    ):
        raise ValueError("expected a larger concentric chart, up to extent 128")
    d = (m - n) // 2
    return np.s_[d : d + n, d : d + n]


def _keep(keep, frozen):
    """Remove isolated faces and any extra faces accidentally implied by their corners."""
    c = len(keep) // 2
    while True:
        group, _ = nd.label(cells(keep))
        seeds = np.unique(group[c - 1 : c + 1, c - 1 : c + 1])
        seeds = seeds[seeds > 0]
        if len(seeds) != 1:
            raise Unsupported("ambiguous anchor face")
        old_component = group == seeds[0]
        retained = incident(old_component)
        stray = cells(retained) & ~old_component
        if not stray.any():
            return retained
        cut = incident(stray) & ~frozen
        if not cut.any():
            raise Unsupported("cannot remove a disconnected face")
        keep = retained & ~cut


def change(old, large):
    """Count changes a straight rerun would make to the reviewed area."""
    sub = large[_window(old, large)]
    v = (old >= 0).all(-1)
    w = (sub >= 0).all(-1)
    move = np.linalg.norm((old[v & w].astype(float) - sub[v & w]), axis=-1)
    return dict(
        accepted=int(v.sum()),
        filled=int((~v & w).sum()),
        dropped=int((v & ~w).sum()),
        moved=int((move > 0).sum()),
        moved_quarter_voxel=int((move > 0.25).sum()),
        moved_two_voxels=int((move > 2).sum()),
        max_motion=float(np.max(move, initial=0.0)),
    )


def preserve(old, large, seed, shape, origin):
    """Return a new Result. Positions outside the protected center are a subset of large."""
    if not np.allclose(old.axes, large.axes, rtol=0, atol=1e-10):
        raise ValueError("different sample frames")
    for t in (old, large):
        inspect(t.xyz, seed, old.axes, shape, origin)
    sl = _window(old.xyz, large.xyz)
    xyz = large.xyz.copy()
    xyz[sl] = old.xyz
    protected = np.zeros(xyz.shape[:2], dtype=bool)
    protected[sl] = True
    keep = (xyz >= 0).all(-1)
    # A new face can appear even if its outside edge occurred only between
    # two isolated vertices in the large chart. Check all potential edges.
    height = (xyz.astype("d") - seed) @ old.axes[2]
    drop = np.zeros_like(keep)
    for a, b in [(np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])]:
        bad = keep[a] & keep[b] & (np.abs(height[a] - height[b]) > 3.94)
        drop[a] |= bad & ~protected[a]
        drop[b] |= bad & ~protected[b]
    keep = _keep(keep & ~drop, protected)
    xyz[~keep] = -1
    if xyz[sl].tobytes() != old.xyz.tobytes():
        raise Unsupported("old selection cannot be retained")
    geom = inspect(xyz, seed, old.axes, shape, origin)
    if geom["quads"] <= int(cells((old.xyz >= 0).all(-1)).sum()):
        raise Unsupported("no additional connected faces")
    diag = {}
    for key in MAPS:
        data = getattr(large, key).copy()
        data[sl] = getattr(old, key)
        diag[key] = data
    return Result(
        xyz=xyz,
        valid=keep,
        axes=old.axes.copy(),
        geometry=geom,
        profiles=max(old.profiles, large.profiles),
        **diag,
    )


def load(parent, expected):
    parent = Path(parent)
    if parent.is_symlink() or not expected:
        raise ValueError(
            "an ordinary parent folder and its independent digest are required"
        )
    r = verify(parent, expected)
    xyz = read_xyz(parent / "surface")
    data = {k: channel(parent / "diagnostics" / (k + ".tif")) for k in MAPS}
    if fingerprint(xyz) != r["xyz_sha256"]:
        raise ValueError("parent changed")
    return r, Result(
        xyz=xyz,
        valid=(xyz >= 0).all(-1),
        axes=np.array(r["frame"]),
        geometry=r["geometry"],
        profiles=r["profiles"],
        **data,
    )


def verify_pair(parent, result, old_sha, new_sha):
    a, x = load(parent, old_sha)
    b, y = load(result, new_sha)
    if not all(a[k] == b[k] for k in FIELDS):
        raise ValueError("different source or frame")
    link = b.get("anchor")
    if not isinstance(link, dict) or link.get("parent_sha256") != old_sha:
        raise ValueError("different parent")
    sl = _window(x.xyz, y.xyz)
    for k in ("xyz", *MAPS):
        if getattr(y, k)[sl].tobytes() != getattr(x, k).tobytes():
            raise ValueError("reviewed region changed")
    added = y.geometry["quads"] - x.geometry["quads"]
    if added <= 0:
        raise ValueError("no growth")
    return dict(
        fixed_vertices=x.geometry["vertices"],
        fixed_positions=x.valid.size,
        added_quads=added,
        verified=True,
    )


def apply(opt):
    if opt.action == "verify":
        return verify_pair(opt.parent, opt.output, opt.parent_sha, opt.expected)
    for src in (opt.parent, opt.volume):
        if opt.output.resolve().is_relative_to(src.resolve()):
            raise ValueError("keep the output outside the sources")
    if opt.output.exists() or opt.output.is_symlink():
        raise FileExistsError(opt.output)
    r, old = load(opt.parent, opt.parent_sha)
    if opt.extent <= len(old.xyz) - 1:
        raise ValueError("increase extent")
    a, o = volume(opt.volume, opt.box, opt.origin, nrrd_axes=opt.nrrd_axes)
    if (
        list(a.shape) != r["shape"]
        or a.dtype.str != r["input_dtype"]
        or list(o) != r["origin"]
        or fingerprint(a) != r["input_sha256"]
    ):
        raise ValueError("use the same volume crop and origin")
    p = np.array(r["seed"])
    u, v, n = old.axes
    large = retrace(
        a, p, n, origin=o, tangent=u, guide=v, extent=opt.extent, kind=r["kind"]
    )
    merged = preserve(old, large, p, a.shape, o)
    more = dict(parent_sha256=opt.parent_sha, rerun=change(old.xyz, large.xyz))
    key = write(
        opt.output,
        merged,
        a,
        p,
        o,
        r["kind"],
        r["volume_id"],
        r["voxel_um"],
        anchor=more,
    )
    receipt = verify_pair(opt.parent, opt.output, opt.parent_sha, key)
    return dict(trace_sha256=key, **more, **receipt, output=str(opt.output / "surface"))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="action", required=True)
    g = sp.add_parser(
        "grow", help="extend a smaller Retrace result on the same local volume"
    )
    v = sp.add_parser(
        "verify", help="prove exact retention of the parent positions and evidence maps"
    )
    for q in (g, v):
        q.add_argument("parent", type=Path)
        q.add_argument("output", type=Path)
        q.add_argument("--parent-sha", required=True)
    v.add_argument("--expected", required=True, help="digest of the larger trace.json")
    g.add_argument("--extent", type=int, default=128)
    g.add_argument("--volume", type=Path, required=True)
    g.add_argument("--box", type=int, nargs=6)
    g.add_argument("--origin", type=int, nargs=3)
    g.add_argument("--nrrd-axes", choices=("xyz", "zyx"))
    return p


def main():
    p = parser()
    try:
        print(json.dumps(apply(p.parse_args()), sort_keys=True, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, IndexError, ImportError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
