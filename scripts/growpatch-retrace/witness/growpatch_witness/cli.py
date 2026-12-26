"""Review one existing paired GrowPatch Retrace result locally. Inputs stay unchanged."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace

import numpy as np

from growpatch_retrace import mesh
from growpatch_retrace.volume import volume
from growpatch_retrace_order.cli import input_options, verify

from . import __version__, policy
from .return_path import EXT, square
from .viewer import document


def trace(folder):
    rec = json.loads(mesh.safe(folder / "trace.json").read_bytes())
    xyz = mesh.read_xyz(folder / "surface")
    data = {
        k: mesh.channel(folder / "diagnostics" / (k + ".tif"))
        for k in ("agreement", "spread", "support")
    }
    return SimpleNamespace(
        xyz=xyz, axes=np.array(rec["frame"]), valid=(xyz >= 0).all(-1), **data
    ), rec


def reopen(root, expected, a, origin):
    if not re.fullmatch("[0-9a-f]{64}", expected or ""):
        raise ValueError("supply the original comparison SHA-256")
    info = verify(root, expected, scan=(a, origin))
    base, ref = trace(root / "ct")
    if base.xyz.shape != (129, 129, 3):
        raise ValueError("review requires a pair grown at extent 128")
    other = trace(root / "order")[0] if info["ordered"] else None
    if verify(root, expected) != {**info, "replayed": False}:
        raise ValueError("source changed while reading")
    return base, other, ref


def report(first, second, expected, pitch):
    m = first.measurements
    if not m.valid.any():
        raise ValueError("no eligible sites")
    choices = {}
    for method, decision in first.decisions.items():
        row, col = decision.view
        mask = square(decision.view) & m.valid
        choices[method] = {
            "row": 32 + row, "column": 32 + col, "seen": int(mask.sum()),
            "flags": int((mask & m.conflict).sum()),
        }
    scores = {}
    for key, value in (("ct", first), ("order", second)):
        if value is not None:
            scores[key] = value.scores
    return dict(
        version=__version__, comparison_sha256=expected,
        purpose="Private review. No change to either chart. No inferred manual ID.",
        grid="129 by 129, zero-based row and column, 2 native voxels per step",
        voxel_um=float(pitch), eligible=int(m.valid.sum()), flagged=int(m.conflict.sum()),
        windows=choices, experimental_score_scale=policy.SCALE, merits=scores,
        experimental_choice=policy.recommend(first, second),
        matched_choice=policy.recommend(first, second, "matched"),
    )


def build(args):
    dest = args.output
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(dest)
    if any(dest.resolve().is_relative_to(s.resolve()) for s in (args.result, args.volume)):
        raise ValueError("save review outside both inputs")
    a, origin = volume(args.volume, args.box, args.origin, nrrd_axes=args.nrrd_axes)
    base, other, ref = reopen(args.result, args.expected, a, origin)
    first, second = policy.review(a, origin, base, other)
    record = report(first, second, args.expected, ref["voxel_um"])
    record["simulation"] = ref["volume_id"] == "simulated"
    image = document(record, a, origin, np.asarray(ref["seed"]), base, other, first)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".review-") as td:
        stage = Path(td) / "review"
        stage.mkdir(mode=0o700)
        files = {}
        for k, score in first.risks.items():
            aligned = np.full((129, 129), -1, dtype="<i4")
            aligned[EXT] = np.where(first.measurements.valid, score, -1)
            path = stage / (k + ".tif")
            mesh.save_plane(path, aligned)
            if not np.array_equal(mesh.channel(path), aligned):
                raise ValueError("diagnostic readback")
            files[path.name] = mesh.file_hash(path)
        page = stage / "review.html"
        page.write_bytes(image)
        files[page.name] = mesh.file_hash(page)
        record["files"] = files
        receipt = stage / "review.json"
        receipt.write_bytes(mesh.canonical(record))
        signature = mesh.file_hash(receipt)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        os.rename(stage, dest)
    return dict(review_sha256=signature, comparison_sha256=args.expected,
                window=record["windows"]["return"], eligible=record["eligible"])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    input_options(p)
    p.add_argument("result", type=Path, help="verified paired comparison at extent 128")
    p.add_argument("output", type=Path, help="new private directory, includes CT slices")
    p.add_argument("--expected", required=True, help="saved comparison SHA-256")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        message = build(args)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        p.error(str(exc))
    print(json.dumps(message, sort_keys=True))
