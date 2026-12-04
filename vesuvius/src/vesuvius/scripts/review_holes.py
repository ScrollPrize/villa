#!/usr/bin/env python3
"""Review the holes that ``vesuvius.label_topology_audit --batch`` located, worst crop first.

For each hole the script shows three orthogonal CT slices (label green, hole red), asks
for a verdict, and records it. Verdicts: ``f`` fill (label gap), ``c`` cut (real gap or a
pocket between two sheets: do not fill), ``u`` unclear, ``s`` skip, ``q`` quit. The run is
resumable: holes already in ``verdicts.csv`` are not asked again.

Writes under ``--out``:
  verdicts.csv   crop,center_zyx,voxels,interior,verdict   (every call)
  veto.csv       crop,center_zyx                           (CUT rows, for ``fix_holes.py --veto``)
  Both are rewritten atomically after every call, and veto.csv is always rebuilt from
  verdicts.csv. A crop is staged before its first verdict is recorded, so every verdict
  has its staged crop even if the session is killed.
  fix_in/<crop>/<crop>_surf.tif + hole_mask.tif            (reviewed crops, ``fix_holes.py --in-dir`` layout)
  fix_in/<crop>/<crop>_img.tif + holes.json, fix_in/order.txt (CT, hole list and rank order for hole_viewer.py)

``--stage-only`` stages the top crops without asking anything, for reviewing in
``hole_viewer.py --root-dir OUT/fix_in`` (its Review panel writes the same two CSVs).

``--export-training DIR`` turns ``verdicts.csv`` into training examples: one ``.npz``
per verdict with the CT, label and hole-mask cube around the hole and the verdict,
plus ``index.csv``, ``provenance.json`` (inputs, reviewer, time) and the trainer layout
``images/<id>.zarr`` + ``labels/<id>_<target>.zarr``. A verdict changes only its own
hole (the mask component nearest its centre), never a neighbour that shares the cube. The cubes are
``--half`` voxels on a side. ``--predictions DIR`` adds the surface model's output
(``DIR/<crop>.tif``) as a ``pred`` cube, so each example holds what the model drew, what
the label says, and what the reviewer called.

Next step after a review session (from ``vesuvius/``)::

  python src/vesuvius/scripts/fix_holes.py --in-dir OUT/fix_in --veto OUT/veto.csv \\
      --ignore-value 2 --method close --closing-kernel 2
"""
import argparse
import csv
import getpass
import json
import io
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from vc_reader import images
from vc_reader.reader import ZarrWriter, atomic_write

from vesuvius.scripts.fix_holes import label_holes, nearest_components

VERDICTS = {"f": "FILL", "c": "CUT", "u": "UNCLEAR"}
FIELDS = ["crop", "center_zyx", "voxels", "interior", "verdict"]


def ranked_crops(audit: Path) -> List[str]:
    """Crop names in ``ranked.csv`` order (worst first)."""
    with open(audit / "ranked.csv", newline="") as fh:
        return [r["crop"] for r in csv.DictReader(fh)]


def crop_holes(audit: Path, crop: str) -> List[dict]:
    """Located holes of one crop: interior first, then largest first."""
    holes = json.loads((audit / f"{crop}.json").read_text()).get("holes", [])
    return sorted(holes, key=lambda h: (not h.get("interior", False), -h["voxels"]))


def load_verdicts(path: Path) -> Dict[Tuple[str, str], dict]:
    if not path.exists():
        return {}
    with open(path, newline="") as fh:
        return {(r["crop"], r["center_zyx"]): r for r in csv.DictReader(fh)}


def _write_csv(path: Path, fields: List[str], rows: List[dict]) -> None:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic_write(path, buf.getvalue().encode())


def write_outputs(out: Path, verdicts: Dict[Tuple[str, str], dict]) -> None:
    """Rewrite verdicts.csv, then veto.csv built from it; each file is replaced whole or not at all."""
    rows = list(verdicts.values())
    _write_csv(out / "verdicts.csv", FIELDS, rows)
    _write_csv(out / "veto.csv", ["crop", "center_zyx"], [r for r in rows if r["verdict"] == "CUT"])


def stage_crop(data: Path, audit: Path, out: Path, crop: str) -> Path:
    """Copy label + hole mask into the ``fix_holes.py --in-dir`` layout.

    The folder is built under ``out/.staging`` and renamed into ``fix_in`` in one step, so
    ``fix_in/<crop>`` is either complete or absent. An already staged crop is left as is.
    """
    fix_in = out / "fix_in"
    d = fix_in / crop
    if not d.exists():
        mask = audit / f"{crop}.hole_mask.tif"
        if not mask.exists():
            sys.exit(f"{mask} missing: rerun the audit with --hole-masks")
        tmp = out / ".staging" / crop
        shutil.rmtree(tmp, ignore_errors=True)        # a partial copy from a killed run
        tmp.mkdir(parents=True)
        shutil.copyfile(data / "labels" / f"{crop}.tif", tmp / f"{crop}_surf.tif")
        shutil.copyfile(mask, tmp / "hole_mask.tif")
        img = data / "images" / f"{crop}.tif"
        if img.exists():
            shutil.copyfile(img, tmp / f"{crop}_img.tif")
        (tmp / "holes.json").write_text(json.dumps(crop_holes(audit, crop)))
        fix_in.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, d)
    order = fix_in / "order.txt"
    seen = order.read_text().split() if order.exists() else []
    if crop not in seen:
        atomic_write(order, ("\n".join(seen + [crop]) + "\n").encode())
    return d


def stage_ranked(data: Path, audit: Path, out: Path, limit: Optional[int] = None) -> List[str]:
    """Stage the top ``limit`` crops of ranked.csv that have located holes, in rank order."""
    staged = []
    for crop in ranked_crops(audit)[:limit]:
        if crop_holes(audit, crop):
            stage_crop(data, audit, out, crop)
            staged.append(crop)
    return staged


def _cube(arr: np.ndarray, center, half: int) -> np.ndarray:
    """``2*half`` cube around ``center``, zero-padded where it leaves the array."""
    out = np.zeros((2 * half,) * 3, arr.dtype)
    lo = [int(c) - half for c in center]
    src = tuple(slice(max(l, 0), min(l + 2 * half, n)) for l, n in zip(lo, arr.shape))
    dst = tuple(slice(s.start - l, s.stop - l) for s, l in zip(src, lo))
    out[dst] = arr[src]
    return out


def _write_zarr(path: Path, arr: np.ndarray) -> None:
    w = ZarrWriter.create(path, shape=arr.shape, chunks=arr.shape, dtype=arr.dtype, overwrite=True)
    w[...] = arr


def write_trainer_pair(dest: Path, stem: str, ct: np.ndarray, label: np.ndarray, target: str) -> None:
    """Write one example in the layout the villa trainer discovers (``models/datasets/zarr_dataset.py``):
    ``images/<stem>.zarr`` and ``labels/<stem>_<target>.zarr``."""
    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)
    _write_zarr(dest / "images" / f"{stem}.zarr", ct)
    _write_zarr(dest / "labels" / f"{stem}_{target}.zarr", label)


def export_training(data: Path, audit: Path, out: Path, dest: Path, half: int = 16,
                    predictions: Optional[Path] = None, reviewer: str = "",
                    target: str = "surface", ignore_value: int = 2) -> List[dict]:
    """Write one ``.npz`` (ct, label, mask, center_zyx, verdict, pred with ``predictions``)
    per verdict, plus ``index.csv`` and ``provenance.json``, and the same cubes in the
    layout the villa trainer reads: ``images/<id>.zarr`` (CT) and ``labels/<id>_<target>.zarr``
    (the label with the verdict applied to that one hole: a FILL hole set to 1, a CUT hole
    left 0, an UNCLEAR hole set to ``ignore_value``). The hole is the hole-mask component
    nearest the verdict's centre; a verdict with no component within reach is skipped and
    counted in provenance as ``unmatched``.

    This is the labelled set a FILL/CUT model would train on: the reviewer's call with the
    CT it was made from, and the surface model's own output there when ``predictions`` holds
    ``<crop>.tif`` per crop. Nothing is trained here; the export only keeps the pairs.
    """
    rows = list(load_verdicts(out / "verdicts.csv").values())
    dest.mkdir(parents=True, exist_ok=True)
    index, cache, components, unmatched = [], {}, {}, []
    for i, r in enumerate(rows):
        crop = r["crop"]
        if crop not in cache:
            vols = {"ct": images.read(data / "images" / f"{crop}.tif"),
                    "label": images.read(data / "labels" / f"{crop}.tif"),
                    "mask": images.read(audit / f"{crop}.hole_mask.tif")}
            if predictions is not None:
                vols["pred"] = images.read(predictions / f"{crop}.tif")
            cache[crop] = vols
            components[crop] = label_holes(vols["mask"])
        center = json.loads(r["center_zyx"])
        lbl, n = components[crop]
        hole_id = nearest_components(lbl, n, [center])[0]
        if not hole_id:
            print(f"[WARN] {crop} {center}: no hole-mask component near the verdict, skipped", file=sys.stderr)
            unmatched.append({"crop": crop, "center_zyx": center})
            continue
        stem = f"{crop}_{i:04d}"
        cubes = {k: _cube(v, center, half) for k, v in cache[crop].items()}
        np.savez_compressed(dest / f"{stem}.npz", center_zyx=np.array(center), verdict=r["verdict"], **cubes)
        corrected = cubes["label"].copy()
        hole = _cube(lbl, center, half) == hole_id
        if r["verdict"] == "FILL":
            corrected[hole] = 1
        elif r["verdict"] != "CUT":
            corrected[hole] = ignore_value
        write_trainer_pair(dest, stem, cubes["ct"], corrected, target)
        index.append({"file": f"{stem}.npz", **r})
    with open(dest / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", *FIELDS])
        w.writeheader()
        w.writerows(index)
    prov = {"data": str(data), "audit": str(audit), "verdicts": str(out / "verdicts.csv"),
            "predictions": str(predictions) if predictions else None, "cube": 2 * half,
            "target": target, "ignore_value": ignore_value,
            "reviewer": reviewer, "n": len(index), "unmatched": unmatched,
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (dest / "provenance.json").write_text(json.dumps(prov, indent=1))
    return index


def render_hole(data: Path, audit: Path, crop: str, hole: dict, png: Path, half: int) -> Path:
    from vesuvius.label_processing.label_topology_audit import hole_tiles

    img = images.read(data / "images" / f"{crop}.tif").astype(np.float32)
    lab = images.read(data / "labels" / f"{crop}.tif")
    mask = images.read(audit / f"{crop}.hole_mask.tif").astype(bool)
    png.parent.mkdir(parents=True, exist_ok=True)
    hole_tiles(img, lab, [hole], mask, png, half=half, limit=1)
    return png


def ask_terminal(png: Path, prompt: str) -> str:
    """Show the tile in a matplotlib window and read one key from the terminal."""
    import matplotlib
    import matplotlib.pyplot as plt

    if matplotlib.get_backend().lower() == "agg":
        print(f"no display backend: open {png} yourself", file=sys.stderr)
    else:
        plt.close("all")
        fig = plt.figure(figsize=(7.5, 2.8))
        plt.imshow(plt.imread(png))
        plt.axis("off")
        if fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title(prompt)
        plt.show(block=False)
        plt.pause(0.1)
    while True:
        k = input(f"{prompt}  [f]ill [c]ut [u]nclear [s]kip [q]uit > ").strip().lower()
        if k in ("f", "c", "u", "s", "q"):
            return k


def review(data: Path, audit: Path, out: Path, ask: Callable[[Path, str], str],
           limit: Optional[int] = None, half: int = 32) -> Dict[Tuple[str, str], dict]:
    out.mkdir(parents=True, exist_ok=True)
    verdicts = load_verdicts(out / "verdicts.csv")
    # recover from a killed session: every crop with a verdict gets its staged folder, and
    # veto.csv is rebuilt from verdicts.csv
    for crop in dict.fromkeys(r["crop"] for r in verdicts.values()):
        stage_crop(data, audit, out, crop)
    write_outputs(out, verdicts)
    crops = ranked_crops(audit)[:limit]
    for rank, crop in enumerate(crops, 1):
        holes = crop_holes(audit, crop)
        if not holes:
            continue
        for i, h in enumerate(holes, 1):
            key = (crop, json.dumps(h["center_zyx"]))
            if key in verdicts:
                continue
            tag = "interior" if h.get("interior") else "crop face"
            prompt = f"#{rank} {crop} hole {i}/{len(holes)} zyx {h['center_zyx']} {h['voxels']} vox {tag}"
            png = render_hole(data, audit, crop, h, out / "tiles" / f"{crop}_{i:02d}.png", half)
            k = ask(png, prompt)
            if k == "q":
                return verdicts
            if k == "s":
                continue
            stage_crop(data, audit, out, crop)          # before the verdict, so no verdict lacks its crop
            verdicts[key] = {"crop": crop, "center_zyx": key[1], "voxels": h["voxels"],
                             "interior": int(bool(h.get("interior"))), "verdict": VERDICTS[k]}
            write_outputs(out, verdicts)
    return verdicts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="the --batch directory (labels/, images/)")
    ap.add_argument("--audit", type=Path, required=True,
                    help="audit output directory (needs --batch run with --hole-masks)")
    ap.add_argument("--out", type=Path, required=True, help="where verdicts.csv, veto.csv, tiles/, fix_in/ go")
    ap.add_argument("--limit", type=int, default=None, help="review only the top N crops of ranked.csv")
    ap.add_argument("--half", type=int, default=32, help="half-width of each slice in voxels")
    ap.add_argument("--stage-only", action="store_true",
                    help="stage the top crops into OUT/fix_in for hole_viewer.py and ask nothing")
    ap.add_argument("--export-training", type=Path, metavar="DIR",
                    help="write OUT/verdicts.csv as training cubes (.npz + index.csv, plus images/*.zarr and labels/*.zarr in the trainer layout) into DIR and ask nothing")
    ap.add_argument("--predictions", type=Path, metavar="DIR",
                    help="with --export-training: surface model output per crop (DIR/<crop>.tif), stored as pred")
    ap.add_argument("--reviewer", default=getpass.getuser(), help="who made the calls (provenance)")
    ap.add_argument("--target", default="surface",
                    help="with --export-training: target name in labels/<id>_<target>.zarr (trainer layout)")
    ap.add_argument("--ignore-value", type=int, default=2,
                    help="with --export-training: label value written into UNCLEAR holes")
    a = ap.parse_args(argv)
    if not (a.audit / "ranked.csv").exists():
        ap.error(f"{a.audit}/ranked.csv missing: run vesuvius.label_topology_audit --batch first")
    if a.export_training:
        n = export_training(a.data, a.audit, a.out, a.export_training, max(a.half // 2, 8),
                            a.predictions, a.reviewer, a.target, a.ignore_value)
        print(f"exported {len(n)} verdict cubes to {a.export_training}")
        return
    if a.stage_only:
        staged = stage_ranked(a.data, a.audit, a.out, a.limit)
        print(f"staged {len(staged)} crops in {a.out / 'fix_in'}; open with "
              f"hole_viewer.py --root-dir {a.out / 'fix_in'} --suffix1 _surf.tif")
        return
    v = review(a.data, a.audit, a.out, ask_terminal, a.limit, a.half)
    n = {k: sum(1 for r in v.values() if r["verdict"] == k) for k in VERDICTS.values()}
    print(f"{len(v)} verdicts ({n}); veto list: {a.out / 'veto.csv'}; staged crops: {a.out / 'fix_in'}")


if __name__ == "__main__":
    main()
