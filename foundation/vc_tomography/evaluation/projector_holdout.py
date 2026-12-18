"""Predict withheld detector windows and report errors by scan with vc_tomography.projector."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from vc_tomography import projector as P


def pooled_summary(score, mask):
    if "correlation_terms" not in score:
        return {}
    shift = P.pooled_shift(score["correlation_terms"][mask])
    return {"pooled_shift": shift.tolist() if np.isfinite(shift).all() else None}


def summarize(score, indices, paired):
    rms = score["view_rms"][indices]
    result = dict(windows=len(rms), rms=float(np.sqrt(np.mean(rms**2))), **pooled_summary(score, indices))
    if paired is None:
        return result
    result["accepted"] = int(score["accepted"][indices].sum())
    shifts = score["shifts"][indices & paired]
    result["paired"] = len(shifts)
    if len(shifts):
        distance = np.linalg.norm(shifts, axis=1)
        result.update(mean_shift=shifts.mean(axis=0).tolist(), median_distance=float(np.median(distance)),
                      p95_distance=float(np.percentile(distance, 95)))
    return result


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def forecast_hashes(output, test):
    """Hash the predictions and everything needed to interpret or score them, without loading the volume."""
    files = ["experiment.json", "held_out_views.npy", "held_out_coordinates.npz", "projector_geometry.json", "fit.json"]
    for prefix in ("before", "after"):
        files.append(prefix + ".npy")
        if "transmission" in test:
            files.append(prefix + "_transmission.npy")
        if "response" in test:
            files.append(prefix + "_propagated.npy")
    hashes = {}
    for name in files:
        digest = hashlib.sha256()
        with (output / name).open("rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
        hashes[name] = digest.hexdigest()
    return hashes


def save_coordinates(output, acq, views, test):
    """Group using encoder readings and stored detector positions, independent of the fit."""
    layout = json.loads(acq.summary)
    angle, height = np.empty((2, len(views)))
    for scan, stretch in np.unique(views[:, :2], axis=0):
        mask = (views[:, 0] == scan) & (views[:, 1] == stretch)
        series = acq.course(int(scan), int(stretch))
        frames = views[mask, 2].astype(np.int64)
        angle[mask], height[mask] = series[0][frames], series[1][frames]
    half = (np.asarray(test["shape"]) - 1) * .5 * test.get("step", (1, 1))
    centres = (views[:, 3:5] + half + .5) / [layout["rows"], layout["cols"]]
    np.savez(output / "held_out_coordinates.npz", angle_deg=angle, height_rows=height,
             detector_fraction=centres, pixel_um=layout["pixel_um"])


def systematic(views, score, paired, labels):
    """Average signed displacements within each exposure first so every exposure has equal weight."""
    result = []
    for i in range(4):
        mask = labels == i
        row = dict(windows=int(mask.sum()), **pooled_summary(score, mask))
        if row["windows"] and "view_rms" in score:
            row["rms"] = float(np.sqrt(np.mean(score["view_rms"][mask] ** 2)))
        result.append(row)
        if paired is None:
            continue
        common = mask & paired
        row["paired"] = int(common.sum())
        ids, inverse, count = np.unique(views[common, :3], axis=0, return_inverse=True, return_counts=True)
        row["paired_exposures"] = len(ids)
        if len(ids):
            shifts = np.zeros((len(ids), 2))
            np.add.at(shifts, inverse.ravel(), score["shifts"][common])
            shifts /= count[:, None]
            bias = shifts.mean(axis=0)
            row.update(mean_shift=bias.tolist(), bias_distance=float(np.linalg.norm(bias)))
            if len(ids) > 1:
                row["shift_std"] = shifts.std(axis=0, ddof=1).tolist()
    return result


def turn_summary(views, score, paired, indices, angle, height):
    """Keep repeated angles at different positions on a helix separate within one scan."""
    turns = np.floor(angle[indices] / 360).astype(np.int64)
    stretch = views[indices, 1]
    order = np.lexsort((turns, stretch))
    changes = np.flatnonzero((np.diff(stretch[order]) != 0) | (np.diff(turns[order]) != 0))
    result = []
    for block in np.split(order, changes + 1):
        selected = indices[block]
        first = block[0]
        parts = (angle[selected] % 360 / 90).astype(int).clip(0, 3)
        subset = {key: score[key][selected] for key in ("view_rms", "shifts", "correlation_terms") if key in score}
        common = None if paired is None else paired[selected]
        result.append(dict(stretch=int(stretch[first]), turn=int(turns[first]),
                           frames=[int(views[selected, 2].min()), int(views[selected, 2].max())],
                           height_rows=[float(height[selected].min()), float(height[selected].max())],
                           quarters=systematic(views[selected], subset, common, parts)))
    return result


def predict(config: Path, output: Path, *, device="auto", save_volume=False):
    """Save both predictions, even if the held-out measurements are still unavailable."""
    root = config.parent
    spec = json.loads(config.read_text())

    def load(path):
        return np.load(root / path, mmap_mode="r", allow_pickle=False)

    acq, geometry, exposure = P.from_calibration((root / spec["calibration"]).read_text(),
                                                [root / m if "://" not in m else m for m in spec.get("masters", [])])
    if "geometry" in spec:
        geometry = json.loads((root / spec["geometry"]).read_text())
    grid = P.Grid(**spec["grid"])
    train, test = spec["train"], spec["held_out"]

    def detector(d):
        views = load(d["views"])
        return views, P.Detector(views, d["shape"], step=d.get("step", (1, 1)), samples=d.get("samples", (1, 1, 1)),
                                 exposure=exposure)

    def observations(d):
        return P.Measurements(detector(d)[1], load(d["data"]), load(d["weights"]) if "weights" in d else None)

    training = observations(train)
    initial = load(train["initial_volume"]) if "initial_volume" in train else None
    matching = observations(spec["matching"]) if "matching" in spec else None
    pairs = None
    if "pairs" in spec:
        pair = spec["pairs"]
        xy = load(pair["xy"]) if isinstance(pair["xy"], str) else pair["xy"]
        pairs = P.RayPairs(load(pair["a"]), load(pair["b"]), xy)
    views, held = detector(test)
    response = None
    if "response" in test:
        if "transmission" not in test or tuple(test.get("step", (1, 1))) != (1, 1):
            raise ValueError("held_out.response requires native, unbinned transmission measurements")
        response = P.detector_response(test["shape"], device=device, **test["response"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "experiment.json", spec)
    np.save(output / "held_out_views.npy", views)
    fit = P.refine(acq, geometry, grid, training.detector, training.values, weights=training.weights, matching=matching,
                   initial_volume=initial,
                   pairs=pairs, held_out=held, predict_transmission="transmission" in test,
                   device=device, log=lambda line: print(line, file=sys.stderr, flush=True), **spec["fit"])
    save_coordinates(output, acq, views, test)
    write_json(output / "projector_geometry.json", fit.pop("geometry"))
    volume = fit.pop("volume")
    if save_volume:
        np.save(output / "volume.npy", initial if volume is None else volume)
    del volume
    predictions = {"before": fit.pop("initial_prediction"), "after": fit.pop("prediction")}
    if "transmission" in test:
        predictions.update(before_transmission=fit.pop("initial_transmission"), after_transmission=fit.pop("transmission"))
    for name, values in predictions.items():
        np.save(output / f"{name}.npy", values)
        if response is not None and name.endswith("_transmission"):
            path = output / (name.removesuffix("_transmission") + "_propagated.npy")
            result = np.lib.format.open_memmap(path, mode="w+", shape=values.shape, dtype=values.dtype)
            batch = max(1, (1 << 24) // values[0].size)
            for i in range(0, len(values), batch):
                result[i:i+batch] = response.apply(values[i:i+batch])
            del result
    write_json(output / "fit.json", fit)
    write_json(output / "forecasts.sha256.json", forecast_hashes(output, test))


def score_pair(output, views, held, source, options, suffix=""):
    predictions = {name: np.load(output / f"{name}{suffix}.npy", mmap_mode="r", allow_pickle=False)
                   for name in ("before", "after")}
    observations = np.load(source, mmap_mode="r", allow_pickle=False)

    scores = {name: P.score(held, values, observations, **options) for name, values in predictions.items()}
    paired = None
    if "accepted" in scores["before"]:
        paired = scores["before"]["accepted"] & scores["after"]["accepted"]
    with np.load(output / "held_out_coordinates.npz", allow_pickle=False) as coordinates:
        centres = coordinates["detector_fraction"]
        angle, height = coordinates["angle_deg"], coordinates["height_rows"]
        parts = {"angle": angle % 360 / 360, "row": centres[:, 0], "column": centres[:, 1]}
    report = {}
    for name, score in scores.items():
        arrays = {key: value for key, value in score.items() if isinstance(value, np.ndarray)}
        np.savez(output / f"{name}{suffix}_windows.npz", views=views, **arrays)
        overall = summarize(score, np.ones(len(views), dtype=bool), paired)
        rel = score["relative_rms"]
        overall.update(bias=score["bias"], relative_rms=rel if math.isfinite(rel) else None)
        by_scan = {str(int(k)): summarize(score, views[:, 0] == k, paired) for k in np.unique(views[:, 0])}
        for key, scan in by_scan.items():
            mask = views[:, 0] == int(key)
            scan["quarters"] = {
                axis: systematic(views, score, paired, np.where(mask, np.minimum(3, (4 * frac).astype(int)), -1))
                for axis, frac in parts.items()
            }
            scan["turns"] = turn_summary(views, score, paired, np.flatnonzero(mask), angle, height)
        report[name] = dict(overall=overall, scans=by_scan)
    return report


def evaluate(config: Path, output: Path):
    """Score saved predictions without access to the training data or a reconstruction device."""
    spec = json.loads(config.read_text())
    if spec != json.loads((output / "experiment.json").read_text()):
        raise ValueError("experiment changed since prediction")
    test = spec["held_out"]
    views = np.load(output / "held_out_views.npy", allow_pickle=False)
    if not np.array_equal(views, np.load(config.parent / test["views"], allow_pickle=False)):
        raise ValueError("held-out views changed since prediction")
    expected = json.loads((output / "forecasts.sha256.json").read_text())
    if expected != forecast_hashes(output, test):
        raise ValueError("forecast files changed since prediction")
    held = P.Detector(views, test["shape"], step=test.get("step", (1, 1)))
    options = spec.get("score", {})
    report = score_pair(output, views, held, config.parent / test["data"], options)
    for key in ("transmission", "propagated"):
        if ("response" if key == "propagated" else key) not in test:
            continue
        intensity = score_pair(output, views, held, config.parent / test["transmission"],
                               {"pooled": options.get("pooled", False)}, "_" + key)
        for name in report:
            report[name][key] = intensity[name]
    write_json(output / "score.json", report)
    return report


def run(config: Path, output: Path, *, device="auto", save_volume=False):
    predict(config, output, device=device, save_volume=save_volume)
    return evaluate(config, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path, help="new output directory, or existing predictions for --score-only")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--save-volume", action="store_true")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--predict-only", action="store_true", help="do not open held-out measurements")
    stage.add_argument("--score-only", action="store_true", help="score existing predictions without refitting")
    args = parser.parse_args()
    if not args.score_only:
        predict(args.config, args.output, device=args.device, save_volume=args.save_volume)
    if not args.predict_only:
        print(json.dumps(evaluate(args.config, args.output), indent=2))
