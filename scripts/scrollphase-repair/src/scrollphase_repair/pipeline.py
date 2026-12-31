"""Write-once proposal sets. The original input is required to accept any change."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import __version__
from .fit import offsets
from .mesh import change, encode, jobs, load, receipt, save, write
from .volume import Volume, digest, sha

method = "clamped-profile-transport-v1"


def separate(dest, *sources):
    out = Path(dest)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    for src in sources:
        if src is not None and (
            out.resolve().is_relative_to(Path(src).resolve())
            or Path(src).resolve().is_relative_to(out.resolve())
        ):
            raise ValueError("keep result separate from source")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def run(q, vol, boxes):
    result = q.copy()
    records = []
    for row, sl, mask in jobs(q, boxes):
        records.append(row)
        if sl is None:
            continue
        chart = q[sl].copy()
        chart[mask] = -1
        proposal, plate, initial, z = offsets(chart, mask, vol)
        if not np.array_equal(proposal[~mask], q[sl][~mask]):
            raise ValueError("moved anchor")
        if np.any(proposal[mask] >= np.array(vol.shape[::-1])):
            raise ValueError("outside volume")
        try:
            qc = change(plate, proposal, mask)
        except ValueError as e:
            row.update(status="skipped", reason=str(e))
            continue
        # This is a review priority, not an estimate of error probability.
        flags = []
        if qc["from_plate_max"] > 12:
            flags.append("exceeds 12 voxels from plate")
        if qc["minimum_alignment"] < 0.70:
            flags.append("sharp normal change")
        a, b = qc["area_ratio_limits"]
        if a < 0.50 or b > 2:
            flags.append("local area change")
        if abs(z).max() >= 47:
            flags.append("near search limit")
        result[sl][mask] = proposal[mask]
        row.update(
            status="proposed",
            output=digest(proposal[mask]),
            plate=digest(plate[mask]),
            initial=digest(initial[mask]),
            qc=qc,
            inspect=flags,
        )
    return result, records


def document(original, meta, vol, boxes):
    out, records = run(original, vol, boxes)
    return out, dict(
        schema=1,
        version=__version__,
        method=method,
        input=receipt(original, meta),
        boxes=boxes,
        volume=dict(layout=vol.header, inputs=dict(vol.reads)),
        regions=records,
        proposals=sum(q["status"] == "proposed" for q in records),
    )


def propose(folder, volume, dest, boxes=None):
    dest = separate(dest, folder, volume)
    original, meta = load(folder)
    out, report = document(original, meta, Volume(volume), boxes or [])
    with TemporaryDirectory(prefix=".repair-", dir=dest.parent) as d:
        tmp = Path(d) / "draft"
        tmp.mkdir()
        report["proposal"] = save(tmp / "proposal.tifxyz", out, meta)
        write(tmp / "report.json", encode(report))
        verify(folder, tmp)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        tmp.rename(dest)
    return report


def verify(folder, dest, volume=None):
    """Recheck scope, provenance and geometry. Supply a volume to refit and recheck the inputs."""
    dest = Path(dest)
    report = json.loads((dest / "report.json").read_bytes())
    q, meta = load(folder)
    out, meta1 = load(dest / "proposal.tifxyz")
    if (
        report["schema"] != 1
        or report["method"] != method
        or report["version"] != __version__
        or report["input"] != receipt(q, meta)
        or report["proposal"] != receipt(out, meta1)
        or q.shape != out.shape
    ):
        raise ValueError("mismatched input or proposal")
    regions = {}
    scope = np.zeros(q.shape[:2], bool)
    boxes = report["boxes"]
    for (src, sl, m), dst in zip(jobs(q, boxes), report["regions"], strict=True):
        if any(src[k] != dst[k] for k in ("box", "count", "id")):
            raise ValueError("inconsistent region list")
        if dst["status"] == "skipped":
            if not dst.get("reason"):
                raise ValueError("unexplained skip")
            continue
        if (
            sl is None
            or dst["status"] != "proposed"
            or digest(out[sl][m]) != dst["output"]
            or (out[sl][m] < 0).any()
        ):
            raise ValueError("unexpected proposed change")
        regions[dst["id"]] = (sl, m, dst)
        scope[sl] |= m
    if digest(q[~scope]) != digest(out[~scope]) or len(regions) != report["proposals"]:
        raise ValueError("changes outside repairs")
    if volume is not None:
        repeat, info = document(q, meta, Volume(volume), boxes)
        if not np.array_equal(repeat, out) or any(
            encode(info[k]) != encode(report[k]) for k in info
        ):
            raise ValueError("proposal replay differs")
    return q, meta, out, regions, report


def decisions(report, ids):
    if (
        not isinstance(ids, list)
        or any(type(n) != int for n in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("expected a list of distinct integer IDs")
    return dict(schema=1, report=sha(encode(report)), accept=sorted(ids))


def apply(folder, result, dest, *, ids=None, review=None):
    dest = separate(dest, folder, result, review)
    q, meta, out, regions, report = verify(folder, result)
    if (ids is None) == (review is None):
        raise ValueError("provide IDs or one review")
    if review is not None:
        doc = json.loads(Path(review).read_bytes())
        ids = doc["accept"]
        if doc != decisions(report, ids):
            raise ValueError("review does not match proposal")
    reply = decisions(report, ids)
    if set(ids) - regions.keys():
        raise ValueError("unavailable repair")
    chosen = q.copy()
    for n in ids:
        sl, mask, _ = regions[n]
        chosen[sl][mask] = out[sl][mask]
    with TemporaryDirectory(prefix=".repair-", dir=dest.parent) as d:
        tmp = Path(d) / dest.name
        reply["mesh"] = save(tmp, chosen, meta)
        write(tmp / "repair.json", encode(reply))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        tmp.rename(dest)
    return reply
