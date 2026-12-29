"""What a volume is, for the review pages: which side it is, how and when it was scanned, and
how it was reconstructed.

Voxel size, propagation distance and energy are read from the volume's name
(`<id>-<voxel>um-<distance>m-<energy>keV-...`), the time of the scan from the `metadata.json`
beside its levels: what ESRF wrote, or for a vc_tomography reconstruction the id of the scan it
was made from (the scan's end, UTC). A volume's own id is the time it was made, not scanned. The same file
says how it was reconstructed: the program and its method, and the phase retrieval.
"""

import json
import re
import urllib.request
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

NAME = re.compile(r"(?P<id>\d{14})-(?P<voxel>[\d.]+)um-(?P<distance>[\d.]+)m-(?P<energy>[\d.]+)keV")
SCAN_ID = re.compile(r"(\d{14})/?$")


def read_metadata(url):
    """The volume's `metadata.json`, or None where it has none that can be read."""
    location = url.rstrip("/") + "/metadata.json"
    try:
        if not location.startswith(("http://", "https://")):
            return json.loads(Path(location).read_text())
        with urllib.request.urlopen(location, timeout=5) as response:
            return json.loads(response.read())
    except (OSError, ValueError):
        return None


def esrf(metadata):
    """What ESRF wrote about scan and processing; older volumes hold it under `scan`."""
    return metadata.get("tomo") or (metadata.get("scan") or {}).get("tomo") or {}


def vc_tomography(metadata):
    return (metadata.get("vc_tomography_record") or {}).get("vc_tomography") or {}


def phase_text(delta_beta, unsharp_coeff, unsharp_sigma):
    parts = [f"Paganin δ/β {float(delta_beta):g}"] if delta_beta else []
    if unsharp_coeff and float(unsharp_coeff):
        parts.append(f"unsharp {float(unsharp_coeff):g}, σ {float(unsharp_sigma):g}")
    return parts


def reconstruction(metadata):
    """How the volume was reconstructed, in one line, or None."""
    metadata = metadata or {}
    ours = vc_tomography(metadata)
    if ours:
        params = ours.get("params") or {}
        filters = {entry.get("type"): entry for entry in params.get("filters") or []}
        paganin, unsharp = filters.get("paganin") or {}, filters.get("unsharp") or {}
        return " · ".join([f"vc_tomography {str(params.get('backprojector') or '').upper()}".strip()]
                          + phase_text(paganin.get("delta_beta"), unsharp.get("coeff"), unsharp.get("sigma")))
    # What nabu wrote into the volume it made goes before the processing settings beside it.
    nabu = (metadata.get("esrf_nabu") or {}).get("nabu")
    if nabu:
        return " · ".join([f"nabu {nabu.get('method') or ''}".strip()] + phase_text(
            nabu.get("delta_beta"), nabu.get("unsharp_coeff"), nabu.get("unsharp_sigma")))
    processing = esrf(metadata).get("processing") or {}
    method = (processing.get("reconstruction") or {}).get("method")
    if not method:
        return None
    phase = (processing.get("preprocessing") or {}).get("phase") or {}
    program = (processing.get("general") or {}).get("WorkFlowScheme") or ""
    return " · ".join([f"{program} {method}".strip()] + phase_text(
        phase.get("delta_beta"), phase.get("unsharp_coeff"), phase.get("unsharp_sigma")))


def scan_time(metadata):
    """When the scan ended, ISO in UTC, or None."""
    metadata = metadata or {}
    acquisition = esrf(metadata).get("acquisition") or {}
    projections = SCAN_ID.search(str(vc_tomography(metadata).get("projections") or ""))
    ended = acquisition.get("end_date") or acquisition.get("date")
    try:
        if ended:
            at = datetime.fromisoformat(ended)
        elif projections:
            at = datetime.strptime(projections[1], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        else:
            return None
    except ValueError:
        return None
    # Without an offset it is some local time: say no more than it does.
    return (at.astimezone(timezone.utc) if at.tzinfo else at).isoformat(timespec="minutes")


@lru_cache(maxsize=None)
def from_metadata(url):
    """The scan time and reconstruction of the volume at `url`, asked for once per run of the
    server: the pages want them again after every answer."""
    metadata = read_metadata(url)
    return {"scanned": scan_time(metadata), "reconstruction": reconstruction(metadata)}


def describe(pair):
    """The pair's coarse and fine volume, in this order."""
    other = {"fixed": "moving", "moving": "fixed"}
    found = []
    for side, which in (("coarse", pair["coarse_side"]), ("fine", other[pair["coarse_side"]])):
        volume = pair[which]
        name = volume["url"].rstrip("/").rsplit("/", 1)[-1]
        parts = NAME.search(name)
        found.append({"side": side, "which": which, "name": name, "voxel_um": volume["voxel_um"],
                      "distance_m": float(parts["distance"]) if parts else None,
                      "energy_kev": float(parts["energy"]) if parts else None} | from_metadata(volume["url"]))
    return found
