"""Save one pyramid level of a fragment's CT volume as OUT/ct/volumes/<id>_L<level>.npy (uint8, ZYX).

VOLUMES maps each fragment id to its volume, and lists the 2026-12 session's seven: edit it for others.
Run with a Python that has vc_reader.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from vc_reader.reader import ZarrReader

VOLUMES = {
    "0525": "s3://vesuvius-challenge-open-data/PHerc0525/volumes/20261223084929-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
    "0608": "s3://vesuvius-challenge-open-data/PHerc0608p/volumes/20261222180727-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
    "1482": "s3://vesuvius-challenge-open-data/PHerc1482p/volumes/20261223084738-8.141um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
    "1585": "s3://vesuvius-challenge-open-data/PHerc1585p/volumes/20261223084857-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
    "1592": "s3://vesuvius-challenge-open-data/PHerc1592p/volumes/20261223090132-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
    "1756": "s3://vesuvius-challenge-open-data/PHerc1756p/volumes/20261223124147-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
    "sncass94": "s3://vesuvius-challenge-open-data/cass94snumero/volumes/20261223085728-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--out", required=True, type=Path, help="register_ir.py's output folder (MSI/registration)")
    a = ap.parse_args()
    ids = list(VOLUMES) if a.ids == ["all"] else a.ids
    out = a.out / "ct" / "volumes"
    out.mkdir(parents=True, exist_ok=True)
    for i in ids:
        if (out / f"{i}_L{a.level}.json").exists():
            continue
        t = time.time()
        v = ZarrReader.open(VOLUMES[i], level=a.level)
        arr = np.asarray(v.read_region([0, 0, 0], [int(n) for n in v.shape]))
        np.save(out / f"{i}_L{a.level}.npy", arr)
        meta = {"id": i, "url": VOLUMES[i], "level": a.level, "shape_zyx": list(arr.shape),
                "voxel_um": float(v.voxel_size), "level0_voxel_um": float(v.metadata.voxel_size_um)}
        (out / f"{i}_L{a.level}.json").write_text(json.dumps(meta, indent=1))
        print(i, arr.shape, arr.dtype, v.voxel_size, f"nonzero {np.count_nonzero(arr)/arr.size:.3f}", f"{time.time()-t:.0f}s", flush=True)

if __name__ == "__main__":
    main()
