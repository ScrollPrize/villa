"""Write OUT/ct/aligned/<id>/<id>_ir_face.tifxyz: the papyrus surface the multispectral camera saw, as a tifxyz
surface in the CT volume's level-0 voxel coordinates, one vertex per multispectral pixel.

The grid is the multispectral pixel grid of the box, so aligned/<id>/<id>_ir1050.tif (and the other
images there) are textures of this surface as they are, pixel for pixel.
Run after export_alignment.py, with a Python that has vc_reader.
"""
import argparse, json
from pathlib import Path
import numpy as np
import cv2
from vc_reader import tifxyz



def run(fid, reg):
    d = reg / "ct" / "aligned" / fid
    info = json.loads((d / f"{fid}_alignment.json").read_text())
    xyz = np.load(d / f"{fid}_xyz_voxels.npy")
    mask = cv2.imread(str(d / f"{fid}_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    mask &= np.isfinite(xyz).all(2)
    xyz = np.where(mask[:, :, None], xyz, -1).astype(np.float32)
    px_um = info["mm_per_px_at_fragment"] * 1000
    scale = info["level0_voxel_um"] / px_um              # grid steps per voxel
    surf = tifxyz.Surface(np.ascontiguousarray(xyz), mask=mask, scale=(scale, scale),
                          extra={"name": f"{fid}_ir_face", "source": "multispectral camera ray-cast into CT",
                                 "volume": info["volume"], "multispectral_box_xyxy": info["box_xyxy"]})
    out = d / f"{fid}_ir_face.tifxyz"
    tifxyz.write(out, surf, overwrite=True, pixel_um=px_um)
    print(f"{fid}: {out} {xyz.shape[:2]}, scale {scale:.4f}, {mask.sum()} vertices")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--out", required=True, type=Path, help="register_ir.py's output folder (MSI/registration)")
    a = ap.parse_args()
    for fid in a.ids:
        run(fid, a.out)


if __name__ == "__main__":
    main()
