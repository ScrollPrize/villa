"""Write the IR-to-CT alignment of a fragment: for each multispectral pixel, the CT voxel it shows.

Reads the last OUT/ct/render/<id>_ct_view_rN.npz (the CT ray-cast from camera rN) and
OUT/ct/ct_poses/<id>_ct_pose_rN+1.json (the camera fitted once more on that render, a sub-pixel change),
and writes OUT/ct/aligned/<id>/:

  <id>_alignment.json   the box in the multispectral frame, the camera in the CT frame, the volume, checks
  <id>_xyz_voxels.npy   float32 (H, W, 3): level-0 voxel index (x, y, z) of the papyrus surface seen by
                        each multispectral pixel of the box; NaN where the pixel shows no fragment
  <id>_ir1050.tif       uint16 linear raw counts of the 1050 nm frame (#17) over the box
  <id>_ir940.png, <id>_vis.png   8-bit processed 940 nm frame and mean of three visible frames, same box
  <id>_mask.png         255 where xyz is valid and the pixel is inside the multispectral fragment outline
  <id>_overlay.jpg      IR, CT relief at the final camera, and a blend, for looking at

Row r, column c of every image is multispectral pixel (x0 + c, y0 + r).
write_tifxyz.py (vc_reader) then turns xyz + mask into a tifxyz surface.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import register_ir as R          # noqa: E402
import ct_channels as C          # noqa: E402

REG = None   # set from --out: register_ir.py's output folder


def run(fid):
    folder = R.FRAGMENTS[fid][0]
    # the last render that has an image fit made on it
    n = max(k for k in range(1, 10) if (REG / "ct" / "render" / f"{fid}_ct_view_r{k}.npz").exists()
            and (REG / "ct" / "ct_poses" / f"{fid}_ct_pose_r{k + 1}.json").exists())
    r = C.load(REG / "ct" / "render" / f"{fid}_ct_view_r{n}.npz")
    hull = json.loads((REG / "ct" / "hull" / f"{fid}_hull.json").read_text())
    fits = [json.loads((REG / "ct" / "ct_poses" / f"{fid}_ct_pose_r{k}.json").read_text()) for k in range(1, n + 2)]
    pose = fits[-1]
    x0, y0, x1, y1 = r["box"]
    K, R1, t1 = r["K"], r["Rc"], r["tc"]
    R2, t2 = np.array(pose["R"]), np.array(pose["t"])
    R.K = K
    xyz = r["xyz"]
    H, W = xyz.shape[:2]
    # The render was made from camera rN.  Under camera rN+1 the same surface point lands d pixels away
    # (a fraction of a pixel, smooth), so the point seen at pixel p is the render's point at p - d.
    ok = np.isfinite(xyz).all(2)
    d = np.zeros((H, W, 2), np.float32)
    d[ok] = (R.project(xyz[ok], R2, t2)[0] - R.project(xyz[ok], R1, t1)[0]).astype(np.float32)
    dmag = np.linalg.norm(d[ok], axis=1)
    for c in range(2):   # carry the shift over invalid pixels so the lookup near edges is defined
        d[:, :, c] = cv2.inpaint(d[:, :, c], (~ok).astype(np.uint8), 3, cv2.INPAINT_NS) if not ok.all() else d[:, :, c]
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    mx, my = u - d[:, :, 0], v - d[:, :, 1]

    def warp(a, nearest=False):
        return cv2.remap(a.astype(np.float32), mx, my, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    okw = warp(ok.astype(np.float32), nearest=True) > 0.5
    xyz2 = np.stack([warp(np.where(ok, xyz[:, :, c], 0)) for c in range(3)], -1)
    wsum = warp(ok.astype(np.float32))
    xyz2 = xyz2 / np.maximum(wsum, 1e-6)[:, :, None]        # mean over the valid neighbours only
    okw &= wsum > 0.99
    xyz2[~okw] = np.nan
    vox = (xyz2 / (hull["level0_voxel_um"] / 1000.0)).astype(np.float32)

    vis = R.load_vis(folder)
    fmask = R.segment_fragment(vis)[y0:y1, x0:x1].astype(bool)
    ir = R.load_ir_raw(folder)[y0:y1, x0:x1]
    out = REG / "ct" / "aligned" / fid
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{fid}_xyz_voxels.npy", vox)
    cv2.imwrite(str(out / f"{fid}_ir1050.tif"), np.clip(np.rint(ir), 0, 65535).astype(np.uint16))
    cv2.imwrite(str(out / f"{fid}_ir940.png"),
                cv2.imread(str(R.msi_path(folder, "MB940IR_015")), cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1])
    cv2.imwrite(str(out / f"{fid}_vis.png"), np.clip(np.rint(vis[y0:y1, x0:x1]), 0, 255).astype(np.uint8))
    mask = okw & fmask
    cv2.imwrite(str(out / f"{fid}_mask.png"), mask.astype(np.uint8) * 255)

    relief = warp(np.nan_to_num(r["channels"]["relief"], nan=0.0))
    ir8 = C.to8(np.where(fmask, ir, np.nan))
    rel8 = C.to8(np.where(okw, relief, np.nan))
    blend = np.zeros((H, W, 3), np.uint8)
    blend[:, :, 2] = ir8
    blend[:, :, 1] = blend[:, :, 0] = rel8
    cv2.imwrite(str(out / f"{fid}_overlay.jpg"),
                np.hstack([cv2.cvtColor(ir8, cv2.COLOR_GRAY2BGR), cv2.cvtColor(rel8, cv2.COLOR_GRAY2BGR), blend]),
                [cv2.IMWRITE_JPEG_QUALITY, 90])

    # The camera's distance from the fragment, against the hull pose's.  The camera sees angles only, so
    # a CT that is s times the photogrammetry mesh needs the camera s times as far: this ratio is the
    # scale of the CT over the mesh that the images ask for.
    h = np.load(REG / "ct" / "render" / f"{fid}_ct_view_hull.npz")
    Xc = np.nanmean(xyz[ok], 0)
    scale = float((R2 @ Xc + t2)[2] / (h["Rc"] @ Xc + h["tc"])[2])
    print(f"{fid}: camera distance over the hull pose's (scale of the CT over the photogrammetry mesh): {scale:.5f}")

    px_mm = float(np.nanmedian(r["depth"])) / K[0, 0]
    info = {
        "id": fid, "multispectral_folder": folder, "volume": hull["volume"],
        "level0_voxel_um": hull["level0_voxel_um"],
        "box_xyxy": [int(x0), int(y0), int(x1), int(y1)], "image_size": [R.W_IMG, R.H_IMG],
        "mm_per_px_at_fragment": px_mm,
        "camera": {"convention": "x_cam = R @ X_ct_mm + t; pixel = K @ x_cam / z; X_ct_mm = voxel (x, y, z) * level0_voxel_um / 1000",
                   "K": K.tolist(), "R": R2.tolist(), "t": t2.tolist()},
        "hull_fit": hull["fit"],
        "image_fits": [{"from": "hull pose" if k == 0 else f"fit {k}", "method": f.get("method", "patches, full pose"),
                        **f["quality"]} for k, f in enumerate(fits)],
        "ct_over_photogrammetry_scale_from_images": scale,
        "valid_pixels": int(mask.sum()),
    }
    (out / f"{fid}_alignment.json").write_text(json.dumps(info, indent=1))
    print(f"{fid}: {mask.sum()} px mapped ({mask.sum() * px_mm ** 2 / 100:.1f} cm2); final camera update "
          f"median {np.median(dmag):.2f} px, max {dmag.max():.2f} px; wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--msi", required=True, type=Path, help="folder of multispectral capture folders")
    ap.add_argument("--out", type=Path, help="register_ir.py's output folder (default MSI/registration)")
    a = ap.parse_args()
    global REG
    R.MSI = a.msi
    REG = a.out or a.msi / "registration"
    for fid in (list(R.FRAGMENTS) if a.ids == ["all"] else a.ids):
        run(fid)


if __name__ == "__main__":
    main()
