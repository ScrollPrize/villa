"""Carry hand-drawn ink labels onto each fragment's multispectral box grid.

A label file is a crop of a multispectral frame, at the frame's own scale, with the letters marked:
painted pure white into the photo, or on a second TIFF page (grey + alpha).  The crop's place in the
frame is not recorded and some files are turned 180 degrees, so each is matched to the 1050 nm frame
by SIFT features and a homography (RANSAC); the fit says how good the match is.

Reads LABELS/<file> (FILES below maps ids to the 2026-12 session's file names: edit it for others) and
OUT/ct/aligned/<id>/ (export_alignment.py).  Writes, under OUT/ct/labels:
  <id>_label_box.png     255 = ink, on the grid of OUT/ct/aligned/<id>/
  <id>_label.json        the homography label image -> box, the fit's residuals, and a check that the
                         labelled pixels are darker in IR than a ring round them
  <id>_label_check.jpg   the IR with the label outline in red

Usage: register_labels.py ID... | all --labels LABELS --out OUT
"""
import argparse, json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

FILES = {"0525": "PHerc. 525_Labels.tif", "1482": "PHerc. 1482_Lables.tif", "1585": "PHerc. 1585_Labeling.tif",
         "1592": "PHerc. 1592_Labels.tif", "1756": "PHerc. 1756_Labeling.tif", "sncass94": "PHerc. S. n. Cass. 94_Labels.tif"}


def run(fid, src, reg):
    lab = cv2.imread(str(src / FILES[fid]), cv2.IMREAD_GRAYSCALE)
    white = lab == 255
    # the fragment: everything that is not white, holes (the letters) filled
    body = cv2.morphologyEx((~white).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(body)
    body = (cc == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    cnt, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    inside = cv2.drawContours(np.zeros_like(body), cnt, -1, 1, -1) > 0
    ink = white & cv2.erode(inside.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    with Image.open(src / FILES[fid]) as t:
        if getattr(t, "n_frames", 1) > 1:
            t.seek(1)
            layer = np.array(t)
            ink = (layer[..., 0] > 96) & (layer[..., -1] > 0)

    a = reg / "ct" / "aligned" / fid
    ir = cv2.imread(str(a / f"{fid}_ir1050.tif"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    mask = cv2.imread(str(a / f"{fid}_mask.png"), 0) > 0
    lo, hi = np.percentile(ir[mask], [0.5, 99.8])
    ir8 = (np.clip((ir - lo) / (hi - lo), 0, 1) ** (1 / 1.6) * 255).astype(np.uint8)
    # bring the label image to roughly the frame's scale before matching
    s = np.sqrt(mask.sum() / inside.sum())
    big = cv2.resize(lab, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    feat_ok = cv2.resize((inside & ~cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)).astype(np.uint8),
                         big.shape[::-1], interpolation=cv2.INTER_NEAREST)
    sift = cv2.SIFT_create(nfeatures=20000, contrastThreshold=0.01)
    k1, d1 = sift.detectAndCompute(cv2.GaussianBlur(big, (0, 0), 1.0), feat_ok)
    k2, d2 = sift.detectAndCompute(cv2.GaussianBlur(ir8, (0, 0), s / 2), mask.astype(np.uint8))
    m = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [p for p, q in m if p.distance < 0.8 * q.distance]
    P1 = np.float32([k1[g.queryIdx].pt for g in good]) / s          # label image px
    P2 = np.float32([k2[g.trainIdx].pt for g in good])              # box px
    Hm, inl = cv2.findHomography(P1, P2, cv2.RANSAC, 3.0)
    inl = inl.ravel() > 0
    proj = cv2.perspectiveTransform(P1[inl][None], Hm)[0]
    res = np.linalg.norm(proj - P2[inl], axis=1)
    A, _ = cv2.estimateAffinePartial2D(P1[inl], P2[inl])
    sim = np.linalg.norm(P1[inl] @ A[:, :2].T + A[:, 2] - P2[inl], axis=1)
    H, W = mask.shape
    box = cv2.warpPerspective(ink.astype(np.float32), Hm, (W, H), flags=cv2.INTER_LINEAR) > 0.5
    box &= mask
    out = reg / "ct" / "labels"
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / f"{fid}_label_box.png"), box.astype(np.uint8) * 255)
    chk = cv2.cvtColor(ir8, cv2.COLOR_GRAY2BGR)
    c2, _ = cv2.findContours(box.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(chk, c2, -1, (0, 0, 255), 1)
    cv2.imwrite(str(out / f"{fid}_label_check.jpg"), cv2.resize(chk, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 90])
    ring = cv2.dilate(box.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~box & mask
    background = np.median(ir[ring]) if ring.any() else 0
    contrast = float(np.median(ir[box]) / background) if background else None
    info = {"id": fid, "label_px_per_box_px": float(1 / np.sqrt(abs(np.linalg.det(A[:, :2])))), "matches": len(good), "inliers": int(inl.sum()),
            "homography_residual_px": {"median": float(np.median(res)), "p90": float(np.percentile(res, 90))},
            "similarity_residual_px": {"median": float(np.median(sim)), "p90": float(np.percentile(sim, 90))},
            "rotation_deg": float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))), "label_area_px": int(box.sum()),
            "ir_median_in_label_over_ring": contrast, "H_label_to_box": Hm.tolist()}
    (out / f"{fid}_label.json").write_text(json.dumps(info, indent=1))
    ratio = f"{contrast:.2f}" if contrast is not None else "n/a"
    print(f"{fid}: label image {lab.shape[1]}x{lab.shape[0]}, one of its px = {1 / info['label_px_per_box_px']:.2f} box px, rotation {info['rotation_deg']:+.1f} deg; "
          f"{inl.sum()} inliers of {len(good)}; residual median/p90: homography {np.median(res):.2f}/{np.percentile(res, 90):.2f} px, "
          f"similarity {np.median(sim):.2f}/{np.percentile(sim, 90):.2f} px; label {box.sum()} px; IR in label / ring round it {ratio}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--labels", required=True, type=Path, help="folder holding the label TIFFs")
    ap.add_argument("--out", required=True, type=Path, help="register_ir.py's output folder (MSI/registration)")
    a = ap.parse_args()
    for fid in (list(FILES) if a.ids == ["all"] else a.ids):
        run(fid, a.labels, a.out)
