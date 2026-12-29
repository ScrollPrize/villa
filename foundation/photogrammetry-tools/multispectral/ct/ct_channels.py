"""CT render channels on the multispectral pixel grid, from a render_ct_view.py npz."""
import numpy as np
import cv2


LAYER_MM = (0.0, 0.03, 0.06, 0.09, 0.15, 0.24)     # depths of the "layerNN" channels under the smoothed surface


# The lights of the multispectral frames, found by shading the CT of 1592 from a grid of directions: the
# 365 nm frame is lit from +x only, the visible and infrared frames from +x and -x, 35 to 50 degrees up.
LIGHT_ELEVATION_DEG = 40.0


def shade(h, px, az_deg, el_deg, reach_mm=3.0):
    """Lambert shading with soft cast shadows of a height map h (mm, + towards the camera; px mm per
    sample), lit from azimuth az in the image (0: from +x, 90: from +y) at elevation el."""
    az, el = np.radians(az_deg), np.radians(el_deg)
    L = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8 / px
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8 / px
    n = np.stack([-gx, -gy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    lit = np.ones_like(h)
    H, W = h.shape
    for k in np.arange(2.0, reach_mm / px, 2.0):
        hk = cv2.warpAffine(h, np.float32([[1, 0, -k * np.cos(az)], [0, 1, -k * np.sin(az)]]), (W, H),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)     # h at p + k towards the light
        lit = np.minimum(lit, np.clip(1 - (hk - (h + k * px * np.tan(el))) / 0.03, 0, 1))
    return np.clip(n @ L, 0, None).astype(np.float32) * lit


def area_down(a, ss, valid):
    """Mean over ss x ss blocks of the valid samples; NaN where under half are valid."""
    H, W = a.shape[0] // ss, a.shape[1] // ss
    w = valid.astype(np.float32)
    num = cv2.resize(np.where(valid, a, 0).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    den = cv2.resize(w, (W, H), interpolation=cv2.INTER_AREA)
    out = num / np.maximum(den, 1e-6)
    out[den < 0.5] = np.nan
    return out


def load(npz_path):
    d = np.load(npz_path)
    ss = int(d["ss"])
    depth_s = d["depth"]
    valid_s = np.isfinite(depth_s)
    below = d["below"].astype(np.float32)
    step = float(d["step_mm"])
    K, Rc, tc = d["K"], d["Rc"], d["tc"]
    x0, y0, x1, y1 = [int(v) for v in d["box"]]
    depth = area_down(depth_s, ss, valid_s)
    mask = np.isfinite(depth)
    ch = {}
    # CT value averaged over the first ~0.13 mm and the next ~0.25 mm under the surface
    n1 = max(1, int(round(0.13 / step)))
    n2 = max(n1 + 1, int(round(0.38 / step)))
    ch["skin"] = area_down(below[:, :, :n1].mean(2), ss, valid_s)
    ch["under"] = area_down(below[:, :, n1:n2].mean(2), ss, valid_s)
    # relief: height above the local mean surface, and facing ratio from the depth gradient
    far = np.nanmax(depth_s)
    dz = np.where(valid_s, depth_s, far)
    px_mm = depth_s[valid_s].mean() / K[0, 0] / ss          # size of one supersample at the fragment
    rel = cv2.GaussianBlur(dz, (0, 0), 0.4 / px_mm) - dz
    gx = cv2.Sobel(dz, cv2.CV_32F, 1, 0, ksize=3) / 8 / px_mm
    gy = cv2.Sobel(dz, cv2.CV_32F, 0, 1, ksize=3) / 8 / px_mm
    ch["relief"] = area_down(np.clip(rel, -0.5, 0.5), ss, valid_s)
    ch["facing"] = area_down(1 / np.sqrt(1 + gx * gx + gy * gy), ss, valid_s)
    # pit: how far a pixel lies below the highest point within 0.2 and 0.3 mm (cracks, the foot of steps)
    dn = np.where(mask, depth, np.nanmax(depth)).astype(np.float32)
    for k in (5, 9):
        ch[f"pit{k}"] = np.where(mask, -np.clip(dn - cv2.erode(dn, np.ones((k, k), np.uint8)), 0, 0.6), np.nan)
    # slope of the surface along the image axes (depth change per pixel), smoothed over a pixel
    ds = cv2.GaussianBlur(np.where(mask, depth, np.nanmedian(depth)).astype(np.float32), (0, 0), 1.0)
    ch["gx"] = np.where(mask, cv2.Sobel(ds, cv2.CV_32F, 1, 0, ksize=3), np.nan)
    ch["gy"] = np.where(mask, cv2.Sobel(ds, cv2.CV_32F, 0, 1, ksize=3), np.nan)
    # layers: the CT value at fixed depths under a smoothed first surface.  The first surface is noisy to
    # a few hundredths of a mm on a flat face, which scrambles "skin"; under a smoothed surface the fibre
    # weave shows.  (Meaningless where the surface is rough at the 0.3 mm scale.)
    fill = np.where(valid_s, depth_s, np.nanmedian(depth_s)).astype(np.float32)
    ref = cv2.GaussianBlur(cv2.blur(cv2.medianBlur(fill, 5), (9, 9)), (0, 0), 3.0)
    n = below.shape[2]
    yy, xx = np.mgrid[0:below.shape[0], 0:below.shape[1]]
    air = float(below[:, :, 0][valid_s].min())
    for o in LAYER_MM:
        j = (ref + o - depth_s) / step - 1.0                # below[j] is at depth + (j + 1) * step
        above = j < -0.5
        j = np.clip(np.nan_to_num(j), 0, n - 1.001)
        j0 = j.astype(int)
        val = below[yy, xx, j0] * (1 - (j - j0)) + below[yy, xx, j0 + 1] * (j - j0)
        val[above] = air
        ch[f"layer{int(round(o * 100)):02d}"] = area_down(val, ss, valid_s)
    # shade_r, shade_l: the surface lit as the frames are, from +x and from -x at LIGHT_ELEVATION_DEG
    hs = -cv2.GaussianBlur(cv2.medianBlur(np.where(valid_s, depth_s, far).astype(np.float32), 5), (0, 0), 1.0)
    for name, az in (("shade_r", 0.0), ("shade_l", 180.0)):
        ch[name] = area_down(shade(hs, px_mm, az, LIGHT_ELEVATION_DEG), ss, valid_s)
    # 3D point of each multispectral pixel, in CT mm
    u, v = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    xyz = (cam - tc) @ Rc                                   # Rc^T (cam - tc)
    return dict(box=(x0, y0, x1, y1), ss=ss, depth=depth, mask=mask, channels=ch, xyz=xyz.astype(np.float64),
                K=K, Rc=Rc, tc=tc)


def to8(a, lo=1, hi=99):
    f = np.isfinite(a)
    l, h = np.percentile(a[f], [lo, hi])
    return (np.clip((np.nan_to_num(a, nan=l) - l) / max(h - l, 1e-6), 0, 1) * 255).astype(np.uint8)
