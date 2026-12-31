#!/usr/bin/env python3
"""Fixture tests: synthetic arrays with injected defects; each instrument must
report the statistic that exposes its defect. Prints numbers, writes receipt JSON."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pixel_instruments as pi

rng = np.random.default_rng(1203)
results = {}

# F1: seam shift — smooth field, then shift right half of each 128-chunk by 3 px vertically on one plane stack
base = np.zeros((31, 256, 256), dtype=np.float64)
yy, xx = np.mgrid[0:256, 0:256]
smooth = 100 + 40 * np.sin(xx / 17.0) + 30 * np.cos(yy / 23.0)
for z in range(31): base[z] = smooth + rng.normal(0, 1, smooth.shape)
clean = pi.f1_seam_statistic(base.copy(), 128, 128)
seamed = base.copy()
seamed[:, :, 128:] = np.roll(seamed[:, :, 128:], 3, axis=1)
seam = pi.f1_seam_statistic(seamed, 128, 128)
results["F1_seam"] = {"clean": clean, "injected_shift_px": 3, "seamed": seam,
                      # the injected seam is the vertical line x=128: detection on boundary_x
                      "detected": seam["boundary_x"] > clean["boundary_x"] * 1.2 and seam["seam_ratio"] > clean["seam_ratio"]}

# F5: clipping — clip a render to rails + inversion check
src = rng.integers(20, 180, size=(31, 64, 64)).astype(np.float64)
clipped = np.clip(src * 3, 0, 255)
f5c = pi.f5_rail_mass_and_monotone(clipped, src)
inv = 255 - src
f5i = pi.f5_rail_mass_and_monotone(inv, src)
results["F5_clipping_inversion"] = {"clipped": f5c, "inverted_spearman": f5i["spearman_render_vs_source"],
                                    "detected_clipping": f5c["frac_at_255"] > 0.05,
                                    "detected_inversion": f5i["spearman_render_vs_source"] < -0.9}

# F2: merged layer — signal concentrated on central plane vs signal spread to a second distant layer
single = np.zeros((31, 64, 64)); single[15] = rng.integers(50, 200, size=(64, 64))
merged = single.copy(); merged[5] = rng.integers(50, 200, size=(64, 64))
f2s = pi.f2_layer_attribution(single); f2m = pi.f2_layer_attribution(merged)
results["F2_layer_merging"] = {"single_layer": f2s, "merged_layer": f2m,
                               "detected": f2m["off_central_band_signal_fraction"] > f2s["off_central_band_signal_fraction"] + 0.2}

# F4: registration — shift render by (2,-3) vs source
srcp = rng.normal(100, 20, size=(31, 128, 128))
# smooth it so correlation peak is meaningful
from numpy import convolve
def smooth2(a):
    k = np.ones((5, 5)) / 25.0
    return np.stack([np.apply_along_axis(lambda m: convolve(convolve(m, k[0], mode="same"), k[0], mode="same"), 1, plane) for plane in a])
src_s = smooth2(srcp)
shifted = np.roll(src_s, (2, -3), axis=(1, 2))
f4 = pi.f4_registration_residual(shifted, src_s)
f4c = pi.f4_registration_residual(src_s, src_s)
results["F4_registration"] = {"injected_offset_yx": [2, -3], "shifted": f4, "aligned": f4c,
                              "detected": abs(f4["median_offset_yx"][0] - 2) <= 1 and abs(f4["median_offset_yx"][1] + 3) <= 1}

# F6: interpolation null — nearest vs bilinear upsample of a blank-ish field
small = rng.normal(0, 1, size=(31, 32, 32))
def up_nn(a):
    return np.repeat(np.repeat(a, 4, axis=1), 4, axis=2)
def up_lin(a):
    out = np.zeros((a.shape[0], a.shape[1] * 4, a.shape[2] * 4))
    for z in range(a.shape[0]):
        ys = np.linspace(0, a.shape[1] - 1, a.shape[1] * 4); xs = np.linspace(0, a.shape[2] - 1, a.shape[2] * 4)
        y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
        y1 = np.minimum(y0 + 1, a.shape[1] - 1); x1 = np.minimum(x0 + 1, a.shape[2] - 1)
        wy = (ys - y0)[:, None]; wx = (xs - x0)[None, :]
        out[z] = (a[z][np.ix_(y0, x0)] * (1 - wy) * (1 - wx) + a[z][np.ix_(y0, x1)] * (1 - wy) * wx
                  + a[z][np.ix_(y1, x0)] * wy * (1 - wx) + a[z][np.ix_(y1, x1)] * wy * wx)
    return out
f6 = pi.f6_interpolation_null(up_lin(small), up_nn(small))
results["F6_interpolation"] = {**f6, "detected_difference": f6["mean_abs_diff"] > 0}

# F3: coverage audit on synthetic mesh dir
import tempfile, os
with tempfile.TemporaryDirectory() as td:
    md = Path(td) / "mesh.tifxyz"; md.mkdir()
    (md / "meta.json").write_text(json.dumps({"grid_rows": 10, "grid_cols": 10, "cells": 81}))
    (md / "x.tif").write_bytes(b"synthetic"); (md / "y.tif").write_bytes(b"synthetic"); (md / "z.tif").write_bytes(b"synthetic")
    cov = np.zeros((31, 20, 20), dtype=np.uint8); cov[:, :10, :] = 100  # half the pixels uncovered
    # Phase A: coverage comes from the producer's mask channel, not intensity.
    cov_mask = np.zeros((20, 20), dtype=bool); cov_mask[:10, :] = True
    f3 = pi.f3_coverage_audit(cov, md, coverage_mask=cov_mask)
results["F3_coverage"] = {**f3, "detected_gap": f3["coverage_missing_pixels"] == 200 and f3["coverage_fraction"] == 0.5}

receipt = {"schema": "pherc1203-pixel-instrument-fixture-receipt/v1", "results": results,
           "all_detected": all(v.get("detected", v.get("detected_clipping", False)) if isinstance(v, dict) else False for v in results.values())}
# explicit per-instrument detection flags
receipt["detection"] = {"F1": results["F1_seam"]["detected"], "F2": results["F2_layer_merging"]["detected"],
                        "F3": results["F3_coverage"]["detected_gap"], "F4": results["F4_registration"]["detected"],
                        "F5": results["F5_clipping_inversion"]["detected_clipping"] and results["F5_clipping_inversion"]["detected_inversion"],
                        "F6": results["F6_interpolation"]["detected_difference"]}
receipt["all_detected"] = all(receipt["detection"].values())
out = Path(__file__).parent / "PIXEL-INSTRUMENT-FIXTURE-RECEIPT.json"
out.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt["detection"], indent=2))
print("ALL_DETECTED", receipt["all_detected"])
