# Check a CT surface correction on PHerc0841

A normal displacement can preserve the shape of a tifxyz grid while moving a vertex to the wrong wrap. Use a small region to check the signed displacement, mask and solver depth constraints before voxelizing a corrected grid. The example uses Villa's CPU reader and an [external, MIT-licensed alignment tool](https://github.com/nathanvendrell-cpu/vc3d-coupled-recto-align/tree/dd9e4a77b576a3a46889cd121ce3c3dc6e9f23ca). No extra dependency is added to Villa.

Use an environment with `vc_reader`, NumPy, tifffile and the linked tool installed. The [w00 mesh](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20260319124803-2.403um.tifxyz/meta.json) is on the public data bucket. Put its `x.tif`, `y.tif`, `z.tif` and `meta.json` in `w00/`. The following commands need no labels, checkpoint or GPU.

### 1. Recover a small grid in the correct voxel frame

This window starts at level-two row 1872, column 3152. It matches the w00 patch in the [reproduction notes](https://github.com/nathanvendrell-cpu/vc3d-coupled-recto-align/blob/dd9e4a77b576a3a46889cd121ce3c3dc6e9f23ca/benchmarks/README.md). The offset along the negative normal reproduces that extraction's center plane. Do not copy this offset or sign to unrelated scans.

```python
from pathlib import Path
import json
import numpy as np
import tifffile
import vc_reader.tifxyz as tx

mesh = tx.read("w00")
sy, sx = (4 * float(s) for s in mesh.scale)
p, valid, n = mesh.resample(
    ((1872 + 0.5) * sy, (3152 + 0.5) * sx), (sy, sx), (96, 96),
    interpolation="bicubic", normals=True,
)
p = (p - 1.5) / 4.0 - 0.125 * n
valid = valid & np.isfinite(p).all(axis=-1)
folder = Path("reference")
folder.mkdir()
meta = dict(format="tifxyz", scale=[1.0, 1.0], type="seg", uuid="w00-patch")
(folder / "meta.json").write_text(json.dumps(meta))
for i, axis in enumerate("xyz"):
    values = np.where(valid, p[..., i], -1).astype(np.float32)
    tifffile.imwrite(folder / f"{axis}.tif", values)
```

### 2. Use the same CT patch for both surfaces

The following example requests public volume chunks over the network. The historical mode uses the original reduced-grid constraint. On this patch the revised mode sees two plausible peaks, so the second command supplies a geometric starting point from the first run's CT initialization. Both output directories must be new.

```sh
ROOT=s3://vesuvius-challenge-open-data/PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr
vc3d-recto-align --tifxyz reference --zarr "$ROOT" --level 2 --anonymous --vox-um 9.612 --flip-normals --historical --out archived --save-diagnostics
vc3d-recto-align --tifxyz reference --zarr "$ROOT" --level 2 --anonymous --vox-um 9.612 --flip-normals --seed-vox -4.5 --out aligned --save-diagnostics
```

### 3. Inspect the exported grids independently

All vertices in this patch are valid and supported, so we can take finite differences across the whole grid. For `--flip-normals`, cross the row tangent with the column tangent to reverse the tool's default orientation.

```python
import json
from pathlib import Path
import numpy as np
import vc_reader.tifxyz as tx

before = tx.read("reference")
assert before.valid.all()
row, col = np.gradient(before.xyz, axis=(0, 1))
normals = np.cross(row, col)
normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
for name in ("archived", "aligned"):
    after = tx.read(name)
    np.testing.assert_array_equal(before.valid, after.valid)
    np.testing.assert_array_equal(before.scale, after.scale)
    delta = after.xyz - before.xyz
    assert np.isfinite(delta).all()
    report = json.loads((Path(name) / "alignment.json").read_text())
    with np.load(Path(name) / "alignment.npz") as maps:
        assert maps["supported"].all()
        expected = normals * maps["z_recto_v5"][..., None]
        np.testing.assert_allclose(delta, expected, atol=0.001)
        gaps = np.minimum(maps["z_upper_v5"] - maps["z_core_v5"],
                          maps["z_core_v5"] - maps["z_lower_v5"])
        print(name, "minimum core gap (voxels)", gaps.min(), "required", report["d_min_vox"])
        assert (gaps > 0).all()
        if name == "aligned":
            assert (gaps >= report["d_min_vox"] - 1e-5).all()
```

The gaps check the tracked core depth (`z_core_v5`) against the solver's lower and upper bounds at each vertex. The exported surface uses a separate recto offset (`z_recto_v5`).

Both runs report `edge_limited=true`. In the aligned run, the predicted lower neighbor lies outside the sampled CT slab, so the solver sets `z_lower_v5` to the slab edge at −12 voxels. The minimum gap of about 6.096 voxels measures clearance to that edge. It does not measure sheet separation.

After interpolation, the archived minimum falls slightly below the required 6.09 voxels. The anchored run satisfies the dense constraint. Initialization changes too, so this comparison does not isolate a single algorithmic change.

Treat the grids as alternatives with a shared ID. Inspect them separately over the same CT sections and follow fibers into neighboring slices. A positive gap checks order along the sampled normals. It cannot establish [sheet identity](../../SCROLL_ANATOMY.md) or ink recovery. Recompute bounds and other geometry-dependent metadata before downstream use.
