# Rebuild the geometry comparisons

Run from the unpacked project root with the package installed. A CPU is sufficient. The default check makes no network calls, executes no third-party comparator code and needs no cache.

```sh
python verification/replay.py
```

This reconstructs the 64 × 64 gap in **PHerc. 1447, w058, row 160, column 640** from the intact four-ring collar. It recomputes Repair, Pinpoint's automatic surface, the point selection and every simulated correction. It checks the forecast against the original lock before measuring the simulated response. Each of the 15 method rows must then match the published table, including its SHA-256 of the corrected XYZ values. A differing lock, hash, count, refusal, measurement or floating-point score fails the run.

| Method | Within 3 normal voxels | Beyond 10 | Within 3 Euclidean voxels |
| --- | ---: | ---: | ---: |
| Guided M7 | 1,311 | 1,165 | 501 |
| Repair 1.0.0 | 3,240 | 0 | 2,572 |
| Automatic | 3,276 | 15 | 2,631 |
| Simulated pin | 3,311 | 0 | 2,661 |
| Simulated center | 3,449 | 0 | 2,751 |

The center does better in this example. Compare all sites before interpreting a single case. These are XYZ comparisons with a published chart. A simulated response uses information a human reviewer must infer from a scan. Neither reading skill nor ink recovery is measured here.

The offline fixture [w058-160-640.npz](sources/w058-160-640.npz) contains three derived float32 arrays. The 72 × 72 × 3 reference supplies the collar and scoring truth. The second 72 × 72 × 3 array is the **saved** guided proposal. The 66 × 66 × 137 profiles hold normalized M7 samples along the original predicted normals. The replay recomputes their origins and normals and checks the hashes before using the profiles. It skips acquisition, M7 interpolation and the upstream guided solve. Use the original-input mode below to check those steps. No raw CT or network weights are included in this fixture.

## Recreate the selection

[The catalog](sources/catalog.json) gives zero-based crop origins in chart knots, reference digests, exact URLs, region identifiers, archive member ranges, and pinned SHA-256 values. [Primary coverage](sources/primary-coverage.csv) records the eligible lattice windows. [Control coverage](sources/control-coverage.csv) records the 31 previous control boxes, including the 19 exclusions. Inspect the sources and terms below before using `--fetch`. Omitting that flag enforces local-only reads.

```sh
python verification/replay.py --selection --fetch --cache pinpoint-inputs
python verification/replay.py --controls --fetch --cache pinpoint-inputs
```

These commands read mesh TIFFs. They do not read score files or execute comparator code. The first checks the proposed M7 sampling positions against the pinned archive inventory. The second validates control eligibility at the recorded crop origins. It only requests the required mesh members from each strip archive.

| Source | Accepted | Selection |
| --- | ---: | --- |
| PHerc. 1447 development | 24 | 12 benchmark holes each on w058 and w060 |
| PHerc. 1447 primary | 127 | 38 of 231 on w058, 33 of 237 on w060, 56 of 268 on w062 |
| PHerc. 814 and 841 development | 24 | First 12 sorted regions on each transfer chart |
| PHerc. 814 and 841 controls | 12 | Existing annotated sites on four different windings |
| PHerc. 814 and 841 extension | 54 | 12 of 12 and 42 of 119 remaining regions had required M7 support |

The archive covers **241 scored regions**. A complete replay checks 3,615 result rows with the comparator or 3,374 without it. The primary set remains the 127 new PHerc. 1447 windows. The optional extension retains all 131 attempted coordinates in the catalog. [The 77 exclusions](../evidence/extension/excluded.json) each lack at least one required M7 interpolation input in this archive. The selection audit verifies these absences directly against the pinned block inventory. These data were unavailable during evaluation. Their absence here says nothing about current availability on the public host.

### Checks performed for this package

Using cached public M7 data and previously saved guided grids, the replay reproduced all 48 development, 139 fresh and control, and 54 extension region locks. All **3,615 rows** matched exactly, including output hashes. The 12 controls used saved reference crops checked against the catalog. Separately, all 24 original guided benchmark crops matched their published TIFFs. The lattice audit reproduced every primary and extension inclusion and exclusion. This verifies the local comparison. The check did not retrieve the full collection again or rerun the upstream solver for every site.

The two transfer **filenames** contain T040. The published winding inventory identifies PHerc. 814 T040 and PHerc. 841 **T065** in whole-scroll coordinates. The latter is named T040 within its batch. The catalog preserves the original paths. Site names can repeat across groups. For instance, `new/PHerc0814-013` and `extension/PHerc0814-013` identify different charts.

For development on PHerc. 1447 the benchmark rectangles start at row and column (768, 408) and (168, 648). Each is 288 × 384 knots. Crop origins are offset by 12 knots plus multiples of 96. Other lattice windows start on an 80-knot grid. Their 72 × 72 XYZ charts must be complete, adjacent spacings must be in [1, 10] voxels and the norm of the cross product of the coordinate gradients must exceed 1. Sort by the SHA-256 of `chart/row/col`. The primary set excludes 40 windows overlapping the benchmark rectangles and 569 missing required M7 support from the cached archive. This conditions the sample on available data. Multiple windows can lie on neighboring windings in the same volume.

## Rerun from original public inputs

### Project methods only

To rerun the 14 project methods from original inputs without executing an external comparator, use this command. It downloads missing public data on demand. Omit `--fetch` when the cache is ready.

```sh
python verification/replay.py --native --fetch --group all --cache pinpoint-inputs
```

This mode explicitly omits the guided result and its forecast digest. The original trial interface always takes a comparator array. For this mode the adapter supplies the already locked Repair baseline in that unused slot and discards the duplicate row. The planner never takes the guided array as input. Every other forecast field and all 14 retained rows must still match exactly. The saved lock files are read-only.

### Full comparator

Review [the pinned comparator](https://github.com/salasana7/papyrus-repair/blob/bae01dea0e894d54e7e5ff9cf4f21455c4dad67d/fill.py) first. `--upstream` explicitly permits execution of its five numerical functions and SciPy imports. The source is accepted only at SHA-256 `b7bf07a94b5152917954d551d6e1b6b06ed6bd30007638b59c4a8b6d6d0869a8`. `--fetch` separately enables network access. A full uncached run involves many requests. Allow several GB of local storage and use a trusted writable cache. Each validated object is saved for reuse.

```sh
python verification/replay.py --upstream --fetch --cache pinpoint-inputs --case new/w058-160-640
python verification/replay.py --upstream --fetch --cache pinpoint-inputs --group all --out geometry-replay.csv
```

Use `--group dev`, `--group new` or `--group extension` to run a subset. `new` contains separate fresh and control cohorts. The group run uses the scored cases in `evidence/<group>/locked.json` and compares each method with `counts.csv`. Count excluded candidates separately. The combined CSV retains cohort and winding. Use both when joining records. The original tables are never overwritten with changed results.

For the 24 original PHerc. 1447 development gaps, the recorded comparator is the **published** guided mesh in the pinned benchmark. These cases use its exact XYZ TIFFs from `examples/<winding>/guided/`, which retain the original float32 rounding. A fresh per-window solve can yield different digests. All other sites use the pinned numerical functions on the same masked input and M7 coordinates as the original trial.

The sampler rejects unsupported interpolation. A missing chunk in a corner of the enclosing cuboid is harmless only if every measured location still has full trilinear support. The guided comparator checks support at the same coordinates supplied to its interpolation function. Repair checks sampling support separately. No alternative crop is tried after a mismatch.

### Using existing local files

* Place raw M7 level-zero metadata and compressed chunks at `<cache>/m7/<scroll>/.zarray` and `<cache>/m7/<scroll>/<z>/<y>/<x>`. Scroll names include the prefix and leading zeros, e.g. `PHerc0814`.
* Store the three entire TIFFs for a chart at `<cache>/charts/<chart>/{x,y,z}.tif`. Geometry replays can instead read a verified reference crop at `<cache>/regions/<group>/<case>.f32`. The selection audits need full charts.
* For a cached upstream solve put the exact `fill.py` in the cache root and the six original PHerc. 1447 benchmark planes under `<cache>/examples/<winding>/guided/{x,y,z}.tif`. For a fully offline replay with previously saved comparator results, replace `--upstream` with `--local-guided`, omit `--fetch`, and supply `<cache>/guided/<group>/<case>.f32`. This option recomputes Repair and all Pinpoint methods, then checks the saved comparator grid against its original lock. Both crop formats are C-order little-endian float32, shape (72, 72, 3), XYZ last.
* The reference environment used CPython 3.12.14, NumPy 2.5.5, SciPy 1.17.0, tifffile 2026.12.12 and numcodecs 0.17.1 on Linux. The script sets single-thread BLAS and OpenMP before loading NumPy. Different numerical libraries or architectures can change the last bits of a solve. Exact replay fails on such differences. Retain the diagnostic and compare the environment before interpreting a failure.

## Sources and use

* Youssef Nader and collaborators published the [PHerc. 1447 surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317). The fixture crops their w058 surface and stores a derived comparator proposal.
* GreenTomato5 published the [transfer meshes](https://huggingface.co/datasets/GreenTomato5/herculaneum-winding-meshes/tree/04b7eab94d59c24b09968c7c84757c7d7e54de23) and [control strips](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips/tree/7c359aeee0cc6584ca9f2395c57f09da1185d6dc).
* Vesuvius Challenge and EduceLab supply [surface predictions and volume data](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/). The fixture interpolates M7 from scan 20250521151220, model output 20260413222639, along reconstructed surface normals and divides by 255.
* [salasana7, papyrus-repair](https://github.com/salasana7/papyrus-repair/tree/bae01dea0e894d54e7e5ff9cf4f21455c4dad67d) supplied the original benchmark design and guided comparator. Its code remains at the source.
* The derived fixture is for research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Preserve the original source terms for all downloaded or derived data and third-party code. The project MIT license covers the project software.
