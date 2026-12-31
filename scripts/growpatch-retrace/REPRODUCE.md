# Local checks and research replay

## Run from this checkout

Start in `scripts/growpatch-retrace` with Python 3.10 or later. The demos and tests need no scroll data.

```sh
RUN=$(mktemp -d)
python3 -m venv "$RUN/venv"
. "$RUN/venv/bin/activate"
python -m pip install '.[zarr]' ./order ./witness
python -m witness.demo "$RUN/demo"
python -m order.viewer "$RUN/simulation.html" --demo
for suite in tests span_tests order/tests witness/tests; do
  python -m unittest discover -s "$suite" || exit 1
done
python -m unittest order.lines.tests witness.walk_tests
```

Open `$RUN/demo/inspection/review.html` locally. See [Retrace](README.md) for expansion, [Span](span/USAGE.md) for survey reconstruction and [Witness](witness/USAGE.md) for reviewing a pair.

### Start from a Paris 4 quad

Read the [data terms](https://dl.ash2txt.org/LICENSE.txt) before downloading. Set `SCAN` to a local copy of the EduceLab-Scrolls Paris 4 CT cube `01744_02768_04048_volume.nrrd` (external_01). Inspect the center of the first proposal in CT before using its cell as a new start.

```sh
growpatch-retrace grow "$SCAN" "$RUN/seed" --nrrd-axes zyx --auto \
  --extent 32 --volume-id 20230205180739 --voxel-um 7.91
growpatch-retrace grow "$SCAN" "$RUN/from-quad" --nrrd-axes zyx \
  --mesh "$RUN/seed/surface" --quad 16 16 --extent 48 \
  --volume-id 20230205180739 --voxel-um 7.91
growpatch-retrace verify "$RUN/from-quad"
```

## Private research archive

All remaining sections describe the original private checkout. Villa omits the `study` package, release wheels, frozen manifests and bulk evidence. The historical audits, stock comparison, grading and exact replay commands below require that archive, even with the public CT available. The same limitation applies to the [Order](order/REPLAY.md) and [Witness](witness/REPLAY.md) research procedures.

## 1. Audit every file offline

```sh
python3 tools/recount.py --manifest
python3 tools/transfer_audit.py
```

Both use only the Python standard library. The first checks file bytes, research locks, method and case coverage, baseline comparisons, exposure to individual groups, scored totals, reviewed-center retention, installed-operator digests and cross-scroll gate decisions. The second prints the five error means on each additional archive. These checks start with the measured case and cell rows. Recomputing the voxel measurements or bootstrap draws needs original sources and the numerical environment below.

## 2. Install the released commands

Use a Python 3.12 environment. The recorded runs used CPython 3.12.14 on Linux x86-64, NumPy 2.5.5, SciPy 1.17.0, tifffile 2026.12.12, numcodecs 0.17.1 and Pillow 13.0.0. Packaging used pip 26.2.2, setuptools 78.1.0, wheel 0.48.0 and packaging 26.4. Same-platform exact hashes are sensitive to floating-point implementations, codecs, fonts and build tools. Do not relax a failed equality check silently. A different byte record requires investigation.

```sh
RUN=$(mktemp -d)
CACHE="$RUN/source"
python3 -m venv "$RUN/venv"
. "$RUN/venv/bin/activate"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python -m pip install -r requirements-replay.txt
python -m pip install --no-deps \
  dist/growpatch_retrace-0.1.0-py3-none-any.whl \
  dist/calibrated/growpatch_retrace_span-0.2.0-py3-none-any.whl
growpatch-retrace --help
growpatch-span --help
```

If the exact build environment is unavailable, the package metadata lists broader runtime minimums. Use the offline recount for independent arithmetic checks. Keep your results separate when reproducing with different software. The core needs no network, weights or other private project at run time. Use [the operator guide](README.md) and [the sparse-survey guide](span/USAGE.md) for local inputs.

### A small, real end-to-end example

```sh
python -m study.one external_01 --download --cache "$CACHE"
python -m examples.stock_patch external_01 "$RUN/from-stock" --cache "$CACHE"
python -m growpatch_retrace verify "$RUN/from-stock"
```

The first command uses 17,403,766 source bytes for this case. It predicts all four surfaces, checks the geometry fingerprints against the saved forecast, regenerates them and scores the manual IDs using two implementations. It checks **96** recorded area fields. See the [verified run](evidence/one.txt). Expected connected areas at radius 96 are 1.60432988 for CT, 1.64660392 on the same midpoint foreground, 1.51981796 for the supplied stock and 1.58457158 for CT from one complete stock cell. All areas are mm². Without --cache the temporary files are discarded. The second command constructs a local tifxyz input from the saved stock geometry and exercises the installed CLI. Inspect the new surface directory. For a repeat, choose a different destination.

## 3. Rebuild the software and simulations

The package builds use only locally installed dependencies. Each uses a staging directory. The core builds its wheel twice from one normalized source archive. Its separate repeat build also reproduced the archive. The extension independently stages both builds. Each installer runs the tests on the installed wheel from a separate directory. See [70 core tests](evidence/build-repeat.txt), [29 extension tests](evidence/transfer/build.txt) and the [initial extension](evidence/span/build.txt).

```sh
python tools/build.py "$RUN/core"
python tools/build_span.py "$RUN/span" --core "$RUN/core/growpatch_retrace-0.1.0-py3-none-any.whl"
for f in "$RUN/core/"*; do cmp "$f" "dist/$(basename "$f")"; done
for f in "$RUN/span/"*; do cmp "$f" "dist/calibrated/$(basename "$f")"; done
python -m examples.contact > "$RUN/fixed.jsonl"
python -m study.phantom > "$RUN/automatic.jsonl"
python -m span.synthetic > "$RUN/sparse.jsonl"
python -m span.transfer --simulate > "$RUN/transfer.jsonl"
```

The two sparse versions have the same distribution name. Install only one per environment. To reproduce the initial release exactly use the [0.1.0 code and build recipe](https://github.com/sa6ag9/vesuvius-growpatch/tree/3f287851612ef04ca9b7b41a42a786428dca778e/retrace) in a separate checkout. The research scripts import from the checkout. The installed exercises additionally import the package under its distinct installed name.

## 4. Reconstruct the nine additional surfaces

Pick a single window first. Each CT fetch reads only the 128³ chunks intersecting required tiles. The OBJ, CT and emitted float arrays occupy memory. Budget several GB per process. The full roster requests 987 CT chunks per pass. Only use the --save-local switch to retain measured geometry outside this checkout. The installed exercise can be used without that switch when only checks and tables are needed.

```sh
CASE=20230422213203
python -m span.transfer "$RUN/first-record" --cases "$CASE" --download
cmp "$RUN/first-record/$CASE.json" "evidence/transfer/forecasts/$CASE.json"
python -m span.transfer "$RUN/first-eval" --cases "$CASE" --download \
  --verify evidence/transfer/forecasts --figures
python -m span.installed_transfer "$RUN/first-operator" --cases "$CASE" \
  --download --cli --save-local "$RUN/view-inside-volume"
```

The last command reads back five distinct tifxyz directories and checks exact agreement with the research geometry. Its optional --cli test uses a local Zarr v2 subset, fills a smaller 6 × 6 survey and verifies and replays it in a separate interpreter. Only the original needed blocks are written. The sparse local Zarr reader fails on missing blocks. Arbitrary windows may not contain a complete 6 × 6 subchart with the full depth halo inside the earlier block set. The default first window supports it.

```sh
python -m span.transfer "$RUN/transfer" --download \
  --verify evidence/transfer/forecasts --figures
python tools/transfer_audit.py --folder "$RUN/transfer" --record "$RUN/decisions.json"
cmp "$RUN/decisions.json" evidence/transfer/comparison.json
python -m span.installed_transfer "$RUN/installed" --download --cli
```

Every case checks the source chart and volume metadata, compressed chunk bytes, CT profiles, sparse anchor digests and final geometry before forming the dense reference. The source mesh is public and supplies the anchor coordinates. The audit uses the archived CPU timings so the decision file excludes timing drift from a rerun. Independently compare your timing CSVs if performance matters. [Raw-source identifiers and scaled chart coordinates](span/transfer.json) · [Selection, algorithm and decision rule](span/TRANSFER.md)

## 5. Original Paris 4 survey study

```sh
python -m span.study "$RUN/original" --cache "$CACHE" --download \
  --verify evidence/span/forecasts.json --figures
python -m span.demo "$RUN/original-installed" --cache "$CACHE" --download
python -m span.retrospective "$RUN/reused" --cache "$CACHE" --download
```

The first two use the original three algorithms. The last operation evaluates the later options on already studied areas. The initial forecasts preceded inspection of their dense error scores. These three charts must not be added to the nine-window transfer test. Figure programs use DejaVu Sans, its bold face, and DejaVu Sans Mono from /usr/share/fonts/truetype/dejavu or the RETRACE_FONTS directory.

## 6. Full local comparisons on P.Herc. Paris 4

For all models, including the earlier separate comparator, install [Scrollphase 0.5.0 at the pinned private revision](https://github.com/sa6ag9/Vesuvius-Progress-Plus/tree/2b08377e723bdfb79f00780fc4d979e348881e27/ordered-surfaces) into this environment. Access to that separate program is needed only where it is used. The data-free tests, one-case demonstration, archive reconstruction and independent arithmetic checks work without it.

```sh
python -m pip install --no-deps \
  'git+https://github.com/sa6ag9/Vesuvius-Progress-Plus.git@2b08377e723bdfb79f00780fc4d979e348881e27#subdirectory=ordered-surfaces'
python -c 'from study.predict import earlier; earlier()'
python -m study.run predict "$RUN/predict" --cache "$CACHE" --download --workers 2
cmp "$RUN/predict/forecasts.json" evidence/forecasts.json
python -m study.run score "$RUN/measured" --cache "$CACHE" --download \
  --lock evidence/forecasts.json --workers 2
python -m study.compare "$RUN/results" "$RUN/measured" --cache "$CACHE" --download
python -m study.ceiling "$RUN/bounds.csv" --cache "$CACHE" --download
python -m study.plates "$RUN/figures" --cache "$CACHE" --download
```

The prediction pass does not access identity arrays. The score pass regenerates the same method roster and checks digests before grading each case. A complete pass uses 74 disjoint 256³ cubes, multiple layers of annotations and a multi-GB cache. Reducing the worker count reduces peak memory. The optional --only mode is for selected methods and cannot replace a full-roster comparison. [Inputs](study/inputs.json) · [Manual labels](study/labels.json) · [Saved stock and midpoint controls](study/controls.json) · [Published summaries](study/upstream.json)

The boundary test has its own predictions and outputs. It is separated from the default operation because the joint comparison failed.

```sh
for GROUP in development comparison; do
  python -m study.boundaries "$GROUP" "$RUN/$GROUP-cross" --cache "$CACHE" \
    --download --workers 2 --verify "evidence/boundaries/$GROUP/traversals.json"
  python -m study.boundary_summary "$GROUP" "$RUN/$GROUP-cross" "$RUN/$GROUP-totals"
done
python -m study.crossings "$RUN/crossings.png" --cache "$CACHE" --download
```

### Axes and six additional cubes

```sh
python -m study.registration "$RUN/registration" --cache "$CACHE" --download
python -m study.wider "$RUN/wider.csv" --cache "$CACHE" --download
python -m study.wider_inputs "$RUN/wider-inputs.csv" --cache "$CACHE" --download
python -m study.installed "$RUN/registered-cli.csv" --cache "$CACHE" --download
python -m study.registered "$RUN/extra-pred" --cache "$CACHE" --download --workers 2
cmp "$RUN/extra-pred/predictions.json" evidence/north/predictions.json
python -m study.registered "$RUN/extra-score" --cache "$CACHE" --download \
  --workers 2 --verify evidence/north/predictions.json
python -m study.north_tally "$RUN/extra-score" "$RUN/extra-totals"
python -m study.axis_figure "$RUN/registration.png"
```

The installed-operator and registered study use the frozen axis table after checking source hashes. The separate registration commands recompute that table. Cross-check against [axes](evidence/axes.csv) and [wider probes](evidence/wider.csv). The six additional masks are registered from occupancy only after predictions. Use study.registered as the entry point. The routine in study.north predates the axis correction and is retained to document the algorithm and initial plan.

### Rejected learned contact control

Only this optional experiment needs the CPU build of PyTorch 2.8.0. It uses a deterministic seed, two training threads and 12 development cases. No downloaded weights are needed. Keep the resulting parameter archive and source patches local.

```sh
python -m study.contact_experiment inputs --cache "$CACHE" --download
python -m study.contact_experiment train --cache "$CACHE" --download --weights "$RUN/contact.npz"
python -m study.contact_experiment evaluate --cache "$CACHE" --download \
  --weights "$RUN/contact.npz" --table "$RUN/contact.csv"
```

## Provenance and custody

The frozen code, data identifiers and results are in the [research history](HISTORY.md). An archived digest records the bytes of one artifact. It cannot substitute for evidence that a reported surface follows the intended papyrus. Keep CT, labels, meshes, fitted parameters and unreviewed findings off public channels. This project does not submit anything.
