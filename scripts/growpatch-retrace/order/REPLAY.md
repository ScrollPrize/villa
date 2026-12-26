# Reproduce the competing-layer study

These commands describe the private research checkout. They require the omitted `study` package, evidence, manifests and release artifacts. For villa use the [source install and local checks](../REPRODUCE.md) and [local viewer](REVIEW.md).

## Offline count check

Python 3.12 suffices. These commands check the recorded evidence without a CT archive.

```sh
python3 -B tools/recount.py --manifest
python3 -B order/tally.py
python3 -B order/transition_check.py
python3 -B order/lines/audit.py
python3 -B -m order.focus.audit
sha256sum -c order/GRADING.sha256
sha256sum -c order/PREDICTIONS.sha256
```

The first verifies the current content inventory and the preceding studies. The second validates the historical operator and forecast hashes, checks 464 starts, 5,544 score rows and 462 paired review budgets, regenerates the summaries and repeats the 20,000-draw intervals. Both study decisions should print `True`. The third checks the paired transition analysis against the original scores and flag counts at every scored start. The raw study and counter use two algorithms for connected components. The fourth command checks the independent [P.Herc. 332 line protocol](lines/README.md), including both halves and 51 omissions. The fifth [checks the corrected quality ranking and the rejected shortcut](focus/README.md). Always use the fifth command for the current quality comparator. The original tally retains the historical sign on its third key. The offline commands use the saved tables and source digests.

The [original method digest](METHOD.sha256) refers to the scorer before a two-line [grading correction](GRADING.md). Do not interpret a direct mismatch on that historical script as a forecast change. The tally also reconstructs and verifies the earlier script in memory. [GRADING.sha256](GRADING.sha256) matches the corrected code. [PREDICTIONS.sha256](PREDICTIONS.sha256) records the untouched forecasts.

## Software and artificial example

Use the [numerical environment](../REPRODUCE.md) through the package installation step. Retain the activated environment, `RUN`, `CACHE` and single-thread settings. Use new, external paths for each run. No PyTorch, model download or accelerator is required.

```sh
python -m pip install --no-index --no-deps order/dist/growpatch_retrace_order-0.1.0-py3-none-any.whl
python tools/build_order.py "$RUN/order-build"
cmp "$RUN/order-build/growpatch_retrace_order-0.1.0.tar.gz" order/dist/growpatch_retrace_order-0.1.0.tar.gz
cmp "$RUN/order-build/growpatch_retrace_order-0.1.0-py3-none-any.whl" order/dist/growpatch_retrace_order-0.1.0-py3-none-any.whl
python -m unittest -v order.test_evidence order.test_review
python -m order.simulate "$RUN/synthetic.csv"
cmp "$RUN/synthetic.csv" order/evidence/synthetic.csv
python -m order.viewer "$RUN/simulation.html" --demo
python -m order.plot "$RUN/outcomes.png"
```

For a single offline check across all three current wheels run `python tools/check_release.py`. It uses an isolated installation and checks the CLI entry points. The [initial joint run](evidence/installed-check.txt) passed 70 core, 29 Span, 29 layer and 28 study tests. The 28 study tests include eight synthetic checks on the separate line protocol. The [current validation](focus/installed.txt) also includes 16 tests on support ordering, physical gradients and the inspection decision.

The [build](../tools/build_order.py) makes two copies from source, compares bytes, installs the wheel and the pinned core outside the checkout, checks import locations and runs the installed tests. See [the build receipt](evidence/build.txt). Use Pillow and DejaVu Sans for the plot. Fonts and operating systems can change display bytes. The HTML includes no web library. See [the viewer guide](REVIEW.md) for a screenshot and optional browser checks.

## One real cube, including the largest failure

Read [provenance and terms](../study/PROVENANCE.md) before using the original archive. The CT must use the axis order specified by this study. Grade in native voxels. Use `--download` only to populate the external cache. The commands verify source digests and the experiments check decoded arrays or output records as appropriate.

```sh
python -m order.example "$RUN/failure.html" --case blind_01 --corner 6 --cache "$CACHE" --download
python -m order.installed "$RUN/installed.csv" --case blind_01 --cache "$CACHE"
python -m order.experiment grade "$RUN/single" --only blind_01 --cache "$CACHE" --download
python -m order.transitions "$RUN/single-rays.csv.gz" --only blind_01 --cache "$CACHE"
```

This uses 14,480,210 bytes of CT and 468,938 bytes of manual IDs. The first two commands require only CT. The second rebuilds all eight pairs, verifies stored files and replays using the installed CLI. Its final timing column varies. Inspect the [installed receipts](evidence/installed.csv). The two examples in the last commands have only one cube and cannot replace full-study files.

## Full CT replay

The 58-cube inputs total 976,186,804 bytes of compressed CT and 42,835,909 bytes of manual identities. Do not commit this cache. Each stage reconstructs the surfaces from intensity. The grading pass must match all four forecasts in a cube before it accesses the identity array. The transition pass verifies them again and only computes the primary paired classification. It checks each count against the previous two methods before writing a new aggregate file. Use fewer workers on a smaller machine.

```sh
python -m order.experiment predict "$RUN/predict" --cache "$CACHE" --download --jobs 4
cmp "$RUN/predict/forecasts.csv.gz" order/evidence/forecasts.csv.gz
python -m order.experiment grade "$RUN/grade" --cache "$CACHE" --download --jobs 4
for name in forecasts starts scores review
do
  cmp "$RUN/grade/$name.csv.gz" "order/evidence/$name.csv.gz" || exit 1
done
python -m order.transitions "$RUN/rays.csv.gz" --cache "$CACHE" --jobs 4
cmp "$RUN/rays.csv.gz" order/evidence/transitions.csv.gz
python -m order.development "$RUN/development" --cache "$CACHE" --download --jobs 2
cmp "$RUN/development/development.csv" order/evidence/development.csv
cmp "$RUN/development/northern_reviews.csv" order/evidence/northern_reviews.csv
```

The separate development replay uses 16 older cubes and six additional registered cases. These are outside the 58 scored here and require their own source records. CT studies use the original [input](../study/inputs.json) and [label](../study/labels.json) manifests. The additional cases also use [the northern inventory](../study/north.py) and its [axis correction](../study/NORTH_AXES.md). Recorded CPU time does not enter comparisons. A compressed-byte difference can come from Python or zlib versions. Compare decompressed bytes as a diagnostic and investigate any difference in rows or digests before claiming a reproduction.
