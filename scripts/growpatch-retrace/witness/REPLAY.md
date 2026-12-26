# Verify the review experiment

For villa use the [source install and demo](USAGE.md). The commands below require the private repository’s `retrace` directory, including omitted manifests, evidence and release artifacts. Use a fresh external directory. The recorded environment used CPython 3.12.14 on x86-64 Linux. The evaluator needs only Python's standard library. The numerical run and builds use the parent [pinned environment](../requirements-replay.txt).

## 1. Check the existing records without a network connection

```sh
set -eu
RUN=$(mktemp -d)
(cd witness && sha256sum -c MANIFEST.sha256 && sha256sum -c METHOD.sha256)
sha256sum -c witness/REFERENCE.sha256
(cd witness/evidence && sha256sum -c ../FORECAST.sha256 && sha256sum -c ../RESULTS.sha256)
python3 -B -m witness.audit
python3 -B -m witness.supplement
python3 -B -m witness.orientations
python3 -B -m witness.pairs
python3 -B -m unittest -v witness.audit_tests witness.walk_tests
python3 -B -m witness.plot "$RUN/review.svg"
cmp "$RUN/review.svg" witness/evidence/review.svg
```

The checks cover the development and evaluation rosters, five risk categories, comparison to historical methods, one-screen and fixed-count reviews, assignment status, two resampling units, decision rules and the separate simulation and wider-radius totals. The uncertainty calculation uses 20,000 resamples per grouping. Paired differences are method minus control, in count units. Inspect the signs of the differences for losses. A successful audit means the decisions recomputed, including any failed performance criteria.

The [earlier replay](../order/REPLAY.md) checks the parent evidence independently. The [decision plan](PLAN.md), installed wheels and [forecast hashes](FORECAST.sha256) predate the new hand-label scoring. The older study includes scores from these same cubes. This is an additional retrospective evaluation on one roll.

## 2. Build and try a simulated contact

Use a fresh virtual environment with Python 3.12. Run from the same directory with the shell variable RUN set above. Rebuilding and comparing package bytes requires matching packaging tools.

```sh
python -m pip install -r requirements-replay.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python witness/build_review.py "$RUN/rebuild"
for package in witness/dist/*; do
    cmp "$package" "$RUN/rebuild/$(basename "$package")"
done
python -m pip install --no-deps --no-index \
  dist/growpatch_retrace-0.1.0-py3-none-any.whl \
  order/dist/growpatch_retrace_order-0.1.0-py3-none-any.whl \
  witness/dist/growpatch_retrace_witness-0.1.0-py3-none-any.whl
python -m growpatch_witness --version
python -m witness.demo "$RUN/demo"
python -m witness.walk "$RUN/demo/inspection" "$RUN/individual" \
  --expected cd1d760750c93145d8fcc2ac26fcaf24f73c135ba9538516d779ebb468aeb631
python -m witness.simulate "$RUN/simulation.csv"
cmp "$RUN/simulation.csv" witness/evidence/simulation.csv
```

Open `$RUN/demo/inspection/review.html` locally. The [guide](USAGE.md) explains the controls. No scan is needed. The optional `python -m witness.check_ui` uses Playwright and Chromium installed separately to check four screen sizes on the simulation. It checks the canvas, navigation, overlays and export offline. Repeat with `--walk` to check all 192 navigation rows on each screen. The [build log](evidence/build.txt) checks the wheel and source archive twice. `python tools/check_release.py` checks the three earlier packages in isolation.

## 3. Recreate eight reviews of an actual CT cube

Read the [data terms and input notes](../study/PROVENANCE.md) before using any dataset. Only use the download option if permitted. Source files are verified against the manifests in `study`. The cache must stay private and outside the repository. Set CACHE to an existing hash-keyed cache for a fully offline run and omit all download flags. Use a new directory on a volume with space for the complete archive otherwise.

```sh
CACHE="$RUN/cache"
python -m witness.installed "$RUN/installed.csv" --case external_01 \
  --cache "$CACHE" --download --keep "$RUN/real"
cmp "$RUN/installed.csv" witness/evidence/installed.csv
python -m witness.verify_walk --cache "$CACHE"
```

Each start runs the installed growth and inspection commands, checks the paired geometry, the input and exported files, and recomputes the priority maps via the Python interface. Inspect `$RUN/real/1/view/review.html` locally. It contains real CT pixels. Keep the entire tree off public services.

## 4. Refit and independently replay all measurements

The fit uses only the 16 designated development cubes. Prediction uses the CT inputs for the 58 evaluation cubes. The grade command recreates each cube's forecasts and compares them to the locked predictions before loading that cube's label volume. It reconciles all receipt counts for the ordinary surface with the earlier protocol. It never calls the fit. The CLI uses the packaged, frozen weights. The two comparisons below enforce that refitting reproduced them. Lower the job count if RAM is constrained.

```sh
python -m witness.fit "$RUN/fit" --jobs 4 --cache "$CACHE" --download
cmp "$RUN/fit/development.csv" witness/evidence/development.csv
cmp "$RUN/fit/weights.json" witness/growpatch_witness/weights.json
python -m witness.trial predict "$RUN/predict" --jobs 4 --cache "$CACHE" --download
cmp "$RUN/predict/forecast.csv.gz" witness/evidence/forecast.csv.gz
python -m witness.trial grade "$RUN/grade" --jobs 4 --cache "$CACHE" --download
cmp "$RUN/grade/forecast.csv.gz" "$RUN/predict/forecast.csv.gz"
cmp "$RUN/grade/scores.csv.gz" witness/evidence/scores.csv.gz
python -m witness.audit --source "$RUN/grade"
python -m witness.alignment "$RUN/alignment.csv" --cache "$CACHE"
cmp "$RUN/alignment.csv" witness/evidence/alignment.csv
python -m witness.orientations --output "$RUN/orientations.csv.gz" --cache "$CACHE"
cmp "$RUN/orientations.csv.gz" witness/evidence/orientations.csv.gz
```

The final command pair checks all 7,104 orientation correlations from flat indexing and the point-biserial formula. This uses the same samples as the first calculation. Report any discrepancy after changing platforms. The two timing files are observations. Both measure process time through CT prediction, excluding the following ID scoring and orchestration. They are never equality targets. A changed map, assignment, input hash or class count must be investigated.

Data used in the preparation of this work were obtained from the EduceLab-Scrolls dataset. All external terms remain in force.
