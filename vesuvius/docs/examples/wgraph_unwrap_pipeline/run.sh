#!/usr/bin/env bash
# run.sh settings.env [full|slab] [inspect]: the winding pipeline from traced fibers to solved windings
# (docs/wgraph-unwrap-pipeline.md); with "inspect" also the optional inspection outputs (fibers on the flattened
# spiral, a short section unwrap as OBJ and render). Renders the config templates beside this script into $RUN and
# runs every stage in order. Resumable: a stage with "exit 0" in $RUN/times.log is skipped. Each stage's output and resource use
# (/usr/bin/time -v) go to $RUN/logs/<stage>.log.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); . "$1"; VARIANT=${2:-full}; INSPECT=${3:-}
export PYTHON EMBEDDING VOLUME_HTTPS RUN TILES VOLUME_ID COORDINATE_SPACE UMBILICUS FOLDS NORMAL_MANIFEST WINDING_MANIFEST NORMAL_PROVENANCE \
  WINDING_PROVENANCE VOLUME_S3 CACHE_ROOT GPU THREADS SECTION_Z_RANGE SECTION_TURNS
# The sign store the listing and the solve read. For a scroll the catalog does not orient, HANDEDNESS (+1/-1) is
# stated once on a store over the pass 2 signs; the solve and the inspection read the direction from there.
export SIGNS=$RUN/pass2/signs.vcobj; [ -z "${HANDEDNESS:-}" ] || SIGNS=$RUN/pass2/signs-directed.vcobj
export UMBILICUS_SHA256=$(sha256sum "$UMBILICUS" | cut -d' ' -f1)
VARS='${RUN} ${TILES} ${VOLUME_ID} ${COORDINATE_SPACE} ${UMBILICUS} ${UMBILICUS_SHA256} ${FOLDS} ${NORMAL_MANIFEST}
  ${WINDING_MANIFEST} ${NORMAL_PROVENANCE} ${WINDING_PROVENANCE} ${VOLUME_S3} ${CACHE_ROOT} ${GPU} ${THREADS} ${SIGNS} ${SECTION_Z_RANGE} ${SECTION_TURNS}'
mkdir -p "$RUN"/{logs,pass1,pass2,inference,inspection}
for f in stream_import.json pass1/extract.json pass1/stages.json neighbours.json pass2/extract.json pass2/stages.json \
    listing.json winding.json inspection/cache-s128.json inspection/cache-s16.json inspection/map.json \
    inspection/spiral_fibers.json inspection/section.json; do
  src=$HERE/$f; [ "$VARIANT" = slab ] && [ -f "$HERE/slab/$f" ] && src=$HERE/slab/$f
  envsubst "$VARS" < "$src" > "$RUN/$f"
done
step() { local name=$1; shift; grep -q "^$name exit 0 " "$RUN/times.log" 2>/dev/null && return 0; local s=$(date +%s)
  export -f infer; /usr/bin/time -v bash -c '"$@"' _ "$@" > "$RUN/logs/$name.log" 2>&1; local e=$?
  echo "$name exit $e $(( $(date +%s)-s )) s" >> "$RUN/times.log"; [ $e -eq 0 ] || exit $e; }
infer() { $PYTHON -m dinovol_2.winding.infer_crossings "$1" --crossings "$RUN/$2" --embedding "$EMBEDDING" \
  --volume "$VOLUME_HTTPS" --cache-dir "$CACHE_ROOT" --out "$RUN/inference/$2.npz" --device cuda:$GPU \
  --slab-chunk-rows 2 --workers 24 --reader-threads 16 --batch 8192 --gpu-pooling; }
step import $PYTHON -m vesuvius.wgraph import $RUN/stream_import.json -i $TILES -o $RUN/fibers.vcobj
step pass1-extract $VC_BIN/vc_fiber_constraints $RUN/pass1/extract.json
step pass1-hvb $PYTHON -m vesuvius.wgraph hvb $RUN/pass1/stages.json -i $RUN/pass1/constraints.vcobj -o $RUN/pass1/classes.vcobj
step pass1-sign $PYTHON -m vesuvius.wgraph sign $RUN/pass1/stages.json -i $RUN/pass1/classes.vcobj -o $RUN/pass1/signs.vcobj
step neighbours $VC_BIN/vc_fiber_neighbours $RUN/neighbours.json
step pass2-extract $VC_BIN/vc_fiber_constraints $RUN/pass2/extract.json
step pass2-hvb $PYTHON -m vesuvius.wgraph hvb $RUN/pass2/stages.json -i $RUN/pass2/constraints.vcobj -o $RUN/pass2/classes.vcobj
step pass2-sign $PYTHON -m vesuvius.wgraph sign $RUN/pass2/stages.json -i $RUN/pass2/classes.vcobj -o $RUN/pass2/signs.vcobj
[ -z "${HANDEDNESS:-}" ] || step direction $VC_BIN/vc_winding_handedness $SIGNS --base $RUN/pass2/signs.vcobj \
  --volume $VOLUME_ID --import $UMBILICUS --set $HANDEDNESS
for kind in perpendicular parallel; do
  step list-$kind $PYTHON -m vesuvius.neural_tracing.fiber_trace_3d.fiber_winding_labels --order sign --kind $kind \
    --config $RUN/listing.json --root $RUN --out $RUN/$kind --workers $THREADS
done
step infer-perpendicular infer "$HEAD_PERPENDICULAR" perpendicular
step infer-parallel infer "$HEAD_PARALLEL" parallel
step override $PYTHON -m vesuvius.neural_tracing.fiber_trace_3d.fiber_winding_labels --out $RUN/override.npz \
  --winding-override $RUN/perpendicular $RUN/inference/perpendicular.npz \
  --winding-override $RUN/parallel $RUN/inference/parallel.npz
step winding $PYTHON -m vesuvius.wgraph winding $RUN/winding.json -i $SIGNS -o $RUN/winding.vcobj
echo "pipeline done" >> "$RUN/times.log"
[ "$INSPECT" = inspect ] || exit 0
I=$RUN/inspection
step cache-s128 $VC_BIN/vc_fiber_cache $I/cache-s128.json
step cache-s16 $VC_BIN/vc_fiber_cache $I/cache-s16.json
step map $VC_BIN/vc_winding_map $I/map.json
step spiral-fibers $VC_BIN/vc_winding_unwrap $I/spiral_fibers.json
step spiral-fibers-draw $PYTHON $HERE/inspection/draw_spiral_fibers.py $I/spiral $PREVIEW_TURNS
step section $VC_BIN/vc_winding_unwrap $I/section.json
echo "inspection done" >> "$RUN/times.log"
