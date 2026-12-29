#!/usr/bin/env bash
# run_chain.sh: the spiral chain for one scroll, from a fit preset to 20 cm chunks of the flattened mesh.
#
#   run_chain.sh --tag TAG --preset PRESET --inputs MANIFEST --object-store STORE --cache DIR --out-root DIR [options]
#
# Stages (logs in OUT/logs/<stage>.log; exit code and seconds of each in OUT/times.log, which ends in
# "CHAIN DONE" or "CHAIN FAILED at <stage>"), OUT = OUT_ROOT/TAG:
#   fit      fit_spiral.py (torchrun, --nproc ranks) with the preset, plus --overrides, as FIT_SPIRAL_CONFIG_OVERRIDES
#   anneal   refit_gap_table.py: decaying continuation of everything (--train all --init warm --steps
#            --anneal-steps --lr-final-factor 0.03)
#   pin      pin_gap_table.py: H-only gap-table pin (direct write, --pin-direct-steps steps)
#   export   refit_gap_table.py with one 1e-12 step: the pinned fit's meshes (runs/x_TAG_anneal_pin/meshes)
#   flatten  flatten_fast.py --metric on the export
#   chunk    chunk_flat.py on the flat mesh, voxel size from the manifest's scroll.voxel_size_um
# With --splice-store, three more stages put the store's patches into the pinned fit (splice_patches.py) and
# flatten and chunk the result into runs/x_TAG_anneal_pin_SUFFIX:
#   splice, splice_flatten, splice_chunk
#
# Options:
#   --preset P           a fit preset: a name in configs/ (e.g. pherc_paris3_lowz) or a JSON file
#   --overrides FILE     JSON object layered on the preset (e.g. a smoke run's z range and step count)
#   --nproc N            fit ranks (GPUs), default 1. GPUs come from CUDA_VISIBLE_DEVICES; the stages after
#                        the fit use its first device
#   --cpus LIST          taskset CPU list for every stage (default: no pinning)
#   --threads N          OpenMP/MKL/BLAS/numba threads (default: the size of --cpus, else unset); the fit's
#                        ranks share them
#   --python PY          interpreter (default: $PY, else python3); its environment (native libraries) must
#                        already be set up
#   --anneal-steps N     default 6000;  --pin-direct-steps N  default 200
#   --flatten-args ARGS  extra flatten_fast.py arguments (default: the contents of the preset's
#                        <preset>.flatten_args, if that file exists);  --voxel-um UM  override the chunk voxel size
#   --stop-after STAGE   stop after this stage (also STOP_AFTER=fit in the environment)
#   --from STAGE         start at this stage, reusing the outputs of the earlier ones in OUT (e.g. --from splice
#                        on a finished chain)
#   --splice-store STORE patch store to splice; --splice-suffix S (default: patches);
#   --splice-args ARGS   extra splice_patches.py arguments (e.g. --splice-* thresholds);
#   --splice-batch N     patches per batch (20000);  --splice-workers N  batch readers (8)
#
# The body is one brace group, read whole before it runs, so editing this file mid-run cannot derail a run.
{
set -u
usage() { sed -n '2,/^# The body/p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
die() { echo "run_chain: $*" >&2; exit 2; }
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TAG= PRESET= OVR= IN= STORE= CACHE= OUT_ROOT= NPROC=1 CPU_LIST= THREADS= PYTHON=${PY:-python3}
ANNEAL_STEPS=6000 PIN_DIRECT_STEPS=200 FLATTEN_ARGS= FLATTEN_ARGS_SET=0 VOXEL_UM= STOP=${STOP_AFTER:-} FROM=fit
SPLICE_STORE= SPLICE_SUFFIX=patches SPLICE_ARGS= SPLICE_BATCH=20000 SPLICE_WORKERS=8
while [ $# -gt 0 ]; do
  [ $# -ge 2 ] || case $1 in -h|--help) ;; *) die "$1 needs a value";; esac
  case $1 in
    --tag) TAG=$2;; --preset) PRESET=$2;; --overrides) OVR=$2;; --inputs) IN=$2;; --object-store) STORE=$2;;
    --cache) CACHE=$2;; --out-root) OUT_ROOT=$2;; --nproc) NPROC=$2;; --cpus) CPU_LIST=$2;; --threads) THREADS=$2;;
    --python) PYTHON=$2;; --anneal-steps) ANNEAL_STEPS=$2;; --pin-direct-steps) PIN_DIRECT_STEPS=$2;;
    --flatten-args) FLATTEN_ARGS=$2 FLATTEN_ARGS_SET=1;; --voxel-um) VOXEL_UM=$2;; --stop-after) STOP=$2;; --from) FROM=$2;;
    --splice-store) SPLICE_STORE=$2;; --splice-suffix) SPLICE_SUFFIX=$2;; --splice-args) SPLICE_ARGS=$2;;
    --splice-batch) SPLICE_BATCH=$2;; --splice-workers) SPLICE_WORKERS=$2;;
    -h|--help) usage;;
    *) die "unknown argument $1 (--help lists them)";;
  esac; shift 2
done
for pair in tag:TAG preset:PRESET inputs:IN object-store:STORE cache:CACHE out-root:OUT_ROOT; do
  v=${pair#*:}; [ -n "${!v}" ] || die "--${pair%%:*} is required"
done
STAGES="fit anneal pin export flatten chunk"
[ -n "$SPLICE_STORE" ] && STAGES="$STAGES splice splice_flatten splice_chunk"
case " $STAGES " in *" $FROM "*) ;; *) die "--from $FROM is not one of: $STAGES";; esac
[ -z "$STOP" ] || case " $STAGES " in *" $STOP "*) ;; *) die "--stop-after $STOP is not one of: $STAGES";; esac
[ -f "$PRESET" ] || PRESET=$CODE/configs/$PRESET.json
[ -f "$PRESET" ] || die "no preset $PRESET"
# A preset's flatten arguments: PRESET.flatten_args beside PRESET.json, unless --flatten-args is given.
if [ $FLATTEN_ARGS_SET = 0 ] && [ -f "${PRESET%.json}.flatten_args" ]; then FLATTEN_ARGS=$(tr '\n' ' ' < "${PRESET%.json}.flatten_args"); fi
[ -f "$IN" ] || die "no input manifest $IN"
[ -e "$STORE" ] || die "no object store $STORE"
[ -z "$OVR" ] || [ -f "$OVR" ] || die "no overrides file $OVR"
[ -z "$SPLICE_STORE" ] || [ -e "$SPLICE_STORE" ] || die "no patch store $SPLICE_STORE"
PRESET=$(realpath "$PRESET"); IN=$(realpath "$IN"); STORE=$(realpath "$STORE"); CACHE=$(realpath -m "$CACHE")
[ -z "$OVR" ] || OVR=$(realpath "$OVR")
[ -z "$SPLICE_STORE" ] || SPLICE_STORE=$(realpath "$SPLICE_STORE")
OUT=$(realpath -m "$OUT_ROOT/$TAG"); mkdir -p "$OUT/fits" "$OUT/runs" "$OUT/logs" || exit 1

export PYTHONPATH=$CODE; cd "$CODE" || exit 1
ulimit -n 1048576 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null
T=; [ -z "$CPU_LIST" ] || T="taskset -c $CPU_LIST"
if [ -z "$THREADS" ] && [ -n "$CPU_LIST" ]; then
  THREADS=$("$PYTHON" -c 'import sys
n = 0
for part in sys.argv[1].split(","):
    a, _, b = part.partition("-")
    n += int(b or a) - int(a) + 1
print(n)' "$CPU_LIST") || exit 1
fi
[ -z "$THREADS" ] || export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS NUMBA_NUM_THREADS=$THREADS

started=0
step() { n=$1; shift
  [ $started = 1 ] || [ "$n" = "$FROM" ] || return 0; started=1
  s=$(date +%s); "$@" > "$OUT/logs/$n.log" 2>&1; e=$?
  echo "$(date -Is) $n exit $e $(( $(date +%s)-s )) s" >> "$OUT/times.log"
  [ $e -eq 0 ] || { echo "$(date -Is) CHAIN FAILED at $n" >> "$OUT/times.log"; exit $e; }
  [ "$n" != "$STOP" ] || { echo "$(date -Is) STOP_AFTER=$n" >> "$OUT/times.log"; exit 0; }; }
last() { ls -d $1 2>/dev/null | tail -1; }

# The fit's configuration: the preset, then the overrides; recorded beside the outputs.
"$PYTHON" -c 'import json, sys
config = {}
for path in sys.argv[2:]:
    config.update(json.load(open(path)))
json.dump(config, open(sys.argv[1], "w"), indent=1)' "$OUT/fit_config.json" "$PRESET" ${OVR:+"$OVR"} || exit 1
echo "$(date -Is) start tag=$TAG from=$FROM nproc=$NPROC inputs=$IN store=$STORE gpu=${CUDA_VISIBLE_DEVICES:-} code=$CODE ($(git -C "$CODE" rev-parse --short HEAD 2>/dev/null)) preset=$PRESET overrides=${OVR:-none} anneal_steps=$ANNEAL_STEPS pin_direct_steps=$PIN_DIRECT_STEPS cpus=${CPU_LIST:-all} splice_store=${SPLICE_STORE:-none}" >> "$OUT/times.log"

FIT_SPIRAL_CONFIG_OVERRIDES=$("$PYTHON" -c 'import json, sys; print(json.dumps(json.load(open(sys.argv[1]))))' "$OUT/fit_config.json") \
FIT_SPIRAL_OUT_DIR=$OUT/fits FIT_SPIRAL_RUN_TAG=$TAG FIT_SPIRAL_METRICS_HISTORY=$OUT/fits/metrics_$TAG.jsonl \
OMP_NUM_THREADS=$(( ${THREADS:-$NPROC} / NPROC )) \
step fit $T "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" fit_spiral.py \
  --inputs "$IN" --object-store "$STORE" --cache "$CACHE"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}
R=$OUT/runs
FIT=$(last "$OUT/fits/*_slice-*_0-patch_$TAG")
step anneal $T "$PYTHON" refit_gap_table.py --checkpoint "$FIT/checkpoint_fitted.ckpt" --inputs "$IN" --cache "$CACHE" \
  --out-dir "$R/${TAG}_anneal" --run-tag "${TAG}_anneal" --no-export --log-every 100 \
  --train all --init warm --steps "$ANNEAL_STEPS" --lr-final-factor 0.03
step pin $T "$PYTHON" pin_gap_table.py --checkpoint "$R/${TAG}_anneal/checkpoint_fitted.ckpt" --inputs "$IN" --cache "$CACHE" \
  --out-dir "$R/${TAG}_anneal_pin" --run-tag "${TAG}_anneal_pin" --no-export \
  --pin-families H --v-offset 4.0 --gap-resolution 8 --fill-theta-voxels 8 --fill-z-voxels 48 --fill-mode holes \
  --refine-iterations 10 --write-mode direct --direct-steps "$PIN_DIRECT_STEPS" --direct-smoothing 0.1
step export $T "$PYTHON" refit_gap_table.py --checkpoint "$R/${TAG}_anneal_pin/checkpoint_fitted.ckpt" --inputs "$IN" --cache "$CACHE" \
  --out-dir "$R/x_${TAG}_anneal_pin" --run-tag "x_${TAG}_anneal_pin" --log-every 1 \
  --train flow --init warm --steps 1 --lr 1e-12 --lr-final-factor 1.0
[ -n "$VOXEL_UM" ] || VOXEL_UM=$("$PYTHON" -c 'import json, sys
print(json.load(open(sys.argv[1]))["scroll"].get("voxel_size_um") or "")' "$IN") || exit 1
CHUNK_ARGS=${VOXEL_UM:+--voxel-um $VOXEL_UM}
M=$R/x_${TAG}_anneal_pin/meshes/fitted_x_${TAG}_anneal_pin
step flatten $T "$PYTHON" flatten_fast.py "$M" --metric $FLATTEN_ARGS
step chunk $T "$PYTHON" chunk_flat.py "$(last "$M/concat/*_flat")" $CHUNK_ARGS

if [ -n "$SPLICE_STORE" ]; then
  SPLICE_TAG=x_${TAG}_anneal_pin_${SPLICE_SUFFIX}
  SM=$R/$SPLICE_TAG/meshes/fitted_$SPLICE_TAG
  step splice $T "$PYTHON" splice_patches.py --checkpoint "$R/${TAG}_anneal_pin/checkpoint_fitted.ckpt" --inputs "$IN" \
    --cache "$CACHE" --object-store "$SPLICE_STORE" --out-dir "$R/$SPLICE_TAG" --run-tag "$SPLICE_TAG" \
    --batch-size "$SPLICE_BATCH" --workers "$SPLICE_WORKERS" $SPLICE_ARGS
  step splice_flatten $T "$PYTHON" flatten_fast.py "$SM" --metric $FLATTEN_ARGS
  step splice_chunk $T "$PYTHON" chunk_flat.py "$(last "$SM/concat/*_flat")" $CHUNK_ARGS
fi
echo "$(date -Is) CHAIN DONE" >> "$OUT/times.log"
exit 0
}
