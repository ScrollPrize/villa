#!/usr/bin/env bash
# Random labelling slices: seeds 1-8 cut across the sheets (fit1000), 9-12 z slices. Log: batch.log
cd $(dirname $0)/..
CT=s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr
for s in $(seq 1 12); do
  m=$([ $s -le 8 ] && echo fit1000 || echo z); n=$(printf "r%02d_%s" $s $m)
  echo "== $n" ; tools/foldslices ../../v3/pass1/signs.vcobj $CT 3 slices $n $m random:$s 2>&1
done
