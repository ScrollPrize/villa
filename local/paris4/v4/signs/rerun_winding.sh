#!/usr/bin/env bash
# rerun_winding.sh <name>...: the winding stage and crossing eval of r_<name> on its existing sign run.
cd "$(dirname "$0")"; . ../../../env.sh
for n in "$@"; do
  rm -rf r_${n}_winding.vcobj r_${n}_winding.vcobj.work
  $PY -m vesuvius.wgraph winding r_$n.json -i r_${n}_sign.vcobj -o r_${n}_winding.vcobj > r_${n}_winding.log 2>&1 || { echo "$n winding failed"; continue; }
  $PY -m vesuvius.wgraph crossings r_${n}_crossings_config.json > r_${n}_crossings.log 2>&1 || { echo "$n crossings failed"; continue; }
  echo "$n done"
done
