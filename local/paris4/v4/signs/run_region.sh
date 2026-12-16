#!/usr/bin/env bash
# run_region.sh <name>...: per variant r_<name>.json the region sign stage (input: renormal/<name>.vcobj when it
# exists, a normals-only pass over pass 1, else v3 pass 1 classes.vcobj), the winding stage on its signs and the
# crossing eval of that winding solve (the same region); logs r_<name>_{sign,winding,crossings}.log.
cd "$(dirname "$0")"; . ../../../env.sh
for n in "$@"; do
  input=../../v3/pass1/classes.vcobj; [ -e renormal/$n.vcobj ] && input=renormal/$n.vcobj
  $PY -m vesuvius.wgraph sign r_$n.json -i $input -o r_${n}_sign.vcobj > r_${n}_sign.log 2>&1 || { echo "$n sign failed"; continue; }
  $PY -m vesuvius.wgraph winding r_$n.json -i r_${n}_sign.vcobj -o r_${n}_winding.vcobj > r_${n}_winding.log 2>&1 || { echo "$n winding failed"; continue; }
  $PY -m vesuvius.wgraph crossings r_${n}_crossings_config.json > r_${n}_crossings.log 2>&1 || { echo "$n crossings failed"; continue; }
  echo "$n done"
done
