#!/bin/bash
# One fragment end to end.  Usage: run_fragment.sh ID MSI [OUT] [from-match | from-r1]
#   MSI: folder of multispectral capture folders; OUT: register_ir.py's output folder (default
#   MSI/registration), which must hold poses/ and case_poses/ for ID.  Everything is written to OUT/ct.
#   hull fit -> CT render at the hull pose -> outline fit (pose r1, coarse) -> then, up to four times:
#   render at pose rN, patch fit on it (pose rN+1), until a fit moves the image by under half a pixel
#   -> OUT/ct/aligned/ID from the last render and pose.
# "from-match" reuses the hull fit and the render at the hull pose; "from-r1" also keeps pose r1.
# PY_CT: a Python with vc_reader, scipy, scikit-image, trimesh, opencv; PY_IR: the multispectral .venv.
set -e
cd "$(dirname "$0")"
PY_CT=${PY_CT:-python}
PY_IR=${PY_IR:-../.venv/bin/python}
id=$1
msi=$2
out=${3:-$msi/registration}
from=$4
ct=$out/ct
mkdir -p "$ct/logs"
{
  if [ "$from" != "from-match" ] && [ "$from" != "from-r1" ]; then
    $PY_CT dump_ct_level.py $id --level 3 --out "$out"
    $PY_CT hull_register.py $id --level 3 --out "$out"
    $PY_CT render_ct_view.py $id --level 1 --ss 1 --tag hull --out "$out"
  fi
  if [ "$from" != "from-r1" ]; then
    $PY_IR match_ct_ir.py $id --tag hull --out-tag r1 --method outline --msi "$msi" --out "$out"
  fi
  rm -f "$ct"/render/${id}_ct_view_r[2-9].npz "$ct"/ct_poses/${id}_ct_pose_r[3-9].json "$ct"/ct_poses/${id}_matches_r[3-9].npz
  for n in 1 2 3 4; do
    m=$((n + 1))
    $PY_CT render_ct_view.py $id --level 1 --ss 2 --tag r$n --camera "$ct/ct_poses/${id}_ct_pose_r$n.json" --out "$out"
    $PY_IR match_ct_ir.py $id --tag r$n --out-tag r$m --method patches --msi "$msi" --out "$out"
    if $PY_IR -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['quality']['image_shift_median_px'] < 0.5 else 1)" "$ct/ct_poses/${id}_ct_pose_r$m.json"; then
      break
    fi
  done
  $PY_IR export_alignment.py $id --msi "$msi" --out "$out"
  $PY_CT write_tifxyz.py $id --out "$out"
} > "$ct/logs/${id}_run.log" 2>&1
