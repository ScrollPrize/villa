# Fold models drawn on the annotated slices

`brokenslice.py` (doc in its header): layered TIFF + JPG of a fold slice (`../../folds/slices/<name>`): CT; the A/B "high"
group's H fibres projected within +-512 voxels (red; empty away from A/B); optionally the other agent's spiral map
(`/home/hendrik/villa_super/features/fiber-surface-recon/local/winding_map/gen2-free-s128`, lines every 5th winding; `-` = off);
and from a foldplanes tsv (`../../folds/planes/limbs/<name>_planes.tsv`) per 4th painted-line vertex the fitted fold model
(page `fit`: curve yellow / limbs cyan) and the three-plane model drawn from its parameters (page `planes3`, magenta;
`<out>_planes3.jpg`, `<out>_planes3.tsv`). The geometry of both is in `foldmodel.py` (shared with
`../../folds/planes/export.py`). All TIFF pages RGB(A), the CT a true RGB JPEG (tifffile's default YCbCr shows odd colours in
GIMP), GIMP page tags; < 10 MiB.
Run (~30 s): `. ../../../../env.sh; $PY brokenslice.py <slice json> <slice jpg> <out prefix> 512 - 5 <planes tsv> 4 250`
(arc 250 = the curve window RC of foldplanes).
`fit1000_17500_9000_19000_broken.*`: the first version (spiral lines, turn-model curves through the vertices).
`fit1000_17500_9000_19000_limbs.*`: the current models.
