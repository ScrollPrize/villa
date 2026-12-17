# Fold planes (axial-surface meshes) from painted traces (2026-12-14)
`../tools/foldplanes ../../../v3/pass1/signs.vcobj ../crossings/crossings.bin ../slices/<name>.json ../slices/<name>.tif planes [R 500] [extent 1024]`
(`... planes slices`: only the three slice-plane OBJs). Model, data (crossing connectors + fibre directions, no signs),
start, surface solve and outputs: header of ../tools/foldplanes.cpp. Per slice:
<name>_planes.obj: one grid mesh per trace (rows along the trace, 33 columns 64 vx apart);
<name>_planes.tsv: per vertex position, axial-surface normal e_v, hinge axis e_t, Theta, L, w, score (information), data;
<name>_planes.jpg: CT at -512/-256/0/+256/+512 vx along the slice normal with the mesh cut by each plane;
<name>_slice_{m512,0,p512}.obj/.mtl/.jpg: the CT planes as textured quads.
fit1000_17500_9000_19000: 16 traces, 287 s (run.log).

## limbs/ (2026-12-15): the current fits, with the curve / limbs models
`../tools/foldplanes ../../../v3/pass1/signs.vcobj ../crossings/crossings.bin ../slices/<name>.json ../slices/<name>.tif limbs > limbs/run_<name>.log`
for fit1000_17500_9000_19000, r02_fit1000, r04_fit1000. Same surface solve as above, plus per vertex (header of
foldplanes.cpp, steps 4/5, own window RC = 250 voxels): the curve (a bend around a hinge line, independent limb angles
phi_a / phi_b, hinge distance hinge_c, smoothed along the plane in one Ceres solve per trace), the limbs model (two
rigid limb angles theta_a / theta_b) and the choice model (limbs only for near-parallel limbs, >= 150 deg, whose bend is
not established; majority over +-3 rows). Previews: `../../clusterab/brokenslice/brokenslice.py` -> limbs/<name>_model.*.
`export.py <export dir> <commit> <names...>`: the training export (both formats: foldplanes' table and the three-plane
model of ../../clusterab/brokenslice/foldmodel.py).
