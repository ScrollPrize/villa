# Fold labelling slices (2026-12-14)
`../tools/foldslices ../../v3/pass1/signs.vcobj <CT root> 3 slices <name> z|fit<sigma> x y z` (header of
../tools/foldslices.cpp). CT root: s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr
<name>.tif: grey layers ct (JPEG) | fold | nofold | undefined (LZW, black: paint white). <name>.json: plane geometry
(pixel -> voxel). <name>.jpg: the CT.
fit1000_17500_9000_19000: fit sigma 1000 vx at the A/B fold, 58 s (run.log).
