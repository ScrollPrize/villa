# Inspect competing papyrus layers in GrowPatch

A local CT trace can start on one winding and continue onto its neighbor at a contact. This optional companion produces two independent output folders and a map of large disagreements. One folder holds the ordinary GrowPatch Retrace 0.1.0 result. The other holds the same growth with a depth constraint from neighboring fragments. Neither folder replaces a previously accepted surface.

**Use as a research comparison.** An unchanged vertex can be wrong in both proposals. An excursion does not prove which trace is correct. A bound can follow the wrong winding, a sheet can fold back onto a ray, and either method can miss thin or damaged papyrus. Check every proposed change against the source volume. A nonzero review pixel is a question for the operator. There is no letter, reading or ink detector here.

## Install and compare

With Python 3.12, the core wheel, the companion wheel and the core dependencies available locally, install both wheels. From the repository's `retrace` directory run the following commands. Keep your scan and the new outputs outside the checkout.

```sh
python -m pip install --no-index --no-deps dist/growpatch_retrace-0.1.0-py3-none-any.whl order/dist/growpatch_retrace_order-0.1.0-py3-none-any.whl
growpatch-retrace-order --help
```

For a previously accepted cell use its upper-left row and column, counting from zero. In this example the local array's world origin is supplied in X, Y, Z order. Replace the input paths and numbers with the actual survey. Use the metadata volume identifier and its voxel pitch in micrometers.

```sh
growpatch-retrace-order grow "$SCAN" "$OUT" --origin 4560 2408 0 \
  --volume-id "$VOLUME_ID" --voxel-um 7.91 \
  --mesh "$ACCEPTED" --quad 24 24 --extent 128
growpatch-retrace-order verify "$OUT" --expected "$DIGEST"
growpatch-retrace-order replay "$OUT" "$SCAN" --origin 4560 2408 0 --expected "$DIGEST"
```

Save the `comparison_sha256` printed by the first command in an independent location and use it for `DIGEST`. Verification checks the stored proposals and rederives the disagreement map from their coordinates. Replay also checks the input identity, reruns the comparison from the recorded point and directions, and compares all positions, profile summaries and diagnostic channels. It does not reselect the original survey cell. An internal hash with no independent copy cannot establish provenance.

* Local sources may be unsigned 8-bit or 16-bit ZYX NumPy arrays, supported attached NRRDs or a supported Zarr v2 array level. Supply `--nrrd-axes zyx` or `xyz` for the actual NRRD header order. Use the core registration check if uncertain. A spatially wrong input can produce a perfectly repeatable result.
* A cropped cube may have each side from 32 to 512, with at most 320³ samples. For Zarr specify the half-open `--box Z0 Y0 X0 Z1 Y1 X1`. Give replay the same crop and origin as growth. The default extent 128 yields a 129 by 129 local chart on a two-voxel grid. Even extents 16 to 128 are accepted. Very small charts may lack enough overlap for a constraint.
* Instead of a cell, pass `--seed X Y Z --normal NX NY NZ`, with optional `--tangent` and `--guide` XYZ directions. The seed uses world coordinates.
* For a CT-only trial use `--auto`. Optional `--center Z Y X` estimates a point inside a 128³ box around a local index of the cropped volume. The solver then uses the entire supplied crop. Either side of a contact can be selected. Confirm the seed before trusting the rest.
* Both children contain ordinary tifxyz folders under `ct/surface` and `order/surface` with diagnostic channels alongside. An alternative that cannot be built is omitted with a recorded reason, and the entire available baseline requires review. If ordinary growth fails there is no paired output. Output paths must be new.

## Read the review map

The `review.tif` values are zero and one. One marks an ordinary vertex missing in the alternative or displaced along the chart normal by at least four native voxels. Its coordinates are in the ordinary grid. A zero also occurs where the ordinary surface is missing. The map alone cannot distinguish those sites. Look at X, Y and Z validity together. The command never applies or merges either proposal.

The comparison file records global component counts, shared ray counts and the number of original choices barred by the constraint. The sweep joins two CT fragments only if they have no ray in common. A separate fragment with enough consistent evidence near the seed becomes an upper or lower depth bound wherever that fragment extends. This assumes a local ordering of surfaces. The numerical thresholds were developed on P.Herc. Paris 4, at 7.91 µm. The `--voxel-um` option sets metadata and area units. It does not rescale those thresholds.

The algorithm retains the original operators and introduces no learned weights. It runs on a CPU, entirely offline. During development, the tools in this repository also use separately accessed EduceLab-Scrolls data, copyright EduceLab / The University of Kentucky. Follow the Vesuvius Challenge data agreement. The distributions contain software and synthetic tests only.
