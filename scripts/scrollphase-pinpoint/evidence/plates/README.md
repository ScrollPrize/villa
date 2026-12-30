# What a one-point correction changes

Each plate fixes one axial CT slice through the proposed point, then shows the texture sampled from that same scan on each candidate mesh. Amber marks the individual comparison trace. Turquoise marks the simulated pin. The lower row uses four pixels per knot and trilinear CT at bilinearly interpolated XYZ. Images use a shared linear scale clipped to 0–255 after subtracting 30 and multiplying by 1.42. Dark blue-gray is omitted geometry or missing context. All counts refer to 4,096 knots. They measure normal displacement in voxels.

The cases were chosen **after scoring** for inspection. Rank all 127 primary boxes by the change in the number of knots within three voxels, simulated pin minus Repair. Break ties by case ID. The two extremes both have CT coverage. The middle example is the lower median among the 46 with complete support for the CT study. All three come from neighboring stretches of w058. No independence is implied.

| Plate | Within 3 versus Repair | Beyond 10 versus Repair |
| --- | ---: | ---: |
| [Largest gain](gain.png) · w058-160-880 | +687 | +29 |
| [Lower middle](middle.png) · w058-160-640 | +71 | 0 |
| [Largest loss](loss.png) · w058-160-720 | −540 | −105 |

The first panel gains three-voxel accuracy while introducing more severe errors. The largest loss shows the reverse. A good local intervention can move a neighboring fold the wrong way. The [table of individual regions](../summary/regions.csv) keeps both measurements visible.

With the [geometry and CT cache](../support/README.md), run `python verification/plates.py new-plates --cache pinpoint-inputs` from the project root. The optional `--fetch` flag downloads missing public data. The middle-only mode uses `--middle-only`. Rendering checks the XYZ hash of every plotted prediction against the scored record. DejaVu Sans is used when available. Font differences change image bytes. See [data attribution](../../SOURCES.md).
