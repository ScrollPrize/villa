# When to leave a gap open

In the recorded w058 patch, **at least 262 of 4,096 positions must stay below the chosen CT cutoff**, whichever single pin you move, under the fixed proposal, normals and depth range. The count is 13 + min(249, 278). The 13 can never attain the cutoff under this rule. Another 249 would require movement toward negative depth and 278 would require positive depth. Satisfying one group leaves the other one behind. The rule tells a tracer when another anchor or a fresh trace deserves attention. Low intensity alone cannot establish an error in a mesh.

[Open the real example](../../examples/Explore-w058.html) · [Read the proof](../../METHOD.md) · [See all 65 cases](counts.json)

## Measured support

We took 19 of 24 development cases on PHerc. 1447 and 46 of the 127 primary cases from this scroll with the required cached CT coverage at the time of this study. Other cases remain in the geometry tables. The support analysis is exploratory. Its specific threshold is based on the local intensity distribution and has no interpretation as an ink or air threshold.

| CT subset | Patches | Below cutoff before a pin | Sum of best counts at the chosen pins | Cannot reach it at any pin | Lower bound including sign conflicts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 19 | 15,237 | 12,843 | 58 | 159 |
| Primary subset | 46 | 39,201 | 32,111 | 55 | 522 |
| Total | 65 | 54,438 | 44,954 | 113 | 681 |

The fourth column minimizes the low-intensity count over all 97 sampled displacements separately at each selected point. It is a diagnostic, never a recommended depth. It ignores the local geometry veto so it can be optimistic. Each per-patch bound also includes alternative pin locations and every intermediate depth. Four patches had individually unreachable knots. Nine had positive bounds when sign conflicts were included. Zero means the test did not prove a conflict.

## Inspect the output

[export/w058.tifxyz](export/w058.tifxyz) contains the measured 72 × 72 crop. [export/reopened.tifxyz](export/reopened.tifxyz) contains a **deliberate export test**. The action reopens only the 13 individually blocked positions in a new copy. All 5,171 other XYZ triples retain their input bytes. That includes all 1,088 exterior points. This tests selective export, without asserting that removing those points corrects the chart. The 249 and 278 directional groups remain untouched. The two folders contain derived meshes and locally generated metadata. The [saved review record](export/session/review.json) identifies the exact data. For the live page recreate the session using the command below.

~~~sh
python verification/export.py
python verification/w058.py my-example --cache pinpoint-inputs --fetch --test-export
python verification/support.py --cache pinpoint-inputs --html regenerated.html
~~~

The first command is offline. The second can download 34 CT blocks, 12 M7 blocks and two headers to a checked cache. Use a new cache if unrelated chunks of the same volume are present. The third verifies the regenerated example byte for byte using the pinned inputs, 97 frames, three XY sections, and both normal profiles. PNG encoding differences between dependency versions can affect that last comparison.

To rerun all measured surfaces use the [full geometry cache](../../verification/REPLAY.md) and the 613 raw 128³ CT blocks in [ct.json](ct.json). The location is `pinpoint-inputs/ct/PHerc1447/0/`. The plotted example uses seven additional CT blocks for context. The script will only fetch public objects with the explicit flag.

~~~sh
python verification/support.py --cache pinpoint-inputs --all --fetch --html checked-example.html
~~~

The full support run checked 25,825,280 individual fixed-pin samples against the corresponding bound. The [proof](../../METHOD.md) covers untested intermediate positions. Data retain their [source terms](../../SOURCES.md).
