# Step through individual sites in both CT sections

Use this optional view when you have time to inspect up to 32 positions. The default [single window](USAGE.md) covers a contiguous square. The short list can jump to any eligible vertex in the annulus. The [test](README.md#reviewing-individual-sites) gives counts for both costs. No change is applied to either surface.

![Synthetic contact with priority 1 selected. The two cross-sections and the crosshair track the on-screen choice.](evidence/simulation-walk.jpg)

## From a verified review

From `scripts/growpatch-retrace`, use the review SHA-256 printed when [Witness](USAGE.md) wrote the review. For a real job, keep the saved hash alongside your original input records. The command is part of the checkout and uses the standard library. It leaves the installed 0.1.0 wheel unchanged.

```sh
python3 -B -m witness.walk "$RUN/inspection" "$RUN/list" --expected "$REVIEW_SHA"
```

The tool checks the input receipt and all three referenced files. It checks that the local template matches the supported viewer and each priority map is a permutation on the same support. It then extracts the first 32 sites of each of the six existing orders, or every eligible site when fewer are present. A new, empty output location is required.

* Open **walk.html** in a local browser. Choose a ranking and press **Go to first site**. Use **Next** or **Previous**. With a plot focused, **Page Down** and **Page Up** step through the list. The two CT sections and crosshair track the same ordinary vertex. Tapping a new location leaves the list if that site is outside it.
* **Center on window** returns to the selected 9 × 9 panel. The outlined panel stays fixed while traversing the list. The progress indicator shows priority rank. It carries no judgment about whether any site is correct.
* **sites.csv** lists the rule, one-based rank, zero-based row and column in the original 129 × 129 chart and disagreement flag. A zero flag can still hide an error. A positive flag alone cannot establish one.
* **walk.json** records the review digest, simulation indicator and digests of the two new files. Save the hash printed by the command if needed. These files carry private image data or coordinates. Keep all real-case files local.

## Try a simulation

After the [source install](USAGE.md), run from `scripts/growpatch-retrace`. The digest below is for this simulation on Linux. If your build produces different bytes, use the `review_sha256` printed by your demo.

```sh
RUN=$(mktemp -d)
python -B -m witness.demo "$RUN/demo"
python -B -m witness.walk "$RUN/demo/inspection" "$RUN/list" \
  --expected cd1d760750c93145d8fcc2ac26fcaf24f73c135ba9538516d779ebb468aeb631
```

The [browser check](evidence/walk-ui.txt) followed 192 sites per screen size, tested the warning text against the CSV, switched rankings, moved one step in both directions and exported a PNG. It used a simulation with the browser offline. The [CT check](verify_walk.py) independently verifies the six lists against the scoring selections on eight real starts, with hashes in [walk.csv](evidence/walk.csv). Neither check measures reader performance.
