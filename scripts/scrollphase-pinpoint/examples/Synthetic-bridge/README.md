# Offline synthetic bridge

The synthetic chart deliberately follows a smooth bridge into a simulated gap. All files here are generated from the fixed seed in [demo.py](../../src/scrollphase_pinpoint/demo.py).

- [Open the working review](session/review.html). Compare the three contours and inspect the column profile.
- `ct.npy` and `m7.npy` are two matching synthetic uint8 arrays. `synthetic-bridge.tifxyz` is the flawed input, and `target.tifxyz` is the analytic target used only for evaluation.
- [flags.json](flags.json) records the low-support warning on the original. It flagged 45 of 480 positions. The flawed input had 61 positions more than ten Euclidean voxels from the synthetic target.
- [choice.json](choice.json) is a real download from the interactive session, set to −3 native voxels. [checked.tifxyz/pinpoint.json](checked.tifxyz/pinpoint.json) records the verified output. It moved 480 positions and left 660 outside positions unchanged. In this constructed example all 480 ended within 1.5 voxels of the target.

Run these commands **from this directory** with the package installed. Select a new destination for each export.

~~~sh
python -m scrollphase_pinpoint verify synthetic-bridge.tifxyz m7.npy ct.npy session
python -m scrollphase_pinpoint apply synthetic-bridge.tifxyz m7.npy ct.npy session choice.json my-result.tifxyz
~~~

The verification is strict. Another platform may encode PNG bytes differently or produce slightly different floating-point values. If the exact replay fails, create a new local session with `python -m scrollphase_pinpoint demo my-work` and use a decision downloaded from that session. The [operator guide](../../README.md) includes the commands.
