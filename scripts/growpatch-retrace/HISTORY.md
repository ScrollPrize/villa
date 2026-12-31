# Research record

The entries below link to exact checkpoints in the private GrowPatch repository. The hash lists freeze only the files they enumerate. The final [inventory](SHA256SUMS) covers each delivered Retrace file except the inventory itself. File timestamps and the ordering of commits establish a project record. They do not make previously examined data independent or imply acceptance by an organizer.

| Checkpoint | Purpose |
|---|---|
| [c25f4572eb](https://github.com/sa6ag9/vesuvius-growpatch/commit/c25f4572eb869de9d0d07353a71a433ee315d216) | Freeze the local solver and comparison definition |
| [36f532fb87](https://github.com/sa6ag9/vesuvius-growpatch/commit/36f532fb87f87bad26893b5cc2946a34f642ba98) | Store local forecasts for scoring |
| [8dfd4a022a](https://github.com/sa6ag9/vesuvius-growpatch/commit/8dfd4a022a84f7889fbcb948bfd392dc30d852af) | Retain the per-case measurements and negatives |
| [626da8b774](https://github.com/sa6ag9/vesuvius-growpatch/commit/626da8b7740223d0bd09321a04b76f27b232f3b5) | Fix the boundary experiment |
| [b0307959eb](https://github.com/sa6ag9/vesuvius-growpatch/commit/b0307959eb769ab87aa9f23c1dc953881908f58b) | Record the crossing predictions |
| [0d87319e5b](https://github.com/sa6ag9/vesuvius-growpatch/commit/0d87319e5b3ca60438076ca268512be04ddfb5f7) | Keep the failed comparison |
| [089ddad13f](https://github.com/sa6ag9/vesuvius-growpatch/commit/089ddad13f47a828bc5c94de5dfe21bfcdcd85d5) | Select the remaining six hand-labeled volumes |
| [c7cd97d066](https://github.com/sa6ag9/vesuvius-growpatch/commit/c7cd97d0666ee4011dfa5d0b77692ce9905cf3a0) | Freeze the reviewed-center check and correct the foreground description |
| [a897875f7c](https://github.com/sa6ag9/vesuvius-growpatch/commit/a897875f7ce974fa17b05d42b9fdcba7fc816f24) | Record conflicting layouts and the CT axis correction |
| [e0f828a243](https://github.com/sa6ag9/vesuvius-growpatch/commit/e0f828a24333883884c6ead072043a71d6a13b47) | Ship core 0.1.0 and installed tests |
| [667e03d723](https://github.com/sa6ag9/vesuvius-growpatch/commit/667e03d723b13575fa8101fdbbf204a1bb8a578a) | Save the six-cube proposals and axis controls |
| [5a7ff1bb15](https://github.com/sa6ag9/vesuvius-growpatch/commit/5a7ff1bb156468815d9771e1519e2093f8c3bc2e) | Verify registered commands on all 80 volumes |
| [1fc48d108d](https://github.com/sa6ag9/vesuvius-growpatch/commit/1fc48d108dc71241cbfe71c857a8e2184a8e2037) | Record six-cube outcomes and define the initial wider study |
| [c50d810bbd](https://github.com/sa6ag9/vesuvius-growpatch/commit/c50d810bbdc799c246b22bb4247681b37448d89c) | Freeze the original wider study and synthetic trials |
| [b01df9d45d](https://github.com/sa6ag9/vesuvius-growpatch/commit/b01df9d45d17cdbb61ef3e6f7ffdfe4638e35562) | Record the first nine archive predictions |
| [c098a9d27a](https://github.com/sa6ag9/vesuvius-growpatch/commit/c098a9d27a352447c9303607e3c746239f4b379c) | Keep the lost geometry comparison and the peak control |
| [3f28785161](https://github.com/sa6ag9/vesuvius-growpatch/commit/3f287851612ef04ca9b7b41a42a786428dca778e) | Package the first sparse operator |
| [8c5dbfc4ac](https://github.com/sa6ag9/vesuvius-growpatch/commit/8c5dbfc4ac23cfa2b328f809bca19eff721d5c43) | Lock calibration, fixed half-step and two-scroll transfer roster |
| [4aa11b3959](https://github.com/sa6ag9/vesuvius-growpatch/commit/4aa11b3959ecaa51d3936514da1b0b9f7f472bd4) | Record the 45 geometry forecasts and CT inputs |
| [3295d574c7](https://github.com/sa6ag9/vesuvius-growpatch/commit/3295d574c78adb71682df688fbafa4bbe48a4b89) | Store the nine measured outcomes and 1,440 cells |
| [62dbd1bb37](https://github.com/sa6ag9/vesuvius-growpatch/commit/62dbd1bb376d82cbd9cc5d085252ebd74d1a76b6) | Finish the complete set of transfer figures |
| [884de2b530](https://github.com/sa6ag9/vesuvius-growpatch/commit/884de2b530a65e76eac5c911b0f9c7dac389fed1) | Build the 0.2.0 operator with roundoff protection |
| [d53b9f3f07](https://github.com/sa6ag9/vesuvius-growpatch/commit/d53b9f3f0796073274566b58dede4e9cbf626a2a) | Match all 45 installed outputs and recheck Paris 4 descriptively |

## Reading the evidence

* The core [comparison plan](study/PROTOCOL.md) covers 74 previously used locations. Preserve the [provenance correction](study/PROVENANCE.md) with it. The semantic foreground used by the published comparator comes from a 3D U-Net. The human IDs are separate scoring targets.
* The [boundary plan](study/BOUNDARY_PLAN.md) covers 78 adjacent cube pairs. Results include angles that prevent reliable initialization. Two-view coupling did not meet its comparison requirement.
* The [six-cube study](study/NORTH_PLAN.md), [retention plan](study/NORTH_ADDENDUM.md) and [coordinate correction](study/NORTH_AXES.md) preserve the shift from a conventional reader to measured alignment. The failing reader stopped before completion. Current reported results use the registered coordinates.
* The [sparse pilot](span/PLAN.md) contains a real failure against the geometry metric. Re-examining it led to a motion correction. The [new test](span/TRANSFER.md) uses the two other scrolls. [Later results on the first scroll](evidence/transfer/retrospective/geometry.csv) are descriptive.
* Runtime, matching surface identity and distance to archived estimates are different outcomes. For installation and commands, see [Reproduce](REPRODUCE.md). No fitted model is needed for any released operation.

## Artifact boundaries

The 0.1.0 core archive is preserved alongside the two versions of the optional Span package. The 0.2.0 extension adds calibrated and matched-control modes. It uses an additional guard for sub-nanovoxel floating-point roundoff at tile edges. Its 45 cross-scroll predictions reproduced the complete frozen geometry records. The installed test of a real CLI subset uses the intersecting Zarr chunks only. An early attempt to export a solid rectangular NumPy box required blocks outside the sparse survey and was abandoned. No missing CT was imputed.

Sources are retained by location and hash. The study can reconstruct the outputs without distributing CT or original meshes. The private archive inventory, earlier whole-file read guard and material for other programs remain separate. No permission to relicense third-party materials follows from this record.
