# Connect two sides of a missing block

Use this tool when a block of labels is missing but the scan is intact. Take the original CT inside the hole and instance labels from at least two face neighbors. The default command produces proposed connections, the exact supporting voxels in the hole and an ID map for each measured volume. Inputs stay unchanged.

A physical path through the estimated material is necessary for this mode. Damage and fusion can still produce a path on the wrong sheet. Inspect the result on the scan. Leave doubtful paths unresolved. Different patch names alone do not establish independent evidence.

## Try it

With Python 3.10 or later, compatible Python headers and a C++17 compiler, install this directory into an isolated environment. The release was exercised on Linux x86-64. A small simulated example is included. No scan download, GPU or model service is needed for it.

```sh
python -m pip install .
python examples/three_blocks.py synthetic
python -m scrollphase.reconnect propose synthetic/study.json synthetic/result
python -m scrollphase.reconnect check synthetic/study.json synthetic/result
```

Use a new folder for each result. A check repeats the estimation, matching, collision checks and export, compares against the saved record, and checks the serialized files. Retain the original software and compression versions for exact file-level comparisons. Different compression environments can encode the same array differently.

## Supply a scan

Place this example `study.json` beside the three named files. Replace the scan name, voxel pitch and paths with your own. Label IDs are local to each file by default. Zero is background. A matching number in different cubes has no special meaning in `individual` mode.

```json
{
  "format": "scrollphase/gap/1",
  "volume_id": "example",
  "voxel_um": 7.91,
  "method": "connected26",
  "initial": "individual",
  "gap": "gap.nrrd",
  "tiles": [
    {"name": "left", "labels": "low.nrrd"},
    {"name": "right", "labels": "high.nrrd"}
  ]
}
```

* Use unsigned 8- or 16-bit scalar, attached, raw or gzip NRRDs. Each must have a global, nonnegative integer `space origin` in XYZ voxel indices. Unit directions, X fastest in the file. The Python array layout is ZYX. All volumes must be registered on the same axis-aligned grid. No interpolation is performed. The identifier and isotropic pitch are user declarations. Check them against the source metadata.
* The gap is a CT volume, not a label file. The measured files contain positive integer instance IDs. Each measured tile must have at least one label. All blocks have the same dimensions. Each origin difference must be an integer multiple of the block extent along that axis. An example on a 256-cubed grid has X origins 3280, 3536 and 3792 with common Y and Z. At least two distinct faces must touch the gap.
* The release study used 256³ volumes at 7.91 µm with a nominal spacing of 17 voxels between sheets. The default pitch, contrast heuristics and thresholds have not been validated for arbitrary scanners or scales. The loader accepts dimensions of at least eight, up to a total of 512³ voxels per volume. Large cases can exhaust RAM before those limits. At most 4096 input tiles and 65535 nonzero local IDs in total are accepted.
* All referenced files must be inside the study directory. Duplicate keys, extra properties, overlapping tiles and missing or contradictory origins fail validation. Do not use local paths to link another person's files.

## Preserve a larger field

Choose one starting rule for the measured volumes. Repeated surface IDs on different tiles in the same initial group stay together.

| `initial` | Interpretation |
|---|---|
| `individual` | Treat each measured label as a separate object. Useful for two opposite neighbors. |
| `shared` | Treat equal positive values on different tiles as one pre-existing ID. Use only for registered, globally labeled input. |
| `given` | Add a `groups` object to every tile, for example `{"2": 31, "7": 18}`. It must cover all local IDs exactly, with positive integer group numbers. |
| `qualified` | Rebuild the starting groups from maximum one-to-one contact area among qualified links on the surviving interfaces. |
| `gated` | Add `"ct": "left-ct.nrrd"` and corresponding input CT to each tile. Recompute surviving interface links under an auxiliary half-step CT reconstruction. Each shared dimension must be even. This is more expensive. |

If the supplied or reconstructed grouping already repeats two local IDs in a tile, the program reports the conflict and withholds remapped tile files. It still provides the proposed path volume, evidence and mappings for inspection. Resolve such input conflicts before downstream editing. The gap step never increases their count. The all-tile guard prevents the same ID from absorbing two distinct components in the hole.

## Interpret the evidence

| Output | Interpretation |
|---|---|
| `continuations.nrrd` | Global proposal IDs on supported components touching at least two measured sides. Zero means unassigned. It can leave most of the volume empty. |
| `local-ranks.nrrd` | Entire CT-derived local segmentation, including disconnected islands and ranks that never reach a measured face. Its IDs are local. |
| `tile-0000.nrrd`, etc. | Copies of surviving labels in the output ID space, in XYZ origin order. The mapping preserves their foreground. Present only for a conflict-free starting partition. |
| `run.json` | Ordered assignments, global coordinates, checksums and a witness list with contacts, component size, local rank and output ID. |
| `evidence.json` | Measured tiles and IDs, starting groups, graph decisions, proposed and rejected links and component support. Component-mode witness coordinates within the gap are local XYZ. Add `run.json` origin for the scan location. |

A merge means two former groups have been joined. A supported path can also connect already linked sides. In that case the number of paths exceeds the number of merges. The reference masks are never inputs to this command.

## What runs inside the command

1. Independently estimate a signed sheet order from the gap CT with the default uncalibrated integer segmentation. The local rank solution and its flow are bound to the run by content hashes.
2. Count aligned contact pixels at each face. For overlap `m` and the two label supports `a,b` on those faces, require at least 24 overlaps and `2m/(a+b) ≥ 0.15`. Restricting support to contact with any foreground gives counts `r,c` and a second requirement `2m/(r+c) ≥ 1/3`. Maximize total admitted overlap one-to-one on each face, allowing unmatched labels.
3. In `connected26`, a strict majority of one face match and at least 24 contact voxels must belong to a single connected component of the matched rank. The two legs must land on the same component for that path. Face, edge and corner steps count. Use `connected6` for face steps only. The research comparator `rank` can bridge separate islands, so it does not certify continuity.
4. Consider supported edges from strongest to weakest. Reject a union if it would introduce another instance from a previously occupied tile. This last graph step is greedy. A local optimum or a connected mask does not prove a historically correct sheet identity.

## Make a labeled neighbor

`scrollphase-volume` accepts an attached NRRD, a ZYX .npy array or a local level of a Zarr v2 array supported by the loader. For arrays without global coordinates set `--origin X Y Z` in scan indices. For Zarr specify `--box Z0 Y0 X0 Z1 Y1 X1` with an exclusive upper limit. Use `--axes zyx` when reading the archival Paris 4 instance dataset with Z as the fastest file axis. Omit that switch on the normalized example files and on output NRRDs.

```sh
scrollphase-volume trace scan.nrrd left-trace --voxel-um 7.91 --volume-id my-scan
scrollphase-volume check left-trace --input scan.nrrd
```

Use `left-trace/labels.nrrd` as the label input. Keep `ties.nrrd` and the full trace for checking alternative assignments. The trace command can export local tifxyz patches and normal profiles. Its separate `alternative` mode tests the cost of a changed relative rank. The gap command exports voxels and label correspondences. A downstream mesh must be extracted and checked on the CT before reading.

For the historical PHerc. Paris 4 dataset at 7.91 µm, `--material paris4 --refine-paris4` enables an optional calibrated neighbor reconstruction. The coefficient file `paris4-links.json` was fit on 16 development cubes from that archive. Keep step 4 and pitch 17. The additional standardized CT in the gap uses no such calibration. Use the default mode for other scans and evaluate the transfer yourself.

## Review a calibrated trace

```sh
python -m scrollphase.inspector left-trace scan.nrrd review.html
python -m scrollphase.correct apply left-trace scan.nrrd corrections.json revised
python -m scrollphase.correct check left-trace scan.nrrd revised
```

The regional inspector requires a calibrated trace. Open the HTML locally, compare the CT and changed regions, keep only supported equations, then save the corrections file. The guided alternative (`python -m scrollphase.guided --help`) verifies a decision history before exporting rules. Existing adjacent blocks with no gap can be handled with `python -m scrollphase.stitch --help`.

## Reproducibility

The tests cover exact and inconsistent user constraints, surface extraction, contact assignments, disconnected rank islands, micro-cases with exhaustive optima, collision checks, omitted inputs, changed evidence, replay and output preservation. Run `python -m unittest discover -s tests -v`. The example in this source tree is simulated. The separate private study bundle contains experimental CT cases, reference comparisons, failure examples, citations and full benchmark tables. No private letter-search data are required by the software.
