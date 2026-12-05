# CLI structure

[`fit.py`](../fit.py) is the CLI entrypoint for 3D surface fitting. It assembles arguments from independent parts, loads data/model, runs optimizer stages, and exports results.

## Argument parts

Each part provides `add_args(parser)` + `from_args(args)`:

- **data**: [`cli_data.py`](../cli_data.py)
  - `--input` path to `.lasagna.json` volume manifest
  - `--device` (default `auto`: `cuda`, then `mps`, then `cpu`; `mps` runs on an Apple GPU with Metal samplers, `cpu` uses plain PyTorch)
  - `--seed cx cy cz` seed point in fullres voxels
  - `--model-w`, `--model-h` model extent in fullres voxels
  - `--winding-volume` optional winding volume zarr path; the `winding_vol` loss it feeds needs PyTorch 2.15 or newer on `mps` (2.11 has no MPS backward for its 3D grid sample), and a fit that weights it on an older PyTorch stops before optimization: use `cpu`, `cuda` or a newer PyTorch
  - `--cuda-gridsample` enable custom CUDA uint8 sampling kernel
  - `--erode-valid-mask` erode valid mask by N pixels

- **model**: [`cli_model.py`](../cli_model.py)
  - `--mesh-step` (default 100) height step in fullres voxels
  - `--winding-step` (default 25) radial step per winding
  - `--mesh-h`, `--mesh-w` mesh grid dimensions
  - `--depth` number of windings / model depth layers
  - `--subsample-mesh`, `--subsample-winding` HR subsampling factors (default 4)
  - `--model-input`, `--model-output` checkpoint paths
  - `--init-mode` (`arc` or `straight`)
  - `--pyramid-d` enable depth-dimension pyramid

- **opt**: [`cli_opt.py`](../cli_opt.py)
  - `--snapshot-interval` save model snapshots every N steps
  - `--corr-snap` correction point snap mode
  - `--normal-mask-zero` mask zero-normal vertices in direction loss

## fit.py-specific arguments

- `--out-dir` output directory for snapshots and debug
- `--model-init` (`seed`, `ext`, `model`, or `flatten`; default `seed`)
- `--flatten-solver` (`torch`, `inverse`, or `forward`; default `torch`) selects the flattening variant when `--model-init flatten`
- `--tifxyz-init` tifxyz directory used when `--model-init ext`
- `--progress` print machine-readable `PROGRESS` lines to stdout

## JSON config

All arguments can be set via JSON config files (merged left-to-right). The `args` key in the JSON maps to CLI flags:

```json
{
  "args": {
    "input": "path/to/vol.lasagna.json",
    "mesh-step": 100
  },
  "stage_1": { "steps": 200, "global_opt": { ... } },
  "stage_2": { "steps": 100, "global_opt": { ... } }
}
```

Top-level keys (other than `args`) are parsed as optimizer stages by `optimizer.load_stages_cfg()`.

Special config keys consumed by fit.py/fit_service.py before stage parsing:
- `external_surfaces`: list of `{"path": "...", "offset": 1.0}` for offset mode, or one `{"path": "..."}` tifxyz source for flatten mode
- `corr_points`: correction point collections from VC3D
- `voxel_size_um`: voxel size for area calculations

`args.model-init` selects the initial mesh source:
- `seed` creates a fresh model from `args.seed`, `args.model-w`, `args.model-h`, and `args.depth`.
- `ext` initializes from the selected tifxyz mesh sent by VC3D.
- `model` initializes from the selected segment's `model.pt`.
- `flatten` optimizes a 2D flattening over one external tifxyz source. The default [`configs/flatten.json`](../configs/flatten.json) keeps the existing inverse-map Adam path. [`configs/flatten_forward.json`](../configs/flatten_forward.json) sets `flatten_solver: "forward"` to optimize source-vertex UVs with the same pyramid/Adam stages, then invert that UV map at export. Use exactly one `external_surfaces` entry supplied by VC3D or the calling config.

For VC3D integration, VC3D is transport only: it sends the selected tifxyz/model data and UI state it has available. `fit_service.py` / `fit.py` decide whether those fields are consumed as `tifxyz-init`, `external_surfaces`, approval-inpaint input, model checkpoint input, or ignored as surplus transport data.

### Stored surfaces (VC3D)

VC3D works on surfaces in a VC object store, never on tifxyz directories. Start the service with `--store LOCATION`:
a store file, or the endpoint of the `vc_object_server` that hosts the store (`https://host:8750`, e.g. through an SSH
tunnel), so a service on another machine works on the store VC3D attached; `/health` reports its `store_uuid`. VC3D
starts its internal service on its attached store (file or endpoint) with `--shared-store`. A VC3D request names that store
(`store_uuid`) and the volume it works in (`volume_uuid`); its selected surface references are
`{"type": "surface", "reference": {"store": ..., "generation": ..., "object": ..., "version": ...}}` in `external_surfaces`, the atlas
`base.ref`, and `model` (the model checkpoint a fit published with that surface: its `model.pt` artifact, read as a
local copy in the service's object cache, `<object store dir>/artifacts/<sha256>/model.pt`).
The fit reads the surfaces directly (`fit.py --store --volume-uuid`).
Structured configurations retain the same reference dictionary through geometry and checkpoint reads.
CLI locators `vcobj:<uuid>[@[<store>/]<generation>/<version>]`, current `{"type":"surface","uuid":...}`
and previously saved flattened JSON selectors are decoded once by the shared native input API; there is no Lasagna tuple API.
The export creates new surfaces in the store
(`fit2tifxyz.py --store LOCATION --volume-uuid UUID [--tag TAG]`): the `d` and flow-gate channels are surface
channels, `model.pt`/`model_params.json`/mask debug files are published as the surface's artifacts (written to a
temporary directory, then stored with the surface's version in one checked request), and the
correction-point and atlas-control results are point collections attached to the surface (record meta `role`
`lasagna_corr_points_results` / `lasagna_atlas_control_points_results`, an `attachment` relationship that is
never a graph link). Provenance lists the stored surfaces the job read. The job reports the new surfaces'
UUIDs as `output_surfaces`. Command-line fits keep reading and writing tifxyz directories.
