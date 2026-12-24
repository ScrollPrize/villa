# `las_manager`

`las_manager` is the shared orchestration CLI for Fiber 3D and Lasagna
inference and whole-volume Fiberlet preprocessing. It provides global
configuration, open-data and snapshot discovery, prefetch, durable tmux jobs,
portable provenance, and atomic Atlas staging/ingestion.

New inference outputs default to [compact schema v3](volume_schema_v3.md):
one Zarr store with an embedded manifest and full-channel CZYX chunks grouped
by resolution. Existing sidecar outputs remain resumable. Atlas staging,
Fiberlet inputs (local runs and published normals) and VC3D's open-data catalog
accept both layouts.

## Configuration

Initialize `${XDG_CONFIG_HOME:-~/.config}/las_manager/config.toml`:

```bash
las_manager config init
las_manager config show
```

`LAS_MANAGER_CONFIG` overrides the location for automation. Relative paths are
resolved relative to the config file. The initial file deliberately leaves
`snapshot_dirs`, `cache_dir`, `output_dir`, `venv`, `atlas_dir`, and
`upload_staging_s3` empty. Commands validate only the values they need. AWS
credentials and profiles are external and must not be written to this file.
`model_dir` defaults to persistent manager-owned storage at
`~/.local/share/las_manager/models`.

Configure `snapshot_dirs` with any combination of a run collection, one
TensorBoard run directory, or a `snapshots/` directory:

```toml
snapshot_dirs = ["/ephemeral/me/fiber/runs"]
model_dir = "~/.local/share/las_manager/models"
cache_dir = "/ephemeral/me/las_manager_cache"
output_dir = "/ephemeral/me/fiber_inferences"
venv = "/home/me/.venv_las"
params = ["--tile-size", "512", "--border", "32", "--overlap", "96", "--devices", "all"]
lasagna_params = ["--devices", "all"]
fiberlet_binary = "/path/to/vc_fiberlets" # empty resolves it from PATH
fiberlet_threads = 32
fiberlet_params = []
```

`params` contains Fiber inference defaults. `lasagna_params` is separate so
regular Lasagna inference retains its checkpoint tile size and native defaults
for border, overlap, and output scaledowns; it only selects all GPUs by default.
Arguments supplied after `inference run ... --` follow the applicable backend
defaults and override repeated options. An explicit `--device` or `--devices`
also removes the configured mutually exclusive device selector.

`fiberlet_threads` is the native whole-volume worker budget and is always
passed as `--threads`. Set it to the available CPU budget.
`fiberlet_params` contains additional native arguments.
A per-run `fiberlet run ... --threads N` or repeated option after `--` occurs
last and therefore overrides the configured value.

## Catalog and volume selectors

```bash
las_manager fetch
las_manager volume ls
las_manager volume ls --sample PHerc0332 --format uint8
```

Human output is an aligned table grouped by scroll. The scroll is printed once
and `├─`/`└─` branches identify its volumes. `PREFETCHED` lists numeric OME
groups that already contain local chunk data in the manager cache:

```text
SCROLL     VOLUME                                             SHAPE               VOXEL    FORMAT  PREFETCHED  ORIGINS
---------  -------------------------------------------------  ------------------  -------  ------  ----------  -------
PHerc0125  20250821151825-9.362um-1.2m-113keV-masked.zarr      20840x 8387x 8387  9.362um  uint8   1,2         s3
```

Metadata-only groups are not reported as prefetched. Use `volume ls --json`
for scripts and other machine consumers; its schema is independent of the
human table.
The catalog's depth/height/width shape is space-padded to widths 6/5/5 so each
component aligns vertically. The separate volume ID is omitted from the human
table because it is already the prefix of the long volume name.

The raw catalog and validation sidecar live under `<cache_dir>/catalog`.
`fetch` always revalidates. Volume commands refresh a missing or hour-old cache
using ETag/Last-Modified when available; a malformed refresh never replaces a
valid cache, and a failed refresh falls back with a warning. Each indexed
record retains its sample/volume IDs, full catalog entry, license, every OME
origin/access root, selected public S3 origin, catalog hash, validators, and
fetch timestamp for later provenance and Atlas ingestion.

Stable volume selectors are `sample_id/long_id`, a globally unique `long_id`,
or a globally unique volume ID. Exact matching wins; otherwise a unique prefix
is accepted and ambiguous matches are printed as an error.

## Snapshot index

```bash
las_manager snapshot ls
las_manager sn l --backend fiber3d
```

Before inference, import a training checkpoint into manager-owned storage and
bind its exact bytes to the stable external model identifier used by Atlas
(normally its Hugging Face repository):

```bash
las_manager snapshot import \
  /path/to/RUN/snapshots/best.pt \
  --model-identifier scrollprize/lasagna-fiber
```

The run name is inferred from `RUN/snapshots/CHECKPOINT`; use `--run RUN` for a
checkpoint elsewhere. The checkpoint is copied unchanged to
`<model_dir>/RUN/snapshots/CHECKPOINT`. An adjacent `.identity.json` sidecar
binds `model_identifier` to the checkpoint SHA-256. Re-importing identical
bytes with the same identifier is idempotent; different bytes at the same
destination or a conflicting identifier are rejected. Keeping identity outside
the checkpoint is deliberate: adding metadata to a PyTorch file would change
the hash of the model uploaded to its external repository.

The first listing inspects checkpoints with `torch.load(..., mmap=True,
weights_only=True)` and computes their SHA-256. Extracted metadata is cached by
canonical path, byte size, and nanosecond mtime. Subsequent unchanged listings
do not reopen or rehash the checkpoint. Output includes a display-only ordinal,
stable `backend/run/checkpoint` selector, training step/test metric, patch
shape, precision policy, optional Atlas model ID, and hash prefix. Missing
legacy metadata is displayed as `-`; unsafe pickle fallback is never used.

Snapshot records are backend-neutral and preserve candidate Atlas
model fields (task, architecture, patch/output schema, training/checkpoint
identity, precision, code revision, and optional Atlas model ID). Fiber and
Lasagna checkpoints are detected from checkpoint structure rather than their
filenames and have distinct `fiber3d/...` and `lasagna/...` selectors. Use
`--backend` only to disambiguate a legacy shorthand that matches both.
Inference requires a non-empty trusted `model_identifier` and fails before
creating a run otherwise. Identity may come from the manager import sidecar,
matching embedded checkpoint metadata, or an exact-SHA Atlas registration;
conflicting sources are rejected.
Publication also checks any carried `model_identifier` against that trusted
snapshot identity. For historical runs whose identifier was added only to
provenance, import the exact checkpoint with `snapshot import` first; editing
the run JSON alone does not register its external identity.

## Prefetch and inference

Inference reads its input level straight from Open Data through `vc_reader`,
with `<cache_dir>/volumes` as the vc_reader disk cache; chunks are kept
decoded there at `<cache_dir>/volumes/s3/<bucket>/<key>/<level>/` and reused
by later runs. Fill the cache with one level ahead of time:

```bash
las_manager volume prefetch PHerc0332/20260411134726-2.400um-0.2m-78keV-masked.zarr 1 --connections 512
```

Launch either backend with a stable snapshot and volume selector:

```bash
las_manager inference run fiber3d/my-run/best.pt PHerc0332/20260411134726-2.400um-0.2m-78keV-masked.zarr 1 --input-connections 512 -- --devices all
las_manager inference run lasagna/cos-run/model_best.pt PHerc0332/20260411134726-2.400um-0.2m-78keV-masked.zarr 1 --input-connections 512 -- --devices all
las_manager inference ls
las_manager run ls
las_manager tmux attach fiber-PHerc0332
```

The command reserves a concise run directory, launches tmux, prints the path,
and returns immediately. Inside tmux, the prefetch phase fills the cache before
the GPU child starts, so fetching cannot collide with inference workers. Follow
it with `las_manager run ls`, `las_manager tmux attach <run>`, or inspect
`<run>/run.log`. `--no-prefetch` skips this up-front phase and leaves the
backend's read-ahead to fetch what each tile needs. `--input-connections`
applies to either mode. The backend receives `--input <s3 level url>
--input-disk-cache-dir <cache_dir>/volumes` plus `--input-connections` and
`--read-ahead-tiles`; arguments after `--` are passed unchanged to the selected
backend and override them.

For a full volume that cannot remain entirely in the cache, bound the cache
instead of prefetching:

```bash
las_manager inference run fiber3d/my-run/best.pt \
  PHercParis4/20260411134726-2.400um-0.2m-78keV-masked.zarr 0 \
  --input-disk-cache-gib 10240 --input-connections 512
```

This skips the prefetch phase and launches inference immediately; past the
bound the least recently used cached chunks are removed. The input settings
and final reader counters are copied from portable inference provenance
(`inference.input`) into manager run metadata (`input`).
This includes output-format overrides such as `--ome-compressor blosc-zstd`; newly
created packed uint8 outputs otherwise use lossless Delta3D, and others Blosc/Zstd.
Resumed arrays retain their persisted compressor; compact resumes reject incompatible codec
or layout requests. `inference.json` inventories the
actual compressor of every generated level.
The configured venv is used via its absolute `bin/python`; no interactive
activation or `PYTHONPATH` is needed after the documented monorepo install.

Current Fiber snapshots embed the authoritative training/inference config and
the manager does not extract a second runtime config. For a legacy checkpoint,
use `--legacy-config /path/to/config.json`. Direct Fiber invocation follows the
same convention: omit the positional config for a current checkpoint; provide
it only for a legacy checkpoint.

Lasagna runs invoke `preprocess_cos_omezarr predict3d` with the selected
checkpoint. Its direct CLI writes the same portable `inference.json` envelope
as Fiber, with `artifact_kind = "lasagna"`. The product section preserves the
manifest's source-to-base mapping, gradient encoding scale/factor, crops,
channel groups, Zarr paths, and output scaledowns.

Each launch atomically reserves a human label such as
`PHerc0332-20251211183505-las-sd1-362b6b59`. This is not the Atlas canonical
identity: complete volume, model, backend, source group, command, timestamp,
revision, and UUID identity remain in structured metadata. The layout is:

```text
<output_dir>/<run-name>/
  metadata.json
  command.json
  provenance_context.json
  run.log
  artifacts/
    <run-name>.zarr/
      .zattrs                 # embedded Lasagna manifest
      sd<N>/<L>/              # resolution-grouped multichannel arrays
    inference.json
```

Explicit legacy output instead contains `<run-name>.lasagna.json` and its
separate per-channel OME-Zarr stores.

`metadata.json` carries the immutable UUID, complete source and checkpoint
identity, separate prefetch/inference/upload/Atlas lifecycle states, and private
host details. `command.json` records the original and exact resolved argv plus
the versioned prefetch request. The tmux wrapper tees inference output byte for
byte to both `run.log` and its pane (including carriage-return progress), while
prefetch output is logged before the child starts. It preserves the child exit code,
and atomically records `created`, `running`, `completed`, `failed`, or
`interrupted`. `inference ls` reconciles stale active records without deleting
artifacts. A zero child exit is accepted as completed only when
`artifacts/inference.json` is valid and itself reports `completed`; otherwise
the record is failed with `completion_error`. Only `artifacts/` is intended to become the portable upload bundle;
host paths, logs, and tmux data remain outside it.

Fiber inference itself writes `artifacts/inference.json`, including the source
OME group and observed scale relationship, effective output levels and crop,
tile settings, checkpoint/config hashes and metadata, runtime/repository
identity, and a structural inventory of every generated OME-Zarr level. The
inventory hashes only bounded metadata/root files; it never walks millions of
chunks. Paths in this document are bundle-relative. The embedded manifest
links it as `provenance: ../inference.json` (legacy sidecars use
`provenance: inference.json`), and manifest load/save keeps
that link plus unknown forward-compatible fields.

Outside tmux, `tmux attach` attaches normally. Inside tmux, it links the run
window immediately after the current window and selects it, avoiding nested
tmux sessions. New runs store a stable tmux `window_id` tagged with their run
UUID, so linking and window renumbering do not invalidate attachment. An
inference child can outlive a lost tmux wrapper; such a run remains visible in
the durable inference list and log but correctly reports that no terminal can
be reattached. Window tabs use the short `inf-<scroll>-<uuid4>` form rather
than the full run name.

## Whole-volume Fiberlet jobs

Fiberlets consume a completed local manager Fiber 3D prediction with
`presence`, `nx`, and `ny` plus a regular Lasagna prediction providing
`grad_mag`, `nx`, and `ny` surface normals. By default the manager refreshes or
reuses the public catalogue under its normal one-hour policy and selects the
unique published normal representation for the Fiber run's sample and volume:

```bash
las_manager fiberlet run <fiber-inference-run>
las_manager fiberlet run <fiber-inference-run> --threads 128
las_manager fiberlet ls
las_manager tmux attach <fiberlet-run>
las_manager fiberlet resume <fiberlet-run>
```

If more than one published normal representation matches, select one explicitly
with `atlas:<model-id>@L<source-level>`. A completed local regular Lasagna run
remains a valid explicit override:

```bash
las_manager fiberlet run <fiber-run> atlas:20260419180421@L2
las_manager fiberlet run <fiber-run> <local-normal-inference-run>
```

The Fiber and normal source levels need not be equal: each retains its own
Atlas level and persisted prediction spacing. Compatibility instead requires
the same sample and source volume, uncropped whole-volume coverage, numeric
source-to-base mappings, and base shapes within one voxel per axis (the public
catalogue and manifests use differing extent conventions). Fiber direction
`nx`/`ny` are never accepted as surface normals. A missing published normal is
reported before a run directory is created.

For each Zarr level listed in a local input's `inference.json`, the manager
checks that the `.zarray` file exists inside the bundle and matches its SHA-256
when recorded. This check reads no chunks and does not require older inventories
to list levels or hashes.

For a published normal, the manager uses VC3D's existing open-data cache layout:
`<cache_dir>/open_data/lasagna/<sample>/<volume>/<identity>/`. The identity is
VC3D's deterministic identity of the canonical remote artifact URL, model,
Lasagna version, source-to-base mapping, and parent shape; it is not a manifest
content hash. The manager downloads only the small root manifest and writes the
standard `lasagna-remote.json` descriptor there. The native reader then fetches
only required normal Zarr chunks into that same persistent lazy cache and reuses
them across manager jobs and VC3D; it does not bulk-prefetch the prediction.
Shell completion reads only the cached catalogue and never performs network I/O.
Resolution is strict: a missing `public-read` origin, malformed or mismatched
cache marker, changed manifest hash on resume, incompatible catalogue/manifest
coordinates, or unavailable/invalid Zarr descriptor aborts before launch. The
manager does not fall back to another prediction or cache layout.
Portable dependency identity records the Atlas model/level and exact remote
artifact and manifest URLs. Manifest SHA-256 is retained only to detect changed
or corrupt content during resume; it is neither a source locator nor a cache key.

The native command runs through the same tmux runner, log tee, signal handling,
PID reconciliation, and durable status machinery as inference. Its layout is:

```text
<output_dir>/<sample>-<volume>-fiberlets-<uuid8>/
  metadata.json                 # private manager/job record
  command.json                  # exact host-local invocation
  source_context.json           # stable source identities and hashes only
  run.log
  cache/fiberlets.anchors.zarr  # local resumable float cache; never uploaded
  cache/fiberlets.paths.zarr    # private prefix/route cache; never uploaded
  artifacts/
    fiberlets.json              # bounded portable provenance
    <run-name>.fiberlets.zarr/  # final self-contained format-3 dataset
```

`fiberlet resume` revalidates both upstream manifests and their hashes.
New jobs also record a private hash of the declared local `.zarray` paths and
JSON contents. If the levels change, start a new job. Regenerating the input
inventory does not reset this check. JSON formatting and inventory
order do not affect this additional check. Jobs created before this check
still use the original manifest checks.

The recorded command must still open the same manifests in the same directories.
A link to a manifest alone can change where the native reader looks for its
Zarr groups. If you moved an input or the Atlas cache, restore the original
location or start a new job.

The recorded command must still point to the run's `source_context.json`.
Resume checks the source volume and both prediction identities in that file
before starting the native process. If the file changed, restore the original
or start a new job. Whitespace and JSON key order do not matter.

Resume reuses the recorded native command, final Zarr, and both local caches.
Changing manager defaults does not update an interrupted job. If you replaced
the executable, restore the original build or start a new job so the published
processor hash and arguments match the run.

The manager owns the input, output, normal-manifest, remote-cache, anchor-cache,
fiberlet-cache, and source-context
arguments; configured or passthrough arguments cannot replace them.

The final Zarr contains one self-contained `fiberlets/z/y/x` object per selected
spatial chunk, including owned and referenced endpoint anchors, prefixes and
routes. It records the original `base_shape_zyx`. Metadata starts as partial;
it becomes complete only after validating the expected chunk count and digest.
The manager validates that completion state and inventory before publication.

The final Zarr is self-describing and contains versioned stable source
identities plus all effective scientific processing, coordinate, layout,
storage, quantization, and codec settings needed to open it. Dataset identity
includes those settings and source hashes but excludes filesystem paths,
output/cache directories, host identity, and the executable location. Native
preprocessing rescans source presence and validates every expected published chunk
before it exits successfully; the manager additionally requires completed
portable provenance.

## Abbreviations and completion

Command tokens accept only exact or unique-prefix matches. Entity selectors
follow the same rule but never use fuzzy matching. For Bash, install the
standard per-user lazy-loaded completion once from each venv that provides
`las_manager`:

```bash
las_manager completion install
```

This writes the canonical loader to
`${XDG_DATA_HOME:-~/.local/share}/bash-completion/completions/las_manager` and
keeps additive providers under the adjacent `las_manager` user-data tree. The
loader resolves the external `las_manager` selected by the current `PATH` and
dispatches only to that exact registered executable. Activating another
registered venv switches completion automatically; deleted venv providers are
ignored. Open a new shell after installation, or source the printed loader
path once in the current shell.

For temporary Bash setup or for Zsh, generate shell setup directly:

```bash
eval "$(las_manager completion bash)"
# or: eval "$(las_manager completion zsh)"
```

Both Bash and Zsh dynamically complete cached snapshots, cached catalog
volumes, durable inferences, and live tmux runs. Completion uses read-only
cache endpoints. It does not refresh the catalog, open an uncached checkpoint,
download data, reconcile records, or otherwise modify run state.

Completion also understands unique command abbreviations, command-specific
flags, backend values, catalog sample IDs and formats, and positional volume,
snapshot, inference, and run selectors. Scale completion is exact and
network-free: after any part of a volume has been prefetched, it reads the
local OME `.zattrs` dataset paths and downloaded numeric groups. Before local
OME metadata exists, no scale is proposed rather than guessing remote levels.

A final literal `help` requests help for the longest command prefix the manager
understands:

```bash
las_manager volume help
las_manager vol pre help
```

Arguments following `--` belong to the inference backend; a trailing `help`
there is forwarded unchanged.

## Atlas validation and staging upload

Configure a local Atlas checkout and private staging prefix:

```toml
atlas_dir = "/home/me/vesuvius-atlas"
upload_staging_s3 = "s3://private-staging/my-inferences"
rclone_params = ["--s3-provider", "AWS", "--s3-env-auth", "--transfers", "512", "--buffer-size", "2M", "--size-only", "--fast-list", "-P", "--stats-one-line"]
```

### End-to-end inference and publication workflow

Run these commands in order:

1. Start inference and wait for it to report `completed`:

   ```bash
   las_manager inference run <snapshot> <sample/volume> [scale]
   las_manager las-inference <snapshot> <sample/volume> [scale]
   las_manager fiber-inference <snapshot> <sample/volume> [scale]
   # Group 2 is the default when scale is omitted.
   las_manager inference ls
   ```

   The manager creates
   `<output_dir>/<run-name>/`. Portable results are written below its
   `artifacts/` directory; logs and host-specific metadata stay beside that
   directory and are not uploaded.

2. Validate the completed bundle without writing anything:

   ```bash
   las_manager open-data validate <run-name>
   ```

3. Stage the bytes and register them in the configured local Atlas checkout:

   ```bash
   las_manager open-data upload <run-name>
   ```

   This copies `artifacts/` to
   `<upload_staging_s3>/inference/<run-uuid>/` (for example,
   `s3://my-staging-bucket/lasagna/inference/<run-uuid>/`) and writes or
   updates the corresponding files below `<atlas_dir>/data/models/lasagna/`
   and `<atlas_dir>/data/volumes/`. It does **not** publish to the public
   open-data bucket.

4. Review, commit, push, and merge the generated Atlas metadata through the
   normal Atlas pull-request workflow:

   ```bash
   cd <atlas_dir>
   git diff
   git add data/models data/volumes
   git commit -m "Register Lasagna inference"
   git push
   ```

5. After that metadata is merged, an Atlas operator plans and executes the
   existing copy-first publication workflow:

   ```bash
   cd <atlas_dir>/vesuvius-atlas-py
   uv run vesuvius-atlas data-sync plan --sample-id <sample>
   uv run vesuvius-atlas data-sync execute --sample-id <sample>
   uv run vesuvius-atlas data-sync status --poll
   ```

   Data sync copies the staged prediction into the canonical public open-data
   storage and records its `public-read` origin. The Atlas catalogue export
   then exposes that public origin online; the private staging origin is not
   included in the public metadata.

Validate or upload a completed Fiber, Lasagna, or Fiberlet run:

```bash
las_manager open-data validate <run>
las_manager open-data upload <run>
```

For inference, the manager resolves model identity from the checkpoint SHA-256 and
configured `snapshot_dirs`, freshly rehashing candidates before use. A carried
numeric Atlas ID is honored; otherwise the actual run's single UTC timestamp
defines the ID. Byte-identical checkpoint aliases are normalized, while hash,
run, checkpoint, timestamp, and Atlas collisions fail before staging. Missing
models are registered automatically.

The registered model follows the existing minimal Lasagna convention: numeric
data references, `architecture = "fiber3d/unet"`, `task = "lasagna"`,
`creation.process = "model_training"`, the checkpoint path relative to a
configured snapshot root, and `snapshot_sha256`. The checked-out Villa source
commit is recorded only in portable `inference.code_commit`, not in Atlas model
metadata; `repository.dirty` reports local modifications. Packaged deployments
outside a Git checkout may supply `VILLA_CODE_COMMIT` and otherwise record
`null`.

Upload writes `_INCOMPLETE` at the final run-UUID prefix and removes the marker
only after rclone succeeds. Inference bulk-copies its fixed inventory;
Fiberlets stream the sparse `artifacts/` tree directly through rclone so the
manager never materializes millions of payload filenames in RAM. Fiberlet
staging uses `<upload_staging_s3>/fiberlets/<run-uuid>/`; inference retains
`<upload_staging_s3>/inference/<run-uuid>/`.
Retry invokes rclone again so its configured comparison flags resume or skip
existing objects. Completed run UUIDs and their artifact bundles are immutable:
`rclone copy --size-only` does not detect changed same-size objects or remove
stale destination objects.

`rclone_params` is passed verbatim to `rclone copy`; edit the array to tune
transfer concurrency, buffering, progress output, or S3 authentication for the
host. The default is optimized for many small Zarr objects and requires
`rclone` on `PATH` plus AWS credentials in the environment.

Atlas ingests both Fiber and Lasagna output as the existing copy-first
`lasagna` entry with identity `(volume, model, input level)`. Portable
provenance remains in `inference.json` and is not duplicated into the Atlas
entry's `creation_info`. Atlas stores the private source as an access-root URL
plus a relative origin path and joins them for data-sync; public metadata export
keeps only the subsequently added `public-read` origin. Publication remains an explicit
`vesuvius-atlas data-sync` operation; the manager never writes the public
bucket and leaves `atlas_publication = not_started`.

Fiberlets are registered as a derived `fiberlets` volume representation, not
as a new model. The entry binds the already-published Fiber and normal Lasagna
models/levels and their manifest hashes to the native dataset fingerprint.
With a compatible Atlas adapter, publication plans a canonical copy and, for
CC BY-NC volumes, a public copy under
`<sample>/representations/fiberlets/<volume>-fiberlets-<identity>/`. No derive
workflow is required because the staged published Zarr is already final.

**Atlas compatibility:** only complete format-3 published Fiberlet datasets
(`fiberlets/`) are accepted. Legacy combined output is rejected, not silently
converted. Atlas preflight runs before any upload; a format mismatch leaves
staging untouched.
Inference publication uses the separate `inference_bundle` adapter.

## Validation

```sh
python -m pytest -q lasagna/tests/test_manager.py lasagna/tests/test_manager_open_data.py lasagna/tests/test_bootstrap_venv.py lasagna/tests/test_inference_provenance.py
```

To validate existing real artifacts without running inference or uploading,
set `LAS_MANAGER_TEST_FIBER_RUN`, `LAS_MANAGER_TEST_NORMAL_RUN`, and
`LAS_MANAGER_TEST_FIBERLET_RUN` to completed manager run directories. The Fiber
and normal runs must share an output directory. Optionally set
`LAS_MANAGER_TEST_SNAPSHOT` to the Fiber run's exact checkpoint to check import
identity. Set `LAS_MANAGER_TEST_SNAPSHOT_DIRS` (OS path-separated directories)
when old input provenance needs its Atlas model ID resolved from a checkpoint.
Legacy format-2 Fiberlet runs are checked for publication rejection, not acceptance.
Then run:

```sh
python -m pytest -q lasagna/tests/test_manager_real_runs.py
```

These tests read the source runs without changing them. Only checkpoint copies
and small metadata files are written to the test's temporary directory; Zarr
payloads are neither copied nor enumerated.

### Refinement direction: reuse generic Atlas ingestion

Atlas already provides the `lasagna` data type, its canonical destination and
validation rules, copy-first `data-sync` publication, model ingestion, and the
generic `ingest data` path. The current Atlas-side `inference_bundle.py`
adapter adds convenience around the manager's portable `inference.json`: it
validates the bundle, derives the sample/volume/model/level identity, verifies
the licence and snapshot identity, creates a missing model, and registers the
existing `lasagna` data entry.

This adapter is not fundamentally required for publication. A preferred future
refinement is to keep interpretation of manager-specific `inference.json` in
`las_manager`, generate the minimal model and data-registration inputs there,
and invoke shared generic Atlas registration APIs. Once that path preserves the
same validation and collision guarantees, remove the dedicated Atlas
`inference_bundle.py` adapter and its tests. Atlas should retain only generally
useful Lasagna support, including Fiber's three-or-four-product bundle
validation, required `nx`/`ny` products, recursive architecture paths such as
`fiber3d/unet`, and any approved snapshot identity fields.
