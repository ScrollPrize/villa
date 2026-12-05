# Open Data samples as projects

A project is an object store (`.vcobj`). **Open Sample** opens the sample's own
project, `open_data/<sample>.vcobj` in VC3D's projects directory, creating it on
first use: its catalog surfaces (fetched when first viewed), volumes, normal
grids and Lasagna datasets. It is an ordinary project: surfaces are edited in
place, and you can import surfaces and fibers and attach more volumes. Opening
the sample again brings back your work. **Refresh from Open Data** (with the
sample's project open) follows the published catalog, leaving locally edited
surfaces alone; a surface's context menu offers **Reset to Open Data Version**,
and **File → Stores → Reset Project to Open Data...** recreates the whole
project from the catalog, discarding every change.

# Selective catalog projects

Select a sample in Open Data Catalog and choose **Create Project...** beside
**Open Sample**. Everything starts unchecked. Select source volumes, individual
derived representations (grouped by type). Group checkboxes and Select all/Select
none also work. Segments are not chosen here: the project gets the sample's
catalog surfaces. Set the project name and a new `.vcobj` file, then choose
**Create and Open**. An empty selection creates a project without volumes.

A remote volume the catalog publishes is named by the catalog when opened,
including from existing saved projects (`vcr::catalog::OpenDataManifest::volumeAt`).
A source scan uses the catalog volume ID (for example, `20260102150214`), so
object-store surfaces and fibers bound to it match the streamed scan. A scan
has one project entry; its working level (VC3D's L spinbox beside the volume
selector, stored as the entry's `#vc-base-scale=n`) reopens the same volume,
with the same ID, in level n's voxels. Objects made at a level are stored in
the scan's own voxels at scale 2^-n, so they are seen at every level.
Predictions keep IDs of their own; their objects are kept in their scan's
voxels at the prediction's level.

The annotation ID is separate from the remote chunk-cache identity. Catalog
scans reuse the original source cache directory (the URL-derived ID, or the
upstream metadata UUID when present), with separate directories for working
levels. Existing directories are neither renamed nor merged. Any cache created
under the plain catalog ID by the earlier implementation is left untouched.

The initial JSON destination uses the same directory as File -> New Project
(normally the per-user `.VC3D` directory). Volumes and Representations
have separate checkbox tabs that share the catalog's model-to-display formatters,
including source filename, resolution, energy, export date, prediction/artifact
type, model, level, coordinates, parameters and URL where applicable. Long values
have full-text tooltips. Select all/none operates across both tabs.

Selecting a derived resource includes its channel volumes, using existing
attachment/coordinate validation. It does not add raw scans or unrelated
representations. To overlay a prediction published at level n, set the scan's
working level to n. Lasagna resolves directly against its scan at any level.

Preparation runs on the existing asynchronous open worker. A detached package
prevents preparation from replacing the active project's autosave. After successful
save, the new JSON is loaded and the usual annotation-session save/switch gate runs.
Canceling the selection dialog or failing to save leaves the active project open.

Implementation: `OpenDataCatalogWindow` owns the dialog; `MenuActionController`
reuses the asynchronous open flow; `OpenDataSampleProject` handles fresh saving and
resource filters.

## Catalog surfaces

Open Data segments are surfaces of one store per sample,
`<remote cache>/open_data/stores/<sample>.vcobj`, built and owned by the object
store from vc_reader's catalog (`vc_object_store/objects/CatalogStore.hpp`).
While a catalog volume is open, VC3D attaches its sample's store
(`attachCatalog`) and lists it read-only beside the user's store. Each segment
representation (`vcr::catalog::OpenDataSample::surfaces`) is a placeholder
record with a deterministic UUID (a UUIDv5 of the representation id), bound to
its catalog volume, with its bbox from the catalog's volume coverage and the
catalog reference (sample, segment, tifxyz URL, published ink images) in
`meta.catalog`.

A placeholder has no geometry. The store fetches it on the first read that needs
it: a viewer region or nearest-surface query that reaches it, or opening it.
Failed fetches are not kept and are tried again later. Surfaces are read through
the stores' registrations, so a catalog level shows them at its scale.

Catalog surfaces can be viewed, focused and drawn as overlays. Editing one (or
rotating it) imports it into the user's store as the same surface
(`ObjectStoreSession::importObject`): its catalog version, as stored, becomes its
first revision there, the user's copy hides the catalog one, and **Reset to Open
Data Version** (surface panel context menu) restores that revision
(`restoreImported`). **History...** views or restores any revision of a surface.
Ink detections stay the published PNG/JPEG images; the ink overlay downloads
them into VC3D's remote cache by URL (`fetchPublishedFile`, at
`vcr::zarr::decodedCachePath` of the cache root), never into the store, so it
works for hosted stores too.

The catalog window's **Refresh from Open Data** re-reads the published catalog
into the sample's store (`refreshCatalog`): placeholder metadata follows it, new
surfaces are added, and fetched surfaces whose published tifxyz changed are
fetched again as a new revision. The user's store is untouched. Nothing is
refreshed automatically.

## Catalog identity of volumes and datasets

Project entries carry no catalog tags. What a remote volume shows is asked of the
catalog the project was loaded with: `VolumePkg::catalogView(volumeId)` (sample,
catalog volume, level, and whether it is the volume's own zarr or a dataset
derived from it). A volume opened while the project had no catalog (the lookup
failed) keeps the ID it was opened with for the rest of the session, even if a
later attachment brings the catalog, and so does one the project's catalog did
not list when it was opened: `catalogView` gives it no view, and its working
levels reopen it under the same ID. Attaching such a scan again keeps the copy
already open. Overlay checks still compare its catalog grid. Attach Remote Zarr
names a scan with the latest cached catalog, so a scan listed by an Open Data
refresh gets its catalog ID; the project takes that catalog unless it would move
a volume it named with its catalog, in which case the attachment asks to reopen
the project.
Normal-grid and Lasagna entries are local caches whose remote marker records the
published URL; `normalGridsCatalogView` and
`lasagnaCatalogView` resolve it through the catalog. Normal grids and Lasagna pair
with the open volume by catalog volume and level. Artifacts without
`parameters.level` are not paired.

Main and overlay volume selectors put recognized volumes first and prefix their
existing labels with `fiber -` (Lasagna presence group), `scan -` (catalog source
scan, at any level), or `surf -` (catalog surface prediction). These are display
aliases only: stored names, IDs and paths are unchanged. Other volumes retain
their original labels. Ordering within each priority group remains unchanged.
`VolumeDisplayNames.hpp` shares this behavior between selectors.

An overlay is refused only when the catalog places it and the base volume in
different frames (catalog volume and level, `VolumePkg::overlayCompatible`); a
volume the catalog does not publish overlays any other.

### Work saved under a pre-catalog ID

A public scan opened without the catalog (before VC3D loaded it on first open,
or while it could not be loaded) was named by the UUID in the scan's own Zarr
metadata when it has one (PHerc 0172 does), or else by an ID derived from its
URL, and surfaces, fibers and point collections saved then are bound to that
ID. Once
the scan is named by the catalog they are not shown, but they are not changed.
To show them, register the identity from the old ID to the catalog ID in the
store that holds them:

1. Open the scan and, in the Project workspace, select that store for
   Registrations. A registration is a record in the store, so back up the
   store, not only the `.vcproj`; a hosted store needs it registered on the host.
2. Choose Register Transform. When the open volume is a catalog scan's own zarr,
   the dialog lists the scan's pre-catalog ID first, the ID VC3D gives the
   scan's own zarr without the catalog (so both IDs name the same
   full-resolution grid), with the identity matrix filled in. Keep both and
   confirm. A prediction or another dataset
   derived from a scan can lie on a coarser grid, so the dialog offers no default
   for it; identity would misplace its objects.

The objects keep their stored coordinates and `scale_factor`; queries in the
catalog scan's frame now reach them through the registration.
