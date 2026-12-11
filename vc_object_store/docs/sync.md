# Syncing objects between stores

`vc_object_sync` keeps one store's fibres or point collections, and the
relationships between them, equal to another store's, under the same UUIDs.
It is for a store that collects inputs edited elsewhere: for example, a
fitting store that takes manual fibres from a snapshot of the annotation
store again and again, or that folds in another store's fibres once. Every
sync is one or more ordinary checked commits of the destination, so in a
store that keeps history earlier states stay readable by version and a fit
that pinned them can be replayed.

```sh
vc_object_sync annotations-snapshot.vcobj fitting.vcobj --kind fiber \
    --author "$USER" --add-tag manual-fibre            # --dry-run first to see the plan
vc_object_sync older-store.vcobj fitting.vcobj --kind fiber \
    --author "$USER" --source-tag eval --add-tag eval-fibre
```

C++: `syncObjects(source, destination, author, options)`
([ObjectSync.hpp](../include/vc_object_store/objects/ObjectSync.hpp)) returns a
report with one entry per action and per problem. The tool prints the counts,
every refusal and failure and the first 50 skips, and exits 1 when anything
was refused or failed.

## What it syncs

- **Objects** of the kinds named with `--kind` (`fiber`, `point_collection`)
  that are live in the source, optionally only those with `--source-tag`.
- **Relationships** between two such objects, except automatic ones (with
  `meta.detector`, made by the link detectors: each store's own link refresh
  makes those) and attachments.

Both stores are local store files that hold all their records (no
store_references or overlays). A hosted store is not synced directly: take a
snapshot file of it, or sync into the file and then serve it. Source objects
with attached files or extension fields, objects whose destination copy has
attached files, objects registered for ingestion that have no geometry yet
(a `storage_ref` or annotations in `meta.source`, which a synced record
would lose) on either side, and stores with registered extensions are
refused (retiring an owned object keeps its attached files and is not refused
for them).

## Ownership

Everything the sync writes or adopts carries
`meta.synced_from = {source: {store_uuid, generation}, record: <reference>}`,
naming the source store and the source version it equals. An object or
relationship is the sync's when its marker names the source store. An object
whose marker names another store is refused. The sync
retires or removes only those. For a relationship the source's copy decides:
an owned relationship whose UUID the source uses for another kind or other
endpoints is a conflict, not the source's. A relationship is also the
source's when the source has a live relationship with the same UUID, kind and endpoints and
neither carries `meta.detector` (fibres exported from one store and ingested
into another keep their UUIDs and branch UUIDs but no marker).

## Comparison

A destination object equals its source when its record (name, format
version, kind summary such as `FiberDetail`), its metadata without the
marker, its geometry (kind, format, coordinate system, attributes, and every
array's name, type, shape and bytes), its per-point annotations and its
approval state are the source's, and its tags include the source's. Storage
hints, the destination's own extra tags, the marker, `copied_from` and
annotation keys left in `meta.source` are ignored. A
relationship equals its source's when kind, endpoints, anchors, tags,
metadata without the marker and approval state agree.

## Objects

| In the destination | Action |
| --- | --- |
| absent | **create** with the source's UUID, record, geometry, annotations and approval |
| equal, owned, with the added tags | unchanged |
| equal, without the marker or the added tags | **mark**: add the marker and tags, keep the approval |
| different | **update** (below) |
| retired, owned | **restore**, written with the source's state in one transaction |
| retired, not owned | refused |
| the source's fibre plus control points the destination added, with `--keep-added-control-points` | **kept** (below) |

An **update** writes the source's record (keeping the destination's own extra
tags) and geometry as a new version of the object, keeping stable point IDs,
then states the source's approval (also when only the approval differs). Before that it removes the object's pending automatic
relationships (the next link refresh relinks a changed object), except one
whose UUID the source uses for a relationship of its own, and the
source's relationships, and adds those the source still has back in the same
transaction, after the new geometry. It is
**refused** when the object has any other relationship (one made in the
destination, or an automatic one a person approved or rejected), when the
geometry layout differs (kind, format, coordinate system, attributes or the
set of arrays), or when a linked object will not be in sync (its link would
be lost). Updates of objects joined by the source's links are one
transaction, so if one fails none of them is written and their shared links
stay. A source point whose ID the destination once held and deleted is
restored from the destination's own history with the source's values
(`updateGeometryArrays`, [editing](editing.md)); in a destination that keeps
no history that update fails. A restore is checked against the revision it
brings back as an update would be, keeps the destination's tags, and writes
the source's record and geometry with it (with `--keep-added-control-points`,
the geometry of a fibre that would be kept stays); when that is refused the
object stays retired.

### Kept

A destination that anchors links of its own on synced fibres adds control
points to them, and every run would write those fibres back to the source's
state. With `--keep-added-control-points`
(`ObjectSyncOptions::keepAddedControlPoints`) a destination fibre is **kept**,
and nothing is written to it, when it is the source's fibre plus control
points of its own:

- it is owned (an object without the marker is never kept);
- its approval state, metadata and record are the source's and its tags
  include the source's, as in the comparison above; the record's control-point
  count follows the points and is not compared;
- the geometry layout is the source's and every array other than
  `control_points` and `control_point_ids` has the source's bytes;
- the source's control-point IDs are a subsequence of the destination's, in
  the same order, each with the source's coordinates and per-point annotation;
- every other control point of the destination has an ID the source never
  allocated (at or above its next free ID), so a point the source had and
  deleted is not taken for an addition;
- every relationship the source has at the fibre anchors it by stable
  control-point IDs alone (`control_point_ids` points, no whole-geometry
  anchor, no channels): a positional anchor would name another row on a
  fibre with added points;
- it already carries every `--add-tag` tag.

Any other difference is an update or a refusal as without the option: the
update removes the fibre's pending automatic relationships and writes the
source's points, so the added ones go, and a relationship made in the
destination still refuses it. A kept fibre counts as in sync for
relationships: the source's relationships at it are added, compared and
removed as at an unchanged one (every point ID a source anchor names exists
there with the source's coordinates), and an update of a linked object
relinks to it. Point collections are never kept.

An owned object the source **retired or deleted** is retired (never deleted),
unless that would lose relationships the destination made; then it is
refused. A sync with `--source-tag` retires nothing: a retired or deleted
source object is not in its selection. Run without the filter to retire.

## Relationships

After the objects, each source relationship whose endpoints are both in sync
(live, owned and equal to the source or [kept](#kept)) is added with the source's UUID,
anchors and approval, or removed and added again when it differs, is not
applicable to the destination's geometry, or is not yet owned. A source
relationship that does not apply to the source's own geometry is skipped; one
whose endpoint is not in sync is skipped until that object syncs. An owned
destination relationship the source no longer has (or that no longer applies
there) is removed; that is looked up in the source by UUID. A destination relationship with the same UUID but
another kind or other endpoints, or one that is automatic, is refused and left
as it is, whether or not the source's relationship applies there. A source
relationship to an object outside the selection (another kind, or without
`--source-tag`) is reported skipped. The command line lists every refusal and
failure and the first 50 skips.

A sync with `--source-tag` touches only relationships between two selected
objects (live in the source, with the tag). A synced relationship with an end
outside the selection is neither removed nor changed, whatever the source did
with it since. The update of a selected object that has any relationship to
an object outside the selection, a pending automatic one included, is refused,
because the update would remove it. Run without the filter to bring those in
line.

## Transactions

The source is read in one read transaction. Each destination transaction is
planned from a fresh read and expects every record it changes and every
endpoint of every relationship it adds, removes or keeps, at the versions
read, so a concurrent edit conflicts and that transaction writes nothing.
Creates, marks and relationship changes go `--batch` (default 256) at a time;
restores and retirements one object at a time, updates one linked group at a time. A refused or failed
object does not stop the run. Running the sync again converges; once nothing
changed in either store it changes nothing. A dry run plans the
relationships as if every planned object action succeeded, so a link an
update would remove and add again shows as unchanged there.
