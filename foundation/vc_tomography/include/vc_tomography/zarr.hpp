#pragma once
// vc_tomography's Zarr output: the streaming OME-Zarr writer of reconstructed volumes. Arrays, chunk codecs, pyramid
// levels and metadata are vc_reader's (vcr::zarr::Writer and its pyramid functions); reading volumes goes through
// vc_reader as well (src/io/volume_levels.hpp).
//
// OmeZarrWriter: one multiscale image per group (NGFF 0.4), axes z, y, x in micrometers.
//  * level 0 is written as slices arrive, each as the block of it that was computed (BlockSink: the rest of the slice
//    is 0), so a masked volume never exists as whole slices: only the chunks its blocks touch are held, and a z-chunk
//    is encoded and stored on worker threads once all its slices are in (any order of slices);
//  * optional further levels (2x mean pooling: the mean of a block's voxels that lie in the level below; integers
//    rounded half to even) are built from the stored level below when the writer is closed;
//  * coordinateTransformations place the array in the full volume: scale = voxel size, translation = origin
//    (z0, y0, x0) * voxel size (+ the pooling offset of coarser levels).
// Readable by zarr-python, tensorstore, napari, VC3D...
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "vc_tomography/block_sink.hpp"
#include "vc_tomography/common.hpp"

namespace vc_tomography {

using ZarrIndex = std::array<std::int64_t, 3>;   // z, y, x

struct OmeZarrOptions {
    ZarrIndex shape{0, 0, 0};
    std::string dtype = "|u1";            // "|u1" or "<f4"
    ZarrIndex chunks{32, 256, 256};       // capped to the shape (unsharded; sharded levels keep them however small)
    double voxel_size_um = 1.0;
    ZarrIndex origin{0, 0, 0};            // of the array in the full volume (z, y, x)
    int levels = 1;                       // pyramid levels (2x mean pooling above level 0)
    std::string compression = "none";     // none | zlib | vc-delta3d (uint8; {"id": "vc-delta3d", "quant": 1})
    int zlib_level = 1;
    std::string delta3d_preset = "fast";  // the vc-delta3d predictor: fast, medium, slow, slower or delta (not stored)
    std::string name;                     // of the multiscale image (default: the directory's name)
    std::string attrs_json;               // a JSON object whose members join "multiscales" in the group's attributes
    int zarr_version = 2;                 // 2 or 3
    // Zarr v3 sharding: each level's shard shape ([0] level 0's; levels past the list take the last one's). Empty:
    // unsharded. Level 0's shards are built whole as their z-chunks come in (vcr::zarr::ShardBuilder), each written
    // once; further levels are written a shard at a time when the writer is closed.
    std::vector<ZarrIndex> shards;
    std::string ngff = "0.4";             // OME-NGFF of the group's attributes: 0.4 (Zarr v2) or 0.5 (Zarr v3, under "ome")
    // The translation of each level: the pooling offset ((2^l - 1) / 2 voxels) plus, when set, the origin (the array's
    // place in the full volume). Unset, the origin is only in metadata.json's record.
    bool origin_in_translation = true;
    // Write metadata.json beside the levels, last (a reader takes the volume as complete once it is there): the
    // reconstruction's record (vc_tomography_record()). A part's is written by assemble_parts.
    bool metadata_json = false;
    bool overwrite = false;               // replace whatever is at the path
    int threads = 16;                     // chunk encoding / storing workers
    bool skip_empty = true;
    // A part of a volume that several runs write, each its own slices, maybe in processes of their own and into
    // stores of their own that are later merged (copied over each other: every chunk file is written by one part):
    // this writer stores slices [part[0], part[1]) of level 0 and the chunks of further levels that lie wholly inside
    // them, and, once closed, a record of the part (vc_tomography_parts/Z0-Z1.json, with the group's attributes);
    // assemble_parts() then writes the chunks of further levels the parts share, and the group's attributes. Parts
    // start and end on level 0's z-chunks, sharded on its shards (the last may end with the volume); a part writes
    // the chunks or shards of a further level that lie wholly inside it. {0, 0}: the whole array, one writer.
    // An existing store at `path` is written into (its arrays must be the ones these options make).
    std::array<std::int64_t, 2> part{0, 0};
};

class OmeZarrWriter : public BlockSink {
  public:
    OmeZarrWriter(const std::string& path, const OmeZarrOptions& options);
    ~OmeZarrWriter() override;
    OmeZarrWriter(const OmeZarrWriter&) = delete;
    OmeZarrWriter& operator=(const OmeZarrWriter&) = delete;

    // Slice z of level 0 as its block [x0, x0 + w) x [y0, y0 + h): `rows` (h, w) packed elements of the array's
    // dtype; the rest of the slice is 0 (w == 0 or h == 0: an empty slice). Each slice once, in any order.
    void block(std::int64_t z, int x0, int y0, int w, int h, const void* rows) override;
    // whole slices [z0, z0 + n): `data` (n, Y, X)
    void write(std::int64_t z0, std::int64_t n, const void* data);
    // Stores what is left (slices never written are 0) and builds the pyramid levels. progress(level, slabs): called
    // before a level is built; what it returns, when callable, is called after each of the level's z-chunks.
    void close(const std::function<std::function<void()>(int, std::int64_t)>& progress = {});

    // slices [z0, z1) of a level (whole y, x), from what is stored: call after close() (or for slices whose
    // z-chunks are complete)
    void read(int level, std::int64_t z0, std::int64_t z1, void* out) const;

    const std::string& path() const;
    const std::string& dtype() const;
    const ZarrIndex& shape() const;
    const ZarrIndex& chunks() const;
    int levels() const;
    const std::vector<ZarrIndex>& level_shapes() const;
    std::int64_t n_written() const;   // chunks stored / skipped as empty so far
    std::int64_t n_skipped() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// A volume written in parts (OmeZarrOptions::part) made whole: the parts recorded in the store (closed writers'),
// checked to be of one volume (their group attributes equal, but for the "vc_tomography" member, the run's own) and
// not to overlap; every chunk of the further levels that does not lie wholly inside one part written from the level
// below (level by level), then the group with the first part's attributes and "vc_tomography_parts" (each part's
// slices and "vc_tomography" member), then - when the parts were written with metadata_json - metadata.json, and the
// parts' records (vc_tomography_parts/) are removed. Sharded levels are written in whole shards. Only those chunks are read and written: a copy of a store too large to hold
// needs the records, the arrays' metadata and the levels from first_shared_level - 1 up (plan_only: just say which
// level that is, from the records and metadata). Slices no part covers are 0; that is an error unless allow_gaps.
struct AssembledVolume {
    std::vector<std::array<std::int64_t, 2>> parts, gaps;  // level 0's slices
    int first_shared_level = 0;  // the lowest level with chunks the parts share (0: none)
    std::int64_t chunks_written = 0;  // of the further levels (written, or left out as all 0)
};
// The record of a reconstruction that metadata.json holds: {"voxel_size_um": V, "vc_tomography_record": {...}} (the
// voxel size also at the top, where readers look for a store's) with every member of the
// group's attributes but the OME ones ("vc_tomography", "vc_tomography_calibration", the window, the reference
// volume, whatever the caller's attrs_json adds, and for a volume written in parts "vc_tomography_parts"), the voxel
// size, the array's origin in the full volume (voxels, z y x), its shape and, for vc-delta3d chunks, the codec's
// version ("vc_delta3d_version"; left out when empty).
std::string vc_tomography_record(const std::string& group_attrs_json, double voxel_size_um, const ZarrIndex& origin, const ZarrIndex& shape,
                                 const std::string& delta3d_version = {});

AssembledVolume assemble_parts(const std::string& path, bool allow_gaps = false, bool plan_only = false, int threads = 16,
                               const std::function<void(const std::string&)>& log = {});

}  // namespace vc_tomography
