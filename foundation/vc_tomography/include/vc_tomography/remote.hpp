#pragma once
// Scans read from a remote location instead of a folder on disk.
//
// A scan's location (what vc_tomography_reconstruct, open_scan and discover_scans are given) may be a public
// S3 location: "s3://bucket/prefix", "https://bucket.s3.region.amazonaws.com/prefix", or the address a bucket's
// browser page shows ("https://bucket.s3.region.amazonaws.com/index.html#prefix/"). The names of its files and
// folders come from S3 listings (ListObjectsV2), so a plain web server that does not answer them cannot be a
// location. Requests are anonymous. The file names of such a scan (Scan::master, FrameList::files) are https URLs.
//
// Default behaviour without a persistent projection cache:
//  - A master file is read whole into memory when it is opened. Nothing of it is written to disk.
//  - Frames are read by byte ranges: only the rows asked for are requested, and nothing is kept. This is how a
//    calibration reads (a few rows of some frames of most files) and how single slices are reconstructed.
//  - A reconstruction that walks through a range of slices comes back to the other rows of the same frames chunk
//    after chunk. It says in advance which slices it will make (SliceReconstructor::plan); a frame file the plan
//    reads a good part of is then fetched whole into the stream directory when it is first needed, read from
//    there, and deleted when the last planned chunk that needs it is done. A file is held only while the same
//    run is still going to read it; nothing is left when the run ends.
//
// A shared ProjectionCache (projection_cache.hpp) replaces temporary whole HTTP/S3 files with persistent
// versioned byte ranges, including metadata and compressed chunks. A reader never deletes those bytes.
#include <cstdint>
#include <string>
#include <vector>

namespace vc_tomography {

// whether a location is remote (http://, https://, s3://) rather than a path on disk
bool is_remote(const std::string& location);

// The stream directory: where whole remote frame files are held while a run still needs them. It is created when
// the first file is fetched. Unset ("", the default), the environment variable VC_TOMOGRAPHY_STREAM_DIR names it;
// without either, fetching a whole file is an error (the system's temporary directory is often in memory, and a
// run holds hundreds of GB at once). Files held by a process are deleted when their reader lets go of them, with
// the folders they leave empty; the directory itself is left in place.
void set_stream_directory(const std::string& directory);
std::string stream_directory();

// Remote files left out: from here on they are not there for the readers (their folder does not list them), as the
// files a partial copy on disk lacks. For work on a part of a scan: a calibration and slices from a few turns of a
// helix read, and wait for, those turns alone. An empty list brings every file back.
void hide_remote_files(const std::vector<std::string>& locations);

// What this process has requested from remote locations so far.
struct RemoteCounts {
    std::uint64_t requests = 0;     // HTTP requests answered
    std::uint64_t bytes = 0;        // bytes received
    std::uint64_t files = 0;        // frame files fetched whole
    std::uint64_t file_bytes = 0;   // their bytes (among `bytes`)
    std::uint64_t held_bytes = 0;   // bytes in the stream directory now
    std::uint64_t held_peak = 0;    // the most it held at once
};
RemoteCounts remote_counts();

}  // namespace vc_tomography
