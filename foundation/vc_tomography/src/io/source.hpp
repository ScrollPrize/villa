#pragma once
// A source location: a path on disk, or a remote one (vc_tomography/remote.hpp). The scan readers and the frame
// reader ask their questions about files here, so that both kinds answer them. Remote names are https URLs joined
// with "/" like paths (io/paths.hpp's join, basename and dirname work on them; normpath and abspath do not: use
// normal() and absolute()).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vc_tomography::io::source {

bool remote(const std::string& location);
bool uses_range_cache(const std::string& location);
// Normalize remote names and route registered sparse files through verified range reads.
std::string projection_location(const std::string& location);
// A path made absolute and normal (io::abspath), or a remote location in its one form: an https URL without a
// trailing "/", "s3://bucket/key" and a bucket browser's ".../index.html#key/" rewritten to it.
std::string absolute(const std::string& given);
// io::normpath, of a remote location's path too ("a/./b", "a/../b")
std::string normal(const std::string& location);

// Remote answers come from S3 listings of the location's folder, each listed once per process.
bool is_file(const std::string& location);
bool is_dir(const std::string& location);
std::vector<std::string> list(const std::string& directory);  // the names in a folder; empty when it is none
std::int64_t size(const std::string& location);                // of a file [bytes]; throws when there is none
// "<location>|<size>|<what changes when its content does>" of a file (its time of change on disk, its ETag when
// remote), for cache keys; throws when there is none
std::string state(const std::string& location);

// A whole remote file's bytes, read into memory once per process and shared (a master file: tens of MB). Refused
// above `most` bytes.
std::shared_ptr<const std::string> bytes(const std::string& location, std::int64_t most = std::int64_t{1} << 30);

// The same bytes, not kept by this module (a frame file read once to learn how such files are laid out).
std::string whole(const std::string& location);

// Byte ranges of remote files, requested concurrently; each is written to `out`.
struct Range {
    const std::string* location = nullptr;
    std::int64_t offset = 0;
    std::size_t length = 0;
    void* out = nullptr;
};
void read(const std::vector<Range>& ranges);

// Whole remote files held in the stream directory (vc_tomography/remote.hpp). hold() fetches the file unless it is
// there (callers for the same file wait for the one download) and returns it open for reading; let_go() deletes it
// (descriptors already open stay readable). held(): whether it is there now.
int hold(const std::string& location);  // an open descriptor; the caller closes it
bool held(const std::string& location);
void let_go(const std::string& location);

}  // namespace vc_tomography::io::source
