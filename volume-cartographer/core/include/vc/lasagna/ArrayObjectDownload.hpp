#pragma once

#include <vc_reader/activity.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace vc::lasagna {

// Whether an object of a Zarr array (its path under the array) is metadata
// rather than a chunk or a shard.
[[nodiscard]] bool isZarrMetadataObject(std::string_view relative);

// The download loop of cacheLasagnaChannelArray, over the transport it is
// given: `fetch` fills `body` with one object (false: it does not exist) and
// `keep` stores it; both are called from up to `workers` threads. Every object
// is downloaded; `activity` (may be null) sees only the fetches of chunk and
// shard objects, each as one network request in flight for the duration of
// `fetch` alone, never the metadata objects and never `keep`.
// `done(n)` is called after each object, from worker threads, one at a time.
// Returns false when `cancelled` stopped it; rethrows the first failure after
// all workers have stopped (a missing object is a failure).
bool downloadArrayObjects(
    const std::vector<std::string>& objects, int workers,
    const std::function<bool(const std::string& relative, std::vector<std::uint8_t>& body)>& fetch,
    const std::function<void(const std::string& relative, const std::vector<std::uint8_t>& body)>& keep,
    vcr::ActivityMeter* activity,
    const std::function<void(std::size_t done)>& done = {},
    const std::function<bool()>& cancelled = {});

}  // namespace vc::lasagna
