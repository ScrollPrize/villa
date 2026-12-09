// Live read activity, shared by any number of arrays.
//
// An ActivityMeter is a counter record a caller hands to the readers of one
// logical stream (for example every array of one dataset) when it opens them
// (zarr::OpenOptions::activity). The readers report into it; the caller polls
// it. It outlives the arrays, so short-lived readers leave their counts behind.
//
// It measures logical read activity, not device utilisation:
//   network_started / network_active  chunk requests to a remote source
//       (http, s3, sftp, ssh): started so far, and outstanding now. A request
//       is outstanding from the call until it returns or throws, including its
//       wait for a connection and its retries.
//   disk_completed / disk_active      chunk reads from local files: the
//       persistent disk cache of a remote array, or a local array. Completed
//       counts what Array::stats().disk_hits counts; active is raised while
//       such a read is in progress.
// Chunks served from memory, metadata requests and cache writes are not
// activity. Readers without a meter do no accounting at all.
#pragma once

#include <atomic>
#include <cstdint>

namespace vcr {

struct ActivityMeter {
    std::atomic<std::uint64_t> network_started{0}, disk_completed{0};
    std::atomic<std::int64_t> network_active{0}, disk_active{0};
};

// One network request in flight (and one more started). A null meter is free.
class NetworkActivity {
public:
    explicit NetworkActivity(ActivityMeter* meter) noexcept : meter_(meter)
    {
        if (meter_) {
            ++meter_->network_started;
            ++meter_->network_active;
        }
    }
    ~NetworkActivity()
    {
        if (meter_) --meter_->network_active;
    }
    NetworkActivity(const NetworkActivity&) = delete;
    NetworkActivity& operator=(const NetworkActivity&) = delete;

private:
    ActivityMeter* meter_;
};

// One local read in progress. A null meter is free.
class DiskActivity {
public:
    explicit DiskActivity(ActivityMeter* meter) noexcept : meter_(meter)
    {
        if (meter_) ++meter_->disk_active;
    }
    ~DiskActivity()
    {
        if (meter_) --meter_->disk_active;
    }
    DiskActivity(const DiskActivity&) = delete;
    DiskActivity& operator=(const DiskActivity&) = delete;

private:
    ActivityMeter* meter_;
};

}  // namespace vcr
