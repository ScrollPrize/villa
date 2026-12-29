#pragma once

#include <vc_reader/activity.hpp>

#include <chrono>
#include <cstdint>

// Turns one stream's ActivityMeter, sampled a few times a second, into what
// its status-bar indicator shows.
namespace vc3d
{

enum class DataActivityState {
    Idle,     // nothing is being read
    Cache,    // reading from disk only (the persistent cache, or local data)
    Network,  // downloading
};

class DataActivityTracker
{
public:
    using Clock = std::chrono::steady_clock;
    // A state seen on a sample stays shown this long, so a burst shorter than
    // the sampling interval is still visible.
    static constexpr std::chrono::milliseconds kHold{500};

    struct Snapshot {
        std::uint64_t networkStarted = 0, diskCompleted = 0;
        std::int64_t networkActive = 0, diskActive = 0;
    };

    static Snapshot read(const vcr::ActivityMeter& meter)
    {
        return {meter.network_started.load(), meter.disk_completed.load(), meter.network_active.load(),
                meter.disk_active.load()};
    }

    // Downloading when a request is in flight or one started since the last
    // sample; otherwise reading the cache when a disk read is in progress or
    // one completed since the last sample; each held for kHold. Downloading
    // outranks the cache.
    DataActivityState sample(const Snapshot& now, Clock::time_point time)
    {
        if (now.networkActive > 0 || now.networkStarted != _last.networkStarted) {
            _networkUntil = time + kHold;
        }
        if (now.diskActive > 0 || now.diskCompleted != _last.diskCompleted) {
            _diskUntil = time + kHold;
        }
        _last = now;
        if (time < _networkUntil) {
            return DataActivityState::Network;
        }
        return time < _diskUntil ? DataActivityState::Cache : DataActivityState::Idle;
    }

private:
    Snapshot _last;
    Clock::time_point _networkUntil{}, _diskUntil{};
};

}  // namespace vc3d
