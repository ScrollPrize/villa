#pragma once

#include <vc_reader/activity.hpp>

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

// The three data streams the status bar reports activity for, and the meter
// each stream's readers are opened with (vcr::zarr::OpenOptions::activity,
// vc::lasagna::LasagnaDatasetOpenOptions::activity). The code that opens a
// reader knows what it is reading and hands over the stream's meter; nothing
// is classified afterwards from locations.
namespace vc3d
{

enum class DataStream { Raw, Lasagna, Fiber };

struct DataActivity {
    std::shared_ptr<vcr::ActivityMeter> raw = std::make_shared<vcr::ActivityMeter>();
    std::shared_ptr<vcr::ActivityMeter> lasagna = std::make_shared<vcr::ActivityMeter>();
    std::shared_ptr<vcr::ActivityMeter> fiber = std::make_shared<vcr::ActivityMeter>();

    const std::shared_ptr<vcr::ActivityMeter>& meter(DataStream stream) const
    {
        return stream == DataStream::Fiber ? fiber : stream == DataStream::Lasagna ? lasagna : raw;
    }
};

// One set of meters for the process: the windows, workspaces and workers
// that read these streams report into the same three, and they outlive any
// reader. A reader opened without a meter is simply not shown (today:
// segmentation growth's own tracer reader, and whatever the external
// fiber-follow service reads in its process).
inline const DataActivity& dataActivity()
{
    static const DataActivity meters;
    return meters;
}

// The stream of a project volume, from ALL of its tags: a volume attached from
// a dataset carries that dataset's manifest tag ("vc-lasagna-manifest:" + the
// dataset's persisted location), can carry several, and keeps them after a
// dataset is detached. Any tag naming a current fibre-inference dataset makes
// it fibre data; otherwise any manifest tag (a current Lasagna dataset, or one
// no longer listed) makes it Lasagna data; a volume with none is raw.
inline DataStream streamForTags(const std::vector<std::string>& tags,
                                const std::vector<std::string>& fiberManifestLocations)
{
    constexpr std::string_view prefix = "vc-lasagna-manifest:";
    bool tagged = false;
    for (const auto& tag : tags) {
        if (!std::string_view(tag).starts_with(prefix)) {
            continue;
        }
        tagged = true;
        const auto manifest = std::string_view(tag).substr(prefix.size());
        for (const auto& fiber : fiberManifestLocations) {
            if (manifest == fiber) {
                return DataStream::Fiber;
            }
        }
    }
    return tagged ? DataStream::Lasagna : DataStream::Raw;
}

// Volume id -> stream, for the open project. Immutable once published.
using VolumeStreams = std::map<std::string, DataStream>;

}  // namespace vc3d
