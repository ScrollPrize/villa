#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>

#include "SurfaceGridEdit.hpp"
#include "vc/core/util/QuadSurface.hpp"

namespace segmentation
{

// Delta-based vertex edit for efficient undo
struct VertexDelta
{
    int row{0};
    int col{0};
    cv::Vec3f previousWorld{0.0f, 0.0f, 0.0f};  // Position before the edit
    // Manual Add can also replace an exclusion and its retained coordinates.
    cv::Mat previousMask;
    uint8_t previousExclusion{0};
    std::optional<cv::Vec3f> previousHiddenWorld;
    // Tracer inpaint's support flag, cleared when the vertex is edited.
    uint8_t previousInpaintSupport{0};
};

class UndoHistory
{
public:
    // Capture full surface state (memory intensive)
    bool capture(const cv::Mat_<cv::Vec3f>& points)
    {
        if (points.empty()) {
            return false;
        }

        cv::Mat_<cv::Vec3f> clone = points.clone();
        if (clone.empty()) {
            return false;
        }

        if (_states.size() >= kMaxEntries) {
            _states.pop_front();
        }
        _states.push_back({std::move(clone), {}, {}});
        return true;
    }

    // An owned repair snapshot also restores validity and retained hidden XYZ.
    bool captureRepair(std::shared_ptr<QuadSurface> surface)
    {
        if (!surface || surface->rawPoints().empty()) return false;
        if (_states.size() >= kMaxEntries) _states.pop_front();
        const auto points = surface->rawPoints();
        _states.push_back({points, {}, std::move(surface)});
        return true;
    }

    [[nodiscard]] std::shared_ptr<QuadSurface> lastRepairSnapshot() const
    {
        return _states.empty() ? nullptr : _states.back().repair;
    }

    // Capture only changed vertices (delta-based - memory efficient)
    bool captureDelta(const std::vector<VertexDelta>& deltas)
    {
        if (deltas.empty()) {
            return false;
        }

        if (_states.size() >= kMaxEntries) {
            _states.pop_front();
        }
        _states.push_back({cv::Mat_<cv::Vec3f>(), deltas, {}});
        return true;
    }

    void discardLast()
    {
        if (!_states.empty()) {
            _states.pop_back();
        }
    }

    [[nodiscard]] std::optional<cv::Mat_<cv::Vec3f>> takeLast()
    {
        if (_states.empty()) {
            return std::nullopt;
        }
        Entry entry = std::move(_states.back());
        _states.pop_back();

        // Return full points if this was a snapshot entry
        if (!entry.points.empty()) {
            return entry.points;
        }

        // Delta-based entry - return empty (caller should use takeLastDelta)
        return std::nullopt;
    }

    // Take the last entry, returning deltas if available
    [[nodiscard]] std::optional<std::vector<VertexDelta>> takeLastDelta()
    {
        if (_states.empty()) {
            return std::nullopt;
        }
        Entry entry = std::move(_states.back());
        _states.pop_back();

        // Return deltas if this was a delta-based entry
        if (!entry.deltas.empty()) {
            return entry.deltas;
        }

        return std::nullopt;
    }

    // Check if the last entry is delta-based (vs full snapshot)
    [[nodiscard]] bool lastIsDelta() const
    {
        if (_states.empty()) {
            return false;
        }
        return !_states.back().deltas.empty();
    }

    void pushBack(cv::Mat_<cv::Vec3f> points, std::shared_ptr<QuadSurface> repair = {})
    {
        if (points.empty()) {
            return;
        }
        if (_states.size() >= kMaxEntries) {
            _states.pop_front();
        }
        _states.push_back({std::move(points), {}, std::move(repair)});
    }

    // Keeps the history valid after the grid grows by the given counts:
    // deltas move with their vertices and full snapshots get invalid borders.
    void padGrid(int top, int bottom, int left, int right)
    {
        for (auto& entry : _states) {
            for (auto& delta : entry.deltas) {
                delta.row += top;
                delta.col += left;
            }
            if (entry.repair) {
                if (!resizeSurfaceGrid(*entry.repair, top, bottom, left, right))
                    throw std::runtime_error("Cannot pad the repair undo snapshot's channels");
                entry.points = entry.repair->rawPoints();
            } else if (!entry.points.empty()) {
                cv::Mat padded;
                cv::copyMakeBorder(entry.points, padded, top, bottom, left, right,
                                   cv::BORDER_CONSTANT, cv::Scalar(-1.0, -1.0, -1.0));
                entry.points = cv::Mat_<cv::Vec3f>(padded);
            }
        }
    }

    void clear()
    {
        _states.clear();
    }

    [[nodiscard]] bool empty() const
    {
        return _states.empty();
    }

    [[nodiscard]] size_t size() const
    {
        return _states.size();
    }

private:
    struct Entry
    {
        cv::Mat_<cv::Vec3f> points;        // Full snapshot (memory intensive)
        std::vector<VertexDelta> deltas;   // Delta-based (memory efficient)
        std::shared_ptr<QuadSurface> repair; // Optional channels and hidden coordinates
    };

    static constexpr std::size_t kMaxEntries = 10;

    std::deque<Entry> _states;
};

} // namespace segmentation
