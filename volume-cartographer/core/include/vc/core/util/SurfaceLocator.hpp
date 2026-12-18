#pragma once
#include <vc_object_store/geometry/SurfaceIndex.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <mutex>
#include <optional>
#include <vector>
#include <opencv2/core.hpp>
class QuadSurface;

// Nearest-point queries on one surface, from a spatial index of a copy of its grid.
class SurfaceLocator {
public:
    struct Hit { cv::Vec3f ptr; float distance; };
    // Whether the index was built from exactly `surface`'s present points and scale.
    [[nodiscard]] bool indexes(const QuadSurface& surface) const;
    void rebuild(const QuadSurface& surface);
    // The nearest point within `tolerance`, as a pointer of `surface` (which must satisfy indexes()).
    [[nodiscard]] std::optional<Hit> locate(const QuadSurface& surface, const cv::Vec3f& point, float tolerance) const;
private:
    vc::object_links::SurfaceIndex index_;
    std::shared_ptr<vc::object_links::SurfaceGrid> grid_;
};

// The locators of the few surfaces queried most recently; thread-safe. A kept
// index serves at no cost while the surface's pointsStamp() stands. Once the
// stamp has moved, the grid is compared with the indexed copy: equal, the index
// is kept; different, it is rebuilt.
//
// A locator used within `busy` belongs to a surface on screen and is never let
// go of, so no number of displayed surfaces makes them rebuild each other's
// index. The others are let go of, longest unused first, while the kept grids
// exceed a budget of vertices. Time spent building an index ages no one.
class SurfaceLocatorCache {
public:
    using Clock = std::chrono::steady_clock;
    // Three 20-million-vertex fits, about 260 MB each.
    static constexpr std::size_t kVertexBudget = 64'000'000;
    explicit SurfaceLocatorCache(std::size_t vertexBudget = kVertexBudget,
                                 Clock::duration busy = std::chrono::seconds(1),
                                 std::function<Clock::time_point()> clock = Clock::now)
        : vertexBudget_(vertexBudget), busy_(busy), clock_(std::move(clock)) {}
    [[nodiscard]] std::shared_ptr<const SurfaceLocator> locatorFor(const QuadSurface& surface);
    // Where each of `points` lies on `surface`; nothing for non-finite input or a negative tolerance.
    [[nodiscard]] std::vector<std::optional<SurfaceLocator::Hit>> locate(const QuadSurface& surface,
                                                                         const std::vector<cv::Vec3f>& points,
                                                                         float tolerance);
    // Release the locators not asked for within `idle`. (Not those over the budget: after a
    // pause the same surfaces are queried again, and each would then push out the next.)
    void dropIdle(Clock::duration idle);
    // Counters, for tests.
    [[nodiscard]] std::size_t builds() const;
    [[nodiscard]] std::size_t comparisons() const;
    [[nodiscard]] std::size_t size() const;
private:
    // `surface` is a key only, never dereferenced; the stamp tells surfaces at one address apart.
    struct Entry {
        const QuadSurface* surface;
        std::uint64_t stamp;
        cv::Vec2f scale;
        std::size_t vertices;
        std::shared_ptr<const SurfaceLocator> locator;
        Clock::time_point lastUsed;
    };
    // Let go of locators not in use, longest unused first, while the kept grids and `incoming` exceed the budget.
    void trim(Clock::time_point now, std::size_t incoming);
    const std::size_t vertexBudget_;
    const Clock::duration busy_;
    const std::function<Clock::time_point()> clock_;
    mutable std::mutex mutex_;
    std::vector<Entry> entries_;
    std::size_t builds_ = 0, comparisons_ = 0;
};
