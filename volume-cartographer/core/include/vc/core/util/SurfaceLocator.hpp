#pragma once
#include <vc_object_store/geometry/SurfaceIndex.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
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
class SurfaceLocatorCache {
public:
    using Clock = std::chrono::steady_clock;
    [[nodiscard]] std::shared_ptr<const SurfaceLocator> locatorFor(const QuadSurface& surface);
    // Where each of `points` lies on `surface`; nothing for non-finite input or a negative tolerance.
    [[nodiscard]] std::vector<std::optional<SurfaceLocator::Hit>> locate(const QuadSurface& surface,
                                                                         const std::vector<cv::Vec3f>& points,
                                                                         float tolerance);
    // Release the locators not asked for within `idle`.
    void dropIdle(Clock::duration idle);
    // Counters, for tests.
    [[nodiscard]] std::size_t builds() const;
    [[nodiscard]] std::size_t comparisons() const;
    [[nodiscard]] std::size_t size() const;
    static constexpr std::size_t kCapacity = 3;
private:
    // `surface` is a key only, never dereferenced; the stamp tells surfaces at one address apart.
    struct Entry {
        const QuadSurface* surface;
        std::uint64_t stamp;
        cv::Vec2f scale;
        std::shared_ptr<const SurfaceLocator> locator;
        Clock::time_point lastUsed;
    };
    mutable std::mutex mutex_;
    std::vector<Entry> entries_;
    std::size_t builds_ = 0, comparisons_ = 0;
};
