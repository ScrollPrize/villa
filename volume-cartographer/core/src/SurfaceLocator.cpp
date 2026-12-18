#include "vc/core/util/SurfaceLocator.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/SurfaceQuerySet.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

bool SurfaceLocator::indexes(const QuadSurface& surface) const {
    const auto* points = surface.rawPointsPtr();
    if (!points || points->empty()) return !grid_;
    if (!grid_) return false;
    const auto& indexed = grid_->rawPoints();
    if (indexed.rows != points->rows || indexed.cols != points->cols || grid_->scale() != surface.scale()) return false;
    // Bytes, not values: NaN vertices compare equal to themselves.
    const size_t rowBytes = size_t(points->cols) * sizeof(cv::Vec3f);
    for (int row = 0; row < points->rows; ++row)
        if (std::memcmp(indexed.ptr(row), points->ptr(row), rowBytes) != 0) return false;
    return true;
}

void SurfaceLocator::rebuild(const QuadSurface& surface) {
    grid_ = residentSurfaceGrid(surface);
    index_.rebuild(grid_ ? std::vector{grid_} : std::vector<vc::object_links::SurfaceIndex::SurfacePtr>{});
}

std::optional<SurfaceLocator::Hit> SurfaceLocator::locate(const QuadSurface& surface, const cv::Vec3f& point,
                                                          float tolerance) const {
    if (!grid_) return {};
    const auto hit = index_.locate({point, tolerance, {}});
    if (!hit) return {};
    return Hit{residentHitPtr(surface.gridToPtr({0, 0}), hit->grid), hit->distance};
}

void SurfaceLocatorCache::trim(Clock::time_point now, std::size_t incoming) {
    std::size_t kept = incoming;
    for (const Entry& e : entries_) kept += e.vertices;
    while (!entries_.empty() && kept > vertexBudget_) {
        const auto oldest = std::min_element(entries_.begin(), entries_.end(),
                                             [](const Entry& a, const Entry& b) { return a.lastUsed < b.lastUsed; });
        if (now - oldest->lastUsed < busy_) break;
        kept -= oldest->vertices;
        entries_.erase(oldest);
    }
}

std::shared_ptr<const SurfaceLocator> SurfaceLocatorCache::locatorFor(const QuadSurface& surface) {
    std::lock_guard lock(mutex_);
    const auto now = clock_();
    // Read before the points: a later edit leaves a newer stamp.
    const std::uint64_t stamp = surface.pointsStamp();
    std::size_t replaced = 0;
    auto entry = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.surface == &surface; });
    if (entry != entries_.end()) {
        // (The scale is a public member and can change without the stamp moving.)
        bool serves = entry->stamp == stamp && entry->scale == surface.scale();
        if (!serves) {
            ++comparisons_;
            serves = entry->locator->indexes(surface);
        }
        if (serves) {
            entry->stamp = stamp;
            entry->scale = surface.scale();
            entry->lastUsed = now;
            return entry->locator;
        }
        // Erased before its replacement is built, which can throw.
        replaced = entry->vertices;
        entries_.erase(entry);
        entry = entries_.end();
    }
    const auto* points = surface.rawPointsPtr();
    const std::size_t vertices = points ? points->total() : 0;
    // Only what adds to the kept grids makes room: an edited surface replaces its own.
    if (vertices > replaced) trim(now, vertices);
    auto locator = std::make_shared<SurfaceLocator>();
    locator->rebuild(surface);
    ++builds_;
    // The others waited on this build; it must not age them out of `busy`.
    const auto spent = clock_() - now;
    for (Entry& e : entries_) e.lastUsed += spent;
    if (vertices > 0) entries_.push_back({&surface, stamp, surface.scale(), vertices, locator, now + spent});
    return locator;
}

std::vector<std::optional<SurfaceLocator::Hit>> SurfaceLocatorCache::locate(const QuadSurface& surface,
                                                                            const std::vector<cv::Vec3f>& points,
                                                                            float tolerance) {
    std::vector<std::optional<SurfaceLocator::Hit>> result(points.size());
    if (points.empty() || !std::isfinite(tolerance) || tolerance < 0) return result;
    const auto locator = locatorFor(surface);
    for (size_t i = 0; i < points.size(); ++i) {
        if (!std::isfinite(points[i][0]) || !std::isfinite(points[i][1]) || !std::isfinite(points[i][2])) continue;
        result[i] = locator->locate(surface, points[i], tolerance);
    }
    return result;
}

void SurfaceLocatorCache::dropIdle(Clock::duration idle) {
    std::lock_guard lock(mutex_);
    const auto now = clock_();
    std::erase_if(entries_, [&](const Entry& e) { return now - e.lastUsed >= idle; });
}

std::size_t SurfaceLocatorCache::builds() const {
    std::lock_guard lock(mutex_);
    return builds_;
}

std::size_t SurfaceLocatorCache::comparisons() const {
    std::lock_guard lock(mutex_);
    return comparisons_;
}

std::size_t SurfaceLocatorCache::size() const {
    std::lock_guard lock(mutex_);
    return entries_.size();
}
