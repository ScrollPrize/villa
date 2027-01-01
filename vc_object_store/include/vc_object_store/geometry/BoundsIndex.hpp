#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vc::objects::detail {
// Shared broad phase for resident database regions and in-memory surface tiles.
class BoundsIndex {
public:
    using Box = std::array<double, 6>;

    void build(std::vector<Box> boxes)
    {
        boxes_ = std::move(boxes);
        nodes_.clear();
        order_.clear();
        const size_t n = boxes_.size();
        if (n == 0) return;
        if (n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
            throw std::length_error("BoundsIndex box count exceeds uint32_t limit");
        order_.resize(n);
        std::iota(order_.begin(), order_.end(), uint32_t{0});
        // Pre-size for spatial-midpoint leaf utilization without over-reserving 2*N nodes
        // or triggering a mid-build doubling reallocation.
        nodes_.reserve(n <= kLeafSize ? size_t{1} : (n / (kLeafSize / 3) + 16));
        split(0, n, 0);
    }

    template<class Visitor>
    void query(const Box& box, Visitor visit) const
    {
        if (nodes_.empty() || !overlaps(nodes_[0].box, box)) return;
        uint32_t stack[64];
        std::vector<uint32_t> overflow;
        size_t sp = 0;
        auto push = [&](uint32_t idx) {
            if (sp < 64) stack[sp++] = idx;
            else overflow.push_back(idx);
        };
        uint32_t index = 0;
        for (;;) {
            const auto& node = nodes_[index];
            if (node.count == 0) {
                const uint32_t left = index + 1;
                const uint32_t right = node.first;
                const bool hitLeft = overlaps(nodes_[left].box, box);
                const bool hitRight = overlaps(nodes_[right].box, box);
                if (hitLeft) {
                    if (hitRight) push(right);
                    index = left;
                    continue;
                }
                if (hitRight) {
                    index = right;
                    continue;
                }
            } else {
                const size_t end = static_cast<size_t>(node.first) + node.count;
                for (size_t j = node.first; j < end; ++j) {
                    if (overlaps(boxes_[j], box)) visit(static_cast<size_t>(order_[j]));
                }
            }
            if (!overflow.empty()) {
                index = overflow.back();
                overflow.pop_back();
            } else if (sp > 0) {
                index = stack[--sp];
            } else {
                break;
            }
        }
    }

    // Visits nearest boxes first, pruning against the visitor's current best distance.
    template<class Visitor>
    void nearest(const std::array<double, 3>& point, double& bestSquared, Visitor visit) const
    {
        if (nodes_.empty()) return;
        if (boxDistSq(nodes_[0].box, point) > bestSquared) return;
        struct Frame {
            uint32_t index;
            double distSq;
        };
        Frame stack[64];
        std::vector<Frame> overflow;
        size_t sp = 0;
        auto push = [&](uint32_t idx, double d) {
            if (sp < 64) stack[sp++] = {idx, d};
            else overflow.push_back({idx, d});
        };
        uint32_t index = 0;
        for (;;) {
            const auto& node = nodes_[index];
            if (node.count == 0) {
                const uint32_t left = index + 1;
                const uint32_t right = node.first;
                const double dLeft = boxDistSq(nodes_[left].box, point);
                const double dRight = boxDistSq(nodes_[right].box, point);
                const bool takeLeft = !(dLeft > bestSquared);
                const bool takeRight = !(dRight > bestSquared);
                if (takeLeft && takeRight) {
                    if (dRight < dLeft) {
                        push(left, dLeft);
                        index = right;
                    } else {
                        push(right, dRight);
                        index = left;
                    }
                    continue;
                }
                if (takeLeft) {
                    index = left;
                    continue;
                }
                if (takeRight) {
                    index = right;
                    continue;
                }
            } else {
                const size_t end = static_cast<size_t>(node.first) + node.count;
                for (size_t j = node.first; j < end; ++j) {
                    if (boxDistSq(boxes_[j], point) <= bestSquared)
                        visit(static_cast<size_t>(order_[j]));
                }
            }
            bool foundNext = false;
            while (!overflow.empty()) {
                const Frame f = overflow.back();
                overflow.pop_back();
                if (!(f.distSq > bestSquared)) {
                    index = f.index;
                    foundNext = true;
                    break;
                }
            }
            if (foundNext) continue;
            while (sp > 0) {
                const Frame f = stack[--sp];
                if (!(f.distSq > bestSquared)) {
                    index = f.index;
                    foundNext = true;
                    break;
                }
            }
            if (!foundNext) break;
        }
    }

private:
    static constexpr size_t kLeafSize = 12;
    // DFS preorder layout: for internal nodes (count == 0), left child is index + 1
    // and right child is `first`. For leaves (count > 0), range is [first, first + count).
    struct Node {
        Box box;
        uint32_t first = 0;
        uint32_t count = 0;
    };
    std::vector<Box> boxes_;
    std::vector<uint32_t> order_;
    std::vector<Node> nodes_;

    static bool overlaps(const Box& a, const Box& b)
    {
        return !(a[0] > b[3] || a[3] < b[0]
              || a[1] > b[4] || a[4] < b[1]
              || a[2] > b[5] || a[5] < b[2]);
    }

    static double boxDistSq(const Box& box, const std::array<double, 3>& point)
    {
        const double dx = std::max({box[0] - point[0], 0.0, point[0] - box[3]});
        const double dy = std::max({box[1] - point[1], 0.0, point[1] - box[4]});
        const double dz = std::max({box[2] - point[2], 0.0, point[2] - box[5]});
        return dx * dx + dy * dy + dz * dz;
    }

    static double axisMid(const Box& b, size_t axis)
    {
        return 0.5 * b[axis] + 0.5 * b[axis + 3];
    }

    uint32_t split(size_t begin, size_t end, int depth)
    {
        Box box = boxes_[begin];
        double cMin[3] = {axisMid(box, 0), axisMid(box, 1), axisMid(box, 2)};
        double cMax[3] = {cMin[0], cMin[1], cMin[2]};
        for (size_t i = begin + 1; i < end; ++i) {
            const Box& cur = boxes_[i];
            for (size_t a = 0; a < 3; ++a) {
                box[a] = std::min(box[a], cur[a]);
                box[a + 3] = std::max(box[a + 3], cur[a + 3]);
                const double c = axisMid(cur, a);
                cMin[a] = std::min(cMin[a], c);
                cMax[a] = std::max(cMax[a], c);
            }
        }
        const uint32_t index = static_cast<uint32_t>(nodes_.size());
        const size_t count = end - begin;
        if (count <= kLeafSize) {
            nodes_.push_back({box, static_cast<uint32_t>(begin), static_cast<uint32_t>(count)});
            return index;
        }
        nodes_.push_back({box, 0, 0});

        size_t axis = 0;
        double bestSpan = 0.5 * cMax[0] - 0.5 * cMin[0];
        for (size_t a = 1; a < 3; ++a) {
            const double span = 0.5 * cMax[a] - 0.5 * cMin[a];
            if (span > bestSpan) {
                bestSpan = span;
                axis = a;
            }
        }

        // In-place linear spatial-midpoint partition keeps boxes_ and order_ contiguous
        // in leaf order with zero post-build permutation and cache-resident recursion.
        size_t middle = begin + count / 2;
        if (bestSpan > 0.0 && depth < 40) {
            const double pivot = 0.5 * cMin[axis] + 0.5 * cMax[axis];
            size_t lo = begin, hi = end;
            while (lo < hi) {
                if (axisMid(boxes_[lo], axis) < pivot) {
                    ++lo;
                } else {
                    --hi;
                    std::swap(boxes_[lo], boxes_[hi]);
                    std::swap(order_[lo], order_[hi]);
                }
            }
            if (lo > begin && lo < end) middle = lo;
        }

        (void)split(begin, middle, depth + 1);
        const uint32_t right = split(middle, end, depth + 1);
        nodes_[index].first = right;
        return index;
    }
};
} // namespace vc::objects::detail
