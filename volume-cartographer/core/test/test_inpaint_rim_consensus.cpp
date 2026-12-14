#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "../src/InpaintRimConsensus.hpp"

namespace {
struct Fill {
    static constexpr int size = 27;
    static constexpr int mid = size / 2;
    cv::Mat_<cv::Vec3f> points;
    cv::Mat_<uchar> filled;
    cv::Mat_<float> distance;

    explicit Fill(int radius = 2)
        : points(size, size), filled(size, size, uchar(0)), distance(size, size, 0.f)
    {
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const bool inside = std::abs(y - mid) <= radius && std::abs(x - mid) <= radius;
                points(y, x) = {float(x) * 20, float(y) * 20, inside ? 112.f : 100.f};
                filled(y, x) = inside ? 255 : 0;
                distance(y, x) = inside ? 5.f : 0.f;
            }
        }
    }
    size_t repair() { return vc::tracer::repairInpaintFromRim(points, filled, distance, 1.f); }
};
} // namespace

TEST_CASE("Inpaint rim consensus uses the initial fill and preserves its rim")
{
    Fill f;
    const auto before = f.points.clone();
    CHECK(f.repair() == 25);
    for (int y = 0; y < f.size; ++y)
        for (int x = 0; x < f.size; ++x)
            if (!f.filled(y, x))
                CHECK(f.points(y, x) == before(y, x));
    // Four agreeing rim pairs and no local prediction support. The move
    // saturates at four voxels even though the fill is twelve voxels high.
    CHECK(f.points(f.mid, f.mid)[2] == 108.f);
}

TEST_CASE("Inpaint rim consensus abstains when the prediction supports the fill")
{
    Fill f;
    f.distance.setTo(1.f);
    CHECK(f.repair() == 0);
}

TEST_CASE("Inpaint rim consensus abstains when two rims disagree or lack a tangent")
{
    Fill f;
    for (int dx : {-4, -3, 3, 4})
        f.points(f.mid, f.mid + dx)[2] = 120.f;
    f.repair();
    CHECK(f.points(f.mid, f.mid)[2] == 112.f);
    Fill missing;
    missing.points(f.mid, f.mid + 4) = {-1.f, -1.f, -1.f};
    missing.repair();
    CHECK(missing.points(f.mid, f.mid)[2] == 112.f);
}

TEST_CASE("Inpaint rim consensus avoids long extrapolations and open runs")
{
    Fill large(8);
    CHECK(large.repair() == 0);
    Fill open;
    for (int x = open.mid; x < open.size; ++x)
        open.filled(open.mid, x) = 255;
    open.repair();
    CHECK(open.points(open.mid, open.mid)[2] == 112.f);
}
