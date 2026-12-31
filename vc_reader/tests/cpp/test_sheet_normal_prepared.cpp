#include "../../src/cpp/sheet_normal/normal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

// Direct reference separable 3D filter matching the unoptimized recipe definition.
template<class T>
void reference_prepare(const T* src, std::vector<float>& g, float& floor_out)
{
    using namespace vcr::sheet_normal;
    Kernels k;
    std::vector<float> z(4 * zcount, 0.f);
    std::vector<float> y(6 * ycount, 0.f);
    g.assign(6 * count, 0.f);
    for (int c = 0; c < 4; ++c)
        for (int zz = 0; zz < sites; ++zz) {
            float* dst = z.data() + c * zcount + zz * width * width;
            for (int j = 0; j < 13; ++j) {
                const T* plane = src + (3 * zz + j) * width * width;
                const float w = k.taps[c][j];
                for (int i = 0; i < width * width; ++i)
                    dst[i] += w * (float(plane[i]) * (1.f / 255.f));
            }
        }
    for (int c = 0; c < 6; ++c)
        for (int zz = 0; zz < sites; ++zz)
            for (int yy = 0; yy < sites; ++yy) {
                const int scale = c / 3, axis = c % 3;
                const int zc = 2 * scale + (axis == 2), yc = 2 * scale + (axis == 1);
                float* dst = y.data() + c * ycount + (zz * sites + yy) * width;
                for (int j = 0; j < 13; ++j) {
                    const float* row = z.data() + zc * zcount + (zz * width + 3 * yy + j) * width;
                    for (int xx = 0; xx < width; ++xx)
                        dst[xx] += k.taps[yc][j] * row[xx];
                }
            }
    for (int c = 0; c < 6; ++c)
        for (int i = 0; i < count; ++i) {
            const int xc = 2 * (c / 3) + (c % 3 == 0), x = i % sites, row = i / sites;
            float value = 0.f;
            for (int j = 0; j < 13; ++j)
                value += k.taps[xc][j] * y[c * ycount + row * width + 3 * x + j];
            g[c * count + i] = value;
        }
    std::vector<float> mags(count);
    for (int i = 0; i < count; ++i)
        mags[i] = magnitude(g[3 * count + i], g[4 * count + i], g[5 * count + i]);
    std::nth_element(mags.begin(), mags.begin() + count / 2, mags.end());
    floor_out = std::max(mags[count / 2], 1e-8f);
}

void reference_evaluate(const float* g, float floor_val, const float* center, float* output)
{
    using namespace vcr::sheet_normal;
    std::fill_n(output, 4, 0.f);
    if (!center[3]) return;
    double normal[3]{}, gap = 0;
    bool valid = true;
    for (int pass = 0; pass < 4 && valid; ++pass) {
        double sums[7]{};
        for (int i = 0; i < count; ++i)
            contribution(i, g + (pass ? 3 * count : 0), center, normal, floor_val, pass != 0, sums);
        valid = principal(sums, normal, gap);
    }
    if (valid) {
        for (int j = 0; j < 3; ++j) output[j] = float(normal[j]);
        output[3] = float(gap);
    }
}

bool check_gradients_match(const float* got, const float* ref, float got_floor, float ref_floor, const char* label)
{
    using namespace vcr::sheet_normal;
    // Without hardware FMA contraction, the sliding-window filter executes the exact
    // same unfused float32 additions as the direct reference and matches bit-for-bit.
#if !defined(__FMA__) && !defined(__ARM_FEATURE_FMA)
    if (std::memcmp(got, ref, 6 * count * sizeof(float)) != 0) {
        std::cerr << label << ": gradient bit mismatch\n";
        return false;
    }
    if (got_floor != ref_floor) {
        std::cerr << label << ": floor bit mismatch\n";
        return false;
    }
#else
    float max_diff = 0.f;
    for (int i = 0; i < 6 * count; ++i)
        max_diff = std::max(max_diff, std::abs(got[i] - ref[i]));
    if (max_diff > 1e-6f || std::abs(got_floor - ref_floor) > 1e-6f) {
        std::cerr << label << ": gradient/floor diff " << max_diff << " exceeds 1e-6\n";
        return false;
    }
#endif
    return true;
}

bool check_eval_close(const float* got, const float* ref, const char* label)
{
    if ((got[3] > 0.f) != (ref[3] > 0.f)) {
        std::cerr << label << ": validity mismatch (" << got[3] << " vs " << ref[3] << ")\n";
        return false;
    }
    if (ref[3] == 0.f) {
        for (int j = 0; j < 4; ++j) {
            if (got[j] != 0.f) {
                std::cerr << label << ": expected zero output for invalid normal\n";
                return false;
            }
        }
        return true;
    }
    for (int j = 0; j < 4; ++j) {
        if (std::abs(got[j] - ref[j]) > 1e-6f) {
            std::cerr << label << ": component " << j << " diff "
                      << std::abs(got[j] - ref[j]) << " exceeds 1e-6\n";
            return false;
        }
    }
    return true;
}

} // namespace

// Reusing one prepared patch must not retain a previous query's position or
// validity, replacing the image must replace all gradients and the floor, and
// the fast CPU path must match the direct reference recipe across synthetic,
// near-degenerate, float32, fallback, and batch cases.
int main()
{
    using namespace vcr::sheet_normal;
    constexpr int voxels = width * width * width;
    std::vector<uint8_t> image(voxels);
    CpuWorkspace workspace;
    CpuPatch patch;
    const float centers[][4] = {{48, 48, 48, 1}, {48.25f, 47.5f, 49, 1},
                                {49, 48, 47, 0}, {47, 49.25f, 48.5f, 1},
                                {48, 48, 48, 1}};
    for (int flat = 0; flat < 2; ++flat) {
        for (int z = 0; z < width; ++z)
            for (int y = 0; y < width; ++y)
                for (int x = 0; x < width; ++x)
                    image[(z * width + y) * width + x] = flat ? 43 :
                        static_cast<uint8_t>(120 + 70 * std::sin(.3 * (x + .5 * y + .2 * z)));
        workspace.prepare(image.data(), patch);
        for (const auto& c : centers) {
            float prepared[4], direct[4];
            patch.evaluate(c, prepared);
            // cpu() only accepts centers in [48,51); a fresh patch covers the rest.
            CpuWorkspace freshWorkspace;
            CpuPatch fresh;
            freshWorkspace.prepare(image.data(), fresh);
            fresh.evaluate(c, direct);
            if (std::memcmp(prepared, direct, sizeof direct) != 0) {
                std::cerr << "Prepared patch differs from direct evaluation\n";
                return 1;
            }
            if ((flat || !c[3]) && prepared[3] != 0) return 2;
            if (!flat && c[3] && prepared[3] <= 0) return 3;
        }
    }

    // Verify prepare() gradient/floor parity and evaluate() parity across diverse patterns.
    const float parity_centers[][4] = {
        {48.f, 48.f, 48.f, 1.f},
        {50.8f, 48.31f, 49.42f, 1.f},
        {46.5f, 49.5f, 47.25f, 1.f},
        {std::nextafter(51.f, 48.f), 48.f, std::nextafter(51.f, 48.f), 1.f},
        {36.f, 60.f, 48.f, 1.f},
        {20.f, 48.f, 75.f, 1.f}, // outside fast_range -> scalar contribution() fallback
        {48.5f, 49.0f, 48.2f, 0.f},
    };
    auto clamp8 = [](double v) -> uint8_t {
        return static_cast<uint8_t>(std::clamp(v, 0.0, 255.0));
    };

    for (int kind = 0; kind < 6; ++kind) {
        std::fill(image.begin(), image.end(), uint8_t{0});
        for (int z = 0; z < width; ++z)
            for (int y = 0; y < width; ++y)
                for (int x = 0; x < width; ++x) {
                    const int idx = (z * width + y) * width + x;
                    const double dx = x - 54, dy = y - 54, dz = z - 54;
                    if (kind == 0)
                        image[idx] = clamp8(120 + 70 * std::sin(0.3 * (0.8 * dx + 0.5 * dy + 0.3 * dz)));
                    else if (kind == 1)
                        image[idx] = clamp8(120 + 30 * std::sin(dx * 0.4) + 30 * std::sin(dy * 0.4) + 30 * std::sin(dz * 0.4));
                    else if (kind == 2)
                        image[idx] = clamp8(128 + 80 * std::sin(dx * 0.35));
                    else if (kind == 3)
                        image[idx] = clamp8(128 + 80 * std::sin((dx + dy + dz) * 0.2));
                    else if (kind == 4)
                        image[idx] = 255;
                }
        if (kind == 5) image[(54 * width + 54) * width + 54] = 255;

        std::vector<float> ref_g;
        float ref_floor = 0.f;
        reference_prepare(image.data(), ref_g, ref_floor);
        workspace.prepare(image.data(), patch);
        if (!check_gradients_match(patch.gradients.get(), ref_g.data(), patch.floor, ref_floor, "uint8 prepare"))
            return 4;
        for (const auto& c : parity_centers) {
            float got[4], ref[4];
            patch.evaluate(c, got);
            // Compare fast factored evaluation directly against contribution() on the same gradients.
            reference_evaluate(patch.gradients.get(), patch.floor, c, ref);
            if (!check_eval_close(got, ref, "uint8 evaluate")) return 5;
            // On well-conditioned patches (non-degenerate eigengap), end-to-end also matches.
            if (kind != 1) {
                reference_evaluate(ref_g.data(), ref_floor, c, ref);
                if (!check_eval_close(got, ref, "uint8 end-to-end")) return 6;
            }
        }
    }

    // Float32 input patch (with non-integer intensities) + manual CpuPatch & mutated-floor fallbacks.
    {
        std::vector<float> fimage(voxels);
        for (int z = 0; z < width; ++z)
            for (int y = 0; y < width; ++y)
                for (int x = 0; x < width; ++x) {
                    const double dx = x - 54, dy = y - 54, dz = z - 54;
                    fimage[(z * width + y) * width + x] =
                        float(120.25 + 65.5 * std::sin(0.3 * (0.6 * dx - 0.7 * dy + 0.4 * dz)));
                }
        std::vector<float> ref_g;
        float ref_floor = 0.f;
        reference_prepare(fimage.data(), ref_g, ref_floor);
        workspace.prepare(fimage.data(), patch);
        if (!check_gradients_match(patch.gradients.get(), ref_g.data(), patch.floor, ref_floor, "float32 prepare"))
            return 7;
        const float c[4] = {49.3f, 48.6f, 50.1f, 1.f};
        float got[4], ref[4];
        patch.evaluate(c, got);
        reference_evaluate(patch.gradients.get(), patch.floor, c, ref);
        if (!check_eval_close(got, ref, "float32 evaluate")) return 8;

        // Manual CpuPatch without calling workspace.prepare() must fall back cleanly.
        CpuPatch manual;
        std::memcpy(manual.gradients.get(), ref_g.data(), 6 * count * sizeof(float));
        manual.floor = ref_floor;
        reference_evaluate(ref_g.data(), ref_floor, c, ref);
        manual.evaluate(c, got);
        if (std::memcmp(got, ref, sizeof ref) != 0) {
            std::cerr << "Manual CpuPatch fallback mismatch\n";
            return 9;
        }

        // Mutating floor after prepare() invalidates cached inv_denom and falls back cleanly.
        patch.floor = patch.floor * 2.f;
        reference_evaluate(patch.gradients.get(), patch.floor, c, ref);
        patch.evaluate(c, got);
        if (std::memcmp(got, ref, sizeof ref) != 0) {
            std::cerr << "Mutated floor fallback mismatch\n";
            return 10;
        }
    }

    // Batch cpu() API with valid and invalid entries.
    {
        std::vector<uint8_t> batch_imgs(2 * voxels);
        for (int z = 0; z < width; ++z)
            for (int y = 0; y < width; ++y)
                for (int x = 0; x < width; ++x)
                    batch_imgs[(z * width + y) * width + x] =
                        clamp8(120 + 70 * std::sin(0.3 * (0.4 * (x - 54) + 0.8 * (y - 54) - 0.2 * (z - 54))));
        std::fill(batch_imgs.begin() + voxels, batch_imgs.end(), uint8_t{100});
        const float batch_centers[8] = {48.4f, 49.1f, 50.2f, 1.f, 48.f, 48.f, 48.f, 0.f};
        float batch_out[8]{};
        cpu(batch_imgs.data(), batch_centers, batch_out, 2);

        std::vector<float> ref_g;
        float ref_floor = 0.f;
        reference_prepare(batch_imgs.data(), ref_g, ref_floor);
        float ref0[4];
        reference_evaluate(ref_g.data(), ref_floor, batch_centers, ref0);
        if (!check_eval_close(batch_out, ref0, "cpu() batch[0]")) return 11;
        for (int j = 4; j < 8; ++j)
            if (batch_out[j] != 0.f) return 12;
    }

    return 0;
}
