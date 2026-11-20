#pragma once

#include "vc/lasagna/Dataset.hpp"
#include "vc/lasagna/ChannelSampler.hpp"
#include "vc/lasagna/LineModel.hpp"

#include <cstddef>
#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace vc::lasagna
{

void validateLasagnaNormalDatasetStructure(const LasagnaDataset& dataset);

// How a sampler reads. There is nothing cache-related to choose: the sampler
// reads through the caches of the dataset it is given.
struct LasagnaNormalSamplerOptions {
    bool channelCache = false;
    bool pointInterpolation = true;
    bool windingPointInterpolation = true;
    std::size_t readerThreads=0;
    double windingRegionBaseVoxels = 4096.;
    std::size_t windingBatchPoints = 262144;
};

class LasagnaNormalSampler final : public NormalSampler
{
public:
    struct FloatNormalSample {
        cv::Vec3f normal{0.0f, 0.0f, 0.0f};
        bool valid = false;
    };

    // Samples `dataset` through its caches (LasagnaDataset::caches()): every
    // sampler and field of the dataset, and of every other dataset linked to
    // the same caches, shares one memory cache.
    explicit LasagnaNormalSampler(const LasagnaDataset& dataset);
    LasagnaNormalSampler(const LasagnaDataset& dataset, LasagnaNormalSamplerOptions options);
    ~LasagnaNormalSampler() override;

    LasagnaNormalSampler(const LasagnaNormalSampler&) = delete;
    LasagnaNormalSampler& operator=(const LasagnaNormalSampler&) = delete;
    LasagnaNormalSampler(LasagnaNormalSampler&&) noexcept;
    LasagnaNormalSampler& operator=(LasagnaNormalSampler&&) noexcept;

    [[nodiscard]] bool supportsConcurrentSampling() const noexcept override { return true; }
    [[nodiscard]] bool masksInvalidCorners() const noexcept;
    // Whether the dataset has a grad_mag winding density (a Lasagna normal
    // volume). Predicted sheet normals have none: winding distances throw and
    // sampleWindingDensity is empty.
    [[nodiscard]] bool hasWindingDensity() const noexcept;
    // validity, nx, ny. The validity binding is the manifest's validity channel
    // or a chunk-validity binding (validity_channel "chunks"), on the normals' grid.
    [[nodiscard]] std::array<LasagnaChannelBinding,3> regionChannels() const;
    [[nodiscard]] NormalSample sampleNormal(const cv::Vec3d& volumePoint) const override;
    [[nodiscard]] std::optional<double> sampleWindingDensity(const cv::Vec3d& volumePoint) const;
    [[nodiscard]] double windingDistance(const cv::Vec3d& a, const cv::Vec3d& b, double stepVx = 8.0) const;
    [[nodiscard]] double normalAlignedWindingDistance(
        const cv::Vec3d& a, const cv::Vec3d& b, double stepVx = 8.0) const;
    [[nodiscard]] std::vector<double> normalAlignedWindingDistancesBatch(
        const std::vector<std::pair<cv::Vec3d, cv::Vec3d>>& connectors,
        double stepVx = 8.0, int parallelThreads = 0) const;
    [[nodiscard]] NormalSampleWithDerivative sampleNormalWithDerivative(const cv::Vec3d& volumePoint) const override;
    [[nodiscard]] NormalBatchReport sampleNormalBatch(
        const std::vector<cv::Vec3d>& volumePoints, bool withDerivative, std::vector<NormalSampleWithDerivative>& samples) const override;
    [[nodiscard]] NormalBatchReport sampleNormalBatch(
        const std::vector<cv::Vec3d>& volumePoints, bool withDerivative, int parallelThreads, std::vector<NormalSampleWithDerivative>& samples) const override;
    // Reuses chunks across points, preserving sampleNormal's arithmetic.
    [[nodiscard]] NormalBatchReport sampleNormalBatchScalarEquivalent(
        const std::vector<cv::Vec3d>& volumePoints, int parallelThreads,
        std::vector<NormalSampleWithDerivative>& samples) const;
    [[nodiscard]] NormalBatchReport sampleNormalBatch(const std::vector<cv::Vec3f>& volumePoints, int parallelThreads, std::vector<FloatNormalSample>& samples) const;
    // validity, nx and ny when they share one sampling grid (corner batches), else null.
    [[nodiscard]] std::array<const LasagnaChannelBinding*, 3> groupedCornerBindings() const noexcept;
    void materializeGroupedCorners(const LasagnaCornerBatch& corners, size_t firstVolume, int parallelThreads, std::vector<FloatNormalSample>& samples) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vc::lasagna
