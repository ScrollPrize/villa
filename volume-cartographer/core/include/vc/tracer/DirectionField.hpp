#pragma once

#include <vc_reader/array.hpp>
#include <vc_reader/zarr.hpp>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vc {

class DirectionField {
public:
    enum class Kind { Horizontal, Vertical, Normal };

    Kind kind = Kind::Normal;
    double weight = 1.0;

    // Positions use full-resolution XYZ. Direction and confidence are set on success.
    // Read errors are deferred to rethrowReadError() for solver worker threads.
    bool sample(const cv::Vec3d& xyz, cv::Vec3d& direction, double& localWeight) const
    {
        if (weight == 0.0 || readError_->failed.load(std::memory_order_relaxed))
            return false;
        try {
            return samplePoint(xyz, direction, localWeight);
        } catch (...) {
            std::lock_guard lock(readError_->mutex);
            if (!readError_->cause) {
                readError_->cause = std::current_exception();
                readError_->failed.store(true, std::memory_order_release);
            }
            return false;
        }
    }

    // Call after the workers finish, before using or publishing their results.
    void rethrowReadError() const
    {
        if (readError_->failed.load(std::memory_order_acquire))
            std::rethrow_exception(readError_->cause);
        const auto checkCorrupt = [](vcr::Array& array) {
            if (array.stats().corrupt.load(std::memory_order_relaxed) != 0)
                throw std::runtime_error("cannot read direction field chunk: " + array.last_corrupt_chunk());
        };
        if (confidence_)
            checkCorrupt(*confidence_);
        for (const auto& component : components_)
            checkCorrupt(*component);
    }

private:
    struct ReadError {
        std::atomic<bool> failed{false};
        std::mutex mutex;
        std::exception_ptr cause;
    };

    DirectionField() = default;

    bool samplePoint(const cv::Vec3d& xyz, cv::Vec3d& direction, double& localWeight) const
    {
        std::array<std::int64_t, 3> index;
        for (int axis = 0; axis < 3; ++axis) {
            const double fullRes = xyz[2 - axis];
            const double coord = fullRes * scale_;
            const double extent = static_cast<double>(components_[0]->spec().shape[axis]);
            if (!(fullRes >= 0.0 && coord < extent - 0.5))
                return false;
            index[axis] = vcr::nearest_index(coord);
        }

        std::uint8_t confidence = 255;
        if (confidence_) {
            confidence_->read_points(index.data(), 1, &confidence);
            if (confidence_->stats().corrupt.load(std::memory_order_relaxed) != 0)
                return false;
        }
        if (confidence == 0)
            return false;

        cv::Vec3d value;
        for (int axis = 0; axis < 3; ++axis) {
            auto& array = *components_[axis];
            std::uint8_t component;
            if (requireStoredComponents_) {
                // A non-neutral fill must not masquerade as part of a measured vector.
                vcr::Index chunk(3), offset(3);
                for (int dim = 0; dim < 3; ++dim) {
                    const auto size = array.spec().chunks[dim];
                    chunk[dim] = index[dim] / size;
                    offset[dim] = index[dim] % size;
                }
                const auto data = array.chunk(chunk);
                if (!data)
                    return false;
                component = data->data()[vcr::offset_of(offset, strides_[axis])];
            } else {
                array.read_points(index.data(), 1, &component);
            }
            if (array.stats().corrupt.load(std::memory_order_relaxed) != 0)
                return false;
            value[axis] = (static_cast<double>(component) - 128.0) / 127.0;
        }

        // Neutral vectors retain positive confidence and give a constant loss.
        direction = value;
        localWeight = static_cast<double>(confidence) / 255.0;
        return true;
    }

    std::array<std::unique_ptr<vcr::Array>, 3> components_;
    std::unique_ptr<vcr::Array> confidence_;
    std::unique_ptr<ReadError> readError_ = std::make_unique<ReadError>();
    std::array<vcr::Index, 3> strides_;
    double scale_ = 1.0;
    bool requireStoredComponents_ = false;

    friend std::vector<DirectionField> loadDirectionFields(const nlohmann::json& params);
};

inline std::vector<DirectionField> loadDirectionFields(const nlohmann::json& params)
{
    const auto entries = params.find("direction_fields");
    if (entries == params.end())
        return {};
    if (!entries->is_array())
        throw std::invalid_argument("direction_fields must be an array");
    if (entries->empty())
        return {};

    // Match the precision used by GrowPatch's LossSettings.
    float directionWeight = 1.0f;
    if (const auto setting = params.find("direction_weight"); setting != params.end()) {
        if (!setting->is_number())
            throw std::invalid_argument("direction_weight must be numeric");
        const double value = setting->get<double>();
        if (!std::isfinite(value) || value < 0.0 || value > std::numeric_limits<float>::max())
            throw std::invalid_argument("direction_weight must be finite, nonnegative and within float range");
        directionWeight = static_cast<float>(value);
    }
    const double maxResidualWeight = std::sqrt(std::numeric_limits<double>::max());

    auto cache = std::make_shared<vcr::MemoryCache>(128ULL << 20);
    std::vector<DirectionField> fields;
    fields.reserve(entries->size());
    for (const auto& entry : *entries) {
        try {
            DirectionField field;
            const auto dir = entry.at("dir").get<std::string>();
            if (dir == "horizontal")
                field.kind = DirectionField::Kind::Horizontal;
            else if (dir == "vertical")
                field.kind = DirectionField::Kind::Vertical;
            else if (dir == "normal")
                field.kind = DirectionField::Kind::Normal;
            else
                throw std::invalid_argument("dir must be horizontal, vertical or normal");

            const auto& level = entry.at("scale");
            if (!level.is_number_integer() || level.get<double>() < 0 ||
                level.get<double>() > std::numeric_limits<int>::max())
                throw std::invalid_argument("scale must be a nonnegative integer");
            const int levelNumber = level.get<int>();
            field.scale_ = std::ldexp(1.0, -levelNumber);
            if (field.scale_ == 0.0)
                throw std::invalid_argument("scale is too large");
            field.weight = entry.value("weight", 1.0);
            if (!std::isfinite(field.weight) || field.weight < 0.0)
                throw std::invalid_argument("weight must be finite and nonnegative");
            if (directionWeight > 0.0f && field.weight > maxResidualWeight / directionWeight)
                throw std::invalid_argument("weight combined with direction_weight is too large for the squared loss");

            const auto root = entry.at("zarr").get<std::string>();
            if (root.empty())
                throw std::invalid_argument("zarr must be a nonempty location");

            vcr::Index shape;
            const auto open = [&](const std::string& location) {
                if (vcr::zarr::isRemote(location))
                    throw std::invalid_argument("direction field stores must be local paths");
                vcr::zarr::OpenOptions options;
                options.memoryCache = cache;
                // Open the named array directly. Legacy direction fields can contain
                // only their requested level, with no pyramid metadata or level 0.
                auto opened = vcr::zarr::openArray(vcr::joinLocation(location, std::to_string(levelNumber)), options);
                const auto& meta = opened.meta;
                if (meta.type.kind != 'u' || meta.itemsize() != 1 || meta.shape.size() != 3 ||
                    std::any_of(meta.shape.begin(), meta.shape.end(), [](auto size) { return size <= 0; }))
                    throw std::invalid_argument("expected a nonempty 3D uint8 array at " + opened.location);
                if (shape.empty())
                    shape = meta.shape;
                else if (shape != meta.shape)
                    throw std::invalid_argument("array shape differs from x component at " + opened.location);
                return std::move(opened.array);
            };

            for (int axis = 0; axis < 3; ++axis) {
                auto& component = field.components_[axis];
                component = open(vcr::joinLocation(root, std::string(1, "xyz"[axis])));
                field.requireStoredComponents_ |= component->spec().fill.front() != 128;
            }
            if (entry.contains("weight_zarr")) {
                const auto confidenceRoot = entry.at("weight_zarr").get<std::string>();
                if (confidenceRoot.empty())
                    throw std::invalid_argument("weight_zarr must be a nonempty location");
                field.confidence_ = open(confidenceRoot);
            }
            if (field.requireStoredComponents_) {
                if (!field.confidence_ || field.confidence_->spec().fill.front() != 0)
                    throw std::invalid_argument("component fills other than 128 require a zero-fill weight_zarr");
                for (int axis = 0; axis < 3; ++axis)
                    field.strides_[axis] = vcr::c_strides(field.components_[axis]->spec().chunks, 1);
            }
            fields.push_back(std::move(field));
        } catch (const std::exception& error) {
            throw std::invalid_argument("direction_fields[" + std::to_string(fields.size()) + "]: " + error.what());
        }
    }
    return fields;
}

}  // namespace vc
