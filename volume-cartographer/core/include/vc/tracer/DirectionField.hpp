#pragma once

#include <vc_reader/array.hpp>
#include <vc_reader/source_reader.hpp>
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
#include <optional>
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

    // Positions use working CT level XYZ. Direction and confidence are set on success.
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

    static bool samePlacement(const vcr::zarr::LevelPlacement& reference,
                              const vcr::zarr::LevelPlacement& other)
    {
        // Compare in voxels so a large world origin cannot hide a one-voxel shift.
        const auto delta = reference.indexMapFrom(other);
        for (int i = 0; i < 3; ++i)
            if (!(std::abs(delta.scale[i] - 1.0) <= 1e-10 && std::abs(delta.offset[i]) <= 1e-10))
                return false;
        return true;
    }

    struct DeclaredGrid {
        vcr::zarr::LevelPlacement placement;
        std::array<std::string, 3> units;
    };

    // Unlike Group::placement, this preserves the origin shared by separate stores.
    static std::optional<DeclaredGrid> declaredGrid(vcr::zarr::Group& group, const std::string& key)
    {
        const auto multiscales = group.multiscales();
        if (multiscales.empty())
            return {};
        const auto levels = group.levels();
        const auto it = std::find(levels.begin(), levels.end(), key);
        if (it == levels.end())
            throw std::invalid_argument("OME metadata omits guide level " + key + " at " + group.location());

        const auto& series = multiscales.front();
        const std::vector<std::string> zyx{"z", "y", "x"};
        const auto axes = series.value("axes", nlohmann::json::array());
        if (!axes.empty()) {
            std::vector<std::string> names;
            for (const auto& axis : axes)
                names.push_back(axis.is_object() ? axis.value("name", "") : axis.get<std::string>());
            if (!axes.is_array() || names != zyx)
                throw std::invalid_argument("expected OME axes in Z,Y,X order at " + group.location());
        }
        const auto& datasets = series.at("datasets");
        const auto transforms = vcr::sources::blockReducedTransforms(
            datasets.at(it - levels.begin()).value("coordinateTransformations", nlohmann::json::array()),
            datasets.front().value("coordinateTransformations", nlohmann::json::array()));
        const auto storage = vcr::sources::storageTransform(zyx, {},
            {transforms, series.value("coordinateTransformations", nlohmann::json::array())});
        if (!storage.transform)
            return {};
        const auto& frame = storage.transform->forward;
        DeclaredGrid grid;
        for (std::size_t i = 0; i < 3; ++i) {
            if (i < axes.size() && axes[i].is_object() && axes[i].contains("unit") && !axes[i]["unit"].is_null())
                grid.units[i] = axes[i].at("unit").get<std::string>();
            const auto um = vcr::sources::micrometersPer(grid.units[i]);
            if (um)
                grid.units[i] = "micrometer";
            const int xyz = 2 - static_cast<int>(i);
            grid.placement.scale[i] = frame(xyz, xyz) * um.value_or(1.0);
            grid.placement.offset[i] = frame(xyz, 3) * um.value_or(1.0);
        }
        return grid;
    }

    bool samplePoint(const cv::Vec3d& xyz, cv::Vec3d& direction, double& localWeight) const
    {
        std::array<std::int64_t, 3> index;
        for (int axis = 0; axis < 3; ++axis) {
            const double coord = workingToGuide_.scale[axis] * xyz[2 - axis] + workingToGuide_.offset[axis];
            const double extent = static_cast<double>(components_[0]->spec().shape[axis]);
            if (!(coord >= -0.5 && coord < extent - 0.5))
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

        std::array<std::uint8_t, 3> encoded;
        for (int axis = 0; axis < 3; ++axis) {
            auto& array = *components_[axis];
            if (array.spec().fill.front() != 128) {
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
                encoded[axis] = data->data()[vcr::offset_of(offset, strides_[axis])];
            } else {
                array.read_points(index.data(), 1, &encoded[axis]);
            }
            if (array.stats().corrupt.load(std::memory_order_relaxed) != 0)
                return false;
        }

        // A zero-filled field uses the whole zero triplet as its missing marker.
        // A stored zero in just one component still contributes to the direction.
        if (encoded == std::array<std::uint8_t, 3>{128, 128, 128} ||
            (zeroFill_ && encoded == std::array<std::uint8_t, 3>{0, 0, 0}))
            return false;
        for (int axis = 0; axis < 3; ++axis)
            direction[axis] = (static_cast<double>(encoded[axis]) - 128.0) / 127.0;
        localWeight = static_cast<double>(confidence) / 255.0;
        return true;
    }

    std::array<std::unique_ptr<vcr::Array>, 3> components_;
    std::unique_ptr<vcr::Array> confidence_;
    std::unique_ptr<ReadError> readError_ = std::make_unique<ReadError>();
    std::array<vcr::Index, 3> strides_;
    vcr::zarr::LevelPlacement workingToGuide_;
    bool zeroFill_ = false;

    friend std::vector<DirectionField> loadDirectionFields(const nlohmann::json& params,
                                                          const vcr::zarr::LevelPlacement& workingPlacement);
};

inline std::vector<DirectionField> loadDirectionFields(const nlohmann::json& params,
                                                       const vcr::zarr::LevelPlacement& workingPlacement = {})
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
            field.weight = entry.value("weight", 1.0);
            if (!std::isfinite(field.weight) || field.weight < 0.0)
                throw std::invalid_argument("weight must be finite and nonnegative");
            if (directionWeight > 0.0f && field.weight > maxResidualWeight / directionWeight)
                throw std::invalid_argument("weight combined with direction_weight is too large for the squared loss");

            const auto root = entry.at("zarr").get<std::string>();
            if (root.empty())
                throw std::invalid_argument("zarr must be a nonempty location");

            vcr::Index shape;
            vcr::zarr::LevelPlacement guidePlacement;
            std::optional<DirectionField::DeclaredGrid> declaredGuide;
            const auto open = [&](const std::string& location) {
                if (vcr::zarr::isRemote(location))
                    throw std::invalid_argument("direction field stores must be local paths");
                vcr::zarr::OpenOptions options;
                options.memoryCache = cache;
                // A named level can be the sole array in an implicit group. The
                // reader supplies its block-centered placement when OME metadata is absent.
                const auto key = std::to_string(levelNumber);
                auto group = vcr::zarr::Group::open(location, options);
                const auto declared = DirectionField::declaredGrid(group, key);
                if (declared) {
                    if (declaredGuide &&
                        (declared->units != declaredGuide->units ||
                         !DirectionField::samePlacement(declaredGuide->placement, declared->placement)))
                        throw std::invalid_argument("declared OME grid differs between direction field arrays at " + location);
                    if (!declaredGuide)
                        declaredGuide = declared;
                }
                auto opened = group.array(key);
                const auto& meta = opened.meta;
                if (meta.type.kind != 'u' || meta.itemsize() != 1 || meta.shape.size() != 3 ||
                    std::any_of(meta.shape.begin(), meta.shape.end(), [](auto size) { return size <= 0; }))
                    throw std::invalid_argument("expected a nonempty 3D uint8 array at " + opened.location);
                if (shape.empty()) {
                    shape = meta.shape;
                    guidePlacement = opened.placement;
                    field.workingToGuide_ = guidePlacement.indexMapFrom(workingPlacement);
                    for (int axis = 0; axis < 3; ++axis) {
                        const double scale = field.workingToGuide_.scale[axis];
                        if (!(std::isfinite(scale) && scale > 0.0 && std::isfinite(field.workingToGuide_.offset[axis])))
                            throw std::invalid_argument("invalid CT or guide placement at " + opened.location);
                    }
                } else if (shape != meta.shape) {
                    throw std::invalid_argument("array shape differs from x component at " + opened.location);
                } else if (!DirectionField::samePlacement(guidePlacement, opened.placement)) {
                    throw std::invalid_argument("array placement differs from x component at " + opened.location);
                }
                return std::move(opened.array);
            };

            bool hasNonNeutralFill = false;
            field.zeroFill_ = true;
            for (int axis = 0; axis < 3; ++axis) {
                auto& component = field.components_[axis];
                component = open(vcr::joinLocation(root, std::string(1, "xyz"[axis])));
                const auto fill = component->spec().fill.front();
                field.zeroFill_ &= fill == 0;
                if (fill != 128) {
                    hasNonNeutralFill = true;
                    field.strides_[axis] = vcr::c_strides(component->spec().chunks, 1);
                }
            }
            if (entry.contains("weight_zarr")) {
                const auto confidenceRoot = entry.at("weight_zarr").get<std::string>();
                if (confidenceRoot.empty())
                    throw std::invalid_argument("weight_zarr must be a nonempty location");
                field.confidence_ = open(confidenceRoot);
            }
            if (hasNonNeutralFill &&
                (field.confidence_ ? field.confidence_->spec().fill.front() != 0 : !field.zeroFill_))
                throw std::invalid_argument("component fills other than 128 require a zero-fill weight_zarr "
                                            "unless all components use zero fill and weight_zarr is omitted");
            fields.push_back(std::move(field));
        } catch (const std::exception& error) {
            throw std::invalid_argument("direction_fields[" + std::to_string(fields.size()) + "]: " + error.what());
        }
    }
    return fields;
}

}  // namespace vc
